"""Update the network of a run directory on the games it has just played (layout in training/src/learning/Run.ts).

A sample is a decision of a game: the position, the action taken with the
probability the policy gave it, the action's advantage and the position's
value target (training/src/learning/Advantage.ts). The update raises the
probability of an action by its advantage and lowers it by a negative one
(policy gradient), and fits the value to its target.

The advantages hold for the policy that played the games. The update makes
several passes over the samples, and the policy moves away from that policy as
it goes, so the gain of an action is counted only while its probability stays
within the clip range of its probability in the games (proximal policy
optimization, https://arxiv.org/abs/1707.06347): the ratio of the 2
probabilities is cut to [1 - clip, 1 + clip] wherever the cut lowers the gain.
The policy's entropy is rewarded: the reward is no part of the aim, and it
keeps the games trying actions, without which the games of a run come to a
standstill that no action leaves.

  loss = -mean(min(ratio × advantage, cut ratio × advantage))
         + value weight × cross-entropy(value, target)
         - entropy weight × mean entropy

The advantages are scaled to mean 0 and deviation 1 over the samples. Runs on
the CPU with the given number of threads. Loads the run's checkpoint, writes
checkpoint.pt and network.json, and prints a JSON line with the means over the
batches of the value loss, the policy loss and the policy's entropy, the mean
value loss of each scenario's samples, the share of the samples whose ratio
left the clip range, and the seconds that the passes over the samples took.

Usage:
  uv run python -m app.scripts.train_network --run <run directory> --epochs <passes> --batch-size <size> --lr <rate>
    --clip <range> --value-weight <weight> --entropy-weight <weight> --max-norm <norm> --seed <seed> --threads <threads>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.core.network import Network
from app.utils.input import Samples
from app.utils.output import export_network, load_checkpoint, save_checkpoint


def log_policy(logits, batch):
    """Per action, the logarithm of its probability: the log-softmax of the logits over the actions of its position."""
    positions = batch.globals.shape[0]
    peak = torch.zeros(positions).scatter_reduce(0, batch.action_positions, logits, reduce="amax", include_self=False)
    shifted = logits - peak[batch.action_positions]
    total = torch.zeros(positions).index_add(0, batch.action_positions, shifted.exp())
    return shifted - total[batch.action_positions].log()


def update(model, optimizer, samples, args, random):
    center, spread = float(samples.advantages.mean()), float(samples.advantages.std())
    value_total, policy_total, entropy_total, clipped, batches = 0.0, 0.0, 0.0, 0, 0
    scenarios = int(samples.scenarios.max()) + 1
    scenario_totals, scenario_counts = torch.zeros(scenarios), torch.zeros(scenarios)
    began = time.monotonic()
    for _ in range(args.epochs):
        order = random.permutation(len(samples))
        for start in range(0, len(order), args.batch_size):
            batch, taken, played, targets, advantages, scenario = samples.batch(order[start:start + args.batch_size])
            advantages = (advantages - center) / spread
            value, logits = model(batch)
            log_probabilities = log_policy(logits, batch)
            ratio = (log_probabilities[taken] - played).exp()
            cut = ratio.clamp(1 - args.clip, 1 + args.clip)
            policy_loss = -torch.min(ratio * advantages, cut * advantages).mean()
            value_losses = F.binary_cross_entropy_with_logits(value, targets, reduction="none")
            value_loss = value_losses.mean()
            entropy = -(log_probabilities.exp() * log_probabilities).sum() / len(targets)
            loss = policy_loss + args.value_weight * value_loss - args.entropy_weight * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
            optimizer.step()
            value_total += value_loss.item()
            policy_total += policy_loss.item()
            entropy_total += entropy.item()
            clipped += (ratio != cut).sum().item()
            batches += 1
            scenario_totals.index_add_(0, scenario, value_losses.detach())
            scenario_counts.index_add_(0, scenario, torch.ones(len(scenario)))
    return {
        "valueLoss": value_total / batches,
        "valueLosses": [total / count if count > 0 else None for total, count in zip(scenario_totals.tolist(), scenario_counts.tolist())],
        "policyLoss": policy_total / batches,
        "entropy": entropy_total / batches,
        "clipped": clipped / (args.epochs * len(samples)),
        "passSeconds": time.monotonic() - began,
    }


def main():
    parser = argparse.ArgumentParser(description="Update the network of a run")
    parser.add_argument("--run", required=True, help="Run directory")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--clip", type=float, required=True)
    parser.add_argument("--value-weight", type=float, required=True)
    parser.add_argument("--entropy-weight", type=float, required=True)
    parser.add_argument("--max-norm", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)

    run = Path(args.run)
    spec = json.loads((run / "meta.json").read_text())["spec"]
    model = Network(spec)
    optimizer = torch.optim.Adam(model.parameters())
    load_checkpoint(model, optimizer, run)
    # The stored state carries the rate it was saved with
    for group in optimizer.param_groups:
        group["lr"] = args.lr

    report = update(model, optimizer, Samples(run / "samples", spec), args, np.random.default_rng(args.seed))

    save_checkpoint(model, optimizer, run)
    export_network(model, spec, run / "network.json")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
