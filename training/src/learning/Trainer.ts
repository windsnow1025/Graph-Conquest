/**
 * The Python trainer (training/python), run on a run directory: it writes the
 * run's checkpoint and network.json.
 */
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {TrainerThreads} from "../Resources";

const PythonDir = fileURLToPath(new URL("../../python", import.meta.url));

/** The settings of an update (training/python/app/scripts/train_network.py). */
export interface Training {
  /** Passes over the iteration's samples. */
  epochs: number;
  batchSize: number;
  learningRate: number;
  /** How far the probability of an action taken may move, as a ratio to its probability in the games, before its gradient is cut. */
  clip: number;
  /** The weights of the value loss and of the entropy in the loss, beside the policy loss. */
  valueWeight: number;
  entropyWeight: number;
  /** The largest norm of a gradient step. */
  maxNorm: number;
  seed: number;
}

/** What an update reports, as means over its batches. */
export interface Update {
  valueLoss: number;
  /** Per scenario of the run, by its index: the mean value loss of its samples over the passes; null without a sample of it. */
  valueLosses: (number | null)[];
  policyLoss: number;
  /** The policy's entropy, in nats. */
  entropy: number;
  /** The share of the samples whose probability ratio left the clip range. */
  clipped: number;
  /** The seconds that the passes over the samples took, which leaves out the trainer's start. */
  passSeconds: number;
}

/** Runs a script of the trainer and returns the JSON it prints last. */
function python(script: string, options: Record<string, string | number>): unknown {
  const args = Object.entries(options).flatMap(([name, value]) => [`--${name}`, String(value)]);
  const result = spawnSync("uv", ["run", "python", "-m", `app.scripts.${script}`, ...args], {cwd: PythonDir, encoding: "utf8"});
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${script} failed (code ${result.status}):\n${result.stderr}`);
  return JSON.parse(result.stdout.trim().split("\n").at(-1)!);
}

/** Starts the run's network from the spec in its meta.json, with random weights. */
export function createNetwork(dir: string, seed: number): void {
  python("create_network", {run: dir, seed});
}

/** Updates the run's network on the samples in the run directory. */
export function train(dir: string, training: Training): Update {
  return python("train_network", {
    run: dir, epochs: training.epochs, "batch-size": training.batchSize, lr: training.learningRate, clip: training.clip,
    "value-weight": training.valueWeight, "entropy-weight": training.entropyWeight, "max-norm": training.maxNorm,
    seed: training.seed, threads: TrainerThreads,
  }) as Update;
}
