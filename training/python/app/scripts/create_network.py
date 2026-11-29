"""Start the network of a run directory (layout in training/src/learning/Run.ts).

Builds a network with random weights from the spec in the run's meta.json and
writes checkpoint.pt and network.json. Prints a JSON line.

Usage:
  uv run python -m app.scripts.create_network --run <run directory> --seed <seed>
"""
import argparse
import json
from pathlib import Path

import torch

from app.core.network import Network
from app.utils.output import export_network, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Start the network of a run")
    parser.add_argument("--run", required=True, help="Run directory")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    run = Path(args.run)
    spec = json.loads((run / "meta.json").read_text())["spec"]
    model = Network(spec)
    save_checkpoint(model, torch.optim.Adam(model.parameters()), run)
    export_network(model, spec, run / "network.json")
    print(json.dumps({}))


if __name__ == "__main__":
    main()
