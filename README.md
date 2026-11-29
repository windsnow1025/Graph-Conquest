# Graph Conquest

A turn-based conquest game for 3 players on a graph of nodes, played in the
browser against other people or against the AI. A player recruits units at
recruit nodes, moves them along the edges, fights the neutral garrisons and
the other players for nodes, and is defeated on losing every recruit node.

## Layout

| Path | Content |
|---|---|
| `src/lib/` | The rules: the repository [Graph-Conquest-Core](https://github.com/windsnow1025/Graph-Conquest-Core), cloned into this folder. Everything else reaches the game through `src/lib/GameAPI.ts` and its default configuration through `src/lib/data/`; `testAPI.ts` alone reads the engine |
| `src/` | The page (React, PixiJS) |
| `src/ai/` | The AI players: the network player, which plays by a trained network, and the greedy agent |
| `training/` | Training and evaluation of the network; design in [training/AI-DESIGN.md](training/AI-DESIGN.md) |
| `public/model/network.json` | The network the page plays with, written by `publishNetwork.ts` |

## Play

```bash
git clone https://github.com/windsnow1025/Graph-Conquest-Core src/lib
pnpm install
pnpm dev
```

## Train and Evaluate

The network learns from its own games, from random weights, first on the
smallest scenario and then on larger ones. `trainNetwork.ts` and
`testTraining.ts` need [uv](https://docs.astral.sh/uv/) for the Python
trainer. Training and evaluation run below normal priority and, on Windows, on
2 logical processors, and never on the GPU.

```bash
# Train: a new run takes one scenario; a run that exists is continued, on its scenarios or on these and one more
npx tsx training/scripts/trainNetwork.ts <run> <scenarios> <minutes> <decisions> <seeds>

# Start a run from the state that a run kept at its last evaluation
npx tsx training/scripts/branchRun.ts <run> <iteration> <new run>

# Compare 2 agents on the same configurations and seats
npx tsx training/scripts/evaluate.ts <scenario> <candidate> <opponent> <seeds>

# Publish a trained network for the page
npx tsx training/scripts/publishNetwork.ts training/runs/<run>/network.json
```

## Checks

```bash
npx tsc -p tsconfig.app.json --noEmit
npx tsc -p tsconfig.training.json --noEmit
npx eslint .
npx tsx training/scripts/test/testActions.ts     # the action set is complete
npx tsx training/scripts/test/testEncoding.ts    # the network's input loses nothing
npx tsx training/scripts/test/testSeparation.ts  # the network tells apart positions that differ
npx tsx training/scripts/test/testTraining.ts    # the network learns the smallest scenario by its own games
npx tsx training/scripts/test/testAgents.ts      # the agents return offered actions
npx tsx training/scripts/test/traceCore.ts       # trace of the core, to compare with an earlier output
npx tsx training/scripts/test/testAPI.ts         # GameAPI conforms to the engine
```
