# AI System Design

The network player chooses one action at a time. A graph network reads the
position and gives the position a value and every legal action (an action that
the position offers) a logit; the player takes the action with the highest
logit. The network learns from its own games alone, from random weights,
first on the smallest game and then on larger ones.

## Principles

The model has 4 properties. Each is held by a part of the system and
established by a test:

| Property | Held by | Test |
|---|---|---|
| Lossless state representation (injective encoding): 2 positions that differ in anything the rules read are encoded differently | `src/ai/Encoding.ts` | `testEncoding.ts` rebuilds every position from its encoding |
| Complete action space: every command the rules accept is reached by a sequence of actions, and every legal action has its own logit | `src/ai/Position.ts`, `src/ai/Commands.ts` | `testActions.ts` replays random commands as actions; `testEncoding.ts` checks that no 2 action rows of a position are equal |
| Complete model expressiveness (universal approximation): different encodings are different inputs of every step of the network, so training can make it treat them differently | `src/ai/Network.ts` | `testSeparation.ts` gives pairs of positions that a weaker graph network cannot tell apart |
| Configuration independence (inductive learning): one set of parameters reads every map, player count and set of unit types | The encoding's rows and the network's shared weights | `testTraining.ts` and every run play scenarios of different maps with one network |

One case of the second property differs in its end state: a move that ends the
game does so with its first action, with the same winner, and the units of its
later actions stay behind.

The fourth property has 2 limits, both checked where they apply: a position
has at most 256 nodes (`Network.ts`), and a run's network has at least as many
graph layers as its maps are edges across (`trainNetwork.ts`).

2 rules govern the training:

- No scripted agent takes part in training. A scripted agent is a hand-written
  rule of play, and what a network learns from one is bounded by it. The
  scripted agents play in evaluations and on the page only.
- The method is derived before it is run. A run is started with its
  expectation written down, and it confirms or refutes the method; a refuted
  method is re-derived, and its settings are not searched by repeated runs.

Terms used below: a seat is a player's index in the turn order; the mover is
the player whose turn it is; a game is decided when it has a winner and open
when it reaches the round limit without one; a passive defender is the neutral
player or a defeated player, whose armies the engine plays in a battle;
`<width>x<layers>` names a network of that width with that many graph layers.

## Structure

```
src/api/Armies.ts       # Armies and unit selections as the API names them (also read by the page)
src/ai/
  index.ts              # The page's AI players
  worker.ts             # The worker in which they choose
  Position.ts           # The game as a sequence of single choices: actions, drafts, the decider
  Commands.ts           # The API's commands as sequences of actions
  Settle.ts             # The default strike of a battle; settling a position
  Total.ts              # A player's total: node income, interest and upkeep
  Outcome.ts            # The result of a finished game per player
  Encoding.ts           # A position and its actions as the network reads them
  Network.ts            # The network's forward pass in TypeScript
  Policy.ts             # The network at a position; the agent that plays by it
  Random.ts             # The random source that agents draw from
  Agent.ts              # The agent interface
  CommandAgent.ts       # An agent that plays by the API's commands
  Greedy.ts             # The greedy agent
src/components/Game.tsx # The page's game: one position that people and agents play
training/src/
  Arguments.ts          # Numeric arguments of the scripts
  Resources.ts          # Process priority, processor affinity, worker and thread counts
  Scenarios.ts          # Game configurations from the smallest to full size
  Random.ts             # Seeded random source
  Match.ts              # Playing a game between agents
  AgentSpecs.ts         # Agents by name
  Jobs.ts               # Work done in parallel by worker processes
  TraceGames.ts         # The seeded games of the core's trace and conformance test
  reference/
    Agents.ts           # The random, step and plan agents
    CoarseOptions.ts    # The few options the step and plan agents choose among
    Heuristic.ts        # The value of a position without learning
  evaluation/
    Stats.ts            # Mean with 95% interval
    Compare.ts          # Comparison of 2 agents on the same configurations and seats; a network's value against its outcomes
  learning/
    Run.ts              # Run directory layout, sample files, log entries, loading a network
    SelfPlay.ts         # The network's games against itself and its kept networks, which produce the samples
    Schedule.ts         # An iteration's decisions per scenario
    Advantage.ts        # Advantages and value targets of a player's decisions in a game
    Trainer.ts          # Invokes the Python trainer
training/scripts/
  trainNetwork.ts       # The training loop
  branchRun.ts          # Starts a run from a state that a run kept
  evaluate.ts           # Compares 2 agents on a scenario
  publishNetwork.ts     # Copies a network to public/model/network.json for the page
  worker.ts             # One process of work, started by Jobs.ts
  test/Defeat.ts        # A player marked defeated in a test game
  test/testActions.ts   # The action set is complete and sound
  test/testEncoding.ts  # The encoding is lossless; action rows are distinct and refer to their entities
  test/testSeparation.ts  # The network tells apart positions that differ
  test/testTraining.ts  # Games, trainer, export and forward pass; the network learns the smallest scenario
  test/testAgents.ts    # The agents keep the agent interface
  test/traceCore.ts     # Deterministic trace of the core, to compare before and after a core change
  test/testAPI.ts       # Conformance of GameAPI with the engine
training/python/app/
  core/network.py             # The network in PyTorch, and the batch it reads
  utils/input.py              # Sample files to batches
  utils/output.py             # Checkpoint; network export with a probe
  scripts/create_network.py   # Starts a run's network
  scripts/train_network.py    # The update of the network on an iteration's games
training/runs/<run>/    # Output of a run (gitignored), layout in learning/Run.ts
public/model/network.json   # The network the page plays with, written by publishNetwork.ts
```

## Positions and Actions (Position.ts, Commands.ts, Settle.ts)

A position is the game together with the command being drafted, at a point
where one player, the decider, chooses an action. In a battle, the decider is
the side to act, so a defender chooses its own allocations. A draft is a
command under construction: `commit` actions form an attack draft until
`launch`, and `allocate` actions form an allocation draft until `strike`.

| Action | Effect |
|---|---|
| `move` | A count of the units in one state of an army moves to a node |
| `disband` | A count of the units in one state of an army is disbanded |
| `recruit` | A count of a unit type is recruited at a recruit node |
| `commit` | A count of the attack-ready units in one state of an army joins the attack draft on a node |
| `launch` | The battle starts with the units committed |
| `allocate` | A count of an army's units in the battle is added against one target |
| `strike` | The army attacks with its allocation, which may be empty |
| `retreat` | The attacker leaves the battle |
| `end` | The turn ends |

A unit state is health, remaining moves and attack readiness, the triple by
which the API selects units. `families()` lists the decider's actions in
families: the actions of a family differ only in their count. The counts
offered of a number of units are 1, 2, 4 and so on below the number, and the
number itself; an allocation offers the
counts of the army's free units and those of the units that destroy its
target. Any count is the sum of a few actions. `Commands.ts` writes each
command of the API as its sequence of actions, the largest offered counts
first.

A position is settled when it has no battle and no draft. Settling a position
(`Settle.ts`) closes the draft in its current state and fights the battle to
its end by default strikes: in a default strike, the side to act attacks with
its next army and sends the units needed against its targets in the engine's
order.

## Outcome (Outcome.ts)

The outcomes of a game sum to 1. A defeated player gets 0. The undefeated
players divide 1: half equally and half in proportion to their totals. A
player's total (Total.ts) is the node income, the interest on the money and
the upkeep as the measure of the armies, 3 amounts of money per turn by the
rates of the rules; it is the measure by which the greedy agent judges a
position. A sole
survivor gets 1, and an open game is worth less than a win to every player.
The outcome is the only reward of training.

## Encoding (Encoding.ts)

`Encoder` reads a position from one player's perspective into rows of numbers.
The file's column lists name every column in order.

| Rows | Content |
|---|---|
| Global row | Round progress, rounds left, the rules' rates and limits, players and undefeated players, battle round and phase, the kind of draft, whether the perspective player is the decider, and the seat of the mover |
| Node rows | Income, recruit flag, battle-target and draft-target flags, owner block |
| Token rows | One per span of units, with an owner block, and one per unit type that a recruit node recruits (see below) |
| Action rows | One per legal action: its type, its count on 2 scales and as a share of the units available, the units still needed to destroy an allocation's target; and references to its source token, source node, target node and target token |

A span is a stretch of consecutive units of an army that agree in unit state
and battle membership. A span's token row holds:

- the type's stats and the type's place among the unit types;
- health, remaining moves, attack readiness, battle membership and count;
- the place of the army among its owner's armies and of the span in the army;
- in a battle: the army's side, acted flag, remaining attacks and place on its
  side;
- in an attack draft: the units of the span committed and the army's place
  among the attackers;
- in an allocation draft: whether the army is the one that allocates, and the
  units allocated against it.

The token row of a unit type at a recruit node holds the type's stats and its
place among the unit types.

An owner block describes the owner of a node or token by relation: self,
opponent or none; the mover; the seats after the mover and after the
perspective player; defeated; money, node income and upkeep. So the row widths
are constants, and one network reads games of any map, player count and unit
types.

The order of an army's units and of a player's armies is kept because the
rules read it: the weakest unit of an army is hit first and a tie goes to the
first in order, and a passive defender's armies act in order. The seat of the
mover is kept because the round counter advances after the last seat. The
place of a unit type is kept because 2 types may share their stats while their
armies stay apart.

The encoding holds what the rules read and nothing else. It leaves out, and
`testEncoding.ts` does not compare: names, home nodes, the money of a defeated
player, the remaining moves and attack readiness of units whose owner is not
the mover (they are reset when their owner's turn starts), the armies without
units that a battle in progress leaves listed until it ends, and the order of
an attacker's selections in an attack draft and of the allocations in an
allocation draft. The rows hold 32-bit floats, in which the scaled counts and
money stay distinct while the money stays below 13,000,000.

## Network (Network.ts, network.py)

```
e = relu(token(t))                                                 per token
h = relu(input([node row, mark, sum of the node's e, global row])) per node
h = h + relu(own_k(h) + neighbor_k(sum of neighbors' h)
             + everywhere_k(pool(h)))                              layers times
g = relu(summary(pool(h)))                                         per position
value = sigmoid(value(g))
z = relu(source_token(e) + source_node(h) + target_node(h) + target_token(e)
         + context(g) + action(action row))                        per action
action logit = score(relu(hidden(z)))

pool(h) = [sum of h / 16, mean of h, max of h] over the position's nodes
```

The value is the perspective player's expected outcome. An action's logit is
computed from the entities the action refers to; a term whose entity is absent
is left out. The policy of a position is the softmax of its actions' logits.

The parameters belong to the steps and not to a node: every node is computed
by the same weights, and a node reads the others through the sums over its
neighbors and through `pool(h)`. So the same parameters compute a map of any
number of nodes, and the graph enters the computation through who is whose
neighbor. This is the form of a Transformer whose attention is fixed by the
map: a node reads its neighbors only, each with the weight 1.

Weights shared over the nodes cannot by themselves tell apart 2 nodes whose
rows and surroundings are equal. The network gives different positions
different inputs at every step by 4 parts:

| Part | What it keeps apart |
|---|---|
| Sum over the neighbors | Nodes with different numbers of neighbors in the same state, which a mean confuses |
| Sum in `pool(h)` | Maps with different numbers of nodes in the same states |
| `everywhere_k(pool(h))` in every layer | Positions that differ further from a node than the layers reach along the edges |
| Mark | Nodes whose rows and surroundings are equal, such as the 6 nodes of a hexagon and of 2 triangles, which message passing alone gives equal states |

A node's mark is a number that no other node of the position has, written as 8
binary digits, so a position has at most 256 nodes. The caller of the network
gives the marks. A training game draws them at random, once for the game: the
network can use a mark to tell 2 nodes apart and cannot attach a meaning to a
mark, which would not carry over to another map. An agent at play marks a
node by its place among the nodes. With marks, the network's output is no
longer the same for every numbering of the nodes by construction; it becomes
so as far as the training on random marks makes it.

A new run creates a 64x6 network. The width is the one that the training
by games has been shown to hold at on 2 processors, and a wider network is
not shown to be worse in what it can learn: at the width 256, an iteration
takes 369 s where one at 64 takes 47, the 5-node scenario stood at 0.79 and
0.78 against `step` and `plan:16` after 42 iterations with it (0.83 and 0.82
after 39 at the width 64) and was not held over the 250 iterations after,
where the width 64 held it, in one run each. A fit of the greedy agent's
choices by supervised learning, in which 256 had the lowest loss on unseen
positions, measures what a width can express and not what the training by
games makes of it in a given time. The width is compared again by runs of
the training itself once the default game is trained. The depth is 6 because the default map is 6 edges across, and
along the edges a node's state follows the nodes within as many edges as the
network has graph layers. Further differences reach a node through `pool(h)`
only, which tells positions apart and did not suffice to learn from: fitted to
the distance of 2 armies on rings, a network of 4 layers was exact up to 8
edges, the reach of the 2 armies' surroundings together, and gave 9.7 and 9.6
for the distances 9 and 10, where a network of 12 layers gave 8.8 and 9.9.
`trainNetwork.ts` refuses a scenario whose map is more edges across than the
run's network has graph layers.

PyTorch trains the network on the CPU and exports it as JSON with base64
tensors. The TypeScript forward pass is plain loops over typed arrays and has
no dependency. Every exported file carries a probe, a random input with the
outputs the trainer computed for it; `networkOf` checks its own forward pass
against the probe at each load, in the training scripts and on the page, and
refuses a file whose row widths differ from the encoding's.

## Training (trainNetwork.ts, learning/, python/)

An iteration plays games of the network in 2 worker processes and updates the
network once on those games. The derivation of each part:

**Aim.** The policy that gives each player the highest expected outcome. The
gradient of a player's expected outcome with respect to the policy's
parameters is the mean, over the games the policy itself plays, of the
gradient of the logarithm of the probability of the action taken, times the
action's advantage: how much better the game goes after the action than after
the policy's average action in the position. So the games are the policy's
own, with every action drawn from the policy, and each decision needs an
estimate of its advantage.

**Advantage (Advantage.ts).** The value of a position is the player's expected
outcome, so from one decision of a player to its next the value changes by
what the game brought beyond expectation, and the last step ends at the
outcome. The advantage of a decision is the weighted sum of these steps from
the decision on (generalized advantage estimation,
https://arxiv.org/abs/1506.02438, without a discount). The weight stays 1
within a turn and is multiplied by λ = 0.95 at every change of turn. Within a
turn it stays 1 because a turn is answered only after its end, so the
positions inside a turn are told apart by what follows the turn. Across
turns, λ trades 2 errors: at 1 the advantage is the outcome less the value,
which carries the chance of the whole rest of the game; at 0 it is the next
turn's value less the value, which carries the errors of the value. The value
target of a decision is its value plus its advantage.

**Update (train_network.py).** The loss is the policy loss plus 0.5 times the
cross-entropy of the value with its target. The advantages hold for the policy
that played the games, and the update makes 4 passes over the samples in
batches of 256, moving the policy away from that policy. So the gain of an
action is counted only while its probability stays within a factor of 1 ± 0.2
of its probability in the games (proximal policy optimization,
https://arxiv.org/abs/1707.06347). This bound is what allows negative
advantages: an action that went worse than expected loses probability, by a
bounded step. The advantages of an iteration are scaled to mean 0 and deviation
1, and the loss rewards the policy's entropy with the weight 0.01. Neither is
derived from the aim. The outcome lies between 0 and 1, so an advantage has a
unit of its own, and the scaling takes it away; the reward is no part of the
aim, and where the advantages are near 0 it alone acts, so the policy stays
more spread than the aim would leave it. They stand because the runs speak
for them (Validation): without the reward, the games of a run come to a
standstill in which every network waits and nothing tells one action from
another; and of the 2 forms run twice each, the one with both held the 3-node
scenario in both runs and the one with unscaled advantages and the reward at
0.002 lost it in both. Which of the 2 parts carries that is not known. The samples of
an iteration are used for its update and then discarded; Adam with gradient
steps cut to the norm 0.5. The rate of Adam is 0.0192 over the network's
width, 0.0003 at 64. A step of Adam moves every weight by about the rate,
whatever its gradient, and a unit sums as many weights as the network is
wide, so a rate that does not fall with the width moves a wider network's
units further in a step. 0.0192 is the rate 0.0003 in common use with this
method, taken at the width 64. At the width 256 with the rate 0.0003, the
weights of the layer before the value grew 2.8 and 3.8 times in 200
iterations of 2 runs, and in one of them the value loss rose above 1 in 16
iterations, to 114,474.8; with 0.000075 they grew 1.3 times in both runs and
the value loss stayed below 0.63. The other numbers of these settings are the
ones in common use with this method and were not searched.

**Opponents (SelfPlay.ts).** In half of the games, the network plays every
seat, and every decision with a choice is a sample: the present network is the
strongest opponent the run has, and such a game teaches every seat. A network
that meets only itself learns to answer its present play, and a sequence of
such answers can form a cycle. So in the other half of the games, the network
plays one seat, networks drawn uniformly from all those kept in the run play
the others, and only the network's own decisions are samples. The kept
networks are the initial one and those of every third iteration and of every
evaluation; a worker draws 8 of them per iteration, which bounds the loading.
The halves, the uniform draw and the interval are not derived. Runs that drew
every opponent from the kept networks, uniformly or by how much each takes
from the present network, came to games in which every network waits
(Validation).

**Time split (trainNetwork.ts).** Time spent on an update is time not spent on
new games. Which of the 2 is worth more is not known, so they get equal
parts, which at worst spends half of the time on the lesser one: when an
update's passes over the samples took longer than the games, the next
iteration trains on a proportionally smaller share of its games' decisions,
drawn at random. The trainer's start is not counted, since no share changes
it. Every decision still counts in the advantages of its game.

**Scenarios by need (Schedule.ts).** A decision teaches in proportion to the
size of its advantage: the advantage weights the decision's policy gradient,
and it is the error of the decision's value. The need of a scenario is the
mean size of the advantages of its decisions in an iteration. Where the need
is near 0, the games go as the network expects, and more of them teach
nothing; where the play has got worse, the outcomes differ from the values
again, and the need rises. An iteration deals a set number of decisions to the
scenarios in proportion to their latest needs. A scenario plays whole games
against its account, the decisions dealt to it less the decisions it played,
and waits while the account is negative, so a scenario whose games are long
plays in fewer iterations and keeps its share.

**From the smallest scenario.** With random weights, a game teaches the value
something only if it ends and its outcome depends on few decisions. On
`duel2`, games of random play last about 4 rounds and all are decided. A
larger scenario is learned from what the smaller ones taught, so a run starts
on the smallest scenario of the table below and takes each next one in a step
of its own: `trainNetwork.ts` continues a run on the scenarios it has, or on
these and one more, which joins at once and gets half of the decisions of its
first iteration, since its need is not measured yet. One network reads all
scenarios.

No rule of the program takes that step. From inside the training, a scenario
that is played well and a scenario in which both players wait look alike: the
games go as the value expects, the need is low, and the network is level with
its kept networks. An opponent that plays otherwise tells the 2 apart, and
the scripted agents are such opponents, which stay out of the training games.
So the step is decided on what the evaluations report for the newest
scenario: 4 indicators read together, against conditions written down before
the stage. Each shows what another does not (Validation gives the readings):

| Indicator | Shows | Does not show |
|---|---|---|
| The value loss of the scenario's samples in the update, and its need | A break in the training, by a sudden rise | That the scenario is being learned: both stay level or rise while it is, since a game between equal players cannot be predicted |
| The value against the outcomes in the evaluation's games: its mean distance from the outcome, and its mean less the outcome | A scenario that is not learned, or lost again: the value lies above the outcomes | Strength: against a weaker opponent the value lies below the outcomes, since it is trained against opponents of the network's own strength |
| The score against the network kept at the evaluation before | A network that grows stronger or that loses to its earlier self, also where the scripted agents do not tell networks apart | Learning while both networks wait: their games end open, at 0.5 |
| The scores against the scripted agents | Learning from the start of a scenario | Differences above 0.9, and some of the falls |

| Scenario | Game | Varied from one configuration to the next |
|---|---|---|
| `duel2`, `duel3`, `duel5` | 2 players at the ends of a line of 2, 3 or 5 nodes, infantry only, round limit 30 | Node incomes and starting money |
| `duel5-mixed` | `duel5` with the 3 unit types | Node incomes and starting money |
| `tri4` | 3 players around a center that borders every home, 4 nodes, 3 unit types, round limit 30 | Node incomes and starting money |
| `tri7` | `tri4` with a node between each 2 homes, 7 nodes | Node incomes and starting money |
| `default` | The default configuration | Nothing |
| `default-varied` | The default configuration | Node incomes and starting money, each drawn from 0.75 to 1.25 times its default value, with the bounds rounded |

```bash
npx tsx training/scripts/trainNetwork.ts <run> <scenarios> <minutes> <decisions> <seeds>
```

| Argument | Meaning |
|---|---|
| `<run>` | Name of the run; a run that exists is continued |
| `<scenarios>` | Scenarios of the table above in the order they joined, separated by commas: the scenarios the run has, or these and one more; a new run takes one |
| `<minutes>` | Time of playing and updating; the time of the evaluations is added |
| `<decisions>` | Decisions per worker and iteration |
| `<seeds>` | Seeds per evaluation, scenario and opponent, 2 or more (see Evaluation) |

An evaluation plays the network on every scenario the run has, against
`random`, `step`, `plan:16` and `greedy` and against the network kept at the
evaluation before, and reads the network's value in those games against its
outcomes (Evaluation). A run is evaluated when a scenario joins it after it
has played, which gives the joining scenario before any training on it; after
every 30 minutes of playing and updating without an evaluation; and at the
end of an invocation. At an evaluation, the run keeps the trainer's state
beside the network and removes the state of the evaluation before: a state is
more than twice the size of its network, and a run keeps hundreds of networks.
`branchRun.ts <run> <iteration> <new run>` starts a new run from that state
with the log and the kept networks up to its iteration, so a further scenario
or another setting is tried from a run's last evaluation without the run
played again. The log has:

- one line per evaluation and scenario: iteration, games, seconds, and per
  scripted opponent and for the network of the evaluation before: wins, open
  games, losses, score, the value's mean distance from the outcome and its
  mean less the outcome;
- one line per scenario that joins;
- one line per iteration: iteration, games, seconds, samples and the share of
  the decisions they are, the value loss, the policy loss, the policy's
  entropy, the share of the samples whose probability left the bound, the
  seconds of the update's passes, and per scenario played its share of the
  decisions, games, decisions, need, the value loss of its samples, rounds
  per game, the share of decided games, the network's mean outcome in its
  games against kept networks.

## Agents (Policy.ts, Greedy.ts, CommandAgent.ts, AgentSpecs.ts, reference/)

| Agent | Decision |
|---|---|
| `network:<file>` | The action with the highest logit of the network of `<file>` |
| `random` | Uniform over the action families, then over the family's counts |
| `step` | The coarse option whose settled position has the best heuristic value; battles by default strikes |
| `plan:<plans>` | The best of `<plans>` random turns of coarse options played on copies, by the heuristic value of the final position, followed as far as its first battle |
| `greedy` | The option of a decision that gives the best standing once it is played on a copy of the game and the turn is finished there by a simple policy |

`random`, `step`, `plan:<plans>` and `greedy` are the scripted agents. They are
the fixed opponents of evaluations, and the greedy agent is also a player of
the page.

The coarse options of a settled position are: a move of an army to a
destination, of every unit that can reach it or of a count of the units in one
state; an attack on a node, with every attack-ready unit in range or with a
count of the units in one state of one army; recruiting a count of a unit
type; and ending the turn. A count is 1, 2, 4 and so on below the number of
units the option can take, or that number. A random turn of the plan agent
draws each option uniformly, the end of the turn among them. The heuristic
value is a player's share of the undefeated players' totals (Outcome): the
step and plan agents judge a position by the measure that the greedy agent
uses.

The greedy agent's standing is the player's total (Outcome) above the mean of
the players' totals. Its turn has 4 phases: army actions
(moves and disbands), battles, army actions again, recruiting. A group is the
units of an army that share remaining moves and attack readiness.

The agent values an option by the standing reached in this order: the option
is played, a battle in progress is fought to its end by default strikes, and
the agent's simple policy plays the later phases of the turn. For a recruiting
option, the simple policy also plays the agent's next turn, the other players
passing. The simple policy takes a move and a recruiting option by the
standing right after it, and an attack by the standing after the battle
(fought by default strikes) and the simple policy's army actions that follow.
The agent's options are:

| Decision | Options |
|---|---|
| Army action | Per army, a move to each node in reach and a disband, each with a count per group |
| Battle | The node to attack, valued with every army in range; then the attackers, added army by army with a count per group; before each round, a retreat; per army, target by target, a count up to the units needed to destroy the target, or the units needed against the target and every later one, each strike valued as it is played |
| Recruiting | Per recruit node and unit type, a count up to the affordable one |

A count of a number of units is none, 1, 2, 4 and so on below the number, or
the number itself: the counts tried lie close together where they are small
and a factor of 2 apart at most. The counts of an option's groups are tried in
every combination. A count takes the healthiest units of a
group for a move and an attack, and the weakest for a disband.

The simple policy chooses among fewer options: a move of every unit that
reaches a node; an attack with every army in range, less each army without
which the battle leaves the standing no worse than it is now; and the same
recruiting counts. It never disbands, since a disband never raises the
standing.

The greedy agent issues commands to an API. `CommandAgent.ts` lets it play on
a copy of the game whose API turns each command into its actions, and returns
those actions, so the agent plays and is measured like any other agent. It
fights its battle up to the defender's first decision. Asked again when the
battle comes back to it, it fights on and then plays its phases from the
first, so it can move armies again before its next battles and attack a node
twice in a turn. As a defender, it plays the default strike.

## Evaluation (evaluate.ts, evaluation/Compare.ts, evaluation/Stats.ts)

```bash
npx tsx training/scripts/evaluate.ts <scenario> <candidate> <opponent> <seeds>
```

`<candidate>` and `<opponent>` are agents as the Agents table names them, and
`<seeds>` is the number of seeds, 2 or more. A seed names one configuration of
the scenario. Each configuration is played once per seat with the candidate in
that seat and the opponent in every other seat, so both agents play the same
configurations from the same seats. The score of a seed is the candidate's
mean outcome over its games, and agents of equal strength score 1 / seats. The
report gives:

- the mean score over the seeds with its 95% interval (Student's t);
- W, the candidate's wins; O, the games in which it reached the round limit;
  L, the games in which it was defeated;
- the win round, the mean round of the candidate's wins.

2 scores whose intervals overlap are not separated; more seeds narrow the
intervals. On `default`, every seed is the same configuration, so agents
without a random choice play the same games on every seed; comparisons on the
default game use `default-varied`.

The evaluations of a run compare a network in the same way and read its value
as well: at the network's first choice in every turn of a game, the value it
gives the position is set against the outcome it gets in that game. The
report gives the mean distance of the value from the outcome, and the mean of
the value less the outcome, which is above 0 where the network expects more
than it gets.

A seat can decide a small game: on `duel2`, a first seat that recruits and
attacks at once wins, so 2 agents that both play it score 0.5 against each
other, each winning as the first seat.

## Page (src/ai/index.ts, src/ai/worker.ts, src/components/Game.tsx)

The page keeps one position per game. It plays a person's command on the
position as the command's actions (`Commands.ts`) and an agent's actions as
they are. A saved game holds the game alone: a game that is loaded has no
draft.

The page's agents choose in a worker, so the page's thread never waits on an
agent. `chooseActions` sends a position (the saved game and the draft) and the
name of an agent to `worker.ts`, which answers with the actions that the agent
chooses for the position's decider. The page plays them one at a time and asks
again while a player of the agent decides, so a person whom an agent attacks
chooses their own allocations. A choice in progress cannot be interrupted, so
a request that the page abandons (the game is left or replaced) ends its
worker, and the next request starts a new one. The worker fetches
`/model/network.json` once and builds the network's agent; without that file,
the modes that use it report the failed load. The mode `vs Greedy` plays the
greedy agent.

## Tests

| Script | Checks |
|---|---|
| `test/testActions.ts` | Random commands issued through the API, with arbitrary unit selections and counts in arbitrary order, are replayed as the action sequences of `Commands.ts`, every action offered by the position, and the 2 games are equal (for a move that ends the game with its first action, the winners are equal; one such game is constructed); every action offered at the positions sampled is played and settled without a rejection; a player marked defeated in the 3-player games gives battles against a passive defender |
| `test/testEncoding.ts` | Every position of games over the complete action set is rebuilt from its encoding alone, with the perspective and the seats, drafts and battles included; one game has unit types with equal stats, and a player marked defeated in the 3-player games gives battles against a passive defender; no 2 action rows of a position are equal, and every action row refers to the entities of its action |
| `test/testSeparation.ts` | Networks with random weights give different values and different logits of the same action to the 2 positions of each pair: a node with 1 neighbor against 2 neighbors in the same state, a map against 2 copies of it, 2 armies on a ring at 2 distances beyond the layers' reach, a hexagon of equal nodes against 2 triangles, and 2 graphs of 10 nodes with equal degrees |
| `test/testTraining.ts` | From random weights on `duel2`, 5 iterations of 12,000 decisions of the network against itself, each followed by an update; every exported network reproduces the trainer's outputs on its probe; the value loss and the policy's entropy fall, and the network scores 0.75 or more against the random agent. Also: the advantages and the scenarios' shares of the decisions on examples with fixed numbers; the network compared with its value read plays the games of the policy's agent; a game against a kept network records the learner's decisions alone; games on `duel3` and `tri4` give samples that the trainer accepts together with the others, with a value loss per scenario |
| `test/testAgents.ts` | In games of the random, step, plan and greedy agents, every list of actions an agent returns is not empty, each of its actions is decided by the player the agent was asked for and offered by the position when its turn comes, and the agents that play whole commands leave no draft open; at every 5th list of a position without battle or draft, every coarse option is replayed on a copy, each action decided by the same player and offered by the copy; 4 constructed positions take the greedy agent to a move whose first action ends the game, to the search over the counts of 4 groups, to a retreat, and to a battle in which the armies have struck out of their order; in a game of the random agent, every choice is made on a position rebuilt from its saved game and its draft, as the page's worker rebuilds it, and the rebuilt position offers the position's actions and gives every player the position's encoding |
| `test/traceCore.ts` | Checks nothing by itself: it plays the seeded games of `TraceGames.ts` (games of the random agent, and games among the step, plan and random agents) and prints a line per turn with a hash of the saved state, to compare with the output before a core change |
| `test/testAPI.ts` | On the default configuration, the API returns plain data whose change leaves the game as it is, invalid input is an input error, and a command against the rules gets the false verdict; then, on the same seeded games, every command is mirrored on an engine built from the API's save, and the state and every query are compared at the start of every game, after every turn and at every battle start |

## Resource Limits (Resources.ts)

Every training and evaluation script lowers its own priority to below normal
and, on Windows, pins itself to the last 2 logical processors; the processes
it starts inherit both. On a hybrid CPU, the last logical processors are the
efficiency cores. The trainer never uses the GPU, since the network is small
and a GPU step costs more in transfer than it saves.

| Variable | Default | Meaning |
|---|---|---|
| `TRAIN_CORES` | 2 | Logical processors the scripts may use |
| `TRAIN_WORKERS` | 2 | Game processes |
| `TRAIN_THREADS` | 2 | Trainer threads |

## Validation

Each run was started with its expectation written down. Scores are means over
20 seeds, each played once per seat, against `random`, `step`, `plan:16` and
`greedy` in this order; equal strength is 1 / seats. The runs play 12,000
decisions per worker and iteration.

Runs of `duel2` and `duel3` from random weights, 300 minutes each, with parts
of the training taken out, each run made once: without the entropy reward and
the scaling, `duel3` stood at 0.90 and 0.90 against `step` and `plan:16`
after 85 minutes, the entropy fell from 1.8 to between 0.3 and 0.8, and the
last network waits and loses to the one of mid-run. Without the reward and
with every opponent drawn from the kept networks (uniformly; or by the
probability that it takes the most from the present network; or so with
records that fade), the training games of `duel3` came to a standstill: in
the last of these runs, 98% or more of them ended open at the round limit
from iteration 31 on, at a mean outcome of 0.50, and the scores against the
scripted agents moved without direction. With the reward at 0.002 and
unscaled advantages, at least 21% of the games were decided in every stretch
of 30 iterations; `duel3` stood at 0.90 and 0.90 after 85 minutes, fell to
0.66 and 0.49 at 207 minutes and stood at 0.88 and 0.82 at the end. That
form and the present one were then run once more each with another seed.
From its first evaluation at 0.8 or more against both on, the present form
stays at 0.69 or more against `step` and 0.75 or more against `plan:16` in
both of its runs (the run `base` is one of them); the other falls to 0.66 and
0.49 in one run and to 0.62 and 0.38 in the other.

| Run | Expectation | Result |
|---|---|---|
| Run `base`: `duel2` and `duel3`, 300 minutes from random weights (459 iterations, 244,058 games); `duel3` joins after iteration 42 | (1) `duel2` at 1.00, 0.50, 0.50. (2) `duel3` reaches 0.9 or more against `step` and `plan:16` within 240 minutes, and 0.5 or more against `greedy`. (3) From then on it stays at 0.5 less the 95% interval or more against the 3 | (1) Wrong as stated: `step` and `plan:16` do not win `duel2` as the first seat every time, so 0.50 is no ceiling. 1.00, 0.65 to 0.675, 0.575 and 0.625 at 8 of the 11 evaluations; 0.85, 0.45, 0.525, 0.55 at the lowest, iteration 410. (2) Confirmed after 146 minutes: 0.90, 0.90 and 0.625. (3) Confirmed at the 6 later evaluations: against `step` 0.90, 0.935, 0.90, then 0.775, 0.760, 0.694; against `plan:16` 0.751 to 0.925; against `greedy` 0.60 to 1.00 |
| Run `five`: branched from the run `base` at iteration 291 with `duel5` added; 642 iterations in 480 minutes (179,447 games, 23,585 of them on `duel5`) | (1) `duel5`, before any training on it, 0.9 or more against `random`. (2) `duel5` reaches 0.5 or more against `step` and `plan:16` within 2 hours of joining; against `greedy`, no expectation. (3) `duel3` at 0.5 less the 95% interval or more against `step`, `plan:16` and `greedy` at every evaluation | (1) Confirmed: `duel5` joined after iteration 292 at 0.928, 0.557, 0.415 and 0.303, most of the games open. (2) Confirmed after 30 minutes: 1.00, 0.888, 0.925, 0.870. At the 15 later evaluations 0.80 to 1.00 against `step`, 0.82 to 1.00 against `plan:16`, 0.51 to 0.99 against `greedy`; at the end 1.00, 1.00, 1.00, 0.987. (3) Confirmed: 0.675 to 0.975 against `step`, 0.675 to 0.95 against `plan:16`, 0.50 to 1.00 against `greedy`; at the end 1.00, 0.975, 0.925, 0.975. `duel2` at 0.975 or more, 0.58 to 0.70, 0.525 to 0.575, 0.55 to 0.625 |

From random weights and with no scripted agent in the training, the network
learns the 2-node and the 3-node scenario. A network trained on them begins
the 5-node scenario at 0.56 and 0.42 against `step` and `plan:16`, scores
0.89 and 0.93 after 30 minutes of it, and at the end of the run wins 119 of
its 120 games against the 3 scripted agents there, the other one open; the
3-node scenario is held meanwhile. The scenarios with 3 unit types and with 3
players, and the default game, are not run with this system yet.

In the run `base`, the fall at iteration 410 is the second seat's. On `duel2`,
once the first seat has recruited all its money, the network of iteration 410
recruits all its money and disbands every unit in the same turn; the network
of iteration 363 ends the turn with its units and wins all 20 games against
`random` as the second seat, where the later one loses 6. Both value the
position near 0. After the recruitment, the end of the turn has a probability
of 0.664 at iteration 363, of 0.109 at 410 beside 5 disbands of 0.146 to
0.262, and of 0.602 at 455. Where every action is followed by a loss against
the opponents of the training games, the advantages are near 0 and the update
gives the actions almost no preference; the entropy term draws their
probabilities together, and the agent takes the most likely of nearly equal
actions. Against the opponents of training nothing is lost by it: head to
head, the networks of iterations 410 and 363 score 0.500 on `duel2` and 0.476
on `duel3`. Against an agent that errs the position is not lost, and the
score falls. On `duel2` the first seat wins, so the second seat's whole game
is such a position. A scenario's score against the scripted agents therefore
rises and falls with a preference that the training holds weakly.

The falls of the run `five` between 2 evaluations are of 2 kinds. At
iteration 620, the first seat on `duel3` attacks earlier (its games against
`step` last 6.4 rounds, 16.6 at iteration 577) and loses 10 of 20 games to
`step`, while it scores 0.475 head to head against the network of iteration
577. At iteration 783, the second seat on `duel3` loses all 20 games to
`greedy` and 36 of 40 games to the network of iteration 743: with 15 units
against 4 it values the position 0.172, which the network of iteration 743
values 0.813, and it stays at home while `greedy` saves. Through those 40
iterations, the network's mean outcome in the training games against the
kept networks drawn stays between 0.49 and 0.92: they are drawn uniformly
from about 260, and a position of few units and large savings, as `greedy`
plays it, is not one that the network's own play makes. At the next
evaluation each fall is gone.

The kept networks of the run `five` at its 9 evaluations from iteration 620
on, each played against the one before it with 20 seeds, score 0.750, 0.725,
0.325, 0.100, 0.662, 0.598, 0.475, 0.425 on `duel3` and 0.600, 0.578, 0.163,
0.576, 0.813, 0.515, 0.791, 0.556 on `duel5`: 3 of the 16 steps of about 40
iterations lose clearly to the network before. On `duel5` the last network
scores 0.79 to 0.95 against each of the 7 networks up to iteration 872,
through 300 iterations in which the scores against `step` and `plan:16` stay
at 0.9 or more: there the scripted agents do not tell the networks apart, and
the network goes on growing stronger against its earlier selves. On `duel3`
the late networks are level, and the first seat wins most of their games.
The network of iteration 743 loses to that of iteration 702 on both scenarios
(0.325 and 0.163) while it scores 0.91 to 0.985 against the scripted agents:
the 2 measures show different falls.

The 4 indicators of the step to the next scenario (Training), read on `duel3`
with the kept networks of the run `base` after the run, 20 seeds each:

| Iteration | Score against `step` | Score against the network of the row before | Value loss of the update, all scenarios | Need of `duel3` | Value against `step`: distance from the outcome, and value less outcome |
|---|---|---|---|---|---|
| 51 | 0.589 | 0.462 (against iteration 42) | 0.331 | 0.167 | 0.304, +0.232 |
| 87 | 0.709 | 0.500 | 0.372 | 0.125 | 0.253, +0.146 |
| 126 | 0.832 | 0.500 | 0.398 | 0.137 | 0.230, +0.026 |
| 173 | 0.925 | 0.494 | 0.440 | 0.198 | 0.148, -0.130 |
| 221 | 0.900 | 0.510 | 0.380 | 0.199 | 0.209, -0.199 |
| 269 | 0.900 | 0.487 | 0.464 | 0.193 | 0.183, -0.098 |
| 316 | 0.935 | 0.738 | 0.381 | 0.166 | 0.185, -0.170 |
| 363 | 0.900 | 0.456 | 0.378 | 0.202 | 0.177, -0.122 |
| 410 | 0.775 | 0.476 | 0.442 | 0.128 | 0.262, -0.234 |
| 459 | 0.694 | 0.838 | 0.277 | 0.143 | 0.274, -0.003 |

While the scenario is learned, up to iteration 173, the value loss and the
need do not fall, and the network stays level with its earlier selves in
games that nearly all end open. The score against `step` rises, and the value
against `step` passes from above the outcomes to below them. Against
`greedy`, the value lies 0.392 above the outcomes at iteration 51, where the
score is 0.175. In the run `five` on `duel3`, the network of iteration 783
has its value 0.231 above its outcomes against `step` and 0.479 above them
against the network of iteration 743, to which it loses 36 of 40 games;
against `greedy` its value is 0.096 from the outcomes at a score of 0.500,
since it expects to lose as the second seat and does.

The steps of these 2 runs were not taken on the 4 indicators, which were
first read after them.
