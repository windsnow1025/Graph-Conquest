/**
 * Trains the network by its own games. An iteration plays games on the run's
 * scenarios (training/src/learning/SelfPlay.ts) and updates the network on
 * them once (training/python). The update's passes over the samples take about
 * as long as the games: when they take longer, the next iteration trains on a
 * smaller share of its games' decisions, drawn at random.
 *
 * A run plays the scenarios given, and an iteration's decisions are dealt to
 * them by their needs (training/src/learning/Schedule.ts). A new run is given
 * one scenario; a run that exists is continued, on the scenarios it has or on
 * these and one more, which joins at once. When that step is taken is decided
 * outside this script, on what the evaluations report.
 *
 * An evaluation plays the network on every scenario the run has, on fixed
 * seeds, against the scripted agents, which play in evaluations only, and
 * against the network kept at the evaluation before; in those games it reads
 * the network's value against the outcomes.
 * Output: training/runs/<run>/ (training/src/learning/Run.ts).
 *
 * Usage: npx tsx training/scripts/trainNetwork.ts <run> <scenarios> <minutes> <decisions> <seeds>
 *   <scenarios>: names of training/src/Scenarios.ts in the order they joined, separated by commas: the scenarios the
 *                run has, or these and one more
 *   <minutes>:   time of playing and updating; the time of the evaluations is added
 *   <decisions>: decisions per worker and iteration
 *   <seeds>:     seeds per evaluation, scenario and opponent, 2 or more
 */
import {ActionSize, GlobalSize, NodeSize, TokenSize} from "../../src/ai/Encoding";
import type {NetworkSpec} from "../../src/ai/Network";
import {countOf, numberOf} from "../src/Arguments";
import {limitResources, Workers} from "../src/Resources";
import {diameterOf, scenarioOf} from "../src/Scenarios";
import {partSeed, seededRandom} from "../src/Random";
import {runJobs} from "../src/Jobs";
import {compareNetworkInParallel, describe, describeValue, seedRange} from "../src/evaluation/Compare";
import {mean} from "../src/evaluation/Stats";
import type {EvaluationEntry, OpponentEntry, ScenarioEntry} from "../src/learning/Run";
import {runExists, runDir, createRun, readLog, loadNetwork, keptNetwork, keptNetworks, networkFile, clearSamples, keepNetwork, keepState, appendLog} from "../src/learning/Run";
import {sharesOf} from "../src/learning/Schedule";
import type {SelfPlayJob, SelfPlayResult} from "../src/learning/SelfPlay";
import type {Training} from "../src/learning/Trainer";
import {createNetwork, train} from "../src/learning/Trainer";

// Network of a new run: as many graph layers as the default map is edges across; marks of 8 binary digits, for maps of up to 256 nodes
const Hidden = 64;
const Layers = 6;
const MarkSize = 8;

// Games: the weight of an advantage's later steps per turn change (training/src/learning/Advantage.ts); the share of
// the games against kept networks, of which a worker draws PoolSize per iteration; a network is kept at the start,
// every KeepInterval iterations and at every evaluation
const Lambda = 0.95;
const PastShare = 0.5;
const PoolSize = 8;
const KeepInterval = 3;

// Update (training/python/app/scripts/train_network.py). The rate is RateByWidth over the network's width: a step of
// Adam moves every weight by about the rate, and a unit sums as many weights as the network is wide
const RateByWidth = 0.0192;
const Update: Omit<Training, "seed" | "learningRate"> = {epochs: 4, batchSize: 256, clip: 0.2, valueWeight: 0.5, entropyWeight: 0.01, maxNorm: 0.5};

// Evaluation: the opponents, and the seconds of playing and updating after which a run without evaluation is evaluated
const Opponents = ["random", "step", "plan:16", "greedy"];
const EvaluationInterval = 30 * 60;

const Seed = 1;

const Usage = "Usage: npx tsx training/scripts/trainNetwork.ts <run> <scenarios> <minutes> <decisions> <seeds>";

async function main() {
  const [runName, scenarioNames, ...numbers] = process.argv.slice(2);
  if (scenarioNames === undefined) throw new Error(Usage);
  const scenarios = scenarioNames.split(",").map(scenarioOf);
  const budget = numberOf(numbers[0], "minutes", 0, Usage) * 60;
  const decisionsPerWorker = countOf(numbers[1], "decisions", 1, Usage);
  const evaluationSeeds = seedRange(countOf(numbers[2], "seeds", 2, Usage));
  limitResources();

  let iteration = 0, games = 0, seconds = 0;
  /** Per scenario the run has, in the order they joined: its need in every iteration it played in. */
  const needs = new Map<string, number[]>();
  /** Per scenario, the iteration of its last evaluation. */
  const evaluatedAt = new Map<string, number>();
  /** The iterations of the run's evaluations, ascending. */
  const evaluations: number[] = [];
  let dir: string;
  if (runExists(runName)) {
    dir = runDir(runName);
    for (const entry of readLog(dir)) {
      if ("evaluation" in entry) {
        evaluatedAt.set(entry.scenario, entry.iteration);
        if (evaluations.at(-1) !== entry.iteration) evaluations.push(entry.iteration);
      } else if ("joined" in entry) needs.set(entry.joined, []);
      else {
        ({iteration, games, seconds} = entry);
        for (const {name, need} of entry.scenarios) needs.get(name)!.push(need);
      }
    }
  } else {
    const spec: NetworkSpec = {nodeSize: NodeSize, globalSize: GlobalSize, tokenSize: TokenSize, actionSize: ActionSize, markSize: MarkSize, hidden: Hidden, layers: Layers};
    dir = createRun(runName, {spec});
    createNetwork(dir, Seed);
    keepNetwork(dir, 0);
  }
  const names = scenarios.map(scenario => scenario.name);
  const had = [...needs.keys()];
  if (had.some((name, i) => names[i] !== name) || names.length > had.length + 1) {
    throw new Error(had.length > 0 ? `The run has the scenarios ${had.join(",")}: the scenarios given are these, or these and one more` : "A new run takes one scenario");
  }
  // Along the edges, a node's state follows the nodes within as many edges as the network has graph layers
  const {layers, hidden} = loadNetwork(networkFile(dir)).spec;
  for (const scenario of scenarios) {
    const diameter = diameterOf(scenario.config(seededRandom(Seed)));
    if (diameter > layers) throw new Error(`The map of ${scenario.name} is ${diameter} edges across, the run's network has ${layers} graph layers`);
  }
  console.log(`Run ${dir}: ${names.join(", ")} from iteration ${iteration} with ${had.join(", ") || "none"}, ${Workers} workers, ${budget / 60} min`);

  /** Per scenario the run has, the decisions dealt to it less the decisions it played. */
  const account = new Map<string, number>(had.map(name => [name, 0]));

  /** Evaluates the network on the run's scenarios whose last evaluation was of an earlier network. */
  async function evaluate(): Promise<void> {
    const kept = keepNetwork(dir, iteration);
    keepState(dir, iteration);
    const before = evaluations.findLast(evaluated => evaluated < iteration);
    console.log(`\n[${seconds.toFixed(0)} s] iteration ${iteration}, ${games} games`);
    const against = async (name: string, opponent: string, called: string): Promise<OpponentEntry> => {
      const comparison = await compareNetworkInParallel(name, kept, opponent, evaluationSeeds);
      console.log(`  ${name} vs ${called}: ${describe(comparison)}, ${describeValue(comparison)}`);
      return {
        wins: comparison.wins, open: comparison.open, losses: comparison.losses, score: mean(comparison.scores),
        valueError: comparison.valueError / comparison.turns, valueBias: comparison.valueBias / comparison.turns,
      };
    };
    for (const name of needs.keys()) {
      if (evaluatedAt.get(name) === iteration) continue;
      const evaluation: EvaluationEntry["evaluation"] = {};
      for (const opponent of Opponents) evaluation[opponent] = await against(name, opponent, opponent);
      const previous = before === undefined ? null : {iteration: before, ...await against(name, `network:${keptNetwork(dir, before)}`, `the network of iteration ${before}`)};
      appendLog(dir, {iteration, games, seconds: Math.round(seconds), scenario: name, evaluation, previous});
      evaluatedAt.set(name, iteration);
    }
    if (evaluations.at(-1) !== iteration) evaluations.push(iteration);
  }

  // The scenario that joins is evaluated before any training on it, by the network that the run has
  const joining = names.at(had.length);
  if (joining !== undefined) {
    needs.set(joining, []);
    account.set(joining, 0);
    appendLog(dir, {iteration, seconds: Math.round(seconds), joined: joining});
    console.log(`[${seconds.toFixed(0)} s] iteration ${iteration}: ${joining} joins`);
    if (iteration > 0) await evaluate();
  }
  // Time spent on an update is time not spent on new games, and the worth of either is not known, so they get equal
  // parts: at worst, half of the time is spent on the lesser one. The trainer's start is not counted, since no share
  // of the decisions changes it
  let sampleShare = 1;
  const end = seconds + budget;
  let nextEvaluation = seconds + EvaluationInterval;
  while (seconds < end) {
    const start = Date.now();
    iteration++;
    clearSamples(dir);
    const joined = [...needs.keys()];
    const shares = sharesOf(joined.map(name => needs.get(name)!.at(-1) ?? null));
    // A scenario plays whole games against its account; while no account is positive, the next iteration's decisions are dealt as well
    do joined.forEach((name, i) => account.set(name, account.get(name)! + shares[i] * Workers * decisionsPerWorker));
    while (joined.every(name => account.get(name)! <= 0));
    const dealt = joined.filter(name => account.get(name)! > 0).map(name => ({name, index: joined.indexOf(name), decisions: account.get(name)! / Workers}));
    const results = await runJobs<SelfPlayResult>(Array.from({length: Workers}, (_, worker): SelfPlayJob => ({
      type: "selfPlay", dir, worker, scenarios: dealt, seed: partSeed(Seed, iteration, worker),
      network: networkFile(dir), past: keptNetworks(dir), poolSize: PoolSize, pastShare: PastShare, lambda: Lambda, sampleShare,
    })));
    const played = Date.now();
    const {valueLosses, ...update} = train(dir, {...Update, learningRate: RateByWidth / hidden, seed: Seed + iteration});
    const entries = dealt.map(({name, index}, i): ScenarioEntry => {
      const sum = (count: (play: SelfPlayResult["scenarios"][number]) => number) => results.reduce((total, result) => total + count(result.scenarios[i]), 0);
      const [count, decisions, pastGames] = [sum(play => play.games), sum(play => play.decisions), sum(play => play.pastGames)];
      return {
        name, share: shares[index], games: count, decisions, need: sum(play => play.advantageSize) / decisions, valueLoss: valueLosses[index] ?? null,
        meanRounds: sum(play => play.rounds) / count, decidedShare: sum(play => play.decided) / count,
        pastScore: pastGames > 0 ? sum(play => play.pastOutcome) / pastGames : null,
      };
    });
    for (const entry of entries) {
      games += entry.games;
      account.set(entry.name, account.get(entry.name)! - entry.decisions);
      needs.get(entry.name)!.push(entry.need);
    }

    if (iteration % KeepInterval === 0) keepNetwork(dir, iteration);
    seconds += (Date.now() - start) / 1000;
    appendLog(dir, {iteration, games, seconds: Math.round(seconds), scenarios: entries, samples: results.reduce((total, result) => total + result.samples, 0), sampleShare, ...update});
    console.log(`[${seconds.toFixed(0)} s] iteration ${iteration}: ` + entries.map(entry => `${entry.name} ${entry.games} games, need ${entry.need.toFixed(3)}`).join("; "));
    sampleShare = Math.min(1, sampleShare * (played - start) / 1000 / update.passSeconds);

    if (seconds >= nextEvaluation) {
      await evaluate();
      nextEvaluation = seconds + EvaluationInterval;
    }
  }
  await evaluate();
}

main().catch(error => { console.error(error); process.exit(1); });
