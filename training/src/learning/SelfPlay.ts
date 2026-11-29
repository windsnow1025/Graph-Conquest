/**
 * Games that produce training samples. The network plays every seat, each
 * action drawn from its policy, and every decision with a choice is recorded
 * with the value the network gave the position. When a game is over, each
 * decision gets its advantage and value target from the values after it and
 * the player's outcome (Advantage.ts). No scripted agent takes part: what the
 * network learns, it learns from its own games.
 *
 * In a share of the games, the network plays one seat and networks kept in the
 * run play the others, drawn uniformly from all of them, so that the network
 * answers every way of playing the run has produced and not its present play
 * alone; only the network's own decisions are recorded there.
 *
 * A worker plays each scenario it is given until the scenario's games hold the
 * decisions dealt to it (Schedule.ts).
 *
 * The nodes of a game carry marks drawn at random for the game, the same for
 * every seat (src/ai/Network.ts).
 *
 * Every recorded decision counts in the advantages of its game; a share of
 * them, drawn at random, become samples (trainNetwork.ts sets the share).
 */
import GameAPI from "../../../src/lib/GameAPI";
import type {GameConfig} from "../../../src/lib/GameAPI";
import type {Network} from "../../../src/ai/Network";
import type {Reading} from "../../../src/ai/Policy";
import {read} from "../../../src/ai/Policy";
import {Position, forcedAction} from "../../../src/ai/Position";
import type {Random} from "../../../src/ai/Random";
import {pick} from "../../../src/ai/Random";
import {resultOf} from "../Match";
import type {GameResult} from "../Match";
import {seededRandom} from "../Random";
import {scenarioOf} from "../Scenarios";
import {estimates} from "./Advantage";
import type {Sample} from "./Run";
import {SampleWriter, loadNetwork} from "./Run";

/** The games of one worker process in an iteration. */
export interface SelfPlayJob {
  type: "selfPlay";
  dir: string;
  worker: number;
  /** The scenarios to play, by name and by index among the run's scenarios, each with the decisions dealt to it: its games are played until they hold as many. */
  scenarios: {name: string; index: number; decisions: number}[];
  seed: number;
  /** The network's file. */
  network: string;
  /** The files of the networks kept in the run, the number of them that the worker draws, and the share of the games they play in. */
  past: string[];
  poolSize: number;
  pastShare: number;
  lambda: number;
  /** The share of the recorded decisions that become samples. */
  sampleShare: number;
}

/** What a worker played on a scenario. */
export interface ScenarioPlay {
  name: string;
  games: number;
  /** The decisions recorded. */
  decisions: number;
  /** The sizes of the decisions' advantages, summed. */
  advantageSize: number;
  /** The games' rounds, summed. */
  rounds: number;
  /** Games with a winner. */
  decided: number;
  /** The games against kept networks, and the network's outcomes in them, summed. */
  pastGames: number;
  pastOutcome: number;
}

export interface SelfPlayResult {
  scenarios: ScenarioPlay[];
  samples: number;
}

interface Seat {
  network: Network;
  /** Whether the seat's decisions become samples. */
  recorded: boolean;
}

/** A recorded decision. */
interface Step {
  reading: Reading;
  taken: number;
  logProbability: number;
  /** The turn of the game that the decision was made in. */
  turn: number;
}

/** A number of the items, different ones, in random order. */
function drawDistinct<T>(items: T[], count: number, random: Random): T[] {
  const drawn = [...items];
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(random() * (drawn.length - i));
    [drawn[i], drawn[j]] = [drawn[j], drawn[i]];
  }
  return drawn.slice(0, count);
}

/** Marks for the nodes of a game: different numbers below 2 to the power of the mark size, in random order. */
function randomMarks(nodes: number, markSize: number, random: Random): Int32Array {
  return Int32Array.from(drawDistinct(Array.from({length: 2 ** markSize}, (_, i) => i), nodes, random));
}

/** An action drawn from the softmax of the logits: its index, and the logarithm of its probability. */
function draw(logits: Float32Array, random: Random): {taken: number; logProbability: number} {
  const peak = Math.max(...logits);
  const weights = logits.map(logit => Math.exp(logit - peak));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  let left = random() * total;
  let taken = 0;
  while (taken < weights.length - 1 && left >= weights[taken]) left -= weights[taken++];
  return {taken, logProbability: logits[taken] - peak - Math.log(total)};
}

/** A game played: its samples, and the number of its recorded decisions with the summed sizes of their advantages. */
interface Played {
  samples: Sample[];
  decisions: number;
  advantageSize: number;
  result: GameResult;
}

function playGame(config: GameConfig, scenario: number, seats: Seat[], lambda: number, sampleShare: number, random: Random): Played {
  const position = new Position(GameAPI.create(config));
  const marks = randomMarks(config.gameMap.nodes.length, seats[0].network.spec.markSize, random);
  const steps: Step[][] = seats.map(() => []);
  while (!position.over) {
    const families = position.families();
    const forced = forcedAction(families);
    if (forced) {
      position.play(forced);
      continue;
    }
    const player = position.decider;
    const {turnCount, currentPlayerIndex} = position.state;
    const reading = read(position, families, seats[player].network, marks);
    const {taken, logProbability} = draw(reading.logits, random);
    if (seats[player].recorded) steps[player].push({reading, taken, logProbability, turn: turnCount * seats.length + currentPlayerIndex});
    position.play(families.flat()[taken]);
  }
  const result = resultOf(position);
  const played: Played = {samples: [], decisions: 0, advantageSize: 0, result};
  steps.forEach((own, player) => {
    const estimated = estimates(own.map(step => step.reading.value), own.map(step => step.turn), result.outcomes[player], lambda);
    own.forEach(({reading, taken, logProbability}, t) => {
      played.decisions++;
      played.advantageSize += Math.abs(estimated[t].advantage);
      if (random() < sampleShare) played.samples.push({encoding: reading.encoding, marks, actionRows: reading.actionRows, taken, logProbability, scenario, ...estimated[t]});
    });
  });
  return played;
}

/** Plays the job's games, writes their samples to the run directory, and returns what the games were like. */
export function playSelfPlayJob(job: SelfPlayJob): SelfPlayResult {
  const random = seededRandom(job.seed);
  const network = loadNetwork(job.network);
  const past = drawDistinct(job.past, Math.min(job.poolSize, job.past.length), random).map(loadNetwork);
  const writer = new SampleWriter(job.dir, job.worker);
  let samples = 0;
  const scenarios = job.scenarios.map(({name, index, decisions}): ScenarioPlay => {
    const scenario = scenarioOf(name);
    const play: ScenarioPlay = {name, games: 0, decisions: 0, advantageSize: 0, rounds: 0, decided: 0, pastGames: 0, pastOutcome: 0};
    while (play.decisions < decisions) {
      const config = scenario.config(random);
      const own = random() < job.pastShare ? Math.floor(random() * config.players.length) : null;
      const seats = config.players.map((_, seat): Seat => (
        own === null || seat === own ? {network, recorded: true} : {network: pick(past, random), recorded: false}
      ));
      const played = playGame(config, index, seats, job.lambda, job.sampleShare, random);
      writer.write(played.samples);
      samples += played.samples.length;
      play.games++;
      play.decisions += played.decisions;
      play.advantageSize += played.advantageSize;
      play.rounds += played.result.rounds;
      if (played.result.winner !== null) play.decided++;
      if (own !== null) {
        play.pastGames++;
        play.pastOutcome += played.result.outcomes[own];
      }
    }
    return play;
  });
  writer.close();
  return {scenarios, samples};
}
