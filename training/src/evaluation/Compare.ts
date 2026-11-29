/**
 * Comparison of 2 agents on a scenario. Each seed names one configuration,
 * played once per seat with the candidate in that seat and the opponent in
 * every other, so both agents meet the same configurations from the same
 * seats. The score of a seed is the candidate's mean outcome over its games;
 * agents of equal strength score 1 / seats.
 *
 * A network as the candidate is also read for its value: at its first choice
 * in every turn of a game, the value it gives the position is set against the
 * outcome it gets in that game.
 */
import type {Agent} from "../../../src/ai/Agent";
import type {Network} from "../../../src/ai/Network";
import {mostLikely} from "../../../src/ai/Policy";
import {forcedAction} from "../../../src/ai/Position";
import type {Scenario} from "../Scenarios";
import type {GameResult} from "../Match";
import {playGame} from "../Match";
import {seededRandom, partSeed} from "../Random";
import {runJobs, deal} from "../Jobs";
import {meanInterval} from "./Stats";

export interface Comparison {
  seats: number;
  games: number;
  wins: number;
  /** Games in which the candidate was defeated. */
  losses: number;
  /** Games that the candidate reached the round limit in. */
  open: number;
  /** Per seed. */
  scores: number[];
  /** Rounds of the candidate's wins, summed. */
  winRounds: number;
}

/** The comparison of a network, with its value against its outcomes. */
export interface NetworkComparison extends Comparison {
  /** The network's first choices in the turns of its games. */
  turns: number;
  /** Over those choices, summed: the distance of the network's value from its outcome in the game, and the value less the outcome. */
  valueError: number;
  valueBias: number;
}

/** The comparison of the seeds by one worker process; the agents are named as AgentSpecs.ts names them. */
export interface CompareJob {
  type: "compare";
  scenario: string;
  candidate: string;
  opponent: string;
  seeds: number[];
}

/** The comparison of a network's file with an opponent, named as AgentSpecs.ts names it, on the seeds by one worker process. */
export interface CompareNetworkJob {
  type: "compareNetwork";
  scenario: string;
  network: string;
  opponent: string;
  seeds: number[];
}

/** Plays the comparison's games and hands each game's result to `played` with the candidate's seat. */
function play(scenario: Scenario, candidate: Agent, opponent: Agent, seeds: number[], played: (seat: number, result: GameResult) => void): Comparison {
  const comparison: Comparison = {seats: 0, games: 0, wins: 0, losses: 0, open: 0, scores: [], winRounds: 0};
  for (const seed of seeds) {
    const config = scenario.config(seededRandom(seed));
    const seats = config.players.length;
    let score = 0;
    for (let seat = 0; seat < seats; seat++) {
      const agents = config.players.map((_, i) => (i === seat ? candidate : opponent));
      const result = playGame(config, agents, seededRandom(partSeed(seed, seat)));
      played(seat, result);
      score += result.outcomes[seat] / seats;
      comparison.games++;
      if (result.winner === seat) {
        comparison.wins++;
        comparison.winRounds += result.rounds;
      } else if (result.outcomes[seat] === 0) comparison.losses++;
      else comparison.open++;
    }
    comparison.seats = seats;
    comparison.scores.push(score);
  }
  return comparison;
}

export function compare(scenario: Scenario, candidate: Agent, opponent: Agent, seeds: number[]): Comparison {
  return play(scenario, candidate, opponent, seeds, () => {});
}

/** The comparison of the network, playing the most likely action of its policy, with the opponent. */
export function compareNetwork(scenario: Scenario, network: Network, opponent: Agent, seeds: number[]): NetworkComparison {
  /** The values noted in the game in progress, and the turn of the last one. */
  let values: number[] = [];
  let noted = "";
  const candidate: Agent = {
    name: "network",
    choose(position) {
      const families = position.families();
      const forced = forcedAction(families);
      if (forced) return [forced];
      const {action, value} = mostLikely(position, families, network);
      const turn = `${position.state.turnCount}|${position.state.currentPlayerIndex}`;
      if (turn !== noted) values.push(value);
      noted = turn;
      return [action];
    },
  };
  const totals = {turns: 0, valueError: 0, valueBias: 0};
  const comparison = play(scenario, candidate, opponent, seeds, (seat, result) => {
    for (const value of values) {
      totals.valueError += Math.abs(value - result.outcomes[seat]);
      totals.valueBias += value - result.outcomes[seat];
    }
    totals.turns += values.length;
    values = [];
    noted = "";
  });
  return {...comparison, ...totals};
}

function sum<Part>(parts: Part[], count: (part: Part) => number): number {
  return parts.reduce((total, part) => total + count(part), 0);
}

function merged(parts: Comparison[]): Comparison {
  return {
    seats: parts[0].seats,
    games: sum(parts, part => part.games),
    wins: sum(parts, part => part.wins),
    losses: sum(parts, part => part.losses),
    open: sum(parts, part => part.open),
    scores: parts.flatMap(part => part.scores),
    winRounds: sum(parts, part => part.winRounds),
  };
}

/** The comparison with the seeds dealt to the worker processes. */
export async function compareInParallel(scenario: string, candidate: string, opponent: string, seeds: number[]): Promise<Comparison> {
  return merged(await runJobs<Comparison>(deal(seeds).map((seeds): CompareJob => ({type: "compare", scenario, candidate, opponent, seeds}))));
}

/** The comparison of a network with the seeds dealt to the worker processes. */
export async function compareNetworkInParallel(scenario: string, network: string, opponent: string, seeds: number[]): Promise<NetworkComparison> {
  const parts = await runJobs<NetworkComparison>(deal(seeds).map((seeds): CompareNetworkJob => ({type: "compareNetwork", scenario, network, opponent, seeds})));
  return {...merged(parts), turns: sum(parts, part => part.turns), valueError: sum(parts, part => part.valueError), valueBias: sum(parts, part => part.valueBias)};
}

export function describe(comparison: Comparison): string {
  const {mean, margin} = meanInterval(comparison.scores);
  const winRound = comparison.wins > 0 ? (comparison.winRounds / comparison.wins).toFixed(1) : "-";
  return `${comparison.wins}W ${comparison.open}O ${comparison.losses}L of ${comparison.games}, ` +
    `score ${mean.toFixed(3)} ±${margin.toFixed(3)} (equal strength ${(1 / comparison.seats).toFixed(3)}), win round ${winRound}`;
}

/** The network's value against its outcomes, as means over its noted choices. */
export function describeValue(comparison: NetworkComparison): string {
  return `value error ${(comparison.valueError / comparison.turns).toFixed(3)}, value less outcome ${(comparison.valueBias / comparison.turns).toFixed(3)}`;
}

export function seedRange(count: number): number[] {
  return Array.from({length: count}, (_, i) => i + 1);
}
