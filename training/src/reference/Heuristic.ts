import {outcomes} from "../../../src/ai/Outcome";
import type {Position} from "../../../src/ai/Position";
import {totalOf} from "../../../src/ai/Total";

/**
 * The value of a position to a player without learning: the outcome when the
 * game is over, otherwise the player's share of the undefeated players'
 * totals (src/ai/Total.ts).
 */
export function heuristicValue(position: Position, player: number): number {
  const {api, state} = position;
  if (position.over) return outcomes(api, state)[player];
  const totals = state.players.map(p => (p.defeated ? 0 : totalOf(api, p.name, state.interestRate)));
  return totals[player] / totals.reduce((sum, total) => sum + total, 0);
}
