import type GameAPI from "../lib/GameAPI";
import type {GameData} from "../lib/GameAPI";
import {totalOf} from "./Total";

// The part of a game's result that the undefeated players divide by their totals (Total.ts); the rest is divided equally
const TotalShare = 0.5;

/**
 * The result of a finished game per player, summing to 1: a defeated player
 * gets 0 and the undefeated players divide 1, so a sole survivor gets 1 and a
 * game open at the round limit is worth less than a win to every player.
 */
export function outcomes(api: GameAPI, state: GameData): number[] {
  const totals = state.players.map(player => (player.defeated ? 0 : totalOf(api, player.name, state.interestRate)));
  const sum = totals.reduce((added, total) => added + total, 0);
  const active = state.players.filter(player => !player.defeated).length;
  return state.players.map((player, i) => {
    if (player.defeated) return 0;
    const share = sum > 0 ? totals[i] / sum : 1 / active;
    return (1 - TotalShare) / active + TotalShare * share;
  });
}
