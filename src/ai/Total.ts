/**
 * A player's total, the measure of what a player holds: the node income, the
 * interest on the money, and the upkeep as the measure of the armies. The 3
 * are amounts of money per turn, by the rates of the rules. The greedy agent's
 * standing, the step and plan agents' value of a position, and the outcome of
 * an open game read it.
 */
import type GameAPI from "../lib/GameAPI";

export function totalOf(api: GameAPI, name: string, interestRate: number): number {
  return api.getNodeIncome(name) + Math.floor(api.getMoney(name) * interestRate) + api.getUpkeep(name);
}
