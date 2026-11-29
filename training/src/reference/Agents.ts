/**
 * The scripted agents that evaluations and tests play against. No training
 * game has them: the network learns from its own games alone
 * (training/src/learning/SelfPlay.ts).
 */
import type {Agent} from "../../../src/ai/Agent";
import type {Random} from "../../../src/ai/Random";
import {pick} from "../../../src/ai/Random";
import type {Action, Position} from "../../../src/ai/Position";
import {defaultStrike, settle, settledAfter} from "../../../src/ai/Settle";
import {coarseOptions} from "./CoarseOptions";
import {heuristicValue} from "./Heuristic";

/** Uniform over the families of actions, then over the family's counts. */
export const RandomAgent: Agent = {
  name: "random",
  choose: (position, random) => [pick(pick(position.families(), random), random)],
};

/** One coarse option at a time by the heuristic value of the settled position it leads to; battles are fought by default strikes. */
export const StepAgent: Agent = {
  name: "step",
  choose(position) {
    if (position.state.currentBattle) return defaultStrike(position);
    const options = coarseOptions(position);
    const values = options.map(option => heuristicValue(settledAfter(position, option), position.decider));
    return options[values.indexOf(Math.max(...values))];
  },
};

/** Plays a random turn of coarse options on the position, each drawn uniformly from the options with the end of the turn among them, and returns it. */
function randomPlan(position: Position, random: Random): Action[][] {
  const plan: Action[][] = [];
  for (;;) {
    const option = pick(coarseOptions(position), random);
    position.playAll(option);
    settle(position);
    plan.push(option);
    if (option[0].type === "end" || position.over) return plan;
  }
}

/**
 * Whole turns of coarse options: plays random turns on copies of the position
 * and follows the one whose final position has the best heuristic value, as
 * far as its first battle; it plans anew after each battle, and battles are
 * fought by default strikes.
 */
export function planAgent(name: string, plans: number): Agent {
  return {
    name,
    choose(position, random) {
      if (position.state.currentBattle) return defaultStrike(position);
      const player = position.decider;
      let best: Action[][] = [];
      let bestValue = -Infinity;
      for (let i = 0; i < plans; i++) {
        const fork = position.fork();
        const plan = randomPlan(fork, random);
        const value = heuristicValue(fork, player);
        if (value > bestValue) {
          best = plan;
          bestValue = value;
        }
      }
      const battle = best.findIndex(option => option.at(-1)!.type === "launch");
      return best.slice(0, battle < 0 ? best.length : battle + 1).flat();
    },
  };
}
