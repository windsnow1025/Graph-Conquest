/**
 * The seeded games that exercise the core in the trace and the conformance
 * test (training/scripts/test/traceCore.ts, testAPI.ts): on the default game with
 * varied incomes and money, games of the random agent, which issues every kind
 * of command with arbitrary counts, and games in which the step and plan
 * agents play to win.
 */
import type {GameConfig} from "../../src/lib/GameAPI";
import type {Agent} from "../../src/ai/Agent";
import type {Random} from "../../src/ai/Random";
import {RandomAgent, StepAgent, planAgent} from "./reference/Agents";
import {scenarioOf} from "./Scenarios";
import {seededRandom} from "./Random";

export interface TraceGame {
  label: string;
  config: GameConfig;
  agents: Agent[];
  random: Random;
}

const Seed = 20261003;
const RandomGames = 16;
const Plan = planAgent("plan:4", 4);
const MixedGames: Agent[][] = [
  [StepAgent, RandomAgent, Plan],
  [Plan, StepAgent, RandomAgent],
  [RandomAgent, Plan, StepAgent],
  [StepAgent, Plan, Plan],
];

export function* traceGames(): Generator<TraceGame> {
  const random = seededRandom(Seed);
  const scenario = scenarioOf("default-varied");
  for (let game = 0; game < RandomGames; game++) {
    yield {label: `R${game}`, config: scenario.config(random), agents: [RandomAgent, RandomAgent, RandomAgent], random};
  }
  for (const [game, agents] of MixedGames.entries()) {
    yield {label: `M${game}`, config: scenario.config(random), agents, random};
  }
}
