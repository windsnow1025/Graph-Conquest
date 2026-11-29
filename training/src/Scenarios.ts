/**
 * Game configurations to train and evaluate on, from small to full size. A
 * scenario varies its configuration by a random source, so a seed names one
 * configuration.
 */
import type {GameConfig} from "../../src/lib/GameAPI";
import DefaultConfig from "../../src/lib/data/DefaultConfig";
import DefaultUnitStatsMap from "../../src/lib/data/DefaultUnitStatsMap";
import type {Random} from "../../src/ai/Random";
import {between} from "./Random";

export interface Scenario {
  name: string;
  config(random: Random): GameConfig;
}

/** 2 players at the ends of a line of nodes. A node between the homes has the more income the further it is from the nearer home. */
function duel(name: string, nodes: number, unitStatsMap: GameConfig["unitStatsMap"]): Scenario {
  const names = Array.from({length: nodes}, (_, i) => (i === 0 ? "A Home" : i === nodes - 1 ? "B Home" : `Node ${i}`));
  return {
    name,
    config: random => ({
      unitStatsMap,
      gameMap: {
        nodes: names.map((node, i) => {
          const fromHome = Math.min(i, nodes - 1 - i);
          return {name: node, data: fromHome === 0 ? {canRecruit: true, income: 5} : {canRecruit: false, income: between(random, 2, 2 + Math.min(fromHome, 2))}};
        }),
        edges: names.slice(1).map((node, i): [string, string] => [names[i], node]),
      },
      maxTurns: 30,
      maxArmyAttacks: 3,
      interestRate: 0.05,
      upkeepRate: 0.1,
      players: [
        {money: between(random, 8, 12), name: "A", homeLocation: "A Home"},
        {money: between(random, 8, 12), name: "B", homeLocation: "B Home"},
      ],
      neutralGarrison: {unitType: "Infantry", unitStats: DefaultUnitStatsMap.Infantry},
    }),
  };
}

/** 3 players around a center, with the 3 unit types: each home borders the center and, with passes, a node shared with each neighbor. */
function tri(name: string, passes: boolean): Scenario {
  const names = ["A", "B", "C"];
  const pass = (i: number) => `${names[i]} ${names[(i + 1) % 3]} Pass`;
  return {
    name,
    config: random => ({
      unitStatsMap: DefaultUnitStatsMap,
      gameMap: {
        nodes: [
          ...names.map(player => ({name: `${player} Home`, data: {canRecruit: true, income: 6}})),
          ...(passes ? names.map((_, i) => ({name: pass(i), data: {canRecruit: false, income: between(random, 2, 3)}})) : []),
          {name: "Center", data: {canRecruit: true, income: between(random, 3, 5)}},
        ],
        edges: names.flatMap((player, i): [string, string][] => [
          [`${player} Home`, "Center"],
          ...(passes ? [[`${player} Home`, pass(i)], [`${names[(i + 1) % 3]} Home`, pass(i)]] as [string, string][] : []),
        ]),
      },
      maxTurns: 30,
      maxArmyAttacks: 3,
      interestRate: 0.05,
      upkeepRate: 0.1,
      players: names.map(player => ({money: between(random, 15, 25), name: player, homeLocation: `${player} Home`})),
      neutralGarrison: {unitType: "Infantry", unitStats: DefaultUnitStatsMap.Infantry},
    }),
  };
}

const Infantry = {Infantry: DefaultUnitStatsMap.Infantry};

/**
 * The scenarios below the default game, each one step larger than the one before: a line of 2, 3 and 5 nodes with
 * infantry only, 5 nodes with the 3 unit types, then 3 players on 4 and on 7 nodes.
 */
const Small: Scenario[] = [
  duel("duel2", 2, Infantry),
  duel("duel3", 3, Infantry),
  duel("duel5", 5, Infantry),
  duel("duel5-mixed", 5, DefaultUnitStatsMap),
  tri("tri4", false),
  tri("tri7", true),
];

/** The default configuration, the same for every seed, so agents without a random choice play the same games on every seed. */
const Default: Scenario = {
  name: "default",
  config: () => DefaultConfig,
};

const Variation = 0.25;

function varied(random: Random, base: number): number {
  return between(random, Math.round(base * (1 - Variation)), Math.round(base * (1 + Variation)));
}

/** The default game with every node income, and with it the neutral garrison, and every starting money drawn from 0.75 to 1.25 times its default value, with the bounds rounded. */
const DefaultVaried: Scenario = {
  name: "default-varied",
  config: random => ({
    ...DefaultConfig,
    gameMap: {
      ...DefaultConfig.gameMap,
      nodes: DefaultConfig.gameMap.nodes.map(node => ({...node, data: {...node.data, income: varied(random, node.data.income)}})),
    },
    players: DefaultConfig.players.map(player => ({...player, money: varied(random, player.money)})),
  }),
};

const Scenarios: Record<string, Scenario> = Object.fromEntries([...Small, Default, DefaultVaried].map(scenario => [scenario.name, scenario]));

/** The largest number of edges on a shortest path between 2 nodes of the configuration's map. */
export function diameterOf(config: GameConfig): number {
  const near = new Map<string, string[]>(config.gameMap.nodes.map(node => [node.name, []]));
  for (const [a, b] of config.gameMap.edges) {
    near.get(a)!.push(b);
    near.get(b)!.push(a);
  }
  let diameter = 0;
  for (const from of near.keys()) {
    const distances = new Map([[from, 0]]);
    const reached = [from];
    for (const node of reached) {
      for (const next of near.get(node)!) {
        if (distances.has(next)) continue;
        distances.set(next, distances.get(node)! + 1);
        reached.push(next);
      }
    }
    diameter = Math.max(diameter, ...distances.values());
  }
  return diameter;
}

export function scenarioOf(name: string): Scenario {
  if (!Object.hasOwn(Scenarios, name)) throw new Error(`Unknown scenario ${name}; known: ${Object.keys(Scenarios).join(", ")}`);
  return Scenarios[name];
}
