/**
 * Checks that the agents keep the agent interface: every list of actions an
 * agent returns is not empty, each of its actions is decided by the player the
 * agent was asked for and is offered by the position when its turn comes, and
 * an agent that plays whole commands (step, plan and greedy) leaves no draft
 * open. A game loops forever on an empty list and stops on an action that is
 * not offered.
 *
 * On positions of these games without battle or draft, it also replays every
 * coarse option (training/src/reference/CoarseOptions.ts) on a copy, action by
 * action, each of which the copy must offer to the same player. An action that
 * ends the game ends its list.
 *
 * 4 constructed positions take the greedy agent where its games in this test
 * do not: a move of units in 2 states whose first action ends the game, an
 * army of 4 groups whose counts are searched in every combination, a battle
 * that it retreats from, and a battle in which the armies have struck out of
 * their order.
 *
 * A position that is rebuilt from its saved game and its draft, as the
 * page's worker rebuilds it, must be the same position: in a game of the
 * random agent, which leaves drafts open between its choices, every choice is
 * made on the rebuilt position, which must offer the position's actions and
 * give the position's encoding to every player.
 *
 * Usage: npx tsx training/scripts/test/testAgents.ts
 */
import assert from "node:assert/strict";
import GameAPI from "../../../src/lib/GameAPI";
import type {GameSave} from "../../../src/lib/GameAPI";
import type {Agent} from "../../../src/ai/Agent";
import {Encoder} from "../../../src/ai/Encoding";
import {GreedyAgent} from "../../../src/ai/Greedy";
import type {Action} from "../../../src/ai/Position";
import {Position, indexOfAction} from "../../../src/ai/Position";
import type {Random} from "../../../src/ai/Random";
import {scenarioOf} from "../../src/Scenarios";
import {seededRandom} from "../../src/Random";
import {RandomAgent, StepAgent, planAgent} from "../../src/reference/Agents";
import {coarseOptions} from "../../src/reference/CoarseOptions";

const Scenario = "default-varied";
// The coarse options of a position are replayed before every list of this interval
const OptionInterval = 5;
const Plan = planAgent("plan:4", 4);
// The agents that play whole commands
const Whole = new Set([StepAgent, Plan, GreedyAgent]);
// The greedy agent takes seconds per turn, so its games are cut short
const Games: [agents: Agent[], lists: number][] = [
  [[RandomAgent, StepAgent, Plan], 4000],
  [[StepAgent, Plan, RandomAgent], 4000],
  [[GreedyAgent, StepAgent, RandomAgent], 60],
  [[Plan, GreedyAgent, GreedyAgent], 60],
];
const SeedsPerGame = 3;

interface Counts {
  lists: number;
  actions: number;
  options: number;
}

/** Replays the coarse options of the position on copies and returns their number; a position in a battle or a draft has none. */
function checkOptions(position: Position): number {
  if (position.state.currentBattle || position.draft) return 0;
  const options = coarseOptions(position);
  for (const option of options) {
    const copy = position.fork();
    for (const action of option) {
      if (copy.over) break;
      assert.equal(copy.decider, position.decider, "an option holds an action that another player decides");
      indexOfAction(copy.families().flat(), action);
      copy.play(action);
    }
  }
  return options.length;
}

/** Asks the agent for the position's decider, plays its list on the position and returns the actions played. */
function checkList(position: Position, agent: Agent, random: Random): Action[] {
  const decider = position.decider;
  const actions = agent.choose(position, random);
  assert.ok(actions.length > 0, `${agent.name} returned no action`);
  const played: Action[] = [];
  for (const action of actions) {
    if (position.over) break;
    assert.equal(position.decider, decider, `${agent.name} returned an action that another player decides`);
    indexOfAction(position.families().flat(), action);
    position.play(action);
    played.push(action);
  }
  if (Whole.has(agent)) assert.equal(position.draft, null, `${agent.name} left a draft open`);
  return played;
}

/** Plays a game between the agents for at most the given number of lists and returns what was checked. */
function checkGame(agents: Agent[], seed: number, lists: number): Counts {
  const random = seededRandom(seed);
  const position = new Position(GameAPI.create(scenarioOf(Scenario).config(random)));
  const counts: Counts = {lists: 0, actions: 0, options: 0};
  while (!position.over && counts.lists < lists) {
    if (counts.lists % OptionInterval === 0) counts.options += checkOptions(position);
    counts.actions += checkList(position, agents[position.decider], random).length;
    counts.lists++;
  }
  return counts;
}

type Armies = GameSave["players"][number]["armies"];

const Ready = {inBattle: false, canAttack: true, remainingMoves: 1};

/** The first game of the scenario with the first player's armies replaced and the neutral garrisons of the given nodes set to the given numbers of units. */
function gameWith(scenario: string, armies: Armies, garrisons: Record<string, number>): GameAPI {
  const save = GameAPI.create(scenarioOf(scenario).config(seededRandom(1))).toJSON();
  save.players[0].armies = armies;
  for (const army of save.neutralPlayer.armies) {
    if (army.location in garrisons) army.units = Array.from({length: garrisons[army.location]}, () => ({...army.units[0]}));
  }
  save.neutralPlayer.armies = save.neutralPlayer.armies.filter(army => army.units.length > 0);
  return GameAPI.fromJSON(save);
}

/** The greedy agent's list in the game, played. */
function greedyList(api: GameAPI): Action[] {
  return checkList(new Position(api), GreedyAgent, seededRandom(1));
}

/** Beside the opponent's empty home in duel5, units in 2 states move in: the first action ends the game, and the list ends with it. */
function checkEndingMove(): void {
  const units = [10, 5, 5].map(currentHealth => ({...Ready, currentHealth}));
  const api = gameWith("duel5", [{unitType: "Infantry", location: "Node 3", units}], {"Node 3": 0});
  assert.deepEqual(greedyList(api).map(action => action.type), ["move"]);
  assert.equal(api.getWinner(), api.getState().players[0].name);
}

/** A cavalry army of 4 groups of 2 units on the default map: 81 combinations of counts. */
function checkCombinations(): void {
  const units = [1, 2].flatMap(remainingMoves => [true, false].flatMap(canAttack => [0, 1].map(() => ({inBattle: false, canAttack, remainingMoves, currentHealth: 20}))));
  const actions = greedyList(gameWith("default", [{unitType: "Cavalry", location: "Blue Home", units}], {}));
  assert.equal(actions.at(-1)!.type, "end");
}

/** 20 infantry in a battle against 60 neutral infantry in duel5: the agent retreats. */
function checkRetreat(): void {
  const units = Array.from({length: 20}, () => ({...Ready, currentHealth: 10}));
  const api = gameWith("duel5", [{unitType: "Infantry", location: "A Home", units}], {"Node 1": 60});
  const armyId = {owner: api.getState().players[0].name, location: "A Home", unitType: "Infantry"};
  assert.ok(api.startBattle([{armyId, selections: [{...Ready, currentHealth: 10, count: 20}]}], "Node 1"));
  assert.equal(greedyList(api)[0].type, "retreat");
}

/** 3 armies attack a neutral node on the default map, and the first and the third have struck when the agent is asked: it goes on with the second. */
function checkBattleOrder(): void {
  const health: Record<string, number> = {Infantry: 10, Archer: 10, Cavalry: 20};
  const armies = Object.entries(health).map(([unitType, currentHealth]) => ({
    unitType, location: "Blue Home", units: Array.from({length: 10}, () => ({...Ready, currentHealth})),
  }));
  const api = gameWith("default", armies, {"Blue to Center": 200});
  const owner = api.getState().players[0].name;
  const armyIds = armies.map(army => ({owner, location: army.location, unitType: army.unitType}));
  assert.ok(api.startBattle(armyIds.map(armyId => ({armyId, selections: [{...Ready, currentHealth: health[armyId.unitType], count: 10}]})), "Blue to Center"));
  for (const armyId of [armyIds[0], armyIds[2]]) {
    assert.ok(api.allocateAttack(armyId, [{targetId: api.getTargetsInRange(armyId)[0], count: 10}]));
  }
  const [first] = greedyList(api);
  assert.ok((first.type === "allocate" || first.type === "strike") && first.armyId.unitType === "Archer");
}

// The most choices of the game that is played through rebuilt positions
const RelayChoices = 3000;

/** Returns the number of choices made. */
function checkRebuild(): number {
  const random = seededRandom(1);
  const position = new Position(GameAPI.create(scenarioOf(Scenario).config(random)));
  let choices = 0;
  for (; choices < RelayChoices && !position.over; choices++) {
    const rebuilt = new Position(GameAPI.fromJSON(position.api.toJSON()), structuredClone(position.draft));
    assert.deepEqual(rebuilt.families(), position.families());
    position.state.players.forEach((_, player) => {
      assert.deepEqual(new Encoder(rebuilt, player).encoding, new Encoder(position, player).encoding);
    });
    position.playAll(RandomAgent.choose(rebuilt, random));
  }
  return choices;
}

for (const [agents, lists] of Games) {
  const totals: Counts = {lists: 0, actions: 0, options: 0};
  for (let seed = 1; seed <= SeedsPerGame; seed++) {
    const counts = checkGame(agents, seed, lists);
    totals.lists += counts.lists;
    totals.actions += counts.actions;
    totals.options += counts.options;
  }
  const names = agents.map(agent => agent.name).join(" ");
  console.log(`${names}: ${totals.lists} lists of ${totals.actions} actions kept the interface, ${totals.options} coarse options replayed`);
}
checkEndingMove();
checkCombinations();
checkRetreat();
checkBattleOrder();
console.log("The greedy agent kept the interface on the 4 constructed positions");
console.log(`${checkRebuild()} choices of a game were made on rebuilt positions, which offered the position's actions and gave its encodings`);
console.log("Passed");
