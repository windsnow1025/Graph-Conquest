/**
 * Checks that the action set is complete and sound. It plays games of random
 * commands issued through the API, with arbitrary unit selections and counts
 * in arbitrary order; before each command, it replays the command on a copy
 * of the position as the sequence of actions that src/ai/Commands.ts gives,
 * each of which the position must offer, and compares the 2 games; where the
 * first action of a move ends the game, the winners are compared. At every
 * few positions, it also plays every offered action on a copy and settles it,
 * so an action that the engine rejects fails the test. In the 3-player games,
 * one player is marked defeated part of the way through (Defeat.ts), which
 * leaves its armies and nodes as a passive defender's. A constructed game
 * checks the move that ends the game with its first action.
 *
 * Usage: npx tsx training/scripts/test/testActions.ts
 */
import assert from "node:assert/strict";
import GameAPI from "../../../src/lib/GameAPI";
import type {AttackAllocation, UnitData, UnitSelection} from "../../../src/lib/GameAPI";
import {BattlePhase} from "../../../src/lib/GameAPI";
import {keyOf, armyIdOf, attackReady, battleUnits, selectionsOf, actingSide} from "../../../src/api/Armies";
import type {Random} from "../../../src/ai/Random";
import {pick} from "../../../src/ai/Random";
import {Position, indexOfAction} from "../../../src/ai/Position";
import type {Command} from "../../../src/ai/Commands";
import {actionsOf, issue} from "../../../src/ai/Commands";
import {settledAfter} from "../../../src/ai/Settle";
import {scenarioOf} from "../../src/Scenarios";
import {seededRandom, between} from "../../src/Random";
import {withDefeat, inPassiveBattle} from "./Defeat";

function shuffled<T>(items: T[], random: Random): T[] {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

/** A random non-empty part of the units: some of their states in random order, each with a random count. */
function randomSelections(units: UnitData[], random: Random): UnitSelection[] {
  const groups = selectionsOf(units);
  const chosen = groups.filter(() => random() < 0.6);
  return shuffled(chosen.length > 0 ? chosen : [pick(groups, random)], random).map(group => ({...group, count: between(random, 1, group.count)}));
}

function randomCommand(api: GameAPI, random: Random): Command {
  const state = api.getState();
  const battle = state.currentBattle;
  if (battle) {
    const side = actingSide(battle);
    if (battle.phase === BattlePhase.AttackerTurn && battle.actedArmies.size === 0 && random() < 0.1) return {type: "retreat"};
    const army = pick(side.armies.filter(army => api.canAct(armyIdOf(side.player.name, army))), random);
    const armyId = armyIdOf(side.player.name, army);
    let free = battleUnits(army).length;
    const allocations: AttackAllocation[] = [];
    for (const targetId of shuffled(api.getTargetsInRange(armyId), random)) {
      if (free === 0 || random() < 0.3) continue;
      const count = between(random, 1, free);
      allocations.push({targetId, count});
      free -= count;
    }
    return {type: "allocate", armyId, allocations};
  }

  const player = state.players[state.currentPlayerIndex];
  const commands: Command[] = [{type: "end"}];
  const movable = player.armies.map(army => armyIdOf(player.name, army)).filter(armyId => api.getMovableLocations(armyId).length > 0);
  for (let i = 0; i < 4 && movable.length > 0; i++) {
    const armyId = pick(movable, random);
    const to = pick(api.getMovableLocations(armyId), random);
    commands.push({type: "move", armyId, selections: randomSelections(api.getMoveCandidates(armyId, to), random), to});
  }
  const targets = [...api.getAttackableLocations()];
  for (let i = 0; i < 4 && targets.length > 0; i++) {
    const target = pick(targets, random);
    const inRange = api.getArmiesInRange(target).filter(() => random() < 0.7);
    const armyIds = inRange.length > 0 ? inRange : [pick(api.getArmiesInRange(target), random)];
    // The order of the attackers is the order of their armies in the battle
    commands.push({
      type: "battle",
      target,
      attackers: shuffled(armyIds, random).map(armyId => ({
        armyId,
        selections: randomSelections(attackReady(player.armies.find(army => keyOf(army) === keyOf(armyId))!), random),
      })),
    });
  }
  const position = new Position(api);
  for (const location of api.getRecruitLocations()) {
    for (const unitType of Object.keys(state.unitStatsMap)) {
      const affordable = position.affordable(unitType);
      if (affordable >= 1) commands.push({type: "recruit", unitType, location, count: between(random, 1, affordable)});
    }
  }
  if (player.armies.length > 0 && random() < 0.2) {
    const army = pick(player.armies, random);
    commands.push({type: "disband", armyId: armyIdOf(player.name, army), selections: randomSelections(army.units, random)});
  }
  return pick(commands, random);
}

// Every offered action is played at one position in this many
const SoundnessInterval = 4;
// The step from which a player is marked defeated in a 3-player game, as soon as the mark fits
const DefeatStep = 400;

/**
 * Issues the command to the game and replays it as actions on a copy; every
 * action must be offered, and the 2 games must be equal. Returns whether the
 * game ended before the last action: then the command is a move, and the
 * winners must be equal.
 */
function checkCommand(api: GameAPI, command: Command): boolean {
  const position = new Position(api.fork());
  const actions = actionsOf(position, command);
  let played = 0;
  while (played < actions.length && !position.over) {
    indexOfAction(position.families().flat(), actions[played]);
    position.play(actions[played++]);
  }
  assert.ok(issue(api, command), `rejected: ${JSON.stringify(command)}`);
  assert.equal(position.draft, null);
  if (played === actions.length) {
    assert.deepEqual(position.api.toJSON(), api.toJSON());
    return false;
  }
  assert.equal(command.type, "move");
  assert.ok(api.isGameOver());
  assert.equal(position.api.getWinner(), api.getWinner());
  return true;
}

function checkGame(scenarioName: string, seed: number, steps: number): Record<string, number> {
  const random = seededRandom(seed);
  let api = GameAPI.create(scenarioOf(scenarioName).config(random));
  const counts: Record<string, number> = {};
  let marked = api.getState().players.length !== 3;
  for (let step = 0; step < steps && !api.isGameOver(); step++) {
    if (!marked && step >= DefeatStep) {
      const defeated = withDefeat(api);
      if (defeated) {
        api = defeated;
        marked = true;
      }
    }
    if (inPassiveBattle(api.getState())) counts.passive = (counts.passive ?? 0) + 1;
    if (step % SoundnessInterval === 0) {
      const start = new Position(api);
      for (const action of start.families().flat()) {
        settledAfter(start, [action]);
        counts.offered = (counts.offered ?? 0) + 1;
      }
    }
    const command = randomCommand(api, random);
    if (checkCommand(api, command)) counts.ending = (counts.ending ?? 0) + 1;
    counts[command.type] = (counts[command.type] ?? 0) + 1;
  }
  return counts;
}

/** A duel5 game in which the first player stands beside the second player's empty home with units in 2 states, and moves them all in. */
function checkEndingMove(): void {
  const save = GameAPI.create(scenarioOf("duel5").config(seededRandom(1))).toJSON();
  const [first, second] = save.players;
  const beside = "Node 3";
  save.neutralPlayer.armies = save.neutralPlayer.armies.filter(army => army.location !== beside);
  const unit = {remainingMoves: 1, canAttack: true, inBattle: false};
  first.armies = [{unitType: "Infantry", location: beside, units: [{...unit, currentHealth: 10}, {...unit, currentHealth: 10}, {...unit, currentHealth: 5}]}];
  const api = GameAPI.fromJSON(save);
  const armyId = {owner: first.name, location: beside, unitType: "Infantry"};
  const selections = [{currentHealth: 10, remainingMoves: 1, canAttack: true, count: 2}, {currentHealth: 5, remainingMoves: 1, canAttack: true, count: 1}];
  assert.ok(checkCommand(api, {type: "move", armyId, selections, to: second.homeLocation}));
  assert.equal(api.getWinner(), first.name);
}

const Games: [scenario: string, steps: number][] = [["duel5", 2000], ["default-varied", 2000]];
const SeedsPerGame = 5;

const totals: Record<string, number> = {};
for (const [scenario, steps] of Games) {
  for (let seed = 1; seed <= SeedsPerGame; seed++) {
    for (const [type, count] of Object.entries(checkGame(scenario, seed, steps))) totals[type] = (totals[type] ?? 0) + count;
  }
}
checkEndingMove();
const {offered, ending, passive, ...commands} = totals;
assert.ok(passive > 0, "no battle against a defeated player");
console.log(`Commands replayed as actions with equal games: ${Object.entries(commands).map(([type, count]) => `${count} ${type}`).join(", ")}`);
console.log(`Moves whose first action ended the game, with the command's winner: ${(ending ?? 0) + 1}, one of them constructed`);
console.log(`Offered actions played and settled without a rejection: ${offered}`);
console.log(`Commands in a battle against a defeated player: ${passive}`);
