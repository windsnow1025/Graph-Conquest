/**
 * The greedy agent: a one-step lookahead on the standing, a measure of income
 * and army size. A turn has 4 phases: army actions (moves and disbands),
 * battles, army actions again, recruiting. At every decision of its turn, the
 * agent tries each option on a copy of the game, lets the simple policy play
 * the later phases of the turn there (for a recruiting option, its next turn
 * too), and takes the option with the best standing. The simple policy takes
 * a move and a recruiting option by the standing right after it, and an
 * attack by the standing after the battle (fought by default strikes) and its
 * army actions that follow.
 *
 * The agent plays by commands (CommandAgent.ts). It fights its battle up to
 * the first decision of the defender; asked again when the battle comes back
 * to it, it fights on and then plays the phases from the first. As the
 * defender, it plays the default strike.
 */
import type GameAPI from "../lib/GameAPI";
import type {ArmyData, ArmyId, ArmySelection, AttackAllocation, GameData, UnitData, UnitStatsMap} from "../lib/GameAPI";
import {BattlePhase} from "../lib/GameAPI";
import {keyOf, armyIdOf, attackReady, battleUnits, selectionsOf} from "../api/Armies";
import type {Agent} from "./Agent";
import type {Command} from "./Commands";
import {issue} from "./Commands";
import {commandAgent} from "./CommandAgent";
import {Position} from "./Position";
import {defaultStrike, settle} from "./Settle";
import {totalOf} from "./Total";


/** What a game keeps from its start to its end. */
interface Game {
  names: string[];
  unitStatsMap: UnitStatsMap;
  interestRate: number;
}

function gameOf(state: GameData): Game {
  return {names: state.players.map(player => player.name), unitStatsMap: state.unitStatsMap, interestRate: state.interestRate};
}

type Finish = (api: GameAPI) => void;

const asItIs: Finish = () => {};

/**
 * The player's total (Total.ts) above the mean of the players' totals, times
 * the number of players: a whole number, so equal standings compare as equal.
 */
function standing(api: GameAPI, game: Game, player: number): number {
  const totals = game.names.map(name => totalOf(api, name, game.interestRate));
  return totals[player] * totals.length - totals.reduce((sum, total) => sum + total, 0);
}

/** Issues a command that the rules accept. */
function play(api: GameAPI, command: Command): void {
  if (!issue(api, command)) throw new Error(`The game rejected the command ${command.type}`);
}

/** Fights the battle in progress, if there is one, to its end by default strikes (Settle.ts). */
function fightOut(api: GameAPI): void {
  if (api.hasBattle()) settle(new Position(api));
}

/** The player's standing after the commands, the default end of a battle in progress, and the finish, on a copy of the game. */
function valueAfter(api: GameAPI, game: Game, player: number, commands: Command[], finish: Finish): number {
  const copy = api.fork();
  for (const command of commands) play(copy, command);
  fightOut(copy);
  finish(copy);
  return standing(copy, game, player);
}

/** The first of the options with the highest value, if that value is above the baseline. */
function bestAbove<Option>(options: Option[], baseline: number, valueOf: (option: Option) => number): Option | null {
  let best: Option | null = null;
  let bestValue = baseline;
  for (const option of options) {
    const value = valueOf(option);
    if (value > bestValue) {
      best = option;
      bestValue = value;
    }
  }
  return best;
}

/** The units by remaining moves and attack readiness, in ascending order of the moves with the attack-ready first; the units of a group differ in health alone. */
function groupsOf(units: UnitData[]): UnitData[][] {
  const groups = new Map<number, UnitData[]>();
  for (const unit of units) {
    const order = unit.remainingMoves * 2 + (unit.canAttack ? 0 : 1);
    const group = groups.get(order);
    if (group) group.push(unit);
    else groups.set(order, [unit]);
  }
  return [...groups.keys()].sort((a, b) => a - b).map(order => groups.get(order)!);
}

/** The given count of each group's units: the weakest first, or the healthiest first. */
function take(groups: UnitData[][], counts: number[], weakestFirst: boolean): UnitData[] {
  return groups.flatMap((group, g) => [...group]
    .sort((a, b) => (weakestFirst ? a.currentHealth - b.currentHealth : b.currentHealth - a.currentHealth))
    .slice(0, counts[g]));
}

/** The counts tried of a number of units: none, 1, 2, 4 and so on below the number, and the number itself. */
function levelsOf(size: number): number[] {
  const counts = [0];
  for (let count = 1; count < size; count *= 2) counts.push(count);
  if (size > 0) counts.push(size);
  return counts;
}

/**
 * The counts per group, not all zero, with the best value, and that value:
 * every combination of the groups' levels is tried, and the first of equal
 * values is kept.
 */
function bestCounts(groups: UnitData[][], valueOf: (counts: number[]) => number): {counts: number[]; value: number} {
  const levels = groups.map(group => levelsOf(group.length));
  const vectors = levels.reduce((product, groupLevels) => product * groupLevels.length, 1);
  const best: {counts: number[]; value: number} = {counts: [], value: -Infinity};
  const index = levels.map(() => 0);
  for (let vector = 0; vector < vectors; vector++) {
    const counts = levels.map((groupLevels, g) => groupLevels[index[g]]);
    if (counts.some(count => count > 0)) {
      const value = valueOf(counts);
      if (value > best.value) {
        best.counts = counts;
        best.value = value;
      }
    }
    for (let g = 0; g < levels.length && ++index[g] === levels[g].length; g++) index[g] = 0;
  }
  return best;
}

/**
 * A walk over a player's armies for a phase of army actions: each army acts
 * until it stops, an army that forms during the phase acts after the existing
 * ones, and an army that received units from an army already walked does not
 * act again. An army whose units have all left is forgotten, so an army that
 * forms again at its node acts as the new army it is.
 */
class ArmyWalk {
  private readonly api: GameAPI;
  private readonly player: number;
  private armies: ArmyData[];
  private readonly walked = new Set<string>();
  private index = 0;
  private current = "";

  constructor(api: GameAPI, player: number) {
    this.api = api;
    this.player = player;
    this.armies = api.getState().players[player].armies;
  }

  /** The next army to act; null when every army has acted. */
  next(): ArmyData | null {
    if (this.current !== "") {
      const last = this.armies.findIndex(army => keyOf(army) === this.current);
      if (last >= 0) this.index = last + 1;
      this.current = "";
    }
    for (; this.index < this.armies.length; this.index++) {
      const army = this.armies[this.index];
      const key = keyOf(army);
      if (this.walked.has(key)) continue;
      this.walked.add(key);
      this.current = key;
      return army;
    }
    return null;
  }

  /** After a command of the current army: the army as it now is; null when its units have all left. */
  acted(): ArmyData | null {
    this.armies = this.api.getState().players[this.player].armies;
    for (const key of this.walked) {
      if (!this.armies.some(army => keyOf(army) === key)) this.walked.delete(key);
    }
    const index = this.armies.findIndex(army => keyOf(army) === this.current);
    if (index < 0) return null;
    this.index = index;
    return this.armies[index];
  }
}

/** Lets each army of the player issue the commands that `choose` gives for it, until `choose` gives none or the game is over. */
function walkArmies(api: GameAPI, game: Game, player: number, choose: (armyId: ArmyId, army: ArmyData) => Command | null): void {
  const walk = new ArmyWalk(api, player);
  for (let first = walk.next(); first && !api.isGameOver(); first = walk.next()) {
    const armyId = armyIdOf(game.names[player], first);
    for (let army: ArmyData | null = first; army && !api.isGameOver(); army = walk.acted()) {
      const command = choose(armyId, army);
      if (!command) break;
      play(api, command);
    }
  }
}

function moveOf(armyId: ArmyId, units: UnitData[], to: string): Command {
  return {type: "move", armyId, selections: selectionsOf(units), to};
}

function disbandOf(armyId: ArmyId, units: UnitData[]): Command {
  return {type: "disband", armyId, selections: selectionsOf(units)};
}

/**
 * The simple policy's army actions: moves alone, since a disband never
 * raises the standing, of which the player's upkeep is a part. The standing reads node
 * ownership, so a move of a part of the units that reach a node is worth the
 * move of all of them, and only that one is tried.
 */
function simpleArmyActions(api: GameAPI, game: Game, player: number): void {
  walkArmies(api, game, player, armyId => {
    const moves = api.getMovableLocations(armyId).map(to => {
      const groups = groupsOf(api.getMoveCandidates(armyId, to));
      return moveOf(armyId, take(groups, groups.map(group => group.length), false), to);
    });
    return bestAbove(moves, standing(api, game, player), command => valueAfter(api, game, player, [command], asItIs));
  });
}

/** The agent's army actions: per destination the best counts to move, and the best counts to disband, each valued with the finish of the turn. */
function armyActions(api: GameAPI, game: Game, player: number, finish: Finish): void {
  walkArmies(api, game, player, (armyId, army) => {
    const searched = (groups: UnitData[][], weakestFirst: boolean, commandOf: (units: UnitData[]) => Command) => {
      const {counts, value} = bestCounts(groups, trial => valueAfter(api, game, player, [commandOf(take(groups, trial, weakestFirst))], finish));
      return {command: commandOf(take(groups, counts, weakestFirst)), value};
    };
    const options = [
      ...api.getMovableLocations(armyId).map(to => searched(groupsOf(api.getMoveCandidates(armyId, to)), false, units => moveOf(armyId, units, to))),
      searched(groupsOf(army.units), true, units => disbandOf(armyId, units)),
    ];
    const best = bestAbove(options, valueAfter(api, game, player, [], finish), option => option.value);
    return best && best.command;
  });
}

/** The player's armies in range of a node, in the player's army order. */
function armiesInRange(api: GameAPI, player: number, location: string): ArmyData[] {
  const inRange = new Set(api.getArmiesInRange(location).map(keyOf));
  return api.getState().players[player].armies.filter(army => inRange.has(keyOf(army)));
}

/** The armies with all of their attack-ready units. */
function allReady(owner: string, armies: ArmyData[]): ArmySelection[] {
  return armies.map(army => ({armyId: armyIdOf(owner, army), selections: selectionsOf(attackReady(army))}));
}

/**
 * The simple policy's battles: node by node, an attack with every army in
 * range is fought if it and the army actions after it improve the standing;
 * an army is left out if the battle without it leaves the standing no worse
 * than it is now.
 */
function simpleBattles(api: GameAPI, game: Game, player: number): void {
  const owner = game.names[player];
  const tried = new Set<string>();
  const next = () => [...api.getAttackableLocations()].find(location => !tried.has(location));
  for (let target = next(); target !== undefined; target = next()) {
    tried.add(target);
    const battleOf = (armies: ArmyData[]): Command => ({type: "battle", attackers: allReady(owner, armies), target});
    const inRange = armiesInRange(api, player, target);
    const before = standing(api, game, player);
    if (valueAfter(api, game, player, [battleOf(inRange)], copy => simpleArmyActions(copy, game, player)) <= before) continue;

    let attackers = inRange;
    for (const army of inRange) {
      if (attackers.length === 1) break;
      const without = attackers.filter(attacker => attacker !== army);
      if (valueAfter(api, game, player, [battleOf(without)], asItIs) >= before) attackers = without;
    }
    play(api, battleOf(attackers));
    fightOut(api);
  }
}

/**
 * The attackers of a node, chosen army by army: each step adds the army that,
 * at its best counts per group, gives the battle the best value; the choice
 * ends when no army is left or the battle of the chosen ones is worth more
 * than every addition.
 */
function chooseAttackers(api: GameAPI, game: Game, player: number, target: string, finish: Finish): ArmySelection[] {
  const owner = game.names[player];
  const valueOf = (attackers: ArmySelection[]) => valueAfter(api, game, player, [{type: "battle", attackers, target}], finish);
  const chosen: ArmySelection[] = [];
  const left = armiesInRange(api, player, target);
  while (left.length > 0) {
    const additions = left.map(army => {
      const groups = groupsOf(attackReady(army));
      const selectionOf = (counts: number[]): ArmySelection => ({armyId: armyIdOf(owner, army), selections: selectionsOf(take(groups, counts, false))});
      const {counts, value} = bestCounts(groups, trial => valueOf([...chosen, selectionOf(trial)]));
      return {selection: selectionOf(counts), value};
    });
    const best = additions.reduce((first, addition) => (addition.value > first.value ? addition : first));
    if (chosen.length > 0 && valueOf(chosen) > best.value) break;
    chosen.push(best.selection);
    left.splice(additions.indexOf(best), 1);
  }
  return chosen;
}

/**
 * The agent's strike with an army in its battle. Target by target in the
 * battle's order, the army either sends against the target a count of the
 * units needed to destroy it and goes on to the next target, or sends against
 * the target and every later one the units needed, as far as its units reach,
 * and stops: whichever strike has the best value. A strike is valued as it is
 * played, with no unit against the targets not yet reached.
 */
function strike(api: GameAPI, game: Game, player: number, army: ArmyData, finish: Finish): void {
  const armyId = armyIdOf(game.names[player], army);
  const targets = api.getTargetsInRange(armyId);
  const needed = targets.map(targetId => api.getUnitsNeeded(armyId, targetId));
  const valueOf = (allocations: AttackAllocation[]) => valueAfter(api, game, player, [{type: "allocate", armyId, allocations}], finish);

  let allocations: AttackAllocation[] = [];
  let free = battleUnits(army).length;
  for (let t = 0; t < targets.length && free > 0; t++) {
    const whole = [...allocations];
    let left = free;
    for (let u = t; u < targets.length && left > 0; u++) {
      const count = Math.min(needed[u], left);
      if (count > 0) whole.push({targetId: targets[u], count});
      left -= count;
    }
    const partial = levelsOf(needed[t]).filter(count => count <= free)
      .map(count => (count > 0 ? [...allocations, {targetId: targets[t], count}] : allocations));
    allocations = bestAbove([whole, ...partial], -Infinity, valueOf)!;
    if (allocations === whole) break;
    free = battleUnits(army).length - allocations.reduce((sum, allocation) => sum + allocation.count, 0);
  }
  play(api, {type: "allocate", armyId, allocations});
}

/**
 * Fights the agent's battle until it ends or its defender has to decide, and
 * returns whether it has ended. Before the first strike of a round, the agent
 * retreats if that is worth more than fighting on by default strikes.
 */
function fight(api: GameAPI, game: Game, player: number, finish: Finish): boolean {
  for (let battle = api.getState().currentBattle; battle; battle = api.getState().currentBattle) {
    if (battle.phase === BattlePhase.DefenderTurn) return false;
    if (battle.actedArmies.size === 0) {
      const retreat: Command = {type: "retreat"};
      if (valueAfter(api, game, player, [retreat], finish) > valueAfter(api, game, player, [], finish)) {
        play(api, retreat);
        return true;
      }
    }
    strike(api, game, player, battle.attackerArmies.find(army => api.canAct(armyIdOf(game.names[player], army)))!, finish);
  }
  return true;
}

/**
 * The agent's battles: while the attack of a node not yet attacked, with
 * every army in range, promises more than no attack, it attacks the most
 * promising node with the attackers it chooses. Returns whether no battle is
 * left to its defender.
 */
function battles(api: GameAPI, game: Game, player: number, finish: Finish): boolean {
  const owner = game.names[player];
  const fought = new Set<string>();
  for (;;) {
    const targets = [...api.getAttackableLocations()].filter(location => !fought.has(location));
    if (targets.length === 0) return true;
    const target = bestAbove(targets, valueAfter(api, game, player, [], finish), location =>
      valueAfter(api, game, player, [{type: "battle", attackers: allReady(owner, armiesInRange(api, player, location)), target: location}], finish));
    if (target === null) return true;
    fought.add(target);
    play(api, {type: "battle", attackers: chooseAttackers(api, game, player, target, finish), target});
    if (!fight(api, game, player, finish)) return false;
  }
}

/** Per recruit node and unit type, recruits the count up to the affordable one with the best value, if that is above the value of recruiting none. */
function recruit(api: GameAPI, game: Game, player: number, finish: Finish): void {
  for (const location of api.getRecruitLocations()) {
    for (const [unitType, stats] of Object.entries(game.unitStatsMap)) {
      const affordable = Math.floor(api.getMoney(game.names[player]) / stats.cost);
      if (affordable <= 0) continue;
      const options = levelsOf(affordable).filter(count => count > 0)
        .map((count): Command => ({type: "recruit", unitType, location, count}));
      const best = bestAbove(options, valueAfter(api, game, player, [], finish), option => valueAfter(api, game, player, [option], finish));
      if (best) play(api, best);
    }
  }
}

type Phase = (api: GameAPI, game: Game, player: number) => void;

// The phases of a turn by the simple policy
const SimplePhases: Phase[] = [
  simpleArmyActions,
  simpleBattles,
  simpleArmyActions,
  (api, game, player) => recruit(api, game, player, asItIs),
];

/** Finishes the player's turn by the simple policy from the given phase on, as far as the game is not over. */
function finishFrom(game: Game, player: number, phase: number): Finish {
  return api => {
    for (const simple of SimplePhases.slice(phase)) {
      if (api.isGameOver()) return;
      simple(api, game, player);
    }
  };
}

/** Ends the turn, lets every other player pass, and plays the player's next turn by the simple policy. */
function nextTurn(game: Game, player: number): Finish {
  return api => {
    do play(api, {type: "end"});
    while (!api.isGameOver() && api.getState().currentPlayerIndex !== player);
    finishFrom(game, player, 0)(api);
  };
}

/** The turn of the player to move, after the battle in progress if there is one. */
function playTurn(api: GameAPI): void {
  const state = api.getState();
  const player = state.currentPlayerIndex;
  const game = gameOf(state);
  // The first army actions are valued with the phases from the battles on, the battles with the phases after them,
  // and the second army actions with the recruiting
  const [fromBattles, afterBattles, fromRecruiting] = [1, 2, 3].map(phase => finishFrom(game, player, phase));

  if (state.currentBattle && !fight(api, game, player, afterBattles)) return;
  armyActions(api, game, player, fromBattles);
  if (api.isGameOver() || !battles(api, game, player, afterBattles)) return;
  armyActions(api, game, player, fromRecruiting);
  if (api.isGameOver()) return;
  recruit(api, game, player, nextTurn(game, player));
  play(api, {type: "end"});
}

const Turn = commandAgent("greedy", playTurn);

export const GreedyAgent: Agent = {
  ...Turn,
  choose: (position, random) => (position.state.currentBattle?.phase === BattlePhase.DefenderTurn ? defaultStrike(position) : Turn.choose(position, random)),
};
