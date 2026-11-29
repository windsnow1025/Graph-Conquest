/**
 * The game as a sequence of single choices. A position is the game together
 * with the command being drafted, at a point where one player, the decider,
 * chooses an action. The actions are complete: every command the rules accept
 * is reached by a sequence of them (Commands.ts, with the one case in which
 * the end state differs).
 *
 *   move, disband      a count of the units in one state of an army
 *   recruit            a count of a unit type at a recruit node
 *   commit, launch     commit adds a count of the attack-ready units in one
 *                      state of an army to the attack on a node; launch starts
 *                      the battle with the units committed
 *   allocate, strike   allocate adds a count of an army's units against one
 *                      target; strike attacks with the army's allocation,
 *                      which may be empty
 *   retreat, end
 *
 * A draft is a command under construction: commits form an attack draft until
 * the launch, allocations an allocation draft until the strike. In a battle,
 * the decider is the side to act, so a defender chooses its own allocations.
 * The counts offered of a number of units are 1, 2, 4, ..., a quarter, a half
 * and three quarters of the number, and the number itself; an allocation
 * offers the counts of the army's free units and those of the units that
 * destroy its target. Any count is the sum of a few actions.
 */
import type GameAPI from "../lib/GameAPI";
import type {ArmyData, ArmyId, ArmySelection, AttackAllocation, BattleData, GameData, PlayerData, UnitSelection, UnitType} from "../lib/GameAPI";
import {keyOf, keyOfId, armyIdOf, attackReady, battleUnits, sameState, selectionsOf, stateKey, actingSide, deciderOf} from "../api/Armies";

export type Action =
  | {type: "move"; armyId: ArmyId; units: UnitSelection; to: string}
  | {type: "disband"; armyId: ArmyId; units: UnitSelection}
  | {type: "recruit"; location: string; unitType: UnitType; count: number}
  | {type: "commit"; target: string; armyId: ArmyId; units: UnitSelection}
  | {type: "launch"}
  | {type: "allocate"; armyId: ArmyId; targetId: ArmyId; count: number}
  | {type: "strike"; armyId: ArmyId}
  | {type: "retreat"}
  | {type: "end"};

export type Draft =
  | {type: "attack"; target: string; attackers: ArmySelection[]}
  | {type: "allocation"; armyId: ArmyId; allocations: AttackAllocation[]};

/** The units an action takes; 0 for the actions without a count, which close a command or the turn. */
export function countOf(action: Action): number {
  switch (action.type) {
    case "move":
    case "disband":
    case "commit":
      return action.units.count;
    case "recruit":
    case "allocate":
      return action.count;
    default:
      return 0;
  }
}

/** The name of an action: 2 actions have the same name exactly when they are the same action. */
function keyOfAction(action: Action): string {
  switch (action.type) {
    case "move":
      return `move|${keyOfId(action.armyId)}|${stateKey(action.units)}|${action.units.count}|${action.to}`;
    case "disband":
      return `disband|${keyOfId(action.armyId)}|${stateKey(action.units)}|${action.units.count}`;
    case "recruit":
      return `recruit|${action.location}|${action.unitType}|${action.count}`;
    case "commit":
      return `commit|${action.target}|${keyOfId(action.armyId)}|${stateKey(action.units)}|${action.units.count}`;
    case "allocate":
      return `allocate|${keyOfId(action.armyId)}|${keyOfId(action.targetId)}|${action.count}`;
    case "strike":
      return `strike|${keyOfId(action.armyId)}`;
    default:
      return action.type;
  }
}

/** The place of an action among the actions a position offers. */
export function indexOfAction(offered: Action[], action: Action): number {
  const key = keyOfAction(action);
  const index = offered.findIndex(candidate => keyOfAction(candidate) === key);
  if (index < 0) throw new Error(`The position does not offer the action ${key}`);
  return index;
}

/** The decider's action where the families leave no choice; null where they leave one. */
export function forcedAction(families: Action[][]): Action | null {
  return families.length === 1 && families[0].length === 1 ? families[0][0] : null;
}

/** The counts offered of the given number of units, ascending: 1, 2, 4 and so on below it, and the number itself. */
function sizes(size: number): number[] {
  const counts: number[] = [];
  for (let count = 1; count < size; count *= 2) counts.push(count);
  if (size > 0) counts.push(size);
  return counts;
}

/** The counts offered for an allocation, ascending: those of the army's free units, and those of the units needed to destroy the target, as far as the free units cover them. */
function allocationSizes(free: number, needed: number): number[] {
  const counts = new Set([...sizes(free), ...sizes(needed).filter(count => count <= free)]);
  return [...counts].sort((a, b) => a - b);
}

/** A count as counts that are offered one after the other: each time the largest offered count within what is left, where `offered` gives the counts offered once some units are taken. */
function parts(count: number, offered: (taken: number) => number[]): number[] {
  const counts: number[] = [];
  let taken = 0;
  while (taken < count) {
    const part = offered(taken).findLast(size => size <= count - taken)!;
    counts.push(part);
    taken += part;
  }
  return counts;
}

/** A count of the given number of units as counts that are offered one after the other. */
export function offeredCounts(count: number, size: number): number[] {
  return parts(count, taken => sizes(size - taken));
}

/** A count of an army's free units against a target that the given number of units destroys, as counts that are offered one after the other. */
export function offeredAllocation(count: number, free: number, needed: number): number[] {
  return parts(count, taken => allocationSizes(free - taken, Math.max(needed - taken, 0)));
}

export class Position {
  readonly api: GameAPI;
  private pending: Draft | null;
  private current: GameData | null = null;

  /** The position of a game with the command being drafted in it, none for a game as it is saved. */
  constructor(api: GameAPI, draft: Draft | null = null) {
    this.api = api;
    this.pending = draft;
  }

  get state(): GameData {
    return this.current ??= this.api.getState();
  }

  get draft(): Draft | null {
    return this.pending;
  }

  get over(): boolean {
    return this.api.isGameOver();
  }

  /** The player to move. */
  get mover(): PlayerData {
    return this.state.players[this.state.currentPlayerIndex];
  }

  /** The seat of the player who chooses the next action. */
  get decider(): number {
    return this.state.players.indexOf(deciderOf(this.state));
  }

  /** The count of a unit type that the player to move can pay for. */
  affordable(unitType: UnitType): number {
    return Math.floor(this.mover.money / this.state.unitStatsMap[unitType].cost);
  }

  /** The units that the allocation draft sends against an army. */
  allocatedTo(targetId: ArmyId): number {
    if (this.pending?.type !== "allocation") return 0;
    return this.pending.allocations.find(allocation => keyOfId(allocation.targetId) === keyOfId(targetId))?.count ?? 0;
  }

  /** The units of an army in the battle that the allocation draft has not sent against a target. */
  unallocated(army: ArmyData): number {
    const allocated = this.pending?.type === "allocation" ? this.pending.allocations.reduce((sum, allocation) => sum + allocation.count, 0) : 0;
    return battleUnits(army).length - allocated;
  }

  /** The armies of the side to act in the battle that can attack now: the one whose allocation is drafted, or every one that has not acted. */
  armiesToAct(): ArmyData[] {
    const {player, armies} = actingSide(this.state.currentBattle!);
    const draft = this.pending?.type === "allocation" ? this.pending : null;
    return armies.filter(army => {
      const armyId = armyIdOf(player.name, army);
      return draft ? keyOfId(draft.armyId) === keyOfId(armyId) : this.api.canAct(armyId);
    });
  }

  /** The units that an army still has to send against a target to destroy it, beyond the allocation draft's. */
  neededAgainst(armyId: ArmyId, targetId: ArmyId): number {
    return Math.max(this.api.getUnitsNeeded(armyId, targetId) - this.allocatedTo(targetId), 0);
  }

  /** The decider's actions in families: the actions of a family differ only in their count, ascending; none when the game is over. */
  families(): Action[][] {
    if (this.over) return [];
    const state = this.state;
    if (state.currentBattle) return this.battleFamilies(state.currentBattle);
    if (this.pending?.type === "attack") return [...this.commitFamilies(this.pending.target), [{type: "launch"}]];

    const player = this.mover;
    const families: Action[][] = [];
    for (const army of player.armies) {
      const armyId = armyIdOf(player.name, army);
      for (const to of this.api.getMovableLocations(armyId)) {
        for (const units of selectionsOf(this.api.getMoveCandidates(armyId, to))) {
          families.push(sizes(units.count).map((count): Action => ({type: "move", armyId, units: {...units, count}, to})));
        }
      }
    }
    for (const target of this.api.getAttackableLocations()) families.push(...this.commitFamilies(target));
    for (const location of this.api.getRecruitLocations()) {
      for (const unitType of Object.keys(state.unitStatsMap)) {
        const affordable = this.affordable(unitType);
        if (affordable >= 1) families.push(sizes(affordable).map((count): Action => ({type: "recruit", location, unitType, count})));
      }
    }
    for (const army of player.armies) {
      const armyId = armyIdOf(player.name, army);
      for (const units of selectionsOf(army.units)) {
        families.push(sizes(units.count).map((count): Action => ({type: "disband", armyId, units: {...units, count}})));
      }
    }
    families.push([{type: "end"}]);
    return families;
  }

  play(action: Action): void {
    switch (action.type) {
      case "move":
        this.command(this.api.moveUnits(action.armyId, [action.units], action.to), action);
        return;
      case "disband":
        this.command(this.api.disbandUnits(action.armyId, [action.units]), action);
        return;
      case "recruit":
        this.command(this.api.recruit(action.unitType, action.location, action.count), action);
        return;
      case "commit":
        this.commit(action.target, action.armyId, action.units);
        return;
      case "launch": {
        const draft = this.pending;
        if (draft?.type !== "attack") throw new Error("Launch without an attack draft");
        this.pending = null;
        this.command(this.api.startBattle(draft.attackers, draft.target), action);
        return;
      }
      case "allocate":
        this.allocate(action.armyId, action.targetId, action.count);
        return;
      case "strike": {
        const draft = this.pending;
        if (draft !== null && (draft.type !== "allocation" || keyOfId(draft.armyId) !== keyOfId(action.armyId))) {
          throw new Error("Strike against the draft");
        }
        this.pending = null;
        this.command(this.api.allocateAttack(action.armyId, draft?.allocations ?? []), action);
        return;
      }
      case "retreat":
        this.command(this.api.retreat(), action);
        return;
      case "end":
        this.command(this.api.endTurn(), action);
    }
  }

  /** Plays the actions in order; an action that ends the game leaves the rest unplayed. */
  playAll(actions: Action[]): void {
    for (const action of actions) {
      if (this.over) return;
      this.play(action);
    }
  }

  fork(): Position {
    return new Position(this.api.fork(), structuredClone(this.pending));
  }

  private command(accepted: boolean, action: Action): void {
    if (this.pending !== null) throw new Error(`The action ${keyOfAction(action)} leaves a draft open`);
    if (!accepted) throw new Error(`The game rejected the action ${keyOfAction(action)}`);
    this.current = null;
  }

  private commit(target: string, armyId: ArmyId, units: UnitSelection): void {
    this.pending ??= {type: "attack", target, attackers: []};
    if (this.pending.type !== "attack" || this.pending.target !== target) throw new Error("Commit against the draft");
    let attacker = this.pending.attackers.find(attacker => keyOf(attacker.armyId) === keyOf(armyId));
    if (!attacker) {
      attacker = {armyId, selections: []};
      this.pending.attackers.push(attacker);
    }
    const selection = attacker.selections.find(selection => sameState(selection, units));
    if (selection) selection.count += units.count;
    else attacker.selections.push({...units});
  }

  private allocate(armyId: ArmyId, targetId: ArmyId, count: number): void {
    this.pending ??= {type: "allocation", armyId, allocations: []};
    if (this.pending.type !== "allocation" || keyOfId(this.pending.armyId) !== keyOfId(armyId)) throw new Error("Allocation against the draft");
    const allocation = this.pending.allocations.find(allocation => keyOfId(allocation.targetId) === keyOfId(targetId));
    if (allocation) allocation.count += count;
    else this.pending.allocations.push({targetId, count});
  }

  private commitFamilies(target: string): Action[][] {
    const player = this.mover;
    const inRange = new Set(this.api.getArmiesInRange(target).map(keyOf));
    const attackers = this.pending?.type === "attack" ? this.pending.attackers : [];
    const families: Action[][] = [];
    for (const army of player.armies) {
      if (!inRange.has(keyOf(army))) continue;
      const armyId = armyIdOf(player.name, army);
      const committed = attackers.find(attacker => keyOf(attacker.armyId) === keyOf(army))?.selections ?? [];
      for (const units of selectionsOf(attackReady(army))) {
        const free = units.count - (committed.find(selection => sameState(selection, units))?.count ?? 0);
        if (free >= 1) families.push(sizes(free).map((count): Action => ({type: "commit", target, armyId, units: {...units, count}})));
      }
    }
    return families;
  }

  private battleFamilies(battle: BattleData): Action[][] {
    const side = actingSide(battle);
    const families: Action[][] = [];
    for (const army of this.armiesToAct()) {
      const armyId = armyIdOf(side.player.name, army);
      const free = this.unallocated(army);
      if (free >= 1) {
        for (const targetId of this.api.getTargetsInRange(armyId)) {
          const counts = allocationSizes(free, this.neededAgainst(armyId, targetId));
          families.push(counts.map((count): Action => ({type: "allocate", armyId, targetId, count})));
        }
      }
      families.push([{type: "strike", armyId}]);
    }
    if (side.player === battle.attackerPlayer && this.pending === null && battle.actedArmies.size === 0) families.push([{type: "retreat"}]);
    return families;
  }
}
