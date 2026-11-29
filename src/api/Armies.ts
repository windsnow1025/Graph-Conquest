/**
 * Armies and units as the API names them: an army of a player is one per node
 * and unit type, so the 2 name it within the player, and the owner's name
 * completes the identifier; units of an army are named by state and count.
 */
import type {ArmyId, ArmyData, BattleData, GameData, PlayerData, UnitData, UnitSelection} from "../lib/GameAPI";
import {BattlePhase} from "../lib/GameAPI";

/** The name of an army within its player: its node and unit type. */
export function keyOf(army: {location: string; unitType: string}): string {
  return `${army.location}|${army.unitType}`;
}

export function armyIdOf(owner: string, army: ArmyData): ArmyId {
  return {owner, location: army.location, unitType: army.unitType};
}

/** The name of an army in the game: its owner, node and unit type. */
export function keyOfId(armyId: ArmyId): string {
  return `${armyId.owner}|${armyId.location}|${armyId.unitType}`;
}

/** The units of an army that can still attack this turn. */
export function attackReady(army: ArmyData): UnitData[] {
  return army.units.filter(unit => unit.canAttack);
}

/** The units of an army that are in the current battle. */
export function battleUnits(army: ArmyData): UnitData[] {
  return army.units.filter(unit => unit.inBattle);
}

/** The state by which the API selects units: health, remaining moves and attack readiness. */
export type UnitState = Pick<UnitSelection, "currentHealth" | "remainingMoves" | "canAttack">;

export function stateKey(state: UnitState): string {
  return `${state.currentHealth}|${state.remainingMoves}|${state.canAttack}`;
}

export function sameState(a: UnitState, b: UnitState): boolean {
  return a.currentHealth === b.currentHealth && a.remainingMoves === b.remainingMoves && a.canAttack === b.canAttack;
}

/** Units as the API names them: one state and count per state, in order of first appearance. */
export function selectionsOf(units: UnitData[]): UnitSelection[] {
  const selections = new Map<string, UnitSelection>();
  for (const unit of units) {
    const key = stateKey(unit);
    const selection = selections.get(key);
    if (selection) selection.count++;
    else selections.set(key, {currentHealth: unit.currentHealth, remainingMoves: unit.remainingMoves, canAttack: unit.canAttack, count: 1});
  }
  return [...selections.values()];
}

/** The side of a battle that acts next: its player and its armies still in the battle. */
export function actingSide(battle: BattleData): {player: PlayerData; armies: ArmyData[]} {
  return battle.phase === BattlePhase.AttackerTurn
    ? {player: battle.attackerPlayer, armies: battle.attackerArmies}
    : {player: battle.defenderPlayer, armies: battle.defenderArmies};
}

/** The player who chooses next: in a battle, the side to act; otherwise, the player to move. */
export function deciderOf(state: GameData): PlayerData {
  return state.currentBattle ? actingSide(state.currentBattle).player : state.players[state.currentPlayerIndex];
}
