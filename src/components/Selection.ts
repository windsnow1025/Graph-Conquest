/**
 * What a person has selected on the page, and what the page derives from it.
 * Units of an army or an attack are selected only while a person decides
 * outside a battle, and an allocation is drafted only while a person decides
 * in a battle.
 */
import type GameAPI from "../lib/GameAPI";
import type {ArmyData, ArmyId, ArmySelection, AttackAllocation, BattleData, GameData, UnitSelection} from "../lib/GameAPI";
import {keyOf, keyOfId, battleUnits, sameState, actingSide} from "../api/Armies";

/** The selection outside a battle: a node, units of an army of the player to move, or an attack on a node with the armies picked for it. */
export type Selection =
  | {type: "node"; location: string}
  | {type: "army"} & ArmySelection
  | {type: "attack"; target: string; attackers: ArmySelection[]};

/** The allocation that a person drafts in a battle: the army that attacks, its allocations so far, and the target whose count is being chosen. */
export interface AllocationDraft {
  armyId: ArmyId;
  allocations: AttackAllocation[];
  targetId: ArmyId | null;
}

/** The selection from which a turn starts: the mover's home while the mover owns it, otherwise the mover's only recruit node; none in a battle. */
export function defaultSelection(api: GameAPI): Selection | null {
  const state = api.getState();
  if (state.currentBattle) return null;
  const mover = state.players[state.currentPlayerIndex];
  if (state.nodeOwnership.get(mover.homeLocation) === mover) return {type: "node", location: mover.homeLocation};
  const locations = api.getRecruitLocations();
  return locations.length === 1 ? {type: "node", location: locations[0]} : null;
}

/** The army that a state holds under an identifier; undefined when its units have all left. */
export function findArmy(state: GameData, armyId: ArmyId): ArmyData | undefined {
  const owner = [...state.players, state.neutralPlayer].find(player => player.name === armyId.owner)!;
  return owner.armies.find(army => keyOf(army) === keyOf(armyId));
}

export function countOf(selections: UnitSelection[]): number {
  return selections.reduce((sum, selection) => sum + selection.count, 0);
}

/** The nodes that all the selected units can move to: the units of one state share their remaining moves. None when no unit is selected. */
export function destinationsOf(api: GameAPI, {armyId, selections}: ArmySelection): string[] {
  if (selections.length === 0) return [];
  return api.getMovableLocations(armyId).filter((location) => {
    const candidates = api.getMoveCandidates(armyId, location);
    return selections.every(selection => candidates.some(unit => sameState(unit, selection)));
  });
}

/** The units of the drafting army that the draft sends against no target. */
export function unallocated(battle: BattleData, draft: AllocationDraft): number {
  const army = actingSide(battle).armies.find(army => keyOf(army) === keyOf(draft.armyId))!;
  return battleUnits(army).length - draft.allocations.reduce((sum, allocation) => sum + allocation.count, 0);
}

/** The armies in the range of the drafting army that the draft has no allocation against. */
export function openTargets(api: GameAPI, draft: AllocationDraft): ArmyId[] {
  const allocated = new Set(draft.allocations.map(allocation => keyOfId(allocation.targetId)));
  return api.getTargetsInRange(draft.armyId).filter(targetId => !allocated.has(keyOfId(targetId)));
}
