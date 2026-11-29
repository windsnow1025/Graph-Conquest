/**
 * The commands of the API as sequences of actions: the complete action set in
 * executable form. A command with several unit states, armies or targets
 * becomes actions of the counts offered, the largest first, in the command's
 * order, and the sequence leaves the game as the command does. The one
 * exception is a move that ends the game: its first action takes the node and
 * ends the game with the same winner, and the units of the later actions stay
 * behind.
 * training/scripts/test/testActions.ts compares the 2 ways on random commands.
 */
import type GameAPI from "../lib/GameAPI";
import type {ArmyId, ArmySelection, AttackAllocation, UnitData, UnitSelection, UnitType} from "../lib/GameAPI";
import {keyOf, attackReady, battleUnits, sameState, selectionsOf, actingSide} from "../api/Armies";
import type {Action, Position} from "./Position";
import {offeredAllocation, offeredCounts} from "./Position";

export type Command =
  | {type: "move"; armyId: ArmyId; selections: UnitSelection[]; to: string}
  | {type: "disband"; armyId: ArmyId; selections: UnitSelection[]}
  | {type: "recruit"; unitType: UnitType; location: string; count: number}
  | {type: "battle"; attackers: ArmySelection[]; target: string}
  | {type: "allocate"; armyId: ArmyId; allocations: AttackAllocation[]}
  | {type: "retreat"}
  | {type: "end"};

/** Issues the command to the API and returns its verdict. */
export function issue(api: GameAPI, command: Command): boolean {
  switch (command.type) {
    case "move":
      return api.moveUnits(command.armyId, command.selections, command.to);
    case "disband":
      return api.disbandUnits(command.armyId, command.selections);
    case "recruit":
      return api.recruit(command.unitType, command.location, command.count);
    case "battle":
      return api.startBattle(command.attackers, command.target);
    case "allocate":
      return api.allocateAttack(command.armyId, command.allocations);
    case "retreat":
      return api.retreat();
    case "end":
      return api.endTurn();
  }
}

/** The actions that make a command the rules accept, from a position without a draft. */
export function actionsOf(position: Position, command: Command): Action[] {
  const {api, state, mover} = position;
  const sizeIn = (units: UnitData[], selection: UnitSelection) => selectionsOf(units).find(group => sameState(group, selection))!.count;
  const armyOf = (armyId: ArmyId) => mover.armies.find(army => keyOf(army) === keyOf(armyId))!;
  switch (command.type) {
    case "move": {
      const candidates = api.getMoveCandidates(command.armyId, command.to);
      return command.selections.flatMap(selection => offeredCounts(selection.count, sizeIn(candidates, selection))
        .map((count): Action => ({type: "move", armyId: command.armyId, units: {...selection, count}, to: command.to})));
    }
    case "disband":
      return command.selections.flatMap(selection => offeredCounts(selection.count, sizeIn(armyOf(command.armyId).units, selection))
        .map((count): Action => ({type: "disband", armyId: command.armyId, units: {...selection, count}})));
    case "recruit":
      return offeredCounts(command.count, position.affordable(command.unitType))
        .map((count): Action => ({type: "recruit", location: command.location, unitType: command.unitType, count}));
    case "battle":
      return [
        ...command.attackers.flatMap(({armyId, selections}) => selections.flatMap(selection => offeredCounts(selection.count, sizeIn(attackReady(armyOf(armyId)), selection))
          .map((count): Action => ({type: "commit", target: command.target, armyId, units: {...selection, count}})))),
        {type: "launch"},
      ];
    case "allocate": {
      const army = actingSide(state.currentBattle!).armies.find(army => keyOf(army) === keyOf(command.armyId))!;
      let free = battleUnits(army).length;
      const actions: Action[] = [];
      for (const {targetId, count} of command.allocations) {
        const parts = offeredAllocation(count, free, api.getUnitsNeeded(command.armyId, targetId));
        for (const part of parts) actions.push({type: "allocate", armyId: command.armyId, targetId, count: part});
        free -= count;
      }
      return [...actions, {type: "strike", armyId: command.armyId}];
    }
    case "retreat":
    case "end":
      return [{type: command.type}];
  }
}
