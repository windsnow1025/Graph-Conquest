import {armyIdOf, actingSide} from "../api/Armies";
import type {Action, Position} from "./Position";

/**
 * The default strike: the side to act attacks with its next army, or
 * with the army whose allocation is being drafted, sending the units still
 * needed against its targets in the engine's order.
 */
export function defaultStrike(position: Position): Action[] {
  const army = position.armiesToAct()[0];
  const armyId = armyIdOf(actingSide(position.state.currentBattle!).player.name, army);

  const actions: Action[] = [];
  let free = position.unallocated(army);
  for (const targetId of position.api.getTargetsInRange(armyId)) {
    const count = Math.min(position.neededAgainst(armyId, targetId), free);
    if (count > 0) {
      actions.push({type: "allocate", armyId, targetId, count});
      free -= count;
    }
  }
  actions.push({type: "strike", armyId});
  return actions;
}

/** Closes the draft in its current state and fights the battle to its end by default strikes, which leaves the position without battle or draft. */
export function settle(position: Position): void {
  if (position.draft?.type === "attack") position.play({type: "launch"});
  while (position.state.currentBattle) {
    if (position.draft?.type === "allocation") position.play({type: "strike", armyId: position.draft.armyId});
    else position.playAll(defaultStrike(position));
  }
}

/** A copy of the position after the actions, settled. */
export function settledAfter(position: Position, actions: Action[]): Position {
  const fork = position.fork();
  fork.playAll(actions);
  settle(fork);
  return fork;
}
