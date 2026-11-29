/**
 * The coarse options of a position: the short sequences of actions that the
 * step and plan agents choose among. An option is a move, an attack up to its
 * launch, a recruitment, or the end of the turn. Every action of an option is
 * one the position offers when its turn comes; an action that ends the game
 * leaves the rest unplayed.
 *
 * The count of an option is one that the position offers: 1, 2, 4 and so on
 * below the number of units the option can take, or that number itself.
 */
import {keyOfId} from "../../../src/api/Armies";
import type {Action, Position} from "../../../src/ai/Position";

/**
 * The options of the families of one type, grouped by a key in the order of the families: per group the largest
 * actions of its families together, and per family each count alone.
 */
function optionsOf<Type extends Action["type"]>(
  families: Action[][], type: Type, keyOf: (action: Extract<Action, {type: Type}>) => string,
): Action[][] {
  const groups = new Map<string, Action[][]>();
  for (const family of families) {
    const whole = family.at(-1)!;
    if (whole.type !== type) continue;
    const key = keyOf(whole as Extract<Action, {type: Type}>);
    const group = groups.get(key);
    if (group) group.push(family);
    else groups.set(key, [family]);
  }
  return [...groups.values()].flatMap(group => [
    // With one family, its whole is the group's
    ...(group.length > 1 ? [group.map(family => family.at(-1)!)] : []),
    ...group.flatMap(family => family.map(action => [action])),
  ]);
}

/** Per army and destination, the move of every unit of the army that can reach the destination, and the moves of a count of the units in one state. */
function moves(families: Action[][]): Action[][] {
  return optionsOf(families, "move", action => `${keyOfId(action.armyId)}|${action.to}`);
}

/** Per node in range, the attack with every attack-ready unit in range, and the attacks with a count of the units in one state of one army. */
function attacks(families: Action[][]): Action[][] {
  return optionsOf(families, "commit", action => action.target).map(commits => [...commits, {type: "launch"}]);
}

/** Per recruit node and unit type, recruiting a count up to the affordable one. */
function recruits(families: Action[][]): Action[][] {
  return families.filter(family => family.at(-1)!.type === "recruit").flatMap(family => family.map(action => [action]));
}

/** The coarse options of the player to move in a position without battle or draft: moves, attacks, recruiting, and last "end". */
export function coarseOptions(position: Position): Action[][] {
  const families = position.families();
  return [...moves(families), ...attacks(families), ...recruits(families), [{type: "end"}]];
}
