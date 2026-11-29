/**
 * An agent that plays by the API's commands. It plays on a copy of the
 * position's game, through an API that turns each command the game accepts
 * into the actions that make it (Commands.ts), and those actions are what the
 * agent returns. The commands must be the position's decider's: the play
 * ends where another player decides, and a command issued there throws.
 */
import type GameAPI from "../lib/GameAPI";
import type {Agent} from "./Agent";
import type {Action, Position} from "./Position";
import type {Command} from "./Commands";
import {actionsOf, issue} from "./Commands";

/** The commands of the API. */
export type Commands = Pick<GameAPI, "recruit" | "moveUnits" | "disbandUnits" | "startBattle" | "allocateAttack" | "retreat" | "endTurn">;

/** An API on a copy of the position's game, and the actions that make the commands it has accepted. */
function recording(position: Position): {api: GameAPI; actions: Action[]} {
  const copy = position.fork();
  const decider = position.decider;
  const actions: Action[] = [];
  const play = (command: Command): boolean => {
    if (!issue(copy.api.fork(), command)) return false;
    if (copy.decider !== decider) throw new Error(`The command ${command.type} is another player's decision`);
    for (const action of actionsOf(copy, command)) {
      // A move that takes the last opponent's last recruit node ends the game with its first action
      if (copy.over) break;
      copy.play(action);
      actions.push(action);
    }
    return true;
  };
  const commands: Commands = {
    recruit: (unitType, location, count) => play({type: "recruit", unitType, location, count}),
    moveUnits: (armyId, selections, to) => play({type: "move", armyId, selections, to}),
    disbandUnits: (armyId, selections) => play({type: "disband", armyId, selections}),
    startBattle: (attackers, target) => play({type: "battle", attackers, target}),
    allocateAttack: (armyId, allocations) => play({type: "allocate", armyId, allocations}),
    retreat: () => play({type: "retreat"}),
    endTurn: () => play({type: "end"}),
  };
  const api = new Proxy(copy.api, {get: (target, key) => (key in commands ? commands[key as keyof Commands] : Reflect.get(target, key) as unknown)});
  return {api, actions};
}

/** The agent whose actions make the commands that `play` issues for the position's decider. */
export function commandAgent(name: string, play: (api: GameAPI) => void): Agent {
  return {
    name,
    choose(position) {
      const {api, actions} = recording(position);
      play(api);
      return actions;
    },
  };
}
