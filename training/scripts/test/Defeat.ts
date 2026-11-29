/**
 * A defeated player in a test game. The games of the tests rarely defeat a
 * player while it still holds armies, so a test marks one defeated: its armies
 * and nodes then are a passive defender's, as after the loss of its last
 * recruit node.
 */
import GameAPI from "../../../src/lib/GameAPI";
import type {GameData} from "../../../src/lib/GameAPI";

/** The game with its last player marked defeated; null where the mark does not fit: the player is to move, a battle is in progress, or a player is defeated already. */
export function withDefeat(api: GameAPI): GameAPI | null {
  const save = api.toJSON();
  if (save.currentPlayerIndex === save.players.length - 1 || save.currentBattle || save.players.some(player => player.defeated)) return null;
  save.players.at(-1)!.defeated = true;
  return GameAPI.fromJSON(save);
}

/** Whether the state is in a battle against a defeated player. */
export function inPassiveBattle(state: GameData): boolean {
  return state.currentBattle !== null && state.currentBattle.defenderPlayer.defeated;
}
