/**
 * Deterministic behavior trace of the core, for comparing it before and after
 * a refactor. The script plays the seeded games of training/src/TraceGames.ts and
 * prints one line per turn: the money and unit count of every player and a
 * hash of the saved state. 2 runs print the same lines exactly when the
 * games are the same.
 *
 * Usage: npx tsx training/scripts/test/traceCore.ts > <file>
 */
import * as crypto from "node:crypto";
import GameAPI from "../../../src/lib/GameAPI";
import {Position} from "../../../src/ai/Position";
import {traceGames} from "../../src/TraceGames";

function turnLine(label: string, api: GameAPI, turn: number, player: number): string {
  const state = api.getState();
  const money = state.players.map(p => p.money).join(",");
  const units = state.players.map(p => p.armies.reduce((sum, army) => sum + army.units.length, 0)).join(",");
  const hash = crypto.createHash("md5").update(JSON.stringify(api.toJSON())).digest("hex").slice(0, 8);
  return `${label} T${turn} P${player} money=${money} units=${units} state=${hash}`;
}

for (const {label, config, agents, random} of traceGames()) {
  const position = new Position(GameAPI.create(config));
  while (!position.over) {
    const {turnCount: turn, currentPlayerIndex: player} = position.state;
    const inTurn = () => position.state.currentPlayerIndex === player && position.state.turnCount === turn;
    while (!position.over && inTurn()) position.playAll(agents[position.decider].choose(position, random));
    console.log(turnLine(label, position.api, turn, player));
  }
  console.log(`${label} END T${position.state.turnCount} winner=${position.api.getWinner() ?? "none"}`);
}
