import GameAPI from "../../src/lib/GameAPI";
import type {GameConfig} from "../../src/lib/GameAPI";
import type {Agent} from "../../src/ai/Agent";
import type {Random} from "../../src/ai/Random";
import {outcomes} from "../../src/ai/Outcome";
import {Position} from "../../src/ai/Position";

export interface GameResult {
  outcomes: number[];
  /** The winning seat, or null for a game that ended at the round limit. */
  winner: number | null;
  rounds: number;
}

export function resultOf(position: Position): GameResult {
  const state = position.state;
  const winner = position.api.getWinner();
  return {
    outcomes: outcomes(position.api, state),
    winner: winner === null ? null : state.players.findIndex(player => player.name === winner),
    rounds: state.turnCount,
  };
}

/** Plays a game to its end, each choice made by the agent in the decider's seat. */
export function playGame(config: GameConfig, agents: Agent[], random: Random): GameResult {
  const position = new Position(GameAPI.create(config));
  while (!position.over) position.playAll(agents[position.decider].choose(position, random));
  return resultOf(position);
}
