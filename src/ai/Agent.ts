import type {Action, Position} from "./Position";
import type {Random} from "./Random";

export interface Agent {
  name: string;
  /** The decider's next actions, to be played in order; the agent leaves the position as it is. */
  choose(position: Position, random: Random): Action[];
}
