/**
 * The network at a position: what it gives the position's decider, and the
 * agent that plays by it.
 */
import type {Agent} from "./Agent";
import type {ActionRows, Encoding} from "./Encoding";
import {Encoder} from "./Encoding";
import type {Network} from "./Network";
import {placeMarks} from "./Network";
import type {Action, Position} from "./Position";
import {forcedAction} from "./Position";

/** The position as the network read it, from the decider's perspective, and the network's outputs. */
export interface Reading {
  encoding: Encoding;
  actionRows: ActionRows;
  /** The decider's expected outcome. */
  value: number;
  /** One per action of the families, in their order; their softmax is the policy. */
  logits: Float32Array;
}

/** What the network gives the position's decider, who chooses among the actions of the families. */
export function read(position: Position, families: Action[][], network: Network, marks: Int32Array): Reading {
  const encoder = new Encoder(position, position.decider);
  const actionRows = encoder.actionRows(families);
  const {value, logits} = network.forward(encoder.encoding, marks, actionRows);
  return {encoding: encoder.encoding, actionRows, value, logits};
}

/** The most likely action of the network's policy at a position whose families leave a choice, and the value the network gives the position. */
export function mostLikely(position: Position, families: Action[][], network: Network): {action: Action; value: number} {
  const {value, logits} = read(position, families, network, placeMarks(position.state.gameMap.nodes.size));
  return {action: families.flat()[logits.indexOf(Math.max(...logits))], value};
}

/** The agent that plays the most likely action of the network's policy, one action at a time. */
export function policyAgent(name: string, network: Network): Agent {
  return {
    name,
    choose(position) {
      const families = position.families();
      return [forcedAction(families) ?? mostLikely(position, families, network).action];
    },
  };
}
