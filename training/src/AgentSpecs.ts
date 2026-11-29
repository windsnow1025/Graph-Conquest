/**
 * Agents by name, as the scripts take them:
 *   network:<file>  the most likely action of the policy of the network of <file> (a network.json)
 *   random          uniform over the action families and their counts
 *   step            one coarse option at a time by the heuristic value
 *   plan:<plans>    the best of <plans> random turns of coarse options by the heuristic value
 *   greedy          one-step lookahead on income and army size (src/ai/Greedy.ts)
 */
import type {Agent} from "../../src/ai/Agent";
import {GreedyAgent} from "../../src/ai/Greedy";
import {policyAgent} from "../../src/ai/Policy";
import {loadNetwork} from "./learning/Run";
import {RandomAgent, StepAgent, planAgent} from "./reference/Agents";

export function createAgent(spec: string): Agent {
  const [kind, ...rest] = spec.split(":");
  switch (kind) {
    case "network":
      return policyAgent(spec, loadNetwork(rest.join(":")));
    case "random":
      return RandomAgent;
    case "step":
      return StepAgent;
    case "plan": {
      const plans = Number(rest[0]);
      if (!Number.isInteger(plans) || plans < 1) throw new Error(`Invalid count in agent ${spec}`);
      return planAgent(spec, plans);
    }
    case "greedy":
      return GreedyAgent;
    default:
      throw new Error(`Unknown agent: ${spec}`);
  }
}
