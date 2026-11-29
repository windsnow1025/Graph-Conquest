/**
 * The worker of the page's AI players. For a position (a saved game and the
 * command being drafted in it) and the name of an agent, it answers with the
 * actions that the agent chooses for the position's decider, or with the
 * message of the failure.
 */
import GameAPI from "../lib/GameAPI";
import type {GameSave} from "../lib/GameAPI";
import type {Agent} from "./Agent";
import {GreedyAgent} from "./Greedy";
import {networkOf} from "./Network";
import type {NetworkFile} from "./Network";
import {policyAgent} from "./Policy";
import type {Action, Draft} from "./Position";
import {Position} from "./Position";

export type AgentName = "network" | "greedy";

export interface Request {
  id: number;
  save: GameSave;
  draft: Draft | null;
  agent: AgentName;
}

export type Answer = {id: number; actions: Action[]} | {id: number; error: string};

const NetworkUrl = "/model/network.json";

let loading: Promise<Agent> | null = null;

/** The agent of the published network, loaded once; a failed load is retried on the next request. */
function networkAgent(): Promise<Agent> {
  if (!loading) {
    loading = fetchAgent().catch((error: unknown) => {
      loading = null;
      throw error;
    });
  }
  return loading;
}

async function fetchAgent(): Promise<Agent> {
  const response = await fetch(NetworkUrl);
  if (!response.ok) throw new Error(`${NetworkUrl}: ${response.status} ${response.statusText}`);
  return policyAgent("network", networkOf(await response.json() as NetworkFile));
}

async function answer({id, save, draft, agent}: Request): Promise<Answer> {
  try {
    const chosen = agent === "greedy" ? GreedyAgent : await networkAgent();
    return {id, actions: chosen.choose(new Position(GameAPI.fromJSON(save), draft), Math.random)};
  } catch (error) {
    return {id, error: error instanceof Error ? error.message : String(error)};
  }
}

addEventListener("message", (event: MessageEvent<Request>) => {
  void answer(event.data).then(result => postMessage(result));
});
