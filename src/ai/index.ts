/**
 * The page's AI players: the agent of the published network (Policy.ts), and
 * the greedy agent. They choose in a worker (worker.ts), so the page's thread
 * never waits on an agent. A choice in progress cannot be interrupted, so a
 * request that is abandoned ends its worker, and the next request starts a
 * new one.
 */
import type {Action, Position} from "./Position";
import type {AgentName, Answer, Request} from "./worker";

export type {AgentName} from "./worker";

interface Pending {
  resolve: (actions: Action[]) => void;
  reject: (error: Error) => void;
}

let worker: Worker | null = null;
let requests = 0;
const pending = new Map<number, Pending>();

/** Ends the worker; the requests that it has not answered fail with the given error. */
function endWorker(error: Error): void {
  worker!.terminate();
  worker = null;
  for (const {reject} of pending.values()) reject(error);
  pending.clear();
}

function startWorker(): Worker {
  const started = new Worker(new URL("./worker.ts", import.meta.url), {type: "module"});
  started.addEventListener("message", ({data}: MessageEvent<Answer>) => {
    const {resolve, reject} = pending.get(data.id)!;
    pending.delete(data.id);
    if ("error" in data) reject(new Error(data.error));
    else resolve(data.actions);
  });
  // An error thrown in the worker carries its message; a worker whose script does not load carries none
  started.addEventListener("error", ({message}) => {
    endWorker(new Error(message ? `The agents' worker failed: ${message}` : "The agents' worker did not load"));
  });
  return started;
}

/** The actions that the agent chooses for the position's decider. */
export function chooseActions(position: Position, agent: AgentName): Promise<Action[]> {
  const request: Request = {id: ++requests, save: position.api.toJSON(), draft: position.draft, agent};
  worker ??= startWorker();
  worker.postMessage(request);
  return new Promise((resolve, reject) => pending.set(request.id, {resolve, reject}));
}

/** Abandons the requests without an answer: they fail, and their worker ends. */
export function abandonRequests(): void {
  if (pending.size > 0) endWorker(new Error("The request was abandoned"));
}
