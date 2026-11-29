import {useEffect, useEffectEvent} from "react";
import {abandonRequests, chooseActions} from "../ai";
import type {AgentName} from "../ai";
import type {Position} from "../ai/Position";

/**
 * The agents' play on the page's position. Agents play the seats from
 * `firstSeat` on. While `deciding` holds, the agent chooses for the decider
 * and the page plays its actions one at a time, until a player of another
 * seat decides or the game is over. `onPlayed` follows each action,
 * `onFailure` a failure of the play. A play that ends before its request is
 * answered abandons the request.
 */
export function useAgentsPlay(
  position: Position,
  deciding: boolean,
  firstSeat: number,
  agent: AgentName,
  onPlayed: () => void,
  onFailure: (error: unknown) => void,
): void {
  const played = useEffectEvent(onPlayed);
  const failed = useEffectEvent(onFailure);

  useEffect(() => {
    if (!deciding) return;
    let cancelled = false;
    const play = async () => {
      while (!position.over && position.decider >= firstSeat) {
        const actions = await chooseActions(position, agent);
        for (const action of actions) {
          // Yields to the page between actions
          await new Promise(resolve => setTimeout(resolve, 0));
          if (cancelled || position.over) return;
          position.play(action);
          played();
        }
      }
    };
    play().catch((error: unknown) => {
      if (!cancelled) failed(error);
    });
    return () => {
      cancelled = true;
      abandonRequests();
    };
  }, [position, deciding, firstSeat, agent]);
}
