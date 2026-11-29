/**
 * How much better than expected a player's game went from each of its
 * decisions on, estimated from the values the network gave the positions
 * (generalized advantage estimation, https://arxiv.org/abs/1506.02438, without
 * a discount, and with the weight falling per turn instead of per decision).
 *
 * A position's value is the player's expected outcome, so from one of the
 * player's decisions to the next the value changes by what the game brought
 * beyond expectation: step[t] = value[t + 1] - value[t], and the last step ends
 * at the game's outcome. The advantage of a decision is the weighted sum of the
 * steps from it on:
 *
 *   advantage[t] = step[t] + weight[t] × advantage[t + 1]
 *   weight[t]    = 1 when the next decision is in the same turn, else lambda
 *
 * With lambda 1 the advantage is the outcome less the value, which the errors
 * of later values do not reach and the chance of the whole rest of the game
 * does; with lambda 0 between turns it is the value at the next turn less the
 * value, the reverse. Within a turn the weight stays 1, since a turn is
 * answered only after its end: the positions inside it are told apart by what
 * follows the turn.
 *
 * The value target of a decision is its value plus its advantage, a weighted
 * mean of the later values and the outcome.
 */
export interface Estimate {
  advantage: number;
  target: number;
}

/** The estimates of a player's decisions in the order played, from their values, the turns they were made in, and the player's outcome. */
export function estimates(values: number[], turns: number[], outcome: number, lambda: number): Estimate[] {
  const estimated: Estimate[] = new Array<Estimate>(values.length);
  let advantage = 0;
  for (let t = values.length - 1; t >= 0; t--) {
    const last = t === values.length - 1;
    const step = (last ? outcome : values[t + 1]) - values[t];
    advantage = step + (last ? 0 : turns[t + 1] === turns[t] ? 1 : lambda) * advantage;
    estimated[t] = {advantage, target: values[t] + advantage};
  }
  return estimated;
}
