/**
 * Checks the training path on the smallest scenario, from random weights:
 * games of the network against itself give samples, the trainer updates the
 * network on them, and the exported network, read by the TypeScript forward
 * pass, reproduces the trainer's outputs on its probe (checked at every load).
 * After a few iterations, the network must play better than it did: it beats
 * the random agent, its value loss has fallen, and its policy has become less
 * uniform.
 *
 * It also checks by examples the advantages and the shares of the decisions
 * that scenarios get; that the network compared with its value read plays as
 * the policy's agent does; that a game against a kept network records the
 * learner's decisions alone; and that the same network plays scenarios of
 * another map, player count and set of unit types, whose samples the trainer
 * takes together with the others and reports a value loss for each.
 *
 * Usage: npx tsx training/scripts/test/testTraining.ts
 */
import assert from "node:assert/strict";
import * as fs from "node:fs";
import {ActionSize, GlobalSize, NodeSize, TokenSize} from "../../../src/ai/Encoding";
import type {NetworkSpec} from "../../../src/ai/Network";
import {policyAgent} from "../../../src/ai/Policy";
import {limitResources} from "../../src/Resources";
import {scenarioOf} from "../../src/Scenarios";
import {compare, compareNetwork, describe, describeValue, seedRange} from "../../src/evaluation/Compare";
import {mean} from "../../src/evaluation/Stats";
import {estimates} from "../../src/learning/Advantage";
import {clearSamples, createRun, keepNetwork, loadNetwork, networkFile} from "../../src/learning/Run";
import {sharesOf} from "../../src/learning/Schedule";
import type {SelfPlayJob} from "../../src/learning/SelfPlay";
import {playSelfPlayJob} from "../../src/learning/SelfPlay";
import type {Training, Update} from "../../src/learning/Trainer";
import {createNetwork, train} from "../../src/learning/Trainer";
import {RandomAgent} from "../../src/reference/Agents";

const Scenario = "duel2";
const Spec: NetworkSpec = {nodeSize: NodeSize, globalSize: GlobalSize, tokenSize: TokenSize, actionSize: ActionSize, markSize: 8, hidden: 32, layers: 2};
const Iterations = 5;
const Decisions = 12000;
const Settings: Omit<Training, "seed"> = {epochs: 4, batchSize: 256, learningRate: 0.0003, clip: 0.2, valueWeight: 0.5, entropyWeight: 0.01, maxNorm: 0.5};
// Decisions of each of the later checks' games
const Few = 500;
const Seeds = 20;
// The score of the trained network against the random agent; equal strength is 0.5
const MinScore = 0.75;

function round(values: number[]): number[] {
  return values.map(value => Math.round(value * 1e6) / 1e6);
}

// 3 decisions, the first 2 in one turn, with lambda 0.5 and the outcome 1: the last advantage is 1 - 0.4, the one
// before -0.2 + 0.5 × 0.6 across the turn change, and the first 0.1 + 0.1 within the turn
const example = estimates([0.5, 0.6, 0.4], [0, 0, 2], 1, 0.5);
assert.deepEqual(round(example.map(estimate => estimate.advantage)), [0.2, 0.1, 0.6]);
assert.deepEqual(round(example.map(estimate => estimate.target)), [0.7, 0.7, 1]);

// A scenario's share of the decisions is its share of the needs; a scenario that has not played gets half
assert.deepEqual(round(sharesOf([0.1, 0.3])), [0.25, 0.75]);
assert.deepEqual(round(sharesOf([0.1, 0.3, null])), [0.125, 0.375, 0.5]);
assert.deepEqual(sharesOf([null]), [1]);

limitResources();
const dir = createRun(`test-training-${process.pid}`, {spec: Spec});
try {
  const scenario = scenarioOf(Scenario);
  const score = () => compare(scenario, policyAgent("network", loadNetwork(networkFile(dir))), RandomAgent, seedRange(Seeds));
  const job = (iteration: number, past: string[], pastShare: number): SelfPlayJob => ({
    type: "selfPlay", dir, worker: 0, scenarios: [{name: Scenario, index: 0, decisions: Decisions}], seed: iteration,
    network: networkFile(dir), past, poolSize: 8, pastShare, lambda: 0.95, sampleShare: 1,
  });

  createNetwork(dir, 1);
  const before = score();
  const updates: Update[] = [];
  for (let iteration = 1; iteration <= Iterations; iteration++) {
    clearSamples(dir);
    const played = playSelfPlayJob(job(iteration, [], 0));
    const [play] = played.scenarios;
    assert.ok(play.decisions >= Decisions && played.samples === play.decisions && play.pastGames === 0);
    updates.push(train(dir, {...Settings, seed: iteration}));
  }
  const after = score();
  const [first, last] = [updates[0], updates.at(-1)!];
  console.log(`${Iterations} iterations of ${Decisions} decisions on ${Scenario}: value loss ${first.valueLoss.toFixed(4)} to ${last.valueLoss.toFixed(4)}, entropy ${first.entropy.toFixed(3)} to ${last.entropy.toFixed(3)}`);
  console.log(`against the random agent, untrained: ${describe(before)}`);
  console.log(`against the random agent, trained:   ${describe(after)}`);
  assert.ok(last.valueLoss < first.valueLoss, "the value loss did not fall");
  assert.ok(last.entropy < first.entropy, "the policy's entropy did not fall");
  assert.ok(mean(after.scores) >= MinScore, `score below ${MinScore}`);

  // The network compared with its value read plays the same games, and its value at its turns is set against its outcomes
  const valued = compareNetwork(scenario, loadNetwork(networkFile(dir)), RandomAgent, seedRange(Seeds));
  assert.deepEqual(valued.scores, after.scores);
  assert.ok(valued.turns >= valued.games && valued.valueError >= Math.abs(valued.valueBias) && valued.valueError <= valued.turns);
  console.log(`against the random agent, its value: ${describeValue(valued)}`);

  // With a kept network in the other seat, only the learner's decisions are recorded: fewer per game than a game of itself gives
  clearSamples(dir);
  const few = (past: string[], pastShare: number) => playSelfPlayJob({...job(Iterations + 1, past, pastShare), scenarios: [{name: Scenario, index: 0, decisions: Few}]}).scenarios[0];
  const own = few([], 0);
  const against = few([keepNetwork(dir, Iterations)], 1);
  assert.ok(own.pastGames === 0 && against.pastGames === against.games);
  assert.ok(against.decisions / against.games < own.decisions / own.games);
  // The network that learned on 2 nodes with infantry reads 3 nodes, and 3 players with 3 unit types on 4 nodes
  const elsewhere = playSelfPlayJob({...job(Iterations + 1, [], 0), worker: 1, scenarios: [{name: "duel3", index: 1, decisions: Few}, {name: "tri4", index: 2, decisions: Few}]});
  assert.ok(elsewhere.scenarios.every(play => play.games > 0 && play.decisions >= Few));
  const accepted = train(dir, {...Settings, seed: Iterations + 1});
  assert.ok(Number.isFinite(accepted.valueLoss) && Number.isFinite(accepted.policyLoss));
  assert.ok(accepted.valueLosses.length === 3 && accepted.valueLosses.every(loss => loss !== null && Number.isFinite(loss)));
  console.log(`a game against a kept network gave ${(against.decisions / against.games).toFixed(1)} decisions, a game of the network against itself ${(own.decisions / own.games).toFixed(1)}`);
  console.log(`games on duel3 and tri4 gave ${elsewhere.samples} samples; the trainer accepted the samples of the 3 scenarios together`);
  console.log("Passed");
} finally {
  fs.rmSync(dir, {recursive: true});
}
