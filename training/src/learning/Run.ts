/**
 * A training run: training/runs/<name>/
 *   meta.json                 the network spec (RunMeta)
 *   samples/<w>.samples.f32   the samples of worker w in the latest iteration: float32, per sample its
 *                             node, edge, token and action counts, the index of the action taken, the
 *                             logarithm of its probability, its value target, its advantage, the index of
 *                             its scenario, and the global row
 *   samples/<w>.nodes.f32     per node its mark and its row, in sample order
 *   samples/<w>.edges.f32     per edge a node and one of its neighbors, counted within the sample
 *   samples/<w>.tokens.f32    per token its node and its row
 *   samples/<w>.actions.f32   per action its references and its row
 *   checkpoint.pt             the trainer's model and optimizer state
 *   network.json              the current network (NetworkFile)
 *   kept/<n>.json             networks kept during the run, <n> the iteration
 *   kept/<n>.pt               the trainer's state beside a kept network
 *   log.jsonl                 one line per iteration, per evaluation and per scenario that joins (LogEntry)
 * An update learns from the games of the network it changes, so samples/ holds one iteration.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import {fileURLToPath} from "node:url";
import type {ActionRows, Encoding} from "../../../src/ai/Encoding";
import {ActionReferences, ActionSize, NodeSize, TokenSize} from "../../../src/ai/Encoding";
import {networkOf} from "../../../src/ai/Network";
import type {Network, NetworkFile, NetworkSpec} from "../../../src/ai/Network";
import type {Estimate} from "./Advantage";

const RunsDir = fileURLToPath(new URL("../../runs", import.meta.url));

export interface RunMeta {
  spec: NetworkSpec;
}

/** A decision of a game: the position as the network read it, the action taken, and what the game says about it. */
export interface Sample extends Estimate {
  encoding: Encoding;
  /** Per node. */
  marks: Int32Array;
  actionRows: ActionRows;
  /** The index of the action taken among the action rows. */
  taken: number;
  /** The logarithm of the probability that the policy gave the action taken. */
  logProbability: number;
  /** The index of the game's scenario among the run's scenarios. */
  scenario: number;
}

/** What an iteration played on a scenario. */
export interface ScenarioEntry {
  name: string;
  /** The share of the iteration's decisions dealt to the scenario. */
  share: number;
  games: number;
  decisions: number;
  /** The mean size of the decisions' advantages (Schedule.ts). */
  need: number;
  /** The update's mean value loss on the scenario's samples; null without a sample of it. */
  valueLoss: number | null;
  /** Rounds per game. */
  meanRounds: number;
  /** The share of the games with a winner. */
  decidedShare: number;
  /** The network's mean outcome in its games against kept networks; null without such a game. */
  pastScore: number | null;
}

export interface IterationEntry {
  iteration: number;
  games: number;
  seconds: number;
  /** The scenarios that played in the iteration. */
  scenarios: ScenarioEntry[];
  samples: number;
  /** The share of the games' decisions that became samples. */
  sampleShare: number;
  valueLoss: number;
  policyLoss: number;
  /** The policy's mean entropy over the samples, in nats. */
  entropy: number;
  /** The share of the samples whose probability ratio the update clipped. */
  clipped: number;
  /** The seconds of the update's passes over the samples. */
  passSeconds: number;
}

/** A scenario joins the run's scenarios after the iteration. */
export interface JoinEntry {
  iteration: number;
  seconds: number;
  joined: string;
}

/** The network's games against one opponent in an evaluation. */
export interface OpponentEntry {
  wins: number;
  open: number;
  losses: number;
  score: number;
  /** Over the network's first choices in the turns of those games: the mean distance of its value from its outcome, and the mean of its value less its outcome. */
  valueError: number;
  valueBias: number;
}

/** The evaluation of the network kept at the iteration, on a scenario. */
export interface EvaluationEntry {
  iteration: number;
  games: number;
  seconds: number;
  scenario: string;
  /** Per scripted opponent. */
  evaluation: Record<string, OpponentEntry>;
  /** Against the network kept at the evaluation before, with that evaluation's iteration; null at a run's first evaluation. */
  previous: (OpponentEntry & {iteration: number}) | null;
}

export type LogEntry = IterationEntry | EvaluationEntry | JoinEntry;

export function runDir(name: string): string {
  return path.join(RunsDir, name);
}

function metaFile(dir: string): string {
  return path.join(dir, "meta.json");
}

function samplesDir(dir: string): string {
  return path.join(dir, "samples");
}

function keptDir(dir: string): string {
  return path.join(dir, "kept");
}

function logFile(dir: string): string {
  return path.join(dir, "log.jsonl");
}

export function networkFile(dir: string): string {
  return path.join(dir, "network.json");
}

export function runExists(name: string): boolean {
  return fs.existsSync(networkFile(runDir(name)));
}

export function createRun(name: string, meta: RunMeta): string {
  const dir = runDir(name);
  fs.mkdirSync(samplesDir(dir), {recursive: true});
  fs.mkdirSync(keptDir(dir), {recursive: true});
  fs.writeFileSync(metaFile(dir), JSON.stringify(meta, null, 2) + "\n");
  fs.writeFileSync(logFile(dir), "");
  return dir;
}

export function readLog(dir: string): LogEntry[] {
  return fs.readFileSync(logFile(dir), "utf8").split("\n").filter(line => line !== "").map(line => JSON.parse(line) as LogEntry);
}

export function appendLog(dir: string, entry: LogEntry): void {
  fs.appendFileSync(logFile(dir), JSON.stringify(entry) + "\n");
}

/** Removes the samples of the iteration before. */
export function clearSamples(dir: string): void {
  for (const file of fs.readdirSync(samplesDir(dir))) fs.rmSync(path.join(samplesDir(dir), file));
}

const Parts = ["samples", "nodes", "edges", "tokens", "actions"] as const;

/** The sample files of a worker, written game by game, so that a worker holds the samples of one game at a time. */
export class SampleWriter {
  private readonly files: number[];

  constructor(dir: string, worker: number) {
    this.files = Parts.map(part => fs.openSync(path.join(samplesDir(dir), `${worker}.${part}.f32`), "w"));
  }

  write(samples: Sample[]): void {
    const parts: Record<typeof Parts[number], number[]> = {samples: [], nodes: [], edges: [], tokens: [], actions: []};
    for (const {encoding, marks, actionRows, taken, logProbability, target, advantage, scenario} of samples) {
      const edges = encoding.neighbors.flatMap((near, node) => near.flatMap(neighbor => [node, neighbor]));
      const actions = actionRows.references.length / ActionReferences;
      parts.samples.push(marks.length, edges.length / 2, encoding.tokenNodes.length, actions, taken, logProbability, target, advantage, scenario, ...encoding.globals);
      marks.forEach((mark, node) => {
        parts.nodes.push(mark, ...encoding.nodes.subarray(node * NodeSize, (node + 1) * NodeSize));
      });
      parts.edges.push(...edges);
      encoding.tokenNodes.forEach((node, t) => {
        parts.tokens.push(node, ...encoding.tokens.subarray(t * TokenSize, (t + 1) * TokenSize));
      });
      for (let a = 0; a < actions; a++) {
        parts.actions.push(
          ...actionRows.references.subarray(a * ActionReferences, (a + 1) * ActionReferences),
          ...actionRows.features.subarray(a * ActionSize, (a + 1) * ActionSize),
        );
      }
    }
    Parts.forEach((part, i) => fs.writeSync(this.files[i], Buffer.from(Float32Array.from(parts[part]).buffer)));
  }

  close(): void {
    for (const file of this.files) fs.closeSync(file);
  }
}

function checkpointFile(dir: string): string {
  return path.join(dir, "checkpoint.pt");
}

function keptFile(dir: string, iteration: number, extension: string): string {
  return path.join(keptDir(dir), `${String(iteration).padStart(5, "0")}.${extension}`);
}

/** The file of the network kept at an iteration. */
export function keptNetwork(dir: string, iteration: number): string {
  return keptFile(dir, iteration, "json");
}

/** Keeps the run's current network under the iteration's number and returns its file. */
export function keepNetwork(dir: string, iteration: number): string {
  fs.copyFileSync(networkFile(dir), keptNetwork(dir, iteration));
  return keptNetwork(dir, iteration);
}

/**
 * Keeps the trainer's state under the iteration's number, as the one state the run can be branched from: an earlier
 * one is removed, since a state is several times the size of its network and a run keeps hundreds of networks.
 */
export function keepState(dir: string, iteration: number): void {
  for (const file of fs.readdirSync(keptDir(dir))) if (file.endsWith(".pt")) fs.rmSync(path.join(keptDir(dir), file));
  fs.copyFileSync(checkpointFile(dir), keptFile(dir, iteration, "pt"));
}

/** The networks kept during the run, oldest first. */
export function keptNetworks(dir: string): string[] {
  return fs.readdirSync(keptDir(dir)).filter(file => file.endsWith(".json")).sort().map(file => path.join(keptDir(dir), file));
}

/** Creates a run from the state that a run kept at an iteration, with the log and the kept networks up to it, and returns its directory. */
export function branchRun(source: string, iteration: number, name: string): string {
  if (fs.existsSync(runDir(name))) throw new Error(`The run ${name} exists`);
  if (!fs.existsSync(keptFile(source, iteration, "pt"))) throw new Error(`The run kept no state at iteration ${iteration}`);
  const dir = createRun(name, JSON.parse(fs.readFileSync(metaFile(source), "utf8")) as RunMeta);
  fs.copyFileSync(keptFile(source, iteration, "pt"), checkpointFile(dir));
  fs.copyFileSync(keptFile(source, iteration, "json"), networkFile(dir));
  for (const entry of readLog(source)) {
    if (entry.iteration <= iteration) appendLog(dir, entry);
  }
  for (const file of fs.readdirSync(keptDir(source))) {
    if (Number(file.split(".")[0]) <= iteration) fs.copyFileSync(path.join(keptDir(source), file), path.join(keptDir(dir), file));
  }
  return dir;
}

export function loadNetwork(file: string): Network {
  return networkOf(JSON.parse(fs.readFileSync(file, "utf8")) as NetworkFile);
}
