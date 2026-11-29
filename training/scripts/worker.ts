/**
 * Runs the job given as JSON on its standard input and prints the job's result
 * as a JSON line. The scripts start it (training/src/Jobs.ts).
 */
import {text} from "node:stream/consumers";
import {createAgent} from "../src/AgentSpecs";
import {scenarioOf} from "../src/Scenarios";
import type {CompareJob, CompareNetworkJob} from "../src/evaluation/Compare";
import {compare, compareNetwork} from "../src/evaluation/Compare";
import {loadNetwork} from "../src/learning/Run";
import type {SelfPlayJob} from "../src/learning/SelfPlay";
import {playSelfPlayJob} from "../src/learning/SelfPlay";

function run(job: SelfPlayJob | CompareJob | CompareNetworkJob): unknown {
  switch (job.type) {
    case "selfPlay":
      return playSelfPlayJob(job);
    case "compare":
      return compare(scenarioOf(job.scenario), createAgent(job.candidate), createAgent(job.opponent), job.seeds);
    case "compareNetwork":
      return compareNetwork(scenarioOf(job.scenario), loadNetwork(job.network), createAgent(job.opponent), job.seeds);
  }
}

console.log(JSON.stringify(run(JSON.parse(await text(process.stdin)) as SelfPlayJob | CompareJob | CompareNetworkJob)));
