/**
 * Compares 2 agents on a scenario and prints the candidate's result.
 *
 * Usage: npx tsx training/scripts/evaluate.ts <scenario> <candidate> <opponent> <seeds>
 *   <scenario>: a name of training/src/Scenarios.ts
 *   <candidate>, <opponent>: agents as training/src/AgentSpecs.ts names them
 *   <seeds>: number of seeds, 2 or more; each names a configuration, which is played once per seat
 */
import {countOf} from "../src/Arguments";
import {limitResources} from "../src/Resources";
import {scenarioOf} from "../src/Scenarios";
import {compareInParallel, describe, seedRange} from "../src/evaluation/Compare";

const Usage = "Usage: npx tsx training/scripts/evaluate.ts <scenario> <candidate> <opponent> <seeds>";

async function main() {
  const [scenario, candidate, opponent, seedsText] = process.argv.slice(2);
  if (opponent === undefined) throw new Error(Usage);
  const seeds = seedRange(countOf(seedsText, "seeds", 2, Usage));
  limitResources();

  const start = Date.now();
  const comparison = await compareInParallel(scenarioOf(scenario).name, candidate, opponent, seeds);
  console.log(`${candidate} vs ${opponent} on ${scenario}: ${describe(comparison)} [${((Date.now() - start) / 1000).toFixed(0)} s]`);
}

main().catch(error => { console.error(error); process.exit(1); });
