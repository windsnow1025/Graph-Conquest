/**
 * Starts a new run from the state that a run kept at its last evaluation: the
 * network and the trainer's state kept there, and the log and the kept
 * networks up to it. trainNetwork.ts continues the new run like any other, so
 * a further scenario or another setting is tried without the run played again.
 *
 * Usage: npx tsx training/scripts/branchRun.ts <run> <iteration> <new run>
 *   <iteration>: the iteration of the last evaluation of <run>
 */
import {countOf} from "../src/Arguments";
import {branchRun, runDir} from "../src/learning/Run";

const Usage = "Usage: npx tsx training/scripts/branchRun.ts <run> <iteration> <new run>";

const [source, iterationText, name] = process.argv.slice(2);
if (name === undefined) throw new Error(Usage);
console.log(branchRun(runDir(source), countOf(iterationText, "iteration", 0, Usage), name));
