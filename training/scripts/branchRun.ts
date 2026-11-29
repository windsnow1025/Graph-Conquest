/**
 * Starts a new run from a state that a run kept: the network and the
 * trainer's state kept there, and the log and the kept networks up to it.
 * trainNetwork.ts continues the new run like any other, so a question about a
 * later part of a run does not need the earlier part played again.
 *
 * Usage: npx tsx training/scripts/branchRun.ts <run> <iteration> <new run>
 *   <iteration>: an iteration whose state <run> kept
 */
import {countOf} from "../src/Arguments";
import {branchRun, runDir} from "../src/learning/Run";

const Usage = "Usage: npx tsx training/scripts/branchRun.ts <run> <iteration> <new run>";

const [source, iterationText, name] = process.argv.slice(2);
if (name === undefined) throw new Error(Usage);
console.log(branchRun(runDir(source), countOf(iterationText, "iteration", 0, Usage), name));
