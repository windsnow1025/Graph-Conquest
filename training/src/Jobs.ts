/**
 * Work done in parallel: a job is one task of training/scripts/worker.ts, which
 * reads the job as JSON from its standard input and prints the job's result as
 * a JSON line. A job's size has no bound (a run's list of kept networks grows
 * with the run), and a command line has one. A worker process inherits the
 * caller's resource limits and is started with the caller's runtime options,
 * which carry the TypeScript loader.
 */
import {spawn} from "node:child_process";
import {fileURLToPath} from "node:url";
import {Workers} from "./Resources";

export interface Job {
  type: string;
}

const WorkerScript = fileURLToPath(new URL("../scripts/worker.ts", import.meta.url));

function run<Result>(job: Job): Promise<Result> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [...process.execArgv, WorkerScript], {stdio: ["pipe", "pipe", "inherit"]});
    child.stdin.end(JSON.stringify(job));
    let output = "";
    child.stdout.on("data", (chunk: Buffer) => { output += chunk.toString(); });
    child.on("error", reject);
    child.on("close", code => {
      if (code !== 0) reject(new Error(`Worker failed (code ${code}) on a ${job.type} job`));
      else resolve(JSON.parse(output.trim().split("\n").at(-1)!) as Result);
    });
  });
}

/** Runs one job per worker process, all at once. */
export function runJobs<Result>(jobs: Job[]): Promise<Result[]> {
  return Promise.all(jobs.map(job => run<Result>(job)));
}

/** Deals items to the workers in turn; workers without items are left out. */
export function deal<T>(items: T[]): T[][] {
  const hands: T[][] = Array.from({length: Workers}, () => []);
  items.forEach((item, i) => hands[i % Workers].push(item));
  return hands.filter(hand => hand.length > 0);
}
