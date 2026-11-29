/**
 * Resource limits of the training and evaluation scripts. A script that calls
 * limitResources runs, with every process it starts, below normal priority
 * and, on Windows, on a few logical processors only. Games are played by
 * Workers processes at a time; the trainer uses the CPU alone, with
 * TrainerThreads threads.
 *
 * Env: TRAIN_CORES (logical processors, default 2), TRAIN_WORKERS (game
 * processes, default 2), TRAIN_THREADS (trainer threads, default 2)
 */
import {execFileSync} from "node:child_process";
import * as os from "node:os";
import {countOf} from "./Arguments";

const Usage = "Env: TRAIN_CORES, TRAIN_WORKERS, TRAIN_THREADS";
const Cores = countOf(process.env.TRAIN_CORES ?? "2", "TRAIN_CORES", 1, Usage);
export const Workers = countOf(process.env.TRAIN_WORKERS ?? "2", "TRAIN_WORKERS", 1, Usage);
export const TrainerThreads = countOf(process.env.TRAIN_THREADS ?? "2", "TRAIN_THREADS", 1, Usage);

export function limitResources(): void {
  os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL);
  if (process.platform === "win32") {
    // The last logical processors: a hybrid CPU lists its efficiency cores last
    const mask = ((1n << BigInt(Cores)) - 1n) << BigInt(os.cpus().length - Cores);
    execFileSync("powershell.exe", ["-NoProfile", "-Command", `(Get-Process -Id ${process.pid}).ProcessorAffinity = ${mask}`]);
  }
}
