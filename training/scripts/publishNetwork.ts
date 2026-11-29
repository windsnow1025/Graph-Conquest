/**
 * Publishes a network for the page: checks it and copies it to public/model/network.json.
 *
 * Usage: npx tsx training/scripts/publishNetwork.ts <file>
 *   <file>: the network.json or a kept network of a run
 */
import * as fs from "node:fs";
import * as path from "node:path";
import {fileURLToPath} from "node:url";
import {loadNetwork} from "../src/learning/Run";

const Target = fileURLToPath(new URL("../../public/model/network.json", import.meta.url));

const [file] = process.argv.slice(2);
if (file === undefined) throw new Error("Usage: npx tsx training/scripts/publishNetwork.ts <file>");
const {spec} = loadNetwork(file);
fs.mkdirSync(path.dirname(Target), {recursive: true});
fs.copyFileSync(file, Target);
console.log(`Published ${file} (${spec.hidden}x${spec.layers}) as ${Target}`);
