/**
 * Checks that the network tells positions apart: for each pair of different
 * positions below, networks with random weights must give different values
 * and different logits to the same action. A pair that a network of this form
 * cannot tell apart gets equal outputs whatever the weights, so no training
 * could make the network treat the 2 positions differently.
 *
 * Each pair isolates one thing the network must read from the graph:
 *   neighbor count  a node with 1 neighbor against a node with 2 neighbors in the same state
 *   node count      a map against 2 copies of it
 *   range           2 armies on a ring, further apart than the graph layers reach, at 2 distances
 *   structure       6 equal nodes as a hexagon against 2 triangles; 10 nodes with the
 *                   same degrees as 2 hexagons that share an edge against 2 pentagons joined by an edge
 * The positions are written as encodings directly; they need not be reachable in a game.
 *
 * Usage: npx tsx training/scripts/test/testSeparation.ts
 */
import assert from "node:assert/strict";
import * as fs from "node:fs";
import type {ActionRows, Encoding} from "../../../src/ai/Encoding";
import {
  ActionColumns, ActionReferences, ActionSize, GlobalSize, NodeColumns, NodeSize, OwnerColumns, TokenColumns, TokenSize, offsetsOf,
} from "../../../src/ai/Encoding";
import type {NetworkSpec} from "../../../src/ai/Network";
import {placeMarks} from "../../../src/ai/Network";
import {limitResources} from "../../src/Resources";
import {createRun, loadNetwork, networkFile} from "../../src/learning/Run";
import {createNetwork} from "../../src/learning/Trainer";

const Spec: NetworkSpec = {nodeSize: NodeSize, globalSize: GlobalSize, tokenSize: TokenSize, actionSize: ActionSize, markSize: 8, hidden: 32, layers: 4};
// Networks with different random weights that must each tell every pair apart
const Seeds = [1, 2, 3];
// Smallest difference of 2 outputs that counts as different; equal positions differ by rounding only, below 1e-6
const MinDifference = 1e-5;

type Owner = "self" | "opponent" | "none";

const OwnerOffsets = offsetsOf(OwnerColumns);
const ActionOffsets = offsetsOf(ActionColumns);
const TokenOffsets = offsetsOf(TokenColumns);

interface Case {
  encoding: Encoding;
  /** One action: the first node's army moves to the first node's first neighbor. */
  actionRows: ActionRows;
}

/** A position on the graph of the neighbor lists: every node with the given owner and an army of 10 units of that owner. */
function caseOf(neighbors: number[][], owners: Owner[]): Case {
  const nodes = new Float32Array(owners.length * NodeSize);
  const tokens = new Float32Array(owners.length * TokenSize);
  owners.forEach((owner, i) => {
    nodes[i * NodeSize + NodeColumns.length + OwnerOffsets[owner]] = 1;
    tokens[i * TokenSize + TokenOffsets.count] = 0.1;
    tokens[i * TokenSize + TokenColumns.length + OwnerOffsets[owner]] = 1;
  });
  const features = new Float32Array(ActionSize);
  features[ActionOffsets.move] = 1;
  const references = new Int32Array(ActionReferences);
  references.set([0, 0, neighbors[0][0], -1]);
  return {
    encoding: {nodes, neighbors, globals: new Float32Array(GlobalSize), tokens, tokenNodes: Int32Array.from(owners.keys())},
    actionRows: {features, references},
  };
}

function ring(size: number): number[][] {
  return Array.from({length: size}, (_, i) => [(i + 1) % size, (i + size - 1) % size]);
}

/** The graph of 2 graphs side by side, without an edge between them. */
function beside(a: number[][], b: number[][]): number[][] {
  return [...a, ...b.map(near => near.map(n => n + a.length))];
}

function withEdge(neighbors: number[][], a: number, b: number): number[][] {
  return neighbors.map((near, i) => (i === a ? [...near, b] : i === b ? [...near, a] : near));
}

/** A ring of unowned nodes with the perspective player's army on node 0 and an opponent's army on the given node. */
function armiesOnRing(size: number, opponent: number): Case {
  return caseOf(ring(size), Array.from({length: size}, (_, i): Owner => (i === 0 ? "self" : i === opponent ? "opponent" : "none")));
}

const Line = [[1], [0]];
const Unowned = (count: number): Owner[] => Array.from({length: count}, (): Owner => "none");
// On the ring, the nodes within the layers' reach of the 2 armies do not overlap at either distance
const RingSize = 4 * Spec.layers + 4;

const Pairs: [name: string, a: Case, b: Case][] = [
  ["neighbor count", caseOf(Line, ["self", "opponent"]), caseOf(ring(4), ["self", "opponent", "self", "opponent"])],
  ["node count", caseOf(Line, ["self", "opponent"]), caseOf(beside(Line, Line), ["self", "opponent", "self", "opponent"])],
  ["range", armiesOnRing(RingSize, 2 * Spec.layers + 1), armiesOnRing(RingSize, 2 * Spec.layers + 2)],
  ["structure, 6 nodes", caseOf(ring(6), Unowned(6)), caseOf(beside(ring(3), ring(3)), Unowned(6))],
  ["structure, 10 nodes", caseOf(withEdge(ring(10), 0, 5), Unowned(10)), caseOf(withEdge(beside(ring(5), ring(5)), 0, 5), Unowned(10))],
];

limitResources();
const dir = createRun(`test-separation-${process.pid}`, {spec: Spec});
try {
  const failures: string[] = [];
  for (const seed of Seeds) {
    createNetwork(dir, seed);
    const network = loadNetwork(networkFile(dir));
    for (const [name, a, b] of Pairs) {
      const [first, second] = [a, b].map(({encoding, actionRows}) => network.forward(encoding, placeMarks(encoding.neighbors.length), actionRows));
      const value = Math.abs(first.valueLogit - second.valueLogit);
      const logit = Math.abs(first.logits[0] - second.logits[0]);
      console.log(`seed ${seed}, ${name}: the values differ by ${value.toExponential(2)}, the action's logits by ${logit.toExponential(2)}`);
      if (value < MinDifference) failures.push(`seed ${seed}, ${name}: equal values`);
      if (logit < MinDifference) failures.push(`seed ${seed}, ${name}: equal logits`);
    }
  }
  assert.deepEqual(failures, []);
  console.log("Passed");
} finally {
  fs.rmSync(dir, {recursive: true});
}
