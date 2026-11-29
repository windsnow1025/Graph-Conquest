/**
 * The network's forward pass on one position: its value to the perspective
 * player and a logit per action.
 *
 *   e = relu(token(t))                                                 per token
 *   h = relu(input([node row, mark, sum of the node's e, global row])) per node
 *   h = h + relu(own_k(h) + neighbor_k(sum of neighbors' h)
 *                + everywhere_k(pool(h)))                              layers times
 *   g = relu(summary(pool(h)))
 *   value = sigmoid(value(g))
 *   z = relu(source_token(e) + source_node(h) + target_node(h) + target_token(e)
 *            + context(g) + action(action row))                        per action,
 *       each term of the entity the action refers to, absent without one
 *   action logit = score(relu(hidden(z)))
 *
 *   pool(h) = [sum of h / SumScale, mean of h, max of h] over the nodes
 *
 * A node's mark is a number that no other node of the position has, given by
 * the caller and read as binary digits, so no 2 nodes of a position have the
 * same input. With the sums and with pool(h) in every layer, 2 different
 * positions are different inputs of every later step
 * (training/scripts/test/testSeparation.ts). The training games draw the marks
 * at random (training/src/learning/SelfPlay.ts), so a mark tells nodes apart
 * and means nothing else; an agent at play marks a node by its place
 * (placeMarks).
 *
 * The weights are trained and exported by training/python (app/core/network.py),
 * whose forward pass this one reproduces; the exported probe holds an input
 * and the outputs it gave there.
 */
import type {ActionRows, Encoding} from "./Encoding";
import {ActionReferences, ActionSize, GlobalSize, NodeSize, TokenSize} from "./Encoding";

export interface NetworkSpec {
  nodeSize: number;
  globalSize: number;
  tokenSize: number;
  actionSize: number;
  /** The binary digits of a node's mark: a position has at most 2 to this power nodes. */
  markSize: number;
  hidden: number;
  layers: number;
}

export interface NetworkFile {
  spec: NetworkSpec;
  /** Float32 data in base64 by parameter name; a weight is row-major [outputs × inputs]. */
  tensors: Record<string, string>;
  probe: {
    neighbors: number[][];
    nodes: string;
    globals: string;
    tokens: string;
    tokenNodes: number[];
    actions: string;
    references: number[];
    valueLogit: number;
    logits: number[];
  };
}

/** The marks of an agent at play: a node's mark is its place among the nodes. */
export function placeMarks(nodes: number): Int32Array {
  return Int32Array.from({length: nodes}, (_, i) => i);
}

export interface Output {
  value: number;
  /** The value before the sigmoid. */
  valueLogit: number;
  /** One per action row. */
  logits: Float32Array;
}

function decodeFloats(base64: string): Float32Array {
  return new Float32Array(Uint8Array.from(atob(base64), char => char.charCodeAt(0)).buffer);
}

/** Divisor of the sum of the node states, which grows with the map. */
const SumScale = 16;
// Largest difference tolerated between this forward pass and the trainer's on a file's probe, relative to the output where it exceeds 1
const ProbeTolerance = 1e-4;

/**
 * The network of a file, after checking that the file was written for this
 * encoding and that the forward pass here reproduces the trainer's outputs on
 * the file's probe.
 */
export function networkOf(file: NetworkFile): Network {
  const {spec, probe} = file;
  if (spec.nodeSize !== NodeSize || spec.globalSize !== GlobalSize || spec.tokenSize !== TokenSize || spec.actionSize !== ActionSize) {
    throw new Error(`The network reads rows of ${spec.nodeSize}, ${spec.globalSize}, ${spec.tokenSize} and ${spec.actionSize} values, the encoding writes ${NodeSize}, ${GlobalSize}, ${TokenSize} and ${ActionSize}`);
  }
  const network = new Network(file);
  const output = network.forward({
    neighbors: probe.neighbors,
    nodes: decodeFloats(probe.nodes),
    globals: decodeFloats(probe.globals),
    tokens: decodeFloats(probe.tokens),
    tokenNodes: Int32Array.from(probe.tokenNodes),
  }, placeMarks(probe.neighbors.length), {features: decodeFloats(probe.actions), references: Int32Array.from(probe.references)});
  const difference = (actual: number, expected: number) => Math.abs(actual - expected) / Math.max(1, Math.abs(expected));
  const worst = Math.max(difference(output.valueLogit, probe.valueLogit), ...probe.logits.map((logit, a) => difference(output.logits[a], logit)));
  if (!(worst <= ProbeTolerance)) throw new Error(`The network's forward pass differs from the trainer's by ${worst} on the probe`);
  return network;
}

/**
 * out[outOffset + o] += sum over j of weight[o × inputs + j] × x[offset + j], for the rows of a weight. A row's sum is
 * kept in 4 partial sums, which the processor adds side by side.
 */
function addProduct(out: Float32Array, outOffset: number, weight: Float32Array, x: Float32Array, offset: number, inputs: number, outputs: number): void {
  const whole = inputs - inputs % 4;
  for (let o = 0; o < outputs; o++) {
    const row = o * inputs;
    let a = 0, b = 0, c = 0, d = 0;
    for (let j = 0; j < whole; j += 4) {
      a += weight[row + j] * x[offset + j];
      b += weight[row + j + 1] * x[offset + j + 1];
      c += weight[row + j + 2] * x[offset + j + 2];
      d += weight[row + j + 3] * x[offset + j + 3];
    }
    for (let j = whole; j < inputs; j++) a += weight[row + j] * x[offset + j];
    out[outOffset + o] += (a + b) + (c + d);
  }
}

function relu(values: Float32Array): void {
  for (let i = 0; i < values.length; i++) values[i] = Math.max(values[i], 0);
}

export class Network {
  readonly spec: NetworkSpec;
  private readonly tensors: Map<string, Float32Array>;

  constructor(file: NetworkFile) {
    this.spec = file.spec;
    this.tensors = new Map(Object.entries(file.tensors).map(([name, data]) => [name, decodeFloats(data)]));
  }

  /** The value and the action logits of a position whose nodes carry the given marks, one per node and all different. */
  forward(encoding: Encoding, marks: Int32Array, actionRows: ActionRows): Output {
    const {hidden} = this.spec;
    const e = this.tokenStates(encoding);
    const h = this.nodeStates(encoding, marks, e);
    const g = this.summary(h);
    const valueWeight = this.tensor("value.weight", hidden);
    let valueLogit = this.tensor("value.bias", 1)[0];
    for (let o = 0; o < hidden; o++) valueLogit += valueWeight[o] * g[o];
    return {value: 1 / (1 + Math.exp(-valueLogit)), valueLogit, logits: this.logits(e, h, g, actionRows)};
  }

  /** e, row-major [tokens × hidden]. */
  private tokenStates(encoding: Encoding): Float32Array {
    const {tokenSize, hidden} = this.spec;
    const tokens = encoding.tokenNodes.length;
    const weight = this.tensor("token.weight", hidden * tokenSize);
    const bias = this.tensor("token.bias", hidden);
    const e = new Float32Array(tokens * hidden);
    for (let t = 0; t < tokens; t++) {
      e.set(bias, t * hidden);
      addProduct(e, t * hidden, weight, encoding.tokens, t * tokenSize, tokenSize, hidden);
    }
    relu(e);
    return e;
  }

  /** h after the graph layers, row-major [nodes × hidden]. */
  private nodeStates(encoding: Encoding, marks: Int32Array, e: Float32Array): Float32Array {
    const {nodeSize, globalSize, markSize, hidden, layers} = this.spec;
    const nodes = encoding.neighbors.length;
    if (nodes > 2 ** markSize) throw new Error(`The network marks at most ${2 ** markSize} nodes, the position has ${nodes}`);

    const inputSize = nodeSize + markSize + hidden + globalSize;
    const inputWeight = this.tensor("input.weight", hidden * inputSize);
    const inputBias = this.tensor("input.bias", hidden);
    const pooled = new Float32Array(nodes * hidden);
    encoding.tokenNodes.forEach((node, t) => {
      for (let o = 0; o < hidden; o++) pooled[node * hidden + o] += e[t * hidden + o];
    });
    const x = new Float32Array(inputSize);
    x.set(encoding.globals, nodeSize + markSize + hidden);
    let h = new Float32Array(nodes * hidden);
    for (let i = 0; i < nodes; i++) {
      x.set(encoding.nodes.subarray(i * nodeSize, (i + 1) * nodeSize));
      for (let digit = 0; digit < markSize; digit++) x[nodeSize + digit] = (marks[i] >> digit) & 1;
      x.set(pooled.subarray(i * hidden, (i + 1) * hidden), nodeSize + markSize);
      h.set(inputBias, i * hidden);
      addProduct(h, i * hidden, inputWeight, x, 0, inputSize, hidden);
    }
    relu(h);

    const near = new Float32Array(hidden);
    const update = new Float32Array(hidden);
    const everywhere = new Float32Array(hidden);
    for (let k = 0; k < layers; k++) {
      const ownWeight = this.tensor(`own.${k}.weight`, hidden * hidden);
      const ownBias = this.tensor(`own.${k}.bias`, hidden);
      const neighborWeight = this.tensor(`neighbor.${k}.weight`, hidden * hidden);
      everywhere.fill(0);
      addProduct(everywhere, 0, this.tensor(`everywhere.${k}.weight`, hidden * 3 * hidden), this.pool(h), 0, 3 * hidden, hidden);
      const next = new Float32Array(nodes * hidden);
      for (let i = 0; i < nodes; i++) {
        near.fill(0);
        for (const n of encoding.neighbors[i]) {
          for (let j = 0; j < hidden; j++) near[j] += h[n * hidden + j];
        }
        update.set(ownBias);
        addProduct(update, 0, ownWeight, h, i * hidden, hidden, hidden);
        addProduct(update, 0, neighborWeight, near, 0, hidden, hidden);
        for (let o = 0; o < hidden; o++) next[i * hidden + o] = h[i * hidden + o] + Math.max(update[o] + everywhere[o], 0);
      }
      h = next;
    }
    return h;
  }

  /** pool(h), [3 × hidden]: the sum of the node states over SumScale, their mean and their maximum. */
  private pool(h: Float32Array): Float32Array {
    const {hidden} = this.spec;
    const nodes = h.length / hidden;
    const pooled = new Float32Array(3 * hidden);
    pooled.fill(-Infinity, 2 * hidden);
    for (let i = 0; i < nodes; i++) {
      for (let j = 0; j < hidden; j++) {
        const state = h[i * hidden + j];
        pooled[j] += state / SumScale;
        pooled[hidden + j] += state / nodes;
        pooled[2 * hidden + j] = Math.max(pooled[2 * hidden + j], state);
      }
    }
    return pooled;
  }

  /** g, [hidden]. */
  private summary(h: Float32Array): Float32Array {
    const {hidden} = this.spec;
    const g = Float32Array.from(this.tensor("summary.bias", hidden));
    addProduct(g, 0, this.tensor("summary.weight", hidden * 3 * hidden), this.pool(h), 0, 3 * hidden, hidden);
    relu(g);
    return g;
  }

  private logits(e: Float32Array, h: Float32Array, g: Float32Array, actionRows: ActionRows): Float32Array {
    const {actionSize, hidden} = this.spec;
    const count = actionRows.features.length / actionSize;
    const logits = new Float32Array(count);
    if (count === 0) return logits;

    // An entity's term is the same for every action that refers to it, so it is computed once per entity
    const project = (name: string, states: Float32Array): Float32Array => {
      const weight = this.tensor(`${name}.weight`, hidden * hidden);
      const projected = new Float32Array(states.length);
      for (let i = 0; i < states.length; i += hidden) addProduct(projected, i, weight, states, i, hidden, hidden);
      return projected;
    };
    const terms = [project("source_token", e), project("source_node", h), project("target_node", h), project("target_token", e)];
    const base = Float32Array.from(this.tensor("action.bias", hidden));
    addProduct(base, 0, this.tensor("context.weight", hidden * hidden), g, 0, hidden, hidden);

    const actionWeight = this.tensor("action.weight", hidden * actionSize);
    const hiddenWeight = this.tensor("hidden.weight", hidden * hidden);
    const hiddenBias = this.tensor("hidden.bias", hidden);
    const scoreWeight = this.tensor("score.weight", hidden);
    const scoreBias = this.tensor("score.bias", 1)[0];
    const z = new Float32Array(hidden);
    const y = new Float32Array(hidden);
    for (let a = 0; a < count; a++) {
      z.set(base);
      addProduct(z, 0, actionWeight, actionRows.features, a * actionSize, actionSize, hidden);
      for (let r = 0; r < ActionReferences; r++) {
        const entity = actionRows.references[a * ActionReferences + r];
        if (entity < 0) continue;
        const term = terms[r];
        for (let o = 0; o < hidden; o++) z[o] += term[entity * hidden + o];
      }
      relu(z);
      y.set(hiddenBias);
      addProduct(y, 0, hiddenWeight, z, 0, hidden, hidden);
      let logit = scoreBias;
      for (let o = 0; o < hidden; o++) logit += scoreWeight[o] * Math.max(y[o], 0);
      logits[a] = logit;
    }
    return logits;
  }

  private tensor(name: string, length: number): Float32Array {
    const tensor = this.tensors.get(name);
    if (tensor?.length !== length) throw new Error(`Network parameter ${name}: expected ${length} values, found ${tensor?.length}`);
    return tensor;
  }
}
