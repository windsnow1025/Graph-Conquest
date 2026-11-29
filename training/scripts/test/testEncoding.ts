/**
 * Checks that the encoding loses nothing the rules read. It plays games over
 * the complete action set and, at every position and from every undefeated
 * player's perspective, rebuilds the game, the draft and the perspective
 * from the encoding alone and compares them with the position. It also checks
 * that the references of every action row point at the entities of the
 * action.
 *
 * One game gives every unit type a twin with equal stats, and the 3-player
 * games mark one player defeated part of the way through (Defeat.ts), which
 * leaves its armies and nodes as a passive defender's. Every legal action has
 * its own logit only if no 2 action rows of a position are equal, which is
 * checked too.
 *
 * What the comparison leaves out, because no rule reads it: names, home
 * nodes, the money of a defeated player, the remaining moves and attack
 * readiness of units whose owner is not the player to move, the armies
 * without units that a battle in progress leaves listed until it ends, and
 * the order of an attacker's selections in an attack draft and of the
 * allocations in an allocation draft.
 *
 * Usage: npx tsx training/scripts/test/testEncoding.ts
 */
import assert from "node:assert/strict";
import GameAPI from "../../../src/lib/GameAPI";
import type {ArmyData, ArmyId, GameConfig, GameData, PlayerData, UnitStats} from "../../../src/lib/GameAPI";
import {BattlePhase} from "../../../src/lib/GameAPI";
import {keyOf, stateKey} from "../../../src/api/Armies";
import type {Agent} from "../../../src/ai/Agent";
import type {Action, Draft} from "../../../src/ai/Position";
import {Position, countOf} from "../../../src/ai/Position";
import type {Encoding} from "../../../src/ai/Encoding";
import {
  Encoder, ActionReferences, ActionSize, NodeSize, TokenSize, offsetsOf,
  GlobalColumns, OwnerColumns, NodeColumns, TokenColumns, ActionColumns, ActionTypes,
  IncomeScale, LinearScale, PlaceScale, PlayerScale, AttackScale, RateScale, StatScales,
} from "../../../src/ai/Encoding";
import {scenarioOf} from "../../src/Scenarios";
import {seededRandom} from "../../src/Random";
import {RandomAgent, StepAgent, planAgent} from "../../src/reference/Agents";
import {withDefeat, inPassiveBattle} from "./Defeat";

const Global = offsetsOf(GlobalColumns);
const Owner = offsetsOf(OwnerColumns);
const Node = offsetsOf(NodeColumns);
const Token = offsetsOf(TokenColumns);
// The owner block follows the columns of a node row and of a token row
const NodeOwner = NodeColumns.length;
const TokenOwner = TokenColumns.length;
const ActionCount = offsetsOf(ActionColumns).count;

type Unit = [health: number, moves: number, ready: boolean, inBattle: boolean];
type Stats = number[];

interface Army {
  node: number;
  /** The place of the unit type among the unit types. */
  type: number;
  stats: Stats;
  units: Unit[];
}

/** Everything the rules read of a position, with players, nodes and armies named by index; the neutral player comes after the players. */
interface Canonical {
  perspective: number;
  rules: number[];
  turn: number;
  mover: number;
  /** The catalog of a recruit node: per unit type its place and its stats. */
  nodes: {income: number; recruit: boolean; owner: number; neighbors: number[]; catalog: number[][]}[];
  players: {defeated: boolean; money: number}[];
  armies: Army[][];
  battle: null | {
    target: number;
    round: number;
    attacking: boolean;
    sides: {owner: number; armies: {army: number; acted: boolean; attacks: number}[]}[];
  };
  draft: null
    | {type: "attack"; target: number; attackers: {army: number; selections: number[][]}[]}
    | {type: "allocation"; army: number[]; allocations: number[][]};
}

function statsOf(stats: UnitStats): Stats {
  return [stats.attack, stats.defend, stats.health, stats.range, stats.speed, stats.cost];
}

function compare(a: number[], b: number[]): number {
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function canonicalOf(state: GameData, draft: Draft | null, perspective: number): Canonical {
  const nodeIndex = new Map([...state.gameMap.nodes.keys()].map((name, i) => [name, i]));
  const owners = [...state.players, state.neutralPlayer].map(owner => ({...owner, armies: owner.armies.filter(army => army.units.length > 0)}));
  const ownerIndex = (player: PlayerData | null) => (player === null ? -1 : owners.findIndex(owner => owner.name === player.name));
  const mover = state.currentPlayerIndex;
  const unitTypes = Object.keys(state.unitStatsMap);
  const catalog = unitTypes.map((unitType, place) => [place, ...statsOf(state.unitStatsMap[unitType])]);
  const armyIndex = (owner: number, army: {location: string; unitType: string}) => owners[owner].armies.findIndex(other => keyOf(other) === keyOf(army));
  const battle = state.currentBattle;

  let canonicalDraft: Canonical["draft"] = null;
  if (draft?.type === "attack") {
    canonicalDraft = {
      type: "attack",
      target: nodeIndex.get(draft.target)!,
      attackers: draft.attackers.map(attacker => ({
        army: armyIndex(mover, attacker.armyId),
        selections: attacker.selections.map(s => [s.currentHealth, s.remainingMoves, s.canAttack ? 1 : 0, s.count]).sort(compare),
      })),
    };
  } else if (draft?.type === "allocation") {
    const find = (id: ArmyId) => {
      const owner = owners.findIndex(owner => owner.name === id.owner);
      return [owner, armyIndex(owner, id)];
    };
    canonicalDraft = {
      type: "allocation",
      army: find(draft.armyId),
      allocations: draft.allocations.map(allocation => [...find(allocation.targetId), allocation.count]).sort(compare),
    };
  }

  return {
    perspective,
    rules: [state.maxTurns, state.maxArmyAttacks, state.interestRate, state.upkeepRate],
    turn: state.turnCount,
    mover,
    nodes: [...state.gameMap.nodes].map(([name, node]) => ({
      income: node.data.income,
      recruit: node.data.canRecruit,
      owner: ownerIndex(state.nodeOwnership.get(name) ?? null),
      neighbors: [...node.connections].map(neighbor => nodeIndex.get(neighbor)!),
      catalog: node.data.canRecruit ? catalog : [],
    })),
    players: state.players.map(player => ({defeated: player.defeated, money: player.defeated ? 0 : player.money})),
    armies: owners.map((owner, index) => owner.armies.map(army => ({
      node: nodeIndex.get(army.location)!,
      type: unitTypes.indexOf(army.unitType),
      stats: statsOf(army.unitStats),
      units: army.units.map((unit): Unit => [unit.currentHealth, index === mover ? unit.remainingMoves : 0, index === mover && unit.canAttack, unit.inBattle]),
    }))),
    battle: battle && {
      target: nodeIndex.get(battle.targetLocation)!,
      round: battle.round,
      attacking: battle.phase === BattlePhase.AttackerTurn,
      sides: [[battle.attackerPlayer, battle.attackerArmies] as const, [battle.defenderPlayer, battle.defenderArmies] as const].map(([owner, armies]) => ({
        owner: ownerIndex(owner),
        armies: armies.map((army: ArmyData) => ({army: armyIndex(ownerIndex(owner), army), acted: battle.actedArmies.has(army), attacks: battle.remainingAttacks.get(army)!})),
      })),
    },
    draft: canonicalDraft,
  };
}

function decode(encoding: Encoding): Canonical {
  const {globals, nodes, tokens, tokenNodes, neighbors} = encoding;
  const count = (value: number, scale: number) => Math.round(value * scale);
  const players = count(globals[Global.players], PlayerScale);
  // progress = turn / maxTurns and roundsLeft = (maxTurns - turn) / LinearScale
  const maxTurns = Math.round(globals[Global.roundsLeft] * LinearScale / (1 - globals[Global.progress]));
  const rate = (value: number) => Math.round(value / RateScale * 1e6) / 1e6;

  const playerData: Canonical["players"] = Array.from({length: players}, () => ({defeated: true, money: 0}));
  // A player's seat follows from the seat of the player to move and the player's seats after it
  const mover = count(globals[Global.moverSeat], PlayerScale);
  let perspective = -1;
  const seatsAfterPerspective: [index: number, seats: number][] = [];
  function owner(block: Float32Array): number {
    if (block[Owner.none] === 1) return -1;
    const index = (mover + count(block[Owner.seatsAfterMover], PlayerScale)) % players;
    if (block[Owner.self] === 1) perspective = index;
    assert.equal(block[Owner.opponent] === 1, block[Owner.self] !== 1);
    assert.equal(block[Owner.toMove] === 1, index === mover);
    seatsAfterPerspective.push([index, count(block[Owner.seatsAfterPerspective], PlayerScale)]);
    const defeated = block[Owner.defeated] === 1;
    playerData[index] = {defeated, money: defeated ? 0 : count(block[Owner.money], LinearScale)};
    return index;
  }

  const canonicalNodes: Canonical["nodes"] = neighbors.map((near, i) => {
    const row = nodes.subarray(i * NodeSize, (i + 1) * NodeSize);
    return {income: count(row[Node.income], IncomeScale), recruit: row[Node.recruit] === 1, owner: owner(row.subarray(NodeOwner)), neighbors: near, catalog: []};
  });

  interface Span {
    owner: number;
    node: number;
    type: number;
    stats: Stats;
    row: Float32Array;
  }
  const spans: Span[] = [];
  for (let t = 0; t < tokenNodes.length; t++) {
    const row = tokens.subarray(t * TokenSize, (t + 1) * TokenSize);
    const stats = statsOf({
      attack: count(row[Token.attack], StatScales.attack), defend: count(row[Token.defend], StatScales.defend),
      health: count(row[Token.health], StatScales.health), range: count(row[Token.range], StatScales.range),
      speed: count(row[Token.speed], StatScales.speed), cost: count(row[Token.cost], StatScales.cost),
    });
    const type = count(row[Token.typePlace], PlaceScale);
    if (row[Token.catalog] === 1) canonicalNodes[tokenNodes[t]].catalog.push([type, ...stats]);
    else {
      const index = owner(row.subarray(TokenOwner));
      spans.push({owner: index < 0 ? players : index, node: tokenNodes[t], type, stats, row});
    }
  }
  for (const [index, seats] of seatsAfterPerspective) assert.equal((perspective + seats) % players, index);

  // The spans of an army share owner, node and unit type; its place among its owner's armies orders the armies
  const armies: (Army & {spans: Span[]})[][] = Array.from({length: players + 1}, () => []);
  for (const span of spans) {
    const place = count(span.row[Token.armyPlace], PlaceScale);
    const army = armies[span.owner][place] ??= {node: span.node, type: span.type, stats: span.stats, units: [], spans: []};
    assert.deepEqual([army.node, army.type, army.stats], [span.node, span.type, span.stats]);
    army.spans[count(span.row[Token.spanPlace], PlaceScale)] = span;
  }
  const healthOf = (army: Army) => army.stats[2];
  const stateOf = (army: Army, row: Float32Array) => [count(row[Token.healthLeft], healthOf(army)), count(row[Token.moves], StatScales.speed), row[Token.ready]];
  for (const army of armies.flat()) {
    for (const {row} of army.spans) {
      const [health, moves, ready] = stateOf(army, row);
      const unit: Unit = [health, moves, ready === 1, row[Token.inBattle] === 1];
      for (let i = 0; i < count(row[Token.count], LinearScale); i++) army.units.push(unit);
    }
  }
  /** Per army that has units in the battle, its place and the row of its first span there. */
  const inBattle: {owner: number; army: number; row: Float32Array}[] = [];
  armies.forEach((list, owner) => list.forEach((army, index) => {
    const row = army.spans.find(span => span.row[Token.inBattle] === 1)?.row;
    if (row) inBattle.push({owner, army: index, row});
  }));

  let battle: Canonical["battle"] = null;
  if (globals[Global.battle] === 1) {
    const side = (flag: number) => {
      const members = inBattle.filter(({row}) => row[flag] === 1).sort((a, b) => a.row[Token.sidePlace] - b.row[Token.sidePlace]);
      return {
        owner: members[0].owner,
        armies: members.map(({army, row}) => ({army, acted: row[Token.acted] === 1, attacks: count(row[Token.attacksLeft], AttackScale)})),
      };
    };
    battle = {
      target: canonicalNodes.findIndex((_, i) => nodes[i * NodeSize + Node.battleTarget] === 1),
      round: count(globals[Global.battleRound], AttackScale),
      attacking: globals[Global.attackerPhase] === 1,
      sides: [side(Token.attacker), side(Token.defender)],
    };
  }

  let draft: Canonical["draft"] = null;
  if (globals[Global.attackDraft] === 1) {
    const attackers: {place: number; army: number; selections: number[][]}[] = [];
    armies[mover].forEach((army, index) => {
      const place = count(army.spans[0].row[Token.attackerPlace], PlaceScale);
      if (place === 0) return;
      const selections = new Map<string, number[]>();
      for (const {row} of army.spans) {
        const committed = count(row[Token.committed], LinearScale);
        if (committed === 0) continue;
        const state = stateOf(army, row);
        const selection = selections.get(state.join()) ?? [...state, 0];
        selection[3] += committed;
        selections.set(state.join(), selection);
      }
      attackers.push({place, army: index, selections: [...selections.values()].sort(compare)});
    });
    attackers.sort((a, b) => a.place - b.place);
    draft = {
      type: "attack",
      target: canonicalNodes.findIndex((_, i) => nodes[i * NodeSize + Node.draftTarget] === 1),
      attackers: attackers.map(({army, selections}) => ({army, selections})),
    };
  } else if (globals[Global.allocationDraft] === 1) {
    const allocating = inBattle.find(({row}) => row[Token.allocating] === 1)!;
    draft = {
      type: "allocation",
      army: [allocating.owner, allocating.army],
      allocations: inBattle
        .filter(({row}) => count(row[Token.allocated], LinearScale) > 0)
        .map(({owner, army, row}) => [owner, army, count(row[Token.allocated], LinearScale)])
        .sort(compare),
    };
  }

  return {
    perspective,
    rules: [maxTurns, count(globals[Global.armyAttacks], AttackScale), rate(globals[Global.interestRate]), rate(globals[Global.upkeepRate])],
    turn: Math.round(globals[Global.progress] * maxTurns),
    mover,
    nodes: canonicalNodes,
    players: playerData,
    armies: armies.map(list => list.map(({node, type, stats, units}) => ({node, type, stats, units}))),
    battle,
    draft,
  };
}

/** Checks the references of the action rows against the actions. */
function checkActions(position: Position, encoder: Encoder, families: Action[][]): void {
  const {encoding} = encoder;
  const {features, references} = encoder.actionRows(families);
  const actions = families.flat();
  assert.equal(features.length, actions.length * ActionSize);
  const rows = actions.map((_, a) => [...features.subarray(a * ActionSize, (a + 1) * ActionSize), ...references.subarray(a * ActionReferences, (a + 1) * ActionReferences)].join());
  assert.equal(new Set(rows).size, actions.length, "2 actions of a position have equal rows");
  const nodeNames = [...position.state.gameMap.nodes.keys()];
  const unitTypes = Object.keys(position.state.unitStatsMap);
  const token = (t: number) => encoding.tokens.subarray(t * TokenSize, (t + 1) * TokenSize);
  const self = (t: number) => token(t)[TokenOwner + Owner.self] === 1;
  const inBattle = (t: number) => token(t)[Token.inBattle] === 1;
  const typeOf = (t: number) => unitTypes[Math.round(token(t)[Token.typePlace] * PlaceScale)];
  actions.forEach((action, a) => {
    const [sourceToken, sourceNode, targetNode, targetToken] = references.subarray(a * ActionReferences, (a + 1) * ActionReferences);
    const row = features.subarray(a * ActionSize, (a + 1) * ActionSize);
    assert.equal(row.slice(0, ActionTypes.length).reduce((sum, flag) => sum + flag, 0), 1);
    assert.equal(Math.round(row[ActionCount] * LinearScale), countOf(action));
    switch (action.type) {
      case "move":
      case "disband":
      case "commit": {
        const unit = token(sourceToken);
        const health = position.state.unitStatsMap[action.armyId.unitType].health;
        assert.ok(self(sourceToken) && unit[Token.catalog] === 0 && !inBattle(sourceToken));
        assert.equal(typeOf(sourceToken), action.armyId.unitType);
        assert.equal(nodeNames[sourceNode], action.armyId.location);
        assert.equal(encoding.tokenNodes[sourceToken], sourceNode);
        assert.equal(
          stateKey({currentHealth: Math.round(unit[Token.healthLeft] * health), remainingMoves: Math.round(unit[Token.moves] * StatScales.speed), canAttack: unit[Token.ready] === 1}),
          stateKey(action.units));
        assert.equal(targetNode < 0 ? undefined : nodeNames[targetNode], action.type === "move" ? action.to : action.type === "commit" ? action.target : undefined);
        assert.equal(targetToken, -1);
        break;
      }
      case "recruit":
        assert.equal(token(sourceToken)[Token.catalog], 1);
        assert.equal(typeOf(sourceToken), action.unitType);
        assert.equal(nodeNames[sourceNode], action.location);
        assert.equal(encoding.tokenNodes[sourceToken], sourceNode);
        assert.deepEqual([targetNode, targetToken], [-1, -1]);
        break;
      case "launch":
        assert.equal(nodeNames[targetNode], position.draft!.type === "attack" && position.draft!.target);
        assert.deepEqual([sourceToken, sourceNode, targetToken], [-1, -1, -1]);
        break;
      case "allocate":
        assert.ok(self(sourceToken) && inBattle(sourceToken) && !self(targetToken) && inBattle(targetToken));
        assert.deepEqual([typeOf(sourceToken), typeOf(targetToken)], [action.armyId.unitType, action.targetId.unitType]);
        assert.deepEqual([nodeNames[sourceNode], nodeNames[targetNode]], [action.armyId.location, action.targetId.location]);
        assert.deepEqual([encoding.tokenNodes[sourceToken], encoding.tokenNodes[targetToken]], [sourceNode, targetNode]);
        break;
      case "strike":
        assert.ok(self(sourceToken) && inBattle(sourceToken));
        assert.equal(typeOf(sourceToken), action.armyId.unitType);
        assert.equal(nodeNames[sourceNode], action.armyId.location);
        assert.deepEqual([targetNode, targetToken], [-1, -1]);
        break;
      default:
        assert.deepEqual([sourceToken, sourceNode, targetNode, targetToken], [-1, -1, -1, -1]);
    }
  });
}

// The step from which a player is marked defeated in a 3-player game, as soon as the mark fits
const DefeatStep = 150;

/** The configuration with a twin of every unit type: another name, equal stats. */
function withTwins(config: GameConfig): GameConfig {
  const twins = Object.fromEntries(Object.entries(config.unitStatsMap).map(([unitType, stats]) => [`${unitType} Twin`, stats]));
  return {...config, unitStatsMap: {...config.unitStatsMap, ...twins}};
}

interface Counts {
  positions: number;
  drafts: number;
  battles: number;
  /** Positions in a battle against a defeated player. */
  passive: number;
  /** The most unit states in one army. */
  states: number;
}

function checkGame(scenarioName: string, twins: boolean, agents: Agent[], seed: number, steps: number): Counts {
  const random = seededRandom(seed);
  const config = scenarioOf(scenarioName).config(random);
  let position = new Position(GameAPI.create(twins ? withTwins(config) : config));
  const counts: Counts = {positions: 0, drafts: 0, battles: 0, passive: 0, states: 0};
  let marked = config.players.length !== 3;
  const check = () => {
    position.state.players.forEach((player, i) => {
      if (player.defeated) return;
      const encoder = new Encoder(position, i);
      assert.deepEqual(decode(encoder.encoding), canonicalOf(position.state, position.draft, i));
      if (i === position.decider) checkActions(position, encoder, position.families());
    });
    counts.positions++;
    if (position.draft) counts.drafts++;
    if (position.state.currentBattle) counts.battles++;
    if (inPassiveBattle(position.state)) counts.passive++;
    counts.states = Math.max(counts.states, ...position.mover.armies.map(army => new Set(army.units.map(stateKey)).size));
  };
  while (counts.positions < steps && !position.over) {
    if (!marked && counts.positions >= DefeatStep && !position.draft) {
      const defeated = withDefeat(position.api);
      if (defeated) {
        position = new Position(defeated);
        marked = true;
      }
    }
    for (const action of agents[position.decider].choose(position, random)) {
      if (position.over) break;
      check();
      position.play(action);
    }
  }
  return counts;
}

const Plan4 = planAgent("plan:4", 4);
const Plan8 = planAgent("plan:8", 8);
const Games: [scenario: string, twins: boolean, agents: Agent[], steps: number][] = [
  ["duel5", false, [RandomAgent, RandomAgent], 3000],
  ["duel5", true, [RandomAgent, RandomAgent], 3000],
  ["duel5", false, [RandomAgent, Plan4], 3000],
  ["tri7", false, [RandomAgent, RandomAgent, RandomAgent], 3000],
  ["default-varied", false, [RandomAgent, RandomAgent, RandomAgent], 3000],
  ["default-varied", false, [RandomAgent, StepAgent, Plan4], 3000],
  ["default-varied", false, [Plan4, RandomAgent, Plan8], 3000],
];
const SeedsPerGame = 4;

let total = 0;
let passive = 0;
for (const [scenario, twins, agents, steps] of Games) {
  for (let seed = 1; seed <= SeedsPerGame; seed++) {
    const counts = checkGame(scenario, twins, agents, seed, steps);
    total += counts.positions;
    passive += counts.passive;
    console.log(`${scenario}${twins ? " with twin unit types" : ""} ${agents.map(agent => agent.name).join(" ")} seed ${seed}: ${counts.positions} positions, ${counts.drafts} in a draft, ${counts.battles} in a battle, up to ${counts.states} unit states in an army`);
  }
}
assert.ok(passive > 0, "no position in a battle against a defeated player");
console.log(`${total} positions rebuilt from their encodings without a difference, ${passive} of them in a battle against a defeated player`);
