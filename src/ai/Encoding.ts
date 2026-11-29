/**
 * A position as the network reads it, from one player's perspective, without
 * loss: 2 positions that differ in anything the rules read are encoded
 * differently (training/scripts/test/testEncoding.ts rebuilds the position
 * from its encoding), as long as the scaled counts and money stay distinct in
 * 32-bit floats (money below 13,000,000).
 * Nothing in it depends on the map, the number of players or the set of unit
 * types: a player is described by its relation to the perspective player and
 * its place in the turn order, a unit type by its stats.
 *
 * The encoding is rows of numbers: one global row, a row per node, a row per
 * token, and for the decider a row per action. A token is a span of units, a
 * stretch of consecutive units of an army that agree in state and battle
 * membership, or a unit type that a recruit node recruits (a catalog token).
 * A node row and a token row end with an owner block, which describes the
 * owner of the node or of the units. The column lists below name every column
 * in order.
 *
 * Remaining moves and attack readiness are those of the player to move only:
 * every other player's are reset before that player acts. The order of an
 * army's units and of a player's armies is kept (places) because the rules
 * read it; the seat of the player to move because the round ends
 * after the last seat; the place of a unit type because 2 types may share
 * their stats.
 */
import type {ArmyData, ArmyId, PlayerData, UnitData, UnitStats} from "../lib/GameAPI";
import {BattlePhase} from "../lib/GameAPI";
import type {UnitState} from "../api/Armies";
import {keyOf, keyOfId, armyIdOf, sameState, stateKey} from "../api/Armies";
import type {Action, Position} from "./Position";
import {countOf} from "./Position";

export const GlobalColumns = [
  "progress", "roundsLeft", "armyAttacks", "interestRate", "upkeepRate", "players", "undefeated",
  "battle", "battleRound", "attackerPhase", "attackDraft", "allocationDraft", "deciding", "moverSeat",
] as const;

/** The owner of a node or of units: by relation to the perspective player (self, opponent, none for an unowned node and neutral units) and by seat. */
export const OwnerColumns = [
  "self", "opponent", "none", "toMove", "seatsAfterMover", "seatsAfterPerspective", "defeated",
  "moneyLog", "money", "income", "upkeep",
] as const;

export const NodeColumns = ["income", "recruit", "battleTarget", "draftTarget"] as const;

export const TokenColumns = [
  "catalog",
  // The unit type
  "attack", "defend", "health", "range", "speed", "cost",
  // The span
  "healthLeft", "moves", "ready", "inBattle", "countLog", "count", "armyPlace", "spanPlace",
  // The army in the battle
  "attacker", "defender", "acted", "attacksLeft", "sidePlace",
  // The attack draft: units of the span committed, place of the army among the attackers
  "committedLog", "committed", "attackerPlace",
  // The allocation draft: the army that allocates, units allocated against the army
  "allocating", "allocatedLog", "allocated",
  "typePlace",
] as const;

export const ActionTypes = ["move", "disband", "recruit", "commit", "launch", "allocate", "strike", "retreat", "end"] as const;

/** An action: its type, its count, the count as a share of the units available to it, and for an allocation the units still needed to destroy the target. */
export const ActionColumns = [...ActionTypes, "countLog", "count", "share", "whole", "neededLog", "needed", "enough"] as const;

export const GlobalSize = GlobalColumns.length;
export const NodeSize = NodeColumns.length + OwnerColumns.length;
export const TokenSize = TokenColumns.length + OwnerColumns.length;
export const ActionSize = ActionColumns.length;
/** The entities an action row refers to: source token, source node, target node, target token. */
export const ActionReferences = 4;

export const IncomeScale = 10;
export const LinearScale = 100;
export const PlaceScale = 16;
export const PlayerScale = 4;
export const AttackScale = 5;
export const RateScale = 10;
export const StatScales: UnitStats = {attack: 10, defend: 10, health: 20, range: 2, speed: 2, cost: 2};
const LogScale = 5;

export interface Encoding {
  /** Row-major [nodes × NodeSize], nodes in map order. */
  nodes: Float32Array;
  /** Per node, the indices of its neighbors. */
  neighbors: number[][];
  globals: Float32Array;
  /** Row-major [tokens × TokenSize]. */
  tokens: Float32Array;
  /** The node of each token. */
  tokenNodes: Int32Array;
}

export interface ActionRows {
  /** Row-major [actions × ActionSize]. */
  features: Float32Array;
  /** Row-major [actions × ActionReferences]; -1 for an entity the action does not have. */
  references: Int32Array;
}

type Row<Columns extends readonly string[]> = Record<Columns[number], number>;

function rowOf<Columns extends readonly string[]>(columns: Columns, row: Row<Columns>): number[] {
  return columns.map((column: Columns[number]) => row[column]);
}

function zeros<Columns extends readonly string[]>(columns: Columns): Row<Columns> {
  return Object.fromEntries(columns.map(column => [column, 0])) as Row<Columns>;
}

/** The place of each column in its row. */
export function offsetsOf<Columns extends readonly string[]>(columns: Columns): Row<Columns> {
  return Object.fromEntries(columns.map((column, i) => [column, i])) as Row<Columns>;
}

function logScaled(value: number): number {
  return Math.sign(value) * Math.log1p(Math.abs(value)) / LogScale;
}

// The owner block of a catalog token, which has no owner, and of an unowned node and neutral units
const BlankOwner = rowOf(OwnerColumns, zeros(OwnerColumns));
const NoneOwner = rowOf(OwnerColumns, {...zeros(OwnerColumns), none: 1});
const NoSpan = zeros(TokenColumns);
const ActionOffsets = offsetsOf(ActionColumns);

interface Span {
  unit: UnitData;
  moves: number;
  ready: boolean;
  count: number;
}

function spansOf(army: ArmyData, toMove: boolean): Span[] {
  const spans: Span[] = [];
  for (const unit of army.units) {
    const moves = toMove ? unit.remainingMoves : 0;
    const ready = toMove && unit.canAttack;
    const last = spans.at(-1);
    if (last && last.unit.currentHealth === unit.currentHealth && last.moves === moves && last.ready === ready && last.unit.inBattle === unit.inBattle) last.count++;
    else spans.push({unit, moves, ready, count: 1});
  }
  return spans;
}

/** An army's part in the battle. */
interface BattleRole {
  attacker: boolean;
  /** The army's place among the armies of its side. */
  place: number;
  acted: boolean;
  attacksLeft: number;
}

export class Encoder {
  readonly encoding: Encoding;
  private readonly position: Position;
  private readonly player: number;
  private readonly nodeIndex: Map<string, number>;
  private readonly ownerBlocks = new Map<string, number[]>();
  private readonly tokens: number[] = [];
  private readonly tokenNodes: number[] = [];
  /** The catalog token of a unit type at a node. */
  private readonly catalog = new Map<string, number>();
  /** The first span of the units in one state of an army of the player to move, outside a battle. */
  private readonly groups = new Map<string, number>();
  /** The first span in the battle of an army. */
  private readonly battleArmies = new Map<string, number>();

  /** Encodes the position from the perspective of a player. */
  constructor(position: Position, player: number) {
    this.position = position;
    this.player = player;
    const nodes = position.state.gameMap.nodes;
    this.nodeIndex = new Map([...nodes.keys()].map((name, i) => [name, i]));
    this.addCatalogTokens();
    this.addSpanTokens();
    this.encoding = {
      nodes: this.nodeRows(),
      neighbors: [...nodes.values()].map(node => [...node.connections].map(name => this.nodeIndex.get(name)!)),
      globals: this.globalRow(),
      tokens: Float32Array.from(this.tokens),
      tokenNodes: Int32Array.from(this.tokenNodes),
    };
  }

  /** The rows of the position's actions, family by family in the order given. */
  actionRows(families: Action[][]): ActionRows {
    const count = families.reduce((sum, family) => sum + family.length, 0);
    const features = new Float32Array(count * ActionSize);
    const references = new Int32Array(count * ActionReferences);
    let i = 0;
    for (const family of families) {
      const first = family[0];
      const available = countOf(family.at(-1)!);
      const needed = first.type === "allocate" ? this.position.neededAgainst(first.armyId, first.targetId) : 0;
      for (const action of family) {
        const row = i * ActionSize;
        features[row + ActionOffsets[action.type]] = 1;
        const units = countOf(action);
        if (units > 0) {
          features[row + ActionOffsets.countLog] = logScaled(units);
          features[row + ActionOffsets.count] = units / LinearScale;
          features[row + ActionOffsets.share] = units / available;
          features[row + ActionOffsets.whole] = Number(units === available);
          features[row + ActionOffsets.neededLog] = logScaled(needed);
          features[row + ActionOffsets.needed] = needed / LinearScale;
          features[row + ActionOffsets.enough] = Number(needed > 0 && units >= needed);
        }
        references.set(this.referencesOf(action), i * ActionReferences);
        i++;
      }
    }
    return {features, references};
  }

  private globalRow(): Float32Array {
    const {state, draft} = this.position;
    const battle = state.currentBattle;
    return Float32Array.from(rowOf(GlobalColumns, {
      progress: state.turnCount / state.maxTurns,
      roundsLeft: (state.maxTurns - state.turnCount) / LinearScale,
      armyAttacks: state.maxArmyAttacks / AttackScale,
      interestRate: state.interestRate * RateScale,
      upkeepRate: state.upkeepRate * RateScale,
      players: state.players.length / PlayerScale,
      undefeated: state.players.filter(player => !player.defeated).length / PlayerScale,
      battle: Number(battle !== null),
      battleRound: battle ? battle.round / AttackScale : 0,
      attackerPhase: Number(battle?.phase === BattlePhase.AttackerTurn),
      attackDraft: Number(draft?.type === "attack"),
      allocationDraft: Number(draft?.type === "allocation"),
      deciding: Number(this.position.decider === this.player),
      moverSeat: state.currentPlayerIndex / PlayerScale,
    }));
  }

  private nodeRows(): Float32Array {
    const {state, draft} = this.position;
    const rows = new Float32Array(this.nodeIndex.size * NodeSize);
    for (const [name, {data}] of state.gameMap.nodes) {
      rows.set([
        ...rowOf(NodeColumns, {
          income: data.income / IncomeScale,
          recruit: Number(data.canRecruit),
          battleTarget: Number(state.currentBattle?.targetLocation === name),
          draftTarget: Number(draft?.type === "attack" && draft.target === name),
        }),
        ...this.ownerBlock(state.nodeOwnership.get(name) ?? null),
      ], this.nodeIndex.get(name)! * NodeSize);
    }
    return rows;
  }

  private ownerBlock(owner: PlayerData | null): number[] {
    const {api, state} = this.position;
    const seat = owner === null ? -1 : state.players.indexOf(owner);
    if (seat < 0) return NoneOwner;
    let block = this.ownerBlocks.get(owner!.name);
    if (!block) {
      const players = state.players.length;
      block = rowOf(OwnerColumns, {
        self: Number(seat === this.player),
        opponent: Number(seat !== this.player),
        none: 0,
        toMove: Number(seat === state.currentPlayerIndex),
        seatsAfterMover: ((seat - state.currentPlayerIndex + players) % players) / PlayerScale,
        seatsAfterPerspective: ((seat - this.player + players) % players) / PlayerScale,
        defeated: Number(owner!.defeated),
        moneyLog: logScaled(owner!.money),
        money: owner!.money / LinearScale,
        income: api.getNodeIncome(owner!.name) / LinearScale,
        upkeep: api.getUpkeep(owner!.name) / LinearScale,
      });
      this.ownerBlocks.set(owner!.name, block);
    }
    return block;
  }

  private addToken(location: string, row: Row<typeof TokenColumns>, owner: number[]): number {
    this.tokenNodes.push(this.nodeIndex.get(location)!);
    this.tokens.push(...rowOf(TokenColumns, row), ...owner);
    return this.tokenNodes.length - 1;
  }

  /** The columns of a unit type. */
  private typeColumns(unitType: string, stats: UnitStats): Pick<Row<typeof TokenColumns>, keyof UnitStats | "typePlace"> {
    return {
      attack: stats.attack / StatScales.attack,
      defend: stats.defend / StatScales.defend,
      health: stats.health / StatScales.health,
      range: stats.range / StatScales.range,
      speed: stats.speed / StatScales.speed,
      cost: stats.cost / StatScales.cost,
      typePlace: Object.keys(this.position.state.unitStatsMap).indexOf(unitType) / PlaceScale,
    };
  }

  private addCatalogTokens(): void {
    const {state} = this.position;
    for (const [name, {data}] of state.gameMap.nodes) {
      if (!data.canRecruit) continue;
      for (const [unitType, stats] of Object.entries(state.unitStatsMap)) {
        this.catalog.set(keyOf({location: name, unitType}), this.addToken(name, {...NoSpan, catalog: 1, ...this.typeColumns(unitType, stats)}, BlankOwner));
      }
    }
  }

  /** The part in the battle of each army in it, by army identifier key. */
  private battleRoles(): Map<string, BattleRole> {
    const battle = this.position.state.currentBattle;
    const roles = new Map<string, BattleRole>();
    if (!battle) return roles;
    const sides: [attacker: boolean, owner: PlayerData, armies: ArmyData[]][] = [
      [true, battle.attackerPlayer, battle.attackerArmies],
      [false, battle.defenderPlayer, battle.defenderArmies],
    ];
    for (const [attacker, owner, armies] of sides) {
      armies.forEach((army, place) => roles.set(keyOfId(armyIdOf(owner.name, army)), {
        attacker, place, acted: battle.actedArmies.has(army), attacksLeft: battle.remainingAttacks.get(army)!,
      }));
    }
    return roles;
  }

  private addSpanTokens(): void {
    const {state, draft, mover} = this.position;
    const roles = this.battleRoles();
    const attackers = draft?.type === "attack" ? draft.attackers : [];
    const allocatingKey = draft?.type === "allocation" ? keyOfId(draft.armyId) : null;

    for (const owner of [...state.players, state.neutralPlayer]) {
      const toMove = owner === mover;
      const block = this.ownerBlock(owner);
      // An army destroyed in the battle in progress stays listed, without units, until the battle ends
      owner.armies.filter(army => army.units.length > 0).forEach((army, armyPlace) => {
        const armyId = armyIdOf(owner.name, army);
        const key = keyOfId(armyId);
        const role = roles.get(key);
        const attackerPlace = toMove ? attackers.findIndex(attacker => keyOf(attacker.armyId) === keyOf(army)) : -1;
        const committed = attackerPlace < 0 ? [] : attackers[attackerPlace].selections.map(selection => ({...selection}));
        const allocated = this.position.allocatedTo(armyId);
        const type = this.typeColumns(army.unitType, army.unitStats);

        spansOf(army, toMove).forEach((span, spanPlace) => {
          // The units committed in a state are its first ones, so the spans are filled in order
          const selection = committed.find(selection => sameState(selection, span.unit));
          const commit = selection ? Math.min(selection.count, span.count) : 0;
          if (selection) selection.count -= commit;

          const inBattle = span.unit.inBattle;
          const token = this.addToken(army.location, {
            ...NoSpan,
            ...type,
            healthLeft: span.unit.currentHealth / army.unitStats.health,
            moves: span.moves / StatScales.speed,
            ready: Number(span.ready),
            inBattle: Number(inBattle),
            countLog: logScaled(span.count),
            count: span.count / LinearScale,
            armyPlace: armyPlace / PlaceScale,
            spanPlace: spanPlace / PlaceScale,
            attacker: Number(inBattle && role!.attacker),
            defender: Number(inBattle && !role!.attacker),
            acted: Number(inBattle && role!.acted),
            attacksLeft: inBattle ? role!.attacksLeft / AttackScale : 0,
            sidePlace: inBattle ? role!.place / PlaceScale : 0,
            committedLog: logScaled(commit),
            committed: commit / LinearScale,
            attackerPlace: (attackerPlace + 1) / PlaceScale,
            allocating: Number(inBattle && key === allocatingKey),
            allocatedLog: inBattle ? logScaled(allocated) : 0,
            allocated: inBattle ? allocated / LinearScale : 0,
          }, block);

          const group = this.groupKey(armyId, span.unit);
          if (toMove && !inBattle && !this.groups.has(group)) this.groups.set(group, token);
          if (inBattle && !this.battleArmies.has(key)) this.battleArmies.set(key, token);
        });
      });
    }
  }

  private groupKey(armyId: ArmyId, state: UnitState): string {
    return `${keyOf(armyId)}|${stateKey(state)}`;
  }

  private referencesOf(action: Action): number[] {
    const node = (name: string) => this.nodeIndex.get(name)!;
    switch (action.type) {
      case "move":
        return [this.groups.get(this.groupKey(action.armyId, action.units))!, node(action.armyId.location), node(action.to), -1];
      case "disband":
        return [this.groups.get(this.groupKey(action.armyId, action.units))!, node(action.armyId.location), -1, -1];
      case "recruit":
        return [this.catalog.get(keyOf(action))!, node(action.location), -1, -1];
      case "commit":
        return [this.groups.get(this.groupKey(action.armyId, action.units))!, node(action.armyId.location), node(action.target), -1];
      case "launch": {
        const draft = this.position.draft;
        if (draft?.type !== "attack") throw new Error("Launch without an attack draft");
        return [-1, -1, node(draft.target), -1];
      }
      case "allocate":
        return [
          this.battleArmies.get(keyOfId(action.armyId))!, node(action.armyId.location),
          node(action.targetId.location), this.battleArmies.get(keyOfId(action.targetId))!,
        ];
      case "strike":
        return [this.battleArmies.get(keyOfId(action.armyId))!, node(action.armyId.location), -1, -1];
      case "retreat":
      case "end":
        return [-1, -1, -1, -1];
    }
  }
}
