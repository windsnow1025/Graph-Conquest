import {useEffect, useEffectEvent, useMemo, useRef, useState} from "react";
import {Application, Color, Graphics, Text, Container, TextStyle, FederatedPointerEvent, Ticker, Rectangle} from "pixi.js";
import type GameAPI from "../lib/GameAPI";
import type {ArmyId, GameData, PlayerData, ArmyData} from "../lib/GameAPI";
import {armyIdOf, keyOfId, attackReady, battleUnits, actingSide} from "../api/Armies";
import MapLayout, {type NodeType} from "../data/MapLayout";
import {PlayerColors} from "../data/PlayerColors";
import {MoveColor, AttackColor} from "../data/StatusColors";
import {BaseWidth, BaseHeight, mapTransform} from "./MapTransform";
import type {AllocationDraft, Selection} from "./Selection";
import {destinationsOf, openTargets, unallocated} from "./Selection";
import type {Size} from "./useSize";

interface GameCanvasProps {
  api: GameAPI;
  state: GameData;
  size: Size;
  selection: Selection | null;
  draft: AllocationDraft | null;
  personDeciding: boolean;
  onNodeClick: (location: string) => void;
  onArmyClick: (armyId: ArmyId) => void;
  onBackgroundClick: () => void;
  onFailure: (error: unknown) => void;
}

const ArmyRadius = 14;

/** Whether an army of the player to move has a node to move to and a node to attack. */
interface Prospects {
  hasDestination: boolean;
  hasTarget: boolean;
}

/** What the map marks for the selection outside a battle and for the allocation draft in one. */
interface Marks {
  /** The node selected, or the target of the attack that a person composes. */
  selectedNode: string | null;
  selectedArmyId: ArmyId | null;
  moveDestinations: Set<string>;
  attackableLocations: Set<string>;
  highlightPulse: Set<string>;
  highlightSolid: Set<string>;
  targetPulse: Set<string>;
  /** The units of the drafting army without a target. */
  remaining: number;
}

function marksOf(api: GameAPI, state: GameData, selection: Selection | null, draft: AllocationDraft | null, personDeciding: boolean): Marks {
  const battle = state.currentBattle;
  const selectedNode = selection?.type === "node" ? selection.location : null;
  if (battle) {
    const {player, armies} = actingSide(battle);
    const toAct = armies.map(army => armyIdOf(player.name, army)).filter(armyId => api.canAct(armyId));
    const allocated = draft ? draft.allocations.map(allocation => allocation.targetId) : [];
    return {
      selectedNode,
      selectedArmyId: draft && draft.armyId,
      moveDestinations: new Set(),
      attackableLocations: new Set(),
      highlightPulse: new Set(draft ? [] : toAct.map(keyOfId)),
      highlightSolid: new Set((draft?.targetId ? [...allocated, draft.targetId] : allocated).map(keyOfId)),
      targetPulse: new Set(draft && !draft.targetId ? openTargets(api, draft).map(keyOfId) : []),
      remaining: draft ? unallocated(battle, draft) : 0,
    };
  }
  const army = selection?.type === "army" ? selection : null;
  const attack = selection?.type === "attack" ? selection : null;
  return {
    selectedNode: attack ? attack.target : selectedNode,
    selectedArmyId: army && army.armyId,
    moveDestinations: new Set(army ? destinationsOf(api, army) : []),
    attackableLocations: personDeciding && !army && !attack ? api.getAttackableLocations() : new Set(),
    highlightPulse: new Set(attack ? api.getArmiesInRange(attack.target).map(keyOfId) : []),
    highlightSolid: new Set(attack ? attack.attackers.map(attacker => keyOfId(attacker.armyId)) : []),
    targetPulse: new Set(),
    remaining: 0,
  };
}

function GameCanvas({api, state, size, selection, draft, personDeciding, onNodeClick, onArmyClick, onBackgroundClick, onFailure}: GameCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const appRef = useRef<Application | null>(null);
  const [ready, setReady] = useState(false);
  // The handlers of the latest render: a new handler does not redraw the map
  const nodeClicked = useEffectEvent(onNodeClick);
  const armyClicked = useEffectEvent(onArmyClick);
  const backgroundClicked = useEffectEvent(onBackgroundClick);
  const failed = useEffectEvent(onFailure);

  // Read together with the state: the drawing below runs later, when the game may have moved on
  const prospects = useMemo(() => {
    const prospects = new Map<string, Prospects>();
    if (state.currentBattle) return prospects;
    const player = state.players[state.currentPlayerIndex];
    for (const army of player.armies) {
      const armyId = armyIdOf(player.name, army);
      prospects.set(keyOfId(armyId), {hasDestination: api.getMovableLocations(armyId).length > 0, hasTarget: api.hasAttackTargets(armyId)});
    }
    return prospects;
  }, [api, state]);
  const marks = useMemo(() => marksOf(api, state, selection, draft, personDeciding), [api, state, selection, draft, personDeciding]);

  useEffect(() => {
    const container = containerRef.current!;
    let cancelled = false;
    const app = new Application();

    app.init({
      width: BaseWidth,
      height: BaseHeight,
      background: 0x1a1a2e,
      antialias: true,
      resolution: window.devicePixelRatio,
      autoDensity: true,
    }).then(() => {
      if (cancelled) {
        app.destroy(true);
        return;
      }
      appRef.current = app;
      container.appendChild(app.canvas);
      setReady(true);
    }).catch((error: unknown) => {
      if (!cancelled) failed(error);
    });

    return () => {
      cancelled = true;
      setReady(false);
      if (appRef.current) {
        appRef.current.destroy(true);
        appRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!ready) return;
    const app = appRef.current;
    // A hot reload runs the effects again while `ready` still holds and the application is gone
    if (!app) return;
    const {scale, left, top} = mapTransform(size);

    app.renderer.resize(size.width, size.height);
    for (const child of app.stage.removeChildren()) {
      child.destroy(true); // rebuilt from scratch each pass; free Text textures and Graphics contexts
    }
    app.stage.scale.set(scale);
    app.stage.position.set(left, top);

    // Background hit area for clearing selection on empty-space click
    const bgHit = new Container();
    bgHit.eventMode = "static";
    bgHit.hitArea = new Rectangle(0, 0, BaseWidth, BaseHeight);
    bgHit.on("pointertap", () => backgroundClicked());
    app.stage.addChild(bgHit);

    drawEdges(app, state);
    const nodePulse = drawNodes(app, state, marks.selectedNode, marks.moveDestinations, marks.attackableLocations, nodeClicked);
    const { pulseGraphics: armyPulse, armyPositions } = drawArmies(app, state, prospects, marks.selectedArmyId, marks.highlightPulse, marks.highlightSolid, marks.targetPulse, armyClicked);
    if (draft) {
      drawBattleArrows(app, armyPositions, draft, marks.remaining);
    }
    const pulseGraphics = [...nodePulse, ...armyPulse];

    // Pulse animation
    let elapsed = 0;
    const tickerFn = (ticker: Ticker) => {
      elapsed += ticker.deltaMS;
      const alpha = 0.3 + 0.7 * Math.abs(Math.sin(elapsed * 0.004));
      for (const g of pulseGraphics) {
        g.alpha = alpha;
      }
    };
    if (pulseGraphics.length > 0) {
      app.ticker.add(tickerFn);
    }

    return () => {
      if (pulseGraphics.length > 0 && app.ticker) {
        app.ticker.remove(tickerFn);
      }
    };
  }, [ready, size, state, prospects, marks, draft]);

  return <div ref={containerRef} className="map-canvas"/>;
}

function drawEdges(app: Application, state: GameData) {
  const edges = new Graphics();
  for (const [from, {connections}] of state.gameMap.nodes) {
    for (const to of connections) {
      // An edge is listed at both of its ends
      if (from < to) {
        edges.moveTo(MapLayout[from].x, MapLayout[from].y);
        edges.lineTo(MapLayout[to].x, MapLayout[to].y);
      }
    }
  }
  edges.stroke({width: 2, color: 0x444466});

  app.stage.addChild(edges);
}

const NodeStyles: Record<NodeType, {
  radius: number;
  defaultFill: number;
  defaultStroke: number;
  strokeWidth: number;
}> = {
  home: {radius: 24, defaultFill: 0x334455, defaultStroke: 0x667788, strokeWidth: 3},
  center: {radius: 22, defaultFill: 0x443322, defaultStroke: 0xFFB300, strokeWidth: 3},
  gate: {radius: 18, defaultFill: 0x2a2a44, defaultStroke: 0x8888aa, strokeWidth: 2},
  path: {radius: 16, defaultFill: 0x334455, defaultStroke: 0x667788, strokeWidth: 1.5},
};

function drawNodeShape(g: Graphics, type: NodeType, radius: number) {
  switch (type) {
    case "home":
      for (let i = 0; i < 5; i++) {
        const angle = (i * 2 * Math.PI) / 5 - Math.PI / 2;
        const x = Math.cos(angle) * radius;
        const y = Math.sin(angle) * radius;
        if (i === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.closePath();
      break;
    case "center":
      for (let i = 0; i < 6; i++) {
        const angle = (i * 2 * Math.PI) / 6 - Math.PI / 6;
        const x = Math.cos(angle) * radius;
        const y = Math.sin(angle) * radius;
        if (i === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.closePath();
      break;
    case "gate":
      g.moveTo(0, -radius);
      g.lineTo(radius, 0);
      g.lineTo(0, radius);
      g.lineTo(-radius, 0);
      g.closePath();
      break;
    case "path":
      g.circle(0, 0, radius);
      break;
  }
}

function drawNodes(
  app: Application,
  state: GameData,
  selectedNode: string | null,
  moveDestinations: Set<string>,
  attackableLocations: Set<string>,
  onNodeClick: (location: string) => void,
): Graphics[] {
  const pulseGraphics: Graphics[] = [];

  for (const [name, node] of Object.entries(MapLayout)) {
    const style = NodeStyles[node.type];
    const nodeContainer = new Container();
    nodeContainer.position.set(node.x, node.y);
    nodeContainer.eventMode = "static";
    nodeContainer.cursor = "pointer";
    nodeContainer.on("pointertap", () => {
      onNodeClick(name);
    });

    const shape = new Graphics();
    let fillColor = style.defaultFill;
    let strokeColor = style.defaultStroke;

    const owner = state.nodeOwnership.get(name);
    if (owner) {
      const ownerColor = new Color(PlayerColors[owner.name]).toNumber();
      const r = ((ownerColor >> 16) & 0xFF) * 0.35;
      const g = ((ownerColor >> 8) & 0xFF) * 0.35;
      const b = (ownerColor & 0xFF) * 0.35;
      fillColor = (Math.round(r) << 16) | (Math.round(g) << 8) | Math.round(b);
      strokeColor = ownerColor;
    }

    drawNodeShape(shape, node.type, style.radius);
    shape.fill(fillColor);
    shape.stroke({width: style.strokeWidth, color: strokeColor});
    nodeContainer.addChild(shape);

    if (moveDestinations.has(name)) {
      const ring = new Graphics();
      drawNodeShape(ring, node.type, style.radius + 5);
      ring.stroke({width: 3, color: 0x4CAF50});
      nodeContainer.addChild(ring);
      pulseGraphics.push(ring);
    } else if (attackableLocations.has(name)) {
      const ring = new Graphics();
      drawNodeShape(ring, node.type, style.radius + 5);
      ring.stroke({width: 2.5, color: 0xFF5252});
      nodeContainer.addChild(ring);
      pulseGraphics.push(ring);
    } else if (selectedNode === name) {
      const ring = new Graphics();
      drawNodeShape(ring, node.type, style.radius + 5);
      ring.stroke({width: 2.5, color: 0x42A5F5});
      nodeContainer.addChild(ring);
    }

    const label = new Text({
      text: name,
      style: new TextStyle({
        fontSize: 10,
        fill: 0xcccccc,
        align: "center",
      }),
    });
    label.anchor.set(0.5);
    label.position.set(0, style.radius + 12);
    nodeContainer.addChild(label);

    app.stage.addChild(nodeContainer);
  }
  return pulseGraphics;
}

function drawArmies(
  app: Application,
  state: GameData,
  prospects: Map<string, Prospects>,
  selectedArmyId: ArmyId | null,
  highlightPulse: Set<string>,
  highlightSolid: Set<string>,
  targetPulse: Set<string>,
  onArmyClick: (armyId: ArmyId) => void,
): { pulseGraphics: Graphics[]; armyPositions: Map<string, {x: number, y: number}> } {
  const pulseGraphics: Graphics[] = [];
  const armyPositions = new Map<string, {x: number, y: number}>();
  const selectedKey = selectedArmyId ? keyOfId(selectedArmyId) : null;

  const armiesByLocation = new Map<string, Array<{ army: ArmyData; player: PlayerData }>>();
  for (const player of [...state.players, state.neutralPlayer]) {
    for (const army of player.armies) {
      if (army.units.length === 0) continue;
      if (!armiesByLocation.has(army.location)) {
        armiesByLocation.set(army.location, []);
      }
      armiesByLocation.get(army.location)!.push({army, player});
    }
  }

  const currentPlayer = state.players[state.currentPlayerIndex];

  for (const [location, entries] of armiesByLocation) {
    const node = MapLayout[location];
    const nodeRadius = NodeStyles[node.type].radius;

    entries.forEach((entry, index) => {
      const {army, player} = entry;
      const armyId = armyIdOf(player.name, army);
      const key = keyOfId(armyId);
      const offsetX = (index - (entries.length - 1) / 2) * (ArmyRadius * 2.5);

      const armyX = node.x + offsetX;
      const armyY = node.y - nodeRadius - ArmyRadius - 4;
      armyPositions.set(key, {x: armyX, y: armyY});

      const armyContainer = new Container();
      armyContainer.position.set(armyX, armyY);
      armyContainer.eventMode = "static";
      armyContainer.cursor = "pointer";
      armyContainer.on("pointertap", (e: FederatedPointerEvent) => {
        e.stopPropagation();
        onArmyClick(armyId);
      });

      const color = PlayerColors[player.name];
      const canMove = army.units.some((unit) => unit.remainingMoves > 0);
      const canAtk = attackReady(army).length > 0;
      const isCurrent = player === currentPlayer;
      const exhausted = isCurrent && !canMove && !canAtk && !state.currentBattle;

      // Solid ring: selected, red in a battle and green otherwise
      if (highlightSolid.has(key)) {
        const ring = new Graphics();
        ring.circle(0, 0, ArmyRadius + 2);
        ring.stroke({width: 3, color: state.currentBattle ? 0xFF5252 : 0x4CAF50});
        armyContainer.addChild(ring);
      }
      // Green pulsing ring: an army that can still act in the battle, or join the attack outside one
      else if (highlightPulse.has(key)) {
        const ring = new Graphics();
        ring.circle(0, 0, ArmyRadius + 2);
        ring.stroke({width: 2, color: 0x4CAF50});
        armyContainer.addChild(ring);
        pulseGraphics.push(ring);
      }

      // Red pulsing ring: an enemy that can be targeted
      if (targetPulse.has(key)) {
        const ring = new Graphics();
        ring.circle(0, 0, ArmyRadius + 2);
        ring.stroke({width: 2.5, color: 0xFF5252});
        armyContainer.addChild(ring);
        pulseGraphics.push(ring);
      }

      // Selection highlight ring
      if (key === selectedKey) {
        const ring = new Graphics();
        ring.circle(0, 0, ArmyRadius + 3);
        ring.stroke({width: 2, color: 0xFFD740});
        armyContainer.addChild(ring);
      }

      // Main circle
      const bg = new Graphics();
      bg.circle(0, 0, ArmyRadius);
      bg.fill(color);
      bg.stroke({width: 1, color: exhausted ? 0x666666 : 0xffffff});
      armyContainer.addChild(bg);

      if (exhausted) {
        armyContainer.alpha = 0.45;
      }

      // Status indicators (only outside battle)
      if (isCurrent && !exhausted && !state.currentBattle) {
        const indicators = new Graphics();
        if (canMove) {
          const hasMoveDest = prospects.get(key)!.hasDestination;
          indicators.circle(-ArmyRadius + 3, ArmyRadius - 3, 3);
          indicators.fill(hasMoveDest ? MoveColor : 0x2E7D32);
          indicators.alpha = hasMoveDest ? 1 : 0.4;
        }
        if (canAtk) {
          const hasTarget = prospects.get(key)!.hasTarget;
          indicators.circle(ArmyRadius - 3, ArmyRadius - 3, 3);
          indicators.fill(hasTarget ? AttackColor : 0xB71C1C);
          indicators.alpha = hasTarget ? 1 : 0.4;
        }
        armyContainer.addChild(indicators);
      }

      // Unit count, with the battle contingent when only part of the army is fighting
      const inBattle = battleUnits(army).length;
      const countLabel = new Text({
        text: inBattle > 0 && inBattle < army.units.length ? `${inBattle}/${army.units.length}` : `${army.units.length}`,
        style: new TextStyle({
          fontSize: 11,
          fill: 0xffffff,
          fontWeight: "bold",
          align: "center",
        }),
      });
      countLabel.anchor.set(0.5);
      armyContainer.addChild(countLabel);

      // Unit type initial
      const typeLabel = new Text({
        text: army.unitType.charAt(0),
        style: new TextStyle({
          fontSize: 8,
          fill: 0xffffff,
          align: "center",
        }),
      });
      typeLabel.anchor.set(0.5);
      typeLabel.position.set(0, ArmyRadius + 6);
      armyContainer.addChild(typeLabel);

      app.stage.addChild(armyContainer);
    });
  }
  return { pulseGraphics, armyPositions };
}

function drawBattleArrows(
  app: Application,
  armyPositions: Map<string, {x: number, y: number}>,
  draft: AllocationDraft,
  remaining: number,
) {
  const from = armyPositions.get(keyOfId(draft.armyId))!;

  for (const {targetId, count} of draft.allocations) {
    const to = armyPositions.get(keyOfId(targetId))!;
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const dist = Math.sqrt(dx * dx + dy * dy);

    // Shorten arrow to not overlap army circles
    const nx = dx / dist;
    const ny = dy / dist;
    const startX = from.x + nx * (ArmyRadius + 2);
    const startY = from.y + ny * (ArmyRadius + 2);
    const endX = to.x - nx * (ArmyRadius + 6);
    const endY = to.y - ny * (ArmyRadius + 6);

    // Arrow line + arrowhead
    const arrow = new Graphics();
    arrow.moveTo(startX, startY);
    arrow.lineTo(endX, endY);
    const headSize = 8;
    const angle = Math.atan2(endY - startY, endX - startX);
    arrow.moveTo(endX, endY);
    arrow.lineTo(
      endX - headSize * Math.cos(angle - 0.4),
      endY - headSize * Math.sin(angle - 0.4),
    );
    arrow.moveTo(endX, endY);
    arrow.lineTo(
      endX - headSize * Math.cos(angle + 0.4),
      endY - headSize * Math.sin(angle + 0.4),
    );
    arrow.stroke({width: 2, color: 0xFF5252});
    arrow.alpha = 0.6;
    app.stage.addChild(arrow);

    // Unit count label near the arrowhead
    const labelX = startX + (endX - startX) * 0.85;
    const labelY = startY + (endY - startY) * 0.85;
    const label = new Text({
      text: `${count}`,
      style: new TextStyle({
        fontSize: 11,
        fill: 0xFFD740,
        fontWeight: "bold",
      }),
    });
    label.anchor.set(0.5);
    label.alpha = 0.8;
    label.position.set(labelX, labelY - 8);
    app.stage.addChild(label);
  }

  // Show remaining count near attacker army
  if (remaining > 0) {
    const label = new Text({
      text: `${remaining} left`,
      style: new TextStyle({
        fontSize: 9,
        fill: 0xFFD740,
      }),
    });
    label.anchor.set(0.5);
    label.position.set(from.x, from.y - ArmyRadius - 10);
    app.stage.addChild(label);
  }
}

export default GameCanvas;
