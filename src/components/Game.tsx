import {useState} from "react";
import Box from "@mui/material/Box";
import Paper from "@mui/material/Paper";
import Typography from "@mui/material/Typography";
import GameAPI from "../lib/GameAPI";
import type {ArmyId, ArmySelection, GameSave} from "../lib/GameAPI";
import {BattlePhase} from "../lib/GameAPI";
import DefaultConfig from "../lib/data/DefaultConfig";
import {actionsOf} from "../ai/Commands";
import type {Command} from "../ai/Commands";
import {Position} from "../ai/Position";
import {keyOfId, attackReady, selectionsOf, actingSide} from "../api/Armies";
import ArmyPanel from "./ArmyPanel";
import AttackPanel from "./AttackPanel";
import BattlePanel from "./BattlePanel";
import ControlPanel from "./ControlPanel";
import GameCanvas from "./GameCanvas";
import type {PlayMode} from "./ModeSelect";
import PlayerPanel from "./PlayerPanel";
import RecruitPanel from "./RecruitPanel";
import type {AllocationDraft} from "./Selection";
import {defaultSelection, destinationsOf, findArmy, openTargets, unallocated} from "./Selection";
import UnitStatsTable from "./UnitStatsTable";
import {useAgentsPlay} from "./useAgentsPlay";
import {useSize} from "./useSize";
import {oneVsOne, wholeAttack} from "./WholeAttack";

interface GameProps {
  mode: PlayMode;
  onMenu: () => void;
}

/** The first seat that agents play in each mode: people play the seats before it. */
const FirstAgentSeat: Record<PlayMode, number> = {local: Infinity, ai: 1, greedy: 1, autoplay: 0};

// The width of the panels beside the map: the rows of a unit picker fit in it
const PanelsWidth = 436;

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * A game from its start to the return to the menu: the position, what the
 * person who decides has selected, the map and the panels beside it. The
 * commands of a person and the actions of an agent are played on the one
 * position.
 */
function Game({mode, onMenu}: GameProps) {
  const firstAgentSeat = FirstAgentSeat[mode];
  // An agent plays whenever one of its players decides, so a person whom an agent attacks chooses their own allocations
  const personDecides = (position: Position) => !position.over && position.decider < firstAgentSeat;
  // A person's decision starts from the default selection; nothing is selected while an agent decides
  const startSelection = (position: Position) => (personDecides(position) ? defaultSelection(position.api) : null);

  const [position, setPosition] = useState(() => new Position(GameAPI.create(DefaultConfig)));
  const [state, setState] = useState(() => position.state);
  const [selection, setSelection] = useState(() => startSelection(position));
  const [draft, setDraft] = useState<AllocationDraft | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [area, size] = useSize<HTMLDivElement>();

  const {api} = position;
  const battle = state.currentBattle;
  const mover = state.players[state.currentPlayerIndex];
  const personDeciding = personDecides(position);

  /**
   * Shows a position. Before that, a person who defends with one army against
   * one army strikes: one target leaves no decision. An attacker is never
   * played for: its attack forecloses the retreat.
   */
  const show = (position: Position) => {
    const battle = position.state.currentBattle;
    if (battle && battle.phase === BattlePhase.DefenderTurn && oneVsOne(battle) && personDecides(position)) {
      position.playAll(actionsOf(position, wholeAttack(battle)));
    }
    setState(position.state);
  };

  const play = (command: Command) => {
    position.playAll(actionsOf(position, command));
    setDraft(null);
    show(position);
  };

  const agentPlayed = () => {
    show(position);
    setSelection(startSelection(position));
  };

  useAgentsPlay(position, !position.over && !personDeciding, firstAgentSeat, mode === "greedy" ? "greedy" : "network", agentPlayed, error => setError(`AI failed: ${messageOf(error)}`));

  const clickNode = (location: string) => {
    if (!personDeciding || battle) return;
    if (selection?.type === "attack") {
      setSelection(null);
    } else if (selection?.type === "army") {
      if (destinationsOf(api, selection).includes(location)) play({type: "move", armyId: selection.armyId, selections: selection.selections, to: location});
      setSelection(null);
    } else if (api.getAttackableLocations().has(location)) {
      setSelection({type: "attack", target: location, attackers: []});
    } else {
      setSelection({type: "node", location});
    }
  };

  const clickArmy = (armyId: ArmyId) => {
    if (!personDeciding) return;
    const key = keyOfId(armyId);
    if (battle) {
      if (api.canAct(armyId)) {
        setDraft({armyId, allocations: [], targetId: null});
      } else if (draft && unallocated(battle, draft) > 0 && openTargets(api, draft).some(targetId => keyOfId(targetId) === key)) {
        setDraft({...draft, targetId: armyId});
      }
      return;
    }
    const own = armyId.owner === mover.name;
    if (selection?.type === "attack") {
      if (!own || !api.getArmiesInRange(selection.target).some(inRange => keyOfId(inRange) === key)) return;
      const others = selection.attackers.filter(attacker => keyOfId(attacker.armyId) !== key);
      const picked = others.length < selection.attackers.length;
      const attackers = picked ? others : [...others, {armyId, selections: selectionsOf(attackReady(findArmy(state, armyId)!))}];
      setSelection({...selection, attackers});
    } else if (own) {
      setSelection({type: "army", armyId, selections: selectionsOf(findArmy(state, armyId)!.units)});
    } else if (selection?.type !== "army" && api.getAttackableLocations().has(armyId.location)) {
      setSelection({type: "attack", target: armyId.location, attackers: []});
    }
  };

  const disband = ({armyId, selections}: ArmySelection) => {
    play({type: "disband", armyId, selections});
    const army = findArmy(position.state, armyId);
    setSelection(army ? {type: "army", armyId, selections: selectionsOf(army.units)} : null);
  };

  const startBattle = (attackers: ArmySelection[], target: string) => {
    play({type: "battle", attackers, target});
    setSelection(null);
  };

  const endTurn = () => {
    play({type: "end"});
    setSelection(startSelection(position));
  };

  const load = (save: GameSave) => {
    const loaded = new Position(GameAPI.fromJSON(save));
    setPosition(loaded);
    show(loaded);
    setSelection(startSelection(loaded));
    setDraft(null);
    setError(null);
  };

  const recruitLocation = personDeciding && !battle && selection?.type === "node" && api.getRecruitLocations().includes(selection.location)
    ? selection.location
    : null;

  return (
    <Box className="local-scroll-root">
      <Box className="local-scroll-unscrollable-x">
        <Box ref={area} className="inflex-fill">
          <GameCanvas
            api={api}
            state={state}
            size={size}
            selection={selection}
            draft={draft}
            personDeciding={personDeciding}
            onNodeClick={clickNode}
            onArmyClick={clickArmy}
            onBackgroundClick={() => (battle ? setDraft(null) : setSelection(null))}
            onFailure={error => setError(`The map failed to start: ${messageOf(error)}`)}
          />
        </Box>
        <Box className="flex-column" sx={{width: PanelsWidth, flexShrink: 0, p: 1, gap: 1, overflowY: "auto"}}>
          <PlayerPanel api={api} state={state}/>
          <UnitStatsTable unitStatsMap={state.unitStatsMap}/>
          {error && (
            <Paper elevation={3} sx={{p: 1}}>
              <Typography variant="body2" sx={{fontWeight: "bold", color: "error.main"}}>
                {error}
              </Typography>
            </Paper>
          )}
          {battle && (
            <Paper elevation={3} className="flex-column" sx={{p: 1.5, gap: 1}}>
              <Typography variant="body2" sx={{fontWeight: "bold"}}>
                Battle at {battle.targetLocation}, round {battle.round}, {actingSide(battle).player.name}'s turn
              </Typography>
              {personDeciding && <BattlePanel api={api} battle={battle} draft={draft} onDraft={setDraft} onPlay={play}/>}
            </Paper>
          )}
          <RecruitPanel api={api} state={state} location={recruitLocation} onPlay={play}/>
          {selection?.type === "army" && (
            <ArmyPanel
              api={api}
              state={state}
              selected={selection}
              onChange={selections => setSelection({...selection, selections})}
              onDisband={() => disband(selection)}
            />
          )}
          {selection?.type === "attack" && (
            <AttackPanel
              state={state}
              target={selection.target}
              attackers={selection.attackers}
              onChange={attackers => setSelection({...selection, attackers})}
              onStart={() => startBattle(selection.attackers, selection.target)}
            />
          )}
          <ControlPanel api={api} turnEndable={personDeciding && !battle} onEndTurn={endTurn} onLoad={load} onMenu={onMenu}/>
        </Box>
      </Box>
    </Box>
  );
}

export default Game;
