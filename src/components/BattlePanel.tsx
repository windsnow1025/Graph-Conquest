import {useState} from "react";
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Typography from "@mui/material/Typography";
import type GameAPI from "../lib/GameAPI";
import type {BattleData} from "../lib/GameAPI";
import {BattlePhase} from "../lib/GameAPI";
import type {Command} from "../ai/Commands";
import {keyOfId} from "../api/Armies";
import CountStepper from "./CountStepper";
import type {AllocationDraft} from "./Selection";
import {unallocated} from "./Selection";
import {oneVsOne, wholeAttack} from "./WholeAttack";

interface BattlePanelProps {
  api: GameAPI;
  battle: BattleData;
  draft: AllocationDraft | null;
  onDraft: (draft: AllocationDraft | null) => void;
  onPlay: (command: Command) => void;
}

interface SendRowProps {
  target: string;
  max: number;
  onSend: (count: number) => void;
}

function SendRow({target, max, onSend}: SendRowProps) {
  const [count, setCount] = useState(max);
  return (
    <>
      <Typography variant="caption">Units against the army at {target}</Typography>
      <Box sx={{display: "grid", gridTemplateColumns: "1fr 28px 28px 28px auto", alignItems: "center", columnGap: 0.5}}>
        <CountStepper value={count} min={1} max={max} showMax={false} onChange={setCount}/>
        <Button variant="contained" size="small" sx={{width: 72}} onClick={() => onSend(count)}>Send</Button>
      </Box>
    </>
  );
}

/**
 * A person's decision in a battle. Before the first strike of a round, the
 * attacker may retreat, or attack with the whole army when one army fights
 * one army. For the army that drafts an allocation: the count against the
 * target picked, then the strike with the allocations drafted.
 */
function BattlePanel({api, battle, draft, onDraft, onPlay}: BattlePanelProps) {
  if (draft === null) {
    if (battle.phase === BattlePhase.DefenderTurn || battle.actedArmies.size > 0) return null;
    return (
      <Box sx={{display: "flex", gap: 0.5}}>
        {oneVsOne(battle) && (
          <Button variant="contained" size="small" onClick={() => onPlay(wholeAttack(battle))}>Attack</Button>
        )}
        <Button variant="contained" color="error" size="small" onClick={() => onPlay({type: "retreat"})}>Retreat</Button>
      </Box>
    );
  }

  const {targetId} = draft;
  if (targetId !== null) {
    return (
      <SendRow
        key={keyOfId(targetId)}
        target={targetId.location}
        max={Math.min(unallocated(battle, draft), api.getUnitsNeeded(draft.armyId, targetId))}
        onSend={count => onDraft({...draft, allocations: [...draft.allocations, {targetId, count}], targetId: null})}
      />
    );
  }

  if (draft.allocations.length === 0) return null;
  return (
    <Box sx={{display: "flex", gap: 0.5}}>
      <Button variant="contained" size="small" onClick={() => onPlay({type: "allocate", armyId: draft.armyId, allocations: draft.allocations})}>Confirm</Button>
      <Button variant="outlined" size="small" onClick={() => onDraft({...draft, allocations: []})}>Reset</Button>
    </Box>
  );
}

export default BattlePanel;
