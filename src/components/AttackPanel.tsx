import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Paper from "@mui/material/Paper";
import Typography from "@mui/material/Typography";
import type {ArmySelection, GameData} from "../lib/GameAPI";
import {keyOfId, attackReady} from "../api/Armies";
import {countOf, findArmy} from "./Selection";
import UnitPicker from "./UnitPicker";

interface AttackPanelProps {
  state: GameData;
  target: string;
  attackers: ArmySelection[];
  onChange: (attackers: ArmySelection[]) => void;
  onStart: () => void;
}

/** The units that the armies picked for an attack send to it, and the start of the battle. */
function AttackPanel({state, target, attackers, onChange, onStart}: AttackPanelProps) {
  const counts = attackers.map(attacker => countOf(attacker.selections));
  const total = counts.reduce((sum, count) => sum + count, 0);

  return (
    <Paper elevation={3} className="flex-column" sx={{p: 1.5, gap: 1}}>
      <Typography variant="body2" sx={{fontWeight: "bold"}}>Attack on {target}</Typography>
      {attackers.map(({armyId, selections}) => (
        <Box key={keyOfId(armyId)}>
          <Typography variant="caption" sx={{fontWeight: "bold"}}>{armyId.unitType} at {armyId.location}</Typography>
          <UnitPicker
            units={attackReady(findArmy(state, armyId)!)}
            selected={selections}
            onChange={selections => onChange(attackers.map(attacker => (attacker.armyId === armyId ? {armyId, selections} : attacker)))}
          />
        </Box>
      ))}
      <Button variant="contained" color="error" size="small" disabled={counts.length === 0 || counts.includes(0)} onClick={onStart}>
        Start Battle ({total})
      </Button>
    </Paper>
  );
}

export default AttackPanel;
