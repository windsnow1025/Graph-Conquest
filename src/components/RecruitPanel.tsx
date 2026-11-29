import {useState} from "react";
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import MenuItem from "@mui/material/MenuItem";
import Paper from "@mui/material/Paper";
import Select from "@mui/material/Select";
import Typography from "@mui/material/Typography";
import type GameAPI from "../lib/GameAPI";
import type {GameData} from "../lib/GameAPI";
import type {Command} from "../ai/Commands";
import CountStepper from "./CountStepper";

interface RecruitPanelProps {
  api: GameAPI;
  state: GameData;
  /** The recruit node at which the person recruits; null while the person recruits nowhere, which closes the panel. */
  location: string | null;
  onPlay: (command: Command) => void;
}

/** The unit type and the count to recruit at a node. The panel stays mounted while it is closed, so the choice outlasts the closing. */
function RecruitPanel({api, state, location, onPlay}: RecruitPanelProps) {
  const [unitType, setUnitType] = useState(() => Object.keys(state.unitStatsMap)[0]);
  const [chosen, setChosen] = useState(1);
  if (location === null) return null;

  const mover = state.players[state.currentPlayerIndex];
  const max = Math.max(1, Math.floor(mover.money / state.unitStatsMap[unitType].cost));
  const count = Math.min(chosen, max);

  return (
    <Paper elevation={3} className="flex-column" sx={{p: 1.5, gap: 1}}>
      <Typography variant="body2" sx={{fontWeight: "bold"}}>Recruit at {location}</Typography>
      <Select size="small" value={unitType} onChange={(event) => setUnitType(event.target.value)} fullWidth>
        {Object.entries(state.unitStatsMap).map(([name, stats]) => (
          <MenuItem key={name} value={name}>{name} (${stats.cost})</MenuItem>
        ))}
      </Select>
      <Box sx={{display: "grid", gridTemplateColumns: "1fr 28px 28px 28px auto", alignItems: "center", columnGap: 0.5}}>
        <CountStepper value={count} min={1} max={max} showMax={false} onChange={setChosen}/>
        <Button
          variant="contained" size="small" sx={{width: 72}}
          disabled={!api.canBuy(unitType, count)}
          onClick={() => onPlay({type: "recruit", unitType, location, count})}
        >
          Recruit
        </Button>
      </Box>
    </Paper>
  );
}

export default RecruitPanel;
