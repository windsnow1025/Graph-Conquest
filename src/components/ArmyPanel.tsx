import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Paper from "@mui/material/Paper";
import Typography from "@mui/material/Typography";
import type GameAPI from "../lib/GameAPI";
import type {ArmySelection, GameData, UnitSelection} from "../lib/GameAPI";
import {countOf, destinationsOf, findArmy} from "./Selection";
import UnitPicker from "./UnitPicker";

interface ArmyPanelProps {
  api: GameAPI;
  state: GameData;
  selected: ArmySelection;
  onChange: (selections: UnitSelection[]) => void;
  onDisband: () => void;
}

/** The units of the selected army to move or disband. */
function ArmyPanel({api, state, selected, onChange, onDisband}: ArmyPanelProps) {
  const army = findArmy(state, selected.armyId)!;
  const count = countOf(selected.selections);
  const hint = count === 0
    ? {text: "Select units to move or disband", warning: false}
    : destinationsOf(api, selected).length > 0
      ? {text: `Click a highlighted node to move ${count} ${count === 1 ? "unit" : "units"}`, warning: false}
      : selected.selections.some(selection => selection.remainingMoves === 0)
        ? {text: "Some selected units have no moves left", warning: true}
        : {text: "No node within reach of the selected units", warning: true};

  return (
    <Paper elevation={3} className="flex-column" sx={{p: 1.5, gap: 1}}>
      <Typography variant="body2" sx={{fontWeight: "bold"}}>
        {army.units.length} {army.unitType} at {army.location}
      </Typography>
      <UnitPicker units={army.units} selected={selected.selections} onChange={onChange}/>
      <Box sx={{display: "flex", alignItems: "center", gap: 0.5}}>
        <Typography variant="caption" sx={{flex: 1, color: hint.warning ? "warning.main" : "text.secondary"}}>
          {hint.text}
        </Typography>
        <Button variant="contained" color="error" size="small" sx={{width: 72}} disabled={count === 0} onClick={onDisband}>
          Disband
        </Button>
      </Box>
    </Paper>
  );
}

export default ArmyPanel;
