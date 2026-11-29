import {useState} from "react";
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Paper from "@mui/material/Paper";
import type GameAPI from "../lib/GameAPI";
import type {GameSave} from "../lib/GameAPI";
import SavePanel from "./SavePanel";

interface ControlPanelProps {
  api: GameAPI;
  /** Whether a person decides outside a battle. */
  turnEndable: boolean;
  onEndTurn: () => void;
  onLoad: (save: GameSave) => void;
  onMenu: () => void;
}

/** The game's controls: the end of the turn, the saved games and the return to the menu. */
function ControlPanel({api, turnEndable, onEndTurn, onLoad, onMenu}: ControlPanelProps) {
  const [saveMode, setSaveMode] = useState<"save" | "load" | null>(null);

  return (
    <Box className="flex-column" sx={{mt: "auto", gap: 1}}>
      {saveMode && <SavePanel mode={saveMode} api={api} onLoad={onLoad} onClose={() => setSaveMode(null)}/>}
      <Paper elevation={2} sx={{p: 1, display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 0.5}}>
        <Button variant="outlined" size="small" onClick={() => setSaveMode("save")}>Save</Button>
        <Button variant="outlined" size="small" onClick={() => setSaveMode("load")}>Load</Button>
        {api.isGameOver() ? (
          <Button variant="contained" size="small" sx={{gridColumn: "span 2"}} onClick={onMenu}>
            Back to Menu
          </Button>
        ) : (
          <>
            <Button variant="contained" color="secondary" size="small" disabled={!turnEndable} onClick={onEndTurn}>
              End Turn
            </Button>
            <Button variant="outlined" size="small" onClick={onMenu}>Menu</Button>
          </>
        )}
      </Paper>
    </Box>
  );
}

export default ControlPanel;
