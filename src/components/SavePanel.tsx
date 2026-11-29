import {useState} from "react";
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Paper from "@mui/material/Paper";
import TextField from "@mui/material/TextField";
import Typography from "@mui/material/Typography";
import type GameAPI from "../lib/GameAPI";
import type {GameSave} from "../lib/GameAPI";

interface SavePanelProps {
  mode: "save" | "load";
  api: GameAPI;
  onLoad: (save: GameSave) => void;
  onClose: () => void;
}

const SavePrefix = "graph-conquest-save-";

function savedNames(): string[] {
  return Object.keys(localStorage)
    .filter(key => key.startsWith(SavePrefix))
    .map(key => key.slice(SavePrefix.length))
    .toSorted();
}

/** The games saved in the browser's local storage: the game is saved under a name, or a saved game is loaded; either mode deletes saved games. */
function SavePanel({mode, api, onLoad, onClose}: SavePanelProps) {
  const [names, setNames] = useState(savedNames);
  const [typed, setTyped] = useState("");
  const typedName = typed.trim();

  const save = (name: string) => {
    localStorage.setItem(SavePrefix + name, JSON.stringify(api.toJSON()));
    onClose();
  };
  const load = (name: string) => {
    onLoad(JSON.parse(localStorage.getItem(SavePrefix + name)!) as GameSave);
    onClose();
  };
  const remove = (name: string) => {
    localStorage.removeItem(SavePrefix + name);
    setNames(savedNames());
  };

  return (
    <Paper elevation={4} className="flex-column" sx={{p: 1.5, gap: 1}}>
      <Typography variant="subtitle2">{mode === "save" ? "Save Game" : "Load Game"}</Typography>

      {mode === "save" && (
        <Box sx={{display: "flex", gap: 0.5}}>
          <TextField
            size="small" value={typed} placeholder="Save name" sx={{flex: 1}}
            onChange={event => setTyped(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Enter" && typedName) save(typedName); }}
          />
          <Button variant="contained" size="small" disabled={!typedName} onClick={() => save(typedName)}>
            Save
          </Button>
        </Box>
      )}

      {names.map(name => (
        <Box key={name} sx={{display: "flex", alignItems: "center", gap: 0.5}}>
          <Typography variant="body2" sx={{flex: 1, overflow: "hidden", textOverflow: "ellipsis"}}>{name}</Typography>
          {mode === "save" ? (
            <Button size="small" variant="outlined" sx={{minWidth: 0}} onClick={() => save(name)}>
              Overwrite
            </Button>
          ) : (
            <Button size="small" variant="contained" sx={{minWidth: 0}} onClick={() => load(name)}>
              Load
            </Button>
          )}
          <Button size="small" color="error" variant="text" sx={{minWidth: 0, p: 0.5}} onClick={() => remove(name)}>
            X
          </Button>
        </Box>
      ))}

      {names.length === 0 && mode === "load" && (
        <Typography variant="caption" sx={{color: "text.secondary"}}>No saves found</Typography>
      )}

      <Button size="small" variant="text" sx={{alignSelf: "flex-end"}} onClick={onClose}>
        Close
      </Button>
    </Paper>
  );
}

export default SavePanel;
