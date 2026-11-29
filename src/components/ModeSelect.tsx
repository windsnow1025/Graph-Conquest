import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Typography from "@mui/material/Typography";
import Paper from "@mui/material/Paper";

export type GameMode = "menu" | "local" | "ai" | "greedy" | "autoplay";

export type PlayMode = Exclude<GameMode, "menu">;

interface ModeSelectProps {
  onSelect: (mode: PlayMode) => void;
}

function ModeSelect({onSelect}: ModeSelectProps) {
  return (
    <Box className="local-scroll-root flex-column-center">
      <Paper elevation={3} className="flex-column" sx={{p: 4, gap: 3, minWidth: 300}}>
        <Typography variant="h4" align="center">Graph Conquest</Typography>
        <Button variant="contained" size="large" onClick={() => onSelect("local")}>
          Local Multiplayer
        </Button>
        <Button variant="contained" size="large" color="secondary" onClick={() => onSelect("ai")}>
          vs AI (NN)
        </Button>
        <Button variant="contained" size="large" color="warning" onClick={() => onSelect("greedy")}>
          vs Greedy
        </Button>
        <Button variant="contained" size="large" color="success" onClick={() => onSelect("autoplay")}>
          AI Autoplay
        </Button>
      </Paper>
    </Box>
  );
}

export default ModeSelect;
