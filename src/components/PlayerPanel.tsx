import Box from "@mui/material/Box";
import Chip from "@mui/material/Chip";
import Paper from "@mui/material/Paper";
import Typography from "@mui/material/Typography";
import type GameAPI from "../lib/GameAPI";
import type {GameData} from "../lib/GameAPI";
import {PlayerColors} from "../data/PlayerColors";

interface PlayerPanelProps {
  api: GameAPI;
  state: GameData;
}

function PlayerPanel({api, state}: PlayerPanelProps) {
  const mover = state.players[state.currentPlayerIndex];
  const winner = api.getWinner();

  return (
    <Paper elevation={2} sx={{p: 1}}>
      <Typography variant="caption" sx={{fontWeight: "bold", display: "block", mb: 0.5}}>
        Turn {state.turnCount}
      </Typography>
      <Box sx={{display: "grid", gridTemplateColumns: `repeat(${state.players.length}, 1fr)`, columnGap: 1}}>
        {state.players.map((player) => {
          const color = PlayerColors[player.name];
          const units = player.armies.reduce((sum, army) => sum + army.units.length, 0);
          const income = api.getNodeIncome(player.name);
          const upkeep = api.getUpkeep(player.name);
          const interest = Math.floor(player.money * state.interestRate);
          const net = income + interest - upkeep;
          return (
            <Box key={player.name} sx={{opacity: player.defeated ? 0.4 : 1, borderLeft: `3px solid ${player === mover ? color : "transparent"}`, pl: 0.5}}>
              <Box sx={{display: "flex", alignItems: "center", gap: 0.5, mb: 0.25}}>
                <Chip label={player.name} size="small" sx={{bgcolor: color, color: "common.white", height: 18, fontSize: "0.65rem"}}/>
                {player.defeated && <Typography component="span" sx={{color: "error.main", fontSize: "0.65rem", lineHeight: "18px"}}>Defeated</Typography>}
              </Box>
              <Box component="table" sx={{width: "100%", "& td": {fontSize: "0.65rem", py: 0}, "& td:last-child": {textAlign: "right"}}}>
                <tbody>
                  <tr><td>Cash</td><td>${player.money}</td></tr>
                  <tr><td>Units</td><td>{units}</td></tr>
                  <tr><td>Income</td><td>+{income}</td></tr>
                  <tr><td>Interest ({state.interestRate * 100}%)</td><td>+{interest}</td></tr>
                  <tr><td>Upkeep</td><Box component="td" sx={{color: upkeep > 0 ? "error.main" : undefined}}>-{upkeep}</Box></tr>
                  <tr><td><b>Net/turn</b></td><Box component="td" sx={{color: net >= 0 ? "success.main" : "error.main", fontWeight: "bold"}}>{net >= 0 ? "+" : ""}{net}</Box></tr>
                </tbody>
              </Box>
            </Box>
          );
        })}
      </Box>
      {api.isGameOver() && (
        <Typography variant="body2" sx={{fontWeight: "bold", mt: 0.5, color: winner ? PlayerColors[winner] : undefined}}>
          {winner ? `${winner} Wins!` : "Draw!"}
        </Typography>
      )}
    </Paper>
  );
}

export default PlayerPanel;
