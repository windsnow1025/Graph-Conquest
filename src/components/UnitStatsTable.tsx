import Box from "@mui/material/Box";
import Paper from "@mui/material/Paper";
import Typography from "@mui/material/Typography";
import type {UnitStatsMap} from "../lib/GameAPI";

interface UnitStatsTableProps {
  unitStatsMap: UnitStatsMap;
}

const TableStyle = {
  width: "100%",
  borderCollapse: "collapse",
  "& td, & th": {px: 0.5, py: 0.15, fontSize: "0.65rem", textAlign: "center"},
  "& th": {fontWeight: "bold", borderBottom: "1px solid rgba(255,255,255,0.2)"},
  "& td:first-of-type": {textAlign: "left", fontWeight: "bold"},
};

function UnitStatsTable({unitStatsMap}: UnitStatsTableProps) {
  return (
    <Paper elevation={2} sx={{p: 1}}>
      <Typography variant="caption" sx={{fontWeight: "bold", mb: 0.5, display: "block"}}>
        Unit Stats
      </Typography>
      <Box component="table" sx={TableStyle}>
        <thead><tr><th></th><th>ATK</th><th>DEF</th><th>HP</th><th>RNG</th><th>SPD</th><th>$</th></tr></thead>
        <tbody>
          {Object.entries(unitStatsMap).map(([name, stats]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{stats.attack}</td><td>{stats.defend}</td><td>{stats.health}</td><td>{stats.range}</td><td>{stats.speed}</td><td>{stats.cost}</td>
            </tr>
          ))}
        </tbody>
      </Box>
    </Paper>
  );
}

export default UnitStatsTable;
