import {createRoot} from "react-dom/client";
import {ThemeProvider, createTheme} from "@mui/material/styles";
import CssBaseline from "@mui/material/CssBaseline";
import "./index.css";
import App from "./App";

const Theme = createTheme({
  palette: {mode: "dark"},
  components: {
    MuiButton: {styleOverrides: {root: {textTransform: "none"}}},
  },
});

createRoot(document.getElementById("root")!).render(
  <ThemeProvider theme={Theme}>
    <CssBaseline/>
    <App/>
  </ThemeProvider>,
);
