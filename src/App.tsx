import {useState} from "react";
import Game from "./components/Game";
import ModeSelect from "./components/ModeSelect";
import type {GameMode} from "./components/ModeSelect";

function App() {
  const [mode, setMode] = useState<GameMode>("menu");

  return mode === "menu"
    ? <ModeSelect onSelect={setMode}/>
    : <Game mode={mode} onMenu={() => setMode("menu")}/>;
}

export default App;
