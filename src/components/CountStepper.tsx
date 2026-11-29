import Button from "@mui/material/Button";
import Slider from "@mui/material/Slider";
import Typography from "@mui/material/Typography";

interface CountStepperProps {
  value: number;
  min: number;
  max: number;
  /** Whether the maximum is shown after the value. */
  showMax: boolean;
  onChange: (value: number) => void;
}

/** A count chosen with a slider or in steps of 1. It takes 4 cells of its parent's grid: slider, minus, value, plus. */
function CountStepper({value, min, max, showMax, onChange}: CountStepperProps) {
  return (
    <>
      <Slider size="small" value={value} min={min} max={max} onChange={(_, next) => onChange(next)}/>
      <Button size="small" variant="text" sx={{minWidth: 0, p: 0}} onClick={() => onChange(Math.max(min, value - 1))}>-</Button>
      <Typography variant="body2" sx={{textAlign: "center", fontVariantNumeric: "tabular-nums"}}>
        {showMax ? `${value}/${max}` : value}
      </Typography>
      <Button size="small" variant="text" sx={{minWidth: 0, p: 0}} onClick={() => onChange(Math.min(max, value + 1))}>+</Button>
    </>
  );
}

export default CountStepper;
