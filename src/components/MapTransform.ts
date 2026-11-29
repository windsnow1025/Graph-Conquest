import type {Size} from "./useSize";

export const BaseWidth = 800;
export const BaseHeight = 720;

/** The place of the map in an area: the largest scale at which the map fits, and the offset that centers it. */
export function mapTransform({width, height}: Size): {scale: number; left: number; top: number} {
  const scale = Math.min(width / BaseWidth, height / BaseHeight);
  return {scale, left: (width - BaseWidth * scale) / 2, top: (height - BaseHeight * scale) / 2};
}
