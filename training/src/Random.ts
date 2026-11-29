import type {Random} from "../../src/ai/Random";

/** A mulberry32 generator. */
export function seededRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A whole number from low to high, both included. */
export function between(random: Random, low: number, high: number): number {
  return low + Math.floor(random() * (high - low + 1));
}

// Larger than any part of a seed
const SeedBase = 100003;

/** The seed of a part of a seeded task, distinct for distinct parts: the parts are digits after the seed in a large base. */
export function partSeed(seed: number, ...parts: number[]): number {
  return parts.reduce((derived, part) => derived * SeedBase + part, seed);
}
