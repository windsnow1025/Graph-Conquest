/** A source of random numbers in [0, 1). */
export type Random = () => number;

export function pick<T>(items: T[], random: Random): T {
  return items[Math.floor(random() * items.length)];
}
