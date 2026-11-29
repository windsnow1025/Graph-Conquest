/** A numeric argument of a script, at least the given minimum; the usage text ends the error of a missing or invalid one. */
export function numberOf(text: string | undefined, name: string, minimum: number, usage: string): number {
  const value = text === undefined || text.trim() === "" ? NaN : Number(text);
  if (!(value >= minimum)) throw new Error(`<${name}> must be a number, at least ${minimum}\n${usage}`);
  return value;
}

/** A whole-number argument of a script, at least the given minimum. */
export function countOf(text: string | undefined, name: string, minimum: number, usage: string): number {
  const value = numberOf(text, name, minimum, usage);
  if (!Number.isInteger(value)) throw new Error(`<${name}> must be a whole number\n${usage}`);
  return value;
}
