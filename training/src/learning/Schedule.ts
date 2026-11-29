/**
 * How an iteration's decisions are dealt to the scenarios of a run: by a
 * scenario's need, the mean size of the advantages of its decisions in an
 * iteration. A decision teaches in proportion to the size of its advantage,
 * which weights its policy gradient and is the error of its value.
 */
import assert from "node:assert/strict";

/**
 * The share of an iteration's decisions per scenario, in proportion to the scenarios' latest needs. A scenario that
 * has not played has no need yet (null) and gets half, or all when it is the only one.
 */
export function sharesOf(needs: (number | null)[]): number[] {
  const measured = needs.filter(need => need !== null);
  const unmeasured = needs.length - measured.length;
  assert.ok(unmeasured <= 1);
  if (measured.length === 0) return [1];
  const total = measured.reduce((sum, need) => sum + need, 0);
  assert.ok(total > 0);
  return needs.map(need => (need === null ? 0.5 : (1 - 0.5 * unmeasured) * need / total));
}
