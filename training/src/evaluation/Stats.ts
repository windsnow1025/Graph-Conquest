// 97.5% quantiles of Student's t distribution for 1 to 30 degrees of freedom
const T975 = [
  12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
  2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
  2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
];
const Z975 = 1.96;

/** The 97.5% quantile of Student's t distribution; beyond the table, the normal quantile with its first 2 corrections. */
function t975(freedom: number): number {
  if (freedom <= T975.length) return T975[freedom - 1];
  const z = Z975;
  return z + (z ** 3 + z) / (4 * freedom) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * freedom ** 2);
}

export function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** The mean of 2 or more independent values and the half-width of its 95% interval (Student's t). */
export function meanInterval(values: number[]): {mean: number; margin: number} {
  const m = mean(values);
  const variance = values.reduce((sum, value) => sum + (value - m) ** 2, 0) / (values.length - 1);
  return {mean: m, margin: t975(values.length - 1) * Math.sqrt(variance / values.length)};
}
