// Keep the uneven decode scale in sync with the app's GaugeMode.swift.
const faces = [
  [0, 5, 10, 25, 50, 75, 100],
  [0, 10, 25, 50, 100, 150, 200],
  [0, 25, 50, 100, 150, 200, 300],
  [0, 25, 50, 100, 200, 300, 400],
  [0, 50, 100, 200, 400, 600, 800],
];

export function decodeFace(peak: number) {
  return faces.find((ticks) => peak < ticks[ticks.length - 1]) ?? faces[faces.length - 1];
}

export function arcFraction(value: number, ticks: number[]) {
  if (!(value > 0)) return 0;
  const upper = ticks.findIndex((tick) => tick >= value);
  if (upper < 0) return 1;
  const lower = ticks[upper - 1];
  return (upper - 1 + (value - lower) / (ticks[upper] - lower)) / (ticks.length - 1);
}
