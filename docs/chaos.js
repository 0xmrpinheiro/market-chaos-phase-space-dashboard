// Generators and plot inputs shared by the browser and Node tests.
export function logisticMap(count, r, start = 0.231) {
  let x = start;
  for (let i = 0; i < 100; i += 1) x = r * x * (1 - x);
  return Array.from({ length: count }, () => {
    const value = x;
    x = r * x * (1 - x);
    return value;
  });
}

export function uniformNoise(count, seed) {
  // Seeded xorshift32 for a replayable illustration, not a security RNG.
  // Mix the seed first, so that neighboring seeds start far apart.
  let state = seed ^ (seed >>> 16);
  state = Math.imul(state, 0x85ebca6b);
  state = Math.imul(state ^ (state >>> 13), 0xc2b2ae35);
  state = (state ^ (state >>> 16)) || 1;
  return Array.from({ length: count }, () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  });
}

export function successivePairs(values) {
  return values.slice(0, -1).map((value, index) => [value, values[index + 1]]);
}
// Lyapunov exponent of the logistic map, from its formula rather than from data:
// the average of log|f'(x)| = log|r (1 - 2x)| along the orbit, after the same
// 100-step warm-up as logisticMap. Positive means nearby starting points separate.
export function logisticLyapunov(r, steps = 10000, start = 0.231) {
  let x = start;
  for (let i = 0; i < 100; i += 1) x = r * x * (1 - x);
  let sum = 0;
  for (let i = 0; i < steps; i += 1) {
    sum += Math.log(Math.abs(r * (1 - 2 * x)));
    x = r * x * (1 - x);
  }
  return sum / steps;
}

export function describeLyapunov(value) {
  if (value === -Infinity) return { text: '−∞', note: 'a super-stable cycle: nearby points meet at once' };
  const text = value.toFixed(3).replace('-', '−');
  if (value > 0.005) return { text, note: 'chaos: nearby points separate' };
  if (value < -0.005) return { text, note: 'order: nearby points come together' };
  return { text, note: 'at the edge between order and chaos' };
}

/** The readout as one sentence, so it can be a single text node for screen readers. */
export function lyapunovReadout(value) {
  const { text, note } = describeLyapunov(value);
  return `Lyapunov exponent: ${text} per step, ${note}.`;
}
