import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  describeLyapunov, logisticLyapunov, logisticMap, lyapunovReadout, successivePairs, uniformNoise,
} from '../docs/chaos.js';

test('logistic points are successive values on the update curve', () => {
  const pairs = successivePairs(logisticMap(300, 4));
  assert.equal(pairs.length, 299);
  for (const [x, y] of pairs) {
    assert.ok(x >= 0 && x <= 1);
    assert.equal(y, 4 * x * (1 - x));
  }
});

test('the first logistic values match the Python reference', () => {
  const expected = JSON.parse(readFileSync(new URL('fixtures/logistic_r4.json', import.meta.url)));
  assert.deepEqual(logisticMap(expected.length, 4), expected);
});

test('the 3.20 preset converges to two alternating values', () => {
  const [a, b, c, d] = logisticMap(4, 3.2);
  assert.ok(Math.abs(a - b) > 0.1);
  assert.ok(Math.abs(a - c) < 1e-8);
  assert.ok(Math.abs(b - d) < 1e-8);
});

test('noise is replayable, changes by seed, and stays within the plot axes', () => {
  const samples = uniformNoise(300, 42);
  assert.deepEqual(samples, uniformNoise(300, 42));
  assert.notDeepEqual(samples, uniformNoise(300, 43));
  for (const position of [0, 1, 299]) {
    const values = [42, 43, 44, 45].map((seed) => uniformNoise(300, seed)[position]);
    for (const [a, b] of successivePairs(values)) assert.ok(Math.abs(a - b) > 0.01);
  }
  // Neighboring seeds give unrelated first values: the average gap is 1/3.
  const starts = Array.from({ length: 2000 }, (_, seed) => uniformNoise(1, seed)[0]);
  const gaps = successivePairs(starts).map(([a, b]) => Math.abs(a - b));
  assert.ok(Math.abs(gaps.reduce((sum, gap) => sum + gap) / gaps.length - 1 / 3) < 0.03);
  assert.ok(samples.every((value) => value >= 0 && value < 1));
  assert.deepEqual(successivePairs([0, 0.1, 0.8]), [[0, 0.1], [0.1, 0.8]]);
});
test('the Lyapunov readout matches the values known for this map', () => {
  // Chaos at r = 4: exactly ln 2.
  assert.ok(Math.abs(logisticLyapunov(4) - Math.LN2) < 0.005);
  // Fixed point x = 1 - 1/r: the exponent is ln|2 - r|.
  assert.ok(Math.abs(logisticLyapunov(2.8) - Math.log(0.8)) < 1e-9);
  // 2-cycle at r = 3.2: the mean of ln|r(1 - 2x)| over its two points, about -0.916.
  const r = 3.2;
  const root = Math.sqrt((r - 3) * (r + 1));
  const cycle = [(r + 1 + root) / (2 * r), (r + 1 - root) / (2 * r)];
  const exact = cycle.reduce((sum, x) => sum + Math.log(Math.abs(r * (1 - 2 * x))), 0) / 2;
  assert.ok(Math.abs(logisticLyapunov(r) - exact) < 1e-6);
  assert.equal(describeLyapunov(logisticLyapunov(r)).text, '−0.916');
  // The 3-cycle window inside the chaotic range, and chaos on both sides of it.
  assert.ok(logisticLyapunov(3.83) < -0.3);
  assert.ok(logisticLyapunov(3.7) > 0.3 && logisticLyapunov(3.9) > 0.45);
});

test('the Lyapunov readout explains its sign in words', () => {
  assert.deepEqual(describeLyapunov(Math.LN2), { text: '0.693', note: 'chaos: nearby points separate' });
  assert.equal(describeLyapunov(-0.5).note, 'order: nearby points come together');
  assert.equal(describeLyapunov(0.001).note, 'at the edge between order and chaos');
  assert.equal(describeLyapunov(-Infinity).text, '−∞');
  // At r = 2 the fixed point is x = 0.5, where the slope is zero.
  assert.equal(logisticLyapunov(2), -Infinity);
});

test('the Lyapunov readout is one sentence of plain text that screen readers announce whole', () => {
  assert.equal(lyapunovReadout(Math.LN2), 'Lyapunov exponent: 0.693 per step, chaos: nearby points separate.');
  assert.equal(lyapunovReadout(-0.5), 'Lyapunov exponent: −0.500 per step, order: nearby points come together.');
  const html = readFileSync(new URL('../docs/index.html', import.meta.url), 'utf8');
  // Text only inside the live region: nested elements were not announced reliably.
  const readout = html.match(/<p ([^>]*id="lyapunov-readout"[^>]*)>([^<]*)<\/p>/);
  assert.ok(readout, 'the readout paragraph holds text only');
  assert.match(readout[1], /aria-live="polite"/);
  assert.match(readout[1], /aria-atomic="true"/);
  assert.equal(readout[2], lyapunovReadout(logisticLyapunov(4)));
  const script = readFileSync(new URL('../docs/demo.js', import.meta.url), 'utf8');
  assert.match(script, /byId\('lyapunov-readout'\)\.textContent = lyapunovReadout\(/);
});
