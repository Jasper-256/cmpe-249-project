import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Euler, Quaternion, Vector3 } from 'three';
import { fit } from './src/pose.js';

const marks = Array.from(
  { length: 18 },
  (_, i) => new Vector3(Math.sin(i * 1.13), Math.cos(i * 2.22), Math.sin(i * 0.55) * 0.6),
);
test('noise-free observations recover known rotations and depths', () => {
  for (const dist of [2, 3.8, 6]) {
    for (const n of [6, 12, 18]) {
      const q = new Quaternion().setFromEuler(new Euler(-0.7, n * 0.2, dist));
      const result = fit({ marks, q, dist, focal: 820 }, 0, n);
      assert.ok(result.angle < 0.0001);
      assert.equal(result.observations.length, n);
    }
  }
});
test('the requested pixel displacement is applied before fitting', () => {
  const result = fit({ marks, q: new Quaternion(), dist: 4, focal: 650 }, 18, 12);
  assert.ok(result.angle > 0.01 && result.angle <= 180);
  result.observations.forEach(([x, y], i) => {
    const [a, b] = result.truth[i];
    assert.ok(Math.abs(Math.hypot(a - x, b - y) - 18) < 1e-6);
  });
});
