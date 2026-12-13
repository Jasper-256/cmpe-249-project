import { Vector3, Quaternion } from 'three';

// Small reprojection least-squares example. Camera depth is positive along -Z.
// A synthetic reference provides noisy 2D observations, never a network prediction.
const project = (marks, q, t, f) =>
  marks.map((p) => {
    const v = p.clone().applyQuaternion(q).add(t);
    return [(v.x * f) / -v.z, (-v.y * f) / -v.z];
  });
function solve(a) {
  for (let j = 0; j < 6; j++) {
    let pivot = j;
    for (let k = j + 1; k < 6; k++) if (Math.abs(a[k][j]) > Math.abs(a[pivot][j])) pivot = k;
    [a[j], a[pivot]] = [a[pivot], a[j]];
    const d = a[j][j];
    for (let k = j; k <= 6; k++) a[j][k] /= d;
    for (let i = 0; i < 6; i++)
      if (i !== j) {
        const z = a[i][j];
        for (let k = j; k <= 6; k++) a[i][k] -= z * a[j][k];
      }
  }
  return a.map((r) => r[6]);
}
function update(q, t, v) {
  const axis = new Vector3(...v);
  const angle = axis.length();
  const dq = new Quaternion().setFromAxisAngle(axis.normalize(), angle);
  return [dq.multiply(q), t.clone().add(new Vector3(v[3], v[4], v[5]))];
}
export function fit({ marks, q, dist, focal }, noise, n) {
  const ref = new Vector3(0, 0, -dist);
  const truth = project(marks, q, ref, focal);
  const observations = truth
    .slice(0, n)
    .map(([x, y], i) => [x + noise * Math.cos(i * 4.3 + 0.2), y + noise * Math.sin(i * 4.3 + 0.2)]);
  let [rot, pos] = update(q, ref, [0.1, -0.13, 0.1, 0.08, -0.05, 0.18]);
  const residual = (r, t) =>
    project(marks.slice(0, n), r, t, focal).flatMap(([x, y], i) => [
      x - observations[i][0],
      y - observations[i][1],
    ]);
  for (let step = 0; step < 10; step++) {
    const err = residual(rot, pos);
    const columns = Array.from({ length: 6 }, (_, j) => {
      const delta = Array(6).fill(0);
      delta[j] = 0.00001;
      return residual(...update(rot, pos, delta)).map((v, i) => (v - err[i]) / 0.00001);
    });
    const normal = columns.map((col, i) =>
      [...columns, err.map((e) => -e)].map(
        (b, j) => col.reduce((sum, v, k) => sum + v * b[k], 0) + (i === j ? 0.01 : 0),
      ),
    );
    const change = solve(normal);
    if (Math.hypot(...change) < 1e-7) break;
    [rot, pos] = update(rot, pos, change);
  }
  return {
    truth,
    observations,
    estimated: project(marks, rot, pos, focal),
    angle: (q.angleTo(rot) * 180) / Math.PI,
  };
}
