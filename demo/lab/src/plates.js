import { offsetPoint } from './metrics.js';

const mint = '#73ffe0',
  orange = '#ffac5c';
const length = (p) => Math.hypot(...p);

// Choose spread-out points from actual projected mesh vertices. All methods use
// identical anchors, camera, axis and scale at a given orientation.
// Retain the same vertices while the spacecraft rotates.
const indices = new Map();
function anchors(name, points, count) {
  if (indices.has(name))
    return indices
      .get(name)
      .slice(0, count)
      .map((i) => points[i]);
  const chosen = [];
  const left = [...points];
  while (chosen.length < 6) {
    const score = ([x, y]) =>
      Math.min(Math.hypot(x, y), ...chosen.map(([u, v]) => Math.hypot(u - x, v - y)));
    left.sort((a, b) => score(b) - score(a));
    chosen.push(left.shift());
  }
  indices.set(
    name,
    chosen.map((p) => points.indexOf(p)),
  );
  return chosen.slice(0, count);
}

export function paintGroup(sim, name, tiles, yaw, pitch, reference) {
  const w = Math.min(...tiles.map((tile) => tile.clientWidth));
  const h = Math.min(...tiles.map((tile) => tile.clientHeight));
  if (!w || !h) return;
  const large = Math.min(w, h) >= 205;
  const density = Math.min(2, window.devicePixelRatio);
  const size = large ? 720 : 384;
  const { canvas, points, bounds } = sim.plate(name, yaw, pitch, size);
  const marks = anchors(name, points, large ? 6 : 4);
  const study = !tiles[0].hasAttribute('data-angle');
  const r = large ? 5.2 : 3.4;
  const limit = Math.max(
    ...tiles.map((tile) => Math.max(+tile.dataset.angle || 0, +tile.dataset.augmented || 0)),
  );
  // Fit the whole arc, including angles greater than 90°, without amplifying small errors.
  const extents = [...bounds];
  if (!study)
    for (const point of marks) {
      for (let a = 0; a < limit + 2; a += 2) {
        const [x, y] = offsetPoint(...point, a);
        extents[0] = Math.max(extents[0], Math.abs(x));
        extents[1] = Math.max(extents[1], Math.abs(y));
      }
    }
  const scale = Math.max(0, Math.min((w / 2 - r - 3) / extents[0], (h / 2 - r - 3) / extents[1]));
  for (const tile of tiles) {
    const { clientWidth: w, clientHeight: h } = tile;
    const ctx = tile.getContext('2d');
    if (tile.width !== Math.round(w * density) || tile.height !== Math.round(h * density)) {
      tile.width = Math.round(w * density);
      tile.height = Math.round(h * density);
    }
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.translate(w / 2, h / 2);
    const span = size * scale;
    ctx.drawImage(canvas, -span / 2, -span / 2, span, span);
    if (study) continue;
    const angle = reference ? 0 : Number(tile.dataset.angle);
    const rad = (angle * Math.PI) / 180;
    const combined = tile.hasAttribute('data-augmented');
    const after = Number(tile.dataset.augmented);
    ctx.lineCap = 'round';
    for (const [x, y] of marks) {
      const start = Math.atan2(y, x);
      ctx.beginPath();
      ctx.arc(0, 0, scale * length([x, y]), start, start + rad);
      ctx.lineWidth = large ? 2 : 1.35;
      ctx.strokeStyle = '#ffaf66cb';
      ctx.stroke();
      if (combined) {
        ctx.beginPath();
        ctx.arc(0, 0, scale * length([x, y]), start, start + (after * Math.PI) / 180);
        ctx.strokeStyle = mint;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    for (const [x, y] of marks) {
      const [u, v] = offsetPoint(x, y, angle);
      ctx.beginPath();
      ctx.arc(x * scale, y * scale, r, 0, 2 * Math.PI);
      ctx.fillStyle = '#072232cc';
      ctx.fill();
      ctx.lineWidth = large ? 2 : 1.6;
      ctx.strokeStyle = combined ? 'white' : mint;
      ctx.stroke();
      if (reference) continue;
      ctx.beginPath();
      ctx.arc(u * scale, v * scale, r * 0.79, 0, 2 * Math.PI);
      ctx.fillStyle = orange;
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#3a1a0b';
      ctx.stroke();
      if (combined) {
        const [a, b] = offsetPoint(x, y, after);
        ctx.beginPath();
        ctx.arc(a * scale, b * scale, r, 0, 2 * Math.PI);
        ctx.fillStyle = mint;
        ctx.fill();
        ctx.strokeStyle = '#102931';
        ctx.stroke();
      }
    }
  }
}
