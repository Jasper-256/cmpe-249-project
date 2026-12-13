import { Vector3 } from 'three';
import { fit } from './pose.js';
const N = 320,
  grid = 16,
  cell = N / grid;
const create = () => {
  const c = document.createElement('canvas');
  c.width = c.height = N;
  return c.getContext('2d', { willReadFrequently: true });
};
const rgb = create(),
  events = create(),
  map = create(),
  weighted = create();
const prior = new Float32Array(N * N),
  memory = new Float32Array(N * N);
let first = true;
export function clearEvents() {
  first = true;
  memory.fill(0);
}
const imgs = [events, map, weighted].map((ctx) => ctx.createImageData(N, N));
function glow(ctx, x, y, r, amount) {
  const grad = ctx.createRadialGradient(x, y, 0, x, y, r);
  for (const [p, a] of [
    [0, 1],
    [0.14, 0.92],
    [0.36, 0.5],
    [0.57, 0.17],
    [0.81, 0.05],
    [1, 0],
  ]) {
    grad.addColorStop(p, 'rgba(255,242,212,' + Math.min(1, a * amount) + ')');
  }
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.fillStyle = grad;
  ctx.fillRect(x - r, y - r, r * 2, r * 2);
  ctx.restore();
}
function dot(ctx, x, y, r, color, fill = true) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  if (fill) {
    ctx.fillStyle = color;
    ctx.fill();
  } else {
    ctx.strokeStyle = color;
    ctx.stroke();
  }
}
function segment(c, x, y, X, Y, color, width = 1) {
  c.strokeStyle = color;
  c.lineWidth = width;
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(X, Y);
  c.stroke();
}
export function axes(canvas, q) {
  const c = canvas.getContext('2d');
  c.clearRect(0, 0, 164, 164);
  c.font = 'bold 21px monospace';
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  const colors = ['#ff9886', '#78efc5', '#8fc2ff'];
  for (let i = 0; i < 3; i++) {
    const p = new Vector3().setComponent(i, 1).applyQuaternion(q);
    const x = 82 + 51 * p.x,
      y = 82 - 51 * p.y;
    segment(c, 82, 82, x, y, colors[i], 3);
    dot(c, x, y, 5, colors[i]);
    c.fillStyle = colors[i];
    c.fillText('XYZ'[i], 82 + p.x * 70, 82 - p.y * 70);
  }
  dot(c, 82, 82, 6, 'white');
}
function paintPoints(ctx, points, scale, dx, dy, col, outline) {
  ctx.lineWidth = 1.9;
  for (const [x, y] of points)
    dot(ctx, x * scale + dx, y * scale + dy, outline ? 5 : 3.3, col, !outline);
}
export function draw(view, overlay, a, b, model, mode, settings, dt) {
  const W = overlay.canvas.width,
    H = overlay.canvas.height;
  const span = Math.min(W, H * 1.32),
    left = (W - span) / 2,
    top = H / 2 - 28 - span / 2,
    scale = N / span;
  overlay.clearRect(0, 0, W, H);
  rgb.clearRect(0, 0, N, N);
  rgb.drawImage(view, -left * scale, -top * scale, W * scale, H * scale);
  if (mode === 3) {
    const result = fit(model, settings.noise, settings.points);
    a.clearRect(0, 0, N, N);
    a.drawImage(rgb.canvas, 0, 0);
    b.clearRect(0, 0, N, N);
    b.drawImage(rgb.canvas, 0, 0);
    const x = model.cx,
      y = model.cy;
    const err = result.estimated;
    const ref = result.truth,
      obs = result.observations;
    for (let i = 0; i < obs.length; i++) {
      segment(overlay, x + ref[i][0], y + ref[i][1], x + obs[i][0], y + obs[i][1], '#ffbc71', 1.5);
      segment(overlay, x + obs[i][0], y + obs[i][1], x + err[i][0], y + err[i][1], '#ffffff8c');
    }
    const gold = '#ffb361',
      mint = '#65ffe0';
    paintPoints(overlay, obs, 1, x, y, gold, false);
    paintPoints(overlay, err.slice(0, obs.length), 1, x, y, mint, true);
    paintPoints(a, obs, scale, (x - left) * scale, (y - top) * scale, gold, false);
    paintPoints(b, err.slice(0, obs.length), scale, (x - left) * scale, (y - top) * scale, mint, true);
    return result.angle.toFixed(1) + '°';
  }
  const input = rgb.getImageData(0, 0, N, N).data;
  const intensity = settings.glare / 100,
    offset = settings.position / 100;
  // Locate the nearest visible target pixel to the glint control.
  let x = N / 2,
    y = N / 2,
    nearest = Infinity,
    count = 0,
    active = 0;
  for (let i = 0; i < input.length; i += 4) {
    if (input[i + 3] < 128) continue;
    count++;
    const u = (i / 4) % N,
      v = Math.floor(i / (4 * N));
    const d =
      (u - N * (0.5 + 0.32 * offset)) ** 2 + (v - N * (0.5 + (settings.vertical ?? 0.18 * offset))) ** 2;
    if (d < nearest) {
      nearest = d;
      x = u;
      y = v;
    }
  }
  const radius = N * (0.065 + 0.19 * intensity);
  if (intensity > 0) {
    if (mode !== 1) glow(overlay, left + x / scale, top + y / scale, radius / scale, intensity * 1.68);
    glow(rgb, x, y, radius, intensity * 1.68);
  }
  const clipped = new Uint16Array(256);
  const light = rgb.getImageData(0, 0, N, N).data;
  const ev = imgs[0].data,
    heat = imgs[1].data,
    blend = imgs[2].data;
  const decay = Math.exp(-dt / 0.145);
  let saturated = 0;
  for (let j = 0; j < N * N; j++) {
    const k = j * 4,
      u = j % N,
      v = Math.floor(j / N);
    if (input[k + 3] > 127 && Math.max(light[k], light[k + 1], light[k + 2]) >= 254) {
      clipped[Math.floor(u / cell) + grid * Math.floor(v / cell)]++;
      saturated++;
    }
    // Log brightness contrast at each pixel. Accumulate subthreshold changes.
    const lum =
      ((input[k] * 0.2126 + input[k + 1] * 0.7152 + input[k + 2] * 0.0722) * input[k + 3]) / 255;
    const log = Math.log(
      5 +
        lum +
        (input[k + 3] === 0
          ? 0
          : 12 * intensity * Math.exp(-((u - x) ** 2 + (v - y) ** 2) / (radius * radius * 0.28))),
    );
    if (first) prior[j] = log;
    const diff = log - prior[j];
    if (Math.abs(diff) >= settings.threshold / 100) {
      memory[j] = Math.sign(diff);
      prior[j] = log;
      active++;
    } else memory[j] *= decay;
    const m = memory[j],
      pos = Math.max(0, m),
      neg = Math.max(0, -m);
    ev[k] = 6 + pos * 84 + neg * 248;
    ev[k + 1] = 10 + pos * 239 + neg * 120;
    ev[k + 2] = 18 + pos * 208 + neg * 52;
    ev[k + 3] = Math.round(255 * Math.min(1, Math.abs(m) * 3));
  }
  first = false;
  let max = 0;
  for (let j = 0; j < N * N; j++) {
    const k = j * 4,
      u = j % N,
      v = Math.floor(j / N);
    const s = clipped[Math.floor(u / cell) + grid * Math.floor(v / cell)] / (cell * cell);
    // Project's clipping gate at initialization: b=0, softplus(a)=5 by default.
    const g = settings.bypass ? 0.5 : 1 / (1 + Math.exp(s * settings.slope));
    max = Math.max(max, 1 - g);
    const line = u % cell === 0 || v % cell === 0;
    heat[k] = line ? 39 : 7 + 245 * s;
    heat[k + 1] = line ? 52 : 13 + 170 * s * s;
    heat[k + 2] = line ? 69 : 26 + 105 * Math.sin(Math.PI * s);
    heat[k + 3] = 255;
    for (let c = 0; c < 3; c++)
      blend[k + c] = ((light[k + c] * light[k + 3]) / 255) * g + ev[k + c] * (1 - g);
    blend[k + 3] = 255;
  }
  [events, map, weighted].forEach((ctx, i) => ctx.putImageData(imgs[i], 0, 0));
  if (mode === 1) {
    overlay.fillStyle = '#040911df';
    overlay.fillRect(0, 0, W, H);
    overlay.save();
    overlay.drawImage(events.canvas, left, top, span, span);
    overlay.restore();
  }
  if (mode === 2 || (mode === 0 && settings.grid)) {
    const d = span / grid;
    for (let i = 0; i < 256; i++) {
      const coverage = clipped[i] / (cell * cell);
      const amount =
        mode === 0 ? coverage : settings.bypass ? 0 : 1 - 2 / (1 + Math.exp(coverage * settings.slope));
      const u = left + (i % 16) * d,
        v = top + Math.floor(i / 16) * d;
      overlay.strokeStyle = coverage > 0 ? '#ffe2abaf' : '#98b9db25';
      overlay.strokeRect(u, v, d, d);
      if (coverage > 0) {
        overlay.fillStyle = 'rgba(255,105,28,' + amount * 0.76 + ')';
        overlay.fillRect(u, v, d, d);
        if (mode === 2 && settings.weights && coverage > 0.15 && d >= 26) {
          overlay.font = 'bold ' + Math.round(d * 0.29) + 'px monospace';
          overlay.textAlign = 'center';
          overlay.fillStyle = '#08121dd9';
          overlay.fillRect(u + 1, v + d * 0.27, d - 2, d * 0.46);
          overlay.fillStyle = '#fff';
          overlay.fillText(Math.round(50 * (1 + amount)) + '%', u + d / 2, v + d * 0.6);
        }
      }
    }
  }
  a.clearRect(0, 0, N, N);
  b.clearRect(0, 0, N, N);
  a.drawImage(mode === 2 ? map.canvas : rgb.canvas, 0, 0);
  b.drawImage([map, events, weighted][mode].canvas, 0, 0);
  if (mode === 1) return active.toLocaleString('en-US');
  if (mode === 2) return (max * 100).toFixed(1) + '%';
  return ((100 * saturated) / Math.max(count, 1)).toFixed(1) + '%';
}
