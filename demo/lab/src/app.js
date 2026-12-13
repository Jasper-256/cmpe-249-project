import { presenter } from './presenter.js';
import { createScene, sky } from './scene.js';
import { draw, clearEvents, axes } from './sensors.js';
import results from './results.json';

const $ = (id) => document.getElementById(id);
const paths = {
  camera: 'M4 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2M16 10l6-4v12l-6-4',
  info: 'M12 11v6m0-10v.2 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  left: 'M15 6l-6 6 6 6',
  right: 'M9 6l6 6-6 6',
  x: 'M6 6l12 12M18 6 6 18',
  reset: 'M3 4v6h6M3.5 10a9 9 0 1 1 1.8 8',
  spin: 'M7 4l13 8-13 8z',
  pause: 'M8 5v14m8-14v14',
  plus: 'M4 12h16M12 4v16',
  minus: 'M4 12h16',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5m11-11L19 5',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  gate: 'M2 8l10-5 10 5-10 5zM3 12l9 5 9-5M3 16l9 5 9-5',
  pose: 'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',
  arrow: 'M3 12h18m-7-7 7 7-7 7',
  chart: 'M3 20h18M6 16v-5m6 5V4m6 12V8',
  sweep: 'M3 12h18m-4-4 4 4-4 4M7 8l-4 4 4 4',
  mouse: 'M5 9a7 7 0 0 1 14 0v6a7 7 0 0 1-14 0zM12 6v4',
};
const icon = (name, size = 18) =>
  `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
const demos = [
  {
    name: 'Glare',
    icon: 'sun',
    heading: 'Glare simulator',
    intro: 'Click the spacecraft to move the glare. The map shows where the RGB camera loses detail.',
    labels: ['RGB camera', 'Clipping map', 'Surface clipped'],
    ranges: [
      ['glare', 'Glare intensity', 0, 100, '%'],
      ['position', 'Light position', -100, 100, ''],
    ],
    action: 'Sweep light',
    stop: 'Stop sweep',
  },
  {
    name: 'Event camera',
    icon: 'pulse',
    heading: 'Event camera',
    intro:
      'Rotate the spacecraft, then stop. Mint marks pixels getting brighter, orange marks pixels getting darker.',
    labels: ['RGB camera', 'Event activity', 'Pixels firing this frame'],
    ranges: [
      ['speed', 'Rotation speed', 0, 60, '°/s'],
      ['threshold', 'Contrast threshold', 3, 70, '', 100],
    ],
    action: 'Start motion',
    stop: 'Stop motion',
  },
  {
    name: 'Fusion gate',
    icon: 'gate',
    heading: 'Fusion gate',
    intro:
      'Clipped patches shift weight toward events. Toggle the gate to compare with an equal blend of both sensors.',
    labels: ['Clipping map', 'Illustrative blend', 'Peak event weight'],
    ranges: [
      ['glare', 'Glare intensity', 0, 100, '%'],
      ['slope', 'Gate strength', 0, 10, ''],
    ],
    action: 'Use equal weights',
    stop: 'Enable clipping gate',
  },
  {
    name: 'Pose solver',
    icon: 'pose',
    heading: 'Pose solver',
    intro:
      'Add noise to simulated landmarks. The solver fits a 3D pose to the orange dots. Mint rings show its fit.',
    labels: ['Observations', 'Reprojection', 'Live rotation error'],
    ranges: [
      ['noise', 'Landmark noise', 0, 45, ' px'],
      ['points', 'Landmarks used', 6, 18, ''],
    ],
    action: 'Remove noise',
    stop: 'Add noise',
  },
];
const defaults = {
  glare: 70,
  position: 55,
  vertical: null,
  speed: 18,
  threshold: 21,
  slope: 5,
  bypass: false,
  noise: 18,
  points: 12,
};
const state = { ...defaults };
let sim,
  mode = 0,
  spin = false,
  sweep = false,
  phase = 0,
  dirty = true,
  prev = 0;
const space = $('space'),
  viewport = $('viewport'),
  overlay = $('effects').getContext('2d');
const feedA = $('a').getContext('2d'),
  feedB = $('b').getContext('2d');
const pressed = (button, yes) => button.setAttribute('aria-pressed', yes);
const best = (key) =>
  results.reduce((x, y) => ((key === 'success' ? x[key] > y[key] : x[key] < y[key]) ? x : y));
const fmt = (value, key) => value.toFixed(1) + (key === 'success' ? '%' : '°');
$('scores').innerHTML = [
  ['sim', 'Lowest sim. rotation error', 'Attention + clipping bias'],
  ['real', 'Lowest real rotation error', 'RGB only'],
  ['success', 'Best joint success', 'RGB only · 10° and 10 mm'],
]
  .map(
    ([key, label, desc]) =>
      `<div><em>${label}</em><b>${fmt(best(key)[key], key)}</b><span>${desc}</span></div>`,
  )
  .join('');
const dialog = $('dialog');
function open(title, html) {
  $('title').textContent = title;
  $('contents').innerHTML = html;
  if (!dialog.open) dialog.showModal();
}
presenter(open);
function showResults(key = 'real') {
  const sorted = [...results].sort((a, b) => (key === 'success' ? b[key] - a[key] : a[key] - b[key]));
  const keys = ['sim', 'real', 'success'];
  open(
    'Measured results',
    `<p>In simulated glare, attention with a clipping bias had the lowest mean rotation error. On real sequences, RGB alone beat every fusion method. Training RGB with glare reduced real error from <b>65.4° to 31.5°</b>.</p>
 <table><thead><tr><th>Method</th>${keys.map((k, i) => `<th aria-sort="${key === k ? (k === 'success' ? 'descending' : 'ascending') : 'none'}"><button data-sort="${k}">${['Sim. error', 'Real error', 'Real success'][i]} ${k === 'success' ? '↑' : '↓'}</button></th>`).join('')}</tr></thead>
 <tbody>${sorted.map((r) => `<tr><td>${r.name}</td>${keys.map((k) => `<td class="${r === best(k) ? 'best' : ''}">${fmt(r[k], k)}</td>`).join('')}</tr>`).join('')}</tbody></table>
 <p>Click a metric to sort. Highlighted cells are column bests. Errors are frame-weighted mean rotation errors. Joint success requires rotation within 10° and position within 10 mm on the same frame.</p>
 <p>All 11 configurations, three spacecraft, one seed, EPnP. Synthetic glare validation covers 1,920 frames and was used for checkpoint selection. The frozen real test covers 7,894 frames in 24 sequences. These saved measurements stay fixed while you interact.</p>
 <a target="_blank" rel="noopener" href="https://github.com/Jasper-256/cmpe-249-project/blob/0a8a148c4f8be233dd872764dad5dbcbe61b545d/outputs/report/progress_data.json">Experiment data ↗</a>`,
  );
  document.querySelectorAll('[data-sort]').forEach(
    (b) =>
      (b.onclick = () => {
        showResults(b.dataset.sort);
        document.querySelector('[data-sort="' + b.dataset.sort + '"]').focus();
      }),
  );
}
$('about').onclick = () =>
  open(
    'Spacecraft Pose Lab',
    `<p><b>Does knowing where glare occurs help a model combine RGB and event cameras?</b> Explore the mechanisms here, then open All results to see the experiments.</p>
<p><b>Controls</b> · Drag or use WASD to rotate. Scroll, pinch or use + / − to zoom. R resets the view. Use 1–4 or the arrow keys to switch demos. Space toggles the current demo’s action.</p>
<p><b>Live simulation</b> · The viewer renders simplified FRESH geometry with artistic materials. A simulated reflection clips RGB pixels. The map measures clipping in 16 × 16 patches at the project's 254/255 threshold. The event preview thresholds changes in log brightness before RGB clipping and briefly retains recent events.</p>
<p><b>Fusion and pose</b> · The preview applies the initial gate rule to image colors to explain feature weighting. The pose demo fits synthetic landmarks by minimizing reprojection error, starting from a perturbed pose. Neither runs the trained network. Only the benchmark shows measured model results.</p>
<p><b>Advait Shinde &amp; Jasper Morgal</b> · CMPE 249 · San José State University<br>Geometry adapted from <a href="https://doi.org/10.5281/zenodo.15861758" target="_blank" rel="noopener">FRESH</a> by Mohsi Jawaid, Marcus Märtens and Tat-Jun Chin, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>.</p>`,
  );
$('close').onclick = () => dialog.close();
dialog.onclick = (e) => {
  if (e.target === dialog) {
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      dialog.close();
  }
};
$('results').onclick = () => showResults();
$('full').onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (document.documentElement.requestFullscreen)
    await document.documentElement.requestFullscreen();
};
if (!document.fullscreenEnabled) $('full').style.display = 'none';
function sync() {
  const d = demos[mode];
  for (const [k, , lo, hi, unit, div] of d.ranges) {
    const el = $(k);
    el.value = state[k];
    el.style.setProperty('--fill', ((state[k] - lo) / (hi - lo)) * 100 + '%');
    $(k + 'Out').textContent = (div ? (state[k] / div).toFixed(2) : state[k]) + unit;
  }
  const active = [sweep, spin, state.bypass, state.noise === 0][mode];
  $('action').innerHTML =
    icon([sweep ? 'pause' : 'sweep', spin ? 'pause' : 'spin', 'gate', 'pose'][mode]) +
    (active ? d.stop : d.action);
  $('spin').innerHTML = icon(spin ? 'pause' : 'spin');
  pressed($('spin'), spin);
  $('spin').title = spin ? 'Pause rotation' : 'Auto-rotate';
  dirty = true;
}
function selectMode(index) {
  mode = (index + 4) % 4;
  sweep = false;
  spin = mode === 1 || mode === 2;
  if (spin && !state.speed) state.speed = defaults.speed;
  if (mode === 2) {
    state.glare = Math.max(71, state.glare);
    state.bypass = false;
  }
  const d = demos[mode];
  [...$('tabs').children].forEach((b, i) => pressed(b, i === mode));
  $('count').textContent = 'DEMO  0' + (mode + 1) + ' / 04';
  $('heading').textContent = d.heading;
  $('intro').textContent = d.intro;
  ['alabel', 'blabel', 'liveLabel'].forEach((id, i) => ($(id).textContent = d.labels[i]));
  $('controls').innerHTML = d.ranges
    .map(
      ([k, label, min, max]) =>
        `<label class="range"><div>${label}<output id="${k}Out" for="${k}"></output></div><input id="${k}" aria-label="${label}" type="range" min="${min}" max="${max}"></label>`,
    )
    .join('');
  for (const [k] of d.ranges)
    $(k).oninput = (e) => {
      state[k] = +e.target.value;
      if (k === 'position') {
        sweep = false;
        state.vertical = null;
      }
      if (k === 'speed') spin = !!state.speed;
      sync();
    };
  $('advance').innerHTML =
    mode === 3
      ? 'Compare all results ' + icon('chart')
      : 'Next demo · ' + demos[mode + 1].name + icon('arrow');
  clearEvents();
  sync();
}
$('action').onclick = () => {
  if (mode === 0) {
    sweep = !sweep;
    state.vertical = null;
    phase = Math.asin(state.position / 100);
    if (sweep && !state.glare) state.glare = defaults.glare;
  }
  if (mode === 1) toggleSpin();
  if (mode === 2) state.bypass = !state.bypass;
  if (mode === 3) state.noise = state.noise ? 0 : defaults.noise;
  sync();
};
$('advance').onclick = () => (mode === 3 ? showResults() : selectMode(mode + 1));
$('next').onclick = () => selectMode(mode + 1);
$('prev').onclick = () => selectMode(mode - 1);
function toggleSpin() {
  spin = !spin;
  if (spin && !state.speed) state.speed = defaults.speed;
  sync();
}
$('spin').onclick = toggleSpin;
function reset() {
  sim.reset();
  Object.assign(state, defaults);
  spin = false;
  sweep = false;
  clearEvents();
  sync();
}
$('reset').onclick = reset;
function zoom(mult) {
  sim.scale(mult);
  dirty = true;
}
$('in').onclick = () => zoom(1.14);
$('out').onclick = () => zoom(1 / 1.14);
function select(name) {
  sim.select(name);
  clearEvents();
  dirty = true;
  for (const b of $('models').children) pressed(b, b.dataset.craft === name);
}
function size() {
  const w = viewport.clientWidth,
    h = viewport.clientHeight;
  sim.resize(w, h, Math.min(1.6, window.devicePixelRatio));
  overlay.canvas.width = w;
  overlay.canvas.height = h;
  sky($('sky'), w, h);
  clearEvents();
  dirty = true;
  $('hint').innerHTML =
    icon('mouse', 15) +
    (w < 580 ? 'Drag to rotate · Pinch to zoom' : 'Drag to rotate &nbsp; · &nbsp; Scroll to zoom');
}
const hands = new Map();
let start = null;
function span() {
  const [p, q] = hands.values();
  return Math.hypot(p.x - q.x, p.y - q.y);
}
space.onpointerdown = (e) => {
  space.setPointerCapture(e.pointerId);
  hands.set(e.pointerId, e);
  start = hands.size === 1 ? e : null;
};
space.onpointermove = (e) => {
  const prev = hands.get(e.pointerId);
  if (!prev) return;
  if (start && Math.hypot(e.x - start.x, e.y - start.y) < 3) return;
  start = null;
  if (spin) {
    spin = false;
    sync();
  }
  const d = hands.size === 2 ? span() : 0;
  hands.set(e.pointerId, e);
  if (d > 0) zoom(span() / d);
  else {
    const factor = 4 / Math.min(viewport.clientWidth, viewport.clientHeight);
    sim.rotate((e.x - prev.x) * factor, (e.y - prev.y) * factor);
    dirty = true;
  }
};
space.onpointerup = (e) => {
  if (start && mode === 0) {
    const r = space.getBoundingClientRect(),
      side = Math.min(r.width, r.height * 1.32);
    state.position = Math.max(
      -100,
      Math.min(100, Math.round(((e.x - r.left - r.width / 2) / side / 0.32) * 100)),
    );
    state.vertical = (e.y - r.top - r.height / 2 + 28) / side;
    sweep = false;
    sync();
  }
  start = null;
  hands.delete(e.pointerId);
};
space.onpointercancel = space.onlostpointercapture = (e) => {
  start = null;
  hands.delete(e.pointerId);
};
space.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * 0.0013));
  },
  { passive: false },
);
const keyIsRange = (key) => key.startsWith('Arrow') || key === 'Home' || key === 'End';
window.addEventListener('keydown', (e) => {
  if (dialog.open || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.tagName === 'INPUT' && keyIsRange(e.key)) return;
  const key = e.key.toLowerCase();
  if (key === ' ' && e.target.tagName === 'BUTTON' && e.target.matches(':focus-visible')) return;
  if (key === ' ') {
    e.preventDefault();
    $('action').click();
  }
  if (key === 'arrowright' || key === 'arrowleft') {
    e.preventDefault();
    selectMode(mode + (key === 'arrowright' ? 1 : -1));
  }
  if ('1234'.includes(key)) selectMode(+key - 1);
  if (key === 'r') reset();
  if (key === '=' || key === '+') zoom(1.1);
  if (key === '-') zoom(1 / 1.1);
  if (['w', 'a', 's', 'd'].includes(key)) {
    spin = false;
    sim.rotate((key === 'd') * 0.14 - (key === 'a') * 0.14, (key === 's') * 0.14 - (key === 'w') * 0.14);
    sync();
  }
});
let decayUntil = 0;
function animate(t) {
  requestAnimationFrame(animate);
  if (dialog.open || t - prev < 1000 / 42) return;
  const dt = Math.min(0.1, (t - prev) / 1000);
  prev = t;
  if (spin) {
    sim.rotate((dt * state.speed * Math.PI) / 180, 0, dt * 0.024);
    dirty = true;
  }
  if (sweep) {
    phase += dt * 1.24;
    state.position = Math.round(Math.sin(phase) * 100);
    $('position').value = state.position;
    $('positionOut').textContent = state.position;
    $('position').style.setProperty('--fill', (state.position + 100) / 2 + '%');
    dirty = true;
  }
  if (dirty) {
    sim.cameraData = sim.render();
    axes($('axis'), sim.cameraData.q);
    decayUntil = t + 1000;
  } else if ((mode !== 1 && mode !== 2) || t > decayUntil) return;
  $('liveValue').textContent = draw(space, overlay, feedA, feedB, sim.cameraData, mode, state, dt);
  dirty = false;
}
async function init() {
  sim = await createScene(space);
  const pics = sim.thumbnails();
  for (const [name, src] of Object.entries(pics)) {
    const btn = document.createElement('button');
    btn.dataset.craft = name;
    btn.innerHTML = `<img src="${src}" alt="">${name}`;
    btn.onclick = () => select(name);
    $('models').append(btn);
  }
  demos.forEach((d, i) => {
    const btn = document.createElement('button');
    btn.innerHTML = icon(d.icon) + d.name;
    btn.onclick = () => selectMode(i);
    $('tabs').append(btn);
  });
  select('SOHO');
  selectMode(0);
  size();
  new ResizeObserver(size).observe(viewport);
  requestAnimationFrame(animate);
}
init().catch((e) => {
  console.error(e);
  $('error').hidden = false;
  $('error').textContent =
    'The 3D viewer needs WebGL 2. Open this file in a current browser with hardware acceleration enabled.';
});
