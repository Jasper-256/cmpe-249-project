import results from './results.json' with { type: 'json' };
import { crafts, degree, method, pairs, ranking, shortName, value } from './metrics.js';
import { paintGroup } from './plates.js';

const $ = (id) => document.getElementById(id);
const label = (r) => shortName(r).replace('Content + clipping gate', 'Content + clipping');
const count = (n) => n.toLocaleString('en-US');
const stat = (n, desc) => `<div class="stat"><strong>${n}</strong>${desc}</div>`;
const pairChart = (data) => {
  const max = Math.max(...data.map((d) => d[1]));
  return `<div class="ranking pair">${data
    .map(
      ([name, score]) => `<div class="${score < max ? 'winner' : ''}">
    <span>${name}</span><b>${degree(score)}</b><i style="width:${(100 * score) / max}%"></i></div>`,
    )
    .join('')}</div>`;
};
const plate = (name, score, id, selected = false) =>
  `<button class="plate" data-id="${id}" aria-pressed="${selected}">
    <canvas data-angle="${score}"></canvas>
    <span>${name}</span><b>${degree(score)}</b></button>`;

function flow(selected) {
  const sim = ranking('sim'),
    real = ranking('real');
  const link = (row, i) => {
    const j = real.indexOf(row),
      y = 10 + i * 20,
      end = 10 + j * 20;
    return `<path d="M0,${y} C45,${y} 55,${end} 100,${end}" vector-effect="non-scaling-stroke"
      class="${row === selected ? 'lit' : ''}" data-id="${results.indexOf(row)}"/>`;
  };
  const column = (rows, key) =>
    `<div class="places">${rows
      .map(
        (row, i) =>
          `<button data-id="${results.indexOf(row)}" aria-pressed="${selected === row}">
      <small>${i + 1}</small><span>${label(row)}</span><b>${degree(row[key])}</b></button>`,
      )
      .join('')}</div>`;
  return `<div class="flow"><h3>Simulated glare</h3><h3>Real sequences</h3>
    ${column(sim, 'sim')}<svg preserveAspectRatio="none" viewBox="0 0 100 220" aria-hidden="true">${sim.map(link).join('')}</svg>${column(real, 'real')}</div>`;
}

export function createBenchmark(sim, icon) {
  const stage = $('benchmark'),
    side = $('tourResults');
  let key, target, focus, selected, reference, dirty, moving, yaw, pitch, previous, phase, split;
  let drag = null;
  const score = (r, k = key) => value(r, k, target);
  const filter =
    () => `<div class="filter" role="group" aria-label="Filter measured results by spacecraft">
    ${['', ...crafts].map((name) => `<button data-target="${name}" aria-pressed="${target === name}">${name || 'All targets'}</button>`).join('')}</div>`;
  function render() {
    let title,
      note,
      details = '',
      main = '',
      hint = '',
      heading = '';
    const fleet = key === 'sim' || key === 'real';
    const study = key === 'study',
      takeaway = key === 'takeaway';
    const overlay = key === 'training' && !split;
    if (study) {
      title = 'Three spacecraft';
      note = 'We trained each of the 11 configurations separately on each spacecraft.';
      const totals = Object.values(results[0].targets);
      const sum = (k) => totals.reduce((a, b) => a + b[k], 0);
      heading = 'FRESH benchmark';
      details =
        stat(results.length * totals.length, 'trained models') +
        stat(count(sum('validation')), 'synthetic validation frames') +
        stat(count(sum('frames')), 'real test frames across ' + sum('sequences') + ' sequences') +
        '<p>One seed · EPnP pose solver</p>';
      main = `<div class="fleet study">${crafts
        .map((name) => {
          const d = results[0].targets[name.toLowerCase()];
          return `<button class="plate" data-target="${name}" aria-pressed="${target === name}">
          <h3>${name}</h3><canvas data-model="${name}"></canvas>
          <b>${count(d.frames)} real frames</b><span>${d.sequences} sequences · ${d.validation} validation frames</span></button>`;
        })
        .join('')}</div>
      <div class="distribution">${crafts
        .map((name) => {
          const frames = results[0].targets[name.toLowerCase()].frames;
          return `<button data-target="${name}" aria-pressed="${target === name}" style="flex:${frames}">${name} · ${((100 * frames) / sum('frames')).toFixed(1)}%</button>`;
        })
        .join('')}</div>`;
      hint = target
        ? `${target} contributes ${count(results[0].targets[target.toLowerCase()].frames)} of ${count(sum('frames'))} real frames. Select again to clear.`
        : 'Share of real test frames · Select a spacecraft or drag to rotate';
    } else if (fleet) {
      const rows = ranking(key, target),
        best = rows[0],
        max = score(rows.at(-1));
      const shown = focus ? [focus] : rows;
      title = key === 'sim' ? 'Simulated glare' : 'Real sequences';
      heading = key === 'sim' ? 'Synthetic validation' : 'Real lab test';
      note = 'Mean rotation error · Lower is better';
      details = `<div class="ranking">${rows
        .map(
          (
            r,
            i,
          ) => `<button data-id="${results.indexOf(r)}" class="${i === 0 ? 'winner' : ''}" aria-pressed="${r === focus}">
        <span>${shortName(r)}</span><b>${degree(score(r))}</b><i style="width:${(100 * score(r)) / max}%"></i></button>`,
        )
        .join('')}</div>`;
      main = `<div class="fleet ${focus ? 'solo' : 'grid'}">${shown.map((r) => plate(label(r), score(r), results.indexOf(r), r === best)).join('')}</div>`;
      hint = focus ? 'Click to see all methods' : 'Click to enlarge';
    } else if (takeaway) {
      title = 'The ranking flips';
      heading = 'Mean rotation error · lower is better';
      note = 'RGB alone beat every fusion method on the real test. Glare tells us when RGB struggles.';
      const best = ranking('real')[0];
      details =
        `<div class="trace"><b>${shortName(selected)}</b><div>
        #${ranking('sim').indexOf(selected) + 1} in simulation ${icon('arrow', 15)} #${ranking('real').indexOf(selected) + 1} in the lab</div></div>
        <p>Best on real data · ${best.name}</p>` +
        stat(degree(best.real), 'mean rotation error') +
        stat(best.success.toFixed(1) + '%', 'within both 10° and 10 mm');
      main = flow(selected);
      hint = 'Select a method to trace its change in rank. Ranks use unrounded errors.';
    } else {
      const training = key === 'training';
      let data;
      if (training) {
        const pair = pairs.find((p) => p.augmented === selected);
        data = [
          ['Without glare', score(pair.clean, 'real')],
          ['With glare', score(selected, 'real')],
        ];
        title = 'Glare training';
        heading = 'Real test · ' + selected.name;
        note =
          'Both runs used noise and blur. Only the second added targeted glare to RGB training images.';
        details = `<div class="filter">${pairs.map(({ augmented: r }) => `<button data-id="${results.indexOf(r)}" aria-pressed="${selected === r}">${r.name}</button>`).join('')}</div>`;
      } else {
        title = 'The transfer gap';
        heading = shortName(selected);
        note = 'How well does the same model transfer from simulated glare to real sequences?';
        data = [
          ['Simulated glare', score(selected, 'sim')],
          ['Real test', score(selected, 'real')],
        ];
        details = `<select id="method" aria-label="Compare a method across datasets">${results.map((r, i) => `<option value="${i}" ${selected === r ? 'selected' : ''}>${shortName(r)}</option>`).join('')}</select>`;
      }
      const [a, b] = data.map((d) => d[1]);
      details +=
        pairChart(data) +
        stat(
          training
            ? Math.round(100 * Math.abs(1 - b / a)) + '% ' + (b < a ? 'lower' : 'higher')
            : (b / a).toFixed(1) + '×',
          training
            ? 'mean real rotation error with glare training'
            : 'real error relative to simulated error',
        );
      main = `<div class="fleet twins">${data.map(([name, x], i) => plate(name, x, i, x === Math.min(a, b))).join('')}</div>`;
      hint = 'Click to toggle error points';
      if (training) {
        hint = overlay ? 'Click for side-by-side views' : 'Click to overlay both runs';
        if (overlay)
          main = `<div class="fleet solo">
          <button class="plate combined" aria-label="Show training runs side by side">
          <div class="change"><strong>${degree(a)}</strong>${icon('arrow', 28)}<strong>${degree(b)}</strong></div>
          <canvas data-angle="${a}" data-augmented="${b}"></canvas>
          </button></div>`;
      }
    }
    const withPoints = !study && !takeaway;
    stage.dataset.view = key;
    stage.innerHTML = `<div class="benchhead"><div class="small">${heading}</div>
      ${withPoints ? filter() : ''}
      ${!takeaway ? `<button id="orbit" aria-label="Toggle rotation" title="Toggle rotation">${icon(moving ? 'pause' : 'spin')}</button>` : ''}</div>
      ${main}
      ${
        overlay
          ? `<div class="legend combinedKey"><span>Reference</span><span>Without glare</span><span>With glare</span>
        <em>Illustrated angles · ${target || 'Pooled across 3 spacecraft'}</em></div>`
          : withPoints
            ? `<div class="legend"><span>Reference</span><button id="pointsToggle" aria-pressed="${!reference}">Mean error</button>
      <em>Illustrated angles · ${target || 'Pooled across 3 spacecraft'}</em></div>`
            : ''
      }
      <div class="benchhint">${withPoints ? 'Drag to rotate · ' : ''}${hint}</div>`;
    side.innerHTML = `<h1>${title}</h1><p>${note}</p>${details}`;
    side.dataset.key = key;
    if (study)
      side.insertAdjacentHTML(
        'beforeend',
        '<p class="previewKey"><i></i> In the next view, orange dots illustrate mean rotation error.</p>',
      );
    stage.classList.toggle('reference', reference);
    dirty = true;
  }
  function togglePoints() {
    reference = !reference;
    stage.classList.toggle('reference', reference);
    $('pointsToggle').setAttribute('aria-pressed', !reference);
    dirty = true;
  }
  function orbit(on) {
    moving = on;
    $('orbit').innerHTML = icon(moving ? 'pause' : 'spin');
  }
  function choose(e) {
    const hit = e.target.closest('[data-id],[data-target],.combined,#pointsToggle,#orbit');
    if (!hit) return;
    if (hit.id === 'orbit') return orbit(!moving);
    if (hit.id === 'pointsToggle') return togglePoints();
    if (hit.hasAttribute('data-target')) {
      target = hit.dataset.target === target ? '' : hit.dataset.target;
    } else {
      const r = results[+hit.dataset.id];
      if (key === 'sim' || key === 'real') focus = focus === r ? null : r;
      else if (hit.classList.contains('plate')) {
        if (key !== 'training') return togglePoints();
        split = !split;
        reference = false;
      } else selected = r;
    }
    render();
  }
  side.onclick = choose;
  side.onchange = (e) => {
    if (e.target.id === 'method') {
      selected = results[+e.target.value];
      render();
      $('method').focus();
    }
  };
  stage.onpointerdown = (e) => {
    const tile = e.target.closest('.plate');
    if (!tile) return;
    tile.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, yaw, pitch, moved: false };
  };
  stage.onpointermove = (e) => {
    if (!drag || !e.buttons) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    if (!drag.moved) orbit(false);
    drag.moved = true;
    yaw = drag.yaw + dx * 0.012;
    pitch = drag.pitch + dy * 0.012;
    dirty = true;
  };
  stage.onpointercancel = () => {
    drag = null;
  };
  stage.onclick = (e) => {
    const moved = drag?.moved;
    drag = null;
    if (!moved || !e.detail) choose(e);
  };
  const invalidate = () => {
    dirty = true;
  };
  new ResizeObserver(invalidate).observe(stage);
  return {
    get visible() {
      return !!key;
    },
    invalidate,
    show(next, reset) {
      if (next === key && !reset) return;
      key = next;
      document.body.classList.toggle('comparing', !!key);
      $('live').hidden = !!key;
      stage.hidden = side.hidden = !key;
      if (!key) return;
      target = '';
      focus = drag = null;
      reference = split = false;
      selected = method(key === 'events' ? 'Event only' : 'RGB only');
      yaw = pitch = previous = phase = 0;
      moving = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      render();
    },
    paint(t) {
      if (key === 'takeaway' || (!dirty && (!moving || t - previous < 50))) return;
      if (moving) {
        const dt = previous ? Math.min(100, t - previous) / 1000 : 0;
        const old = phase;
        phase += dt * 0.62;
        yaw += 0.37 * (Math.sin(phase) - Math.sin(old));
        pitch += 0.16 * (Math.cos(phase) - Math.cos(old));
      }
      previous = t;
      dirty = false;
      const tiles = [...stage.querySelectorAll('canvas')];
      if (key === 'study') {
        for (const tile of tiles) paintGroup(sim, tile.dataset.model, [tile], yaw, pitch, reference);
      } else paintGroup(sim, target || 'SOHO', tiles, yaw, pitch, reference);
    },
  };
}
