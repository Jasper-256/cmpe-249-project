import { degree, method, value } from './metrics.js';
import stats from './event-stats.json' with { type: 'json' };

const groups = [
  ['synthetic', 'Simulation'],
  ['sim2real', 'Augmented'],
  ['real', 'Real lab'],
];

// The original audit figure has two crops per spacecraft in each of three rows.
// Show just the 230 px interiors so no labels or subplot borders leak through.
function crop(craft, sample, row) {
  const col = ['Cassini', 'Satty', 'SOHO'].indexOf(craft) * 2 + sample;
  const x = [52, 306, 560, 814, 1069, 1323][col];
  const y = [90, 337, 584][row];
  return `background-size:${1575 / 2.3}% ${840 / 2.3}%;background-position:${100*x/(1575-230)}% ${100*y/(840-230)}%`;
}

export function eventComparison(target, sample, isolated) {
  const rows = stats[target.toLowerCase() || 'pooled'];
  const craft = target || 'Satty';
  const metric = isolated ? 'isolated' : 'contrast';
  const maximum = Math.max(...groups.map(([group]) => rows[group][metric]));
  const format = (v) => isolated ? Math.round(v * 100) + '%' : v.toFixed(1) + '×';
  const cards = groups.map(([group, label], i) => {
    const value = rows[group][metric];
    return `<button class="eventCard" data-event="sample" aria-label="${label}, ${format(value)}. Show another set of examples">
      <span>${label}</span>
      <span class="eventWindow"><span class="eventCrop" style="${crop(craft, sample, i)}"></span></span>
      <strong>${format(value)}</strong>
      <span class="eventTrack"><i style="width:${100*value/maximum}%"></i></span>
      <small>${rows[group].frames.toLocaleString('en-US')} frames</small>
    </button>`;
  }).join('');
  return {
    title: 'Event augmentation',
    heading: 'FRESH event data',
    note: 'We added random events and dropped some true ones during training. This made the spacecraft stand out less against the background, closer to what the camera saw.',
    details: `<div class="filter" role="group" aria-label="Event statistic">
      <button data-event="contrast" aria-pressed="${!isolated}">Contrast</button>
      <button data-event="isolated" aria-pressed="${isolated}">Isolated pixels</button></div>
      <p>${isolated
        ? 'An isolated pixel fires without any of its eight neighbors. Augmentation introduced more scattered noise than the real sensor produced.'
        : 'Contrast compares average event activity inside the spacecraft box with activity in the background.'}</p>
      <p class="eventNote">Event-only rotation error remained high at ${degree(value(method('Event only'), 'real', target))} on real data.</p>`,
    main: `<div class="eventSummary"><h2>${isolated ? 'Isolated active pixels' : 'Spacecraft-to-background contrast'}</h2>
      <span>Median across ${target || 'all three spacecraft'} · ${craft} examples</span></div>
      <div class="eventGrid">${cards}</div>`,
    hint: 'Bright pixels show activity · Click any image to switch examples (' + (sample + 1) + '/2)',
  };
}
