import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { duration, tourFrame } from './src/choreography.js';
import { eventComparison } from './src/event-comparison.js';
import { chapterStarts, steps, stepAt } from './src/steps.js';
import { pairs, ranking, offsetPoint, crafts, value } from './src/metrics.js';

const cues = JSON.parse(readFileSync(new URL('./src/narration.json', import.meta.url), 'utf8'));

test('each spoken cue opens on the matching live experiment or measured comparison', () => {
  const sequence = cues.map(([seconds]) => {
    const frame = tourFrame(seconds);
    return frame.chart ?? frame.mode;
  });
  assert.deepEqual(sequence, [
    0,
    0,
    0,
    1,
    1,
    1,
    2,
    2,
    2,
    3,
    3,
    'study',
    'sim',
    'real',
    'augmentation',
    'training',
  ]);
  assert.ok(duration <= 120);
  assert.ok(cues.every(([t], i) => t < duration && t > (cues[i - 1]?.[0] ?? 0)));
});

test('a seek reproduces the same camera and settings, including the event-camera pause', () => {
  const frame = tourFrame(33);
  assert.equal(frame.settings.speed, 0);
  assert.notEqual(tourFrame(38).yaw, frame.yaw);
  assert.deepEqual(tourFrame(35), frame);
  assert.equal(tourFrame(45).settings.bypass, true);
  assert.equal(tourFrame(50).settings.bypass, false);
  assert.ok(tourFrame(70).settings.noise > 0);
  assert.equal(tourFrame(71.99).settings.noise, 42);
  assert.equal(tourFrame(72).chart, 'study');
});

test('all frames stay inside the interactive control ranges', () => {
  const ranges = { speed: [0, 60], position: [-100, 100], glare: [0, 100], noise: [0, 45] };
  for (let i = 0; i < duration * 30; i++) {
    const { yaw, pitch, roll, zoom, settings } = tourFrame(i / 30);
    assert.ok([yaw, pitch, roll, zoom].every(Number.isFinite));
    for (const [key, [low, high]] of Object.entries(ranges)) {
      if (key in settings) assert.ok(settings[key] >= low && settings[key] <= high);
    }
  }
});

test('manual Next, timed playback and seeking all use the same 16 boundaries', () => {
  assert.equal(steps.length, 16);
  assert.equal(steps[0].start, 0);
  for (const [i, { start, label, prompt }] of steps.entries()) {
    assert.ok(label);
    assert.equal(stepAt(start), i);
    assert.equal(stepAt((steps[i + 1]?.start ?? duration) - 0.001), i);
    const f = tourFrame(start);
    if (i < 11) {
      assert.ok(prompt);
      assert.equal(f.mode, Math.floor(i / 3));
      assert.equal(f.chart, null);
    } else assert.ok(f.chart);
  }
  assert.deepEqual(chapterStarts.map((i) => steps[i].label),
    ['Docking with SOHO', 'Event camera', 'Equal weights', 'Pose solver', 'Experiment']);
  assert.equal(stepAt(duration), 15);
  assert.equal(tourFrame(14).settings.grid, true);
  assert.equal(tourFrame(55).settings.weights, true);
});

test('each target filter pools back to the frame-weighted benchmark for all eleven methods', () => {
  for (const key of ['sim', 'real']) {
    const rows = ranking(key);
    assert.equal(rows.length, 11);
    for (const row of rows) {
      let n = 0,
        total = 0;
      for (const craft of crafts) {
        const tar = row.targets[craft.toLowerCase()];
        const frames = key === 'sim' ? tar.validation : tar.frames;
        assert.equal(tar.sequences, 8);
        n += frames;
        total += value(row, key, craft) * frames;
      }
      assert.equal(n, key === 'sim' ? 1920 : 7894);
      assert.ok(Math.abs(total / n - row[key]) < 1e-10);
    }
  }
  assert.equal(ranking('sim')[0].name, 'Attention + clipping bias');
  assert.equal(ranking('real')[0].name, 'RGB only');
  assert.equal(ranking('sim').indexOf(ranking('real')[0]), 8);
  assert.deepEqual(
    pairs.map(({ clean, augmented }) => Math.round(100 * (1 - augmented.real / clean.real))),
    [52, 38],
  );
});

test('illustrated landmark offsets preserve radius and encode the measured angle without scaling', () => {
  for (const row of ranking('real'))
    for (const key of ['sim', 'real']) {
      for (const craft of ['', ...crafts]) {
        const angle = value(row, key, craft);
        const [x, y] = offsetPoint(3, -4, angle);
        assert.ok(Math.abs(Math.hypot(x, y) - 5) < 1e-10);
        const actual = (Math.acos((3 * x - 4 * y) / 25) * 180) / Math.PI;
        assert.ok(Math.abs(actual - angle) < 1e-9);
      }
    }
});

test('numbered script and walkthrough follow the spoken cues and timings', () => {
  const script = readFileSync(new URL('./Script.md', import.meta.url), 'utf8');
  const guide = readFileSync(new URL('./Walkthrough.md', import.meta.url), 'utf8');
  const sections = script.trim().split(/^## /m).slice(1);
  const table = guide.split('\n').filter((line) => /^\| \d+ \|/.test(line));
  assert.equal(sections.length, steps.length);
  assert.equal(table.length, steps.length);
  for (const [i, [time, speech]] of cues.entries()) {
    const line = speech.replace('Soho', 'SOHO');
    const seconds = Math.round(time);
    const clock = Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
    assert.equal(sections[i].trim(), (i + 1) + '. ' + steps[i].label + '\n\n' + line);
    const cells = table[i].split('|').map((text) => text.trim());
    assert.deepEqual([cells[1], cells[2], cells[4]], [String(i + 1), clock, line]);
  }
});

test('event audit shows pooled medians and switches examples without changing measurements', () => {
  const readings = (target, sample, isolated) =>
    [...eventComparison(target, sample, isolated).main.matchAll(/<strong>([^<]+)<\/strong>/g)]
      .map((match) => match[1]);
  assert.deepEqual(readings('', 1, false), ['36.7×', '2.6×', '1.9×']);
  assert.deepEqual(readings('', 1, true), ['5%', '48%', '9%']);
  assert.deepEqual(readings('SOHO', 0, false), ['50.9×', '3.0×', '2.0×']);
  for (const craft of crafts) {
    assert.deepEqual(readings(craft, 0, false), readings(craft, 1, false));
    assert.notEqual(eventComparison(craft, 0, false).main, eventComparison(craft, 1, false).main);
  }
  assert.deepEqual([93, 98, 103].map((t) => tourFrame(t).focus), ['synthetic', 'augmented', 'lab']);
  assert.equal(tourFrame(duration).chart, 'training');
});
