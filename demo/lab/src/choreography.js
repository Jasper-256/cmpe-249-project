import { chapterStarts, steps, stepAt } from './steps.js';

// Absolute camera offsets from each model's home view. The audio clock also drives
// the controls, so a seek or a slow frame cannot put the script ahead of the scene.
export const duration = 114;
const resultsStart = chapterStarts.at(-1);
const smooth = (t, a, b) => {
  const u = Math.min(1, Math.max(0, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
};
export function tourFrame(t) {
  const frame = {
    mode: 0,
    craft: 'SOHO',
    yaw: 0,
    pitch: 0,
    roll: 0,
    zoom: 1,
    settings: { glare: 0 },
    chart: null,
    focus: '',
  };
  if (t < 22.15) {
    frame.yaw = -0.68 * (1 - smooth(t, 0, 7));
    frame.pitch = 0.23 * Math.sin(t * 0.35);
    frame.zoom = 0.84 + 0.16 * smooth(t, 0, 7);
    frame.roll = 0.14 * (1 - smooth(t, 5, 9));
    frame.settings.glare = Math.round(92 * smooth(t, 7.8, 10.4));
    frame.settings.position = Math.round(82 - 160 * smooth(t, 10, 17.3) + 128 * smooth(t, 17.3, 22.15));
    frame.focus = t < 7.1 ? '' : t < 13.75 ? 'glare' : 'map';
    frame.settings.grid = t >= 13.75;
  } else if (t < 40) {
    frame.mode = 1;
    const moving = Math.min(9, t - 22.15) + Math.max(t - 36.15, 0);
    frame.yaw = 0.68 * Math.sin(moving * 0.45);
    frame.pitch = 0.22 * Math.cos(moving * 0.45);
    frame.roll = 0.12 * Math.sin(moving * 0.65);
    frame.settings.glare = 55;
    // Display the angular speed of this sweep instead of the manual spin default.
    const velocity = Math.hypot(
      0.68 * 0.45 * Math.cos(moving * 0.45),
      0.22 * 0.45 * Math.sin(moving * 0.45),
      0.12 * 0.65 * Math.cos(moving * 0.65),
    );
    frame.settings.speed = t >= 31.15 && t < 36.15 ? 0 : Math.round((velocity * 180) / Math.PI);
    frame.focus = t >= 30.6 ? 'readout' : 'map';
  } else if (t < 59.6) {
    frame.mode = 2;
    frame.craft = 'Satty';
    frame.yaw = 0.53 * Math.sin((t - 40) * 0.38);
    frame.roll = 0.18 * Math.sin((t - 40) * 0.53);
    frame.pitch = 0.12 * Math.cos((t - 40) * 0.67);
    frame.settings.bypass = t < 47.8;
    frame.settings.glare = Math.round(74 + 16 * smooth(t, 48.3, 51));
    frame.settings.position = Math.round(52 * Math.sin((t - 40) * 0.45));
    frame.focus = t < 47.2 ? 'action' : 'readout';
    frame.settings.weights = t >= 53.85;
  } else if (t < steps[resultsStart].start) {
    frame.mode = 3;
    frame.craft = 'Cassini';
    frame.yaw = -0.57 + 0.69 * smooth(t, 59.6, 65.7);
    frame.pitch = -0.16 + 0.18 * smooth(t, 59.6, 65.7);
    frame.settings.noise = Math.round(42 * smooth(t, 66.6, 69.9));
    frame.focus = t < 66.5 ? 'map' : t < 69 ? 'noise' : 'readout';
  } else {
    const index = stepAt(t);
    frame.chart = ['study', 'sim', 'real', 'augmentation', 'training'][index - resultsStart];
    if (frame.chart === 'augmentation') {
      const elapsed = t - steps[index].start;
      frame.focus = elapsed < 4.8 ? 'synthetic' : elapsed < 9.8 ? 'augmented' : 'lab';
    }
  }
  return frame;
}
