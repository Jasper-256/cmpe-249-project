import cues from './narration.json' with { type: 'json' };

// One entry per voice cue. Silent playback animates one entry and waits for Next.
const labels = [
  'Docking with SOHO',
  'Glare sweep',
  'Clipping map',
  'Event camera',
  'Stop motion',
  'Restore motion',
  'Equal weights',
  'Clipping gate',
  'Event weights',
  'Pose solver',
  'Landmark noise',
  'Restore alignment',
  'Experiment',
  'Simulated glare',
  'Real sequences',
  'Transfer gap',
  'Glare training',
  'Takeaway',
];
const prompts = [
  'Docking requires both position and orientation. What happens when glare hides the edges we need?',
  'Watch the bright spot cross the panel. Click the spacecraft to aim it or drag the light slider.',
  'The grid marks patches where RGB pixels saturate. Move the light and watch the map follow.',
  'An event marks a brightness change. Mint means brighter and orange means darker.',
  'The RGB camera still sees SOHO. When motion stops, the event signal fades.',
  'Rotate the spacecraft to bring the edges back. Raise the threshold to suppress smaller changes.',
  'Start with a 50/50 blend of RGB and events, even where glare washes out the image.',
  'The gate shifts weight toward events in saturated patches. Toggle it to compare with equal weights.',
  'Each percentage shows the event weight in that patch. Does a clipped RGB pixel mean events are reliable?',
  'The solver fits a 3D pose to the orange landmarks. Mint rings show where the fit projects them.',
  'Moving the observed points changes the estimated pose. Try changing how many landmarks the solver uses.',
  'With the noise removed, the rings and observations align. Compare this live example with the measured results.',
];
export const steps = cues.map(([start], i) => ({
  start: i ? start : 0,
  label: labels[i],
  prompt: prompts[i],
}));
export const stepAt = (time) => steps.findLastIndex(({ start }) => start <= time);
