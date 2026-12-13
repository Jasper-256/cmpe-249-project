import results from './results.json' with { type: 'json' };

export const crafts = ['SOHO', 'Cassini', 'Satty'];
export const degree = (x) => x.toFixed(1) + '°';
export const shortName = (row) =>
  row.name.replace(', clean-trained', ' · no glare').replace(' (no s)', '');
export const method = (name) => results.find((r) => r.name === name);
export const pairs = results
  .filter((r) => r.glare === false)
  .map((clean) => ({ clean, augmented: method(clean.name.replace(', clean-trained', '')) }));
export const value = (row, key, target) => (target ? row.targets[target.toLowerCase()] : row)[key];
export const ranking = (key, target) =>
  [...results].sort((a, b) => value(a, key, target) - value(b, key, target));

// A common rotation about the view axis makes the scalar errors comparable.
// This is a glyph for the measured angle, not a saved frame prediction.
export function offsetPoint(x, y, degrees) {
  const angle = (degrees * Math.PI) / 180;
  return [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle)];
}
