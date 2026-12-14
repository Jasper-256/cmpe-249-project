import { build } from 'esbuild';
import fs from 'node:fs';
const read = (path) => fs.readFileSync(path, 'utf8');
const {
  outputFiles: [bundle],
} = await build({
  entryPoints: ['src/app.js'],
  bundle: true,
  format: 'iife',
  loader: { '.mp3': 'dataurl', '.png': 'dataurl' },
  target: 'es2022',
  minify: true,
  write: false,
});
const html = read('src/index.html')
  .replace('/* LAB_STYLE */', () => read('src/style.css'))
  .replace('/* LAB_SCRIPT */', () => bundle.text.replaceAll('</script', '<\\/script'))
  .replace('<!-- LICENSE -->', () => '<!-- ' + read('node_modules/three/LICENSE') + ' -->');
fs.writeFileSync('index.html', html);
