// Trims a `vite build` for GitHub Pages and checks it fits.
//
//   node scripts/prepare-pages.mjs [dist]
//
// Vite copies all of public/ into dist/, so the data mirror comes along. This removes what the
// app never reads (raw checkpoints, unused converted models, and the LZ4 Feather tables wherever
// an uncompressed Arrow copy sits beside them), then fails if a file exceeds the Pages limit of
// 100 MB or the site exceeds 1 GB.

import {existsSync} from 'node:fs';
import {readdir, rm, stat} from 'node:fs/promises';
import {join, resolve} from 'node:path';

const MODELS_SERVED = new Set(['moge-2-vits', 'promptda-vits', 'NOTICE.md']);
const FILE_LIMIT = 100 * 1024 ** 2;
const SITE_LIMIT = 1024 ** 3;

const dist = resolve(process.argv[2] ?? 'dist');

async function* walk(directory) {
  for (const entry of await readdir(directory, {withFileTypes: true})) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) yield* walk(path);
    else yield path;
  }
}

const models = join(dist, 'data/models');
if (existsSync(models)) {
  for (const entry of await readdir(models)) {
    if (!MODELS_SERVED.has(entry)) await rm(join(models, entry), {recursive: true, force: true});
  }
}

let removedFeather = 0;
for await (const path of walk(dist)) {
  if (path.endsWith('.feather') && existsSync(path.replace(/\.feather$/, '.arrow'))) {
    await rm(path);
    removedFeather++;
  }
}

let total = 0;
const oversized = [];
for await (const path of walk(dist)) {
  const {size} = await stat(path);
  total += size;
  if (size > FILE_LIMIT) oversized.push(path);
}

const megabytes = bytes => `${(bytes / 1024 ** 2).toFixed(0)} MB`;
console.log(`Removed ${removedFeather} Feather tables with Arrow copies; site is ${megabytes(total)}`);
if (oversized.length) throw new Error(`Files over 100 MB: ${oversized.join(', ')}`);
if (total > SITE_LIMIT) throw new Error(`Site is ${megabytes(total)}, over the 1 GB Pages limit`);
