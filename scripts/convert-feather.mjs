// Writes an uncompressed Arrow IPC copy (.arrow) beside every LZ4-compressed Feather table in a
// mirrored log, and records it in the manifest. The browser parses LZ4 in JavaScript on the main
// thread, about 90 ms per LiDAR sweep; an uncompressed copy parses in under a millisecond, for
// about 15% more disk. Idempotent: existing copies newer than their source are kept.
//
//   node scripts/convert-feather.mjs [public/data/av2/<log>]   (default: every mirrored log)
//
// The copies are derived from Argoverse 2 data (CC BY-NC-SA 4.0) and stay in the gitignored
// mirror, like their sources. See DATA.md.

import {existsSync, readdirSync, readFileSync, statSync, writeFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parse} from '@loaders.gl/core';
import {ArrowLoader} from '@loaders.gl/tables/arrow';
import {tableToIPC} from 'apache-arrow';

/** Manifest field naming the extension the loader should read tables from. */
export const IPC_EXTENSION = '.arrow';

function listFeather(directory) {
  return readdirSync(directory, {withFileTypes: true}).flatMap(entry => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return listFeather(path);
    return entry.name.endsWith('.feather') ? [path] : [];
  });
}

/** Converts one mirrored log in place and returns the number of new copies. */
export async function convertLog(logDirectory) {
  const manifestPath = join(logDirectory, 'manifest.json');
  if (!existsSync(manifestPath)) throw new Error(`No manifest.json in ${logDirectory}`);
  let written = 0;
  for (const source of listFeather(logDirectory)) {
    const target = source.slice(0, -'.feather'.length) + IPC_EXTENSION;
    if (existsSync(target) && statSync(target).mtimeMs >= statSync(source).mtimeMs) continue;
    const table = await parse(readFileSync(source), ArrowLoader, {worker: false});
    writeFileSync(target, tableToIPC(table, 'file'));
    written++;
  }
  // Recorded last, so an interrupted run never points the loader at missing copies.
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  if (manifest.tableExtension !== IPC_EXTENSION) {
    manifest.tableExtension = IPC_EXTENSION;
    writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 1)}\n`);
  }
  return written;
}

async function main() {
  const projectDirectory = resolve(dirname(fileURLToPath(import.meta.url)), '..');
  const root = resolve(projectDirectory, 'public/data/av2');
  const logs = process.argv[2]
    ? [resolve(process.argv[2])]
    : readdirSync(root).map(name => join(root, name)).filter(path => existsSync(join(path, 'manifest.json')));
  for (const log of logs) {
    const start = performance.now();
    const written = await convertLog(log);
    console.log(`${log}: ${written} uncompressed copies in ${((performance.now() - start) / 1000).toFixed(1)} s`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
