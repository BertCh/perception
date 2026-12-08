// Mirrors a time slice of one Argoverse 2 Sensor log from the public S3 bucket into
// public/data/av2/<log>/ so the demo runs offline and without re-downloading frames.
//
//   node scripts/fetch-argoverse.mjs [--log <uuid>] [--split val] [--start 0] [--seconds 8]
//                                    [--stereo] [--out public/data/av2]
//
// Argoverse 2 is CC BY-NC-SA 4.0. The mirror is gitignored: do not commit or redistribute it
// outside those terms. See DATA.md.

import {createWriteStream, existsSync, mkdirSync, statSync, writeFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {Readable} from 'node:stream';
import {pipeline} from 'node:stream/promises';
import {fileURLToPath} from 'node:url';
import {convertLog} from './convert-feather.mjs';

const BUCKET_URL = 'https://s3.amazonaws.com/argoverse';
const RING_CAMERAS = [
  'ring_front_center',
  'ring_front_left',
  'ring_front_right',
  'ring_side_left',
  'ring_side_right',
  'ring_rear_left',
  'ring_rear_right'
];
const STEREO_CAMERAS = ['stereo_front_left', 'stereo_front_right'];
const DOWNLOAD_CONCURRENCY = 12;

function readArguments(argv) {
  const options = {
    log: '02678d04-cc9f-3148-9f95-1ba66347dff9',
    split: 'val',
    start: 0,
    seconds: 8,
    stereo: false,
    out: 'public/data/av2'
  };
  for (let index = 0; index < argv.length; index++) {
    const name = argv[index].replace(/^--/, '');
    if (!(name in options)) throw new Error(`Unknown option ${argv[index]}`);
    if (typeof options[name] === 'boolean') options[name] = true;
    else if (typeof options[name] === 'number') options[name] = Number(argv[++index]);
    else options[name] = argv[++index];
  }
  if (!Number.isFinite(options.start) || !(options.seconds > 0)) {
    throw new Error('--start and --seconds must be numbers, with --seconds above zero');
  }
  return options;
}

/** Lists every object under a prefix as {key, size}. */
async function listObjects(prefix) {
  const objects = [];
  let continuationToken;
  do {
    const query = new URLSearchParams({'list-type': '2', prefix, 'max-keys': '1000'});
    if (continuationToken) query.set('continuation-token', continuationToken);
    const response = await fetch(`${BUCKET_URL}?${query}`);
    if (!response.ok) throw new Error(`Listing ${prefix} failed with HTTP ${response.status}`);
    const text = await response.text();
    for (const [, contents] of text.matchAll(/<Contents>(.*?)<\/Contents>/gs)) {
      const key = contents.match(/<Key>([^<]+)<\/Key>/)?.[1];
      const size = Number(contents.match(/<Size>(\d+)<\/Size>/)?.[1]);
      if (key) objects.push({key, size});
    }
    continuationToken = text.match(/<NextContinuationToken>([^<]+)</)?.[1];
  } while (continuationToken);
  return objects;
}

/** Timestamp stems (nanoseconds, as strings) of the files in one sensor directory, ascending. */
function getTimestamps(objects, logPrefix, directory, extension) {
  const prefix = `${logPrefix}${directory}/`;
  return objects
    .filter(({key}) => key.startsWith(prefix) && key.endsWith(extension))
    .map(({key}) => key.slice(prefix.length, -extension.length))
    .filter(stem => /^\d+$/.test(stem))
    .sort((first, second) => (BigInt(first) < BigInt(second) ? -1 : 1));
}

/** Index of the candidate nearest to the target, both in nanoseconds. */
function findNearest(candidates, target) {
  let best = 0;
  let bestDistance = null;
  for (const [index, candidate] of candidates.entries()) {
    const difference = candidate - target;
    const distance = difference < 0n ? -difference : difference;
    if (bestDistance === null || distance < bestDistance) {
      best = index;
      bestDistance = distance;
    }
  }
  return best;
}

async function download(key, size, destination) {
  if (existsSync(destination) && statSync(destination).size === size) return false;
  mkdirSync(dirname(destination), {recursive: true});
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(`${BUCKET_URL}/${key}`);
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
      await pipeline(Readable.fromWeb(response.body), createWriteStream(destination));
      if (statSync(destination).size !== size) throw new Error('size mismatch');
      return true;
    } catch (error) {
      if (attempt === 4) throw new Error(`Download of ${key} failed: ${error.message}`);
      await new Promise(done => setTimeout(done, 500 * attempt));
    }
  }
}

async function main() {
  const options = readArguments(process.argv.slice(2));
  const projectDirectory = resolve(dirname(fileURLToPath(import.meta.url)), '..');
  const outputDirectory = resolve(projectDirectory, options.out, options.log);
  const logPrefix = `datasets/av2/sensor/${options.split}/${options.log}/`;

  console.log(`Listing s3://argoverse/${logPrefix}`);
  const objects = await listObjects(logPrefix);
  if (objects.length === 0) throw new Error(`No objects under ${logPrefix}`);
  const sizes = new Map(objects.map(({key, size}) => [key, size]));

  const allSweeps = getTimestamps(objects, logPrefix, 'sensors/lidar', '.feather');
  const origin = BigInt(allSweeps[0]);
  const windowStart = origin + BigInt(Math.round(options.start * 1e9));
  const windowEnd = windowStart + BigInt(Math.round(options.seconds * 1e9));
  const sweeps = allSweeps.filter(stem => BigInt(stem) >= windowStart && BigInt(stem) < windowEnd);
  if (sweeps.length === 0) throw new Error('The requested window contains no LiDAR sweeps');

  // One image per camera per sweep: the capture nearest to the sweep's reference time.
  const cameraNames = [...RING_CAMERAS, ...(options.stereo ? STEREO_CAMERAS : [])];
  const cameras = {};
  for (const name of cameraNames) {
    const captures = getTimestamps(objects, logPrefix, `sensors/cameras/${name}`, '.jpg');
    if (captures.length === 0) throw new Error(`Camera ${name} has no images`);
    const numeric = captures.map(BigInt);
    const selected = new Set(sweeps.map(stem => captures[findNearest(numeric, BigInt(stem))]));
    cameras[name] = [...selected];
  }

  const keys = [
    'calibration/intrinsics.feather',
    'calibration/egovehicle_SE3_sensor.feather',
    'city_SE3_egovehicle.feather',
    'annotations.feather',
    ...objects
      .map(({key}) => key.slice(logPrefix.length))
      .filter(name => name.startsWith('map/') && name.endsWith('.json')),
    ...sweeps.map(stem => `sensors/lidar/${stem}.feather`),
    ...cameraNames.flatMap(name =>
      cameras[name].map(stem => `sensors/cameras/${name}/${stem}.jpg`)
    )
  ];
  const totalBytes = keys.reduce((sum, name) => sum + (sizes.get(logPrefix + name) ?? 0), 0);
  console.log(
    `${sweeps.length} sweeps, ${cameraNames.length} cameras, ${keys.length} files, ` +
      `${(totalBytes / 1e6).toFixed(0)} MB`
  );

  let next = 0;
  let fetched = 0;
  let completed = 0;
  await Promise.all(
    Array.from({length: DOWNLOAD_CONCURRENCY}, async () => {
      while (next < keys.length) {
        const name = keys[next++];
        const size = sizes.get(logPrefix + name);
        if (size === undefined) throw new Error(`Missing object ${name}`);
        if (await download(logPrefix + name, size, join(outputDirectory, name))) fetched++;
        if (++completed % 100 === 0) console.log(`  ${completed}/${keys.length}`);
      }
    })
  );

  const mapArchive = keys.find(name => /^map\/log_map_archive_.*\.json$/.test(name));
  const manifest = {
    dataset: 'Argoverse 2 Sensor',
    license: 'CC BY-NC-SA 4.0',
    attribution: 'Argoverse 2 (Wilson et al., NeurIPS Datasets and Benchmarks 2021), argoverse.org',
    logId: options.log,
    split: options.split,
    source: `${BUCKET_URL}/${logPrefix}`,
    sweeps,
    cameras,
    mapArchive: mapArchive ?? null
  };
  writeFileSync(join(outputDirectory, 'manifest.json'), `${JSON.stringify(manifest, null, 1)}\n`);
  console.log(`Fetched ${fetched} new files into ${outputDirectory}`);
  // Uncompressed copies of every table, so the browser skips JavaScript LZ4 on each sweep.
  const converted = await convertLog(outputDirectory);
  console.log(`Wrote ${converted} uncompressed Arrow copies`);
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
