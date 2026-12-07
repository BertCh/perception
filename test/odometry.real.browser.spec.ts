// OdometryStage on the mirrored Argoverse 2 log, scored against the dataset's own ego poses
// (city_SE3_egovehicle). Skipped when the mirror has not been fetched (`npm run fetch-data`).
//
// The sweeps go straight into point columns, without the perception pipeline: odometry reads only
// the points and their count, and this keeps the test independent of the camera stages.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {Device} from '@luma.gl/core';
import type {ArgoverseLog, LidarSweep} from '../src/argoverse/log';
import {GPUResources} from '../src/gpu/resources';
import {POINT_CAPACITY} from '../src/perception/pipeline';
import {OdometryStage, type OdometrySettings, type OdometryStep} from '../src/stages/odometry';
import {composePoses, invertPose, scoreTrajectory} from '../src/stages/odometry-trajectory';
import {createTestDevice, openMirroredLog, readFloats, readWords} from './support/gpu';

const log = await openMirroredLog();
if (!log) {
  console.warn(
    'odometry.real: skipped, no Argoverse mirror at public/data/av2/. Run "npm run fetch-data" first.'
  );
}

const DEGREES = 180 / Math.PI;

let device: Device;
let resources: GPUResources;
let inputs: {points: ReturnType<GPUResources['column']>; pointCount: ReturnType<GPUResources['column']>};
const sweeps: LidarSweep[] = [];

beforeAll(async () => {
  if (!log) return;
  device = await createTestDevice();
  resources = new GPUResources(device);
  inputs = {
    points: resources.column('test-points', 'float32x3', POINT_CAPACITY),
    pointCount: resources.column('test-point-count', 'uint32', 1)
  };
  for (let index = 0; index < log.sweepCount; index++) sweeps.push(await log.loadSweep(index));
});

afterAll(() => {
  resources?.destroy();
  device?.destroy();
});

type Run = {
  steps: (OdometryStep | null)[];
  /** Milliseconds from submission to the step readback, per registered sweep. */
  times: number[];
  /** Inlier fraction of downsampled points inside annotated moving and static object boxes. */
  moving: {inliers: number; points: number};
  parked: {inliers: number; points: number};
  background: {inliers: number; points: number};
};

/** Annotated tracks that moved more than 1 m/s between this sweep and the previous one. */
function getMovingTracks(activeLog: ArgoverseLog, index: number): Set<string> {
  const moving = new Set<string>();
  if (index === 0) return moving;
  const previous = new Map(activeLog.getAnnotations(index - 1).map(box => [box.trackId, box]));
  const egoToCity = activeLog.getEgoToCity(activeLog.sweepTimestamps[index]);
  const previousEgoToCity = activeLog.getEgoToCity(activeLog.sweepTimestamps[index - 1]);
  for (const box of activeLog.getAnnotations(index)) {
    const before = previous.get(box.trackId);
    if (!before) continue;
    const now = composePoses(box.boxToEgo, egoToCity);
    const then = composePoses(before.boxToEgo, previousEgoToCity);
    const seconds = Number(activeLog.sweepTimestamps[index] - activeLog.sweepTimestamps[index - 1]) / 1e9;
    if (Math.hypot(now[3] - then[3], now[7] - then[7]) / seconds > 1) moving.add(box.trackId);
  }
  return moving;
}

async function runLog(activeLog: ArgoverseLog, settings: Partial<OdometrySettings>, count: number): Promise<Run> {
  const stage = new OdometryStage(device, inputs as never, settings);
  const run: Run = {
    steps: [],
    times: [],
    moving: {inliers: 0, points: 0},
    parked: {inliers: 0, points: 0},
    background: {inliers: 0, points: 0}
  };
  try {
    for (let index = 0; index < count; index++) {
      const sweep = sweeps[index];
      const pointCount = Math.min(sweep.pointCount, POINT_CAPACITY);
      inputs.points.buffer.write(sweep.positions.subarray(0, 3 * pointCount));
      inputs.pointCount.buffer.write(Uint32Array.of(pointCount));
      const start = performance.now();
      stage.run();
      const step = await stage.readStep();
      if (step) run.times.push(performance.now() - start);
      run.steps.push(step);
      if (!step) continue;

      // Where did the robust weights put returns on annotated objects?
      const source = await readFloats(stage.columns.source.buffer);
      const mask = await readWords(stage.columns.inlierMask.buffer);
      const movingTracks = getMovingTracks(activeLog, index);
      const boxes = activeLog.getAnnotations(index).map(box => ({
        egoToBox: invertPose(box.boxToEgo),
        half: box.size.map(size => size / 2 + 0.2),
        moving: movingTracks.has(box.trackId)
      }));
      for (let row = 0; row < step.sourceCount; row++) {
        const point = [source[3 * row], source[3 * row + 1], source[3 * row + 2]];
        let bucket = run.background;
        for (const box of boxes) {
          const local = [0, 1, 2].map(
            axis =>
              box.egoToBox[4 * axis] * point[0] +
              box.egoToBox[4 * axis + 1] * point[1] +
              box.egoToBox[4 * axis + 2] * point[2] +
              box.egoToBox[4 * axis + 3]
          );
          if (local.every((value, axis) => Math.abs(value) <= box.half[axis])) {
            bucket = box.moving ? run.moving : run.parked;
            break;
          }
        }
        bucket.points++;
        bucket.inliers += mask[row];
      }
    }
    return run;
  } finally {
    stage.destroy();
  }
}

function describeRun(label: string, activeLog: ArgoverseLog, run: Run) {
  const reference = run.steps.map((_, index) => activeLog.getEgoToCity(activeLog.sweepTimestamps[index]));
  const score = scoreTrajectory(run.steps.slice(1).map(step => (step?.accepted ? step.currentToPrevious : null)), reference);
  const registered = run.steps.filter((step): step is OdometryStep => step !== null);
  const fraction = (bucket: {inliers: number; points: number}) =>
    bucket.points ? `${((100 * bucket.inliers) / bucket.points).toFixed(1)}% of ${bucket.points}` : 'none';
  const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1];
  const lines = [
    `${label}: ${registered.length} steps over ${score.pathLength.toFixed(1)} m`,
    `  per step: translation mean ${(score.meanTranslationError * 100).toFixed(2)} cm, max ` +
      `${(score.maximumTranslationError * 100).toFixed(2)} cm; rotation mean ` +
      `${(score.meanRotationError * DEGREES).toFixed(3)}°, max ${(score.maximumRotationError * DEGREES).toFixed(3)}°`,
    `  chained: final position error ${score.finalPositionError.toFixed(3)} m ` +
      `(${(score.relativeDrift * 100).toFixed(2)}% of path), final rotation error ` +
      `${(score.finalRotationError * DEGREES).toFixed(3)}°`,
    `  iterations coarse median ${median(registered.map(step => step.coarseIterations))} max ` +
      `${Math.max(...registered.map(step => step.coarseIterations))}; fine median ` +
      `${median(registered.map(step => step.iterations))} max ${Math.max(...registered.map(step => step.iterations))}`,
    `  statuses ${[...new Set(registered.map(step => `${step.coarseStatus}/${step.status}`))].join(', ')}; ` +
      `source points median ${median(registered.map(step => step.sourceCount))}, dropped voxels max ` +
      `${Math.max(...registered.map(step => step.droppedVoxels))}`,
    `  inliers: moving objects ${fraction(run.moving)}, parked objects ${fraction(run.parked)}, ` +
      `everything else ${fraction(run.background)}`,
    `  time per sweep (submit to step readback) median ${median(run.times).toFixed(1)} ms`,
    ...score.steps.map(
      (error, index) =>
        `    step ${index + 1}: ${(error.translation * 100).toFixed(2)} cm ${(error.rotation * DEGREES).toFixed(3)}° ` +
        `(moved ${error.referenceDistance.toFixed(2)} m) it ${registered[index]?.coarseIterations}+${registered[index]?.iterations}`
    )
  ];
  console.log(lines.join('\n'));
  return score;
}

// Measured on this log (81 sweeps, 8 s, 87.4 m at about 11 m/s), Apple M-series WebGPU, headless
// Chromium, default settings:
//   constant-velocity seed: per-step translation error mean 1.15 cm, max 4.34 cm; rotation mean
//     0.034°, max 0.090°; chained drift 0.433 m (0.50% of path), final rotation 0.645°;
//     coarse iterations median 8, fine median 8; about 57 ms per sweep including readback.
//   identity seed: the same errors (the fine pass lands in the same place) but coarse iterations
//     median 12 and about 72 ms per sweep.
// For comparison, a wider fine window (0.8 m cutoff, 0.5 m Tukey) drifts 1.94% and a single wide
// pass 1.35%: these thresholds fail both, so they catch a regression to either.
const MEAN_STEP_TRANSLATION = 0.02;
const MAXIMUM_STEP_TRANSLATION = 0.06;
const MEAN_STEP_ROTATION_DEGREES = 0.06;
const RELATIVE_DRIFT = 0.01;
const FINAL_ROTATION_DEGREES = 1;

function expectWithinThresholds(run: Run, score: ReturnType<typeof scoreTrajectory>): void {
  expect(run.steps.length).toBeGreaterThanOrEqual(21);
  expect(run.steps.slice(1).every(step => step?.accepted)).toBe(true);
  expect(score.meanTranslationError).toBeLessThan(MEAN_STEP_TRANSLATION);
  expect(score.maximumTranslationError).toBeLessThan(MAXIMUM_STEP_TRANSLATION);
  expect(score.meanRotationError * DEGREES).toBeLessThan(MEAN_STEP_ROTATION_DEGREES);
  expect(score.relativeDrift).toBeLessThan(RELATIVE_DRIFT);
  expect(score.finalRotationError * DEGREES).toBeLessThan(FINAL_ROTATION_DEGREES);
}

describe.skipIf(!log)('OdometryStage (Argoverse 2 log)', () => {
  it('tracks every sweep of the slice against the dataset ego poses', async () => {
    if (!log) return;
    const run = await runLog(log, {seed: 'constant-velocity'}, log.sweepCount);
    const score = describeRun('constant-velocity seed', log, run);
    expectWithinThresholds(run, score);
    // Robust weighting keeps fewer returns on moving objects than on the static scene.
    expect(run.moving.points).toBeGreaterThan(100);
    expect(run.moving.inliers / run.moving.points).toBeLessThan(
      0.5 * (run.background.inliers / run.background.points)
    );
  });

  it('reaches the same accuracy from an identity seed, with more coarse iterations', async () => {
    if (!log) return;
    const run = await runLog(log, {seed: 'identity'}, log.sweepCount);
    const score = describeRun('identity seed', log, run);
    expectWithinThresholds(run, score);
  });
});
