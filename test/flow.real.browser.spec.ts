// FlowStage on the mirrored Argoverse 2 log, through the real perception pipeline (rectified
// luminance, LiDAR depth per camera, motion-compensated camera poses). Measured flow is compared
// with the static-world flow from LiDAR depth and the dataset ego motion: on static structure the
// two should agree, on annotated moving objects they should not. Skipped when the mirror has not
// been fetched (`npm run fetch-data`).

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {Device} from '@luma.gl/core';
import type {ArgoverseLog, Pose} from '../src/argoverse/log';
import {PerceptionPipeline, type FrameInputs} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS, type RigCamera} from '../src/perception/rig';
import {
  FLOW_VALID,
  FlowStage,
  GEOMETRIC_FLOW_VALID,
  type FlowFields,
  type FlowSummary
} from '../src/stages/flow';
import {composePoses, invertPose} from '../src/stages/odometry-trajectory';
import {closeFrame, createTestDevice, loadFrame, openMirroredLog, readFloats, readWords} from './support/gpu';

const log = await openMirroredLog();
if (!log) {
  console.warn('flow.real: skipped, no Argoverse mirror at public/data/av2/. Run "npm run fetch-data" first.');
}

/** Consecutive sweeps: eight flow pairs from the middle of the slice. */
const FIRST_FRAME = 20;
const FRAME_COUNT = 9;
/** Box margin when deciding whether a LiDAR pixel lies on an annotated object, in metres. */
const BOX_MARGIN = 0.3;

let device: Device;

beforeAll(async () => {
  if (log) device = await createTestDevice();
});

afterAll(() => {
  device?.destroy();
});

type ObjectMasks = {staticPixels: Uint8Array; movingPixels: Uint8Array};

/** Annotated tracks that moved more than 1 m/s since the previous sweep. */
function getMovingTracks(activeLog: ArgoverseLog, index: number): Set<string> {
  const moving = new Set<string>();
  const previous = new Map(activeLog.getAnnotations(index - 1).map(box => [box.trackId, box]));
  const now = activeLog.getEgoToCity(activeLog.sweepTimestamps[index]);
  const then = activeLog.getEgoToCity(activeLog.sweepTimestamps[index - 1]);
  const seconds = Number(activeLog.sweepTimestamps[index] - activeLog.sweepTimestamps[index - 1]) / 1e9;
  for (const box of activeLog.getAnnotations(index)) {
    const before = previous.get(box.trackId);
    if (!before) continue;
    const a = composePoses(box.boxToEgo, now);
    const b = composePoses(before.boxToEgo, then);
    if (Math.hypot(a[3] - b[3], a[7] - b[7]) / seconds > 1) moving.add(box.trackId);
  }
  return moving;
}

/**
 * Classifies every pixel with LiDAR depth: static when its surface point is inside no annotated
 * box, moving when it is inside the box of a moving track. Points come from the pipeline's own
 * depth and the frame's camera poses, unprojected on the CPU.
 */
function getObjectMasks(
  activeLog: ArgoverseLog,
  rig: readonly RigCamera[],
  frame: FrameInputs,
  depth: Float32Array,
  depthValidity: Uint32Array
): ObjectMasks {
  const movingTracks = getMovingTracks(activeLog, frame.frameIndex);
  const boxes = activeLog.getAnnotations(frame.frameIndex).map(box => ({
    egoToBox: invertPose(box.boxToEgo),
    half: box.size.map(size => size / 2 + BOX_MARGIN),
    moving: movingTracks.has(box.trackId)
  }));
  const staticPixels = new Uint8Array(rig.length * WORK_PIXELS);
  const movingPixels = new Uint8Array(rig.length * WORK_PIXELS);
  for (const camera of rig) {
    const cameraToEgo: Pose = frame.cameraToEgo[camera.index];
    const [fx, fy, cx, cy] = camera.intrinsics;
    for (let local = 0; local < WORK_PIXELS; local++) {
      const index = camera.index * WORK_PIXELS + local;
      if (!depthValidity[index]) continue;
      const z = depth[index];
      const point = [((local % camera.width) - cx) / fx * z, (Math.floor(local / camera.width) - cy) / fy * z, z];
      const ego = [0, 1, 2].map(
        row =>
          cameraToEgo[4 * row] * point[0] + cameraToEgo[4 * row + 1] * point[1] +
          cameraToEgo[4 * row + 2] * point[2] + cameraToEgo[4 * row + 3]
      );
      let inside: (typeof boxes)[number] | undefined;
      for (const box of boxes) {
        const boxPoint = [0, 1, 2].map(
          row =>
            box.egoToBox[4 * row] * ego[0] + box.egoToBox[4 * row + 1] * ego[1] +
            box.egoToBox[4 * row + 2] * ego[2] + box.egoToBox[4 * row + 3]
        );
        if (boxPoint.every((value, axis) => Math.abs(value) <= box.half[axis])) {
          inside = box;
          break;
        }
      }
      if (!inside) staticPixels[index] = 1;
      else if (inside.moving) movingPixels[index] = 1;
    }
  }
  return {staticPixels, movingPixels};
}

const median = (values: number[]) =>
  values.length ? [...values].sort((first, second) => first - second)[values.length >> 1] : NaN;

function sampleBilinear(image: Float32Array, camera: RigCamera, x: number, y: number): number {
  const column = Math.min(Math.max(Math.floor(x), 0), camera.width - 2);
  const row = Math.min(Math.max(Math.floor(y), 0), camera.height - 2);
  const [wx, wy] = [x - column, y - row];
  const at = (c: number, r: number) => image[camera.index * WORK_PIXELS + r * camera.width + c];
  return (
    (1 - wy) * ((1 - wx) * at(column, row) + wx * at(column + 1, row)) +
    wy * ((1 - wx) * at(column, row + 1) + wx * at(column + 1, row + 1))
  );
}

type CameraStatistics = {
  /** End-point errors on static pixels with both flows. */
  staticErrors: number[];
  /** The same, restricted to geometric flow below SMALL_FLOW pixels. */
  smallFlowErrors: number[];
  movingErrors: number[];
  /** |current - previous warped| luminance on static LiDAR pixels, for zero and geometric flow. */
  photometricZero: number[];
  photometricGeometric: number[];
};

/** Geometric flow below which Lucas-Kanade is in its working range here, in pixels. */
const SMALL_FLOW = 10;

function accumulate(
  statistics: CameraStatistics[],
  rig: readonly RigCamera[],
  fields: FlowFields,
  masks: ObjectMasks,
  luminance: Float32Array,
  previousLuminance: Float32Array
): void {
  for (const camera of rig) {
    const target = statistics[camera.index];
    for (let local = 0; local < WORK_PIXELS; local++) {
      const index = camera.index * WORK_PIXELS + local;
      const bits = fields.validity[index];
      const both = (bits & (FLOW_VALID | GEOMETRIC_FLOW_VALID)) === (FLOW_VALID | GEOMETRIC_FLOW_VALID);
      if (masks.movingPixels[index] && both) target.movingErrors.push(fields.residual[index]);
      if (!masks.staticPixels[index] || !(bits & GEOMETRIC_FLOW_VALID)) continue;
      const geometric = [fields.geometricFlow[2 * index], fields.geometricFlow[2 * index + 1]];
      const [x, y] = [local % camera.width, Math.floor(local / camera.width)];
      target.photometricZero.push(Math.abs(luminance[index] - previousLuminance[index]));
      target.photometricGeometric.push(
        Math.abs(luminance[index] - sampleBilinear(previousLuminance, camera, x + geometric[0], y + geometric[1]))
      );
      if (!both) continue;
      target.staticErrors.push(fields.residual[index]);
      if (Math.hypot(geometric[0], geometric[1]) < SMALL_FLOW) target.smallFlowErrors.push(fields.residual[index]);
    }
  }
}

// Measured on this log, frames 20-28 (eight pairs at about 11 m/s), Apple M-series WebGPU,
// headless Chromium, default Lucas-Kanade settings (radius 7, 4 levels, forward-backward check):
//   static median end-point error, all flow / flow under 10 px:
//     front_center 0.32 / 0.31 px, front_left 0.85 / 0.65, front_right 1.91 / 1.06,
//     side_left 1.33 / 1.61, side_right 18.25 / 3.48 (31 px only), rear_left 0.56 / 0.48,
//     rear_right 0.89 / 0.63. Above about 20 px of motion Lucas-Kanade saturates: side_right
//     sees mostly 20-60 px and fails there (87% of its pixels above 3 px).
//   photometric check of the geometric flow: median |dI| falls from zero-flow to geometric warp
//     on every camera (front_center 0.027 -> 0.0135, side_right 0.034 -> 0.027).
//   annotated moving objects: only 140-190 pixels per camera on front_center and the rear
//     cameras (same-direction traffic), residual median 0.1-0.25 px; this log does not exercise
//     moving-object detection.
//   flow stage time, submit to fence: about 68 ms per frame for seven cameras.
const RESIDUAL_THRESHOLD = 3;
const SMALL_FLOW_MEDIAN = 2;
const FRONT_CENTER_MEDIAN = 0.5;
const FRONT_CENTER_ABOVE_THRESHOLD = 0.05;
const PHOTOMETRIC_RATIO = 0.9;

describe.skipIf(!log)('FlowStage (Argoverse 2 log)', () => {
  it('agrees with LiDAR + ego-motion flow on static structure within the operator range', async () => {
    if (!log) return;
    const rig = makeRig(log);
    const pipeline = new PerceptionPipeline(device, rig);
    const flow = new FlowStage(device, pipeline.columns, rig, {residualThreshold: RESIDUAL_THRESHOLD});
    const statistics: CameraStatistics[] = rig.map(() => ({
      staticErrors: [],
      smallFlowErrors: [],
      movingErrors: [],
      photometricZero: [],
      photometricGeometric: []
    }));
    const times: number[] = [];
    const summaries: FlowSummary[] = [];
    let previousLuminance: Float32Array | null = null;
    try {
      for (let frameIndex = FIRST_FRAME; frameIndex < FIRST_FRAME + FRAME_COUNT; frameIndex++) {
        const frame = await loadFrame(log, rig, frameIndex);
        try {
          pipeline.upload(frame);
          pipeline.run();
          // Fence on the pipeline so the timing below covers the flow stage alone.
          await pipeline.columns.lidarValidity.buffer.readAsync(0, 4);
          const start = performance.now();
          flow.run();
          await flow.columns.validity.buffer.readAsync(0, 4);
          times.push(performance.now() - start);
          const luminance = await readFloats(pipeline.columns.luminance.buffer);
          if (previousLuminance) {
            const [fields, depth, depthValidity, summary] = await Promise.all([
              flow.readFields(),
              readFloats(pipeline.columns.lidarDepth.buffer),
              readWords(pipeline.columns.lidarValidity.buffer),
              flow.readSummary()
            ]);
            summaries.push(summary);
            const masks = getObjectMasks(log, rig, frame, depth, depthValidity);
            accumulate(statistics, rig, fields, masks, luminance, previousLuminance);
          }
          previousLuminance = luminance;
        } finally {
          closeFrame(frame);
        }
      }
    } finally {
      flow.destroy();
      pipeline.destroy();
    }

    const lines = [`${summaries.length} pairs, flow stage ${median(times.slice(1)).toFixed(1)} ms median (submit to fence)`];
    for (const camera of rig) {
      const entry = statistics[camera.index];
      const above = entry.staticErrors.filter(error => error > RESIDUAL_THRESHOLD).length;
      lines.push(
        `${camera.name.padEnd(18)} static: n ${entry.staticErrors.length} median ${median(entry.staticErrors).toFixed(2)} px, ` +
          `>${RESIDUAL_THRESHOLD} px ${((100 * above) / entry.staticErrors.length).toFixed(1)}%, under ${SMALL_FLOW} px ` +
          `n ${entry.smallFlowErrors.length} median ${median(entry.smallFlowErrors).toFixed(2)} px; moving: n ` +
          `${entry.movingErrors.length} median ${median(entry.movingErrors).toFixed(2)} px; |dI| zero ` +
          `${median(entry.photometricZero).toFixed(4)} geometric ${median(entry.photometricGeometric).toFixed(4)}`
      );
      // readSummary covers every pixel with both flows (static and moving), per pair.
      const bins = summaries[summaries.length - 1].cameras[camera.index].byMagnitude;
      lines.push(
        `${''.padEnd(18)} last pair readSummary by |geometric|: ` +
          bins.map(bin => `<${bin.upTo}: ${bin.pixelCount ? bin.medianEndPointError.toFixed(2) : '-'} (${bin.pixelCount})`).join(', ')
      );
    }
    console.log(lines.join('\n'));

    expect(summaries).toHaveLength(FRAME_COUNT - 1);
    for (const camera of rig) {
      const entry = statistics[camera.index];
      // The geometric flow explains the image change better than no motion on every camera.
      expect(median(entry.photometricGeometric)).toBeLessThan(PHOTOMETRIC_RATIO * median(entry.photometricZero));
      // Where the motion is within Lucas-Kanade's range, the two flows agree.
      if (entry.smallFlowErrors.length >= 1000) {
        expect(median(entry.smallFlowErrors)).toBeLessThan(SMALL_FLOW_MEDIAN);
      }
    }
    const front = statistics[0];
    expect(rig[0].name).toBe('ring_front_center');
    expect(median(front.staticErrors)).toBeLessThan(FRONT_CENTER_MEDIAN);
    expect(front.staticErrors.filter(error => error > RESIDUAL_THRESHOLD).length / front.staticErrors.length).toBeLessThan(
      FRONT_CENTER_ABOVE_THRESHOLD
    );
  });
});
