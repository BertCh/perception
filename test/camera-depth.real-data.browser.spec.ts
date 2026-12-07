// Camera depth on the mirrored Argoverse 2 log, scored against LiDAR. Skipped when the mirror has
// not been fetched (`npm run fetch-data`).
//
// Two windows of seven consecutive frames (8-14 and 48-54); the first two of each only fill the
// motion-stereo history. Scores are per camera, averaged over the ten scored frames.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {invertPoseRecord} from '@luma-contributors/analysis/analysis-core';
import type {ArgoverseLog} from '../src/argoverse/log';
import {PerceptionPipeline, POINT_CAPACITY, type DepthMetrics, type FrameInputs} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS, type RigCamera} from '../src/perception/rig';
import {
  closeFrame,
  collectGPUErrors,
  createTestDevice,
  loadFrame,
  openMirroredLog,
  readFloats,
  readSignedWords,
  readWords
} from './support/gpu';

const WINDOWS = [
  [8, 14],
  [48, 54]
] as const;
const WARM_UP_FRAMES = 2;
/**
 * Floors per camera, from these measurements (frames 10-14 and 50-54, Apple GPU via Chromium):
 *
 *   camera             AbsRel  RMSE    δ<1.25  coverage  median camera/LiDAR
 *   ring_front_center  0.093   5.37 m  0.934   16.5%     0.964
 *   ring_front_left    0.134   4.25 m  0.839   21.0%     0.942
 *   ring_front_right   0.183   5.24 m  0.756   19.7%     0.925
 *   ring_side_left     0.137   5.33 m  0.860   17.4%     0.911
 *   ring_side_right    0.293   6.13 m  0.680   17.3%     0.948
 *   ring_rear_left     0.119   5.83 m  0.859   21.6%     0.941
 *   ring_rear_right    0.459   9.49 m  0.523   13.5%     0.934
 *
 * The right-side cameras are weak, and rear right is poor: it faces the low sun (lens flare), and
 * both look across a long iron fence, whose repeating bars alias to wrong, nearer depths while the
 * LiDAR passes between them to the house behind. Every camera reads 4-9% nearer than LiDAR; the
 * synthetic test shows no such bias in the stage, and a CPU photometric search on the raw images
 * prefers 0.88-0.98 times the LiDAR depth too, so it comes from the inputs (pose baseline, image
 * scale or LiDAR range), not the sweep. Floors leave about 0.06 of δ, a third of AbsRel and a third
 * of coverage for numeric differences between GPUs; a regression larger than that should fail.
 */
const FLOORS: Record<string, {absoluteRelative: number; deltaBelow125: number; coverage: number}> = {
  ring_front_center: {absoluteRelative: 0.13, deltaBelow125: 0.87, coverage: 0.11},
  ring_front_left: {absoluteRelative: 0.18, deltaBelow125: 0.78, coverage: 0.14},
  ring_front_right: {absoluteRelative: 0.25, deltaBelow125: 0.69, coverage: 0.13},
  ring_side_left: {absoluteRelative: 0.19, deltaBelow125: 0.8, coverage: 0.11},
  ring_side_right: {absoluteRelative: 0.4, deltaBelow125: 0.62, coverage: 0.11},
  ring_rear_left: {absoluteRelative: 0.16, deltaBelow125: 0.8, coverage: 0.14},
  ring_rear_right: {absoluteRelative: 0.62, deltaBelow125: 0.46, coverage: 0.09}
};

const MISSING_MIRROR = 'Argoverse 2 mirror absent: run "npm run fetch-data" to enable the real-data tests';

type CameraScore = {
  camera: string;
  absoluteRelative: number;
  rootMeanSquare: number;
  deltaBelow125: number;
  /** Mean valid camera-depth pixels per frame, as a fraction of the working image. */
  coverage: number;
  /** Mean pixels per frame where camera and LiDAR depth are both valid. */
  pairs: number;
  /** Median camera / LiDAR depth ratio over all paired pixels: below one reads nearer. */
  medianRatio: number;
};

const log: ArgoverseLog | null = await openMirroredLog();

describe.skipIf(!log)('camera depth on the Argoverse 2 mirror', () => {
  let device: WebGPUDevice;
  let pipeline: PerceptionPipeline;
  let rig: RigCamera[];
  const errors: string[] = [];
  const warmUpValidCounts: number[] = [];
  const perFrame: DepthMetrics[][] = [];
  const coverage: number[][] = [];
  const ratios: number[][] = [];
  const mapAgreement = {bothDecided: 0, agreeing: 0, cameraOccupied: 0, cameraOccupiedLidarOccupied: 0};
  let lidarCheck: {frame: FrameInputs; bits: Uint32Array} | undefined;

  beforeAll(async () => {
    if (!log) return;
    rig = makeRig(log);
    device = await createTestDevice();
    errors.push(...(await collectGPUErrors(device, () => void (pipeline = new PerceptionPipeline(device, rig)))));
    for (const [first, last] of WINDOWS) {
      pipeline.reset();
      for (let frameIndex = first; frameIndex <= last; frameIndex++) {
        const frame = await loadFrame(log, rig, frameIndex);
        errors.push(
          ...(await collectGPUErrors(device, () => {
            pipeline.upload(frame);
            pipeline.run();
          }))
        );
        const validity = await readWords(pipeline.columns.cameraDepthValidity.buffer);
        if (frameIndex - first < WARM_UP_FRAMES) {
          warmUpValidCounts.push(validity.reduce((sum, value) => sum + value, 0));
          closeFrame(frame);
          continue;
        }
        await scoreFrame(validity);
        if (!lidarCheck) {
          lidarCheck = {frame, bits: await readWords(pipeline.columns.lidarDepthBits.buffer)};
        } else {
          closeFrame(frame);
        }
      }
    }
  });

  async function scoreFrame(validity: Uint32Array) {
    perFrame.push(await pipeline.readDepthMetrics());
    const camera = await readFloats(pipeline.columns.cameraDepth.buffer);
    const lidar = await readFloats(pipeline.columns.lidarDepth.buffer);
    const lidarValidity = await readWords(pipeline.columns.lidarValidity.buffer);
    coverage.push(
      rig.map(({index}) => {
        let count = 0;
        for (let pixel = index * WORK_PIXELS; pixel < (index + 1) * WORK_PIXELS; pixel++) count += validity[pixel];
        return count / WORK_PIXELS;
      })
    );
    for (const {index} of rig) {
      ratios[index] ??= [];
      for (let pixel = index * WORK_PIXELS; pixel < (index + 1) * WORK_PIXELS; pixel++) {
        if (validity[pixel] && lidarValidity[pixel]) ratios[index].push(camera[pixel] / lidar[pixel]);
      }
    }
    const maps = await Promise.all(
      [pipeline.cameraMap, pipeline.lidarMap].flatMap(map => [
        readSignedWords(map.logOdds.buffer),
        readWords(map.validity.buffer)
      ])
    );
    const [cameraOdds, cameraValid, lidarOdds, lidarValid] = maps as [Int32Array, Uint32Array, Int32Array, Uint32Array];
    for (let cell = 0; cell < cameraOdds.length; cell++) {
      if (!cameraValid[cell] || !lidarValid[cell] || !cameraOdds[cell] || !lidarOdds[cell]) continue;
      mapAgreement.bothDecided++;
      if (Math.sign(cameraOdds[cell]) === Math.sign(lidarOdds[cell])) mapAgreement.agreeing++;
      if (cameraOdds[cell] > 0) {
        mapAgreement.cameraOccupied++;
        if (lidarOdds[cell] > 0) mapAgreement.cameraOccupiedLidarOccupied++;
      }
    }
  }

  function getScores(): CameraScore[] {
    return rig.map(({index, name}) => {
      const frames = perFrame.map(metrics => metrics[index]).filter(metrics => metrics.valid);
      const mean = (pick: (metrics: DepthMetrics) => number) =>
        frames.reduce((sum, metrics) => sum + pick(metrics), 0) / frames.length;
      const sorted = [...ratios[index]].sort((a, b) => a - b);
      return {
        camera: name,
        absoluteRelative: mean(metrics => metrics.absoluteRelative),
        rootMeanSquare: mean(metrics => metrics.rootMeanSquare),
        deltaBelow125: mean(metrics => metrics.deltaBelow125),
        coverage: coverage.reduce((sum, frame) => sum + frame[index], 0) / coverage.length,
        pairs: perFrame.reduce((sum, metrics) => sum + metrics[index].validCount, 0) / perFrame.length,
        medianRatio: sorted[sorted.length >> 1]
      };
    });
  }

  afterAll(() => {
    if (lidarCheck) closeFrame(lidarCheck.frame);
    pipeline?.destroy();
    device?.destroy();
  });

  it('runs every frame without GPU validation errors', () => {
    expect(errors).toEqual([]);
  });

  it('holds camera depth back until each window has two earlier frames', () => {
    expect(warmUpValidCounts).toEqual([0, 0, 0, 0]);
  });

  it('scores camera depth against LiDAR per camera', () => {
    const scores = getScores();
    console.log(
      scores
        .map(
          score =>
            `${score.camera.padEnd(18)} AbsRel ${score.absoluteRelative.toFixed(3)} RMSE ` +
            `${score.rootMeanSquare.toFixed(2)} m δ<1.25 ${score.deltaBelow125.toFixed(3)} coverage ` +
            `${(score.coverage * 100).toFixed(1)}% pairs ${score.pairs.toFixed(0)} median ratio ` +
            `${score.medianRatio.toFixed(3)}`
        )
        .join('\n')
    );
    expect(scores.length).toBe(7);
    for (const score of scores) {
      const floor = FLOORS[score.camera];
      expect(score.absoluteRelative, `${score.camera} AbsRel`).toBeLessThan(floor.absoluteRelative);
      expect(score.deltaBelow125, `${score.camera} δ<1.25`).toBeGreaterThan(floor.deltaBelow125);
      expect(score.coverage, `${score.camera} coverage`).toBeGreaterThan(floor.coverage);
      expect(Math.abs(score.medianRatio - 1), `${score.camera} median ratio`).toBeLessThan(0.12);
    }
  });

  it('builds a camera map that agrees with the LiDAR map where both decide', () => {
    // Cells both maps observe with nonzero log odds, over the ten scored frames. Measured with the
    // 0-0.8 m obstacle band: 54,094 cells, 50,236 (92.9%) of the same sign. Most are free road.
    // Camera-occupied cells are the weak part: only 657 of 3,186 (21%) are LiDAR-occupied. Depth
    // more than about 20% short on the road below the horizon lifts the point into the obstacle
    // band, and about 15% of camera pixels are off by more than 25% (δ<1.25 above).
    console.log(`map agreement: ${JSON.stringify(mapAgreement)}`);
    const {bothDecided, agreeing, cameraOccupied, cameraOccupiedLidarOccupied} = mapAgreement;
    expect(bothDecided).toBeGreaterThan(30_000);
    expect(agreeing / bothDecided).toBeGreaterThan(0.89);
    expect(cameraOccupiedLidarOccupied / cameraOccupied).toBeGreaterThan(0.15);
  });

  it('projects LiDAR into every camera where a CPU projection puts it', () => {
    // Regression for the LiDAR path: the nearest return per working pixel from the "project-lidar"
    // kernel, against a float64 CPU projection from the calibration and motion-compensated pose.
    const {frame, bits} = lidarCheck!;
    const count = Math.min(frame.sweep.pointCount, POINT_CAPACITY);
    const positions = frame.sweep.positions;
    let filled = 0;
    let matching = 0;
    for (const camera of rig) {
      const egoToCamera = invertPoseRecord(frame.cameraToEgo[camera.index]);
      const [fx, fy, cx, cy] = camera.intrinsics;
      const nearest = new Float64Array(WORK_PIXELS).fill(Infinity);
      for (let point = 0; point < count; point++) {
        const [x, y, z] = [positions[3 * point], positions[3 * point + 1], positions[3 * point + 2]];
        const along = (row: number) =>
          egoToCamera[4 * row] * x + egoToCamera[4 * row + 1] * y + egoToCamera[4 * row + 2] * z + egoToCamera[4 * row + 3];
        const depth = along(2);
        if (depth <= 0.5) continue;
        const column = Math.floor((fx * along(0)) / depth + cx + 0.5);
        const row = Math.floor((fy * along(1)) / depth + cy + 0.5);
        if (column < 0 || row < 0 || column >= camera.width || row >= camera.height) continue;
        const pixel = row * camera.width + column;
        nearest[pixel] = Math.min(nearest[pixel], depth);
      }
      const gpu = new Float32Array(bits.buffer, camera.index * WORK_PIXELS * 4, WORK_PIXELS);
      for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
        if (!Number.isFinite(nearest[pixel])) continue;
        filled++;
        if (Math.abs(gpu[pixel] - nearest[pixel]) <= 1e-3 * nearest[pixel]) matching++;
      }
    }
    console.log(`LiDAR projection: ${matching} of ${filled} CPU-filled pixels match the GPU`);
    expect(filled).toBeGreaterThan(30_000);
    expect(matching / filled).toBeGreaterThan(0.99);
  });
});

if (!log) {
  describe('camera depth on the Argoverse 2 mirror', () => {
    it.skip(MISSING_MIRROR, () => {});
  });
}
