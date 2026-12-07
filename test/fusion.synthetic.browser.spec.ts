// The fusion stage against CPU oracles, on two synthetic cameras that each face a wall. Camera
// depth is the true depth with a known scale error; LiDAR depth is the true depth on a sparse
// subset of pixels. No dataset is needed.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {packGPUFrameStamp} from '@luma-contributors/analysis/analysis-core';
import {getGPUBirdsEyeViewFusionParameterValues} from '@luma-contributors/analysis/raster-analysis';
import {GPUResources, type Column} from '../src/gpu/resources';
import {MAP, MAP_GRID} from '../src/perception/birds-eye-map';
import {OBSTACLE_BAND} from '../src/perception/pipeline';
import {WORK_LONG_SIDE, WORK_PIXELS, WORK_SHORT_SIDE} from '../src/perception/rig';
import {DEFAULT_FUSION_SETTINGS, FusionStage, isHeldOut, type FusionSummary} from '../src/stages/fusion';
import {collectGPUErrors, createTestDevice, readFloats, readSignedWords, readWords} from './support/gpu';

// A landscape camera looking along ego x at a wall 20 m ahead, and a portrait camera looking along
// ego y at a wall 15 m to the left. Camera axes are x right, y down, z forward.
const CAMERAS = [
  {
    index: 0,
    name: 'forward',
    width: WORK_LONG_SIDE,
    height: WORK_SHORT_SIDE,
    intrinsics: [210.5, 211.25, 127.3, 95.6],
    cameraToEgo: [0, 0, 1, 1.5, -1, 0, 0, 0.1, 0, -1, 0, 1.4],
    /** Axial depth of the wall, and the factor that brings the camera's depth onto it. */
    wallDepth: 18.5,
    scale: 1.08
  },
  {
    index: 1,
    name: 'left',
    width: WORK_SHORT_SIDE,
    height: WORK_LONG_SIDE,
    intrinsics: [205.75, 204.5, 95.1, 128.4],
    cameraToEgo: [1, 0, 0, 0.9, 0, 0, 1, 0.6, 0, -1, 0, 1.5],
    wallDepth: 14.4,
    scale: 0.93
  }
];
const ALL_PIXELS = CAMERAS.length * WORK_PIXELS;

/** A repeatable value in [-1, 1) per pixel. */
function getNoise(index: number): number {
  return ((Math.imul(index, 0x85ebca6b) >>> 8) & 0xffff) / 0x8000 - 1;
}

function makeDepth() {
  const cameraDepth = new Float32Array(ALL_PIXELS);
  const cameraValidity = new Uint32Array(ALL_PIXELS);
  const lidarDepth = new Float32Array(ALL_PIXELS);
  const lidarValidity = new Uint32Array(ALL_PIXELS);
  for (const camera of CAMERAS) {
    for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
      const index = camera.index * WORK_PIXELS + pixel;
      // Camera depth misses every fifth pixel and carries 1% of noise on top of its scale error.
      cameraValidity[index] = pixel % 5 === 2 ? 0 : 1;
      cameraDepth[index] = (camera.wallDepth / camera.scale) * (1 + 0.01 * getNoise(index));
      // LiDAR returns on every eleventh pixel, some of them where the camera has no depth.
      lidarValidity[index] = pixel % 11 === 4 ? 1 : 0;
      lidarDepth[index] = camera.wallDepth;
    }
  }
  return {cameraDepth, cameraValidity, lidarDepth, lidarValidity};
}

/** Lower median of log(LiDAR / camera) over the fit half of the returns, as a scale. */
function getExpectedScale(camera: (typeof CAMERAS)[number], depth: ReturnType<typeof makeDepth>): number {
  const votes: number[] = [];
  for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
    const index = camera.index * WORK_PIXELS + pixel;
    if (depth.lidarValidity[index] && depth.cameraValidity[index] && !isHeldOut(pixel)) {
      votes.push(Math.log(depth.lidarDepth[index]) - Math.log(depth.cameraDepth[index]));
    }
  }
  votes.sort((first, second) => first - second);
  return Math.exp(votes[Math.ceil(votes.length / 2) - 1]);
}

/** Mean of |prediction - LiDAR| / LiDAR over the held-out returns with a prediction. */
function getHeldOutError(
  camera: (typeof CAMERAS)[number],
  depth: ReturnType<typeof makeDepth>,
  factor: number
): {absoluteRelative: number; count: number} {
  let total = 0;
  let count = 0;
  for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
    const index = camera.index * WORK_PIXELS + pixel;
    if (!depth.lidarValidity[index] || !depth.cameraValidity[index] || !isHeldOut(pixel)) continue;
    total += Math.abs(factor * depth.cameraDepth[index] - depth.lidarDepth[index]) / depth.lidarDepth[index];
    count++;
  }
  return {absoluteRelative: total / count, count};
}

describe('depth fusion', () => {
  let device: WebGPUDevice;
  let resources: GPUResources;
  let stage: FusionStage;
  let lidarValidity: Column<'uint32'>;
  let mapParameters: Column<'uint32'>;
  const depth = makeDepth();
  const errors: string[] = [];

  beforeAll(async () => {
    device = await createTestDevice();
    resources = new GPUResources(device);
    const column = resources.column.bind(resources);
    lidarValidity = column('test-lidar-validity', 'uint32', ALL_PIXELS, depth.lidarValidity);
    const parameters = getGPUBirdsEyeViewFusionParameterValues({grid: MAP_GRID, ...OBSTACLE_BAND, reset: true});
    mapParameters = column('test-map-parameters', 'uint32', parameters.length, parameters);
    const frameStamp = packGPUFrameStamp({frameIndex: 0, timestampMicroseconds: 0n});
    errors.push(
      ...(await collectGPUErrors(device, () => {
        stage = new FusionStage(device, {
          rig: CAMERAS,
          cameraDepth: column('test-camera-depth', 'float32', ALL_PIXELS, depth.cameraDepth),
          cameraDepthValidity: column('test-camera-validity', 'uint32', ALL_PIXELS, depth.cameraValidity),
          lidarDepth: column('test-lidar-depth', 'float32', ALL_PIXELS, depth.lidarDepth),
          lidarValidity,
          placement: {
            mapParameters,
            rigToWorld: column('test-rig-to-map', 'float32', 12, Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)),
            frameStamp: column('test-frame-stamp', 'uint32', frameStamp.length, frameStamp),
            cameraToRig: column(
              'test-camera-to-ego',
              'float32',
              24,
              Float32Array.from(CAMERAS.flatMap(camera => camera.cameraToEgo))
            ),
            intrinsics: column(
              'test-intrinsics',
              'float32',
              8,
              Float32Array.from(CAMERAS.flatMap(camera => camera.intrinsics))
            ),
            cameraAvailability: column('test-availability', 'uint32', 2, Uint32Array.of(1, 1))
          }
        });
      }))
    );
  });

  afterAll(() => {
    stage?.destroy();
    resources?.destroy();
    device?.destroy();
  });

  async function runFrame(): Promise<FusionSummary> {
    let summary: FusionSummary | undefined;
    errors.push(
      ...(await collectGPUErrors(device, async () => {
        stage.run();
        summary = await stage.readSummary();
      }))
    );
    if (!summary) throw new Error('The fusion stage returned no summary');
    return summary;
  }

  it('fits each camera its own scale from the LiDAR returns it was given', async () => {
    const summary = await runFrame();
    expect(errors).toEqual([]);
    for (const camera of CAMERAS) {
      const got = summary.cameras[camera.index];
      const expected = getExpectedScale(camera, depth);
      expect(got.corrected, camera.name).toBe(true);
      expect(got.fresh, camera.name).toBe(true);
      // The first supported frame seeds the filter with its own median.
      expect(got.scale, camera.name).toBeCloseTo(expected, 4);
      expect(Math.abs(got.scale - camera.scale), camera.name).toBeLessThan(0.01);
      expect(got.inlierCount, camera.name).toBeGreaterThan(DEFAULT_FUSION_SETTINGS.minimumInlierCount);
    }
  });

  it('publishes corrected and fused depth pixel for pixel', async () => {
    const summary = await runFrame();
    const corrected = await readFloats(stage.correctedDepth.buffer);
    const correctedValidity = await readWords(stage.correctedValidity.buffer);
    const fused = await readFloats(stage.depth.buffer);
    const fusedValidity = await readWords(stage.validity.buffer);
    let fusedCount = 0;
    let lidarCount = 0;
    for (const camera of CAMERAS) {
      const {scale} = summary.cameras[camera.index];
      for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
        const index = camera.index * WORK_PIXELS + pixel;
        expect(correctedValidity[index], `corrected validity ${index}`).toBe(depth.cameraValidity[index]);
        if (depth.cameraValidity[index]) {
          expect(Math.abs(corrected[index] / (scale * depth.cameraDepth[index]) - 1)).toBeLessThan(1e-5);
        }
        const expectedValid = depth.lidarValidity[index] || depth.cameraValidity[index];
        expect(fusedValidity[index], `fused validity ${index}`).toBe(expectedValid);
        if (depth.lidarValidity[index]) {
          lidarCount++;
          expect(fused[index]).toBe(depth.lidarDepth[index]);
        } else if (depth.cameraValidity[index]) {
          expect(fused[index]).toBe(corrected[index]);
        }
        fusedCount += expectedValid;
      }
    }
    expect(summary.fusedCount).toBe(fusedCount);
    expect(summary.lidarCount).toBe(lidarCount);
    expect(errors).toEqual([]);
  });

  it('scores the depth before and after on returns the fit never saw', async () => {
    const summary = await runFrame();
    for (const camera of CAMERAS) {
      const got = summary.cameras[camera.index];
      const before = getHeldOutError(camera, depth, 1);
      const after = getHeldOutError(camera, depth, got.scale);
      expect(got.before.valid && got.after.valid, camera.name).toBe(true);
      expect(got.before.validCount, camera.name).toBe(before.count);
      expect(got.after.validCount, camera.name).toBe(after.count);
      expect(got.before.absoluteRelative, camera.name).toBeCloseTo(before.absoluteRelative, 4);
      expect(got.after.absoluteRelative, camera.name).toBeCloseTo(after.absoluteRelative, 4);
      // A 7 to 8% scale error comes down to the 1% noise.
      expect(got.before.absoluteRelative, camera.name).toBeGreaterThan(0.06);
      expect(got.after.absoluteRelative, camera.name).toBeLessThan(0.01);
    }
    expect(errors).toEqual([]);
  });

  it('puts each wall in the map where LiDAR measured it, not where the camera guessed', async () => {
    await runFrame();
    const logOdds = await readSignedWords(stage.map.logOdds.buffer);
    const validity = await readWords(stage.map.validity.buffer);
    const getIndex = (metres: number) => Math.floor((metres - MAP.minimum) / MAP.cellSize);
    // The forward wall stands at ego x = 20 m. Uncorrected, the camera would put it at 18.6 m.
    const wallColumn = getIndex(20);
    // The left wall stands at ego y = 15 m. Uncorrected, the camera would put it at 16.1 m.
    const wallRow = getIndex(15);
    let forward = 0;
    let left = 0;
    for (let row = 0; row < MAP.height; row++) {
      for (let column = 0; column < MAP.width; column++) {
        const cell = row * MAP.width + column;
        if (!validity[cell] || logOdds[cell] <= 0) continue;
        const onForwardWall = Math.abs(column - wallColumn) <= 1;
        const onLeftWall = Math.abs(row - wallRow) <= 1;
        expect(onForwardWall || onLeftWall, `occupied cell at column ${column}, row ${row}`).toBe(true);
        if (onForwardWall) forward++;
        if (onLeftWall) left++;
      }
    }
    // Each wall fills its camera's field of view: tens of half-metre cells.
    expect(forward).toBeGreaterThan(20);
    expect(left).toBeGreaterThan(10);
    expect(errors).toEqual([]);
  });

  it('keeps correcting with the filtered scale when a frame has no LiDAR overlap', async () => {
    const seeded = await runFrame();
    lidarValidity.buffer.write(new Uint32Array(ALL_PIXELS));
    const coasting = await runFrame();
    for (const camera of CAMERAS) {
      const got = coasting.cameras[camera.index];
      expect(got.corrected, camera.name).toBe(true);
      expect(got.fresh, camera.name).toBe(false);
      expect(got.scale, camera.name).toBeCloseTo(seeded.cameras[camera.index].scale, 5);
      expect(got.variance, camera.name).toBeGreaterThan(seeded.cameras[camera.index].variance);
    }
    expect(coasting.lidarCount).toBe(0);

    // After a reset there is no scale to fall back on, so nothing is published until LiDAR returns.
    stage.reset();
    const unseeded = await runFrame();
    for (const camera of CAMERAS) {
      expect(unseeded.cameras[camera.index].corrected, camera.name).toBe(false);
    }
    expect(unseeded.fusedCount).toBe(0);
    lidarValidity.buffer.write(depth.lidarValidity);
    const reseeded = await runFrame();
    for (const camera of CAMERAS) {
      expect(reseeded.cameras[camera.index].fresh, camera.name).toBe(true);
    }
    expect(errors).toEqual([]);
  });
});
