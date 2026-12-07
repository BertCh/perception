// Synthetic depth carry on one pinhole camera, with a CPU reprojection oracle. No data needed.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {GPUResources, StageGraph} from '../src/gpu/resources';
import {CAMERA_TABLE, CAMERA_TABLE_STRIDE, WORK_PIXELS} from '../src/perception/rig';
import {DepthCarry, type DepthRaster} from '../src/stages/depth-carry';
import {readDepth, type DepthReadout} from './support/depth-readout';
import {collectGPUErrors, createTestDevice} from './support/gpu';

const CAMERA = {index: 0, width: 256, height: 192};
const [FX, FY, CX, CY] = [128, 120, 128, 96];
type Point = readonly [number, number, number];
type Sample = readonly [x: number, y: number, depth: number, valid?: number];

function egoPose(yaw: number, [x, y, z]: Point): Float32Array {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return Float32Array.of(c, -s, 0, x, s, c, 0, y, 0, 0, 1, z);
}

const STATIONARY = egoPose(0, [0, 0, 0]);
// Camera right, down and forward are ego -y, -z and +x, with an offset from the ego origin.
const CAMERA_TO_EGO = Float32Array.of(0, 0, 1, 0.5, -1, 0, 0, -0.25, 0, -1, 0, 1.25);
const EGO_TO_CAMERA = Float32Array.of(0, -1, 0, -0.25, 0, 0, -1, 1.25, 1, 0, 0, -0.5);

function transform(pose: Float32Array, [x, y, z]: Point): Point {
  return [
    pose[0] * x + pose[1] * y + pose[2] * z + pose[3],
    pose[4] * x + pose[5] * y + pose[6] * z + pose[7],
    pose[8] * x + pose[9] * y + pose[10] * z + pose[11]
  ];
}

function toEgo(pose: Float32Array, [x, y, z]: Point): Point {
  // Undo the translation, then rotate with the transpose of the orthonormal rotation.
  const dx = x - pose[3];
  const dy = y - pose[7];
  const dz = z - pose[11];
  return [
    pose[0] * dx + pose[4] * dy + pose[8] * dz,
    pose[1] * dx + pose[5] * dy + pose[9] * dz,
    pose[2] * dx + pose[6] * dy + pose[10] * dz
  ];
}

function rasterize(samples: readonly Sample[]): DepthReadout {
  const depth = new Float32Array(WORK_PIXELS);
  const validity = new Uint32Array(WORK_PIXELS);
  for (const [x, y, z, valid = 1] of samples) {
    depth[y * CAMERA.width + x] = z;
    validity[y * CAMERA.width + x] = valid;
  }
  return {depth, validity};
}

/** CPU pinhole projection and z-buffer. The motion fixture spaces points too far apart to fill. */
function reproject(samples: readonly Sample[], key: Float32Array, current: Float32Array): DepthReadout {
  const nearest = new Map<number, number>();
  for (const [u, v, z] of samples) {
    const ray: Point = [(u - CX) * z / FX, (v - CY) * z / FY, z];
    const world = transform(key, transform(CAMERA_TO_EGO, ray));
    const [x, y, depth] = transform(EGO_TO_CAMERA, toEgo(current, world));
    if (depth <= 0.5) continue;
    const column = Math.round(FX * x / depth + CX);
    const row = Math.round(FY * y / depth + CY);
    if (column < 0 || column >= CAMERA.width || row < 0 || row >= CAMERA.height) continue;
    const pixel = row * CAMERA.width + column;
    nearest.set(pixel, Math.min(depth, nearest.get(pixel) ?? Infinity));
  }
  return rasterize(Array.from(nearest, ([pixel, depth]) => [pixel % CAMERA.width, Math.floor(pixel / CAMERA.width), depth]));
}

function expectRaster(actual: DepthReadout, expected: DepthReadout, tolerance = 0): void {
  expect(actual.validity.findIndex((valid, pixel) => valid !== expected.validity[pixel]), 'validity mismatch').toBe(-1);
  expect(actual.depth.findIndex((depth, pixel) => !(Math.abs(depth - expected.depth[pixel]) <= tolerance)),
    'depth mismatch').toBe(-1);
}

describe('depth carry on a synthetic camera', () => {
  let device: WebGPUDevice;
  let resources: GPUResources;
  let carry: DepthCarry;
  let capture: (samples: readonly Sample[], pose?: Float32Array) => void;
  let warp: (pose?: Float32Array) => void;
  let output: DepthRaster;

  beforeAll(async () => {
    device = await createTestDevice();
    resources = new GPUResources(device);
    const errors = await collectGPUErrors(device, () => {
      const table = new Float32Array(CAMERA_TABLE_STRIDE);
      table.set(EGO_TO_CAMERA, CAMERA_TABLE.egoToCamera);
      table.set([FX, FY, CX, CY], CAMERA_TABLE.workIntrinsics);
      table.set([CAMERA.width, CAMERA.height], CAMERA_TABLE.workSize);
      const cameraTable = resources.column('carry-camera', 'float32', table.length, table);
      const frameTable = resources.column('carry-frame', 'float32', 12, STATIONARY);
      const raster = (name: string): DepthRaster => ({
        depth: resources.column(`carry-${name}-depth`, 'float32', WORK_PIXELS),
        validity: resources.column(`carry-${name}-validity`, 'uint32', WORK_PIXELS)
      });
      const estimate = raster('estimate');
      output = raster('output');
      carry = new DepthCarry(resources, 'carry', [CAMERA], {cameraTable, frameTable});
      const captureGraph = new StageGraph(device, {id: 'capture-depth-key'});
      const warpGraph = new StageGraph(device, {id: 'warp-depth-key'});
      carry.add(captureGraph, [0], estimate, output);
      carry.add(warpGraph, [], estimate, output);
      const captureCommands = resources.compile(captureGraph);
      const warpCommands = resources.compile(warpGraph);
      capture = (samples, pose = STATIONARY) => {
        const {depth, validity} = rasterize(samples);
        estimate.depth.buffer.write(depth);
        estimate.validity.buffer.write(validity);
        frameTable.buffer.write(pose);
        resources.submit(captureCommands, 'capture-depth-key');
      };
      warp = (pose = STATIONARY) => {
        frameTable.buffer.write(pose);
        resources.submit(warpCommands, 'warp-depth-key');
      };
    });
    expect(errors).toEqual([]);
  });

  afterAll(() => {
    resources?.destroy();
    device?.destroy();
  });

  it('keeps the same pixels and depth when the ego pose is unchanged', async () => {
    const surfaces: Sample[] = [[0, 0, 3], [31, 48, 5], [127, 96, 18], [255, 191, 42]];
    const errors = await collectGPUErrors(device, () => {
      capture([...surfaces, [45, 48, 9, 0], [55, 48, NaN], [65, 48, Infinity], [75, 48, -2]]);
      warp();
    });
    expect(errors).toEqual([]);
    expectRaster(await readDepth(output), rasterize(surfaces));
  });

  it('reprojects from the original key under ego translation and rotation', async () => {
    const samples: Sample[] = [[42, 54, 9], [110, 151, 13], [166, 96, 17], [205, 131, 32], [249, 54, 7], [200, 32, 0.71]];
    const key = egoPose(-0.07, [1.25, -0.5, 0.2]);
    const current = egoPose(0.12, [2.05, -0.85, 0.35]);
    const expected = reproject(samples, key, current);
    const errors = await collectGPUErrors(device, async () => {
      capture(samples, key);
      warp(current);
      expectRaster(await readDepth(output), expected, 0.0001);
      // Returning to the key pose recovers even points that went out of view in the first warp.
      warp(key);
      expectRaster(await readDepth(output), rasterize(samples), 0.0001);
    });
    expect(errors).toEqual([]);
    const projected = expected.validity.reduce((count, valid) => count + valid, 0);
    console.log(`DEPTH-CARRY keys=${samples.length} projected=${projected} recovered=${samples.length} errors=${errors.length}`);
    expect(projected).toBe(4);
  });

  it('keeps the nearer surface when two keys land on one pixel', async () => {
    const errors = await collectGPUErrors(device, async () => {
      for (const direction of [-1, 1]) {
        // A quarter metre along camera x moves 4 m and 8 m depths by 8 and 4 pixels.
        capture([[128 + direction * 8, 96, 4], [128 + direction * 4, 96, 8]]);
        warp(egoPose(0, [0, -direction * 0.25, 0]));
        expectRaster(await readDepth(output), rasterize([[128, 96, 4]]));
      }
    });
    expect(errors).toEqual([]);
  });

  it('fills supported cracks and leaves holes open at foreground boundaries', async () => {
    const samples: Sample[] = [
      [39, 96, 10], [41, 96, 11],
      [79, 96, 10], [82, 96, 10],
      [119, 96, 5], [120, 95, 5], [122, 96, 30], [120, 98, 30],
      [159, 96, 5], [160, 95, 5], [161, 95, 30], [161, 97, 30]
    ];
    const errors = await collectGPUErrors(device, () => { capture(samples); warp(); });
    expect(errors).toEqual([]);
    const {depth, validity} = await readDepth(output);
    const row = 96 * CAMERA.width;
    expect([40, 80, 120, 160].map(x => validity[row + x])).toEqual([1, 1, 0, 0]);
    expect(depth[row + 40]).toBeCloseTo(2 / (1 / 10 + 1 / 11), 5);
    expect(depth[row + 80]).toBeCloseTo(10, 5);
    for (const [x, y, z] of samples) expect(depth[y * CAMERA.width + x]).toBe(z);
  });

  it('clears the keys on reset', async () => {
    const samples: Sample[] = [[32, 64, 5], [128, 96, 12]];
    const errors = await collectGPUErrors(device, async () => {
      capture(samples);
      warp();
      expectRaster(await readDepth(output), rasterize(samples));
      carry.reset();
      warp();
      expectRaster(await readDepth(output), rasterize([]));
    });
    expect(errors).toEqual([]);
  });
});
