// The depth-cloud stage against a float64 CPU unprojection, on synthetic cameras and depth.
// No dataset is needed.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {GPUResources} from '../src/gpu/resources';
import {WORK_LONG_SIDE, WORK_PIXELS, WORK_SHORT_SIDE} from '../src/perception/rig';
import {DepthCloudStage} from '../src/stages/depth-cloud';
import {collectGPUErrors, createTestDevice, readFloats, readWords} from './support/gpu';

// A landscape camera looking along ego x and a portrait camera looking along ego y: camera axes
// are x right, y down, z forward, and each pose's columns are those axes in the ego frame.
const CAMERAS = [
  {
    index: 0,
    name: 'forward',
    width: WORK_LONG_SIDE,
    height: WORK_SHORT_SIDE,
    intrinsics: [210.5, 211.25, 127.3, 95.6],
    cameraToEgo: [0, 0, 1, 1.5, -1, 0, 0, 0.1, 0, -1, 0, 1.4]
  },
  {
    index: 1,
    name: 'left',
    width: WORK_SHORT_SIDE,
    height: WORK_LONG_SIDE,
    intrinsics: [205.75, 204.5, 95.1, 128.4],
    cameraToEgo: [1, 0, 0, 0.9, 0, 0, 1, 0.6, 0, -1, 0, 1.5]
  }
];
// The ego 40 m east and 25 m north of the local origin, turned 60 degrees and 3 m up.
const YAW = Math.PI / 3;
const EGO_TO_LOCAL = [
  Math.cos(YAW), -Math.sin(YAW), 0, 40,
  Math.sin(YAW), Math.cos(YAW), 0, 25,
  0, 0, 1, 3
];

function transform(pose: readonly number[], [x, y, z]: number[]): number[] {
  return [0, 4, 8].map(row => pose[row] * x + pose[row + 1] * y + pose[row + 2] * z + pose[row + 3]);
}

describe('depth cloud', () => {
  let device: WebGPUDevice;
  let resources: GPUResources;

  beforeAll(async () => {
    device = await createTestDevice();
    resources = new GPUResources(device);
  });

  afterAll(() => {
    resources?.destroy();
    device?.destroy();
  });

  it('lifts every valid depth pixel into the local frame with its image colour', async () => {
    const allPixels = CAMERAS.length * WORK_PIXELS;
    const depth = new Float32Array(allPixels);
    const validity = new Uint32Array(allPixels);
    const rgb = new Uint32Array(allPixels);
    for (let index = 0; index < allPixels; index++) {
      // Depths from 3 m to 63 m in a fixed pattern, with every seventh pixel missing.
      depth[index] = 3 + ((index * 7919) % 6000) / 100;
      validity[index] = index % 7 === 3 ? 0 : 1;
      rgb[index] = (index * 2654435761) % 0x1000000;
    }
    const stage = new DepthCloudStage(device, 'test', {
      rig: CAMERAS,
      intrinsics: resources.column(
        'test-intrinsics',
        'float32',
        8,
        Float32Array.from(CAMERAS.flatMap(camera => camera.intrinsics))
      ),
      cameraToRig: resources.column(
        'test-camera-to-ego',
        'float32',
        24,
        Float32Array.from(CAMERAS.flatMap(camera => camera.cameraToEgo))
      ),
      frameTable: resources.column('test-ego-to-local', 'float32', 12, Float32Array.from(EGO_TO_LOCAL)),
      rgb: resources.column('test-rgb', 'uint32', allPixels, rgb),
      depth: resources.column('test-depth', 'float32', allPixels, depth),
      validity: resources.column('test-validity', 'uint32', allPixels, validity)
    });
    try {
      let positions: Float32Array = new Float32Array();
      let colors: Uint32Array = new Uint32Array();
      let summary = {pointCount: 0, complete: false};
      const errors = await collectGPUErrors(device, async () => {
        stage.run();
        positions = await readFloats(stage.positions.buffer);
        colors = await readWords(stage.colors.buffer);
        summary = await stage.readSummary();
      });
      expect(errors).toEqual([]);

      let expectedCount = 0;
      let largestError = 0;
      for (const camera of CAMERAS) {
        const [fx, fy, cx, cy] = camera.intrinsics;
        for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
          const index = camera.index * WORK_PIXELS + pixel;
          const got = [positions[3 * index], positions[3 * index + 1], positions[3 * index + 2]];
          if (validity[index] === 0) {
            expect(got, `hole ${index}`).toEqual([1e6, 1e6, 1e6]);
            expect(colors[index]).toBe(0);
            continue;
          }
          expectedCount++;
          const column = pixel % camera.width;
          const row = Math.floor(pixel / camera.width);
          const z = depth[index];
          const inCamera = [((column - cx) / fx) * z, ((row - cy) / fy) * z, z];
          const expected = transform(EGO_TO_LOCAL, transform(camera.cameraToEgo, inCamera));
          const error = Math.hypot(got[0] - expected[0], got[1] - expected[1], got[2] - expected[2]);
          largestError = Math.max(largestError, error);
          expect(colors[index]).toBe((rgb[index] | 0xff000000) >>> 0);
        }
      }
      // Float32 through two rigid transforms at up to 63 m of depth and 100 m from the origin.
      expect(largestError).toBeLessThan(2e-3);
      expect(summary.pointCount).toBe(expectedCount);
      expect(summary.complete).toBe(true);
    } finally {
      stage.destroy();
    }
  });
});
