// FlowStage on an analytically rendered street: textured ground and building faces ray-cast on the
// CPU for a forward camera (portrait grid, like ring_front_center) and a left-looking side camera
// (landscape grid), before and after a known ego motion. The CPU oracle is the exact backward
// flow: ray-cast each current pixel, then project the hit point into the previous camera.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {Device} from '@luma.gl/core';
import {getRaftSmallWeightLayout} from '@luma-contributors/analysis/raster-analysis';
import {GPUResources} from '../src/gpu/resources';
import {WORK_PIXELS} from '../src/perception/rig';
import {
  FLOW_VALID,
  FlowStage,
  GEOMETRIC_FLOW_VALID,
  type FlowCamera,
  type FlowFields,
  type FlowInputs,
  type FlowSettings
} from '../src/stages/flow';
import {composePoses, invertPose} from '../src/stages/odometry-trajectory';
import {createTestDevice} from './support/gpu';

type Vector = [number, number, number];

type SyntheticCamera = FlowCamera & {
  intrinsics: [number, number, number, number];
  /** Camera to ego, row-major 3 × 4. */
  cameraToEgo: Float64Array;
};

const FOCAL = 200;
const CAMERAS: SyntheticCamera[] = [
  {
    index: 0,
    name: 'front',
    width: 192,
    height: 256,
    intrinsics: [FOCAL, FOCAL, 95.5, 127.5],
    // Camera z along ego x, camera x along ego -y, camera y along ego -z.
    cameraToEgo: Float64Array.of(0, 0, 1, 1.6, -1, 0, 0, 0, 0, -1, 0, 1.4)
  },
  {
    index: 1,
    name: 'side-left',
    width: 256,
    height: 192,
    intrinsics: [FOCAL, FOCAL, 127.5, 95.5],
    // Camera z along ego y, camera x along ego x, camera y along ego -z.
    cameraToEgo: Float64Array.of(1, 0, 0, 1.0, 0, 0, 1, 0.9, 0, -1, 0, 1.4)
  }
];

/** World planes: point on plane, normal. The ego starts at the origin, 0.35 m above the road. */
const PLANES: {point: Vector; normal: Vector}[] = [
  {point: [0, 0, -0.35], normal: [0, 0, 1]},
  {point: [0, 7, 0], normal: [0, -1, 0]},
  {point: [0, -9, 0], normal: [0, 1, 0]},
  {point: [45, 0, 0], normal: [-1, 0, 0]}
];

/** Band-limited texture: a few sinusoids over world position with 1.5-6 m wavelengths. */
const WAVES: {direction: Vector; frequency: number; phase: number}[] = [
  {direction: [0.8, 0.6, 0], frequency: 1.1, phase: 0.3},
  {direction: [0.1, 0.5, 0.86], frequency: 2.3, phase: 1.1},
  {direction: [0.7, -0.2, 0.68], frequency: 3.4, phase: 2.0},
  {direction: [-0.4, 0.9, 0.2], frequency: 4.1, phase: 0.7},
  {direction: [0.5, 0.1, -0.86], frequency: 1.7, phase: 2.6}
];

function texture(point: Vector): number {
  let value = 0.5;
  for (const wave of WAVES) {
    const phase =
      wave.frequency * (wave.direction[0] * point[0] + wave.direction[1] * point[1] + wave.direction[2] * point[2]);
    value += 0.08 * Math.sin(phase + wave.phase);
  }
  return Math.min(1, Math.max(0, value));
}

function apply(pose: ArrayLike<number>, point: Vector): Vector {
  return [
    pose[0] * point[0] + pose[1] * point[1] + pose[2] * point[2] + pose[3],
    pose[4] * point[0] + pose[5] * point[1] + pose[6] * point[2] + pose[7],
    pose[8] * point[0] + pose[9] * point[1] + pose[10] * point[2] + pose[11]
  ];
}

/** Nearest plane hit along a world ray, or null. */
function castRay(origin: Vector, direction: Vector): Vector | null {
  let best = Infinity;
  for (const plane of PLANES) {
    const denominator =
      plane.normal[0] * direction[0] + plane.normal[1] * direction[1] + plane.normal[2] * direction[2];
    if (Math.abs(denominator) < 1e-9) continue;
    const distance =
      (plane.normal[0] * (plane.point[0] - origin[0]) +
        plane.normal[1] * (plane.point[1] - origin[1]) +
        plane.normal[2] * (plane.point[2] - origin[2])) /
      denominator;
    if (distance > 0.1 && distance < best) best = distance;
  }
  if (!Number.isFinite(best) || best > 200) return null;
  return [origin[0] + best * direction[0], origin[1] + best * direction[1], origin[2] + best * direction[2]];
}

type Rendering = {luminance: Float32Array; depth: Float32Array; points: (Vector | null)[]};

/** Renders every camera for an ego pose. Luminance is a 3 × 3 box-filtered supersample. */
function render(egoToWorld: Float64Array): Rendering {
  const luminance = new Float32Array(CAMERAS.length * WORK_PIXELS);
  const depth = new Float32Array(CAMERAS.length * WORK_PIXELS);
  const points: (Vector | null)[] = new Array(CAMERAS.length * WORK_PIXELS).fill(null);
  for (const camera of CAMERAS) {
    const cameraToWorld = composePoses(camera.cameraToEgo, egoToWorld);
    const origin: Vector = [cameraToWorld[3], cameraToWorld[7], cameraToWorld[11]];
    const [fx, fy, cx, cy] = camera.intrinsics;
    const rayAt = (u: number, v: number): Vector => {
      const ray: Vector = [(u - cx) / fx, (v - cy) / fy, 1];
      return [
        cameraToWorld[0] * ray[0] + cameraToWorld[1] * ray[1] + cameraToWorld[2] * ray[2],
        cameraToWorld[4] * ray[0] + cameraToWorld[5] * ray[1] + cameraToWorld[6] * ray[2],
        cameraToWorld[8] * ray[0] + cameraToWorld[9] * ray[1] + cameraToWorld[10] * ray[2]
      ];
    };
    const worldToCamera = invertPose(cameraToWorld);
    for (let row = 0; row < camera.height; row++) {
      for (let column = 0; column < camera.width; column++) {
        const index = camera.index * WORK_PIXELS + row * camera.width + column;
        let sum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const hit = castRay(origin, rayAt(column + dx / 3, row + dy / 3));
            sum += hit ? texture(hit) : 0.5;
          }
        }
        luminance[index] = sum / 9;
        const hit = castRay(origin, rayAt(column, row));
        points[index] = hit;
        depth[index] = hit ? apply(worldToCamera, hit)[2] : 0;
      }
    }
  }
  return {luminance, depth, points};
}

/** Exact backward flow at every current pixel: where its surface point projects in the previous frame. */
function analyticFlow(current: Rendering, previousEgoToWorld: Float64Array): Float32Array {
  const flow = new Float32Array(2 * CAMERAS.length * WORK_PIXELS).fill(NaN);
  for (const camera of CAMERAS) {
    const worldToPreviousCamera = invertPose(composePoses(camera.cameraToEgo, previousEgoToWorld));
    const [fx, fy, cx, cy] = camera.intrinsics;
    for (let local = 0; local < WORK_PIXELS; local++) {
      const index = camera.index * WORK_PIXELS + local;
      const point = current.points[index];
      if (!point) continue;
      const previous = apply(worldToPreviousCamera, point);
      if (previous[2] < 0.5) continue;
      flow[2 * index] = fx * (previous[0] / previous[2]) + cx - (local % camera.width);
      flow[2 * index + 1] = fy * (previous[1] / previous[2]) + cy - Math.floor(local / camera.width);
    }
  }
  return flow;
}

function egoPose(forward: number, yawDegrees: number): Float64Array {
  const yaw = (yawDegrees * Math.PI) / 180;
  return Float64Array.of(Math.cos(yaw), -Math.sin(yaw), 0, forward, Math.sin(yaw), Math.cos(yaw), 0, 0, 0, 0, 1, 0);
}

let device: Device;
let resources: GPUResources;
let inputs: FlowInputs;

beforeAll(async () => {
  device = await createTestDevice();
  resources = new GPUResources(device);
  const pixels = CAMERAS.length * WORK_PIXELS;
  inputs = {
    luminance: resources.column('test-luminance', 'float32', pixels),
    lidarDepth: resources.column('test-depth', 'float32', pixels),
    lidarValidity: resources.column('test-depth-validity', 'uint32', pixels),
    intrinsics: resources.column(
      'test-intrinsics',
      'float32',
      4 * CAMERAS.length,
      Float32Array.from(CAMERAS.flatMap(camera => camera.intrinsics))
    ),
    cameraToRig: resources.column(
      'test-camera-to-rig',
      'float32',
      12 * CAMERAS.length,
      Float32Array.from(CAMERAS.flatMap(camera => Array.from(camera.cameraToEgo)))
    ),
    frameTable: resources.column('test-ego-to-local', 'float32', 12)
  };
});

afterAll(() => {
  resources?.destroy();
  device?.destroy();
});

function upload(rendering: Rendering, egoToWorld: Float64Array): void {
  inputs.luminance.buffer.write(rendering.luminance);
  inputs.lidarDepth.buffer.write(rendering.depth);
  inputs.lidarValidity.buffer.write(Uint32Array.from(rendering.depth, value => (value > 0 ? 1 : 0)));
  inputs.frameTable.buffer.write(Float32Array.from(egoToWorld));
}

type PairResult = {fields: FlowFields; analytic: Float32Array; firstFrameValidity: Uint32Array};

async function runPair(previousPose: Float64Array, currentPose: Float64Array, settings: Partial<FlowSettings> = {}): Promise<PairResult> {
  const stage = new FlowStage(device, inputs, CAMERAS, settings);
  try {
    const previous = render(previousPose);
    const current = render(currentPose);
    upload(previous, previousPose);
    stage.run();
    const firstFrameValidity = (await stage.readFields()).validity;
    upload(current, currentPose);
    stage.run();
    return {fields: await stage.readFields(), analytic: analyticFlow(current, previousPose), firstFrameValidity};
  } finally {
    stage.destroy();
  }
}

type CameraErrors = {geometricMaximum: number; geometricCount: number; flowErrors: number[]; flowCount: number};

function compare(result: PairResult): CameraErrors[] {
  return CAMERAS.map(camera => {
    const errors: CameraErrors = {geometricMaximum: 0, geometricCount: 0, flowErrors: [], flowCount: 0};
    for (let local = 0; local < WORK_PIXELS; local++) {
      const index = camera.index * WORK_PIXELS + local;
      const truth = [result.analytic[2 * index], result.analytic[2 * index + 1]];
      const bits = result.fields.validity[index];
      if (!Number.isFinite(truth[0])) continue;
      if (bits & GEOMETRIC_FLOW_VALID) {
        errors.geometricCount++;
        const error = Math.hypot(
          result.fields.geometricFlow[2 * index] - truth[0],
          result.fields.geometricFlow[2 * index + 1] - truth[1]
        );
        errors.geometricMaximum = Math.max(errors.geometricMaximum, error);
      }
      // Measured flow is only checked where the analytic flow stays in the previous image.
      if ((bits & FLOW_VALID) && (bits & GEOMETRIC_FLOW_VALID)) {
        errors.flowCount++;
        errors.flowErrors.push(
          Math.hypot(result.fields.flow[2 * index] - truth[0], result.fields.flow[2 * index + 1] - truth[1])
        );
      }
    }
    errors.flowErrors.sort((first, second) => first - second);
    return errors;
  });
}

const quantile = (sorted: number[], fraction: number) => sorted[Math.floor(fraction * (sorted.length - 1))];

// Measured on Apple M-series WebGPU, headless Chromium, default Lucas-Kanade settings:
//   geometric flow against the analytic oracle: max error below 0.0001 px;
//   measured flow, 0.5 m forward and 1° yaw: front median 0.107 px, p90 0.66 px (36,312 px kept);
//     side median 0.086 px, p90 0.76 px (35,030 px kept). Without the forward-backward check the
//     side camera kept 7,756 px at median 0.90 px, p90 42 px.
//   saturation (logged by the next test): front median error 0.1 px under 5 px of motion, about
//     0.5 px at 5-10 px, 1-1.6 px at 10-20 px, 2.5-3.7 px at 20-40 px.
const GEOMETRIC_TOLERANCE = 0.01;
const MEDIAN_FLOW_TOLERANCE = 0.2;
const P90_FLOW_TOLERANCE = 1;

describe('FlowStage (analytic street)', () => {
  it('publishes nothing for the first frame after a reset', async () => {
    const {firstFrameValidity} = await runPair(egoPose(0, 0), egoPose(0.5, 1));
    expect(firstFrameValidity.every(bits => bits === 0)).toBe(true);
  });

  it('matches the analytic flow for 0.5 m forward and 1° of yaw', async () => {
    const result = await runPair(egoPose(0, 0), egoPose(0.5, 1));
    const errors = compare(result);
    for (const [index, camera] of CAMERAS.entries()) {
      const error = errors[index];
      console.log(
        `${camera.name}: geometric max error ${error.geometricMaximum.toFixed(4)} px over ${error.geometricCount}; ` +
          `measured ${error.flowCount} px, median ${quantile(error.flowErrors, 0.5).toFixed(3)} px, ` +
          `p90 ${quantile(error.flowErrors, 0.9).toFixed(3)} px`
      );
    }
    for (const error of errors) {
      expect(error.geometricCount).toBeGreaterThan(0.5 * WORK_PIXELS);
      expect(error.geometricMaximum).toBeLessThan(GEOMETRIC_TOLERANCE);
      expect(error.flowCount).toBeGreaterThan(0.5 * WORK_PIXELS);
      expect(quantile(error.flowErrors, 0.5)).toBeLessThan(MEDIAN_FLOW_TOLERANCE);
      expect(quantile(error.flowErrors, 0.9)).toBeLessThan(P90_FLOW_TOLERANCE);
    }
  });

  it('records where Lucas-Kanade saturates as the step grows', async () => {
    for (const forward of [0.25, 0.5, 1, 1.5]) {
      const result = await runPair(egoPose(0, 0), egoPose(forward, 0));
      const errors = compare(result);
      const rows = CAMERAS.map((camera, index) => {
        // Bin end-point error by the analytic flow magnitude.
        const bins = [5, 10, 20, 40, Infinity].map(() => [] as number[]);
        for (let local = 0; local < WORK_PIXELS; local++) {
          const pixel = camera.index * WORK_PIXELS + local;
          const bits = result.fields.validity[pixel];
          if ((bits & 3) !== 3) continue;
          const truth = [result.analytic[2 * pixel], result.analytic[2 * pixel + 1]];
          const magnitude = Math.hypot(truth[0], truth[1]);
          const error = Math.hypot(result.fields.flow[2 * pixel] - truth[0], result.fields.flow[2 * pixel + 1] - truth[1]);
          bins[[5, 10, 20, 40, Infinity].findIndex(edge => magnitude < edge)].push(error);
        }
        const binText = bins
          .map((bin, binIndex) => {
            bin.sort((first, second) => first - second);
            return `<${[5, 10, 20, 40, Infinity][binIndex]}px: ${bin.length ? quantile(bin, 0.5).toFixed(2) : '-'} (${bin.length})`;
          })
          .join(', ');
        return `  ${camera.name}: median ${quantile(errors[index].flowErrors, 0.5).toFixed(3)} px; by |flow| ${binText}`;
      });
      console.log(`${forward} m forward\n${rows.join('\n')}`);
    }
  });

  it('wires the RAFT estimator (zero weights: zero flow, residual equals geometric flow)', async () => {
    const layout = getRaftSmallWeightLayout();
    const result = await runPair(egoPose(0, 0), egoPose(0.5, 0), {
      estimator: 'raft',
      raftWeights: new Float32Array(layout.elementCount),
      raftIterations: 2
    });
    let checked = 0;
    for (let index = 0; index < CAMERAS.length * WORK_PIXELS; index++) {
      const bits = result.fields.validity[index];
      if ((bits & 3) !== 3) continue;
      checked++;
      expect(result.fields.flow[2 * index]).toBe(0);
      expect(result.fields.flow[2 * index + 1]).toBe(0);
      const geometric = Math.hypot(result.fields.geometricFlow[2 * index], result.fields.geometricFlow[2 * index + 1]);
      expect(result.fields.residual[index]).toBeCloseTo(geometric, 4);
    }
    expect(checked).toBeGreaterThan(WORK_PIXELS);
  });
});
