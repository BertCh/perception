import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {getGPURasterSceneFlowParameterValues} from '@luma-contributors/analysis/raster-analysis';
import {GPUResources} from '../src/gpu/resources';
import {CAMERA_TABLE_STRIDE, WORK_LONG_SIDE, WORK_PIXELS, WORK_SHORT_SIDE} from '../src/perception/rig';
import {FLOW_VALID, GEOMETRIC_FLOW_VALID} from '../src/stages/flow';
import {composePoses, identityPose, invertPose, poseToColumnMajor} from '../src/stages/odometry-trajectory';
import {CAMERA_SCENE_FLOW_DEFAULTS, CameraSceneFlowStage} from '../src/stages/scene-flow-camera';
import {SceneFlowEgoMotion} from '../src/stages/scene-flow-ego-motion';
import {SceneFlowEvaluationStage} from '../src/stages/scene-flow-evaluation';
import {cameraClusterStatistics, fuseSceneFlow, FusedSceneFlowStage} from '../src/stages/scene-flow-fused';
import {LIDAR_SCENE_FLOW_DEFAULTS, LidarSceneFlowStage} from '../src/stages/scene-flow-lidar';
import {isDynamicSceneFlow, scoreSceneFlow, SCENE_FLOW_CLASSES, SCENE_FLOW_CLASS_CODE, type SceneFlowVector} from '../src/stages/scene-flow-metrics';
import {CameraSceneFlowProjectionStage} from '../src/stages/scene-flow-projection';
import {
  referenceBoxes, sceneFlowReferenceAt, SceneFlowReferenceStage, transformSceneFlowPoint
} from '../src/stages/scene-flow-reference';
import {collectGPUErrors, createTestDevice, readFloats, readWords} from './support/gpu';

const rig = [
  {index: 0, name: 'wide', width: WORK_LONG_SIDE, height: WORK_SHORT_SIDE},
  {index: 1, name: 'tall', width: WORK_SHORT_SIDE, height: WORK_LONG_SIDE}
];
const pixels = 2 * WORK_PIXELS;

function pose(x = 0, y = 0, z = 0, yaw = 0, pitch = 0, roll = 0): Float64Array {
  const [a, b, c] = [Math.cos(yaw), Math.cos(pitch), Math.cos(roll)];
  const [s, t, u] = [Math.sin(yaw), Math.sin(pitch), Math.sin(roll)];
  return Float64Array.of(a*b, a*t*u-s*c, a*t*c+s*u, x, s*b, s*t*u+a*c, s*t*c-a*u, y, -t, b*u, b*c, z);
}

function storePoses(poses: readonly Float64Array[]): Float32Array {
  return Float32Array.from(poses.flatMap(matrix => [...matrix]));
}

function expectVector(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (let axis = 0; axis < actual.length; axis++) {
    expect(Math.abs(actual[axis] - expected[axis])).toBeLessThanOrEqual(tolerance);
  }
}

function makeCameraInputs(resources: GPUResources, egoMotion: SceneFlowEgoMotion) {
  const column = resources.column.bind(resources);
  return {
    rig, egoMotion, depthPoses: 'none' as const, depthTiming: 'capture' as const,
    depth: {depth: column('depth', 'float32', pixels), validity: column('depth-validity', 'uint32', pixels)},
    opticalFlow: {flow: column('optical-flow', 'float32', 2 * pixels), validity: column('optical-validity', 'uint32', pixels)},
    cameraToRig: column('camera-to-rig', 'float32', 24),
    intrinsics: column('intrinsics', 'float32', 8, Float32Array.of(64, 64, 96, 86, 64, 64, 92, 90))
  };
}

let device: Awaited<ReturnType<typeof createTestDevice>>;
beforeAll(async () => { device = await createTestDevice(); });
afterAll(() => device?.destroy());

describe('scene flow GPU stages', () => {
  it('packs ego motion from absolute recorded poses and a GPU odometry matrix', async () => {
    const resources = new GPUResources(device);
    const transform = resources.column('odometry-transform', 'float32', 16);
    const before = pose(589143.175, 4480901.025, 312.5, 0.24, 0.03, -0.04);
    const expected = pose(0.52, 0.13, -0.02, -0.31, 0.14, 0.06);
    const now = composePoses(expected, before);
    const recorded = new SceneFlowEgoMotion(device);
    const odometry = new SceneFlowEgoMotion(device, {transform});
    try {
      expect(await collectGPUErrors(device, async () => {
        recorded.setRecorded(before, now);
        transform.buffer.write(Float32Array.from(poseToColumnMajor(expected)));
        odometry.run();
        expectVector(await readFloats(recorded.column.buffer), expected, 1e-7);
        expectVector(await readFloats(odometry.column.buffer), expected, 1e-7);
        recorded.reset();
        expectVector(await readFloats(recorded.column.buffer), identityPose(), 0);
      })).toEqual([]);
    } finally {
      recorded.destroy();
      odometry.destroy();
      resources.destroy();
    }
  });

  it('packs random per-camera calibrations like the toolkit CPU packer', async () => {
    const resources = new GPUResources(device);
    const transform = resources.column('odometry-transform', 'float32', 16);
    const odometry = new SceneFlowEgoMotion(device, {transform});
    const inputs = makeCameraInputs(resources, odometry);
    let stage: CameraSceneFlowStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        stage = new CameraSceneFlowStage(device, inputs);
        let state = 2749;
        const random = () => {
          state = (Math.imul(1664525, state) + 1013904223) >>> 0;
          return state / 2 ** 32 - 0.5;
        };
        const randomPose = () => pose(4*random(), 4*random(), 4*random(), random(), random(), random());
        let previous = [randomPose(), randomPose()];
        inputs.cameraToRig.buffer.write(storePoses(previous));
        stage.run();
        const {near, far, maximumDepthDifference} = CAMERA_SCENE_FLOW_DEFAULTS;
        const camera = (index: number, cameraToEgo: Float64Array) => ({
          intrinsics: [64, 0, index ? 92 : 96, 0, 64, index ? 90 : 86, 0, 0, 1],
          extrinsics: invertPose(cameraToEgo), near, far
        });
        for (let frame = 0; frame < 5; frame++) {
          const current = [randomPose(), randomPose()];
          const step = randomPose();
          inputs.cameraToRig.buffer.write(storePoses(current));
          transform.buffer.write(Float32Array.from(poseToColumnMajor(step)));
          const encoder = device.createCommandEncoder({id: 'test-odometry-and-camera-flow'});
          try {
            odometry.encode(encoder);
            stage.setCaptureTimes([0n, 0n], [100_000_000n, 100_000_000n], 0.1);
            stage.encode(encoder);
            device.submit(encoder.finish());
          } finally {
            encoder.destroy();
          }
          const actual = await stage.readParameters();
          for (const {index} of rig) {
            const previousInCurrent = composePoses(previous[index], invertPose(step));
            const expected = getGPURasterSceneFlowParameterValues({
              firstCamera: camera(index, current[index]), secondCamera: camera(index, previousInCurrent),
              maximumDepthDifference
            });
            expectVector(actual[index], expected, 1e-6);
          }
          previous = current;
        }
      })).toEqual([]);
    } finally {
      stage?.destroy();
      odometry.destroy();
      resources.destroy();
    }
  });

  it('lifts a static plane and normalises constant-speed box motion across unequal captures', async () => {
    const resources = new GPUResources(device);
    const egoMotion = new SceneFlowEgoMotion(device);
    const inputs = makeCameraInputs(resources, egoMotion);
    let stage: CameraSceneFlowStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        stage = new CameraSceneFlowStage(device, inputs);
        const currentDepth = new Float32Array(pixels).fill(8);
        const previousDepth = currentDepth.slice();
        const depthValidity = new Uint32Array(pixels).fill(1);
        const optical = new Float32Array(2 * pixels);
        const opticalValidity = new Uint32Array(pixels);
        const poses = [pose(), pose(0.25, -0.125, 0)];
        const step = pose(0.5);
        const objectMotion: SceneFlowVector = [0.25, -0.125, -0.5];
        const samples: {pixel: number; flow: SceneFlowVector; valid: number}[] = [];
        for (const view of rig) {
          const {index, width} = view;
          const base = index * WORK_PIXELS;
          const [cx, cy] = index ? [92, 90] : [96, 86];
          const intervalInSweeps = index ? 0.5 : 1.5;
          for (let y = cy - 12; y <= cy + 12; y++) {
            for (let x = cx - 12; x <= cx + 12; x++) previousDepth[base + y*width+x] = 4 - objectMotion[2] * intervalInSweeps;
          }
          for (const [dx, dy, moving, valid] of [[-3, 5, 1, 1], [6, -4, 1, 1], [30, 29, 0, 1], [35, 22, 0, 0]]) {
            const x = cx + dx;
            const y = cy + dy;
            const pixel = base + y*width + x;
            const depth = moving ? 4 : 8;
            const motion: SceneFlowVector = moving ? objectMotion : [0, 0, 0];
            const cameraPoint: SceneFlowVector = [dx * depth / 64, dy * depth / 64, depth];
            const point = transformSceneFlowPoint(poses[index], cameraPoint);
            const then: SceneFlowVector = [
              point[0] - motion[0] * intervalInSweeps,
              point[1] - motion[1] * intervalInSweeps,
              point[2] - motion[2] * intervalInSweeps
            ];
            const match = transformSceneFlowPoint(invertPose(poses[index]), transformSceneFlowPoint(step, then));
            currentDepth[pixel] = depth;
            optical[2*pixel] = cx + 64 * match[0] / match[2] - x;
            optical[2*pixel+1] = cy + 64 * match[1] / match[2] - y;
            opticalValidity[pixel] = GEOMETRIC_FLOW_VALID | (valid ? FLOW_VALID : 0);
            samples.push({pixel, flow: motion, valid});
          }
        }
        inputs.cameraToRig.buffer.write(storePoses(poses));
        inputs.depth.depth.buffer.write(previousDepth);
        inputs.depth.validity.buffer.write(depthValidity);
        stage.run();
        inputs.depth.depth.buffer.write(currentDepth);
        inputs.opticalFlow.flow.buffer.write(optical);
        inputs.opticalFlow.validity.buffer.write(opticalValidity);
        egoMotion.setRecorded(identityPose(), step);
        stage.setCaptureTimes([20_000_000n, 10_000_000n], [170_000_000n, 60_000_000n], 0.1);
        stage.run();
        const values = await readFloats(stage.columns.flow.buffer);
        const validity = await readWords(stage.columns.validity.buffer);
        for (const sample of samples) {
          expect(validity[sample.pixel]).toBe(sample.valid);
          if (sample.valid) expectVector(values.subarray(3*sample.pixel, 3*sample.pixel+3), sample.flow, 2e-5);
        }
        stage.setCaptureTimes([170_000_000n, 60_000_000n], [170_000_000n, 261_000_000n], 0.1);
        stage.run();
        expect((await readWords(stage.columns.validity.buffer)).some(Boolean)).toBe(false);
        stage.reset();
        // A coherent but wrong previous surface passes the tap-spread check. The viewing-ray
        // bound rejects it even when every previous tap agrees.
        inputs.depth.depth.buffer.write(new Float32Array(pixels).fill(11));
        stage.run();
        expect((await readWords(stage.columns.validity.buffer)).some(Boolean)).toBe(false);
        inputs.depth.depth.buffer.write(currentDepth);
        stage.setCaptureTimes([0n, 0n], [100_000_000n, 100_000_000n], 0.1);
        stage.run();
        expect((await readWords(stage.columns.validity.buffer)).some(Boolean)).toBe(false);
      })).toEqual([]);
    } finally {
      stage?.destroy();
      egoMotion.destroy();
      resources.destroy();
    }
  });

  it.each([
    {depthTiming: 'capture', sweepCaptureTolerance: 0.2, valid: [1, 1]},
    {depthTiming: 'sweep', sweepCaptureTolerance: undefined, valid: [0, 1]},
    {depthTiming: 'sweep', sweepCaptureTolerance: 0.5, valid: [1, 1]}
  ] as const)('preserves 0.6 m/s radial motion with $depthTiming depth and tolerance $sweepCaptureTolerance', async ({
    depthTiming, sweepCaptureTolerance, valid
  }) => {
    const resources = new GPUResources(device);
    const egoMotion = new SceneFlowEgoMotion(device);
    let stage: CameraSceneFlowStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const inputs = makeCameraInputs(resources, egoMotion);
        stage = new CameraSceneFlowStage(device, {...inputs, depthTiming},
          sweepCaptureTolerance === undefined ? {} : {sweepCaptureTolerance});
        const samples = [86 * rig[0].width + 96, WORK_PIXELS + 90 * rig[1].width + 92];
        const seconds = 0.1;
        const speed = 0.6;
        const captureSeconds = [0.15, 0.11];
        const previousDepth = new Float32Array(pixels);
        const currentDepth = new Float32Array(pixels);
        const validity = new Uint32Array(pixels);
        for (const [camera, pixel] of samples.entries()) {
          previousDepth[pixel] = 8;
          currentDepth[pixel] = 8 + speed * (depthTiming === 'capture' ? captureSeconds[camera] : seconds);
          validity[pixel] = 1;
        }
        inputs.cameraToRig.buffer.write(storePoses([identityPose(), identityPose()]));
        inputs.depth.depth.buffer.write(previousDepth);
        inputs.depth.validity.buffer.write(validity);
        inputs.opticalFlow.validity.buffer.write(validity); // At both principal points, image flow is zero.
        stage.run();
        inputs.depth.depth.buffer.write(currentDepth);
        stage.setCaptureTimes([0n, 0n], [150_000_000n, 110_000_000n], seconds);
        stage.run();
        const vectors = await readFloats(stage.columns.flow.buffer);
        const covered = await readWords(stage.columns.validity.buffer);
        for (const [camera, pixel] of samples.entries()) {
          expect(covered[pixel]).toBe(valid[camera]);
          const flow: SceneFlowVector = [vectors[3*pixel], vectors[3*pixel+1], vectors[3*pixel+2]];
          expectVector(flow, [0, 0, valid[camera] ? 0.06 : 0], 2e-6);
          expect(isDynamicSceneFlow(flow, seconds)).toBe(Boolean(valid[camera]));
        }
      })).toEqual([]);
    } finally {
      stage?.destroy();
      egoMotion.destroy();
      resources.destroy();
    }
  });

  it('projects returns to the first camera that sees the correct axial depth', async () => {
    const resources = new GPUResources(device);
    let stage: CameraSceneFlowProjectionStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const column = resources.column.bind(resources);
        const cameraTable = new Float32Array(2 * CAMERA_TABLE_STRIDE);
        for (const {index, width, height} of rig) {
          const row = index * CAMERA_TABLE_STRIDE;
          cameraTable.set(identityPose(), row);
          cameraTable.set([64, 64, 90, 80], row + 12);
          cameraTable.set([width, height], row + 26);
        }
        const first = 80 * rig[0].width + 90;
        const second = WORK_PIXELS + 80 * rig[1].width + 90;
        const depths = new Float32Array(pixels);
        const lidarValidity = new Uint32Array(pixels);
        const sceneFlow = new Float32Array(3 * pixels);
        const flowValidity = new Uint32Array(pixels);
        depths[first] = 4;
        depths[second] = 6;
        lidarValidity[first] = lidarValidity[second] = 1;
        sceneFlow.set([1, 0, 0], 3*first);
        sceneFlow.set([0, 2, 0], 3*second);
        flowValidity[first] = flowValidity[second] = 1;
        const inputs = {
          points: column('test-points', 'float32x3', 4, Float32Array.of(0, 0, 4.015, 0, 0, 6, 0, 0, 8, 0, 0, 4)),
          pointCount: column('point-count', 'uint32', 1, Uint32Array.of(3)),
          cameraTable: column('test-camera-table', 'float32', cameraTable.length, cameraTable),
          lidarDepth: column('test-lidar-depth', 'float32', pixels, depths),
          lidarValidity: column('test-lidar-validity', 'uint32', pixels, lidarValidity),
          camera: {
            flow: column('camera-flow', 'float32x3', pixels, sceneFlow),
            validity: column('camera-validity', 'uint32', pixels, flowValidity),
            depthPoses: 'none' as const, compensationPoses: 'recorded' as const
          }
        };
        stage = new CameraSceneFlowProjectionStage(device, inputs);
        stage.run();
        expect([...(await readWords(stage.columns.validity.buffer))]).toEqual([1, 1, 0, 0]);
        expectVector(await readFloats(stage.columns.flow.buffer), [1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], 0);
        depths[second] = 4;
        inputs.lidarDepth.buffer.write(depths);
        flowValidity[first] = 0;
        inputs.camera.validity.buffer.write(flowValidity);
        stage.run();
        expect((await readWords(stage.columns.validity.buffer))[0]).toBe(0);
      })).toEqual([]);
    } finally {
      stage?.destroy();
      resources.destroy();
    }
  });

  it('registers two moving LiDAR clusters with local ICP and keeps the other returns static', async () => {
    await testLidar(device);
  });

  it.each([1, 0.5])('rejects noisy static motion and accepts 0.1 m per sweep with a %s m loss radius', async maximumDistance => {
    const resources = new GPUResources(device);
    const egoMotion = new SceneFlowEgoMotion(device);
    let stage: LidarSceneFlowStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const local: SceneFlowVector[] = [
          [-0.8, -0.62, -0.26], [0.92, 0.6, 0.5], [0.18, 0.7, -0.5], [0.68, -0.62, 0.26],
          [-0.28, 0.45, 0.7], [-0.88, 0.36, -0.35], [0.18, -0.45, 0.7], [0.02, 0.02, -0.29],
          [0, 0, 1.9]
        ];
        const centres = [[10, -4, 0.4], [14, 5, 0.6]] as const;
        const column = resources.column.bind(resources);
        const rows = local.length * centres.length;
        const previousGround = new Uint32Array(rows);
        const current: SceneFlowVector[][] = [];
        const previous: SceneFlowVector[][] = [];
        for (const [detection, centre] of centres.entries()) {
          current.push(local.map(offset => transformSceneFlowPoint(pose(...centre), offset)));
          previous.push(current[detection].map(([x, y, z], row) => {
            const jitter = row % 2 ? -0.004 : 0.004;
            return [x - (detection ? 0.1 : 0.03), y + jitter, z - jitter];
          }));
          // Hold out one remote current return from the previous sweep, so both hypotheses
          // must pay the full correspondence cap on that row.
          previousGround[(detection + 1) * local.length - 1] = 1;
        }
        const points = column('significance-points', 'float32x3', rows, Float32Array.from(previous.flat(2)));
        const ground = column('significance-ground', 'uint32', rows, previousGround);
        const fine = {...LIDAR_SCENE_FLOW_DEFAULTS.fine, maximumDistance};
        stage = new LidarSceneFlowStage(device, {
          points,
          groundMask: ground,
          pointCount: column('significance-point-count', 'uint32', 1, Uint32Array.of(rows)),
          pointDetections: column('significance-detections', 'uint32', rows,
            Uint32Array.from({length: rows}, (_, row) => Math.floor(row / local.length))),
          boxCenters: column('significance-centres', 'float32x3', centres.length, Float32Array.from(centres.flat())),
          boxSizes: column('significance-sizes', 'float32x3', centres.length, Float32Array.of(2, 2, 4, 2, 2, 4)),
          egoMotion
        }, {slots: 2, sourceCapacity: 12, targetCapacity: 12, fine});
        stage.run();
        points.buffer.write(Float32Array.from(current.flat(2)));
        ground.buffer.write(new Uint32Array(rows));
        stage.run();
        const {clusters} = await stage.readSummary();
        expect(clusters.map(cluster => cluster.detection)).toEqual([0, 1]);
        const vectors = await readFloats(stage.columns.flow.buffer);
        const valid = await readWords(stage.columns.validity.buffer);
        expect(valid.every(value => value === 1)).toBe(true);
        const cap = fine.maximumDistance ** 2;
        const margin = LIDAR_SCENE_FLOW_DEFAULTS.minimumMotionLossGain;
        for (const [detection, cluster] of clusters.entries()) {
          const retained = previous[detection].slice(0, -1);
          const identityLoss = current[detection].reduce((sum, p) => sum + Math.min(cap, ...retained.map(q =>
            (q[0]-p[0]) ** 2 + (q[1]-p[1]) ** 2 + (q[2]-p[2]) ** 2)), 0) / local.length;
          expect(cluster.status).toBeLessThanOrEqual(1);
          expect(cluster.sourceCount).toBe(local.length);
          expect(cluster.targetCount).toBe(local.length - 1);
          expect(cluster.identityLoss).toBeCloseTo(identityLoss, 6);
          expect(cluster.fittedLoss).toBeCloseTo(cap / local.length + 0.000032 * (local.length - 1) / local.length, 4);
          const gain = cluster.identityLoss - cluster.fittedLoss;
          if (detection) {
            expect(gain).toBeGreaterThan(margin);
            expect(cluster.confidence).toBeGreaterThan(0);
          } else {
            expect(gain).toBeGreaterThan(0);
            expect(gain).toBeLessThan(margin);
            expect(cluster.confidence).toBe(0);
          }
          for (let row = 0; row < local.length; row++) {
            const base = 3 * (detection * local.length + row);
            expectVector(vectors.subarray(base, base + 3), detection ? [0.1, 0, 0] : [0, 0, 0],
              detection ? 0.012 : 0);
          }
        }
      })).toEqual([]);
    } finally {
      stage?.destroy();
      egoMotion.destroy();
      resources.destroy();
    }
  });

  it('applies the fused confidence rule on the GPU and matches its CPU oracle', async () => {
    const resources = new GPUResources(device);
    let stage: FusedSceneFlowStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const column = resources.column.bind(resources);
        const lidarValues: SceneFlowVector[] = [
          [0.4, 0, 0], [1.5, 0, 0], [1.5, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
          [1, 0, 0], [1, 0, 0], [1, 0, 0]
        ];
        const cameraValues: SceneFlowVector[] = [
          [0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0],
          [0.0625, 0.0625, 0], [0.0625, 0.0625, 0], [0.0625, 0.0625, 0]
        ];
        const strengths = [0.8, 0.8, 0.1, 0, 0, 0, 0.8, 0.8, 0.8];
        const count = lidarValues.length;
        const enough = cameraClusterStatistics(cameraValues.slice(0, 4), 4);
        const sparse = cameraClusterStatistics(cameraValues.slice(4, 6), 2);
        const ties = cameraClusterStatistics(cameraValues.slice(6), 3);
        // Each energy moment is exactly 0.5 before quantisation. Ties-to-even yields zero
        // scatter, so camera confidence is 1.0 and beats the disagreeing LiDAR confidence 0.8.
        expect(ties).toEqual({mean: [0.0625, 0.0625, 0], weight: 1});
        expect(fuseSceneFlow(lidarValues[6], strengths[6], cameraValues[6], ties)).toEqual([0.0625, 0.0625, 0]);
        const expected = lidarValues.flatMap((value, row) =>
          [...fuseSceneFlow(value, strengths[row], cameraValues[row], row < 4 ? enough : row < 6 ? sparse : ties)]);
        const lidar = {
          flow: column('lidar-flow', 'float32x3', count, Float32Array.from(lidarValues.flat())),
          validity: column('lidar-valid', 'uint32', count, new Uint32Array(count).fill(1)),
          confidence: column('lidar-confidence', 'float32', count, Float32Array.from(strengths)),
          depthPoses: 'none' as const, compensationPoses: 'odometry' as const
        };
        const camera = {
          flow: column('camera-flow', 'float32x3', count, Float32Array.from(cameraValues.flat())),
          validity: column('camera-valid', 'uint32', count, new Uint32Array(count).fill(1)),
          depthPoses: 'none' as const, compensationPoses: 'odometry' as const
        };
        stage = new FusedSceneFlowStage(device, {
          lidar, camera, pointDetections: column('detections', 'uint32', count, Uint32Array.of(0, 0, 0, 0, 1, 1, 2, 2, 2)),
          detectionCapacity: 3
        });
        stage.run();
        expect(stage.columns.compensationPoses).toBe('odometry');
        expectVector(await readFloats(stage.columns.flow.buffer), expected, 1e-6);
        const scatter: SceneFlowVector[] = [[0.5, 0, 0], [-1.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0]];
        camera.flow.buffer.write(Float32Array.from([...scatter, ...cameraValues.slice(4)].flat()));
        stage.run();
        const lowAgreement = cameraClusterStatistics(scatter, 4);
        const expectedScatter = lidarValues.flatMap((value, row) =>
          [...fuseSceneFlow(value, strengths[row], scatter[row] ?? cameraValues[row], row < 4 ? lowAgreement : row < 6 ? sparse : ties)]);
        expectVector(await readFloats(stage.columns.flow.buffer), expectedScatter, 1e-6);
      })).toEqual([]);
    } finally {
      stage?.destroy();
      resources.destroy();
    }
  });

  it('uses the same float32 camera confidence floor as the CPU oracle', async () => {
    const resources = new GPUResources(device);
    let stage: FusedSceneFlowStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const column = resources.column.bind(resources);
        const pointCount = 50;
        const still: SceneFlowVector = [0, 0, 0];
        const motion: SceneFlowVector = [0.5, 0, 0];
        const validity = new Uint32Array(pointCount).fill(1, 0, 3);
        const lidar = {
          flow: column('floor-lidar-flow', 'float32x3', pointCount),
          validity: column('floor-lidar-validity', 'uint32', pointCount, new Uint32Array(pointCount).fill(1)),
          confidence: column('floor-lidar-confidence', 'float32', pointCount),
          depthPoses: 'none' as const, compensationPoses: 'recorded' as const
        };
        const camera = {
          flow: column('floor-camera-flow', 'float32x3', pointCount,
            Float32Array.from(Array.from({length: pointCount}, () => motion).flat())),
          validity: column('floor-camera-validity', 'uint32', pointCount, validity),
          depthPoses: 'none' as const, compensationPoses: 'recorded' as const
        };
        stage = new FusedSceneFlowStage(device, {
          lidar, camera, pointDetections: column('floor-detections', 'uint32', pointCount),
          detectionCapacity: 1
        });

        // The packed coverage of 3 of 50 falls below the floor, independent of GPU division.
        const statistics = cameraClusterStatistics([motion, motion, motion], pointCount);
        expect(statistics.weight).toBe(0);
        expect(fuseSceneFlow(still, 0, motion, statistics)).toEqual(still);
        stage.run();
        expectVector(await readFloats(stage.columns.flow.buffer), new Float32Array(3 * pointCount), 0);

        // A fourth return clears the floor. Only camera-covered returns inherit the motion.
        validity[3] = 1;
        camera.validity.buffer.write(validity);
        const aboveFloor = cameraClusterStatistics([motion, motion, motion, motion], pointCount);
        expect(fuseSceneFlow(still, 0, motion, aboveFloor)).toEqual(motion);
        stage.run();
        const expected = Array.from(validity).flatMap(covered => covered ? motion : still);
        expectVector(await readFloats(stage.columns.flow.buffer), expected, 0);
      })).toEqual([]);
    } finally {
      stage?.destroy();
      resources.destroy();
    }
  });

  it.each([
    {label: 'packed axial cutoff', end: 10, start: 9.95, lateral: 0, nanoseconds: 100_000_000n,
      expected: [0.05, 0, 0], classCode: SCENE_FLOW_CLASS_CODE.foregroundStatic},
    {label: 'squared length above the cutoff', end: 10, start: 9.9375, lateral: -0.00002, nanoseconds: 125_000_000n,
      expected: [0.0625, 0.00002, 0], classCode: SCENE_FLOW_CLASS_CODE.foregroundDynamic},
    {label: 'displacement just above the cutoff at 40 m', end: 40, start: 39.949999, lateral: 0,
      nanoseconds: 100_000_000n, expected: [0.050001, 0, 0], classCode: SCENE_FLOW_CLASS_CODE.foregroundDynamic}
  ])('agrees with perfect prediction for $label', async ({end, start, lateral, nanoseconds, expected, classCode}) => {
    const resources = new GPUResources(device);
    let reference: SceneFlowReferenceStage | undefined;
    let evaluation: SceneFlowEvaluationStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const column = resources.column.bind(resources);
        const point: SceneFlowVector = [end, 0, 0];
        const box = (x: number, y: number) => ({
          trackId: 'near-cutoff', boxToEgo: pose(x, y), size: [1, 1, 1] as const
        });
        const previous = {
          timestampNanoseconds: 0n, egoToLocal: identityPose(), annotations: [box(start, lateral)]
        };
        const current = {
          timestampNanoseconds: nanoseconds, egoToLocal: identityPose(), annotations: [box(end, 0)]
        };
        reference = new SceneFlowReferenceStage(device, {
          points: column('cutoff-points', 'float32x3', 1, Float32Array.from(point)),
          pointCount: column('cutoff-count', 'uint32', 1, Uint32Array.of(1)),
          groundMask: column('cutoff-ground', 'uint32', 1)
        });
        reference.setFrames(previous, current);
        reference.run();
        const seconds = Number(nanoseconds) / 1e9;
        const oracle = sceneFlowReferenceAt(point, false, referenceBoxes(previous, current), seconds);
        expect(oracle.classCode).toBe(classCode);
        expect(oracle.flow).toEqual([...Float32Array.from(expected)]);
        expect((await readWords(reference.columns.classCodes.buffer))[0]).toBe(classCode);
        expect(await readFloats(reference.columns.flow.buffer)).toEqual(Float32Array.from(expected));

        evaluation = new SceneFlowEvaluationStage(device, {
          reference: reference.columns,
          prediction: {
            flow: reference.columns.flow,
            validity: column('perfect-flow-validity', 'uint32', 1, Uint32Array.of(1)),
            depthPoses: 'none', compensationPoses: 'recorded'
          }
        });
        evaluation.run();
        const cpu = scoreSceneFlow([classCode], oracle.flow, oracle.flow, [1], seconds);
        const summary = await evaluation.readSummary();
        expect(summary.totals).toEqual(cpu);
        expect(summary.epe3Way).toBe(0);
        expect(summary.totals[SCENE_FLOW_CLASSES[classCode - 1]].correct).toBe(1);
      })).toEqual([]);
    } finally {
      evaluation?.destroy();
      reference?.destroy();
      resources.destroy();
    }
  });

  it('matches CPU reference labels, EPE, coverage and accuracy on the same returns', async () => {
    const resources = new GPUResources(device);
    let reference: SceneFlowReferenceStage | undefined;
    let evaluation: SceneFlowEvaluationStage | undefined;
    try {
      expect(await collectGPUErrors(device, async () => {
        const column = resources.column.bind(resources);
        const box = (trackId: string, x: number) => ({trackId, boxToEgo: pose(x, 2), size: [1, 1, 1] as const});
        const previous = {
          timestampNanoseconds: 0n, egoToLocal: pose(),
          annotations: [box('moving', 11.75), box('parked', 8.5)]
        };
        const current = {
          timestampNanoseconds: 100_000_000n, egoToLocal: pose(0.5),
          annotations: [box('parked', 8), box('moving', 12), box('new', 17)]
        };
        const samples: SceneFlowVector[] = [
          [8, 2, 0], [12, 2, 0], [12, 2, 0.2], [8, 3, 0], [17, 2, 0], [8, 2, 0], [1, 0, 0], [50, 0, 0],
          [9, 3, 0]
        ];
        const ground = Uint32Array.of(0, 0, 0, 0, 0, 1, 0, 0, 0);
        const estimates = Float32Array.of(0.02, 0, 0, 0.8, 0, 0, 0, 0, 0, 0.13, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0.05, 0, 0);
        const valid = Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1, 1);
        reference = new SceneFlowReferenceStage(device, {
          points: column('points', 'float32x3', samples.length, Float32Array.from(samples.flat())),
          pointCount: column('point-count', 'uint32', 1, Uint32Array.of(samples.length)),
          groundMask: column('ground', 'uint32', samples.length, ground)
        });
        reference.setFrames(previous, current);
        reference.run();
        const boxes = referenceBoxes(previous, current);
        const oracle = samples.map((p, row) => sceneFlowReferenceAt(p, Boolean(ground[row]), boxes, 0.1));
        expect([...(await readWords(reference.columns.classCodes.buffer))]).toEqual(oracle.map(row => row.classCode));
        expectVector(await readFloats(reference.columns.flow.buffer), oracle.flatMap(row => [...row.flow]), 1e-6);
        evaluation = new SceneFlowEvaluationStage(device, {
          reference: reference.columns, prediction: {
            flow: column('estimate', 'float32x3', samples.length, estimates),
            validity: column('valid', 'uint32', samples.length, valid), depthPoses: 'none', compensationPoses: 'odometry'
          }
        });
        evaluation.run();
        const expected = scoreSceneFlow(oracle.map(row => row.classCode), oracle.flatMap(row => [...row.flow]), estimates, valid, 0.1);
        const scored = await evaluation.readSummary();
        expect(scored.compensationPoses).toBe('odometry');
        expect(expected.background.correct).toBe(1); // Only the packed 0.05 m estimate is static.
        expect(scored.totals.background.correct).toBe(1);
        for (const name of SCENE_FLOW_CLASSES) {
          expect(scored.totals[name].evaluated).toBe(expected[name].evaluated);
          expect(scored.totals[name].covered).toBe(expected[name].covered);
          expect(scored.totals[name].correct).toBe(expected[name].correct);
          expect(scored.totals[name].errorSum).toBeCloseTo(expected[name].errorSum, 6);
        }
      })).toEqual([]);
    } finally {
      evaluation?.destroy();
      reference?.destroy();
      resources.destroy();
    }
  });
});

async function testLidar(device: WebGPUDevice) {
  const resources = new GPUResources(device);
  const transform = resources.column('test-odometry', 'float32', 16);
  const motion = new SceneFlowEgoMotion(device, {transform});
  let stage: LidarSceneFlowStage | undefined;
  try {
    expect(await collectGPUErrors(device, async () => {
      const centres: SceneFlowVector[] = [[38, 0, 0], [13, 5, 0.6], [8, -4, 0.4]];
      const local: SceneFlowVector[] = [
        [-0.8, -0.62, -0.26], [0.92, 0.6, 0.5], [0.18, 0.7, -0.5], [0.68, -0.62, 0.26],
        [-0.28, 0.45, 0.7], [-0.88, 0.36, -0.35], [0.18, -0.45, 0.7], [0.02, 0.02, -0.29]
      ];
      const backwards = [pose(-0.4), pose(-0.23, 0.05, 0, -0.1), pose(0.12, -0.09, 0.02, 0.08)];
      const ego = pose(0.44, 0.15, 0.03, 0.03, -0.01, 0.02);
      const current: SceneFlowVector[] = [];
      const previous: SceneFlowVector[] = [];
      const expected: number[] = [];
      const labels: number[] = [];
      for (let detection = 0; detection < centres.length; detection++) {
        const centre = pose(...centres[detection]);
        for (const offset of local) {
          const p = transformSceneFlowPoint(centre, offset);
          const earlier = transformSceneFlowPoint(centre, transformSceneFlowPoint(backwards[detection], offset));
          current.push(p);
          previous.push(transformSceneFlowPoint(ego, earlier));
          expected.push(...p.map((value, axis) => detection ? value - earlier[axis] : 0));
          labels.push(detection);
        }
      }
      const staticAndGround: SceneFlowVector[] = [[17, -8, 4], [7.5, -4, 0.6]];
      current.push(...staticAndGround);
      previous.push(...staticAndGround.map(p => transformSceneFlowPoint(ego, p)));
      expected.push(0, 0, 0, 0, 0, 0);
      labels.push(0xffffffff, 2);
      const column = resources.column.bind(resources);
      const ground = new Uint32Array(current.length);
      ground[ground.length - 1] = 1;
      const positions = column('sweep', 'float32x3', current.length, Float32Array.from(previous.flat()));
      const recordedInputs = {
        frameTable: column('test-recorded-pose', 'float32', 12, Float32Array.from(identityPose())),
        boxVelocities: column('test-recorded-velocity', 'float32x3', 3,
          Float32Array.of(0, 0, 0, 2.05, -0.35, 0, NaN, NaN, NaN)),
        boxTrackIds: column('test-recorded-track-ids', 'uint32', 3, Uint32Array.of(2, 3, 4)),
        boxValidity: column('test-recorded-tracker-validity', 'uint32', 3, Uint32Array.of(2, 2, 1))
      };
      stage = new LidarSceneFlowStage(device, {
        ...recordedInputs,
        points: positions,
        pointCount: column('point-count', 'uint32', 1, Uint32Array.of(current.length)),
        groundMask: column('ground', 'uint32', ground.length, ground),
        pointDetections: column('detections', 'uint32', labels.length, Uint32Array.from(labels)),
        boxCenters: column('centres', 'float32x3', 3, Float32Array.from(centres.flat())),
        boxSizes: column('sizes', 'float32x3', 3, new Float32Array(9).fill(2.1)),
        egoMotion: motion
      }, {slots: 2, sourceCapacity: 9, targetCapacity: 12});
      stage.run();
      expect((await readWords(stage.columns.validity.buffer)).some(Boolean)).toBe(false);
      positions.buffer.write(Float32Array.from(current.flat()));
      transform.buffer.write(Float32Array.from(poseToColumnMajor(ego)));
      motion.run();
      stage.run();
      const summary = await stage.readSummary();
      expect(summary.clusters.map(c => c.detection)).toEqual([2, 1]);
      for (const cluster of summary.clusters) {
        expect(cluster.inliers).toBe(local.length);
        expect(cluster.targetCount).toBe(local.length);
        expect(cluster.confidence).toBeGreaterThan(0.9);
      }
      expectVector(await readFloats(stage.columns.flow.buffer), expected, 0.002);
      expect([...(await readWords(stage.columns.validity.buffer))]).toEqual(
        current.map((_, row) => Number(row !== current.length - 1))
      );
      const estimate = stage.columns;
      const snapshot = () => Promise.all([estimate.flow, estimate.validity, estimate.confidence].map(column =>
        readWords(column.buffer)));
      const baseline = await snapshot();
      expect(stage.columns.compensationPoses).toBe('odometry');

      stage.reset();
      recordedInputs.frameTable.buffer.write(Float32Array.from(pose(100, -120, 37, 1.8, 0.2)));
      recordedInputs.boxVelocities.buffer.write(Float32Array.of(80, -35, 70, -30, 5, 26, 15, 28, -6));
      recordedInputs.boxTrackIds.buffer.write(Uint32Array.of(17, 0xffffffff, 1));
      recordedInputs.boxValidity.buffer.write(Uint32Array.of(0, 0, 0));
      positions.buffer.write(Float32Array.from(previous.flat()));
      stage.run();
      expect((await readWords(stage.columns.validity.buffer)).some(Boolean)).toBe(false);
      positions.buffer.write(Float32Array.from(current.flat()));
      stage.run();
      expect(await snapshot()).toEqual(baseline);
    })).toEqual([]);
  } finally {
    stage?.destroy();
    motion.destroy();
    resources.destroy();
  }
}

it('samples overflowing source and target slots across tiles and clears rows after a smaller sweep', async () => {
  const resources = new GPUResources(device);
  const motion = new SceneFlowEgoMotion(device);
  let stage: LidarSceneFlowStage | undefined;
  try {
    expect(await collectGPUErrors(device, async () => {
      const column = resources.column.bind(resources);
      const size = 321;
      const sourceCapacity = 13;
      const targetCapacity = 19;
      const centre = [12, 4, 1];
      const rows = Array.from({length: size}, (_, row) => [
        (row % 31) / 32, (row % 17) / 32, row / 512
      ]);
      const points = column('tile-test-points', 'float32x3', size,
        Float32Array.from(rows.flatMap(p => p.map((axis, i) => axis + centre[i]))));
      const count = column('tile-test-count', 'uint32', 1, Uint32Array.of(size));
      const ground = Uint32Array.from(rows, (_, row) => Number(row % 13 === 12));
      const labels = Uint32Array.from(rows, (_, row) => row % 11 === 10 ? 0xffffffff : 0);
      stage = new LidarSceneFlowStage(device, {
        egoMotion: motion, points, pointCount: count,
        groundMask: column('tile-test-ground', 'uint32', size, ground),
        pointDetections: column('tile-test-detections', 'uint32', size, labels),
        boxCenters: column('tile-test-centres', 'float32x3', 1, Float32Array.from(centre)),
        boxSizes: column('tile-test-sizes', 'float32x3', 1, Float32Array.of(2, 2, 2))
      }, {slots: 1, sourceCapacity, targetCapacity, coarse: {iterations: 2, maximumDistance: 2.1, robustScale: 1.8}});
      const expected = (end: number, keep: number, source: boolean) => {
        const candidates = rows.slice(0, end).filter((_, row) => !ground[row] && (!source || labels[row] === 0));
        const length = Math.min(keep, candidates.length);
        const selected = Array.from({length}, (_, row) => candidates[Math.ceil((row+1) * candidates.length / length) - 1]);
        return [...selected.flat(), ...Array.from({length: (keep - length) * 3}, () => 100000)];
      };

      stage.run();
      stage.run();
      let samples = await stage.readGathered(0);
      expectVector(samples.source, expected(size, sourceCapacity, true), 0);
      expectVector(samples.target, expected(size, targetCapacity, false), 0);

      count.buffer.write(Uint32Array.of(5));
      stage.run();
      samples = await stage.readGathered(0);
      expectVector(samples.source, expected(5, sourceCapacity, true), 0);
      expectVector(samples.target, expected(size, targetCapacity, false), 0);
      stage.run();
      samples = await stage.readGathered(0);
      expectVector(samples.source, expected(5, sourceCapacity, true), 0);
      expectVector(samples.target, expected(5, targetCapacity, false), 0);
      const validity = await readWords(stage.columns.validity.buffer);
      expect(validity.reduce((sum, valid) => sum + valid, 0)).toBe(5);
    })).toEqual([]);
  } finally {
    stage?.destroy();
    motion.destroy();
    resources.destroy();
  }
});
