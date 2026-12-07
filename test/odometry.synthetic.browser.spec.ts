// OdometryStage on a synthetic street: ground, building faces, parked boxes and poles sampled
// afresh every sweep (so no point repeats, as with a real scanner) with 1 cm noise, seen from a
// car moving under a known rigid motion. The CPU oracle is the motion itself.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {Device} from '@luma.gl/core';
import {GPUResources} from '../src/gpu/resources';
import {POINT_CAPACITY} from '../src/perception/pipeline';
import {OdometryStage, type OdometrySettings, type OdometryStep} from '../src/stages/odometry';
import {
  composePoses,
  getRotationAngle,
  getStep,
  getTranslationNorm,
  identityPose,
  invertPose
} from '../src/stages/odometry-trajectory';
import {createTestDevice, readFloats, readWords} from './support/gpu';

type Pose = Float64Array;

function makePose(yaw: number, pitch: number, roll: number, translation: [number, number, number]): Pose {
  const [cy, sy, cp, sp, cr, sr] = [
    Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch), Math.cos(roll), Math.sin(roll)
  ];
  // R = Rz(yaw) Ry(pitch) Rx(roll)
  return Float64Array.of(
    cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, translation[0],
    sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, translation[1],
    -sp, cp * sr, cp * cr, translation[2]
  );
}

function apply(pose: ArrayLike<number>, point: readonly number[]): [number, number, number] {
  const [x, y, z] = point;
  return [
    pose[0] * x + pose[1] * y + pose[2] * z + pose[3],
    pose[4] * x + pose[5] * y + pose[6] * z + pose[7],
    pose[8] * x + pose[9] * y + pose[10] * z + pose[11]
  ];
}

/** Deterministic uniform [0, 1) and normal samples. */
function makeRandom(seed: number) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const normal = () => Math.sqrt(-2 * Math.log(uniform() + 1e-12)) * Math.cos(2 * Math.PI * uniform());
  return {uniform, normal};
}

type Box = {centre: [number, number, number]; size: [number, number, number]};

const GROUND_Z = -0.35;
const PARKED: Box[] = [
  {centre: [8, 6, GROUND_Z + 0.75], size: [4.5, 1.8, 1.5]},
  {centre: [16, -7, GROUND_Z + 0.75], size: [4.5, 1.8, 1.5]},
  {centre: [-10, 6.5, GROUND_Z + 1.2], size: [6, 2.2, 2.4]},
  {centre: [24, 4, GROUND_Z + 0.75], size: [4.5, 1.8, 1.5]}
];

/** Samples the static street, in world coordinates. */
function sampleStreet(random: ReturnType<typeof makeRandom>, count: number): number[][] {
  const points: number[][] = [];
  const surfaces: {area: number; sample: () => number[]}[] = [];
  const u = random.uniform;
  // Road and pavement out to 45 m.
  surfaces.push({area: 90 * 30, sample: () => [-45 + 90 * u(), -15 + 30 * u(), GROUND_Z]});
  // Building faces on both sides and one across the far end, with setbacks so x is constrained.
  surfaces.push({area: 40 * 8, sample: () => [-40 + 40 * u(), 12, GROUND_Z + 8 * u()]});
  surfaces.push({area: 40 * 8, sample: () => [0 + 40 * u(), 14, GROUND_Z + 8 * u()]});
  surfaces.push({area: 80 * 8, sample: () => [-40 + 80 * u(), -13, GROUND_Z + 8 * u()]});
  surfaces.push({area: 2 * 8, sample: () => [0, 12 + 2 * u(), GROUND_Z + 8 * u()]});
  surfaces.push({area: 27 * 8, sample: () => [32, -13 + 27 * u(), GROUND_Z + 8 * u()]});
  surfaces.push({area: 25 * 8, sample: () => [-34, -13 + 25 * u(), GROUND_Z + 8 * u()]});
  // Poles every 10 m.
  for (let x = -30; x <= 30; x += 10) {
    surfaces.push({
      area: 2 * Math.PI * 0.15 * 5,
      sample: () => {
        const angle = 2 * Math.PI * u();
        return [x + 0.15 * Math.cos(angle), 9 + 0.15 * Math.sin(angle), GROUND_Z + 5 * u()];
      }
    });
  }
  for (const box of PARKED) surfaces.push(...boxSurfaces(box, u));
  const total = surfaces.reduce((sum, surface) => sum + surface.area, 0);
  for (const surface of surfaces) {
    const share = Math.round((count * surface.area) / total);
    for (let index = 0; index < share; index++) points.push(surface.sample());
  }
  return points;
}

function boxSurfaces(box: Box, u: () => number): {area: number; sample: () => number[]}[] {
  const [cx, cy, cz] = box.centre;
  const [lx, ly, lz] = box.size;
  const at = (a: number, b: number, c: number) => [cx + a * lx / 2, cy + b * ly / 2, cz + c * lz / 2];
  const signed = () => 2 * u() - 1;
  return [
    {area: lx * lz, sample: () => at(signed(), 1, signed())},
    {area: lx * lz, sample: () => at(signed(), -1, signed())},
    {area: ly * lz, sample: () => at(1, signed(), signed())},
    {area: ly * lz, sample: () => at(-1, signed(), signed())},
    {area: lx * ly, sample: () => at(signed(), signed(), 1)}
  ];
}

/** Samples a box moving through the world, returning its surface points. */
function sampleMovingCar(random: ReturnType<typeof makeRandom>, centre: [number, number, number], count: number) {
  const surfaces = boxSurfaces({centre, size: [4.5, 1.8, 1.5]}, random.uniform);
  const total = surfaces.reduce((sum, surface) => sum + surface.area, 0);
  const points: number[][] = [];
  for (const surface of surfaces) {
    for (let index = 0; index < Math.round((count * surface.area) / total); index++) points.push(surface.sample());
  }
  return points;
}

/** Ego pose of sweep k under a constant motion: 1.0 m forward and 0.6° left per sweep. */
const STEP = makePose(0.6 * (Math.PI / 180), 0.15 * (Math.PI / 180), -0.1 * (Math.PI / 180), [1.0, 0.02, 0.01]);
function egoToWorld(sweep: number): Pose {
  let pose = makePose(0, 0, 0, [-12, 0, 0]);
  for (let index = 0; index < sweep; index++) pose = composePoses(STEP, pose);
  return pose;
}

/**
 * One sweep in the ego frame, sampled with its own random seed. `movingCar` adds a car overtaking
 * at 2.5 m per sweep. `poseSweep` places the ego vehicle; it defaults to the sweep itself.
 */
function makeSweep(sweep: number, movingCar: boolean, poseSweep = sweep): Float32Array {
  const random = makeRandom(1000 + sweep);
  const world = sampleStreet(random, 60000);
  if (movingCar) world.push(...sampleMovingCar(random, [-8 + 2.5 * sweep, -3, GROUND_Z + 0.75], 3000));
  const worldToEgo = invertPose(egoToWorld(poseSweep));
  const positions = new Float32Array(world.length * 3);
  for (const [index, point] of world.entries()) {
    const ego = apply(worldToEgo, point);
    for (let axis = 0; axis < 3; axis++) positions[3 * index + axis] = ego[axis] + 0.01 * random.normal();
  }
  return positions;
}

/** Translation and rotation error of an estimated step against the oracle step. */
function stepError(step: OdometryStep, sweep: number) {
  const truth = getStep(egoToWorld(sweep - 1), egoToWorld(sweep));
  const error = composePoses(step.currentToPrevious, invertPose(truth));
  return {translation: getTranslationNorm(error), rotationDegrees: (getRotationAngle(error) * 180) / Math.PI};
}

let device: Device;
let resources: GPUResources;
let inputs: {points: ReturnType<GPUResources['column']>; pointCount: ReturnType<GPUResources['column']>};

beforeAll(async () => {
  device = await createTestDevice();
  resources = new GPUResources(device);
  inputs = {
    points: resources.column('test-points', 'float32x3', POINT_CAPACITY),
    pointCount: resources.column('test-point-count', 'uint32', 1)
  };
});

afterAll(() => {
  resources?.destroy();
  device?.destroy();
});

function upload(positions: Float32Array): void {
  inputs.points.buffer.write(positions);
  inputs.pointCount.buffer.write(Uint32Array.of(positions.length / 3));
}

async function track(settings: Partial<OdometrySettings>, sweeps: number, movingCar = false) {
  const stage = new OdometryStage(device, inputs as never, settings);
  const steps: (OdometryStep | null)[] = [];
  try {
    for (let sweep = 0; sweep < sweeps; sweep++) {
      upload(makeSweep(sweep, movingCar));
      stage.run();
      steps.push(await stage.readStep());
    }
    let movingInliers = 0;
    let movingPoints = 0;
    if (movingCar) {
      // Which current-sweep source points lie on the moving car, and did ICP keep them?
      const source = await readFloats(stage.columns.source.buffer);
      const mask = await readWords(stage.columns.inlierMask.buffer);
      const worldToEgo = invertPose(egoToWorld(sweeps - 1));
      const centre = apply(worldToEgo, [-8 + 2.5 * (sweeps - 1), -3, GROUND_Z + 0.75]);
      for (let row = 0; row < mask.length; row++) {
        const offset = [0, 1, 2].map(axis => source[3 * row + axis] - centre[axis]);
        if (Math.abs(offset[0]) < 2.4 && Math.abs(offset[1]) < 1.0 && Math.abs(offset[2]) < 0.85) {
          movingPoints++;
          movingInliers += mask[row];
        }
      }
    }
    return {steps, movingInliers, movingPoints};
  } finally {
    stage.destroy();
  }
}

// Measured on Apple M-series WebGPU, headless Chromium, default settings (coarse + fine pass):
//   constant-velocity seed: translation error 0.3-2.0 mm, rotation below 0.005°, 3-4 fine iterations;
//   identity seed: the same errors, one more coarse iteration;
//   a car overtaking at 25 m/s: unchanged accuracy; 38 of its 136 downsampled points (28%) stay
//   inliers, the rest fall outside the Tukey scale.
// A single pass with the wide acquisition window was 20-56 mm off on this scene, so 5 mm separates
// the two-pass design from a regression to one pass.
const TRANSLATION_TOLERANCE = 0.005;
const ROTATION_TOLERANCE_DEGREES = 0.02;

/** Logs every step against the oracle, then checks each accepted step is within tolerance. */
function checkSteps(label: string, steps: readonly (OdometryStep | null)[]): void {
  const rows: string[] = [];
  for (const [sweep, step] of steps.entries()) {
    if (sweep === 0 || !step) continue;
    const error = stepError(step, sweep);
    rows.push(
      `  sweep ${sweep} seed ${step.seed} coarse ${step.coarseStatus} ${step.coarseIterations} ` +
        `fine ${step.status} ${step.iterations} ` +
        `source ${step.sourceCount} inliers ${step.inlierCount} residual ${step.residual.toFixed(4)} m ` +
        `error ${(error.translation * 1000).toFixed(2)} mm ${error.rotationDegrees.toFixed(4)}°`
    );
  }
  console.log(`${label}\n${rows.join('\n')}`);
  for (const [sweep, step] of steps.entries()) {
    if (sweep === 0) continue;
    expect(step).not.toBeNull();
    if (!step) continue;
    const error = stepError(step, sweep);
    expect(step.accepted).toBe(true);
    expect(step.droppedVoxels).toBe(0);
    expect(error.translation).toBeLessThan(TRANSLATION_TOLERANCE);
    expect(error.rotationDegrees).toBeLessThan(ROTATION_TOLERANCE_DEGREES);
  }
}

describe('OdometryStage (synthetic street)', () => {
  it('has no step for the first sweep after a reset', async () => {
    const {steps} = await track({}, 1);
    expect(steps[0]).toBeNull();
  });

  it('recovers a known motion with constant-velocity seeding', async () => {
    const {steps} = await track({seed: 'constant-velocity'}, 6);
    checkSteps('constant velocity', steps);
    // After the first step every registration starts from the previous one.
    expect(steps.slice(2).every(step => step?.seed === 'previous-step')).toBe(true);
  });

  it('recovers a known motion from an identity seed', async () => {
    const {steps} = await track({seed: 'identity'}, 4);
    checkSteps('identity seed', steps);
    expect(steps.slice(1).every(step => step?.seed === 'identity')).toBe(true);
  });

  it('keeps the static estimate when a car overtakes, rejecting most of its returns', async () => {
    const {steps, movingInliers, movingPoints} = await track({}, 5, true);
    console.log(`moving car: ${movingInliers} of ${movingPoints} downsampled car points kept as inliers`);
    checkSteps('overtaking car', steps);
    expect(movingPoints).toBeGreaterThan(20);
    expect(movingInliers / movingPoints).toBeLessThan(0.4);
  });

  it('chains to identity on a stationary car', async () => {
    const stage = new OdometryStage(device, inputs as never);
    try {
      for (let sweep = 0; sweep < 3; sweep++) {
        upload(makeSweep(sweep, false, 0));
        stage.run();
      }
      const step = await stage.readStep();
      expect(step?.accepted).toBe(true);
      const error = composePoses(step?.currentToPrevious ?? identityPose(), identityPose());
      expect(getTranslationNorm(error)).toBeLessThan(0.005);
    } finally {
      stage.destroy();
    }
  });
});
