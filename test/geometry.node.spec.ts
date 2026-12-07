// CPU checks of the geometry everything else rests on: rig intrinsics, half-float widening, pose
// composition, the motion-compensated camera pose and the motion-stereo frame history. Oracles
// here are written independently of the code under test (4 × 4 matrices, float32 bit layouts).

import {describe, expect, it} from 'vitest';
import {composePoseRecords, invertPoseRecord} from '@luma-contributors/analysis/analysis-core';
import {widenHalfFloats} from '../src/argoverse/half-float';
import {ArgoverseLog, type CameraCalibration, type Pose} from '../src/argoverse/log';
import {
  CameraDepthHistory,
  DEFAULT_CAMERA_DEPTH_SETTINGS,
  EXTRINSIC_WORDS,
  getCameraToLocal,
  getSweepExtrinsics,
  getSweepIntrinsics,
  validateCameraDepthSettings
} from '../src/perception/camera-depth';
import {DECODE_FACTOR, makeRig, WORK_LONG_SIDE, WORK_PIXELS} from '../src/perception/rig';

type Matrix = number[][];

function toMatrix(pose: ArrayLike<number>): Matrix {
  return [
    [pose[0], pose[1], pose[2], pose[3]],
    [pose[4], pose[5], pose[6], pose[7]],
    [pose[8], pose[9], pose[10], pose[11]],
    [0, 0, 0, 1]
  ];
}

function multiply(a: Matrix, b: Matrix): Matrix {
  return a.map(row => b[0].map((_, column) => row.reduce((sum, value, k) => sum + value * b[k][column], 0)));
}

function apply(pose: ArrayLike<number>, point: readonly number[]): number[] {
  const matrix = toMatrix(pose);
  return [0, 1, 2].map(row => matrix[row][0] * point[0] + matrix[row][1] * point[1] + matrix[row][2] * point[2] + matrix[row][3]);
}

/** Rotation about a unit axis by an angle, then a translation, as a row-major 3 × 4 record. */
function makePose(axis: readonly number[], angle: number, translation: readonly number[]): Pose {
  const [x, y, z] = axis;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return Float64Array.of(
    t * x * x + c, t * x * y - s * z, t * x * z + s * y, translation[0],
    t * x * y + s * z, t * y * y + c, t * y * z - s * x, translation[1],
    t * x * z - s * y, t * y * z + s * x, t * z * z + c, translation[2]
  );
}

function expectPoseClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-9) {
  for (let index = 0; index < 12; index++) {
    expect(Math.abs(actual[index] - expected[index])).toBeLessThan(tolerance);
  }
}

const NORMALISED = 1 / Math.sqrt(3);

function makeCalibration(name: string, width: number, height: number): CameraCalibration {
  return {
    name,
    width,
    height,
    focalLengthX: 1686.3,
    focalLengthY: 1686.9,
    principalPointX: width / 2 - 3.7,
    principalPointY: height / 2 + 5.2,
    radialDistortion: [0, 0, 0],
    cameraToEgo: makePose([0, 0, 1], 0, [0, 0, 0])
  };
}

describe('rig working intrinsics', () => {
  const calibrations = new Map<string, CameraCalibration>([
    ['ring_front_center', makeCalibration('ring_front_center', 1550, 2048)]
  ]);
  const log = {
    getCalibration: (name: string) =>
      calibrations.get(name) ?? makeCalibration(name, 2048, 1550)
  } as unknown as ArgoverseLog;
  const rig = makeRig(log);

  it('gives every camera the same pixel count, with the portrait camera swapped', () => {
    expect(rig).toHaveLength(7);
    for (const camera of rig) {
      expect(camera.width * camera.height).toBe(WORK_PIXELS);
      expect(camera.decodeWidth).toBe(camera.width * DECODE_FACTOR);
    }
    expect([rig[0].width, rig[0].height]).toEqual([192, 256]);
    expect([rig[1].width, rig[1].height]).toEqual([256, 192]);
  });

  it('projects a point to the same place as full-resolution projection, scaled and cropped', () => {
    for (const camera of rig) {
      const {calibration} = camera;
      const scale = WORK_LONG_SIDE / Math.max(calibration.width, calibration.height);
      // The working image covers the scaled sensor with its short side cropped symmetrically.
      const cropX = (calibration.width * scale - camera.width) / 2;
      const cropY = (calibration.height * scale - camera.height) / 2;
      for (const point of [[0.3, -0.2, 5], [-1.1, 0.7, 9], [0, 0, 20]]) {
        // Full-resolution pixel centre u covers [u - 0.5, u + 0.5): its edge coordinate is u + 0.5.
        const sensorX = (calibration.focalLengthX * point[0]) / point[2] + calibration.principalPointX;
        const sensorY = (calibration.focalLengthY * point[1]) / point[2] + calibration.principalPointY;
        const expectedX = (sensorX + 0.5) * scale - cropX - 0.5;
        const expectedY = (sensorY + 0.5) * scale - cropY - 0.5;
        const [fx, fy, cx, cy] = camera.intrinsics;
        expect((fx * point[0]) / point[2] + cx).toBeCloseTo(expectedX, 9);
        expect((fy * point[1]) / point[2] + cy).toBeCloseTo(expectedY, 9);
      }
    }
  });

  it('packs row-major 3 × 3 pinhole matrices for every sweep view', () => {
    const camera = rig[3];
    const [fx, fy, cx, cy] = camera.intrinsics;
    const values = getSweepIntrinsics(camera, 3);
    expect(values).toHaveLength(27);
    expect(Array.from(values.subarray(18))).toEqual(
      Array.from(Float32Array.of(fx, 0, cx, 0, fy, cy, 0, 0, 1))
    );
  });
});

describe('half-float widening', () => {
  // Independent oracle: rebuild the binary32 bit pattern from the binary16 fields.
  function oracle(word: number): number {
    const sign = (word & 0x8000) << 16;
    let exponent = (word >> 10) & 0x1f;
    let fraction = word & 0x3ff;
    let bits: number;
    if (exponent === 31) bits = sign | 0x7f800000 | (fraction << 13);
    else if (exponent === 0 && fraction === 0) bits = sign;
    else {
      if (exponent === 0) {
        // Subnormal: normalise the fraction.
        exponent = 1;
        while (!(fraction & 0x400)) {
          fraction <<= 1;
          exponent--;
        }
        fraction &= 0x3ff;
      }
      bits = sign | ((exponent - 15 + 127) << 23) | (fraction << 13);
    }
    return new Float32Array(Uint32Array.of(bits >>> 0).buffer)[0];
  }

  it('matches the bit-level conversion for every one of the 65,536 words', () => {
    const words = new Uint16Array(65536).map((_, index) => index);
    const widened = new Float32Array(65536);
    widenHalfFloats(words, widened, 0, 1);
    for (let word = 0; word < 65536; word++) {
      const expected = oracle(word);
      if (Number.isNaN(expected)) expect(widened[word]).toBeNaN();
      else expect(Object.is(widened[word], expected) || widened[word] === expected).toBe(true);
    }
  });

  it('writes interleaved coordinates at the requested offset and stride', () => {
    // 1.0, -2.0, 65504 (largest finite), 2^-24 (smallest subnormal).
    const words = Uint16Array.of(0x3c00, 0xc000, 0x7bff, 0x0001);
    const target = new Float32Array(12).fill(7);
    widenHalfFloats(words, target, 1, 3);
    expect(Array.from(target)).toEqual([7, 1, 7, 7, -2, 7, 7, 65504, 7, 7, 2 ** -24, 7]);
  });
});

describe('pose composition', () => {
  const first = makePose([NORMALISED, NORMALISED, NORMALISED], 0.7, [1.5, -2, 0.25]);
  const second = makePose([0, 0, 1], -1.2, [100, 40, -3]);

  it('applies the first pose and then the second', () => {
    const expected = multiply(toMatrix(second), toMatrix(first));
    expectPoseClose(composePoseRecords(first, second), expected.slice(0, 3).flat());
  });

  it('inverts a pose', () => {
    expectPoseClose(composePoseRecords(first, invertPoseRecord(first)), makePose([0, 0, 1], 0, [0, 0, 0]));
  });

  it('places a camera at capture time in the ego frame at another time through the city frame', () => {
    // A stub with the log's private tables: ego poses at two times and one camera's extrinsics.
    const cameraToEgo = makePose([0, 0, 1], Math.PI / 2, [1.2, 0.4, 1.6]);
    const egoToCityAtCapture = makePose([0, 0, 1], 0.3, [500, 200, 10]);
    const egoToCityAtSweep = makePose([0, 0, 1], 0.32, [501.1, 200.3, 10]);
    const log = Object.assign(Object.create(ArgoverseLog.prototype) as object, {
      calibrations: new Map([['camera', {...makeCalibration('camera', 2048, 1550), cameraToEgo}]]),
      poseTimestamps: BigInt64Array.of(1000n, 2000n),
      egoToCity: [egoToCityAtCapture, egoToCityAtSweep]
    }) as unknown as ArgoverseLog;
    const pose = log.getCameraToEgoAt('camera', 1000n, 2000n);
    // A point fixed in the world, seen from the camera, must land on the same city position by
    // either route: camera → ego at capture → city, or camera → ego at sweep → city.
    const point = [0.5, -0.3, 12];
    const viaCapture = apply(egoToCityAtCapture, apply(cameraToEgo, point));
    const viaSweep = apply(egoToCityAtSweep, apply(pose, point));
    for (let axis = 0; axis < 3; axis++) expect(viaSweep[axis]).toBeCloseTo(viaCapture[axis], 9);
    // The two ego poses differ by 1.1 m: the compensation is not the identity.
    const uncompensated = apply(egoToCityAtSweep, apply(cameraToEgo, point));
    expect(Math.hypot(...uncompensated.map((value, axis) => value - viaCapture[axis]))).toBeGreaterThan(1);
  });
});

describe('motion-stereo frame history', () => {
  const cameraToEgo = makePose([0, 0, 1], Math.PI / 2, [1, 0.5, 1.5]);
  const egoToLocal = (frame: number) => makePose([0, 0, 1], 0.01 * frame, [1000 + 1.1 * frame, 2000, 0]);
  const cameraToLocal = (frame: number) => getCameraToLocal(cameraToEgo, egoToLocal(frame));

  it('expresses each view as world-to-camera with the reference camera as the world', () => {
    const views = [cameraToLocal(5), cameraToLocal(4), cameraToLocal(3)];
    const extrinsics = getSweepExtrinsics(views);
    expectPoseClose(extrinsics.subarray(0, 12), makePose([0, 0, 1], 0, [0, 0, 0]), 1e-7);
    // A point in the reference camera, carried through the local frame into view k.
    const point = [0.4, -0.2, 7];
    const local = apply(views[0], point);
    for (let view = 1; view < 3; view++) {
      const expected = apply(invertPoseRecord(views[view]), local);
      const actual = apply(extrinsics.subarray(view * EXTRINSIC_WORDS, (view + 1) * EXTRINSIC_WORDS), point);
      for (let axis = 0; axis < 3; axis++) expect(actual[axis]).toBeCloseTo(expected[axis], 4);
    }
    // Translations stay small even though the local frame is kilometres from the origin.
    expect(Math.abs(extrinsics[EXTRINSIC_WORDS * 2 + 3])).toBeLessThan(3);
  });

  it('is ready once every source frame is held, and restarts on reset or a skipped frame', () => {
    const history = new CameraDepthHistory(DEFAULT_CAMERA_DEPTH_SETTINGS, 1);
    const advance = (frame: number) => history.advance(frame, [cameraToLocal(frame)]);
    expect(advance(10).ready).toBe(false);
    expect(advance(11).ready).toBe(false);
    const third = advance(12);
    expect(third.ready).toBe(true);
    // Ring of two slots: frame ordinal 2 writes slot 0, reads frame 1 from slot 1 and frame 0
    // from slot 0 (before it is overwritten).
    expect(Array.from(third.slots)).toEqual([0, 1, 0]);
    expectPoseClose(
      Array.from(third.extrinsics.subarray(12, 24)),
      Array.from(getSweepExtrinsics([cameraToLocal(12), cameraToLocal(11)]).subarray(12, 24)),
      1e-6
    );
    expect(advance(13).ready).toBe(true);
    expect(advance(15).ready).toBe(false);
    advance(16);
    history.reset();
    expect(advance(17).ready).toBe(false);
  });

  it('rejects settings the sweep cannot run', () => {
    const settings = DEFAULT_CAMERA_DEPTH_SETTINGS;
    expect(() => validateCameraDepthSettings(settings)).not.toThrow();
    expect(() => validateCameraDepthSettings({...settings, planeCount: 43})).toThrow(/budget/);
    expect(() =>
      validateCameraDepthSettings({
        ...settings,
        ranges: [{minimumDepth: 2, maximumDepth: 5}, {minimumDepth: 6, maximumDepth: 20}]
      })
    ).toThrow(/overlap/);
    expect(() => validateCameraDepthSettings({...settings, minimumSupport: 3})).toThrow(/support/);
  });
});
