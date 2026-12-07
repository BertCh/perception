// Image → depth → scene on a synthetic scene with an exact answer, through the real pipeline:
// decoded frames are rectified, swept, merged, filtered and fused into the bird's-eye map, and the
// camera-vs-LiDAR metrics run on the GPU. No dataset needed.
//
// Scene, in a local frame with z up: a textured road at z = -0.35 (the ego origin rides 0.35 m
// above the road, as on the Argoverse car) and a textured wall in the plane y = 8.25 from the road
// to 3 m up. Above the wall is flat sky, which carries no depth. The car drives along +x at 1.1 m
// per frame (11 m/s), and one camera 1.5 m above the road looks left, along +y, like the side
// cameras. Its calibration is a distortion-free 2048 × 1536 pinhole, so rectification only
// resamples. The oracles are a CPU ray cast for depth and a CPU reduction for the metrics.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import type {ArgoverseLog, CameraCalibration, Pose} from '../src/argoverse/log';
import {DEFAULT_CAMERA_DEPTH_SETTINGS} from '../src/perception/camera-depth';
import {MAP, PerceptionPipeline, type FrameInputs} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS, type RigCamera} from '../src/perception/rig';
import {collectGPUErrors, createTestDevice, readFloats, readSignedWords, readWords} from './support/gpu';

const ROAD_HEIGHT = -0.35;
const WALL_Y = 8.25;
const WALL_TOP = 2.65;
const STEP_METRES = 1.1;
const SKY = 0.9;

// Looking left: camera x (image right) is ego +x, forward; camera y (image down) is ego -z; camera
// z is ego +y.
const CAMERA_TO_EGO: Pose = Float64Array.of(1, 0, 0, 0.5, 0, 0, 1, 0.3, 0, -1, 0, 1.15);

const CALIBRATION: CameraCalibration = {
  name: 'synthetic_side_left',
  width: 2048,
  height: 1536,
  focalLengthX: 1700,
  focalLengthY: 1700,
  principalPointX: 1023.5,
  principalPointY: 767.5,
  radialDistortion: [0, 0, 0],
  cameraToEgo: CAMERA_TO_EGO
};

/** The real rig construction, for one camera. */
const CAMERA: RigCamera = {
  ...makeRig({getCalibration: () => CALIBRATION} as unknown as ArgoverseLog)[0],
  index: 0
};

// Value noise on a 6 cm lattice plus a coarser octave: rich, non-repeating texture at every scale
// the 256 × 192 working image resolves between 3 and 30 m.
function hash(x: number, y: number): number {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function noise(u: number, v: number): number {
  const x = Math.floor(u);
  const y = Math.floor(v);
  const fx = u - x;
  const fy = v - y;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const top = hash(x, y) + (hash(x + 1, y) - hash(x, y)) * sx;
  const bottom = hash(x, y + 1) + (hash(x + 1, y + 1) - hash(x, y + 1)) * sx;
  return top + (bottom - top) * sy;
}

function texture(u: number, v: number): number {
  return 0.15 + 0.45 * noise(u / 0.06, v / 0.06) + 0.25 * noise(u / 0.35 + 17, v / 0.35 - 9);
}

/** First surface hit by a local-frame ray: distance along the ray and luminance, or sky. */
function castRay(origin: readonly number[], direction: readonly number[]) {
  let distance = Infinity;
  let luminance = SKY;
  if (direction[2] < 0) {
    const along = (ROAD_HEIGHT - origin[2]) / direction[2];
    distance = along;
    luminance = texture(origin[0] + along * direction[0], origin[1] + along * direction[1]);
  }
  if (direction[1] > 0) {
    const along = (WALL_Y - origin[1]) / direction[1];
    const height = origin[2] + along * direction[2];
    if (along < distance && height >= ROAD_HEIGHT && height <= WALL_TOP) {
      distance = along;
      luminance = texture(origin[0] + along * direction[0] + 100, height);
    }
  }
  return {distance, luminance};
}

function getCameraRay(pixelX: number, pixelY: number, intrinsics: readonly number[]) {
  const [fx, fy, cx, cy] = intrinsics;
  const ray = [(pixelX - cx) / fx, (pixelY - cy) / fy, 1];
  const pose = CAMERA_TO_EGO;
  return [0, 1, 2].map(row => pose[4 * row] * ray[0] + pose[4 * row + 1] * ray[1] + pose[4 * row + 2] * ray[2]);
}

function getCameraOrigin(frameIndex: number) {
  return [CAMERA_TO_EGO[3] + STEP_METRES * frameIndex, CAMERA_TO_EGO[7], CAMERA_TO_EGO[11]];
}

/** Renders one decoded frame. Decode pixel u spans sensor pixels [4u, 4u + 4), centre 4u + 1.5. */
async function renderFrame(frameIndex: number): Promise<ImageBitmap> {
  const {decodeWidth: width, decodeHeight: height} = CAMERA;
  const scale = CALIBRATION.width / width;
  const sensorIntrinsics = [
    CALIBRATION.focalLengthX,
    CALIBRATION.focalLengthY,
    CALIBRATION.principalPointX,
    CALIBRATION.principalPointY
  ];
  const origin = getCameraOrigin(frameIndex);
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const direction = getCameraRay((column + 0.5) * scale - 0.5, (row + 0.5) * scale - 0.5, sensorIntrinsics);
      const grey = Math.round(castRay(origin, direction).luminance * 255);
      pixels.set([grey, grey, grey, 255], (row * width + column) * 4);
    }
  }
  return createImageBitmap(new ImageData(pixels, width, height), {
    premultiplyAlpha: 'none',
    colorSpaceConversion: 'none'
  });
}

/** LiDAR returns on the road and the wall, in the ego frame: an independent depth reference. */
function makeSweep() {
  const points: number[] = [];
  for (let x = -20; x <= 20; x += 0.25) {
    for (let y = -5; y < WALL_Y - 0.1; y += 0.25) points.push(x, y, ROAD_HEIGHT);
    for (let z = ROAD_HEIGHT; z <= WALL_TOP; z += 0.1) points.push(x, WALL_Y, z);
  }
  const positions = Float32Array.from(points);
  return {
    timestampNanoseconds: 0n,
    pointCount: positions.length / 3,
    positions,
    intensities: new Uint8Array(positions.length / 3)
  };
}

/** Axial depth of the scene at each working pixel centre, Infinity for sky. */
function getTrueDepth(frameIndex: number): Float32Array {
  const truth = new Float32Array(WORK_PIXELS);
  const origin = getCameraOrigin(frameIndex);
  for (let row = 0; row < CAMERA.height; row++) {
    for (let column = 0; column < CAMERA.width; column++) {
      // The ray has unit camera z, so the distance along it is the axial depth.
      truth[row * CAMERA.width + column] = castRay(origin, getCameraRay(column, row, CAMERA.intrinsics)).distance;
    }
  }
  return truth;
}

/** Spacing of the coarsest sweep whose interior holds this depth. */
function getPlaneSpacing(depth: number): number {
  const {ranges, planeCount} = DEFAULT_CAMERA_DEPTH_SETTINGS;
  const spacings = ranges
    .filter(range => depth > range.minimumDepth && depth < range.maximumDepth)
    .map(range => (range.maximumDepth - range.minimumDepth) / (planeCount - 1));
  return Math.max(...spacings);
}

/** Bird's-eye cell of an ego-frame position: columns follow x, rows follow y. */
function getCell(x: number, y: number): number {
  const column = Math.floor((x - MAP.minimum) / MAP.cellSize);
  const row = Math.floor((y - MAP.minimum) / MAP.cellSize);
  return row * MAP.width + column;
}

describe('camera depth on a synthetic road and wall', () => {
  let device: WebGPUDevice;
  let pipeline: PerceptionPipeline;
  const sweep = makeSweep();
  const validCounts: number[] = [];
  const errors: string[] = [];

  async function step(frameIndex: number) {
    const image = await renderFrame(frameIndex);
    const frame: FrameInputs = {
      frameIndex,
      timestampNanoseconds: BigInt(frameIndex) * 100_000_000n,
      sweep,
      images: [image],
      egoToLocal: Float64Array.of(1, 0, 0, STEP_METRES * frameIndex, 0, 1, 0, 0, 0, 0, 1, 0),
      cameraToEgo: [CAMERA_TO_EGO]
    };
    errors.push(
      ...(await collectGPUErrors(device, () => {
        pipeline.upload(frame);
        pipeline.run();
      }))
    );
    image.close();
    const validity = await readWords(pipeline.columns.cameraDepthValidity.buffer);
    validCounts.push(validity.reduce((sum, value) => sum + value, 0));
  }

  beforeAll(async () => {
    device = await createTestDevice();
    errors.push(
      ...(await collectGPUErrors(device, () => {
        // The ego-body mask models the Argoverse car; this scene has none, and its road lies
        // behind the mask's boxes as seen from this camera.
        pipeline = new PerceptionPipeline(device, [CAMERA], {...DEFAULT_CAMERA_DEPTH_SETTINGS, maskEgoBody: false});
      }))
    );
    for (let frameIndex = 0; frameIndex < 4; frameIndex++) await step(frameIndex);
  });

  afterAll(() => {
    pipeline?.destroy();
    device?.destroy();
  });

  it('runs without GPU validation errors', () => {
    expect(errors).toEqual([]);
  });

  it('publishes no camera depth until two earlier frames exist', () => {
    expect(validCounts.slice(0, 2)).toEqual([0, 0]);
    expect(validCounts[2]).toBeGreaterThan(0);
  });

  it('measures depth within one plane spacing of the ray-cast truth', async () => {
    const depth = await readFloats(pipeline.columns.cameraDepth.buffer);
    const validity = await readWords(pipeline.columns.cameraDepthValidity.buffer);
    const truth = getTrueDepth(3);
    let surfacePixels = 0;
    let valid = 0;
    let withinSpacing = 0;
    let onSky = 0;
    let edgePixels = 0;
    const relativeErrors: number[] = [];
    for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
      const expected = truth[pixel];
      const measurable = Number.isFinite(expected) && expected > 2.6 && expected < 59;
      if (measurable) surfacePixels++;
      if (!validity[pixel]) continue;
      if (!Number.isFinite(expected)) {
        // A sky pixel whose 3 x 3 patch reaches the wall's top edge takes the wall's depth, the
        // usual foreground fattening of patch matching. Farther from the wall is an error.
        const row = Math.floor(pixel / CAMERA.width);
        const nearWall = [1, 2].some(below => Number.isFinite(truth[pixel + below * CAMERA.width]));
        if (row + 2 >= CAMERA.height || !nearWall) onSky++;
        else edgePixels++;
        continue;
      }
      valid++;
      const error = Math.abs(depth[pixel] - expected);
      relativeErrors.push(error / expected);
      if (error <= getPlaneSpacing(expected)) withinSpacing++;
    }
    relativeErrors.sort((a, b) => a - b);
    const median = relativeErrors[relativeErrors.length >> 1];
    console.log(
      `synthetic: ${valid} valid of ${surfacePixels} surface pixels, ${withinSpacing} within one ` +
        `plane spacing, median relative error ${median.toFixed(4)}, ${edgePixels} on sky at the ` +
        `wall's edge, ${onSky} elsewhere on sky`
    );
    // The Argoverse body boxes would occlude every road ray from this synthetic camera pose.
    // Applying that mask here dropped coverage to 10,624 of 34,816 (30.5%), all on the wall.
    // With the mask scoped to the Argoverse rig, 19,999 surface pixels are valid (57.4%) and
    // 19,997 are within one plane spacing.
    expect(onSky).toBe(0);
    expect(edgePixels).toBeLessThan(0.01 * valid);
    expect(valid / surfacePixels).toBeGreaterThan(0.45);
    expect(withinSpacing / valid).toBeGreaterThan(0.98);
    expect(median).toBeLessThan(0.02);
  });

  it('scores camera against LiDAR on the GPU as a CPU reduction of the same pixels does', async () => {
    const [metrics] = await pipeline.readDepthMetrics();
    const camera = await readFloats(pipeline.columns.cameraDepth.buffer);
    const cameraValidity = await readWords(pipeline.columns.cameraDepthValidity.buffer);
    const lidar = await readFloats(pipeline.columns.lidarDepth.buffer);
    const lidarValidity = await readWords(pipeline.columns.lidarValidity.buffer);
    let count = 0;
    let absoluteRelative = 0;
    let squared = 0;
    let delta = 0;
    for (let pixel = 0; pixel < WORK_PIXELS; pixel++) {
      if (!cameraValidity[pixel] || !lidarValidity[pixel]) continue;
      const predicted = camera[pixel];
      const reference = lidar[pixel];
      count++;
      absoluteRelative += Math.abs(predicted - reference) / reference;
      squared += (predicted - reference) ** 2;
      if (Math.max(predicted, reference) - Math.min(predicted, reference) < Math.min(predicted, reference) / 4) {
        delta++;
      }
    }
    expect(count).toBeGreaterThan(500);
    expect(metrics.valid).toBe(true);
    expect(metrics.validCount).toBe(count);
    expect(metrics.scale).toBe(1);
    expect(metrics.absoluteRelative).toBeCloseTo(absoluteRelative / count, 5);
    expect(metrics.rootMeanSquare).toBeCloseTo(Math.sqrt(squared / count), 4);
    expect(metrics.deltaBelow125).toBeCloseTo(delta / count, 5);
    // Both depths describe the same surfaces, so they agree closely.
    expect(metrics.deltaBelow125).toBeGreaterThan(0.95);
  });

  it('marks the wall occupied and the road in front of it free in the camera map', async () => {
    const results: Record<string, {occupied: number; free: number; unknown: number}> = {};
    for (const [name, map] of [['lidar', pipeline.lidarMap], ['camera', pipeline.cameraMap]] as const) {
      const logOdds = await readSignedWords(map.logOdds.buffer);
      const validity = await readWords(map.validity.buffer);
      const tally = (cells: number[]) => {
        const result = {occupied: 0, free: 0, unknown: 0};
        for (const cell of cells) {
          if (!validity[cell]) result.unknown++;
          else if (logOdds[cell] > 0) result.occupied++;
          else if (logOdds[cell] < 0) result.free++;
        }
        return result;
      };
      // The wall seen from the camera at x = 0.5 spans about x = -4 to 5; keep to the middle.
      const wall: number[] = [];
      const road: number[] = [];
      for (let x = -2.75; x <= 3.25; x += 0.5) {
        wall.push(getCell(x, WALL_Y));
        for (let y = 4.25; y <= 6.75; y += 0.5) road.push(getCell(x, y));
      }
      const wallTally = tally(wall);
      const roadTally = tally(road);
      results[`${name} wall`] = wallTally;
      results[`${name} road`] = roadTally;
      console.log(`synthetic ${name} map: wall ${JSON.stringify(wallTally)} road ${JSON.stringify(roadTally)}`);
      // Measured, of 13 wall and 78 road cells: LiDAR 13 occupied wall; 76 free road, 2 unseen.
      // Camera 13 occupied wall; 63 free road, 15 unseen (the nearest road falls outside the
      // camera's narrow near field or below the parallax floor), none occupied.
      expect(wallTally.occupied / wall.length, `${name} wall`).toBeGreaterThan(0.9);
      expect(roadTally.occupied, `${name} road`).toBe(0);
      expect(roadTally.free / road.length, `${name} road`).toBeGreaterThan(0.7);
    }
    console.log(`synthetic map cells: ${JSON.stringify(results)}`);
    expect((await pipeline.readMapStatus(pipeline.cameraMap)).invalidCount).toBe(0);
  });

  it('forgets its frame history on reset', async () => {
    pipeline.reset();
    await step(4);
    expect(validCounts[validCounts.length - 1]).toBe(0);
  });
});
