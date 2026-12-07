// Camera-only depth: motion stereo with the toolkit's calibrated plane sweep. Each ring camera's
// current rectified frame is the reference view and the same camera's two previous frames are the
// source views, so the baseline is the car's own motion: 1.1 m and 2.2 m on this log (11 m/s).
//
// Why several sweeps. The sweep spaces its planes uniformly in depth, while parallax falls as
// 1 / depth. At f = 211 px and a 1.1 m baseline, one 42-plane sweep over 2.5 to 60 m steps 52 px
// of parallax between its two nearest planes and 0.09 px between its two farthest, so near matches
// fall between planes. Three overlapping sweeps (2.5-6.5, 5.5-17 and 15-60 m) keep the step at
// the near end of each to 3.6, 2.2 and 1.1 px for the 1.1 m baseline; a fourth sweep measured no
// better and costs another 13 ms a frame. 42 planes is the toolkit's cap at 49,152 pixels.
//
// Why the merge. The sweep publishes depth and ambiguity but not its costs. Each sweep's winner is
// discarded if it ties exactly with a distinct plane (ambiguity one: no texture), if it lies on its
// first or last plane (the real minimum is outside the range; the
// overlapping neighbour sees it), or if its parallax is too small to resolve depth, which removes
// the epipole region of the front and rear cameras. The merge rescores each surviving winner,
// normally using the sweep's own 3 x 3 cost, and keeps the lowest across all ranges.
//
// Why the consensus filter. With a 3 x 3 patch on a 256 x 192 image, even an exhaustive search over
// 120 inverse-depth hypotheses picks a depth within 15% of LiDAR for only 15-47% of LiDAR pixels
// (measured on CPU, frames 10-12). Wrong matches are spatially scattered and right ones are not:
// requiring 14 of the 24 neighbours in a 5 x 5 window to agree within 10% raises the fraction of
// pixels within a 1.25 depth ratio of LiDAR from about 0.46 to 0.76 overall, at about a fifth of
// the image. The sweep's ambiguity output was also measured as a filter and lost on balance:
// costs are 0.01 to 0.05, so its absolute margin mostly discards good matches.

import {composePoseRecords, invertPoseRecord} from '@luma-contributors/analysis/analysis-core';
import type {Pose} from '../argoverse/log';
import {getCameraTableWGSL, WORK_PIXELS, type RigCamera} from './rig';

/** One plane sweep over a depth range, in metres of reference-camera Z. */
export type SweepRange = {minimumDepth: number; maximumDepth: number};

export type CameraDepthSettings = {
  /** Earlier frames used as source views, in frames before the current one, ascending. */
  sourceFrames: readonly number[];
  /** Overlapping depth ranges, nearest first. Each runs as its own sweep per camera. */
  ranges: readonly SweepRange[];
  /** Planes per sweep. Width × height × planes is capped at 2,097,152 by the toolkit. */
  planeCount: number;
  /** Source views that must agree for a match. */
  minimumSupport: number;
  /** Maximum 3 × 3 mean absolute luminance difference in the sweep, also used to cap refinement cost. */
  maximumPhotometricError: number;
  /**
   * Parallax, in working pixels, between the matched depth and infinity in the widest source
   * view. Relative depth error is roughly the matching error in pixels divided by this, so pixels
   * near the epipole or very far away carry no usable depth and are dropped.
   */
  minimumParallax: number;
  /**
   * Spatial consensus: of the 24 neighbours in a 5 × 5 window, how many must hold a match within
   * `agreementTolerance` relative depth. Wrong matches are scattered; real surfaces are not.
   */
  minimumAgreement: number;
  agreementTolerance: number;
  /**
   * Sub-plane refinement: cost samples spread evenly in inverse depth across one plane step either
   * side of each sweep winner, then a parabola through the lowest and its neighbours. Zero turns it
   * off, leaving depth quantized to the sweep's planes.
   */
  refinementSamples: number;
  /**
   * Zero-mean normalized cross-correlation a source view must reach over a
   * (2 × correlationRadius + 1)² patch at the chosen depth to count towards `minimumSupport`.
   * Patches with almost no contrast never pass. Below -1 disables the rig-wide check.
   * Cameras using brightness-offset-tolerant matching still have their own check.
   */
  minimumCorrelation: number;
  correlationRadius: number;
  /** Source views that must reach `minimumCorrelation`. */
  correlatedViews: number;
  /** Luminance variance floor for the rig-wide correlation check. */
  minimumVariance: number;
  /**
   * Refine with a larger patch whose cost ignores a brightness offset between frames (mean-free
   * RMS residual plus a small offset penalty). Exposure and shading change between frames: with
   * plain absolute differences, low-contrast patches near the epipole of the rear and side
   * cameras matched far too near (rear right read 0.46 of LiDAR depth in its middle third).
   * On frames 8-16 and 48-56 it lifts δ<1.25 from 0.912 to 0.961 over all seven cameras.
   */
  radiometricRobust: boolean;
  /** Subtract the mean residual in the wider patch loss. Defaults to true. */
  centerPhotometricResiduals?: boolean;
  /**
   * Also score every candidate with its matching window tilted onto the road plane, and keep the
   * better orientation. Seen from a roof camera the road is steeply slanted, so a window facing
   * the camera spans a large depth range there and matches poorly.
   */
  slantedWindows: boolean;
  /**
   * Adds one more candidate per pixel below the horizon: where its ray meets the road plane at
   * `groundHeight`, refined over ±15% with a road-aligned window. It has to win on photometric
   * cost like any sweep candidate.
   */
  groundHypothesis: boolean;
  /** Road height in the ego frame, metres. The ego origin is on the rear axle. */
  groundHeight: number;
  /** Farthest road hypothesis, metres of camera depth: flat road is assumed only near the car. */
  groundRange: number;
  /** Drops rays from Argoverse ring cameras that hit the car's hood, trunk, or roof. */
  maskEgoBody: boolean;
};

/**
 * Chosen on the mirrored Argoverse 2 log (frames 10-14, 30-32, 50-52, 70-72). Two sources that
 * must both agree beat one source or frames 1 and 3; an error cap of 0.05 beat 0.1 and 0.2; a
 * 2 px parallax floor beat 3 and 5 px. The measured metrics are in
 * test/camera-depth.real-data.browser.spec.ts.
 */
export const DEFAULT_CAMERA_DEPTH_SETTINGS: CameraDepthSettings = {
  sourceFrames: [1, 2],
  ranges: [
    {minimumDepth: 2.5, maximumDepth: 6.5},
    {minimumDepth: 5.5, maximumDepth: 17},
    {minimumDepth: 15, maximumDepth: 60}
  ],
  planeCount: 42,
  minimumSupport: 2,
  maximumPhotometricError: 0.05,
  minimumParallax: 2,
  minimumAgreement: 14,
  agreementTolerance: 0.1,
  refinementSamples: 7,
  // The global correlation check costs about half the points. Use the wider check only where
  // raw luminance matches produce systematic errors.
  minimumCorrelation: -2,
  correlationRadius: 2,
  correlatedViews: 2,
  minimumVariance: 2.5e-5,
  radiometricRobust: true,
  slantedWindows: true,
  groundHypothesis: true,
  groundHeight: -0.35,
  groundRange: 25,
  maskEgoBody: true
};

export const INTRINSIC_WORDS = 9;
export const EXTRINSIC_WORDS = 12;
const IDENTITY_POSE = Float64Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);

export function getViewCount(settings: CameraDepthSettings): number {
  return settings.sourceFrames.length + 1;
}

/** Frames of luminance kept per camera: enough to reach the oldest source frame. */
export function getHistoryLength(settings: CameraDepthSettings): number {
  return Math.max(...settings.sourceFrames);
}

export function validateCameraDepthSettings(settings: CameraDepthSettings): void {
  const {sourceFrames, ranges, planeCount, minimumSupport} = settings;
  if (sourceFrames.length < 1 || sourceFrames.length > 7) {
    throw new Error('Camera depth needs one to seven source frames');
  }
  for (const [index, frame] of sourceFrames.entries()) {
    if (!Number.isInteger(frame) || frame < 1 || (index > 0 && frame <= sourceFrames[index - 1])) {
      throw new Error('Camera depth source frames must be ascending positive integers');
    }
  }
  if (ranges.length < 1) throw new Error('Camera depth needs at least one depth range');
  for (const [index, range] of ranges.entries()) {
    if (!(range.minimumDepth > 0 && range.maximumDepth > range.minimumDepth)) {
      throw new Error(`Camera depth range ${index} is empty`);
    }
    // Ranges must overlap or touch: a winner on a sweep's first or last plane is discarded as a
    // clamp, so a depth must lie strictly inside at least one range to be measured.
    const previous = ranges[index - 1];
    if (
      previous &&
      (range.minimumDepth <= previous.minimumDepth ||
        range.maximumDepth <= previous.maximumDepth ||
        range.minimumDepth > previous.maximumDepth)
    ) {
      throw new Error('Camera depth ranges must ascend and overlap their neighbours');
    }
  }
  if (WORK_PIXELS * planeCount > 2_097_152 || planeCount < 2) {
    throw new Error(`Camera depth plane count ${planeCount} exceeds the sweep budget`);
  }
  if (minimumSupport < 1 || minimumSupport > sourceFrames.length) {
    throw new Error('Camera depth minimum support must be between one and the source count');
  }
}

/** Row-major 3 × 3 pinhole matrix of a rig camera's working grid, repeated for every view. */
export function getSweepIntrinsics(camera: RigCamera, viewCount: number): Float32Array {
  const [fx, fy, cx, cy] = camera.intrinsics;
  const values = new Float32Array(viewCount * INTRINSIC_WORDS);
  for (let view = 0; view < viewCount; view++) {
    values.set([fx, 0, cx, 0, fy, cy, 0, 0, 1], view * INTRINSIC_WORDS);
  }
  return values;
}

/**
 * OpenCV world-to-camera records for one camera's sweep. The world frame is the reference camera
 * itself, so view zero is the identity and every translation is the camera's motion since an
 * earlier frame: metres, not kilometres, which float32 keeps to well under a millimetre.
 */
export function getSweepExtrinsics(cameraToLocalViews: readonly Pose[]): Float32Array {
  const values = new Float32Array(cameraToLocalViews.length * EXTRINSIC_WORDS);
  const referenceToLocal = cameraToLocalViews[0];
  for (const [view, cameraToLocal] of cameraToLocalViews.entries()) {
    const referenceToCamera =
      view === 0 ? IDENTITY_POSE : composePoseRecords(referenceToLocal, invertPoseRecord(cameraToLocal));
    values.set(referenceToCamera, view * EXTRINSIC_WORDS);
  }
  return values;
}

/** Camera at its capture time to the local frame. */
export function getCameraToLocal(cameraToEgo: Pose, egoToLocal: Pose): Pose {
  return composePoseRecords(cameraToEgo, egoToLocal);
}

/**
 * The CPU half of the frame history: each camera's pose for the frames whose luminance the GPU
 * still holds, and which ring slot holds each frame.
 */
export class CameraDepthHistory {
  readonly settings: CameraDepthSettings;
  readonly cameraCount: number;
  readonly historyLength: number;
  /** Poses by frame ordinal modulo the history length, then camera. */
  private readonly poses: (Pose[] | undefined)[];
  /** Frames uploaded since the last reset. */
  private frameCount = 0;
  private lastFrameIndex = -1;

  constructor(settings: CameraDepthSettings, cameraCount: number) {
    this.settings = settings;
    this.cameraCount = cameraCount;
    this.historyLength = getHistoryLength(settings);
    this.poses = new Array(this.historyLength).fill(undefined);
  }

  reset(): void {
    this.frameCount = 0;
    this.lastFrameIndex = -1;
    this.poses.fill(undefined);
  }

  /**
   * Admits one frame and returns what the GPU needs for it: ring slots (`[write, view 1, view 2,
   * ...]`; view zero is the current frame and needs none), per-camera extrinsics, and whether the
   * sources exist. A frame that does not follow the previous one restarts the history, since
   * motion stereo between unrelated frames is meaningless.
   */
  advance(frameIndex: number, cameraToLocal: readonly Pose[]) {
    if (frameIndex !== this.lastFrameIndex + 1) this.reset();
    this.lastFrameIndex = frameIndex;
    const {historyLength, settings} = this;
    const ordinal = this.frameCount;
    const ready = ordinal >= historyLength;
    const slotOf = (frame: number) => ((frame % historyLength) + historyLength) % historyLength;
    const slots = Uint32Array.from([ordinal, ...settings.sourceFrames.map(back => ordinal - back)], slotOf);
    const viewCount = getViewCount(settings);
    const extrinsics = new Float32Array(this.cameraCount * viewCount * EXTRINSIC_WORDS);
    for (let camera = 0; camera < this.cameraCount; camera++) {
      // Before the history fills, the sources repeat the reference pose. The sweep is disabled by
      // its input certificate then, so these only need to be well-formed.
      const views = [
        cameraToLocal[camera],
        ...settings.sourceFrames.map(back =>
          ready ? this.poses[slotOf(ordinal - back)]![camera] : cameraToLocal[camera]
        )
      ];
extrinsics.set(getSweepExtrinsics(views), camera * viewCount * EXTRINSIC_WORDS);
    }
    this.poses[slotOf(ordinal)] = [...cameraToLocal];
    this.frameCount++;
    return {slots, extrinsics, ready};
  }
}

/** A WGSL f32 literal. */
function formatFloat(value: number): string {
  const text = String(Math.fround(value));
  return text.includes('.') || text.includes('e') ? text : `${text}.0`;
}

/** Shader constants and helpers of the merge kernel. */
export function getCameraDepthWGSL(
  settings: CameraDepthSettings,
  cameraCount: number,
  robustCameraIndices: readonly number[] = []
): string {
  const viewCount = getViewCount(settings);
  const {ranges} = settings;
  const robustMatching = Array.from({length: cameraCount}, (_, camera) => robustCameraIndices.includes(camera));
  const bodyMask = Array.from({length: cameraCount}, () => settings.maskEgoBody);
  return /* wgsl */ `
${getCameraTableWGSL(cameraCount)}
const VIEW_COUNT = ${viewCount}u;
const PASS_COUNT = ${ranges.length}u;
const ALL_PIXELS = ${cameraCount * WORK_PIXELS}u;
const MINIMUM_SUPPORT = ${settings.minimumSupport}u;
const MAXIMUM_ERROR = ${formatFloat(settings.maximumPhotometricError)};
const MINIMUM_PARALLAX = ${formatFloat(settings.minimumParallax)};
const PASS_MINIMUM = array<f32, ${ranges.length}>(${ranges.map(range => formatFloat(range.minimumDepth)).join(', ')});
const PASS_MAXIMUM = array<f32, ${ranges.length}>(${ranges.map(range => formatFloat(range.maximumDepth)).join(', ')});
const UNMATCHED = 2.0;
const PLANE_COUNT = ${settings.planeCount}u;
const REFINEMENT_SAMPLES = ${Math.max(settings.refinementSamples, 1)}u;
const REFINE = ${settings.refinementSamples >= 3};
const MINIMUM_CORRELATION = ${formatFloat(settings.minimumCorrelation)};
const CORRELATE = ${settings.minimumCorrelation >= -1};
const CORRELATION_RADIUS = ${settings.correlationRadius};
const MINIMUM_VARIANCE = ${formatFloat(settings.minimumVariance)};
const RADIOMETRIC_MATCHING = array<bool, CAMERA_COUNT>(${robustMatching.join(', ')});
const CENTER_PHOTOMETRIC_RESIDUALS = ${settings.centerPhotometricResiduals !== false};
const CORRELATED_VIEWS = ${settings.correlatedViews}u;
const SLANTED = ${settings.slantedWindows};
const GROUND_HYPOTHESIS = ${settings.groundHypothesis};
const GROUND_HEIGHT = ${formatFloat(settings.groundHeight)};
const GROUND_RANGE = ${formatFloat(settings.groundRange)};
const MASK_EGO_BODY = array<bool, CAMERA_COUNT>(${bodyMask.join(', ')});
const FRONTO = vec3f(0.0, 0.0, 1.0);

// The Argoverse car as two ego-frame boxes (rear axle origin, x forward, z up): the body to hood height
// and the narrower cabin to the roof, about 1.45 m above the road. The ring cameras sit on the
// roof rack at z 1.4, so a ray only meets the car where it looks down past the roof edge.
const EGO_BOX_MINIMUM = array<vec3f, 2>(vec3f(-1.05, -0.95, -0.35), vec3f(-0.2, -0.7, -0.35));
const EGO_BOX_MAXIMUM = array<vec3f, 2>(vec3f(3.95, 0.95, 0.75), vec3f(1.9, 0.7, 1.1));

fn rayHitsBox(origin: vec3f, direction: vec3f, minimum: vec3f, maximum: vec3f) -> bool {
  let inverse = 1.0 / direction;
  let first = (minimum - origin) * inverse;
  let second = (maximum - origin) * inverse;
  let entry = max(max(min(first.x, second.x), min(first.y, second.y)), min(first.z, second.z));
  let exit = min(min(max(first.x, second.x), max(first.y, second.y)), max(first.z, second.z));
  return exit > max(entry, 0.0);
}

fn seesEgoBody(rig: RigCamera, center: vec2i) -> bool {
  let toEgo = transpose(rig.rotation);
  let origin = toEgo * -rig.translation;
  let direction = toEgo * getRay(rig, vec2f(center));
  for (var box = 0u; box < 2u; box++) {
    if (rayHitsBox(origin, direction, EGO_BOX_MINIMUM[box], EGO_BOX_MAXIMUM[box])) { return true; }
  }
  return false;
}

// Camera depth where a pixel's ray meets the road plane, or zero above the horizon.
fn getGroundDepth(rig: RigCamera, center: vec2i) -> f32 {
  let toEgo = transpose(rig.rotation);
  let origin = toEgo * -rig.translation;
  let direction = toEgo * getRay(rig, vec2f(center));
  if (direction.z >= -1e-4) { return 0.0; }
  return (GROUND_HEIGHT - origin.z) / direction.z;
}

// Depth along a neighbouring tap's ray of the plane through the centre point at this depth.
fn getTapDepth(normal: vec3f, centerRay: vec3f, tapRay: vec3f, depth: f32) -> f32 {
  let along = dot(normal, tapRay);
  let tapDepth = depth * dot(normal, centerRay) / along;
  // A tap past the plane's horizon, or one that a grazing plane throws far away, is no match.
  if (!(tapDepth > 0.0) || tapDepth > 4.0 * depth) { return -1.0; }
  return tapDepth;
}

// NaN marks an unresolved sweep pixel. Compare bits so no compiler can fold the test away.
fn isPositiveDepth(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits < 0x7f800000u && bits != 0u;
}

fn readView(camera: u32, view: u32, size: vec2u, pixel: vec2u) -> f32 {
  return sweepImages[(camera * VIEW_COUNT + view) * WORK_PIXELS + pixel.y * size.x + pixel.x];
}

// Bilinear sample at a pixel-centre coordinate, or -1 outside the image.
fn sampleView(camera: u32, view: u32, size: vec2u, point: vec2f) -> f32 {
  let limit = vec2f(size) - 1.0;
  if (any(point < vec2f(0.0)) || any(point > limit)) { return -1.0; }
  let corner = vec2u(floor(point));
  let next = min(corner + vec2u(1u), size - vec2u(1u));
  let weight = point - floor(point);
  let top = mix(readView(camera, view, size, corner),
    readView(camera, view, size, vec2u(next.x, corner.y)), weight.x);
  let bottom = mix(readView(camera, view, size, vec2u(corner.x, next.y)),
    readView(camera, view, size, next), weight.x);
  return mix(top, bottom, weight.y);
}

// Reference-camera point to a source view's frame, from the row-major world-to-camera record.
fn toView(camera: u32, view: u32, point: vec3f) -> vec3f {
  let base = (camera * VIEW_COUNT + view) * ${EXTRINSIC_WORDS}u;
  return vec3f(
    dot(vec3f(sweepExtrinsics[base], sweepExtrinsics[base + 1u], sweepExtrinsics[base + 2u]), point) +
      sweepExtrinsics[base + 3u],
    dot(vec3f(sweepExtrinsics[base + 4u], sweepExtrinsics[base + 5u], sweepExtrinsics[base + 6u]), point) +
      sweepExtrinsics[base + 7u],
    dot(vec3f(sweepExtrinsics[base + 8u], sweepExtrinsics[base + 9u], sweepExtrinsics[base + 10u]), point) +
      sweepExtrinsics[base + 11u]
  );
}

fn rotateToView(camera: u32, view: u32, direction: vec3f) -> vec3f {
  return toView(camera, view, direction) - toView(camera, view, vec3f(0.0));
}

fn getRay(rig: RigCamera, pixel: vec2f) -> vec3f {
  return vec3f((pixel - rig.principal) / rig.focal, 1.0);
}

// Pixel displacement in a source view between the reference ray at this depth and at infinity.
fn getParallax(camera: u32, view: u32, rig: RigCamera, pixel: vec2f, depth: f32) -> f32 {
  let ray = getRay(rig, pixel);
  let near = toView(camera, view, ray * depth);
  let far = rotateToView(camera, view, ray);
  if (near.z <= 0.0 || far.z <= 0.0) { return 0.0; }
  return length(rig.focal * (near.xy / near.z - far.xy / far.z));
}

// Reproject a reference patch through the plane at this depth and compare it to the source view.
fn getPatchCost(camera: u32, view: u32, rig: RigCamera, center: vec2i, depth: f32, normal: vec3f, radius: i32, robust: bool) -> f32 {
  var difference = 0.0;
  var squareDifference = 0.0;
  var tapCount = 0u;
  let centerRay = getRay(rig, vec2f(center));
  for (var rowDelta = -radius; rowDelta <= radius; rowDelta++) {
    for (var columnDelta = -radius; columnDelta <= radius; columnDelta++) {
      let pixel = center + vec2i(columnDelta, rowDelta);
      if (any(pixel < vec2i(0)) || any(pixel >= vec2i(rig.size))) { continue; }
      let tapRay = getRay(rig, vec2f(pixel));
      let tapDepth = getTapDepth(normal, centerRay, tapRay, depth);
      if (tapDepth < 0.0) { return -1.0; }
      let point = toView(camera, view, tapRay * tapDepth);
      if (point.z <= 0.0) { return -1.0; }
      let source = sampleView(camera, view, rig.size, rig.focal * point.xy / point.z + rig.principal);
      if (source < 0.0) { return -1.0; }
      let residual = readView(camera, 0u, rig.size, vec2u(pixel)) - source;
      if (robust) {
        difference += residual;
        squareDifference += residual * residual;
      } else {
        difference += abs(residual);
      }
      tapCount++;
    }
  }
  if (robust) {
    // A local brightness offset between views can swamp detail in a low-contrast patch.
    // Center the residual so patch texture drives the match, with a small offset penalty.
    let mean = difference / f32(tapCount);
    let meanSquare = squareDifference / f32(tapCount);
    let offsetSquare = select(0.0, mean * mean, CENTER_PHOTOMETRIC_RESIDUALS);
    return sqrt(max(0.0, meanSquare - offsetSquare)) + 0.1 * abs(mean);
  }
  return difference / f32(tapCount);
}

fn getViewCost(camera: u32, view: u32, rig: RigCamera, center: vec2i, depth: f32, normal: vec3f) -> f32 {
  if (RADIOMETRIC_MATCHING[camera]) {
    return getPatchCost(camera, view, rig, center, depth, normal, 2, true);
  }
  // With a fronto-parallel window this is the toolkit sweep's 3 x 3 luminance cost.
  return getPatchCost(camera, view, rig, center, depth, normal, 1, false);
}

// Average of the MINIMUM_SUPPORT lowest agreeing source costs, or UNMATCHED.
fn getMatchScore(camera: u32, rig: RigCamera, center: vec2i, depth: f32, normal: vec3f) -> f32 {
  var lowest: array<f32, VIEW_COUNT>;
  var count = 0u;
  for (var view = 1u; view < VIEW_COUNT; view++) {
    let cost = getViewCost(camera, view, rig, center, depth, normal);
    if (cost < 0.0 || cost > MAXIMUM_ERROR) { continue; }
    var position = count;
    while (position > 0u && lowest[position - 1u] > cost) {
      lowest[position] = lowest[position - 1u];
      position--;
    }
    lowest[position] = cost;
    count++;
  }
  if (count < MINIMUM_SUPPORT) { return UNMATCHED; }
  var total = 0.0;
  for (var rank = 0u; rank < MINIMUM_SUPPORT; rank++) { total += lowest[rank]; }
  return total / f32(MINIMUM_SUPPORT);
}

// The same score without the error cap, so it stays continuous across a refinement window.
fn getSoftScore(camera: u32, rig: RigCamera, center: vec2i, depth: f32, normal: vec3f) -> f32 {
  var lowest: array<f32, VIEW_COUNT>;
  var count = 0u;
  for (var view = 1u; view < VIEW_COUNT; view++) {
    let cost = getViewCost(camera, view, rig, center, depth, normal);
    if (cost < 0.0) { continue; }
    var position = count;
    while (position > 0u && lowest[position - 1u] > cost) {
      lowest[position] = lowest[position - 1u];
      position--;
    }
    lowest[position] = cost;
    count++;
  }
  if (count < MINIMUM_SUPPORT) { return UNMATCHED; }
  var total = 0.0;
  for (var rank = 0u; rank < MINIMUM_SUPPORT; rank++) { total += lowest[rank]; }
  return total / f32(MINIMUM_SUPPORT);
}

// Searches inverse depth across one plane step either side of a sweep winner and fits a parabola
// through the lowest sample and its neighbours. Parallax is linear in inverse depth, so even
// samples there are even steps in the source image.
fn refineDepth(camera: u32, rig: RigCamera, center: vec2i, depth: f32, step: f32, normal: vec3f) -> f32 {
  let nearInverse = 1.0 / max(depth - step, 0.5 * depth);
  let farInverse = 1.0 / (depth + step);
  let spacing = (nearInverse - farInverse) / f32(REFINEMENT_SAMPLES - 1u);
  var costs: array<f32, REFINEMENT_SAMPLES>;
  var best = 0u;
  for (var sample = 0u; sample < REFINEMENT_SAMPLES; sample++) {
    costs[sample] = getSoftScore(camera, rig, center, 1.0 / (farInverse + f32(sample) * spacing), normal);
    if (costs[sample] < costs[best]) { best = sample; }
  }
  var offset = 0.0;
  if (best > 0u && best + 1u < REFINEMENT_SAMPLES) {
    let previous = costs[best - 1u];
    let next = costs[best + 1u];
    let curvature = previous - 2.0 * costs[best] + next;
    if (curvature > 0.0) { offset = clamp(0.5 * (previous - next) / curvature, -0.5, 0.5); }
  }
  return 1.0 / (farInverse + (f32(best) + offset) * spacing);
}

// Zero-mean normalized cross-correlation of the reference patch reprojected into one source view,
// or -2 where the warp leaves the image or either patch has no texture. The correlation ignores
// gain and offset changes between frames.
fn getViewCorrelation(camera: u32, view: u32, rig: RigCamera, center: vec2i, depth: f32, normal: vec3f, radius: i32, minimumVariance: f32) -> f32 {
  var sums = vec3f(0.0);   // reference, source, count
  var squares = vec3f(0.0); // reference², source², reference × source
  let centerRay = getRay(rig, vec2f(center));
  for (var rowDelta = -radius; rowDelta <= radius; rowDelta++) {
    for (var columnDelta = -radius; columnDelta <= radius; columnDelta++) {
      let pixel = center + vec2i(columnDelta, rowDelta);
      if (any(pixel < vec2i(0)) || any(pixel >= vec2i(rig.size))) { continue; }
      let tapRay = getRay(rig, vec2f(pixel));
      let tapDepth = getTapDepth(normal, centerRay, tapRay, depth);
      if (tapDepth < 0.0) { return -2.0; }
      let point = toView(camera, view, tapRay * tapDepth);
      if (point.z <= 0.0) { return -2.0; }
      let source = sampleView(camera, view, rig.size, rig.focal * point.xy / point.z + rig.principal);
      if (source < 0.0) { return -2.0; }
      let reference = readView(camera, 0u, rig.size, vec2u(pixel));
      sums += vec3f(reference, source, 1.0);
      squares += vec3f(reference * reference, source * source, reference * source);
    }
  }
  let mean = sums.xy / sums.z;
  let referenceVariance = squares.x / sums.z - mean.x * mean.x;
  let sourceVariance = squares.y / sums.z - mean.y * mean.y;
  if (referenceVariance < minimumVariance || sourceVariance < minimumVariance) { return -2.0; }
  return (squares.z / sums.z - mean.x * mean.y) / sqrt(referenceVariance * sourceVariance);
}

fn isCorrelated(camera: u32, rig: RigCamera, center: vec2i, depth: f32, normal: vec3f) -> bool {
  // The low-contrast rear-right false matches survive the spatial depth consensus.
  // Check agreement across the same 5 × 5 patch as the robust loss. Its lower
  // variance floor retains weak but consistent texture in this view.
  let radius = select(2, CORRELATION_RADIUS, CORRELATE);
  let threshold = select(0.25, MINIMUM_CORRELATION, CORRELATE);
  let minimumVariance = select(5e-6, MINIMUM_VARIANCE, CORRELATE);
  let requiredViews = select(MINIMUM_SUPPORT, CORRELATED_VIEWS, CORRELATE);
  var count = 0u;
  for (var view = 1u; view < VIEW_COUNT; view++) {
    if (getViewCorrelation(camera, view, rig, center, depth, normal, radius, minimumVariance) >= threshold) { count++; }
  }
  return count >= requiredViews;
}

struct Choice {
  score: f32,
  depth: f32
}

// Refines one depth hypothesis with one window orientation and scores it; UNMATCHED if it fails.
fn evaluateHypothesis(camera: u32, rig: RigCamera, center: vec2i, depth: f32, step: f32, normal: vec3f) -> Choice {
  var refined = depth;
  if (REFINE) { refined = refineDepth(camera, rig, center, depth, step, normal); }
  var parallax = 0.0;
  for (var view = 1u; view < VIEW_COUNT; view++) {
    parallax = max(parallax, getParallax(camera, view, rig, vec2f(center), refined));
  }
  if (parallax < MINIMUM_PARALLAX) { return Choice(UNMATCHED, 0.0); }
  let score = getMatchScore(camera, rig, center, refined, normal);
  if (score >= UNMATCHED || ((CORRELATE || RADIOMETRIC_MATCHING[camera]) && !isCorrelated(camera, rig, center, refined, normal))) {
    return Choice(UNMATCHED, 0.0);
  }
  return Choice(score, refined);
}
`;
}

/**
 * WGSL body of the merge kernel: one invocation per working pixel of every camera. Writes the
 * chosen candidate depth (zero for none) and its photometric cost.
 */
export const MERGE_SWEEPS_BODY = /* wgsl */ `
let camera = index / WORK_PIXELS;
let rig = loadRigCamera(camera);
let local = index % WORK_PIXELS;
let center = vec2i(i32(local % rig.size.x), i32(local / rig.size.x));
// The road's normal in this camera's frame: the ego z axis, rotated.
let groundNormal = rig.rotation * vec3f(0.0, 0.0, 1.0);
var best = Choice(UNMATCHED, 0.0);
let masked = MASK_EGO_BODY[camera] && seesEgoBody(rig, center);
for (var sweep = 0u; sweep < PASS_COUNT && !masked; sweep++) {
  let word = sweep * ALL_PIXELS + index;
  let candidate = sweepDepth[word];
  // Ambiguity one means a distinct plane matched exactly as well: no texture to match, as on flat
  // or saturated sky, where every in-bounds plane ties and the first one would otherwise win.
  if (!isPositiveDepth(candidate) || sweepAmbiguity[word] >= 1.0) { continue; }
  // A winner on a sweep's first or last plane means the best match lies outside its range: a
  // clamp, not a measurement. The neighbouring sweep, which overlaps, measures it instead.
  if (candidate <= PASS_MINIMUM[sweep] || candidate >= PASS_MAXIMUM[sweep]) { continue; }
  let step = (PASS_MAXIMUM[sweep] - PASS_MINIMUM[sweep]) / f32(PLANE_COUNT - 1u);
  let fronto = evaluateHypothesis(camera, rig, center, candidate, step, FRONTO);
  if (fronto.score < best.score) { best = fronto; }
  if (SLANTED) {
    let slanted = evaluateHypothesis(camera, rig, center, candidate, step, groundNormal);
    if (slanted.score < best.score) { best = slanted; }
  }
}
if (GROUND_HYPOTHESIS && !masked) {
  let groundDepth = getGroundDepth(rig, center);
  if (groundDepth > PASS_MINIMUM[0] && groundDepth < GROUND_RANGE) {
    let road = evaluateHypothesis(camera, rig, center, groundDepth, 0.15 * groundDepth, groundNormal);
    if (road.score < best.score) { best = road; }
  }
}
candidate[index] = best.depth;
cost[index] = best.score;
`;

/** Declarations of the consensus filter, which binds only the camera table and candidates. */
export function getAgreementWGSL(settings: CameraDepthSettings, cameraCount: number): string {
  return /* wgsl */ `
${getCameraTableWGSL(cameraCount)}
const MINIMUM_AGREEMENT = ${settings.minimumAgreement}u;
const AGREEMENT_TOLERANCE = ${formatFloat(settings.agreementTolerance)};
`;
}

/** WGSL body of the consensus filter that publishes camera depth from the merged candidates. */
export const AGREE_BODY = /* wgsl */ `
let camera = index / WORK_PIXELS;
let size = vec2i(loadRigCamera(camera).size);
let local = i32(index % WORK_PIXELS);
let pixel = vec2i(local % size.x, local / size.x);
let value = candidate[index];
var agreeing = 0u;
if (value > 0.0) {
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let other = pixel + vec2i(dx, dy);
      if ((dx != 0 || dy != 0) && all(other >= vec2i(0)) && all(other < size)) {
        let neighbour = candidate[camera * WORK_PIXELS + u32(other.y * size.x + other.x)];
        if (neighbour > 0.0 && abs(neighbour - value) <= AGREEMENT_TOLERANCE * value) {
          agreeing++;
        }
      }
    }
  }
}
let accepted = value > 0.0 && agreeing >= MINIMUM_AGREEMENT;
depth[index] = select(0.0, value, accepted);
validity[index] = u32(accepted);
`;
