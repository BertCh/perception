// Working geometry of the ring-camera rig: every camera is rectified to a zero-distortion pinhole
// on a small working grid, which is what the toolkit's pinhole-only stages (plane sweep, BEV
// fusion, unprojection) take.

import type {ArgoverseLog, CameraCalibration, Pose} from '../argoverse/log';
import {RING_CAMERA_NAMES} from '../argoverse/log';

/** Long and short side of every working image, in pixels. Portrait cameras swap them. */
export const WORK_LONG_SIDE = 256;
export const WORK_SHORT_SIDE = 192;
/** Pixels per working image. Equal for landscape and portrait, so cameras pack contiguously. */
export const WORK_PIXELS = WORK_LONG_SIDE * WORK_SHORT_SIDE;
/** Frames are decoded at this multiple of the working size, then resampled while rectifying. */
export const DECODE_FACTOR = 2;
export const DECODE_PIXELS = WORK_PIXELS * DECODE_FACTOR * DECODE_FACTOR;

/** Words per camera in the packed float32 camera table read by the demo's own kernels. */
export const CAMERA_TABLE_STRIDE = 32;
export const CAMERA_TABLE = {
  egoToCamera: 0,
  workIntrinsics: 12,
  sensorIntrinsics: 16,
  radialDistortion: 20,
  decodeScale: 24,
  workSize: 26,
  decodeSize: 28
} as const;

export type RigCamera = {
  index: number;
  name: string;
  label: string;
  calibration: CameraCalibration;
  /** Working image size. */
  width: number;
  height: number;
  /** Decoded bitmap size. */
  decodeWidth: number;
  decodeHeight: number;
  /** Rectified working intrinsics `[fx, fy, cx, cy]`, integer pixel centres. */
  intrinsics: readonly [number, number, number, number];
};

const LABELS: Record<string, string> = {
  ring_front_center: 'Front',
  ring_front_left: 'Front left',
  ring_front_right: 'Front right',
  ring_side_left: 'Side left',
  ring_side_right: 'Side right',
  ring_rear_left: 'Rear left',
  ring_rear_right: 'Rear right'
};

function makeRigCamera(index: number, calibration: CameraCalibration): RigCamera {
  const landscape = calibration.width >= calibration.height;
  const width = landscape ? WORK_LONG_SIDE : WORK_SHORT_SIDE;
  const height = landscape ? WORK_SHORT_SIDE : WORK_LONG_SIDE;
  // One uniform scale keeps pixels square. The short side is cropped symmetrically to fit.
  const scale = WORK_LONG_SIDE / Math.max(calibration.width, calibration.height);
  const cropX = (calibration.width * scale - width) / 2;
  const cropY = (calibration.height * scale - height) / 2;
  return {
    index,
    name: calibration.name,
    label: LABELS[calibration.name] ?? calibration.name,
    calibration,
    width,
    height,
    decodeWidth: width * DECODE_FACTOR,
    decodeHeight: height * DECODE_FACTOR,
    intrinsics: [
      calibration.focalLengthX * scale,
      calibration.focalLengthY * scale,
      // Pixel centres are integers: scale about the pixel edge, then shift by the crop.
      (calibration.principalPointX + 0.5) * scale - 0.5 - cropX,
      (calibration.principalPointY + 0.5) * scale - 0.5 - cropY
    ]
  };
}

export function makeRig(log: ArgoverseLog): RigCamera[] {
  return RING_CAMERA_NAMES.map((name, index) => makeRigCamera(index, log.getCalibration(name)));
}

/** Static words of one camera's table row. The pose words are rewritten every frame. */
export function packCameraTableRow(camera: RigCamera, table: Float32Array): void {
  const base = camera.index * CAMERA_TABLE_STRIDE;
  const {calibration} = camera;
  table.set(camera.intrinsics, base + CAMERA_TABLE.workIntrinsics);
  table.set(
    [
      calibration.focalLengthX,
      calibration.focalLengthY,
      calibration.principalPointX,
      calibration.principalPointY
    ],
    base + CAMERA_TABLE.sensorIntrinsics
  );
  // The ring images Argoverse 2 ships are already undistorted: the published k1-k3 describe the
  // raw lens, not these files. Applying them again stretched every working image 10-15% at its
  // edges, where neighbouring cameras overlap, so depth there read short and each camera placed
  // shared objects a few degrees apart. Measured against LiDAR, zero distortion fits every camera
  // to within about 1% across the whole image; with the published terms the edges were 10% off.
  table.set([0, 0, 0], base + CAMERA_TABLE.radialDistortion);
  table.set(
    [camera.decodeWidth / calibration.width, camera.decodeHeight / calibration.height],
    base + CAMERA_TABLE.decodeScale
  );
  table.set([camera.width, camera.height], base + CAMERA_TABLE.workSize);
  table.set([camera.decodeWidth, camera.decodeHeight], base + CAMERA_TABLE.decodeSize);
}

export function packCameraTablePose(camera: RigCamera, egoToCamera: Pose, table: Float32Array) {
  table.set(egoToCamera, camera.index * CAMERA_TABLE_STRIDE + CAMERA_TABLE.egoToCamera);
}

/** WGSL accessors for the camera table. Requires a read binding named `cameraTable`. */
export function getCameraTableWGSL(cameraCount: number): string {
  return /* wgsl */ `
const CAMERA_COUNT = ${cameraCount}u;
const CAMERA_STRIDE = ${CAMERA_TABLE_STRIDE}u;
const WORK_PIXELS = ${WORK_PIXELS}u;
const DECODE_PIXELS = ${DECODE_PIXELS}u;

struct RigCamera {
  rotation: mat3x3f,
  translation: vec3f,
  focal: vec2f,
  principal: vec2f,
  size: vec2u
}

fn loadRigCamera(camera: u32) -> RigCamera {
  let base = camera * CAMERA_STRIDE;
  var view: RigCamera;
  // The pose record is row-major [R | t]; WGSL matrices take columns.
  view.rotation = mat3x3f(
    vec3f(cameraTable[base], cameraTable[base + 4u], cameraTable[base + 8u]),
    vec3f(cameraTable[base + 1u], cameraTable[base + 5u], cameraTable[base + 9u]),
    vec3f(cameraTable[base + 2u], cameraTable[base + 6u], cameraTable[base + 10u])
  );
  view.translation = vec3f(cameraTable[base + 3u], cameraTable[base + 7u], cameraTable[base + 11u]);
  view.focal = vec2f(cameraTable[base + 12u], cameraTable[base + 13u]);
  view.principal = vec2f(cameraTable[base + 14u], cameraTable[base + 15u]);
  view.size = vec2u(u32(cameraTable[base + 26u]), u32(cameraTable[base + 27u]));
  return view;
}

// Working-grid pixel index of an ego-frame point, or -1 when it is behind the camera or outside.
struct RigProjection {
  pixel: i32,
  depth: f32
}

fn projectToRigCamera(view: RigCamera, camera: u32, point: vec3f) -> RigProjection {
  let position = view.rotation * point + view.translation;
  var projection = RigProjection(-1, position.z);
  if (position.z > 0.5) {
    let pixel = vec2i(floor(view.focal * position.xy / position.z + view.principal + 0.5));
    if (pixel.x >= 0 && pixel.y >= 0 && pixel.x < i32(view.size.x) && pixel.y < i32(view.size.y)) {
      projection.pixel = i32(camera * WORK_PIXELS + u32(pixel.y) * view.size.x + u32(pixel.x));
    }
  }
  return projection;
}
`;
}
