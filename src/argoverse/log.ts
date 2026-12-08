// Reader for one Argoverse 2 Sensor log: calibration, ego poses, annotations, LiDAR sweeps and
// ring-camera frames. Tables are LZ4-compressed Feather (Arrow IPC), read through loaders.gl.
//
// Frames: the ego frame is x forward, y left, z up, in metres, with its origin at the rear axle.
// Camera frames are x right, y down, z forward. The city frame is a per-city metric frame; the
// log's first ego position is subtracted to give a local frame that survives float32.

import {load} from '@loaders.gl/core';
import {ImageLoader} from '@loaders.gl/images/image';
import {ArrowLoader} from '@loaders.gl/tables/arrow';
import {tableFromIPC, type Table} from 'apache-arrow';
import {
  composePoseRecords,
  invertPoseRecord,
  quaternionToRotation
} from '@luma-contributors/analysis/analysis-core';
import {readOnlineMapLaserNumbers} from '../stages/online-map-lidar';
import {widenHalfFloats} from './half-float';

/** Row-major 3 × 4 rigid transform `[R | t]`, the toolkit's pose record, in float64. */
export type Pose = Float64Array;

export const RING_CAMERA_NAMES = [
  'ring_front_center',
  'ring_front_left',
  'ring_front_right',
  'ring_side_left',
  'ring_side_right',
  'ring_rear_left',
  'ring_rear_right'
] as const;
export type RingCameraName = (typeof RING_CAMERA_NAMES)[number];

export type CameraCalibration = {
  name: string;
  /** Full-resolution sensor size in pixels. */
  width: number;
  height: number;
  /** Pinhole intrinsics in full-resolution pixels, with integer pixel centres. */
  focalLengthX: number;
  focalLengthY: number;
  principalPointX: number;
  principalPointY: number;
  /** Radial distortion coefficients k1, k2 and k3. Argoverse 2 has no tangential terms. */
  radialDistortion: readonly [number, number, number];
  cameraToEgo: Pose;
};

export type ObjectAnnotation = {
  trackId: string;
  category: string;
  /** Length along the box x axis, width along y, height along z, in metres. */
  size: readonly [number, number, number];
  /** Box frame to the ego frame at the annotated sweep. */
  boxToEgo: Pose;
  interiorPointCount: number;
};

export type LidarSweep = {
  timestampNanoseconds: bigint;
  pointCount: number;
  /** Packed xyz in the ego frame at the sweep reference time, in metres. */
  positions: Float32Array;
  intensities: Uint8Array;
  laserNumbers?: Uint8Array;
};

export type LogManifest = {
  dataset: string;
  license: string;
  attribution: string;
  logId: string;
  source: string;
  sweeps: string[];
  cameras: Record<string, string[]>;
  mapArchive: string | null;
  /**
   * '.arrow' when `npm run convert-data` has written uncompressed Arrow IPC copies beside the
   * LZ4 Feather tables. Absent on older mirrors, which are read from the Feather files.
   */
  tableExtension?: '.arrow';
};

function makePose(
  quaternionWXYZ: readonly [number, number, number, number],
  translation: readonly [number, number, number]
): Pose {
  const [w, x, y, z] = quaternionWXYZ;
  const rotation = quaternionToRotation([x, y, z, w]);
  return Float64Array.of(
    rotation[0], rotation[1], rotation[2], translation[0],
    rotation[3], rotation[4], rotation[5], translation[1],
    rotation[6], rotation[7], rotation[8], translation[2]
  );
}

function getColumn(table: Table, name: string) {
  const column = table.getChild(name);
  if (!column) throw new Error(`Argoverse table is missing column ${name}`);
  return column;
}

function getNumbers(table: Table, name: string): Float64Array {
  const column = getColumn(table, name);
  const values = new Float64Array(table.numRows);
  for (let row = 0; row < values.length; row++) values[row] = Number(column.get(row));
  return values;
}

function getTimestamps(table: Table, name: string): BigInt64Array {
  const column = getColumn(table, name);
  const values = new BigInt64Array(table.numRows);
  for (let row = 0; row < values.length; row++) values[row] = BigInt(column.get(row));
  return values;
}

function getPoses(table: Table): Pose[] {
  const [qw, qx, qy, qz, tx, ty, tz] = ['qw', 'qx', 'qy', 'qz', 'tx_m', 'ty_m', 'tz_m'].map(
    name => getNumbers(table, name)
  );
  return Array.from({length: table.numRows}, (_, row) =>
    makePose([qw[row], qx[row], qy[row], qz[row]], [tx[row], ty[row], tz[row]])
  );
}

/** Index of the entry nearest to `target` in an ascending list. */
function findNearestIndex(sorted: BigInt64Array | readonly bigint[], target: bigint): number {
  let low = 0;
  let high = sorted.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (sorted[middle] < target) low = middle + 1;
    else high = middle;
  }
  if (low > 0 && target - sorted[low - 1] <= sorted[low] - target) return low - 1;
  return low;
}

/**
 * Reads one table, named by its path with the `.feather` extension. The uncompressed copy skips
 * JavaScript LZ4 decompression on the main thread (about 90 ms per LiDAR sweep in Chromium).
 */
async function loadTable(base: string, featherPath: string, extension: LogManifest['tableExtension']): Promise<Table> {
  if (extension === '.arrow') {
    const url = base + featherPath.replace(/\.feather$/, extension);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Argoverse table ${url} failed with HTTP ${response.status}`);
    return tableFromIPC(new Uint8Array(await response.arrayBuffer()));
  }
  return (await load(base + featherPath, ArrowLoader, {worker: false})) as unknown as Table;
}

export class ArgoverseLog {
  readonly sweepTimestamps: readonly bigint[];
  private readonly cameraTimestamps = new Map<string, readonly bigint[]>();
  private readonly calibrations = new Map<string, CameraCalibration>();
  private readonly annotationRows = new Map<bigint, ObjectAnnotation[]>();

  /** City-frame position subtracted from every pose to form the local frame. */
  readonly localOrigin: readonly [number, number, number];

  static async open(baseUrl: string): Promise<ArgoverseLog> {
    const base = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    const response = await fetch(`${base}manifest.json`);
    if (!response.ok) {
      throw new Error(
        `No Argoverse mirror at ${base} (HTTP ${response.status}). Run "npm run fetch-data" first.`
      );
    }
    const manifest = (await response.json()) as LogManifest;
    const [intrinsics, extrinsics, poses, annotations] = await Promise.all(
      [
        'calibration/intrinsics.feather',
        'calibration/egovehicle_SE3_sensor.feather',
        'city_SE3_egovehicle.feather',
        'annotations.feather'
      ].map(name => loadTable(base, name, manifest.tableExtension))
    );
    return new ArgoverseLog(base, manifest, intrinsics, extrinsics, poses, annotations);
  }

  readonly manifest: LogManifest;
  private readonly base: string;
  private readonly poseTimestamps: BigInt64Array;
  private readonly egoToCity: Pose[];
  private readonly sensorToEgo = new Map<string, Pose>();

  private constructor(
    base: string,
    manifest: LogManifest,
    intrinsics: Table,
    extrinsics: Table,
    poses: Table,
    annotations: Table
  ) {
    this.base = base;
    this.manifest = manifest;
    this.sweepTimestamps = manifest.sweeps.map(BigInt);
    for (const [name, stamps] of Object.entries(manifest.cameras)) {
      this.cameraTimestamps.set(name, stamps.map(BigInt));
    }

    this.poseTimestamps = getTimestamps(poses, 'timestamp_ns');
    this.egoToCity = getPoses(poses);
    const first = this.getEgoToCity(this.sweepTimestamps[0]);
    this.localOrigin = [first[3], first[7], first[11]];

    const {sensorToEgo} = this;
    const sensorNames = getColumn(extrinsics, 'sensor_name');
    for (const [row, pose] of getPoses(extrinsics).entries()) {
      sensorToEgo.set(String(sensorNames.get(row)), pose);
    }
    const cameraNames = getColumn(intrinsics, 'sensor_name');
    const column = (name: string) => getNumbers(intrinsics, name);
    const [fx, fy, cx, cy, k1, k2, k3, height, width] = [
      'fx_px', 'fy_px', 'cx_px', 'cy_px', 'k1', 'k2', 'k3', 'height_px', 'width_px'
    ].map(column);
    for (let row = 0; row < intrinsics.numRows; row++) {
      const name = String(cameraNames.get(row));
      const cameraToEgo = sensorToEgo.get(name);
      if (!cameraToEgo) throw new Error(`Camera ${name} has no extrinsic calibration`);
      this.calibrations.set(name, {
        name,
        width: width[row],
        height: height[row],
        focalLengthX: fx[row],
        focalLengthY: fy[row],
        principalPointX: cx[row],
        principalPointY: cy[row],
        radialDistortion: [k1[row], k2[row], k3[row]],
        cameraToEgo
      });
    }

    const stamps = getTimestamps(annotations, 'timestamp_ns');
    const trackIds = getColumn(annotations, 'track_uuid');
    const categories = getColumn(annotations, 'category');
    const [length, boxWidth, boxHeight, interior] = [
      'length_m', 'width_m', 'height_m', 'num_interior_pts'
    ].map(name => getNumbers(annotations, name));
    for (const [row, boxToEgo] of getPoses(annotations).entries()) {
      let rows = this.annotationRows.get(stamps[row]);
      if (!rows) this.annotationRows.set(stamps[row], (rows = []));
      rows.push({
        trackId: String(trackIds.get(row)),
        category: String(categories.get(row)),
        size: [length[row], boxWidth[row], boxHeight[row]],
        boxToEgo,
        interiorPointCount: interior[row]
      });
    }
  }

  get sweepCount(): number {
    return this.sweepTimestamps.length;
  }

  /** Seconds from the first mirrored sweep. */
  getSeconds(timestampNanoseconds: bigint): number {
    return Number(timestampNanoseconds - this.sweepTimestamps[0]) / 1e9;
  }

  getCalibration(camera: string): CameraCalibration {
    const calibration = this.calibrations.get(camera);
    if (!calibration) throw new Error(`Unknown camera ${camera}`);
    return calibration;
  }

  getLidarOrigin(sensor = 'up_lidar'): readonly [number, number, number] {
    const pose = this.sensorToEgo.get(sensor);
    if (!pose) throw new Error(`LiDAR sensor ${sensor} has no extrinsic calibration`);
    return [pose[3], pose[7], pose[11]];
  }

  /** Ego pose in the city frame at the pose sample nearest to the timestamp. */
  getEgoToCity(timestampNanoseconds: bigint): Pose {
    return this.egoToCity[findNearestIndex(this.poseTimestamps, timestampNanoseconds)];
  }

  /** Ego pose in the local frame: the city frame with {@link localOrigin} subtracted. */
  getEgoToLocal(timestampNanoseconds: bigint): Pose {
    const pose = Float64Array.from(this.getEgoToCity(timestampNanoseconds));
    pose[3] -= this.localOrigin[0];
    pose[7] -= this.localOrigin[1];
    pose[11] -= this.localOrigin[2];
    return pose;
  }

  /** Timestamp of the camera capture nearest to a sweep's reference time. */
  getCameraTimestamp(camera: string, sweepIndex: number): bigint {
    const stamps = this.cameraTimestamps.get(camera);
    if (!stamps?.length) throw new Error(`The mirror holds no frames for camera ${camera}`);
    return stamps[findNearestIndex(stamps, this.sweepTimestamps[sweepIndex])];
  }

  /**
   * Camera frame at its own capture time to the ego frame at another time. The two differ by up
   * to half a camera period, so the ego motion in between is composed through the city frame.
   */
  getCameraToEgoAt(camera: string, cameraTimestamp: bigint, egoTimestamp: bigint): Pose {
    const cameraToCity = composePoseRecords(
      this.getCalibration(camera).cameraToEgo,
      this.getEgoToCity(cameraTimestamp)
    );
    return composePoseRecords(cameraToCity, invertPoseRecord(this.getEgoToCity(egoTimestamp)));
  }

  getAnnotations(sweepIndex: number): readonly ObjectAnnotation[] {
    return this.annotationRows.get(this.sweepTimestamps[sweepIndex]) ?? [];
  }

  async loadSweep(sweepIndex: number): Promise<LidarSweep> {
    const timestampNanoseconds = this.sweepTimestamps[sweepIndex];
    const table = await loadTable(this.base, `sensors/lidar/${timestampNanoseconds}.feather`, this.manifest.tableExtension);
    const positions = new Float32Array(table.numRows * 3);
    const intensities = new Uint8Array(table.numRows);
    for (const [axis, name] of ['x', 'y', 'z'].entries()) {
      let row = 0;
      for (const chunk of getColumn(table, name).data) {
        const words = chunk.values as Uint16Array;
        widenHalfFloats(words.subarray(0, chunk.length), positions, row * 3 + axis, 3);
        row += chunk.length;
      }
    }
    let row = 0;
    for (const chunk of getColumn(table, 'intensity').data) {
      intensities.set((chunk.values as Uint8Array).subarray(0, chunk.length), row);
      row += chunk.length;
    }
    const laserNumbers = readOnlineMapLaserNumbers(table, table.numRows);
    return {timestampNanoseconds, pointCount: table.numRows, positions, intensities, ...(laserNumbers ? {laserNumbers} : {})};
  }

  /** Decodes one camera frame, resampled to the given size during decode. */
  async loadImage(
    camera: string,
    timestampNanoseconds: bigint,
    size: {width: number; height: number}
  ): Promise<ImageBitmap> {
    const url = `${this.base}sensors/cameras/${camera}/${timestampNanoseconds}.jpg`;
    return (await load(url, ImageLoader, {
      imagebitmap: {
        resizeWidth: size.width,
        resizeHeight: size.height,
        resizeQuality: 'high',
        premultiplyAlpha: 'none',
        colorSpaceConversion: 'none'
      }
    })) as ImageBitmap;
  }

  async loadMap(): Promise<unknown | null> {
    if (!this.manifest.mapArchive) return null;
    const response = await fetch(this.base + this.manifest.mapArchive);
    return response.ok ? response.json() : null;
  }
}
