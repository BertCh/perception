// The resident perception pipeline. Everything between the decoded sensor frames and the pixels on
// screen stays in GPU storage columns: rectified images, depth, occupancy and the drawn cloud.
//
// Stage "observe" is this demo's own kernels (lens rectification, LiDAR projection). Stage
// "camera-depth" is motion stereo from the ring cameras alone (see camera-depth.ts). Each "map"
// stage is the toolkit's bird's-eye-view fusion, run once per depth source on the same rig.
// Stage "evaluate" scores camera depth against LiDAR depth and runs only when asked.

import {Buffer, Texture, type Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  invertPoseRecord,
  packGPUFrameStamp,
  packGPUPoseRecord
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUImagePlaneSweepDepth,
  GPUPerceptionMetrics,
  GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH,
  getGPUBirdsEyeViewFusionParameterValues,
  getGPUImagePlaneSweepDepthParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import type {LidarSweep, Pose} from '../argoverse/log';
import {packOnlineMapReflectance} from '../stages/online-map-lidar';
import {addKernel, GPUResources, rasterBand, readColumn, StageGraph, type Column} from '../gpu/resources';
import {MAP_GRID, addBirdsEyeMap, type MapColumns} from './birds-eye-map';
import {
  CameraDepthHistory,
  DEFAULT_CAMERA_DEPTH_SETTINGS,
  EXTRINSIC_WORDS,
  INTRINSIC_WORDS,
  AGREE_BODY,
  MERGE_SWEEPS_BODY,
  getAgreementWGSL,
  getCameraDepthWGSL,
  getCameraToLocal,
  getHistoryLength,
  getSweepIntrinsics,
  getViewCount,
  validateCameraDepthSettings,
  type CameraDepthSettings
} from './camera-depth';
import {
  CAMERA_TABLE_STRIDE,
  DECODE_PIXELS,
  WORK_PIXELS,
  getCameraTableWGSL,
  packCameraTablePose,
  packCameraTableRow,
  type RigCamera
} from './rig';

/** LiDAR returns the pipeline keeps per sweep. An Argoverse 2 sweep holds about 95,000. */
export const POINT_CAPACITY = 131072;

export {MAP, MAP_CELLS, MAP_GRID, type MapColumns} from './birds-eye-map';
/**
 * Obstacle band in ego-frame z. The ego origin sits on the rear axle, about 0.35 m above the road,
 * so the band runs from 0.35 m to 1.15 m above the ground under the car. It must stay below the
 * ring cameras (ego z about 1.5 m): fusion casts a free vote in every cell whose band prism a ray
 * crosses before its return, so with a band reaching above the cameras, every ray passing over a
 * car or pedestrian to something farther cleared that object's cells. Measured on 9 real frames
 * against the annotations (LiDAR map): [-0.05, 2.15] marked 19 of 61 objects occupied, [0, 0.8]
 * marks 56 of 61 with 93% of occupied road cells inside an annotated box ([-0.05, 1.0] 84%,
 * [0.1, 0.9] 84%, [0, 0.5] 89% with more unannotated clutter). The band is flat in the ego frame,
 * so on slopes it tilts off the ground at range.
 */
export const OBSTACLE_BAND = {minimumHeight: 0, maximumHeight: 0.8} as const;

const IDENTITY_POSE = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
const INFINITY_BITS = '0x7f800000u';

export type FrameInputs = {
  frameIndex: number;
  timestampNanoseconds: bigint;
  sweep: LidarSweep;
  /** One decoded frame per rig camera, at the camera's decode size. */
  images: readonly ImageBitmap[];
  /** Ego frame at the sweep reference time to the local frame. */
  egoToLocal: Pose;
  /** Each camera at its own capture time to the ego frame at the sweep reference time. */
  cameraToEgo: readonly Pose[];
};

export type MapStatus = {complete: boolean; invalidCount: number};

/** Camera depth scored against LiDAR depth on one camera's working grid. */
export type DepthMetrics = {
  camera: string;
  /** Mean of |camera - lidar| / lidar. */
  absoluteRelative: number;
  /** Root-mean-square error in metres. */
  rootMeanSquare: number;
  /** Fraction of pixels whose larger-to-smaller depth ratio is below 1.25. */
  deltaBelow125: number;
  /** Applied scale: always one, since camera depth is metric. */
  scale: number;
  /** Pixels where both depths are valid. */
  validCount: number;
  /** Whether the summary is defined: false when no pixel pairs up. */
  valid: boolean;
};

export class PerceptionPipeline {
  readonly device: Device;
  readonly rig: readonly RigCamera[];
  readonly cameraDepthSettings: CameraDepthSettings;
  readonly columns: ReturnType<PerceptionPipeline['makeColumns']>;
  readonly lidarMap: MapColumns;
  readonly cameraMap: MapColumns;

  private readonly resources: GPUResources;
  private readonly textures: Texture[];
  private readonly cameraTable: Float32Array;
  private readonly graphs = new Map<string, CompiledGPUCommandGraph<undefined>>();
  private readonly history: CameraDepthHistory;
  private readonly evaluation: CompiledGPUCommandGraph<undefined>;
  private mapReset = true;
  private reflectanceUpload?: {resources: GPUResources; words: Uint32Array};

  constructor(
    device: Device,
    rig: readonly RigCamera[],
    cameraDepthSettings: CameraDepthSettings = DEFAULT_CAMERA_DEPTH_SETTINGS
  ) {
    validateCameraDepthSettings(cameraDepthSettings);
    this.device = device;
    this.rig = rig;
    this.cameraDepthSettings = cameraDepthSettings;
    this.history = new CameraDepthHistory(cameraDepthSettings, rig.length);
    this.resources = new GPUResources(device);
    this.cameraTable = new Float32Array(rig.length * CAMERA_TABLE_STRIDE);
    for (const camera of rig) packCameraTableRow(camera, this.cameraTable);
    this.textures = rig.map(camera =>
      device.createTexture({
        id: `${camera.name}-decoded`,
        format: 'rgba8unorm',
        width: camera.decodeWidth,
        height: camera.decodeHeight,
        usage: Texture.COPY_DST | Texture.COPY_SRC | Texture.RENDER
      })
    );
    try {
      this.columns = this.makeColumns();
      this.buildObserve();
      this.lidarMap = this.buildMap('lidar', this.columns.lidarDepth, this.columns.lidarValidity);
      this.buildCameraDepth();
      this.cameraMap = this.buildMap(
        'camera',
        this.columns.cameraDepth,
        this.columns.cameraDepthValidity
      );
      this.evaluation = this.buildEvaluation();
    } catch (error) {
      this.destroy();
      throw error;
    }
  }

  destroy(): void {
    this.disableLidarReflectance();
    this.resources.destroy();
    for (const texture of this.textures) texture.destroy();
  }

  /** Clears state that persists across frames: map history and camera-depth frame history. */
  reset(): void {
    this.mapReset = true;
    this.history.reset();
  }

  enableLidarReflectance(): Column<'uint32'> {
    if (this.columns.lidarReflectance) return this.columns.lidarReflectance;
    const resources = new GPUResources(this.device);
    const words = new Uint32Array(Math.ceil(POINT_CAPACITY / 2));
    const column = resources.column('lidar-reflectance', 'uint32', words.length);
    this.reflectanceUpload = {resources, words};
    this.columns.lidarReflectance = column;
    return column;
  }

  disableLidarReflectance(): void {
    this.reflectanceUpload?.resources.destroy();
    this.reflectanceUpload = undefined;
    this.columns.lidarReflectance = undefined;
  }

  /** Copies one synchronized sensor frame into the resident input columns. */
  upload(frame: FrameInputs): void {
    const {columns, rig} = this;
    const pointCount = Math.min(frame.sweep.pointCount, POINT_CAPACITY);
    columns.points.buffer.write(frame.sweep.positions.subarray(0, pointCount * 3));
    columns.pointCount.buffer.write(Uint32Array.of(pointCount));
    if (columns.lidarReflectance && this.reflectanceUpload && pointCount > 0) {
      const {words} = this.reflectanceUpload;
      packOnlineMapReflectance(words, frame.sweep, pointCount);
      columns.lidarReflectance.buffer.write(words.subarray(0, Math.ceil(pointCount / 2)));
    }
    columns.frameTable.buffer.write(Float32Array.from(frame.egoToLocal));

    const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
    const cameraToRig = new Float32Array(rig.length * poseWords);
    for (const camera of rig) {
      const cameraToEgo = frame.cameraToEgo[camera.index];
      packCameraTablePose(camera, invertPoseRecord(cameraToEgo), this.cameraTable);
      cameraToRig.set(packGPUPoseRecord(cameraToEgo, camera.name), camera.index * poseWords);
    }
    columns.cameraTable.buffer.write(this.cameraTable);
    columns.cameraToRig.buffer.write(cameraToRig);
    columns.frameStamp.buffer.write(
      packGPUFrameStamp({
        frameIndex: frame.frameIndex,
        timestampMicroseconds: frame.timestampNanoseconds / 1000n
      })
    );
    columns.mapParameters.buffer.write(
      getGPUBirdsEyeViewFusionParameterValues({
        grid: MAP_GRID,
        ...OBSTACLE_BAND,
        reset: this.mapReset
      })
    );
    this.mapReset = false;

    // Motion stereo: ring slots and relative poses of each camera's earlier frames. Until the
    // history holds every source frame, the sweeps' input certificate keeps them unresolved.
    const {slots, extrinsics, ready} = this.history.advance(
      frame.frameIndex,
      rig.map(camera => getCameraToLocal(frame.cameraToEgo[camera.index], frame.egoToLocal))
    );
    columns.sweepSlots.buffer.write(slots);
    columns.sweepExtrinsics.buffer.write(extrinsics);
    columns.sweepReady.buffer.write(new Uint32Array(rig.length).fill(ready ? 1 : 0));

    // Decoded frames go bitmap -> texture -> storage column without visiting the CPU.
    const encoder = this.device.createCommandEncoder({id: 'upload-camera-frames'});
    try {
      for (const camera of rig) {
        const texture = this.textures[camera.index];
        texture.copyExternalImage({image: frame.images[camera.index]});
        encoder.copyTextureToBuffer({
          sourceTexture: texture,
          destinationBuffer: columns.sourcePixels.buffer,
          byteOffset: camera.index * DECODE_PIXELS * 4,
          bytesPerRow: camera.decodeWidth * 4,
          rowsPerImage: camera.decodeHeight
        });
      }
      this.device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }

  /** Submits every stage for the uploaded frame. */
  run(): void {
    for (const [id, graph] of this.graphs) this.resources.submit(graph, id);
  }

  async readMapStatus(map: MapColumns): Promise<MapStatus> {
    const [complete, invalidCount] = await Promise.all([
      readColumn(map.complete),
      readColumn(map.invalidCount)
    ]);
    return {
      complete: complete.getUint32(0, true) === 1,
      invalidCount: invalidCount.getUint32(0, true)
    };
  }

  /**
   * Scores the current camera depth against the current LiDAR depth, per camera, on the GPU, and
   * reads back the summaries. Pixels count only where both depths are valid.
   */
  async readDepthMetrics(): Promise<DepthMetrics[]> {
    this.resources.submit(this.evaluation, 'evaluate');
    const {depthMetrics, depthMetricCount, depthMetricValidity} = this.columns;
    const [metrics, counts, validity] = await Promise.all([
      readColumn(depthMetrics),
      readColumn(depthMetricCount),
      readColumn(depthMetricValidity)
    ]);
    return this.rig.map(camera => {
      const value = (component: number) => metrics.getFloat32((camera.index * 4 + component) * 4, true);
      return {
        camera: camera.name,
        absoluteRelative: value(0),
        rootMeanSquare: value(1),
        deltaBelow125: value(2),
        scale: value(3),
        validCount: counts.getUint32(camera.index * 4, true),
        valid: validity.getUint32(camera.index * 4, true) !== 0
      };
    });
  }

  private makeColumns() {
    const column = this.resources.column.bind(this.resources);
    const cameraCount = this.rig.length;
    const allPixels = cameraCount * WORK_PIXELS;
    const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
    const {wordCount: pinholeWords} = GPU_PINHOLE_RECORD_LAYOUT;
    const settings = this.cameraDepthSettings;
    const viewCount = getViewCount(settings);
    const passCount = settings.ranges.length;
    const sweepPixels = passCount * allPixels;
    return {
      // Sensor inputs.
      sourcePixels: column('decoded-camera-pixels', 'uint32', cameraCount * DECODE_PIXELS),
      points: column('lidar-points-ego', 'float32x3', POINT_CAPACITY),
      pointCount: column('lidar-point-count', 'uint32', 1),
      lidarReflectance: undefined as Column<'uint32'> | undefined,
      // Calibration and frame placement.
      cameraTable: column('camera-table', 'float32', cameraCount * CAMERA_TABLE_STRIDE),
      frameTable: column('ego-to-local', 'float32', poseWords),
      intrinsics: column(
        'rectified-intrinsics',
        'float32',
        cameraCount * pinholeWords,
        Float32Array.from(this.rig.flatMap(camera => [...camera.intrinsics]))
      ),
      cameraToRig: column('camera-to-rig', 'float32', cameraCount * poseWords),
      rigToWorld: column('rig-to-map', 'float32', poseWords, IDENTITY_POSE),
      cameraAvailability: column(
        'camera-availability',
        'uint32',
        cameraCount,
        new Uint32Array(cameraCount).fill(1)
      ),
      frameStamp: column('rig-frame-stamp', 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
      mapParameters: column('map-placement', 'uint32', GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH),
      // Rectified working images.
      rgb: column('rectified-rgb', 'uint32', allPixels),
      luminance: column('rectified-luminance', 'float32', allPixels),
      // LiDAR seen through each camera.
      lidarDepthBits: column('lidar-depth-bits', 'uint32', allPixels),
      lidarDepth: column('lidar-axial-depth', 'float32', allPixels),
      lidarValidity: column('lidar-depth-validity', 'uint32', allPixels),
      // Motion stereo. Each camera's sweep reads its views as one packed band, view-major.
      luminanceHistory: column(
        'luminance-history',
        'float32',
        cameraCount * getHistoryLength(settings) * WORK_PIXELS
      ),
      sweepSlots: column('sweep-history-slots', 'uint32', viewCount),
      sweepImages: column('sweep-images', 'float32', cameraCount * viewCount * WORK_PIXELS),
      sweepIntrinsics: column(
        'sweep-intrinsics',
        'float32',
        cameraCount * viewCount * INTRINSIC_WORDS,
        Float32Array.from(this.rig.flatMap(camera => [...getSweepIntrinsics(camera, viewCount)]))
      ),
      sweepExtrinsics: column('sweep-extrinsics', 'float32', cameraCount * viewCount * EXTRINSIC_WORDS),
      sweepReady: column('sweep-ready', 'uint32', cameraCount),
      sweepParameters: column(
        'sweep-parameters',
        'float32',
        passCount * 3,
        Float32Array.from(
          settings.ranges.flatMap(range => [
            ...getGPUImagePlaneSweepDepthParameterValues({
              ...range,
              maximumPhotometricError: settings.maximumPhotometricError
            })
          ])
        )
      ),
      // Raw sweep outputs, pass-major then camera-major.
      sweepDepth: column('sweep-depth', 'float32', sweepPixels),
      sweepPlane: column('sweep-selected-plane', 'uint32', sweepPixels),
      sweepSupport: column('sweep-support', 'uint32', sweepPixels),
      sweepAmbiguity: column('sweep-ambiguity', 'float32', sweepPixels),
      sweepValidity: column('sweep-validity', 'uint32', sweepPixels),
      sweepComplete: column('sweep-complete', 'uint32', passCount * cameraCount),
      sweepApproximation: column('sweep-approximation', 'uint32', passCount * cameraCount),
      // Camera depth, in the same layout as the LiDAR depth.
      cameraDepth: column('camera-axial-depth', 'float32', allPixels),
      cameraDepthValidity: column('camera-depth-validity', 'uint32', allPixels),
      // Best match per pixel before the spatial consensus filter: depth, zero for none, and its
      // photometric cost (mean absolute luminance difference, 2 for none).
      cameraDepthCandidate: column('camera-depth-candidate', 'float32', allPixels),
      cameraDepthCost: column('camera-depth-cost', 'float32', allPixels),
      // Camera depth against LiDAR depth, one row per camera.
      depthMetrics: column('depth-metrics', 'float32x4', cameraCount),
      depthMetricCount: column('depth-metric-count', 'uint32', cameraCount),
      depthMetricValidity: column('depth-metric-validity', 'uint32', cameraCount),
      // The cloud deck.gl draws, in the local frame.
      cloudPositions: column('cloud-positions', 'float32x3', POINT_CAPACITY, undefined, Buffer.VERTEX),
      cloudColors: column('cloud-colors', 'uint32', POINT_CAPACITY, undefined, Buffer.VERTEX)
    };
  }

  private addStage(id: string, build: (graph: StageGraph) => void): void {
    const graph = new StageGraph(this.device, {id});
    build(graph);
    this.graphs.set(id, this.resources.compile(graph));
  }

  private buildObserve(): void {
    const columns = this.columns;
    const cameraCount = this.rig.length;
    const allPixels = cameraCount * WORK_PIXELS;
    const cameraWGSL = getCameraTableWGSL(cameraCount);

    this.addStage('observe', graph => {
      // Undo the radial lens distortion while resampling the decoded frame to the working grid.
      addKernel(graph, {
        id: 'rectify-cameras',
        invocationCount: allPixels,
        bindings: [
          ['cameraTable', columns.cameraTable],
          ['sourcePixels', columns.sourcePixels],
          ['rgb', columns.rgb, 'write'],
          ['luminance', columns.luminance, 'write']
        ],
        declarations: cameraWGSL,
        body: /* wgsl */ `
        let camera = index / WORK_PIXELS;
        let base = camera * CAMERA_STRIDE;
        let view = loadRigCamera(camera);
        let local = index % WORK_PIXELS;
        let pixel = vec2f(f32(local % view.size.x), f32(local / view.size.x));
        let ray = (pixel - view.principal) / view.focal;
        let radius = dot(ray, ray);
        let radial = 1.0 + radius * (cameraTable[base + 20u] +
          radius * (cameraTable[base + 21u] + radius * cameraTable[base + 22u]));
        let sensor = ray * radial * vec2f(cameraTable[base + 16u], cameraTable[base + 17u]) +
          vec2f(cameraTable[base + 18u], cameraTable[base + 19u]);
        let decodeSize = vec2f(cameraTable[base + 28u], cameraTable[base + 29u]);
        let decodeScale = vec2f(cameraTable[base + 24u], cameraTable[base + 25u]);
        let sample = clamp((sensor + 0.5) * decodeScale - 0.5, vec2f(0.0), decodeSize - 1.0);
        let corner = vec2u(floor(sample));
        let next = min(corner + vec2u(1u), vec2u(decodeSize) - vec2u(1u));
        let weight = sample - floor(sample);
        let rowStride = u32(decodeSize.x);
        let origin = camera * DECODE_PIXELS;
        let top = mix(
          unpack4x8unorm(sourcePixels[origin + corner.y * rowStride + corner.x]),
          unpack4x8unorm(sourcePixels[origin + corner.y * rowStride + next.x]), weight.x);
        let bottom = mix(
          unpack4x8unorm(sourcePixels[origin + next.y * rowStride + corner.x]),
          unpack4x8unorm(sourcePixels[origin + next.y * rowStride + next.x]), weight.x);
        let color = mix(top, bottom, weight.y).rgb;
        rgb[index] = pack4x8unorm(vec4f(color, 1.0));
        luminance[index] = dot(color, vec3f(0.299, 0.587, 0.114));
      `
      });

      // LiDAR as a depth sensor seen through each camera: nearest return per working pixel.
      addKernel(graph, {
        id: 'clear-lidar-depth',
        invocationCount: allPixels,
        bindings: [['depthBits', columns.lidarDepthBits, 'write']],
        body: `depthBits[index] = ${INFINITY_BITS};`
      });
      addKernel(graph, {
        id: 'project-lidar',
        invocationCount: POINT_CAPACITY,
        bindings: [
          ['cameraTable', columns.cameraTable],
          ['points', columns.points],
          ['pointCount', columns.pointCount],
          ['depthBits', columns.lidarDepthBits, 'atomic']
        ],
        declarations: cameraWGSL,
        body: /* wgsl */ `
        if (index < pointCount[0]) {
          let point = vec3f(points[3u * index], points[3u * index + 1u], points[3u * index + 2u]);
          for (var camera = 0u; camera < CAMERA_COUNT; camera++) {
            let projection = projectToRigCamera(loadRigCamera(camera), camera, point);
            if (projection.pixel >= 0) {
              // Positive float32 values order like their bit patterns.
              atomicMin(&depthBits[u32(projection.pixel)], bitcast<u32>(projection.depth));
            }
          }
        }
      `
      });
      addKernel(graph, {
        id: 'resolve-lidar-depth',
        invocationCount: allPixels,
        bindings: [
          ['cameraTable', columns.cameraTable],
          ['depthBits', columns.lidarDepthBits],
          ['depth', columns.lidarDepth, 'write'],
          ['validity', columns.lidarValidity, 'write']
        ],
        declarations: cameraWGSL,
        body: /* wgsl */ `
        let bits = depthBits[index];
        let value = bitcast<f32>(bits);
        var visible = bits != ${INFINITY_BITS};
        if (visible) {
          // The LiDAR sits above the cameras, so it sees over nearby objects. A return with a
          // much nearer neighbour was seen through a gap between scan lines: drop it.
          let camera = index / WORK_PIXELS;
          let size = vec2i(loadRigCamera(camera).size);
          let local = i32(index % WORK_PIXELS);
          let pixel = vec2i(local % size.x, local / size.x);
          for (var dy = -2; dy <= 2; dy++) {
            for (var dx = -2; dx <= 2; dx++) {
              let other = pixel + vec2i(dx, dy);
              if (other.x >= 0 && other.y >= 0 && other.x < size.x && other.y < size.y) {
                let otherBits = depthBits[camera * WORK_PIXELS + u32(other.y * size.x + other.x)];
                if (otherBits != ${INFINITY_BITS} && bitcast<f32>(otherBits) < 0.5 * value) {
                  visible = false;
                }
              }
            }
          }
        }
        depth[index] = select(0.0, value, visible);
        validity[index] = u32(visible);
      `
      });

      // The drawn cloud: local-frame positions, coloured from the camera that sees each return.
      addKernel(graph, {
        id: 'colour-cloud',
        invocationCount: POINT_CAPACITY,
        bindings: [
          ['cameraTable', columns.cameraTable],
          ['frameTable', columns.frameTable],
          ['points', columns.points],
          ['pointCount', columns.pointCount],
          ['rgb', columns.rgb],
          ['lidarDepth', columns.lidarDepth],
          ['positions', columns.cloudPositions, 'write'],
          ['colors', columns.cloudColors, 'write']
        ],
        declarations: cameraWGSL,
        body: /* wgsl */ `
        var position = vec3f(1e6);
        var color = 0u;
        if (index < pointCount[0]) {
          let point = vec3f(points[3u * index], points[3u * index + 1u], points[3u * index + 2u]);
          position = vec3f(
            dot(vec3f(frameTable[0], frameTable[1], frameTable[2]), point) + frameTable[3],
            dot(vec3f(frameTable[4], frameTable[5], frameTable[6]), point) + frameTable[7],
            dot(vec3f(frameTable[8], frameTable[9], frameTable[10]), point) + frameTable[11]
          );
          // Returns no camera sees keep a height ramp, so the whole sweep stays readable.
          let height = clamp((point.z + 0.4) / 6.0, 0.0, 1.0);
          color = pack4x8unorm(vec4f(mix(vec3f(0.16, 0.24, 0.36), vec3f(0.55, 0.66, 0.78), height), 1.0));
          for (var camera = 0u; camera < CAMERA_COUNT; camera++) {
            let projection = projectToRigCamera(loadRigCamera(camera), camera, point);
            if (projection.pixel >= 0) {
              let surface = lidarDepth[u32(projection.pixel)];
              if (surface > 0.0 && abs(surface - projection.depth) <= 0.05 * projection.depth + 0.1) {
                color = rgb[u32(projection.pixel)];
                break;
              }
            }
          }
        }
        positions[3u * index] = position.x;
        positions[3u * index + 1u] = position.y;
        positions[3u * index + 2u] = position.z;
        colors[index] = color;
      `
      });
    });
  }

  private buildCameraDepth(): void {
    const columns = this.columns;
    const settings = this.cameraDepthSettings;
    const cameraCount = this.rig.length;
    const allPixels = cameraCount * WORK_PIXELS;
    const viewCount = getViewCount(settings);
    const historyLength = getHistoryLength(settings);
    const robustCameraIndices = settings.radiometricRobust ? this.rig.map(camera => camera.index) : [];
    const wgsl = getCameraDepthWGSL(settings, cameraCount, robustCameraIndices);

    this.addStage('camera-depth', graph => {
      // Gather each camera's views into one packed band: the current frame, then earlier frames
      // from the luminance ring. Then file the current frame in the ring for later frames. The
      // ring slot is chosen on the CPU per upload, so a repeated run() rewrites the same slot.
      addKernel(graph, {
        id: 'gather-sweep-views',
        invocationCount: cameraCount * viewCount * WORK_PIXELS,
        bindings: [
          ['slots', columns.sweepSlots],
          ['luminance', columns.luminance],
          ['history', columns.luminanceHistory],
          ['images', columns.sweepImages, 'write']
        ],
        body: /* wgsl */ `
        let pixel = index % ${WORK_PIXELS}u;
        let view = (index / ${WORK_PIXELS}u) % ${viewCount}u;
        let camera = index / ${viewCount * WORK_PIXELS}u;
        if (view == 0u) {
          images[index] = luminance[camera * ${WORK_PIXELS}u + pixel];
        } else {
          images[index] = history[(camera * ${historyLength}u + slots[view]) * ${WORK_PIXELS}u + pixel];
        }
      `
      });
      addKernel(graph, {
        id: 'remember-luminance',
        invocationCount: allPixels,
        bindings: [
          ['slots', columns.sweepSlots],
          ['luminance', columns.luminance],
          ['history', columns.luminanceHistory, 'write']
        ],
        body: /* wgsl */ `
        let camera = index / ${WORK_PIXELS}u;
        let pixel = index % ${WORK_PIXELS}u;
        history[(camera * ${historyLength}u + slots[0]) * ${WORK_PIXELS}u + pixel] = luminance[index];
      `
      });

      // One sweep per camera and depth range. The grid is fixed per node, so the portrait front
      // camera simply gets nodes of its own shape.
      for (const [pass, range] of settings.ranges.entries()) {
        for (const camera of this.rig) {
          const slot = pass * cameraCount + camera.index;
          graph.add(
            new GPUImagePlaneSweepDepth({
              id: `sweep-${camera.name}-${range.minimumDepth}-${range.maximumDepth}m`,
              device: this.device,
              grid: {width: camera.width, height: camera.height},
              viewCount,
              planeCount: settings.planeCount,
              minimumSupport: settings.minimumSupport,
              image: rasterBand(
                'sweep-images',
                graph.view(columns.sweepImages, viewCount * WORK_PIXELS, camera.index * viewCount * WORK_PIXELS)
              ),
              intrinsics: graph.view(
                columns.sweepIntrinsics,
                viewCount * INTRINSIC_WORDS,
                camera.index * viewCount * INTRINSIC_WORDS
              ),
              extrinsics: graph.view(
                columns.sweepExtrinsics,
                viewCount * EXTRINSIC_WORDS,
                camera.index * viewCount * EXTRINSIC_WORDS
              ),
              parameters: graph.view(columns.sweepParameters, 3, pass * 3),
              inputStatus: {complete: graph.view(columns.sweepReady, 1, camera.index)},
              output: {
                depth: graph.view(columns.sweepDepth, WORK_PIXELS, slot * WORK_PIXELS),
                selectedPlane: graph.view(columns.sweepPlane, WORK_PIXELS, slot * WORK_PIXELS),
                support: graph.view(columns.sweepSupport, WORK_PIXELS, slot * WORK_PIXELS),
                ambiguity: graph.view(columns.sweepAmbiguity, WORK_PIXELS, slot * WORK_PIXELS),
                validity: graph.view(columns.sweepValidity, WORK_PIXELS, slot * WORK_PIXELS),
                status: {
                  complete: graph.view(columns.sweepComplete, 1, slot),
                  approximation: graph.view(columns.sweepApproximation, 1, slot)
                }
              }
            })
          );
        }
      }

      addKernel(graph, {
        id: 'merge-sweeps',
        invocationCount: allPixels,
        bindings: [
          ['cameraTable', columns.cameraTable],
          ['sweepImages', columns.sweepImages],
          ['sweepExtrinsics', columns.sweepExtrinsics],
          ['sweepDepth', columns.sweepDepth],
          ['sweepAmbiguity', columns.sweepAmbiguity],
          ['candidate', columns.cameraDepthCandidate, 'write'],
          ['cost', columns.cameraDepthCost, 'write']
        ],
        declarations: wgsl,
        body: MERGE_SWEEPS_BODY
      });
      addKernel(graph, {
        id: 'agree-camera-depth',
        invocationCount: allPixels,
        bindings: [
          ['cameraTable', columns.cameraTable],
          ['candidate', columns.cameraDepthCandidate],
          ['depth', columns.cameraDepth, 'write'],
          ['validity', columns.cameraDepthValidity, 'write']
        ],
        declarations: getAgreementWGSL(settings, cameraCount),
        body: AGREE_BODY
      });
    });
  }

  /** Per-camera depth metrics, camera against LiDAR. Compiled once, submitted on demand. */
  private buildEvaluation(): CompiledGPUCommandGraph<undefined> {
    const columns = this.columns;
    const graph = new StageGraph(this.device, {id: 'evaluate'});
    for (const camera of this.rig) {
      const band = (id: string, depth: Column<'float32'>, validity: Column<'uint32'>) =>
        rasterBand(
          id,
          graph.view(depth, WORK_PIXELS, camera.index * WORK_PIXELS),
          graph.view(validity, WORK_PIXELS, camera.index * WORK_PIXELS)
        );
      graph.add(
        new GPUPerceptionMetrics({
          id: `depth-metrics-${camera.name}`,
          metric: 'depth',
          // Camera depth is metric, so it is scored as is: no per-image scale fit.
          alignment: 'none',
          prediction: band('camera-depth', columns.cameraDepth, columns.cameraDepthValidity),
          reference: band('lidar-depth', columns.lidarDepth, columns.lidarValidity),
          output: {
            metrics: graph.view(columns.depthMetrics, 1, camera.index),
            validCount: graph.view(columns.depthMetricCount, 1, camera.index),
            validity: graph.view(columns.depthMetricValidity, 1, camera.index)
          }
        })
      );
    }
    return this.resources.compile(graph);
  }

  /** Adds one bird's-eye-view fusion over the rig for a per-camera depth source. */
  private buildMap(
    source: string,
    depth: Column<'float32'>,
    depthValidity: Column<'uint32'>
  ): MapColumns {
    let map: MapColumns | undefined;
    this.addStage(`map-${source}`, graph => {
      map = addBirdsEyeMap(graph, this.resources, {
        source,
        rig: this.rig,
        placement: this.columns,
        depth,
        depthValidity
      });
    });
    if (!map) throw new Error(`The ${source} map stage was not built`);
    return map;
  }
}
