// Camera scene flow on the current sweep, in current ego axes (x forward, y left, z up).
// GPURasterSceneFlow lifts backwards optical flow through the current and previous depths.
// The first camera is in current ego. The second is the previous camera placed in current ego
// using the inverse of the supplied current -> previous motion. Glue kernels pack that calibration,
// de-interleave optical flow, and negate the toolkit's displacement to obtain p_now - p_then.
// Capture-timed depth uses sweep interval / capture interval under constant velocity.
// Sweep-timed depth preserves metric displacement and requires close agreement between intervals.
// The pipeline's cameraToRig already bridges image capture time to sweep time with recorded poses,
// including when the ego-motion column for this stage comes from odometry.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURasterSceneFlow, GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH} from '@luma-contributors/analysis/raster-analysis';
import {addKernel, GPUResources, rasterBand, readColumn, StageGraph, type Column} from '../gpu/resources';
import {WORK_PIXELS} from '../perception/rig';
import {FLOW_VALID, type FlowCamera, type FlowColumns} from './flow';
import {
  SCENE_FLOW_INVERSE_EGO_WGSL, type SceneFlowEgoInput, type SceneFlowPoseSource
} from './scene-flow-ego-motion';

export type SceneFlowDepth = {depth: Column<'float32'>; validity: Column<'uint32'>};
export type SceneFlowDepthPoses = 'none' | 'recorded';
export type SceneFlowDepthTiming = 'capture' | 'sweep';
export type SceneFlowProvenance = {
  depthPoses: SceneFlowDepthPoses;
  compensationPoses: SceneFlowPoseSource;
};
export type SceneFlowEstimate = SceneFlowProvenance & {
  flow: Column<'float32x3'>;
  validity: Column<'uint32'>;
};

export type CameraSceneFlowInputs = {
  depth: SceneFlowDepth;
  opticalFlow: Pick<FlowColumns, 'flow' | 'validity'>;
  depthPoses: SceneFlowDepthPoses;
  /** Timing of the depth endpoints, independent of which poses estimated the depth. */
  depthTiming: SceneFlowDepthTiming;
  rig: readonly FlowCamera[];
  cameraToRig: Column<'float32'>;
  intrinsics: Column<'float32'>;
  egoMotion: SceneFlowEgoInput;
};

export const CAMERA_SCENE_FLOW_DEFAULTS = {
  near: 0.5, far: 200, maximumDepthDifference: 0.6,
  /** Bound the sweep-normalised motion along the previous viewing ray, across a depth jump. */
  maximumRayMotion: 1.5,
  opticalValidityBit: FLOW_VALID,
  /** Maximum relative capture-interval mismatch for sweep-timed depth. */
  sweepCaptureTolerance: 0.2
};
const PARAMETER_STRIDE = 64; // A 256-byte binding boundary per camera.

// Mirrors SCENE_FLOW_PARAMETER_LAYOUT in toolkit scene-flow/scene-flow-parameters.ts.
const LAYOUT = {
  firstCamera: 0, secondCamera: 15, focalLength: 0, principalPoint: 2,
  right: 4, down: 7, forward: 10, near: 13, far: 14, originDifference: 30,
  maximumDepthDifference: 33, visibilityDepthTolerance: 34
} as const;

export class CameraSceneFlowStage {
  readonly columns: SceneFlowEstimate;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly state: Column<'uint32'>;
  private readonly parameters: Column<'float32'>;
  private readonly captureScale: Column<'float32'>;
  private readonly depthTiming: SceneFlowDepthTiming;
  private readonly sweepCaptureTolerance: number;
  private pendingCaptureScale: Float32Array | null = null;
  private hasPrevious = false;

  constructor(device: Device, inputs: CameraSceneFlowInputs, settings: Partial<typeof CAMERA_SCENE_FLOW_DEFAULTS> = {}) {
    const {rig, depth, opticalFlow, cameraToRig, intrinsics, egoMotion} = inputs;
    const calibration = {...CAMERA_SCENE_FLOW_DEFAULTS, ...settings};
    const {near, far, maximumDepthDifference, maximumRayMotion, opticalValidityBit, sweepCaptureTolerance} = calibration;
    const pixels = rig.length * WORK_PIXELS;
    if (!rig.length || rig.some((camera, index) => camera.index !== index || camera.width * camera.height !== WORK_PIXELS) ||
        depth.depth.length !== pixels || depth.validity.length !== pixels || opticalFlow.flow.length !== 2 * pixels ||
        opticalFlow.validity.length !== pixels || cameraToRig.length !== 12 * rig.length ||
        intrinsics.length !== 4 * rig.length) {
      throw new Error('Camera scene flow needs camera-major working rasters and matching rig calibration');
    }
    if (![near, far, maximumDepthDifference, maximumRayMotion].every(value => Number.isFinite(Math.fround(value))) ||
        Math.fround(near) < 2 ** -126 || Math.fround(far) > 2 ** 126 ||
        Math.fround(far) <= Math.fround(near) || maximumDepthDifference < 0 || maximumRayMotion < 0 ||
        !Number.isInteger(opticalValidityBit) || opticalValidityBit <= 0 || opticalValidityBit > 0xffffffff) {
      throw new Error('Invalid scene-flow camera depth range');
    }
    if (!Number.isFinite(sweepCaptureTolerance) || sweepCaptureTolerance < 0) {
      throw new Error('Invalid scene-flow capture interval tolerance');
    }
    this.depthTiming = inputs.depthTiming;
    this.sweepCaptureTolerance = sweepCaptureTolerance;
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      this.state = column('camera-scene-flow-history-ready', 'uint32', 1);
      this.captureScale = column('camera-scene-flow-capture-scale', 'float32', rig.length);
      this.parameters = column('camera-scene-flow-calibration', 'float32', rig.length * PARAMETER_STRIDE);
      this.columns = {
        flow: column('camera-scene-flow', 'float32x3', pixels),
        validity: column('camera-scene-flow-validity', 'uint32', pixels),
        depthPoses: inputs.depthPoses,
        compensationPoses: egoMotion.poseSource
      };
      const previousDepth = column('camera-scene-flow-previous-depth', 'float32', pixels);
      const previousValidity = column('camera-scene-flow-previous-depth-validity', 'uint32', pixels);
      const previousCameraToRig = column('camera-scene-flow-previous-camera-to-rig', 'float32', cameraToRig.length);
      const u = column('camera-scene-flow-u', 'float32', pixels);
      const v = column('camera-scene-flow-v', 'float32', pixels);
      const mask = column('camera-scene-flow-mask', 'uint32', pixels);
      const complete = column('camera-scene-flow-complete', 'uint32', rig.length * PARAMETER_STRIDE);
      const approximation = column('camera-scene-flow-approximation', 'uint32', rig.length * PARAMETER_STRIDE);
      const graph = new StageGraph(device, {id: `camera-scene-flow-${egoMotion.poseSource}`});
      addKernel(graph, {
        id: 'camera-scene-flow-pack-calibration',
        invocationCount: rig.length,
        bindings: [
          ['currentPose', cameraToRig], ['previousPose', previousCameraToRig], ['intrinsics', intrinsics],
          ['egoMotion', egoMotion.column], ['parameters', this.parameters, 'write'], ['ready', this.state]
        ],
        declarations: SCENE_FLOW_INVERSE_EGO_WGSL + /* wgsl */ `
fn storeCamera(destination: u32, camera: u32, basis: mat3x3f) {
  for (var axis = 0u; axis < 2u; axis++) {
    parameters[destination + ${LAYOUT.focalLength}u + axis] = intrinsics[4u * camera + axis];
    parameters[destination + ${LAYOUT.principalPoint}u + axis] = intrinsics[4u * camera + 2u + axis];
  }
  for (var axis = 0u; axis < 3u; axis++) {
    parameters[destination + ${LAYOUT.right}u + axis] = basis[0][axis];
    parameters[destination + ${LAYOUT.down}u + axis] = basis[1][axis];
    parameters[destination + ${LAYOUT.forward}u + axis] = basis[2][axis];
  }
  parameters[destination + ${LAYOUT.near}u] = ${near};
  parameters[destination + ${LAYOUT.far}u] = ${far};
}
`,
        body: /* wgsl */ `
let base = 12u * index;
let currentBasis = mat3x3f(
  vec3f(currentPose[base], currentPose[base+4u], currentPose[base+8u]),
  vec3f(currentPose[base+1u], currentPose[base+5u], currentPose[base+9u]),
  vec3f(currentPose[base+2u], currentPose[base+6u], currentPose[base+10u]));
let currentOrigin = vec3f(currentPose[base+3u], currentPose[base+7u], currentPose[base+11u]);
var previousBasis = currentBasis;
var previousOrigin = currentOrigin;
if (ready[0] == 1u) {
  previousBasis = previousToCurrentRotation() * mat3x3f(
    vec3f(previousPose[base], previousPose[base+4u], previousPose[base+8u]),
    vec3f(previousPose[base+1u], previousPose[base+5u], previousPose[base+9u]),
    vec3f(previousPose[base+2u], previousPose[base+6u], previousPose[base+10u]));
  previousOrigin = previousToCurrent(vec3f(previousPose[base+3u], previousPose[base+7u], previousPose[base+11u]));
}
let start = ${PARAMETER_STRIDE}u * index;
storeCamera(start + ${LAYOUT.firstCamera}u, index, currentBasis);
storeCamera(start + ${LAYOUT.secondCamera}u, index, previousBasis);
let difference = previousOrigin - currentOrigin;
for (var axis = 0u; axis < 3u; axis++) {
  parameters[start + ${LAYOUT.originDifference}u + axis] = difference[axis];
}
parameters[start + ${LAYOUT.maximumDepthDifference}u] = ${maximumDepthDifference};
`
      });
      addKernel(graph, {
        id: 'camera-scene-flow-components',
        invocationCount: pixels,
        bindings: [
          ['interleaved', opticalFlow.flow], ['validity', opticalFlow.validity], ['captureScale', this.captureScale],
          ['horizontal', u, 'write'], ['vertical', v, 'write'], ['mask', mask, 'write']
        ],
        body: /* wgsl */ `
horizontal[index] = interleaved[2u * index];
vertical[index] = interleaved[2u * index + 1u];
mask[index] = u32(captureScale[index / ${WORK_PIXELS}u] > 0.0 && (validity[index] & ${opticalValidityBit}u) != 0u);
`
      });
      for (const camera of rig) {
        const first = camera.index * WORK_PIXELS;
        const status = camera.index * PARAMETER_STRIDE;
        const band = (id: string, values: Column<'float32'>, validity: Column<'uint32'>) =>
          rasterBand(id, graph.view(values, WORK_PIXELS, first), graph.view(validity, WORK_PIXELS, first));
        graph.add(new GPURasterSceneFlow({
          id: `camera-scene-flow-lift-${camera.index}`,
          grid: camera,
          flow: {u: graph.view(u, WORK_PIXELS, first), v: graph.view(v, WORK_PIXELS, first)},
          firstDepth: band('current-depth', depth.depth, depth.validity),
          secondDepth: band('previous-depth', previousDepth, previousValidity),
          mask: graph.view(mask, WORK_PIXELS, first),
          parameters: graph.view(this.parameters, GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH, status),
          output: {
            displacement: graph.view(this.columns.flow, WORK_PIXELS, first),
            validity: graph.view(this.columns.validity, WORK_PIXELS, first),
            status: {complete: graph.view(complete, 1, status), approximation: graph.view(approximation, 1, status)}
          }
        }));
      }
      const widths = rig.map(camera => `${camera.width}u`).join(', ');
      addKernel(graph, {
        id: 'camera-scene-flow-publish',
        invocationCount: pixels,
        bindings: [
          ['flow', this.columns.flow, 'write'], ['validity', this.columns.validity, 'write'],
          ['captureScale', this.captureScale], ['parameters', this.parameters], ['horizontal', u], ['vertical', v]
        ],
        declarations: /* wgsl */ `const WIDTHS = array<u32, ${rig.length}>(${widths});`,
        body: /* wgsl */ `
let camera = index / ${WORK_PIXELS}u;
let base = index * 3u;
var motion = vec3f(0.0);
if (validity[index] != 0u) {
  motion = -vec3f(flow[base], flow[base+1u], flow[base+2u]) * captureScale[camera];
  let param = camera * ${PARAMETER_STRIDE}u + ${LAYOUT.secondCamera}u;
  let pixel = index % ${WORK_PIXELS}u;
  let matchedPixel = vec2f(f32(pixel % WIDTHS[camera]) + horizontal[index], f32(pixel / WIDTHS[camera]) + vertical[index]);
  let ray = (matchedPixel - vec2f(parameters[param+2u], parameters[param+3u])) /
    vec2f(parameters[param], parameters[param+1u]);
  let right = vec3f(parameters[param+4u], parameters[param+5u], parameters[param+6u]);
  let down = vec3f(parameters[param+7u], parameters[param+8u], parameters[param+9u]);
  let forward = vec3f(parameters[param+10u], parameters[param+11u], parameters[param+12u]);
  let direction = normalize(ray.x * right + ray.y * down + forward);
  if (abs(dot(motion, direction)) > ${maximumRayMotion}) {
    validity[index] = 0u;
    motion = vec3f(0.0);
  }
}
flow[base] = motion.x;
flow[base+1u] = motion.y;
flow[base+2u] = motion.z;
`
      });
      addKernel(graph, {
        id: 'camera-scene-flow-save-depth',
        invocationCount: pixels,
        bindings: [
          ['depth', depth.depth], ['depthValidity', depth.validity],
          ['previousDepth', previousDepth, 'write'], ['previousValidity', previousValidity, 'write']
        ],
        body: /* wgsl */ `
previousDepth[index] = depth[index];
previousValidity[index] = depthValidity[index];
`
      });
      addKernel(graph, {
        id: 'camera-scene-flow-save-camera-pose',
        invocationCount: cameraToRig.length,
        bindings: [['pose', cameraToRig], ['previousPose', previousCameraToRig, 'write']],
        body: 'previousPose[index] = pose[index];'
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Supply camera timestamps in rig order for each pair of sweeps. */
  setCaptureTimes(previous: readonly bigint[], current: readonly bigint[], sweepSeconds: number): void {
    if (previous.length !== this.captureScale.length || current.length !== this.captureScale.length ||
        !(sweepSeconds > 0 && Number.isFinite(sweepSeconds))) {
      throw new Error('Camera scene flow needs timestamps for every camera and a positive sweep interval');
    }
    this.pendingCaptureScale = Float32Array.from(current, (stamp, index) => {
      const interval = Number(stamp - previous[index]) / 1e9;
      if (!(interval > 0)) return 0;
      const ratio = interval / sweepSeconds;
      if (this.depthTiming === 'sweep') {
        return Number(Math.abs(ratio - 1) <= this.sweepCaptureTolerance + Number.EPSILON);
      }
      const scale = Math.fround(1 / ratio);
      return ratio <= 2 && Number.isFinite(scale) ? scale : 0;
    });
  }

  run(): void {
    this.prepare();
    this.resources.submit(this.graph, 'camera-scene-flow');
  }

  encode(encoder: CommandEncoder): void {
    this.prepare();
    this.graph.encode(encoder, {parameters: undefined});
  }

  reset(): void {
    this.hasPrevious = false;
    this.pendingCaptureScale = null;
  }

  /** Diagnostic readback of the exact words passed to the toolkit. */
  async readParameters(): Promise<Float32Array[]> {
    const words = await readColumn(this.parameters);
    return Array.from({length: this.parameters.length / PARAMETER_STRIDE}, (_, camera) =>
      Float32Array.from({length: GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH}, (_, word) =>
        words.getFloat32(4 * (camera * PARAMETER_STRIDE + word), true)));
  }

  destroy(): void {
    this.resources.destroy();
  }

  private prepare(): void {
    const scale = this.pendingCaptureScale;
    if (this.hasPrevious && !scale) throw new Error('Supply capture times for this camera scene-flow pair');
    this.captureScale.buffer.write(this.hasPrevious && scale ? scale : new Float32Array(this.captureScale.length));
    this.state.buffer.write(Uint32Array.of(Number(this.hasPrevious)));
    this.pendingCaptureScale = null;
    this.hasPrevious = true;
  }
}
