// Image motion from the cameras, scored against the motion a static world would produce.
//
// Measured flow: dense displacement between the current and the previous rectified luminance of
// each ring camera. Two toolkit estimators are wired in:
//   - 'lucas-kanade' (default): GPURasterDenseDisplacement, pyramidal iterative Lucas-Kanade. It
//     needs no learned weights. It runs both ways (current -> previous and previous -> current)
//     and a pixel is kept only when the two agree (forward-backward check, custom kernel): the
//     operator's own confidence (the smaller gradient eigenvalue) measures texture, not whether
//     the solve found the right minimum, and on test scenes it rejected good pixels while
//     keeping diverged ones.
//   - 'raft': GPURasterOpticalFlow, torchvision RAFT Small. The toolkit does not ship the
//     checkpoint, so the caller supplies the 990,162 packed float32 weights.
// Estimator nodes are per camera because grid sizes and views are fixed at construction; the
// portrait front camera simply gets a 192 × 256 node.
//
// Geometric flow: each current pixel with LiDAR depth is lifted into 3D, carried through the
// dataset's ego motion (camera -> ego -> local at the current frame, then local -> ego -> camera
// at the previous frame) and projected again. This assumes a static world, so the residual between
// the two flows is small on static structure and large on things that moved (custom kernels).
//
// Direction: both flows are backward, from a current pixel to where the same surface was in the
// previous image, so every output lines up with the current frame for drawing.

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core';
import {GPUScan, type CompiledGPUCommandGraph, type GPUCommandNode, type GraphBufferUse} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  GPU_CAMERA_GEOMETRY_WGSL,
  recordWGSLKernelNodes
} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterDenseDisplacement,
  GPURasterOpticalFlow,
  getRaftSmallWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {addKernel, GPUResources, rasterBand, StageGraph, type Column} from '../gpu/resources';
import {WORK_PIXELS, type RigCamera} from '../perception/rig';

/** The pipeline columns flow reads. All per-pixel columns are camera-major, then row-major. */
export type FlowInputs = {
  luminance: Column<'float32'>;
  lidarDepth: Column<'float32'>;
  lidarValidity: Column<'uint32'>;
  /** `[fx, fy, cx, cy]` per camera, rectified working grid, integer pixel centres. */
  intrinsics: Column<'float32'>;
  /** Camera to ego pose per camera, row-major 3 × 4. */
  cameraToRig: Column<'float32'>;
  /** Ego to local pose, row-major 3 × 4. */
  frameTable: Column<'float32'>;
};

export type FlowCamera = Pick<RigCamera, 'index' | 'name' | 'width' | 'height'>;

export type FlowSettings = {
  estimator: 'lucas-kanade' | 'raft';
  /** RAFT Small weights in torchvision tensor order. Required for `'raft'`. */
  raftWeights?: Float32Array;
  /** RAFT refinements. */
  raftIterations: number;
  /** Lucas-Kanade window radius in pixels at every pyramid level. */
  windowRadius: number;
  /** Lucas-Kanade pyramid depth including the working grid. */
  pyramidLevels: number;
  /** Lucas-Kanade warps per level. */
  iterations: number;
  /** Optional warp cap at the working resolution. Coarser levels keep the full budget. */
  finestIterations?: {backward: number; forward: number};
  /**
   * Smallest Lucas-Kanade confidence (smaller eigenvalue of the gradient normal matrix, in
   * luminance² per pixel²). Only screens out flat windows; the forward-backward check does the
   * real rejection.
   */
  minimumConfidence: number;
  /**
   * Largest forward-backward disagreement kept, in pixels: `|backward(x) + forward(x +
   * backward(x))|` must not exceed `consistencyTolerance + consistencySlope * |backward(x)|`.
   */
  consistencyTolerance: number;
  consistencySlope: number;
  /** End-point residual above which `readSummary` counts a pixel as moving, in pixels. */
  residualThreshold: number;
  /** Pack diagnostic pixels for one readback per frame. Disable to read the full flow fields. */
  compactSummary?: boolean;
  /** Retain one idle staging buffer for the next summary read. */
  reuseSummaryStaging?: boolean;
  /** Load shared window moments once per workgroup in the Lucas-Kanade solver. */
  sharedWindows?: boolean;
  /** Calculate the unused forward confidence, for comparison against the full estimator. */
  forwardConfidence?: boolean;
};

export const DEFAULT_FLOW_SETTINGS: FlowSettings = {
  estimator: 'lucas-kanade',
  raftIterations: 12,
  windowRadius: 7,
  pyramidLevels: 4,
  iterations: 6,
  finestIterations: {backward: 3, forward: 2},
  minimumConfidence: 1e-7,
  consistencyTolerance: 0.5,
  consistencySlope: 0.05,
  residualThreshold: 3,
  compactSummary: true,
  reuseSummaryStaging: true,
  sharedWindows: true,
  forwardConfidence: false
};

/** Bits of `validity`. A residual exists where both are set. */
export const FLOW_VALID = 1;
export const GEOMETRIC_FLOW_VALID = 2;

/** Upper edges of the geometric-flow magnitude bins in `readSummary`, in pixels. */
export const FLOW_MAGNITUDE_BINS = [2, 5, 10, 20, 40, Infinity] as const;

/** Status words per camera: one 256-byte row, so each camera's view starts on a binding boundary. */
const STATUS_STRIDE = 64;
const POSE_WORDS = 12;
const PINHOLE_WORDS = 4;
/** Projections closer than this to the previous camera are discarded, in metres. */
const MINIMUM_DEPTH = 0.5;
/** Tiles count matches before a stable prefix sum packs them in camera and pixel order. */
const SUMMARY_TILE = 64;
const SUMMARY_CAMERA_WORDS = 3;
const SUMMARY_MATCH_WORDS = 3;
const SUMMARY_EXPECTED_FRACTION = 1 / 8;

export type FlowColumns = {
  /** Measured backward flow `(u, v)` per pixel, in pixels. Zero where `validity & FLOW_VALID` is 0. */
  flow: Column<'float32'>;
  /** Static-world backward flow `(u, v)` per pixel, where LiDAR depth exists. */
  geometricFlow: Column<'float32'>;
  /** `|flow - geometricFlow|` where both are valid, else zero. */
  residual: Column<'float32'>;
  /** `FLOW_VALID | GEOMETRIC_FLOW_VALID` bits per pixel. */
  validity: Column<'uint32'>;
};

export type FlowMagnitudeBin = {
  /** Upper edge of the geometric-flow magnitude bin, in pixels. */
  upTo: number;
  pixelCount: number;
  medianEndPointError: number;
};

export type CameraFlowSummary = {
  camera: string;
  /** Pixels with both flows. */
  validCount: number;
  flowCount: number;
  geometricCount: number;
  medianEndPointError: number;
  meanEndPointError: number;
  /** Fraction of valid pixels whose residual exceeds `residualThreshold`. */
  aboveThresholdFraction: number;
  medianGeometricMagnitude: number;
  /** End-point error by geometric-flow magnitude: shows where the estimator saturates. */
  byMagnitude: FlowMagnitudeBin[];
};

export type FlowSummary = {
  residualThreshold: number;
  cameras: CameraFlowSummary[];
};

export type FlowFields = {
  flow: Float32Array;
  geometricFlow: Float32Array;
  residual: Float32Array;
  validity: Uint32Array;
};

export class FlowStage {
  readonly settings: FlowSettings;
  readonly rig: readonly FlowCamera[];
  readonly columns: FlowColumns;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly state: Column<'uint32'>;
  private readonly summary: Column<'uint32'> | null;
  private summaryStaging: {buffer: Buffer; busy: boolean} | null = null;
  private hasPrevious = false;

  constructor(
    device: Device,
    inputs: FlowInputs,
    rig: readonly FlowCamera[],
    settings: Partial<FlowSettings> = {}
  ) {
    this.settings = {
      ...DEFAULT_FLOW_SETTINGS,
      ...(settings.iterations === undefined ? {} : {finestIterations: undefined}),
      ...settings
    };
    const finest = this.settings.finestIterations;
    if (finest && [finest.backward, finest.forward].some(
      count => !Number.isInteger(count) || count < 0 || count > this.settings.iterations
    )) {
      throw new Error('FlowStage: finestIterations must be within the Lucas-Kanade warp budget');
    }
    this.rig = rig;
    if (this.settings.estimator === 'raft' && !this.settings.raftWeights) {
      throw new Error('FlowStage: the RAFT estimator needs raftWeights');
    }
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const cameraCount = rig.length;
      const allPixels = cameraCount * WORK_PIXELS;
      this.columns = {
        flow: column('flow-measured', 'float32', 2 * allPixels),
        geometricFlow: column('flow-geometric', 'float32', 2 * allPixels),
        residual: column('flow-residual', 'float32', allPixels),
        validity: column('flow-validity', 'uint32', allPixels)
      };
      this.state = column('flow-state', 'uint32', 1, Uint32Array.of(0));
      const flowValid = column('flow-measured-validity', 'uint32', allPixels);
      const previous = {
        luminance: column('flow-previous-luminance', 'float32', allPixels),
        frameTable: column('flow-previous-ego-to-local', 'float32', POSE_WORDS),
        cameraToRig: column('flow-previous-camera-to-rig', 'float32', cameraCount * POSE_WORDS)
      };
      const cameraMotion = column('flow-camera-motion', 'float32', cameraCount * POSE_WORDS);

      const graph = new StageGraph(device, {id: 'flow'});
      if (this.settings.estimator === 'raft') {
        this.addRaft(graph, inputs.luminance, previous.luminance, flowValid);
      } else {
        if (this.settings.sharedWindows) recordWGSLKernelNodes(graph);
        this.addLucasKanade(graph, inputs.luminance, previous.luminance, flowValid);
      }

      // Current camera -> previous camera, per camera.
      addKernel(graph, {
        id: 'flow-camera-motion',
        invocationCount: cameraCount,
        bindings: [
          ['frameTable', inputs.frameTable],
          ['previousFrameTable', previous.frameTable],
          ['cameraToRig', inputs.cameraToRig],
          ['previousCameraToRig', previous.cameraToRig],
          ['motion', cameraMotion, 'write']
        ],
        declarations: GPU_CAMERA_GEOMETRY_WGSL,
        body: /* wgsl */ `
        var egoToLocal: array<f32, 12>;
        var previousEgoToLocal: array<f32, 12>;
        var cameraToEgo: array<f32, 12>;
        var previousCameraToEgo: array<f32, 12>;
        for (var word = 0u; word < 12u; word++) {
          egoToLocal[word] = frameTable[word];
          previousEgoToLocal[word] = previousFrameTable[word];
          cameraToEgo[word] = cameraToRig[12u * index + word];
          previousCameraToEgo[word] = previousCameraToRig[12u * index + word];
        }
        let cameraToLocal = composePoseRecords(cameraToEgo, egoToLocal);
        let cameraToPreviousEgo = composePoseRecords(cameraToLocal, invertPoseRecord(previousEgoToLocal));
        let result = composePoseRecords(cameraToPreviousEgo, invertPoseRecord(previousCameraToEgo));
        for (var word = 0u; word < 12u; word++) { motion[12u * index + word] = result[word]; }
      `
      });

      addKernel(graph, {
        id: 'flow-geometric',
        invocationCount: allPixels,
        bindings: [
          ['state', this.state],
          ['depth', inputs.lidarDepth],
          ['depthValidity', inputs.lidarValidity],
          ['intrinsics', inputs.intrinsics],
          ['motion', cameraMotion],
          ['geometric', this.columns.geometricFlow, 'write'],
          ['validity', this.columns.validity, 'write']
        ],
        declarations: GPU_CAMERA_GEOMETRY_WGSL + this.getGridWGSL(),
        body: /* wgsl */ `
        let camera = index / PIXELS_PER_CAMERA;
        let pixel = getPixel(index);
        var displacement = vec2f(0.0);
        var bits = 0u;
        if (state[0] != 0u && depthValidity[index] != 0u && depth[index] > 0.0) {
          var pinhole: array<f32, 4>;
          for (var word = 0u; word < 4u; word++) { pinhole[word] = intrinsics[${PINHOLE_WORDS}u * camera + word]; }
          var pose: array<f32, 12>;
          for (var word = 0u; word < 12u; word++) { pose[word] = motion[12u * camera + word]; }
          let previousPoint = applyPoseRecord(pose, unprojectPinhole(pixel, depth[index], pinhole));
          if (previousPoint.z > ${MINIMUM_DEPTH}) {
            let previousPixel = projectPinhole(previousPoint, pinhole);
            // Flow that leaves the previous image has nothing to match against.
            if (isInside(camera, previousPixel)) {
              displacement = previousPixel - pixel;
              bits = ${GEOMETRIC_FLOW_VALID}u;
            }
          }
        }
        geometric[2u * index] = displacement.x;
        geometric[2u * index + 1u] = displacement.y;
        validity[index] = bits;
      `
      });

      addKernel(graph, {
        id: 'flow-residual',
        invocationCount: allPixels,
        bindings: [
          ['state', this.state],
          ['flowValid', flowValid],
          ['flow', this.columns.flow],
          ['geometric', this.columns.geometricFlow],
          ['validity', this.columns.validity, 'write'],
          ['residual', this.columns.residual, 'write']
        ],
        body: /* wgsl */ `
        var bits = validity[index];
        if (state[0] != 0u && flowValid[index] != 0u) { bits = bits | ${FLOW_VALID}u; }
        let measured = vec2f(flow[2u * index], flow[2u * index + 1u]);
        let geometricFlow = vec2f(geometric[2u * index], geometric[2u * index + 1u]);
        residual[index] = select(0.0, length(measured - geometricFlow),
          bits == ${FLOW_VALID | GEOMETRIC_FLOW_VALID}u);
        validity[index] = bits;
      `
      });

      addKernel(graph, {
        id: 'flow-keep-previous',
        invocationCount: allPixels,
        bindings: [
          ['luminance', inputs.luminance],
          ['frameTable', inputs.frameTable],
          ['cameraToRig', inputs.cameraToRig],
          ['previousLuminance', previous.luminance, 'write'],
          ['previousFrameTable', previous.frameTable, 'write'],
          ['previousCameraToRig', previous.cameraToRig, 'write']
        ],
        body: /* wgsl */ `
        previousLuminance[index] = luminance[index];
        if (index < 12u) { previousFrameTable[index] = frameTable[index]; }
        if (index < ${cameraCount * POSE_WORDS}u) { previousCameraToRig[index] = cameraToRig[index]; }
      `
      });
      this.summary = this.settings.compactSummary ? this.addSummary(graph, allPixels) : null;
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Estimates flow between the frame the pipeline uploaded and the previous one. */
  run(): void {
    const {device} = this.resources;
    const encoder = device.createCommandEncoder({id: 'flow'});
    try {
      this.encode(encoder);
      device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }

  /** Records one frame on a caller-owned encoder. Submit before encoding another flow frame. */
  encode(encoder: CommandEncoder) {
    this.state.buffer.write(Uint32Array.of(this.hasPrevious ? 1 : 0));
    const encoding = this.graph.encode(encoder, {parameters: undefined});
    this.hasPrevious = true;
    return encoding;
  }

  /** Forgets the previous frame. Call after a seek: the next run publishes no flow. */
  reset(): void {
    this.hasPrevious = false;
  }

  /** Copies the four output columns to the CPU. */
  async readFields(): Promise<FlowFields> {
    const [flow, geometricFlow, residual, validity] = await Promise.all(
      [this.columns.flow, this.columns.geometricFlow, this.columns.residual, this.columns.validity].map(
        column => column.buffer.readAsync()
      )
    );
    const floats = (bytes: Uint8Array) =>
      new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4).slice();
    return {
      flow: floats(flow),
      geometricFlow: floats(geometricFlow),
      residual: floats(residual),
      validity: new Uint32Array(validity.buffer, validity.byteOffset, validity.byteLength / 4).slice()
    };
  }

  /**
   * Per-camera end-point error of measured against geometric flow over every pixel with both. The
   * median is exact, computed from the matched residuals on the CPU.
   */
  async readSummary(): Promise<FlowSummary> {
    const {residualThreshold} = this.settings;
    if (!this.summary) return summarizeFlow(await this.readFields(), this.rig, residualThreshold);
    const view = await this.readPackedSummary(this.summary);
    const headerWords = SUMMARY_CAMERA_WORDS * this.rig.length;
    const cameras = this.rig.map(camera => {
      const observations = new FlowObservations(residualThreshold);
      const base = camera.index * SUMMARY_CAMERA_WORDS * 4;
      observations.flowCount = view.getUint32(base, true);
      observations.geometricCount = view.getUint32(base + 4, true);
      const start = camera.index === 0 ? 0 : view.getUint32(base - 4, true);
      const end = view.getUint32(base + 8, true);
      for (let row = start; row < end; row++) {
        const offset = (headerWords + SUMMARY_MATCH_WORDS * row) * 4;
        observations.add(
          view.getFloat32(offset, true),
          view.getFloat32(offset + 4, true),
          view.getFloat32(offset + 8, true)
        );
      }
      return observations.summarize(camera.name, true);
    });
    return {residualThreshold, cameras};
  }

  destroy(): void {
    if (this.summaryStaging && !this.summaryStaging.busy) this.summaryStaging.buffer.destroy();
    this.summaryStaging = null;
    this.resources.destroy();
  }

  private addSummary(graph: StageGraph, allPixels: number): Column<'uint32'> {
    const cameraCount = this.rig.length;
    const headerWords = SUMMARY_CAMERA_WORDS * cameraCount;
    const tileCount = allPixels / SUMMARY_TILE;
    const tilesPerCamera = WORK_PIXELS / SUMMARY_TILE;
    const column = this.resources.column.bind(this.resources);
    const summary = column('flow-summary', 'uint32', headerWords + SUMMARY_MATCH_WORDS * allPixels);
    const tileMatches = column('flow-summary-matches', 'uint32', tileCount);
    const tileCounts = column('flow-summary-validity', 'uint32', 2 * tileCount);
    const offsets = column('flow-summary-offsets', 'uint32', tileCount);
    addKernel(graph, {
      id: 'flow-summary-count',
      invocationCount: tileCount,
      bindings: [
        ['validity', this.columns.validity],
        ['tileMatches', tileMatches, 'write'],
        ['tileCounts', tileCounts, 'write']
      ],
      body: /* wgsl */ `
        var measured = 0u;
        var geometry = 0u;
        var matched = 0u;
        for (var offset = 0u; offset < ${SUMMARY_TILE}u; offset++) {
          let bits = validity[index * ${SUMMARY_TILE}u + offset];
          measured += u32((bits & ${FLOW_VALID}u) != 0u);
          geometry += u32((bits & ${GEOMETRIC_FLOW_VALID}u) != 0u);
          matched += u32(bits == ${FLOW_VALID | GEOMETRIC_FLOW_VALID}u);
        }
        tileCounts[2u * index] = measured;
        tileCounts[2u * index + 1u] = geometry;
        tileMatches[index] = matched;
      `
    });
    graph.add(new GPUScan({id: 'flow-summary-prefix', input: graph.view(tileMatches), output: graph.view(offsets)}));
    addKernel(graph, {
      id: 'flow-summary-pack',
      invocationCount: tileCount,
      bindings: [
        ['validity', this.columns.validity],
        ['geometry', this.columns.geometricFlow],
        ['residual', this.columns.residual],
        ['tileMatches', tileMatches],
        ['tileCounts', tileCounts],
        ['offsets', offsets],
        ['summary', summary, 'write']
      ],
      body: /* wgsl */ `
        if (index % ${tilesPerCamera}u == 0u) {
          let header = index / ${tilesPerCamera}u * ${SUMMARY_CAMERA_WORDS}u;
          let last = index + ${tilesPerCamera - 1}u;
          var measured = 0u;
          var geometric = 0u;
          for (var tile = index; tile <= last; tile++) {
            measured += tileCounts[2u * tile];
            geometric += tileCounts[2u * tile + 1u];
          }
          summary[header] = measured;
          summary[header + 1u] = geometric;
          summary[header + 2u] = offsets[last] + tileMatches[last];
        }
        if (tileMatches[index] == 0u) { return; }
        var destination = ${headerWords}u + ${SUMMARY_MATCH_WORDS}u * offsets[index];
        for (var offset = 0u; offset < ${SUMMARY_TILE}u; offset++) {
          let pixel = index * ${SUMMARY_TILE}u + offset;
          if (validity[pixel] != ${FLOW_VALID | GEOMETRIC_FLOW_VALID}u) { continue; }
          summary[destination] = bitcast<u32>(residual[pixel]);
          summary[destination + 1u] = bitcast<u32>(geometry[2u * pixel]);
          summary[destination + 2u] = bitcast<u32>(geometry[2u * pixel + 1u]);
          destination += ${SUMMARY_MATCH_WORDS}u;
        }
      `
    });
    return summary;
  }

  private async readPackedSummary(summary: Column<'uint32'>): Promise<DataView> {
    const {device} = this.resources;
    const byteLength = summary.buffer.byteLength;
    const headerWords = this.rig.length * SUMMARY_CAMERA_WORDS;
    const headerBytes = 4 * headerWords;
    const expectedRows = Math.ceil(this.rig.length * WORK_PIXELS * SUMMARY_EXPECTED_FRACTION);
    const prefixBytes = headerBytes + 4 * SUMMARY_MATCH_WORDS * expectedRows;
    // Keep a GPU snapshot of the frame. The normal map copies only the prefix to JavaScript;
    // an unusually dense LiDAR image can read the rest even if another frame has been submitted.
    const existing = this.summaryStaging;
    const lease = existing && !existing.busy
      ? existing
      : {buffer: device.createBuffer({byteLength, usage: Buffer.MAP_READ | Buffer.COPY_DST}), busy: false};
    if (this.settings.reuseSummaryStaging && !existing) this.summaryStaging = lease;
    lease.busy = true;
    const staging = lease.buffer;
    try {
      const encoder = device.createCommandEncoder({id: 'read-flow-summary'});
      try {
        encoder.copyBufferToBuffer({sourceBuffer: summary.buffer, destinationBuffer: staging, size: byteLength});
        device.submit(encoder.finish());
      } finally {
        encoder.destroy();
      }
      const prefix = await staging.readAsync(0, prefixBytes);
      const view = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength);
      const rows = view.getUint32(headerBytes - 4, true);
      if (rows <= expectedRows) return view;
      const bytes = await staging.readAsync(0, headerBytes + 4 * SUMMARY_MATCH_WORDS * rows);
      return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    } finally {
      lease.busy = false;
      if (lease !== this.summaryStaging) staging.destroy();
    }
  }

  /** WGSL for per-camera grid sizes: `getPixel(index)` and `isInside(camera, pixel)`. */
  private getGridWGSL(): string {
    const count = this.rig.length;
    const list = (values: number[]) => values.map(value => `${value}u`).join(', ');
    return /* wgsl */ `
const PIXELS_PER_CAMERA = ${WORK_PIXELS}u;
var<private> CAMERA_WIDTHS: array<u32, ${count}> = array<u32, ${count}>(${list(this.rig.map(camera => camera.width))});
var<private> CAMERA_HEIGHTS: array<u32, ${count}> = array<u32, ${count}>(${list(this.rig.map(camera => camera.height))});

fn getPixel(index: u32) -> vec2f {
  let local = index % PIXELS_PER_CAMERA;
  let width = CAMERA_WIDTHS[index / PIXELS_PER_CAMERA];
  return vec2f(f32(local % width), f32(local / width));
}

fn isInside(camera: u32, pixel: vec2f) -> bool {
  let last = vec2f(f32(CAMERA_WIDTHS[camera]), f32(CAMERA_HEIGHTS[camera])) - 1.0;
  return all(pixel >= vec2f(0.0)) && all(pixel <= last);
}
`;
  }

  private slice<Kind extends 'float32' | 'float32x2' | 'uint32'>(
    graph: StageGraph,
    target: Column<Kind>,
    camera: FlowCamera
  ) {
    return graph.view(target, WORK_PIXELS, camera.index * WORK_PIXELS);
  }

  /** RAFT, current frame first, so the flow is backward like the geometric flow. */
  private addRaft(
    graph: StageGraph,
    luminance: Column<'float32'>,
    previousLuminance: Column<'float32'>,
    flowValid: Column<'uint32'>
  ): void {
    const column = this.resources.column.bind(this.resources);
    const allPixels = this.rig.length * WORK_PIXELS;
    const weights = this.settings.raftWeights as Float32Array;
    const layout = getRaftSmallWeightLayout();
    if (weights.length !== layout.elementCount) {
      throw new Error(`FlowStage: RAFT weights need ${layout.elementCount} values, got ${weights.length}`);
    }
    const weightColumn = column('flow-raft-weights', 'float32', weights.length, weights);
    const u = column('flow-raft-u', 'float32', allPixels);
    const v = column('flow-raft-v', 'float32', allPixels);
    const valid = column('flow-raft-validity', 'uint32', allPixels);
    for (const camera of this.rig) {
      graph.add(
        new GPURasterOpticalFlow({
          id: `flow-raft-${camera.name}`,
          grid: {width: camera.width, height: camera.height},
          first: [rasterBand(`${camera.name}-current`, this.slice(graph, luminance, camera))],
          second: [rasterBand(`${camera.name}-previous`, this.slice(graph, previousLuminance, camera))],
          normalization: 'zero-to-one',
          weights: {values: graph.view(weightColumn), layout},
          maximumIterations: this.settings.raftIterations,
          output: {
            flow: {u: this.slice(graph, u, camera), v: this.slice(graph, v, camera)},
            validity: this.slice(graph, valid, camera)
          }
        })
      );
    }
    addKernel(graph, {
      id: 'flow-raft-publish',
      invocationCount: allPixels,
      bindings: [
        ['raftU', u],
        ['raftV', v],
        ['raftValidity', valid],
        ['flow', this.columns.flow, 'write'],
        ['flowValid', flowValid, 'write']
      ],
      body: /* wgsl */ `
      let usable = raftValidity[index] != 0u;
      flow[2u * index] = select(0.0, raftU[index], usable);
      flow[2u * index + 1u] = select(0.0, raftV[index], usable);
      flowValid[index] = u32(usable);
    `
    });
  }

  /** Lucas-Kanade both ways, then the forward-backward check publishes the backward flow. */
  private addLucasKanade(
    graph: StageGraph,
    luminance: Column<'float32'>,
    previousLuminance: Column<'float32'>,
    flowValid: Column<'uint32'>
  ): void {
    const column = this.resources.column.bind(this.resources);
    const allPixels = this.rig.length * WORK_PIXELS;
    const statusColumn = (name: string) => column(`flow-${name}`, 'uint32', this.rig.length * STATUS_STRIDE);
    const makeDirection = (name: string) => ({
      displacement: column(`flow-${name}-displacement`, 'float32x2', allPixels),
      confidence: column(`flow-${name}-confidence`, 'float32', allPixels),
      validity: column(`flow-${name}-validity`, 'uint32', allPixels),
      world: column(`flow-${name}-world-displacement`, 'float32x2', allPixels),
      iterationCount: statusColumn(`${name}-iteration-count`),
      iterationLimitReached: statusColumn(`${name}-iteration-limit`),
      converged: statusColumn(`${name}-converged`)
    });
    const backward = makeDirection('backward');
    const forward = makeDirection('forward');
    const add = (
      direction: ReturnType<typeof makeDirection>,
      name: 'backward' | 'forward',
      reference: Column<'float32'>,
      moving: Column<'float32'>
    ) => {
      for (const camera of this.rig) {
        const statusView = (target: Column<'uint32'>) => graph.view(target, 1, camera.index * STATUS_STRIDE);
        const estimator = new GPURasterDenseDisplacement({
            id: `flow-lucas-kanade-${name}-${camera.name}`,
            grid: {
              width: camera.width,
              height: camera.height,
              affine: [1, 0, 0, 0, 1, 0],
              pixelInterpretation: 'point'
            },
            reference: rasterBand(`${camera.name}-${name}-reference`, this.slice(graph, reference, camera)),
            moving: rasterBand(`${camera.name}-${name}-moving`, this.slice(graph, moving, camera)),
            radius: this.settings.windowRadius,
            maximumIterations: this.settings.iterations,
            maximumPyramidLevels: this.settings.pyramidLevels,
            output: {
              pixelDisplacement: this.slice(graph, direction.displacement, camera),
              worldDisplacement: this.slice(graph, direction.world, camera),
              confidence: this.slice(graph, direction.confidence, camera),
              validity: this.slice(graph, direction.validity, camera),
              status: {
                iterationCount: statusView(direction.iterationCount),
                iterationLimitReached: statusView(direction.iterationLimitReached),
                converged: statusView(direction.converged)
              }
            }
        });
        const finestIterations = this.settings.finestIterations?.[name];
        const forwardConfidence = name === 'forward' && this.settings.forwardConfidence;
        if (!this.settings.sharedWindows && finestIterations === undefined && (name === 'backward' || forwardConfidence)) {
          graph.add(estimator);
          continue;
        }
        const nodes = estimator.getCommandNodes(graph);
        const finestLevel = nodes.reduce((highest, node) => {
          const match = node.id.match(/-solve-(\d+)-accumulate-status$/);
          return match ? Math.max(highest, Number(match[1])) : highest;
        }, -1);
        for (const node of nodes) {
          if (finestIterations !== undefined && finestLevel >= 0) {
            const match = node.id.match(/-solve-(\d+)-warp-(\d+)-/);
            if (match && Number(match[1]) === finestLevel && Number(match[2]) >= finestIterations) continue;
          }
          if (name === 'forward' && !forwardConfidence &&
              /-(?:diagnostics-products|diagnostics-horizontal|publish-confidence)$/.test(node.id)) {
            // The final warped image is still needed to publish validity for the consistency check.
            continue;
          }
          graph.add(this.settings.sharedWindows ? shareLucasKanadeWindow(graph, node, this.settings.windowRadius) : node);
        }
      }
    };
    // Backward: a current pixel's displacement into the previous frame. Forward: the reverse.
    add(backward, 'backward', luminance, previousLuminance);
    add(forward, 'forward', previousLuminance, luminance);

    const {minimumConfidence, consistencyTolerance, consistencySlope} = this.settings;
    addKernel(graph, {
      id: 'flow-forward-backward',
      invocationCount: allPixels,
      bindings: [
        ['backward', backward.displacement],
        ['backwardValidity', backward.validity],
        ['backwardConfidence', backward.confidence],
        ['forward', forward.displacement],
        ['forwardValidity', forward.validity],
        ['flow', this.columns.flow, 'write'],
        ['flowValid', flowValid, 'write']
      ],
      declarations: /* wgsl */ `
      ${this.getGridWGSL()}

      // Dense displacement publishes (row, column); flow is (column, row).
      fn readForward(index: u32) -> vec2f {
        return vec2f(forward[2u * index + 1u], forward[2u * index]);
      }
    `,
      body: /* wgsl */ `
      let camera = index / PIXELS_PER_CAMERA;
      let width = CAMERA_WIDTHS[camera];
      let estimated = vec2f(backward[2u * index + 1u], backward[2u * index]);
      var usable = backwardValidity[index] != 0u &&
        backwardConfidence[index] > ${minimumConfidence.toExponential()};
      let landing = getPixel(index) + estimated;
      if (usable && isInside(camera, landing)) {
        // Bilinear forward flow at the backward flow's landing point, from four valid corners.
        let corner = min(vec2u(floor(landing)), vec2u(width, CAMERA_HEIGHTS[camera]) - vec2u(2u));
        let weight = landing - vec2f(corner);
        let base = camera * PIXELS_PER_CAMERA + corner.y * width + corner.x;
        let rows = array<u32, 4>(base, base + 1u, base + width, base + width + 1u);
        var corners = true;
        for (var tap = 0u; tap < 4u; tap++) { corners = corners && forwardValidity[rows[tap]] != 0u; }
        if (corners) {
          let returned = mix(
            mix(readForward(rows[0]), readForward(rows[1]), weight.x),
            mix(readForward(rows[2]), readForward(rows[3]), weight.x),
            weight.y);
          usable = length(estimated + returned) <=
            ${consistencyTolerance.toFixed(6)} + ${consistencySlope.toFixed(6)} * length(estimated);
        } else {
          usable = false;
        }
      } else {
        usable = false;
      }
      flow[2u * index] = select(0.0, estimated.x, usable);
      flow[2u * index + 1u] = select(0.0, estimated.y, usable);
      flowValid[index] = u32(usable);
    `
    });
  }
}

/**
 * Reuse the estimator's linearization, solve, confidence and convergence rules. The only change
 * is where the separable window fetches its moments: each workgroup fills a tile and halo once.
 * The original dispatch has one thread per pixel. Only use tiles that preserve its dispatch
 * dimensions, since the toolkit's convergence gate still owns those dimensions.
 */
function shareLucasKanadeWindow(graph: StageGraph, node: GPUCommandNode<undefined>, radius: number) {
  if (node.type !== 'compute' || !/(?:-horizontal|-solve|-publish-confidence)$/.test(node.id)) return node;
  const kernel = getWGSLKernelNodeRecord(graph, node.id);
  if (!kernel?.declarations) return node;
  const {WIDTH: width, HEIGHT: height, HORIZONTAL: horizontal, ...overrides} = kernel.constants;
  const lanes = kernel.workgroupSize[0];
  const originalIntegrate = /fn integrate\(index: u32\) -> LocalMoments \{[\s\S]*?\n\}/;
  if (lanes !== 256 || !width || !height || horizontal === undefined ||
      !originalIntegrate.test(kernel.declarations)) return node;
  const tileShapes = horizontal ? [[32, 8], [16, 16], [8, 32]] : [[8, 32], [16, 16], [32, 8]];
  const haloX = horizontal ? radius : 0;
  const haloY = horizontal ? 0 : radius;
  const tile = tileShapes.find(([x, y]) => width % x === 0 && height % y === 0 &&
    (x + 2 * haloX) * (y + 2 * haloY) * 32 <= graph.device.limits.maxComputeWorkgroupStorageSize);
  if (!tile) return node;
  const [tileX, tileY] = tile;
  const stride = tileX + 2 * haloX;
  const sharedCount = stride * (tileY + 2 * haloY);
  const tileColumns = width / tileX;
  const step = horizontal ? 1 : stride;
  // The replacement has the same taps, traversal order, support handling and exponent changes.
  const integrate = /* wgsl */ `
    var<workgroup> sharedWindow: array<LocalMoments, ${sharedCount}>;

    fn integrate(index: u32) -> LocalMoments {
      let position = cellPosition(index);
      let x = position.x % ${tileX} + ${haloX};
      let y = position.y % ${tileY} + ${haloY};
      let middle = y * ${stride} + x;
      var accumulated = emptyMoments();
      for (var delta = -WINDOW_RADIUS; delta <= WINDOW_RADIUS; delta++) {
        var moments = sharedWindow[middle + delta * ${step}];
        let weight = WINDOW_WEIGHTS[u32(delta + WINDOW_RADIUS)];
        let exponent = max(accumulated.exponent, moments.exponent);
        let previousShift = accumulated.exponent - exponent;
        let nextShift = moments.exponent - exponent;
        if (previousShift != 0) { accumulated = rescaleMoments(accumulated, previousShift); }
        if (nextShift != 0) { moments = rescaleMoments(moments, nextShift); }
        accumulated.normal += weight * moments.normal;
        accumulated.rightHandSide += weight * moments.rightHandSide;
        accumulated.exponent = exponent;
        accumulated.support += weight * moments.support;
      }
      return accumulated;
    }
  `;
  // The original HORIZONTAL override was used by the replaced function. Keep it
  // statically used in the load so the toolkit's pipeline constants are still valid.
  const body = /* wgsl */ `
    _ = HORIZONTAL;
    let origin = vec2i(i32(workgroupIndex % ${tileColumns}u) * ${tileX},
      i32(workgroupIndex / ${tileColumns}u) * ${tileY});
    for (var slot = localInvocationIndex; slot < ${sharedCount}u; slot += ${lanes}u) {
      let x = origin.x + i32(slot % ${stride}u) - ${haloX};
      let y = origin.y + i32(slot / ${stride}u) - ${haloY};
      let point = vec2i(mirrorCoordinate(x, i32(WIDTH)), mirrorCoordinate(y, i32(HEIGHT)));
      sharedWindow[slot] = readMoments(cellIndex(point));
    }
    workgroupBarrier();
    let local = vec2i(i32(localInvocationIndex % ${tileX}u), i32(localInvocationIndex / ${tileX}u));
    let pixelIndex = cellIndex(origin + local);
    ${kernel.body.replace(/\bindex\b/g, 'pixelIndex')}
  `;
  const constants = Object.fromEntries(Object.entries(overrides).filter(([name]) =>
    name !== 'INVOCATION_COUNT' && !name.startsWith('WGSL_KERNEL_DISPATCH_')
  ));
  return createWGSLKernelNode(graph, {
    id: node.id,
    operation: kernel.operation,
    invocationCount: kernel.invocationCount,
    workgroupSize: lanes,
    guardIndex: false,
    bindings: kernel.bindings,
    declarations: kernel.declarations.replace(originalIntegrate, integrate),
    constants: {...constants, WIDTH: width, HEIGHT: height, HORIZONTAL: horizontal},
    body,
    condition: node.condition,
    extraResources: node.resources?.filter((resource): resource is GraphBufferUse =>
      'buffer' in resource && resource.usage === 'indirect'
    )
  });
}

function median(values: number[], typedSort: boolean): number {
  if (!values.length) return NaN;
  // Typed arrays sort numerically without a JS comparator and keep the full Math.hypot precision.
  const ordered = typedSort ? Float64Array.from(values).sort() : values.sort((first, second) => first - second);
  const middle = values.length >> 1;
  return values.length % 2 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2;
}

class FlowObservations {
  flowCount = 0;
  geometricCount = 0;
  private readonly errors: number[] = [];
  private readonly magnitudes: number[] = [];
  private readonly bins = FLOW_MAGNITUDE_BINS.map(() => [] as number[]);
  private above = 0;
  private sum = 0;
  private readonly residualThreshold: number;

  constructor(residualThreshold: number) {
    this.residualThreshold = residualThreshold;
  }

  add(error: number, u: number, v: number): void {
    const magnitude = Math.hypot(u, v);
    this.errors.push(error);
    this.magnitudes.push(magnitude);
    this.sum += error;
    if (error > this.residualThreshold) this.above++;
    this.bins[FLOW_MAGNITUDE_BINS.findIndex(edge => magnitude < edge)].push(error);
  }

  summarize(camera: string, typedSort = false): CameraFlowSummary {
    const validCount = this.errors.length;
    return {
      camera,
      validCount,
      flowCount: this.flowCount,
      geometricCount: this.geometricCount,
      medianEndPointError: median(this.errors, typedSort),
      meanEndPointError: validCount ? this.sum / validCount : NaN,
      aboveThresholdFraction: validCount ? this.above / validCount : NaN,
      medianGeometricMagnitude: median(this.magnitudes, typedSort),
      byMagnitude: FLOW_MAGNITUDE_BINS.map((upTo, bin) => ({
        upTo,
        pixelCount: this.bins[bin].length,
        medianEndPointError: median(this.bins[bin], typedSort)
      }))
    };
  }
}

/**
 * Summarises readback fields per camera. `include` restricts the pixels, for example to static
 * structure; it receives the camera-major pixel index.
 */
export function summarizeFlow(
  fields: FlowFields,
  rig: readonly FlowCamera[],
  residualThreshold: number,
  include: (index: number) => boolean = () => true
): FlowSummary {
  const both = FLOW_VALID | GEOMETRIC_FLOW_VALID;
  const cameras = rig.map(camera => {
    const observations = new FlowObservations(residualThreshold);
    const first = camera.index * WORK_PIXELS;
    for (let index = first; index < first + WORK_PIXELS; index++) {
      if (!include(index)) continue;
      const bits = fields.validity[index];
      if (bits & FLOW_VALID) observations.flowCount++;
      if (bits & GEOMETRIC_FLOW_VALID) observations.geometricCount++;
      if ((bits & both) !== both) continue;
      observations.add(fields.residual[index], fields.geometricFlow[2 * index], fields.geometricFlow[2 * index + 1]);
    }
    return observations.summarize(camera.name);
  });
  return {residualThreshold, cameras};
}
