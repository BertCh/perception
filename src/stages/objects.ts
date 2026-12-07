// Objects in the LiDAR sweep, scored against the boxes and tracks Argoverse annotated.
//
// Every step runs in one command graph per frame, on the GPU:
//
//   ground      toolkit SMRF over an ego-centred 2 m grid, then toolkit height above that terrain
//   instances   obstacle returns binned into an occupancy mask, labelled with the toolkit's
//               raster connected components, and the labels gathered back to returns (glue)
//   boxes       toolkit gravity-aligned box fit per instance, in the ego frame
//   tracks      greedy nearest-neighbour association against predicted track centres (glue), and
//               the toolkit's 3D object tracks over a short history window for velocity
//   scoring     toolkit box-record adapter and box IoU against the uploaded annotations, then
//               mutual-nearest matching and the summary counts (glue)
//
// Glue kernels are this file's own WGSL. They only select, gather, copy and count; the geometry
// and statistics come from the toolkit operators named above.

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  GPU_FRAME_STAMP_LAYOUT,
  recordWGSLKernelNodes
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUObjectBoxes3D,
  GPUObjectTracks3D,
  GPUPerceptionBoxRecordAdapter,
  GPUPointCloudHeight,
  GPUPointCloudRasterize,
  GPUPointCloudSMRF,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS,
  getGPUPerceptionBoxRecordParameterValues
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUPerceptionMetrics,
  GPURasterConnectedComponents
} from '@luma-contributors/analysis/raster-analysis';
import type {ObjectAnnotation} from '../argoverse/log';
import {addKernel, GPUResources, readColumn, StageGraph, type Column} from '../gpu/resources';
import {MAP} from '../perception/pipeline';
import {
  ANNOTATION_TRACK_CAPACITY,
  packReferences,
  REFERENCE_CAPACITY
} from './objects-references';

export {
  EVALUATION_HALF_SIDE,
  FINDABLE_INTERIOR_POINTS,
  REFERENCE_CAPACITY,
  isFindable,
  orderReferences
} from './objects-references';

/** Box slots per frame: the toolkit box fitter's limit. */
export const DETECTION_CAPACITY = 256;
/** Live track slots. */
export const TRACK_CAPACITY = 256;
/** Frames the toolkit track lifter sees: the current one and two before it. */
export const HISTORY_FRAMES = 3;
/** Component rows kept from the connected-component table before selection. */
const COMPONENT_CAPACITY = 4096;
/** Returns are laid out as a 512-wide "image" for the box fitter and track lifter. */
const POINT_GRID_WIDTH = 512;

/** Ego-centred square both grids cover, in metres. Returns outside it are not considered. */
const REGION = {minimum: -50, side: 100} as const;
/**
 * SMRF terrain grid. 2 m cells beat PDAL's 1 m default here: a cell is less often filled by the
 * underside of a car, so fewer car returns end up in the terrain, and SMRF takes about half as
 * long (roughly 22 ms per sweep with 1 m cells).
 */
const TERRAIN_GRID = {
  origin: [REGION.minimum, REGION.minimum] as const,
  cellSize: 2,
  width: 50,
  height: 50,
  rowDirection: 'north' as const
};
/** Obstacle occupancy grid for instance labelling: fine enough to keep parked cars apart. */
const OBJECT_GRID = {cellSize: 0.3125, width: 320, height: 320} as const;
const OBJECT_CELLS = OBJECT_GRID.width * OBJECT_GRID.height;
const TERRAIN_CELLS = TERRAIN_GRID.width * TERRAIN_GRID.height;

/** Tunable thresholds, in metres unless stated. */
export const OBJECT_SETTINGS = {
  /**
   * SMRF residual threshold and gradient scalar. PDAL's defaults (0.5 m, 1.25) label the lower
   * half metre of nearby cars as ground. On the mirrored log with 1 m cells, 0.3 m with the 1.25
   * scalar put 14 % of returns on annotated objects (above their bottom 0.3 m) in the ground and
   * these settings 4 %; with the 2 m cells below, 1.2 %.
   */
  smrfThreshold: 0.15,
  smrfScalar: 0.5,
  smrfSlope: 0.15,
  smrfWindow: 18,
  /** Obstacle returns: not ground, and this far above the SMRF terrain. */
  minimumObstacleHeight: 0.2,
  maximumObstacleHeight: 4,
  /** The single-threshold baseline: ground is below this ego-frame z (road is near -0.35). */
  baselineGroundHeight: -0.1,
  /** Returns inside this ego-frame footprint are the car itself. */
  egoMinimumX: -1.2,
  egoMaximumX: 4.2,
  egoHalfWidth: 1.2,
  /** Components wider than this in either grid axis are walls or vegetation runs, not objects. */
  maximumComponentExtent: 16,
  minimumComponentCells: 2,
  /** Box filters after the fit. */
  minimumSupportPoints: 8,
  maximumBoxLength: 16,
  maximumBoxWidth: 4,
  maximumBoxHeight: 4.5,
  minimumBoxTop: 0.4,
  /**
   * Taller than a pedestrian yet narrower than a vehicle seen end-on: poles, sign posts and tree
   * trunks, which Argoverse does not annotate. Boxes this tall need a longer side of this length.
   */
  tallBoxHeight: 2.6,
  tallBoxMinimumLength: 2,
  /** A box whose bottom floats less than this above the terrain is extended down to it. */
  maximumGroundGap: 1,
  /** Track association gate around the predicted centre, and missed frames a track survives. */
  associationGate: 2.5,
  maximumMissedFrames: 3,
  /** Hits before a track counts as confirmed. */
  confirmationHits: 3,
  /** Bird's-eye centre distance for a detection to match an annotation, as in nuScenes. */
  matchDistance: 2,
  /**
   * With a region of interest, a detection only counts as false within this distance of it.
   * Argoverse 2 annotates objects within 5 m of the drivable area.
   */
  regionMargin: 5
} as const;

/** Lifted points sit this far up so the track lifter's camera-Z test passes; poses take it back. */
const LIFT_OFFSET = 64;
const MISSING = 0xffffffff;
const NAN_BITS = 0x7fc00000;
const TRACK_STRIDE = 16;
const DETECTION_STRIDE = 12;
const NEAREST_STRIDE = 4;
const POSE_WORDS = 12;
const STAMP_WORDS = GPU_FRAME_STAMP_LAYOUT.wordCount;
const RECORD = GPU_OBJECT_BOX_RECORD_LAYOUT;
const WITHHELD_FLAGS =
  GPU_OBJECT_BOX_FLAGS.uncertifiedGeometry |
  GPU_OBJECT_BOX_FLAGS.invalidParameters |
  GPU_OBJECT_BOX_FLAGS.candidateOverflow;

/** Words of the summary column, in order. */
const SUMMARY_FIELDS = [
  'sweepPoints',
  'groundPoints',
  'unclassifiedPoints',
  'baselineGroundPoints',
  'baselineDisagreements',
  'obstaclePoints',
  'components',
  'selectedComponents',
  'droppedComponents',
  'detections',
  'liveTracks',
  'newTracks',
  'confirmedTracks',
  'references',
  'findableReferences',
  'matchedReferences',
  'falseDetections',
  'ignoredDetections',
  'outsideRegionDetections',
  'meanIntersectionOverUnion',
  'meanCentreError',
  'matchesAboveHalfIoU',
  'identitySwitches',
  'componentsComplete',
  'tracksComplete'
] as const;
const FLOAT_FIELDS = new Set(['meanIntersectionOverUnion', 'meanCentreError']);
const S = Object.fromEntries(SUMMARY_FIELDS.map((name, index) => [name, `${index}u`])) as Record<
  (typeof SUMMARY_FIELDS)[number],
  string
>;

export type ObjectSummary = Record<(typeof SUMMARY_FIELDS)[number], number> & {
  /** matchedReferences / findableReferences; NaN without findable references. */
  recall: number;
  /**
   * matched / (matched + false). Detections matched to unfindable annotations, and with a region
   * of interest those outside it, are left out.
   */
  precision: number;
};

/** A detection in the ego frame, as the scene draws it. */
export type DetectedBox = {
  center: [number, number, number];
  /** Length along the heading, width, height. */
  size: [number, number, number];
  /** Yaw about +z, modulo π. */
  heading: number;
  trackId: number;
  /** Whether the detection's track has enough hits to count as confirmed. */
  confirmed: boolean;
  /** Ground velocity in ego axes, metres per second, or null before the track has two observations. */
  velocity: [number, number, number] | null;
};

export type ReferenceMatch = {
  /** Row of the matched detection slot, or -1. */
  detection: number;
  intersectionOverUnion: number;
};

/** The pipeline columns the stage reads. `PerceptionPipeline.columns` satisfies this. */
export type ObjectStageInputs = {
  points: Column<'float32x3'>;
  pointCount: Column<'uint32'>;
  frameTable: Column<'float32'>;
  frameStamp: Column<'uint32'>;
};

export type ObjectStageOptions = {
  /**
   * Optional per-cell mask on the pipeline's ego-centred MAP grid (row-major, x along columns),
   * nonzero inside the region Argoverse annotates, such as `DrivableStage.drivable`. Without it
   * every unmatched detection counts as false, including poles and trees nobody annotates.
   * The producer must have run for the current frame before `run()`.
   */
  regionOfInterest?: Column<'uint32'>;
  /** Use the general-purpose point rasterizer and the original diagnostic counters. */
  referenceKernels?: boolean;
};

/** Writes a float as a WGSL f32 literal. */
function f(value: number): string {
  return Number.isInteger(value) ? `${value}.0` : `${value}`;
}

const POINT_WGSL = /* wgsl */ `
fn loadPoint(row: u32) -> vec3f {
  return vec3f(points[3u * row], points[3u * row + 1u], points[3u * row + 2u]);
}
`;

const TRACK_WGSL = /* wgsl */ `
const TRACK_STRIDE = ${TRACK_STRIDE}u;
const MISSING = ${MISSING}u;
fn trackCentre(slot: u32) -> vec3f {
  let base = slot * TRACK_STRIDE;
  return bitcast<vec3f>(vec3u(trackState[base + 4u], trackState[base + 5u], trackState[base + 6u]));
}
`;

const DETECTION_WGSL = /* wgsl */ `
const DETECTION_STRIDE = ${DETECTION_STRIDE}u;
fn detectionLocalCentre(row: u32) -> vec3f {
  let base = row * DETECTION_STRIDE;
  return vec3f(detections[base + 8u], detections[base + 9u], detections[base + 10u]);
}
`;

export class ObjectStage {
  /** Per return: nonzero where SMRF classified the return as ground. */
  readonly groundMask: Column<'uint32'>;
  /** Per return: detection slot of the instance the return belongs to, or 0xffffffff. */
  readonly pointDetections: Column<'uint32'>;
  /**
   * Per detection slot, ego frame: box centre, full length (along the heading) / width / height,
   * and yaw about +z in [-π/2, π/2). The fit has no notion of front, so the heading is modulo π.
   */
  readonly boxCenters: Column<'float32x3'>;
  readonly boxSizes: Column<'float32x3'>;
  readonly boxHeadings: Column<'float32'>;
  /** Persistent track ID of the detection, or 0xffffffff. */
  readonly boxTrackIds: Column<'uint32'>;
  /** 0 empty, 1 a detection on a tentative track, 2 a detection on a confirmed track. */
  readonly boxValidity: Column<'uint32'>;
  /**
   * Velocity over the ground of the detection's track, in ego axes, metres per second, from the
   * toolkit track lifter. NaN until the track has two observations in the history window.
   */
  readonly boxVelocities: Column<'float32x3'>;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly control: Column<'uint32'>;
  private readonly summary: Column<'uint32'>;
  private readonly nearest: Column<'uint32'>;
  private readonly references: {
    centerYaw: Column<'float32x4'>;
    size: Column<'float32x3'>;
    info: Column<'uint32'>;
    lastTrack: Column<'uint32'>;
  };
  private readonly annotationTracks = new Map<string, number>();
  private resetPending = false;

  constructor(device: Device, inputs: ObjectStageInputs, options: ObjectStageOptions = {}) {
    const pointCapacity = inputs.points.length;
    if (pointCapacity % POINT_GRID_WIDTH !== 0) {
      throw new Error(`ObjectStage needs a point capacity divisible by ${POINT_GRID_WIDTH}`);
    }
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      this.groundMask = column('object-ground-mask', 'uint32', pointCapacity);
      this.pointDetections = column('object-point-detections', 'uint32', pointCapacity);
      this.boxCenters = column('object-box-centers', 'float32x3', DETECTION_CAPACITY, undefined, Buffer.VERTEX);
      this.boxSizes = column('object-box-sizes', 'float32x3', DETECTION_CAPACITY, undefined, Buffer.VERTEX);
      this.boxHeadings = column('object-box-headings', 'float32', DETECTION_CAPACITY, undefined, Buffer.VERTEX);
      this.boxTrackIds = column('object-box-track-ids', 'uint32', DETECTION_CAPACITY, undefined, Buffer.VERTEX);
      this.boxValidity = column('object-box-validity', 'uint32', DETECTION_CAPACITY, undefined, Buffer.VERTEX);
      this.boxVelocities = column('object-box-velocities', 'float32x3', DETECTION_CAPACITY, undefined, Buffer.VERTEX);
      this.control = column('object-track-control', 'uint32', 4, Uint32Array.of(0, HISTORY_FRAMES, 1, 0));
      this.summary = column('object-summary', 'uint32', SUMMARY_FIELDS.length);
      this.nearest = column(
        'object-nearest',
        'uint32',
        (REFERENCE_CAPACITY + DETECTION_CAPACITY) * NEAREST_STRIDE
      );
      const empty = packReferences([], this.annotationTracks);
      this.references = {
        centerYaw: column('object-reference-centers', 'float32x4', REFERENCE_CAPACITY, empty.centerYaw),
        size: column('object-reference-sizes', 'float32x3', REFERENCE_CAPACITY, empty.size),
        info: column('object-reference-info', 'uint32', empty.info.length, empty.info),
        lastTrack: column(
          'object-annotation-last-track',
          'uint32',
          ANNOTATION_TRACK_CAPACITY,
          new Uint32Array(ANNOTATION_TRACK_CAPACITY).fill(MISSING)
        )
      };
      const graph = new StageGraph(device, {id: 'objects'});
      this.build(graph, inputs, pointCapacity, options);
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  destroy(): void {
    this.resources.destroy();
  }

  /** Forgets tracks, history and annotation identities. Call after a seek. */
  reset(): void {
    this.resetPending = true;
    this.annotationTracks.clear();
    this.references.lastTrack.buffer.write(new Uint32Array(ANNOTATION_TRACK_CAPACITY).fill(MISSING));
  }

  /**
   * Uploads the dataset's boxes for the sweep about to run. Call before every `run()`; pass an
   * empty list to score nothing.
   */
  setAnnotations(annotations: readonly ObjectAnnotation[]): void {
    const packed = packReferences(annotations, this.annotationTracks);
    this.references.centerYaw.buffer.write(packed.centerYaw);
    this.references.size.buffer.write(packed.size);
    this.references.info.buffer.write(packed.info);
  }

  /** Submits the stage for the frame the pipeline uploaded. Call once per uploaded frame. */
  run(): void {
    const {device} = this.resources;
    const encoder = device.createCommandEncoder({id: 'objects'});
    try {
      this.encode(encoder);
      device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }

  /** Records one sweep on a caller-owned encoder. Submit it before encoding the next sweep. */
  encode(encoder: CommandEncoder) {
    if (this.resetPending) {
      // Restart the ID sequence. The frame counter restarts too: the reset rewrites every history
      // stamp relative to it, so it never has to run backwards within the window.
      this.control.buffer.write(Uint32Array.of(0, HISTORY_FRAMES, 1, 0));
      this.resetPending = false;
    }
    return this.graph.encode(encoder, {parameters: undefined});
  }

  async readSummary(): Promise<ObjectSummary> {
    return this.decodeSummary(await readColumn(this.summary));
  }

  /** Copies the summary and drawing columns together using one command and one map. */
  async readFrame(): Promise<{summary: ObjectSummary; boxes: DetectedBox[]}> {
    const {device} = this.resources;
    const columns = [this.summary, ...this.boxColumns];
    const byteLength = columns.reduce((total, column) => total + column.buffer.byteLength, 0);
    const staging = device.createBuffer({byteLength, usage: Buffer.MAP_READ | Buffer.COPY_DST});
    try {
      const encoder = device.createCommandEncoder({id: 'read-object-frame'});
      const ranges: {offset: number; size: number}[] = [];
      try {
        let offset = 0;
        for (const {buffer} of columns) {
          const size = buffer.byteLength;
          encoder.copyBufferToBuffer({sourceBuffer: buffer, destinationBuffer: staging, destinationOffset: offset, size});
          ranges.push({offset, size});
          offset += size;
        }
        device.submit(encoder.finish());
      } finally {
        encoder.destroy();
      }
      const bytes = await staging.readAsync();
      const [summary, ...boxes] = ranges.map(
        ({offset, size}) => new DataView(bytes.buffer, bytes.byteOffset + offset, size)
      );
      return {summary: this.decodeSummary(summary), boxes: this.decodeBoxes(boxes)};
    } finally {
      staging.destroy();
    }
  }

  private decodeSummary(words: DataView): ObjectSummary {
    const values = {} as Record<(typeof SUMMARY_FIELDS)[number], number>;
    for (const [index, name] of SUMMARY_FIELDS.entries()) {
      values[name] = FLOAT_FIELDS.has(name)
        ? words.getFloat32(index * 4, true)
        : words.getUint32(index * 4, true);
    }
    const {matchedReferences, findableReferences, falseDetections} = values;
    return {
      ...values,
      recall: findableReferences ? matchedReferences / findableReferences : Number.NaN,
      precision:
        matchedReferences + falseDetections
          ? matchedReferences / (matchedReferences + falseDetections)
          : Number.NaN
    };
  }

  /** The frame's detections, from the drawing columns. */
  async readBoxes(): Promise<DetectedBox[]> {
    return this.decodeBoxes(await Promise.all(this.boxColumns.map(readColumn)));
  }

  private get boxColumns(): Column[] {
    return [this.boxCenters, this.boxSizes, this.boxHeadings, this.boxTrackIds, this.boxValidity, this.boxVelocities];
  }

  private decodeBoxes([centers, sizes, headings, trackIds, validity, velocities]: DataView[]): DetectedBox[] {
    const triple = (view: DataView, row: number): [number, number, number] => [
      view.getFloat32(12 * row, true),
      view.getFloat32(12 * row + 4, true),
      view.getFloat32(12 * row + 8, true)
    ];
    const boxes: DetectedBox[] = [];
    for (let row = 0; row < DETECTION_CAPACITY; row++) {
      const state = validity.getUint32(4 * row, true);
      if (state === 0) continue;
      const velocity = triple(velocities, row);
      boxes.push({
        center: triple(centers, row),
        size: triple(sizes, row),
        heading: headings.getFloat32(4 * row, true),
        trackId: trackIds.getUint32(4 * row, true),
        confirmed: state === 2,
        velocity: velocity.every(Number.isFinite) ? velocity : null
      });
    }
    return boxes;
  }

  /** Per uploaded annotation row, in `setAnnotations` order after its nearest-first sort. */
  async readReferenceMatches(): Promise<ReferenceMatch[]> {
    const words = await readColumn(this.nearest);
    const info = await readColumn(this.references.info);
    const count = info.getUint32(REFERENCE_CAPACITY * 2 * 4, true);
    return Array.from({length: count}, (_, row) => {
      const detection = words.getUint32((row * NEAREST_STRIDE + 2) * 4, true);
      return {
        detection: detection === MISSING ? -1 : detection,
        intersectionOverUnion: words.getFloat32((row * NEAREST_STRIDE + 3) * 4, true)
      };
    });
  }

  private addGroundFilter(
    graph: StageGraph,
    filter: GPUPointCloudSMRF,
    points: Column<'float32x3'>,
    sweepMask: Column<'uint32'>
  ): void {
    recordWGSLKernelNodes(graph);
    const nodes = filter.getCommandNodes(graph);
    const minimumNode = nodes.find(({id}) => id === `${filter.id}-minimum` || id === `${filter.id}-minimum-chunk-0`);
    const bindings = minimumNode && getWGSLKernelNodeRecord(graph, minimumNode.id)?.bindings;
    const minimum = bindings && bindings.find(binding => binding.name === 'minimum');
    const occupied = bindings && bindings.find(binding => binding.name === 'occupied');
    const indexPrefix = `${filter.id}-raster-index-`;
    if (!minimum || !occupied || !nodes.some(({id}) => id.startsWith(indexPrefix))) {
      for (const node of nodes) graph.add(node);
      return;
    }
    // The next SMRF pass reads only the minimum elevation and a coverage bit. A scatter
    // computes both without sorting every LiDAR return by terrain cell.
    const elevation = this.resources.column('object-terrain-minimum-keys', 'uint32', TERRAIN_CELLS);
    for (const node of nodes) {
      if (node.id.startsWith(indexPrefix) || node.id === `${filter.id}-classes`) continue;
      if (node !== minimumNode) {
        graph.add(node);
        continue;
      }
      addKernel(graph, {
        id: `${filter.id}-clear-elevation`,
        invocationCount: TERRAIN_CELLS,
        bindings: [['elevation', elevation, 'write']],
        body: 'elevation[index] = 0xffffffffu;'
      });
      addKernel(graph, {
        id: `${filter.id}-scatter-elevation`,
        invocationCount: points.length,
        bindings: [['points', points], ['sweepMask', sweepMask], ['elevation', elevation, 'atomic']],
        declarations: POINT_WGSL,
        body: /* wgsl */ `
          if (sweepMask[index] == 0u) { return; }
          let position = loadPoint(index);
          let coordinate = (position.xy - vec2f(${f(REGION.minimum)})) * ${f(1 / TERRAIN_GRID.cellSize)};
          if (any(coordinate < vec2f(0.0)) ||
              any(coordinate >= vec2f(${TERRAIN_GRID.width}.0, ${TERRAIN_GRID.height}.0))) { return; }
          let cell = vec2u(coordinate);
          let bits = bitcast<u32>(position.z);
          // Map signed floats to ascending unsigned keys, including below-ground returns.
          let key = select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
          atomicMin(&elevation[cell.y * ${TERRAIN_GRID.width}u + cell.x], key);
        `
      });
      graph.add(createWGSLKernelNode(graph, {
        id: `${filter.id}-publish-elevation`,
        operation: 'objects',
        invocationCount: TERRAIN_CELLS,
        bindings: [
          {name: 'elevation', view: graph.view(elevation), type: 'u32', access: 'read'},
          minimum,
          occupied
        ],
        body: /* wgsl */ `
          let key = elevation[elevationOffset + index];
          let valid = key != 0xffffffffu;
          let bits = select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
          minimum[minimumOffset + index] = select(0.0, bitcast<f32>(bits), valid);
          occupied[occupiedOffset + index] = u32(valid);
        `
      }));
    }
  }

  private build(
    graph: StageGraph,
    inputs: ObjectStageInputs,
    pointCapacity: number,
    {regionOfInterest, referenceKernels = false}: ObjectStageOptions
  ): void {
    const column = this.resources.column.bind(this.resources);
    const scalar = (name: string) => graph.view(column(`object-${name}`, 'uint32', 1));
    const settings = OBJECT_SETTINGS;
    const {points, pointCount, frameTable, frameStamp} = inputs;
    const partitionPointCounts = !referenceKernels;
    const pointGrid = {width: POINT_GRID_WIDTH, height: pointCapacity / POINT_GRID_WIDTH};
    const regionMaximum = REGION.minimum + REGION.side;

    // --- Ground -------------------------------------------------------------------------------

    const sweepMask = column('object-sweep-mask', 'uint32', pointCapacity);
    addKernel(graph, {
      id: 'select-sweep',
      invocationCount: pointCapacity,
      bindings: [
        ['points', points],
        ['pointCount', pointCount],
        ['sweepMask', sweepMask, 'write'],
        ['summary', this.summary, 'write']
      ],
      declarations: POINT_WGSL,
      // Stale rows past the count, returns outside the grids and returns off the car itself are
      // left out of every later step.
      body: /* wgsl */ `
        if (index < ${SUMMARY_FIELDS.length}u) { summary[index] = 0u; }
        var keep = 0u;
        if (index < pointCount[0]) {
          let point = loadPoint(index);
          let inside = all(point.xy > vec2f(${f(REGION.minimum)})) && all(point.xy < vec2f(${f(regionMaximum)}));
          let onEgo = point.x > ${f(settings.egoMinimumX)} && point.x < ${f(settings.egoMaximumX)} &&
            abs(point.y) < ${f(settings.egoHalfWidth)};
          keep = u32(inside && !onEgo && abs(point.z) < 100.0);
        }
        sweepMask[index] = keep;
      `
    });

    const unclassified = column('object-unclassified', 'uint32', pointCapacity);
    const terrain = column('object-terrain', 'float32', TERRAIN_CELLS);
    const smrfStatus = column('object-smrf-status', 'uint32', pointCapacity);
    const groundFilter = new GPUPointCloudSMRF({
      id: 'object-ground-smrf',
      positions: graph.view(points),
      classifications: graph.view(unclassified),
      mask: graph.view(sweepMask),
      grid: TERRAIN_GRID,
      slope: settings.smrfSlope,
      threshold: settings.smrfThreshold,
      scalar: settings.smrfScalar,
      window: settings.smrfWindow,
      output: {
        groundSurface: graph.view(terrain),
        groundMask: graph.view(this.groundMask),
        outputClassifications: graph.view(column('object-smrf-classes', 'uint32', pointCapacity)),
        status: graph.view(smrfStatus)
      }
    });
    if (referenceKernels) graph.add(groundFilter);
    else this.addGroundFilter(graph, groundFilter, points, sweepMask);

    // SMRF inpaints every cell it can reach, so the whole terrain grid counts as covered.
    const coverage = column('object-terrain-coverage', 'uint32', TERRAIN_CELLS, new Uint32Array(TERRAIN_CELLS).fill(1));
    const heights = column('object-height-above-ground', 'float32', pointCapacity);
    const heightStatus = column('object-height-status', 'uint32', pointCapacity);
    graph.add(
      new GPUPointCloudHeight({
        id: 'object-height-above-terrain',
        positions: graph.view(points),
        grid: TERRAIN_GRID,
        terrain: graph.view(terrain),
        coverage: graph.view(coverage),
        interpolation: {method: 'bilinear'},
        output: {heights: graph.view(heights), status: graph.view(heightStatus)}
      })
    );

    const obstacleMask = column('object-obstacle-mask', 'uint32', pointCapacity);
    const countedFields = [
      'sweepPoints', 'unclassifiedPoints', 'groundPoints', 'baselineGroundPoints',
      'baselineDisagreements', 'obstaclePoints'
    ] as const;
    const countBlock = 256;
    const countBlocks = Math.ceil(pointCapacity / countBlock);
    const countSlots = countedFields.length;
    const pointCounts = partitionPointCounts
      ? column('object-block-counts', 'uint32', countBlocks * countSlots)
      : this.summary;
    if (partitionPointCounts) {
      addKernel(graph, {
        id: 'clear-point-counts',
        invocationCount: pointCounts.length,
        bindings: [['counts', pointCounts, 'write']],
        body: 'counts[index] = 0u;'
      });
    }
    const countIndex = Object.fromEntries(countedFields.map((name, slot) => [
      name, partitionPointCounts ? `base + ${slot}u` : S[name]
    ]));
    addKernel(graph, {
      id: 'select-obstacles',
      invocationCount: pointCapacity,
      bindings: [
        ['points', points],
        ['sweepMask', sweepMask],
        ['groundMask', this.groundMask],
        ['smrfStatus', smrfStatus],
        ['heights', heights],
        ['heightStatus', heightStatus],
        ['obstacleMask', obstacleMask, 'write'],
        ['counts', pointCounts, 'atomic']
      ],
      body: /* wgsl */ `
        var obstacle = 0u;
        ${partitionPointCounts ? `let base = (index / ${countBlock}u) * ${countSlots}u;` : ''}
        if (sweepMask[index] != 0u) {
          atomicAdd(&counts[${countIndex.sweepPoints}], 1u);
          let ground = groundMask[index] != 0u;
          // Status bits 1, 2 and 4: outside the grid, no terrain anchors, or masked out.
          let classified = (smrfStatus[index] & 7u) == 0u;
          if (!classified) { atomicAdd(&counts[${countIndex.unclassifiedPoints}], 1u); }
          if (ground) { atomicAdd(&counts[${countIndex.groundPoints}], 1u); }
          let baselineGround = points[3u * index + 2u] < ${f(settings.baselineGroundHeight)};
          if (baselineGround) { atomicAdd(&counts[${countIndex.baselineGroundPoints}], 1u); }
          if (classified && baselineGround != ground) { atomicAdd(&counts[${countIndex.baselineDisagreements}], 1u); }
          if (classified && !ground && heightStatus[index] == 0u) {
            let height = heights[index];
            obstacle = u32(height >= ${f(settings.minimumObstacleHeight)} &&
              height <= ${f(settings.maximumObstacleHeight)});
          }
          if (obstacle != 0u) { atomicAdd(&counts[${countIndex.obstaclePoints}], 1u); }
        }
        obstacleMask[index] = obstacle;
      `
    });
    if (partitionPointCounts) {
      // Each counter has at most one block of points contending for it. The counts are exact
      // integers, so summing the blocks reproduces the original diagnostic totals.
      addKernel(graph, {
        id: 'sum-point-counts',
        invocationCount: countSlots,
        bindings: [['counts', pointCounts], ['summary', this.summary, 'write']],
        declarations: `const FIELD = array<u32, ${countSlots}>(${countedFields.map(name => S[name]).join(', ')});`,
        body: /* wgsl */ `
          var total = 0u;
          for (var block = 0u; block < ${countBlocks}u; block++) {
            total += counts[block * ${countSlots}u + index];
          }
          summary[FIELD[index]] = total;
        `
      });
    }

    // --- Instances ----------------------------------------------------------------------------

    const objectAffine = [
      OBJECT_GRID.cellSize, 0, REGION.minimum,
      0, OBJECT_GRID.cellSize, REGION.minimum
    ] as const;
    const occupancy = column('object-occupancy', 'uint32', OBJECT_CELLS);
    const cellRows = column('object-point-cells', 'uint32', pointCapacity);
    if (referenceKernels) {
      const cellFloat = (name: string) => graph.view(column(`object-cell-${name}`, 'float32', OBJECT_CELLS));
      graph.add(
        new GPUPointCloudRasterize({
          id: 'object-rasterize',
          grid: {
            width: OBJECT_GRID.width,
            height: OBJECT_GRID.height,
            affine: objectAffine,
            pixelInterpretation: 'area'
          },
          mode: 'bin',
          positions: graph.view(points),
          mask: graph.view(obstacleMask),
          output: {
            pointCount: graph.view(column('object-cell-counts', 'uint32', OBJECT_CELLS)),
            minimum: cellFloat('minimum'),
            maximum: cellFloat('maximum'),
            mean: cellFloat('mean'),
            standardDeviation: cellFloat('deviation'),
            idw: cellFloat('idw'),
            validity: graph.view(occupancy),
            cellRows: graph.view(cellRows)
          }
        })
      );
    } else {
      addKernel(graph, {
        id: 'clear-instance-occupancy',
        invocationCount: OBJECT_CELLS,
        bindings: [['occupancy', occupancy, 'write']],
        body: 'occupancy[index] = 0u;'
      });
      addKernel(graph, {
        id: 'bin-instance-occupancy',
        invocationCount: pointCapacity,
        bindings: [
          ['points', points],
          ['obstacleMask', obstacleMask],
          ['occupancy', occupancy, 'atomic'],
          ['cellRows', cellRows, 'write']
        ],
        declarations: POINT_WGSL,
        body: /* wgsl */ `
          cellRows[index] = ${MISSING}u;
          if (obstacleMask[index] == 0u) { return; }
          let point = loadPoint(index).xy;
          let origin = vec2f(${f(REGION.minimum)});
          let size = ${f(OBJECT_GRID.cellSize)};
          var cell = vec2i(floor((point - origin) / size));
          // These axis-aligned cell boundaries are exactly representable. Check the two
          // half-open edges in metres to correct any rounding in the inverse transform.
          let lower = origin + vec2f(cell) * size;
          let upper = origin + vec2f(cell + vec2i(1)) * size;
          cell += select(vec2i(0), vec2i(1), point >= upper) -
            select(vec2i(0), vec2i(1), point < lower);
          if (any(cell < vec2i(0)) || any(cell >= vec2i(${OBJECT_GRID.width}, ${OBJECT_GRID.height}))) {
            return;
          }
          let row = u32(cell.y) * ${OBJECT_GRID.width}u + u32(cell.x);
          atomicStore(&occupancy[row], 1u);
          cellRows[index] = row;
        `
      });
    }

    const componentLabels = column('object-component-labels', 'uint32', OBJECT_CELLS);
    const table = (name: string) => column(`object-component-${name}`, 'uint32', COMPONENT_CAPACITY);
    const componentCells = table('cells');
    const minimumColumn = table('minimum-column');
    const minimumRow = table('minimum-row');
    const maximumColumn = table('maximum-column');
    const maximumRow = table('maximum-row');
    const componentCount = column('object-component-count', 'uint32', 1);
    const componentsComplete = column('object-components-complete', 'uint32', 1);
    graph.add(
      new GPURasterConnectedComponents({
        id: 'object-components',
        grid: {
          width: OBJECT_GRID.width,
          height: OBJECT_GRID.height,
          affine: objectAffine,
          pixelInterpretation: 'area'
        },
        // Empty cells are no-data, so only occupied cells form components.
        input: {
          id: 'object-occupancy',
          format: 'uint32',
          noDataValue: 0,
          storage: {kind: 'buffer', values: graph.view(occupancy)}
        },
        connectivity: 8,
        labelMode: 'dense',
        maximumIterations: 64,
        output: {
          labels: graph.view(componentLabels),
          validity: graph.view(column('object-component-validity', 'uint32', OBJECT_CELLS)),
          components: {
            ids: graph.view(table('ids')),
            classValues: graph.view(table('classes')),
            cellCount: graph.view(componentCells),
            minimumColumn: graph.view(minimumColumn),
            minimumRow: graph.view(minimumRow),
            maximumColumn: graph.view(maximumColumn),
            maximumRow: graph.view(maximumRow),
            touchesRasterEdge: graph.view(table('edge')),
            status: {
              count: graph.view(componentCount),
              requiredCount: scalar('component-required'),
              overflow: scalar('component-overflow'),
              componentCount: scalar('component-total'),
              iterationCount: scalar('component-iterations'),
              converged: scalar('component-converged'),
              iterationLimitReached: scalar('component-iteration-limit'),
              complete: graph.view(componentsComplete)
            }
          }
        }
      })
    );

    // Choose which components become box slots: object-sized ones, nearest first, so a crowded
    // sweep drops far clutter rather than whatever the table happens to list last.
    const componentSlots = column('object-component-slots', 'uint32', COMPONENT_CAPACITY);
    const maximumExtentCells = Math.floor(settings.maximumComponentExtent / OBJECT_GRID.cellSize);
    addKernel(graph, {
      id: 'select-components',
      invocationCount: 1,
      bindings: [
        ['componentCount', componentCount],
        ['componentCells', componentCells],
        ['minimumColumn', minimumColumn],
        ['minimumRow', minimumRow],
        ['maximumColumn', maximumColumn],
        ['maximumRow', maximumRow],
        ['componentSlots', componentSlots, 'write'],
        ['summary', this.summary, 'write']
      ],
      body: /* wgsl */ `
        let count = min(componentCount[0], ${COMPONENT_CAPACITY}u);
        for (var row = 0u; row < ${COMPONENT_CAPACITY}u; row++) { componentSlots[row] = ${MISSING}u; }
        var slot = 0u;
        var dropped = 0u;
        let bands = array<f32, 3>(20.0, 35.0, 1e9);
        for (var band = 0u; band < 3u; band++) {
          let inner = select(0.0, bands[max(band, 1u) - 1u], band > 0u);
          for (var row = 0u; row < count; row++) {
            let columns = maximumColumn[row] - minimumColumn[row] + 1u;
            let rows = maximumRow[row] - minimumRow[row] + 1u;
            if (componentCells[row] < ${settings.minimumComponentCells}u ||
                columns > ${maximumExtentCells}u || rows > ${maximumExtentCells}u) { continue; }
            let centreCell = 0.5 * vec2f(f32(minimumColumn[row] + maximumColumn[row] + 1u),
              f32(minimumRow[row] + maximumRow[row] + 1u));
            let centre = vec2f(${f(REGION.minimum)}) + centreCell * ${f(OBJECT_GRID.cellSize)};
            let distance = length(centre);
            if (distance < inner || distance >= bands[band]) { continue; }
            if (slot < ${DETECTION_CAPACITY}u) {
              componentSlots[row] = slot;
              slot++;
            } else {
              dropped++;
            }
          }
        }
        summary[${S.components}] = componentCount[0];
        summary[${S.selectedComponents}] = slot;
        summary[${S.droppedComponents}] = dropped;
      `
    });

    addKernel(graph, {
      id: 'label-returns',
      invocationCount: pointCapacity,
      bindings: [
        ['obstacleMask', obstacleMask],
        ['cellRows', cellRows],
        ['componentLabels', componentLabels],
        ['componentSlots', componentSlots],
        ['pointDetections', this.pointDetections, 'write']
      ],
      body: /* wgsl */ `
        var slot = ${MISSING}u;
        if (obstacleMask[index] != 0u) {
          let cell = cellRows[index];
          if (cell < ${OBJECT_CELLS}u) {
            let component = componentLabels[cell];
            if (component < ${COMPONENT_CAPACITY}u) { slot = componentSlots[component]; }
          }
        }
        pointDetections[index] = slot;
      `
    });

    // --- Boxes --------------------------------------------------------------------------------

    const boxes = column('object-box-records', 'uint32', DETECTION_CAPACITY * RECORD.strideWords);
    graph.add(
      new GPUObjectBoxes3D({
        id: 'object-boxes',
        grid: pointGrid,
        objectCount: DETECTION_CAPACITY,
        labels: graph.view(this.pointDetections),
        // The fitter's "camera" frame here is the ego frame, so up is ego +z and its zero-yaw
        // reference, camera +X, is ego forward: the fitted yaw is the ego-frame yaw.
        pointMap: graph.view(points),
        validity: graph.view(obstacleMask),
        up: [0, 0, 1],
        // Annotated boxes enclose every return on the object, so keep every labelled return.
        lowerPercentile: 0,
        upperPercentile: 1,
        minimumPointCount: 4,
        minimumExtent: 0.01,
        output: {boxes: graph.view(boxes)}
      })
    );

    const detections = column('object-detections', 'float32', DETECTION_CAPACITY * DETECTION_STRIDE);
    const scoredRecords = column('object-scored-records', 'uint32', DETECTION_CAPACITY * RECORD.strideWords);
    const terrainRowWidth = TERRAIN_GRID.width;
    addKernel(graph, {
      id: 'prepare-detections',
      invocationCount: DETECTION_CAPACITY,
      bindings: [
        ['boxes', boxes],
        ['terrain', terrain],
        ['frameTable', frameTable],
        ['detections', detections, 'write'],
        ['scoredRecords', scoredRecords, 'write']
      ],
      // The fitter encloses the returns it saw, which start above the obstacle height cut. Objects
      // stand on the ground, so a box floating just above the terrain is extended down to it,
      // like the annotated boxes. Implausible boxes are dropped here and never reach scoring.
      body: /* wgsl */ `
        let record = index * ${RECORD.strideWords}u;
        let base = index * ${DETECTION_STRIDE}u;
        for (var word = 0u; word < ${RECORD.strideWords}u; word++) {
          scoredRecords[record + word] = boxes[record + word];
        }
        var valid = false;
        var centre = bitcast<vec3f>(vec3u(boxes[record + ${RECORD.center}u], boxes[record + ${RECORD.center + 1}u],
          boxes[record + ${RECORD.center + 2}u]));
        let fitted = bitcast<vec3f>(vec3u(boxes[record + ${RECORD.size}u], boxes[record + ${RECORD.size + 1}u],
          boxes[record + ${RECORD.size + 2}u]));
        let yaw = bitcast<f32>(boxes[record + ${RECORD.yaw}u]);
        // Size order is heading, up, cross(up, heading).
        var size = vec3f(fitted.x, fitted.z, fitted.y);
        let status = boxes[record + ${RECORD.status}u];
        let flags = boxes[record + ${RECORD.flags}u];
        if (status <= ${GPU_OBJECT_BOX_STATUS.partial}u && (flags & ${WITHHELD_FLAGS}u) == 0u) {
          let cell = vec2i(floor((centre.xy - vec2f(${f(REGION.minimum)})) / ${f(TERRAIN_GRID.cellSize)}));
          var ground = centre.z - 0.5 * size.z;
          if (all(cell >= vec2i(0)) && all(cell < vec2i(${terrainRowWidth}))) {
            ground = terrain[u32(cell.y) * ${terrainRowWidth}u + u32(cell.x)];
          }
          let top = centre.z + 0.5 * size.z;
          var bottom = centre.z - 0.5 * size.z;
          if (bottom > ground && bottom - ground < ${f(settings.maximumGroundGap)}) { bottom = ground; }
          size.z = top - bottom;
          centre.z = 0.5 * (top + bottom);
          valid = boxes[record + ${RECORD.supportPixelCount}u] >= ${settings.minimumSupportPoints}u &&
            size.x <= ${f(settings.maximumBoxLength)} && size.y <= ${f(settings.maximumBoxWidth)} &&
            size.z <= ${f(settings.maximumBoxHeight)} && top - ground >= ${f(settings.minimumBoxTop)} &&
            (size.z <= ${f(settings.tallBoxHeight)} || size.x >= ${f(settings.tallBoxMinimumLength)});
        }
        if (valid) {
          scoredRecords[record + ${RECORD.center + 2}u] = bitcast<u32>(centre.z);
          scoredRecords[record + ${RECORD.size + 1}u] = bitcast<u32>(size.z);
        } else {
          scoredRecords[record + ${RECORD.status}u] = ${GPU_OBJECT_BOX_STATUS.tooFewPoints}u;
          for (var word = 0u; word < 7u; word++) { scoredRecords[record + word] = ${NAN_BITS}u; }
          scoredRecords[record + ${RECORD.confidence}u] = 0u;
        }
        let local = vec3f(
          dot(vec3f(frameTable[0], frameTable[1], frameTable[2]), centre) + frameTable[3],
          dot(vec3f(frameTable[4], frameTable[5], frameTable[6]), centre) + frameTable[7],
          dot(vec3f(frameTable[8], frameTable[9], frameTable[10]), centre) + frameTable[11]);
        detections[base] = select(0.0, 1.0, valid);
        detections[base + 1u] = centre.x;
        detections[base + 2u] = centre.y;
        detections[base + 3u] = centre.z;
        detections[base + 4u] = size.x;
        detections[base + 5u] = size.y;
        detections[base + 6u] = size.z;
        detections[base + 7u] = yaw;
        detections[base + 8u] = local.x;
        detections[base + 9u] = local.y;
        detections[base + 10u] = local.z;
        detections[base + 11u] = yaw + atan2(frameTable[4], frameTable[0]);
      `
    });

    // --- Tracks -------------------------------------------------------------------------------

    const trackRows = TRACK_CAPACITY * HISTORY_FRAMES;
    const trackState = column(
      'object-track-state',
      'uint32',
      TRACK_CAPACITY * TRACK_STRIDE,
      new Uint32Array(TRACK_CAPACITY * TRACK_STRIDE).fill(MISSING)
    );
    const trackPrediction = column('object-track-prediction', 'float32', TRACK_CAPACITY * 3);
    const claims = column('object-track-claims', 'uint32', TRACK_CAPACITY);
    const detectionTracks = column('object-detection-tracks', 'uint32', DETECTION_CAPACITY);
    const trackVelocity = column('object-track-velocity', 'float32x3', trackRows);
    const trackVelocityValidity = column('object-track-velocity-validity', 'uint32', trackRows);

    // Predict where each live track is now from its last centre and the lifter's latest velocity
    // (from the previous submission), so moving cars stay inside the association gate.
    addKernel(graph, {
      id: 'predict-tracks',
      invocationCount: TRACK_CAPACITY,
      bindings: [
        ['trackState', trackState],
        ['velocity', trackVelocity],
        ['velocityValidity', trackVelocityValidity],
        ['frameStamp', frameStamp],
        ['trackPrediction', trackPrediction, 'write'],
        ['claims', claims, 'write']
      ],
      declarations: TRACK_WGSL,
      body: /* wgsl */ `
        claims[index] = MISSING;
        var predicted = vec3f(1e9);
        if (trackState[index * TRACK_STRIDE] != MISSING) {
          var motion = vec3f(0.0);
          for (var frame = 0u; frame < ${HISTORY_FRAMES}u; frame++) {
            let row = index * ${HISTORY_FRAMES}u + ${HISTORY_FRAMES - 1}u - frame;
            if (velocityValidity[row] != 0u) {
              motion = vec3f(velocity[3u * row], velocity[3u * row + 1u], 0.0);
              break;
            }
          }
          // Faster than 40 m/s in a city is a lifter artefact, not motion.
          if (length(motion) > 40.0) { motion = vec3f(0.0); }
          let elapsed = f32(i32(frameStamp[${GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow}u] -
            trackState[index * TRACK_STRIDE + 3u])) * 1e-6;
          predicted = trackCentre(index) + motion * clamp(elapsed, 0.0, 1.0);
        }
        trackPrediction[3u * index] = predicted.x;
        trackPrediction[3u * index + 1u] = predicted.y;
        trackPrediction[3u * index + 2u] = predicted.z;
      `
    });

    // Each detection claims its nearest predicted track inside the gate; a track keeps the
    // nearest claimant (distance in millimetres above the detection row, so atomicMin decides).
    addKernel(graph, {
      id: 'claim-tracks',
      invocationCount: DETECTION_CAPACITY,
      bindings: [
        ['detections', detections],
        ['trackState', trackState],
        ['trackPrediction', trackPrediction],
        ['claims', claims, 'atomic']
      ],
      declarations: TRACK_WGSL + DETECTION_WGSL,
      body: /* wgsl */ `
        if (detections[index * DETECTION_STRIDE] == 0.0) { return; }
        let centre = detectionLocalCentre(index).xy;
        var best = MISSING;
        var bestDistance = ${f(settings.associationGate)};
        for (var slot = 0u; slot < ${TRACK_CAPACITY}u; slot++) {
          if (trackState[slot * TRACK_STRIDE] == MISSING) { continue; }
          let predicted = vec2f(trackPrediction[3u * slot], trackPrediction[3u * slot + 1u]);
          let distance = length(centre - predicted);
          if (distance < bestDistance) { best = slot; bestDistance = distance; }
        }
        if (best != MISSING) {
          atomicMin(&claims[best], (u32(bestDistance * 1000.0) << 8u) | index);
        }
      `
    });

    // Serial bookkeeping over 256 tracks and 256 detections: cheap, and it keeps ID assignment
    // deterministic. Track words: id, misses, hits, last timestamp, centre xyz, size, yaw, born.
    addKernel(graph, {
      id: 'update-tracks',
      invocationCount: 1,
      bindings: [
        ['detections', detections],
        ['claims', claims],
        ['frameStamp', frameStamp],
        ['trackState', trackState, 'write'],
        ['detectionTracks', detectionTracks, 'write'],
        ['control', this.control, 'write'],
        ['summary', this.summary, 'write']
      ],
      declarations: /* wgsl */ `
        ${TRACK_WGSL}
        ${DETECTION_WGSL}
        fn setTrack(slot: u32, row: u32, now: u32) {
          let base = slot * TRACK_STRIDE;
          let detection = row * DETECTION_STRIDE;
          trackState[base + 3u] = now;
          for (var word = 0u; word < 3u; word++) {
            trackState[base + 4u + word] = bitcast<u32>(detections[detection + 8u + word]);
            trackState[base + 7u + word] = bitcast<u32>(detections[detection + 4u + word]);
          }
          trackState[base + 10u] = bitcast<u32>(detections[detection + 11u]);
        }
      `,
      body: /* wgsl */ `
        // After a reset the claims were made against tracks that no longer exist.
        let reset = control[2] != 0u;
        let now = frameStamp[${GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow}u];
        for (var row = 0u; row < ${DETECTION_CAPACITY}u; row++) { detectionTracks[row] = MISSING; }
        for (var slot = 0u; slot < ${TRACK_CAPACITY}u; slot++) {
          let base = slot * TRACK_STRIDE;
          trackState[base + 11u] = 0u;
          if (reset) { trackState[base] = MISSING; }
          if (trackState[base] == MISSING) { continue; }
          let claim = claims[slot];
          if (claim != MISSING) {
            let row = claim & 255u;
            detectionTracks[row] = slot;
            setTrack(slot, row, now);
            trackState[base + 1u] = 0u;
            trackState[base + 2u] = trackState[base + 2u] + 1u;
          } else {
            trackState[base + 1u] = trackState[base + 1u] + 1u;
            if (trackState[base + 1u] > ${settings.maximumMissedFrames}u) { trackState[base] = MISSING; }
          }
        }
        // Unclaimed detections start tracks in the lowest free slots, with IDs never reused.
        var newTracks = 0u;
        var free = 0u;
        for (var row = 0u; row < ${DETECTION_CAPACITY}u; row++) {
          if (detections[row * DETECTION_STRIDE] == 0.0 || detectionTracks[row] != MISSING) { continue; }
          while (free < ${TRACK_CAPACITY}u && trackState[free * TRACK_STRIDE] != MISSING) { free++; }
          if (free == ${TRACK_CAPACITY}u) { break; }
          let base = free * TRACK_STRIDE;
          trackState[base] = control[0];
          control[0] = control[0] + 1u;
          trackState[base + 1u] = 0u;
          trackState[base + 2u] = 1u;
          trackState[base + 11u] = 1u;
          setTrack(free, row, now);
          detectionTracks[row] = free;
          newTracks++;
        }
        var live = 0u;
        var confirmed = 0u;
        for (var slot = 0u; slot < ${TRACK_CAPACITY}u; slot++) {
          let base = slot * TRACK_STRIDE;
          if (trackState[base] == MISSING) { continue; }
          live++;
          confirmed += u32(trackState[base + 2u] >= ${settings.confirmationHits}u);
        }
        var detected = 0u;
        for (var row = 0u; row < ${DETECTION_CAPACITY}u; row++) {
          detected += u32(detections[row * DETECTION_STRIDE] != 0.0);
        }
        summary[${S.detections}] = detected;
        summary[${S.liveTracks}] = live;
        summary[${S.newTracks}] = newTracks;
        summary[${S.confirmedTracks}] = confirmed;
      `
    });

    // History window for the track lifter, oldest frame first, as its stamp order requires.
    // Shifting one frame per dispatch keeps each copy's source and destination disjoint.
    const historyLabels = column('object-history-labels', 'uint32', HISTORY_FRAMES * pointCapacity);
    const historyPoints = column('object-history-points', 'float32x3', HISTORY_FRAMES * pointCapacity);
    const historyValidity = column('object-history-validity', 'uint32', HISTORY_FRAMES * pointCapacity);
    const historySlots = column('object-history-slots', 'uint32', HISTORY_FRAMES * DETECTION_CAPACITY);
    const historyStamps = column('object-history-stamps', 'uint32', HISTORY_FRAMES * STAMP_WORDS);
    const historyPoses = column('object-history-poses', 'float32', HISTORY_FRAMES * POSE_WORDS);
    for (let target = 0; target < HISTORY_FRAMES - 1; target++) {
      addKernel(graph, {
        id: `shift-history-${target}`,
        invocationCount: pointCapacity,
        bindings: [
          ['historyLabels', historyLabels, 'write'],
          ['historyPoints', historyPoints, 'write'],
          ['historyValidity', historyValidity, 'write'],
          ['historySlots', historySlots, 'write'],
          ['historyStamps', historyStamps, 'write'],
          ['historyPoses', historyPoses, 'write'],
          ['trackState', trackState],
          ['control', this.control]
        ],
        declarations: TRACK_WGSL,
        // A slot reborn this frame belongs to a new track, so its old observations are dropped;
        // a reset drops every observation.
        body: /* wgsl */ `
          let reset = control[2] != 0u;
          let to = ${target}u * ${pointCapacity}u + index;
          let source = to + ${pointCapacity}u;
          historyLabels[to] = select(historyLabels[source], MISSING, reset);
          historyValidity[to] = select(historyValidity[source], 0u, reset);
          for (var axis = 0u; axis < 3u; axis++) { historyPoints[3u * to + axis] = historyPoints[3u * source + axis]; }
          if (index < ${DETECTION_CAPACITY}u) {
            var slot = historySlots[(${target}u + 1u) * ${DETECTION_CAPACITY}u + index];
            if (reset || (slot < ${TRACK_CAPACITY}u && trackState[slot * TRACK_STRIDE + 11u] != 0u)) { slot = MISSING; }
            historySlots[${target}u * ${DETECTION_CAPACITY}u + index] = slot;
          }
          if (index < ${STAMP_WORDS}u) {
            historyStamps[${target * STAMP_WORDS}u + index] = historyStamps[${(target + 1) * STAMP_WORDS}u + index];
          }
          if (index < ${POSE_WORDS}u) {
            historyPoses[${target * POSE_WORDS}u + index] = historyPoses[${(target + 1) * POSE_WORDS}u + index];
          }
        `
      });
    }

    const newest = HISTORY_FRAMES - 1;
    addKernel(graph, {
      id: 'record-newest-returns',
      invocationCount: pointCapacity,
      bindings: [
        ['points', points],
        ['obstacleMask', obstacleMask],
        ['pointDetections', this.pointDetections],
        ['historyLabels', historyLabels, 'write'],
        ['historyPoints', historyPoints, 'write'],
        ['historyValidity', historyValidity, 'write']
      ],
      declarations: POINT_WGSL,
      body: /* wgsl */ `
        let row = ${newest}u * ${pointCapacity}u + index;
        let point = loadPoint(index);
        historyLabels[row] = pointDetections[index];
        historyPoints[3u * row] = point.x;
        historyPoints[3u * row + 1u] = point.y;
        historyPoints[3u * row + 2u] = point.z + ${f(LIFT_OFFSET)};
        historyValidity[row] = obstacleMask[index];
      `
    });

    addKernel(graph, {
      id: 'record-newest-frame',
      invocationCount: DETECTION_CAPACITY,
      bindings: [
        ['detectionTracks', detectionTracks],
        ['frameTable', frameTable],
        ['frameStamp', frameStamp],
        ['control', this.control, 'write'],
        ['historySlots', historySlots, 'write'],
        ['historyStamps', historyStamps, 'write'],
        ['historyPoses', historyPoses, 'write']
      ],
      // The lifter needs strictly increasing frame indices and timestamps across the window.
      // After a reset the older frames are empty, so they get stamps one microsecond apart.
      body: /* wgsl */ `
        historySlots[${newest * DETECTION_CAPACITY}u + index] = detectionTracks[index];
        if (index != 0u) { return; }
        let reset = control[2] != 0u;
        let frame = control[1] + 1u;
        control[1] = frame;
        let low = frameStamp[${GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow}u];
        let high = frameStamp[${GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsHigh}u];
        for (var slot = 0u; slot < ${HISTORY_FRAMES}u; slot++) {
          if (slot != ${newest}u && !reset) { continue; }
          let back = ${newest}u - slot;
          let stamp = slot * ${STAMP_WORDS}u;
          historyStamps[stamp + ${GPU_FRAME_STAMP_LAYOUT.frameIndexLow}u] = frame - back;
          historyStamps[stamp + ${GPU_FRAME_STAMP_LAYOUT.frameIndexHigh}u] = 0u;
          historyStamps[stamp + ${GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow}u] = low - back;
          historyStamps[stamp + ${GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsHigh}u] = high - u32(low < back);
          // Lifted points sit LIFT_OFFSET above the ego frame: t' = t - offset * (R column z).
          let pose = slot * ${POSE_WORDS}u;
          for (var axis = 0u; axis < 3u; axis++) {
            let source = axis * 4u;
            historyPoses[pose + source] = frameTable[source];
            historyPoses[pose + source + 1u] = frameTable[source + 1u];
            historyPoses[pose + source + 2u] = frameTable[source + 2u];
            historyPoses[pose + source + 3u] = frameTable[source + 3u] - ${f(LIFT_OFFSET)} * frameTable[source + 2u];
          }
        }
        control[2] = 0u;
      `
    });

    const trackColumn = <Kind extends 'uint32' | 'float32x3'>(name: string, format: Kind) =>
      graph.view(column(`object-track-${name}`, format, trackRows));
    const tracksComplete = column('object-tracks-complete', 'uint32', 1);
    graph.add(
      new GPUObjectTracks3D({
        id: 'object-tracks',
        grid: pointGrid,
        frameCount: HISTORY_FRAMES,
        // Object IDs are track slots; the persistent IDs live in the track state.
        objectIds: graph.view(
          column('object-track-slots', 'uint32', TRACK_CAPACITY, Uint32Array.from({length: TRACK_CAPACITY}, (_, slot) => slot))
        ),
        frameStamps: graph.view(historyStamps),
        geometry: {kind: 'point-map', pointMap: graph.view(historyPoints), validity: graph.view(historyValidity)},
        labels: graph.view(historyLabels),
        labelSlotObjectIds: graph.view(historySlots),
        cameraToWorld: {transform: graph.view(historyPoses)},
        output: {
          frameStamps: graph.view(column('object-track-stamps', 'uint32', trackRows * STAMP_WORDS)),
          objectId: trackColumn('ids', 'uint32'),
          xyz: trackColumn('positions', 'float32x3'),
          velocity: graph.view(trackVelocity),
          velocityValidity: graph.view(trackVelocityValidity),
          validity: trackColumn('validity', 'uint32'),
          gap: trackColumn('gaps', 'uint32'),
          occlusion: trackColumn('occlusion', 'uint32'),
          pointCount: trackColumn('point-counts', 'uint32'),
          status: {complete: graph.view(tracksComplete)}
        }
      })
    );

    addKernel(graph, {
      id: 'publish-boxes',
      invocationCount: DETECTION_CAPACITY,
      bindings: [
        ['detections', detections],
        ['detectionTracks', detectionTracks],
        ['trackState', trackState],
        ['boxCenters', this.boxCenters, 'write'],
        ['boxSizes', this.boxSizes, 'write'],
        ['boxHeadings', this.boxHeadings, 'write'],
        ['boxTrackIds', this.boxTrackIds, 'write'],
        ['boxValidity', this.boxValidity, 'write']
      ],
      declarations: TRACK_WGSL + DETECTION_WGSL,
      body: /* wgsl */ `
        let base = index * DETECTION_STRIDE;
        let slot = detectionTracks[index];
        var validity = 0u;
        var id = MISSING;
        if (detections[base] != 0.0 && slot != MISSING) {
          id = trackState[slot * TRACK_STRIDE];
          validity = select(1u, 2u, trackState[slot * TRACK_STRIDE + 2u] >= ${settings.confirmationHits}u);
        }
        for (var axis = 0u; axis < 3u; axis++) {
          boxCenters[3u * index + axis] = detections[base + 1u + axis];
          boxSizes[3u * index + axis] = detections[base + 4u + axis];
        }
        boxHeadings[index] = detections[base + 7u];
        boxTrackIds[index] = id;
        boxValidity[index] = validity;
      `
    });

    addKernel(graph, {
      id: 'publish-velocities',
      invocationCount: DETECTION_CAPACITY,
      bindings: [
        ['detectionTracks', detectionTracks],
        ['frameTable', frameTable],
        ['velocity', trackVelocity],
        ['velocityValidity', trackVelocityValidity],
        ['boxVelocities', this.boxVelocities, 'write']
      ],
      // The lifter's velocity is in the local frame; the transposed ego rotation brings it to ego
      // axes. WGSL rejects NaN constants, so the missing value is built from a runtime word.
      body: /* wgsl */ `
        let slot = detectionTracks[index];
        var result = vec3f(bitcast<f32>(${NAN_BITS}u | min(slot, 0u)));
        if (slot < ${TRACK_CAPACITY}u) {
          let row = slot * ${HISTORY_FRAMES}u + ${HISTORY_FRAMES - 1}u;
          if (velocityValidity[row] != 0u) {
            let local = vec3f(velocity[3u * row], velocity[3u * row + 1u], velocity[3u * row + 2u]);
            result = vec3f(
              dot(vec3f(frameTable[0], frameTable[4], frameTable[8]), local),
              dot(vec3f(frameTable[1], frameTable[5], frameTable[9]), local),
              dot(vec3f(frameTable[2], frameTable[6], frameTable[10]), local));
          }
        }
        boxVelocities[3u * index] = result.x;
        boxVelocities[3u * index + 1u] = result.y;
        boxVelocities[3u * index + 2u] = result.z;
      `
    });

    // --- Scoring ------------------------------------------------------------------------------

    const frameValues = getGPUPerceptionBoxRecordParameterValues({up: [0, 0, 1], horizontalX: [1, 0, 0]});
    const predictionCenters = column('object-scored-centers', 'float32x4', DETECTION_CAPACITY);
    const predictionValidity = column('object-scored-validity', 'uint32', DETECTION_CAPACITY);
    const predictionSizes = column('object-scored-sizes', 'float32x3', DETECTION_CAPACITY);
    graph.add(
      new GPUPerceptionBoxRecordAdapter({
        id: 'object-score-adapter',
        boxes: graph.view(scoredRecords),
        parameters: graph.view(column('object-score-frame', 'float32', frameValues.length, frameValues)),
        output: {
          centerYaw: graph.view(predictionCenters),
          size: graph.view(predictionSizes),
          confidence: graph.view(column('object-scored-confidence', 'float32', DETECTION_CAPACITY)),
          validity: graph.view(predictionValidity)
        }
      })
    );
    const intersectionOverUnion = column('object-box-iou', 'float32', DETECTION_CAPACITY * REFERENCE_CAPACITY);
    graph.add(
      new GPUPerceptionMetrics({
        id: 'object-box-metrics',
        metric: 'boxes',
        prediction: {centerYaw: graph.view(predictionCenters), size: graph.view(predictionSizes)},
        reference: {
          centerYaw: graph.view(this.references.centerYaw),
          size: graph.view(this.references.size)
        },
        output: {iou: graph.view(intersectionOverUnion)}
      })
    );

    // Nearest neighbours both ways in bird's-eye centre distance. A pair that pick each other
    // inside the match distance is a match; this keeps a split object from matching twice.
    const referenceCount = `info[${REFERENCE_CAPACITY * 2}u]`;
    addKernel(graph, {
      id: 'nearest-boxes',
      invocationCount: REFERENCE_CAPACITY + DETECTION_CAPACITY,
      bindings: [
        ['references', this.references.centerYaw],
        ['info', this.references.info],
        ['predictions', predictionCenters],
        ['predictionValidity', predictionValidity],
        ['region', regionOfInterest ?? column('object-no-region', 'uint32', 1)],
        ['nearest', this.nearest, 'write']
      ],
      declarations: /* wgsl */ `
        // Whether any region cell lies within the margin of an ego-frame point.
        fn nearRegion(point: vec2f) -> bool {
          ${regionOfInterest ? '' : 'return true;'}
          let reach = ${Math.ceil(settings.regionMargin / MAP.cellSize)}i;
          let centre = vec2i(floor((point - vec2f(${f(MAP.minimum)})) / ${f(MAP.cellSize)}));
          for (var dy = -reach; dy <= reach; dy++) {
            for (var dx = -reach; dx <= reach; dx++) {
              let cell = centre + vec2i(dx, dy);
              if (any(cell < vec2i(0)) || cell.x >= ${MAP.width}i || cell.y >= ${MAP.height}i) { continue; }
              if (f32(dx * dx + dy * dy) * ${f(MAP.cellSize * MAP.cellSize)} > ${f(settings.regionMargin ** 2)}) { continue; }
              if (region[u32(cell.y) * ${MAP.width}u + u32(cell.x)] != 0u) { return true; }
            }
          }
          return false;
        }
      `,
      body: /* wgsl */ `
        var best = ${MISSING}u;
        var inRegion = 0u;
        var bestDistance = 1e30;
        if (index < ${REFERENCE_CAPACITY}u) {
          if (index < ${referenceCount}) {
            let centre = vec2f(references[4u * index], references[4u * index + 1u]);
            for (var row = 0u; row < ${DETECTION_CAPACITY}u; row++) {
              if (predictionValidity[row] == 0u) { continue; }
              let distance = length(centre - vec2f(predictions[4u * row], predictions[4u * row + 1u]));
              if (distance < bestDistance) { best = row; bestDistance = distance; }
            }
          }
        } else {
          let row = index - ${REFERENCE_CAPACITY}u;
          if (predictionValidity[row] == 0u) {
            bestDistance = -1.0;
          } else {
            let centre = vec2f(predictions[4u * row], predictions[4u * row + 1u]);
            inRegion = u32(nearRegion(centre));
            for (var reference = 0u; reference < ${referenceCount}; reference++) {
              let distance = length(centre - vec2f(references[4u * reference], references[4u * reference + 1u]));
              if (distance < bestDistance) { best = reference; bestDistance = distance; }
            }
          }
        }
        nearest[${NEAREST_STRIDE}u * index] = best;
        nearest[${NEAREST_STRIDE}u * index + 1u] = bitcast<u32>(bestDistance);
        if (index >= ${REFERENCE_CAPACITY}u) { nearest[${NEAREST_STRIDE}u * index + 2u] = inRegion; }
      `
    });

    const predictionRow = `${NEAREST_STRIDE}u * (${REFERENCE_CAPACITY}u + prediction)`;
    addKernel(graph, {
      id: 'score-boxes',
      invocationCount: 1,
      bindings: [
        ['info', this.references.info],
        ['nearest', this.nearest, 'write'],
        ['intersectionOverUnion', intersectionOverUnion],
        ['boxTrackIds', this.boxTrackIds],
        ['lastTrack', this.references.lastTrack, 'write'],
        ['componentsComplete', componentsComplete],
        ['tracksComplete', tracksComplete],
        ['summary', this.summary, 'write']
      ],
      body: /* wgsl */ `
        let count = ${referenceCount};
        let gate = ${f(settings.matchDistance)};
        var findable = 0u;
        var matched = 0u;
        var aboveHalf = 0u;
        var switches = 0u;
        var overlapSum = 0.0;
        var errorSum = 0.0;
        for (var reference = 0u; reference < count; reference++) {
          let row = ${NEAREST_STRIDE}u * reference;
          let isFindable = info[2u * reference] != 0u;
          findable += u32(isFindable);
          let prediction = nearest[row];
          let distance = bitcast<f32>(nearest[row + 1u]);
          var matchedRow = ${MISSING}u;
          // WGSL rejects NaN constants, so unmatched rows publish the NaN bit pattern instead.
          var overlapBits = ${NAN_BITS}u;
          if (prediction != ${MISSING}u && distance <= gate && nearest[${predictionRow}] == reference) {
            matchedRow = prediction;
            var overlap = intersectionOverUnion[prediction * ${REFERENCE_CAPACITY}u + reference];
            if ((bitcast<u32>(overlap) & 0x7fffffffu) > 0x7f800000u) { overlap = 0.0; }
            overlapBits = bitcast<u32>(overlap);
            if (isFindable) {
              matched++;
              overlapSum += overlap;
              errorSum += distance;
              aboveHalf += u32(overlap >= 0.5);
              let annotation = info[2u * reference + 1u];
              let track = boxTrackIds[prediction];
              if (annotation < ${ANNOTATION_TRACK_CAPACITY}u && track != ${MISSING}u) {
                let previous = lastTrack[annotation];
                switches += u32(previous != ${MISSING}u && previous != track);
                lastTrack[annotation] = track;
              }
            }
          }
          nearest[row + 2u] = matchedRow;
          nearest[row + 3u] = overlapBits;
        }
        var falseDetections = 0u;
        var ignored = 0u;
        var outside = 0u;
        for (var prediction = 0u; prediction < ${DETECTION_CAPACITY}u; prediction++) {
          let row = ${predictionRow};
          if (bitcast<f32>(nearest[row + 1u]) < 0.0) { continue; }
          let reference = nearest[row];
          let mutual = reference != ${MISSING}u && bitcast<f32>(nearest[row + 1u]) <= gate &&
            nearest[${NEAREST_STRIDE}u * reference] == prediction;
          if (!mutual) {
            if (nearest[row + 2u] != 0u) { falseDetections++; } else { outside++; }
          } else if (info[2u * reference] == 0u) {
            ignored++;
          }
        }
        summary[${S.references}] = count;
        summary[${S.findableReferences}] = findable;
        summary[${S.matchedReferences}] = matched;
        summary[${S.falseDetections}] = falseDetections;
        summary[${S.ignoredDetections}] = ignored;
        summary[${S.outsideRegionDetections}] = outside;
        summary[${S.meanIntersectionOverUnion}] = select(${NAN_BITS}u, bitcast<u32>(overlapSum / f32(max(matched, 1u))), matched > 0u);
        summary[${S.meanCentreError}] = select(${NAN_BITS}u, bitcast<u32>(errorSum / f32(max(matched, 1u))), matched > 0u);
        summary[${S.matchesAboveHalfIoU}] = aboveHalf;
        summary[${S.identitySwitches}] = switches;
        summary[${S.componentsComplete}] = componentsComplete[0];
        summary[${S.tracksComplete}] = tracksComplete[0];
      `
    });
  }
}
