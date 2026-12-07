// Learning-free LiDAR scene flow on the current sweep. Glue kernels compensate the previous
// non-ground sweep into current ego, rank detections by distance, and gather fixed-size local
// point sets centred on each selected box. Two toolkit GPUPointCloudICP passes per slot register
// current returns against nearby previous returns with Tukey weights. A wide pass starts at
// identity and seeds a tight pass on the GPU. Compare the fit with identity using capped
// nearest-neighbour error on the same gathered returns. Only a significant improvement earns
// motion and registration confidence. Flow is p_now - ICP(p_now), metres per sweep in current
// ego axes (x forward, y left, z up). Speed divides by sweep seconds.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUPointCloudICP, GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH, getGPUPointCloudICPParameterValues
} from '@luma-contributors/analysis/pointcloud-analysis';
import {addKernel, GPUResources, readColumn, StageGraph, type Column} from '../gpu/resources';
import type {SceneFlowEstimate} from './scene-flow-camera';
import {SCENE_FLOW_FINITE_WGSL, SCENE_FLOW_INVERSE_EGO_WGSL, type SceneFlowEgoInput} from './scene-flow-ego-motion';
import type {ObjectStage} from './objects';
import type {SceneFlowPoints} from './scene-flow-reference';

export type LidarSceneFlowInputs = SceneFlowPoints & Pick<
  ObjectStage, 'groundMask' | 'pointDetections' | 'boxCenters' | 'boxSizes'
> & {egoMotion: SceneFlowEgoInput};

export type LidarSceneFlowColumns = SceneFlowEstimate & {confidence: Column<'float32'>};

export const LIDAR_SCENE_FLOW_DEFAULTS = {
  slots: 32,
  sourceCapacity: 256,
  targetCapacity: 512,
  coarse: {iterations: 12, maximumDistance: 2.1, robustScale: 1.8},
  fine: {iterations: 8, maximumDistance: 0.6, robustScale: 0.45},
  minimumInlierFraction: 0.35,
  maximumResidual: 0.4,
  /** Required reduction in mean capped squared nearest-neighbour error (m²). */
  minimumMotionLossGain: 0.0016
};

const GRID = {origin: [-12, -12, -8], dimensions: [12, 12, 8], cellSize: 2} as const;
const SENTINEL = 100000;
const TILE_SIZE = 128;
const SLOT_WORDS = 7; // Detection row, centre (3), and crop half size (3).
const ICP_POSE_OFFSET = 6; // Toolkit packed parameter scalars before the 4 × 4 seed.
const SUMMARY_WORDS = 9;
const CONFIDENCE_WORD = 6;
const ALIGNED = 64; // 256-byte alignment for scalar and packed-XYZ views.
const aligned = (length: number) => Math.ceil(length / ALIGNED) * ALIGNED;

const CURRENT_POINT_WGSL = /* wgsl */ `
fn currentPoint(row: u32) -> vec3f {
  return vec3f(current[4u*row], current[4u*row+1u], current[4u*row+2u]);
}
`;
const POINT_READS = CURRENT_POINT_WGSL + /* wgsl */ `
fn previousPoint(row: u32) -> vec3f {
  return vec3f(previous[3u*row], previous[3u*row+1u], previous[3u*row+2u]);
}
`;

const APPLY_FIT_WGSL = /* wgsl */ `
fn fittedPoint(slot: u32, point: vec3f) -> vec3f {
  let row = slot * ${ALIGNED}u;
  let rotation = mat3x3f(
    vec3f(transforms[row], transforms[row+1u], transforms[row+2u]),
    vec3f(transforms[row+4u], transforms[row+5u], transforms[row+6u]),
    vec3f(transforms[row+8u], transforms[row+9u], transforms[row+10u]));
  let translation = vec3f(transforms[row+12u], transforms[row+13u], transforms[row+14u]);
  return rotation * point + translation;
}
`;

export class LidarSceneFlowStage {
  readonly columns: LidarSceneFlowColumns;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly state: Column<'uint32'>;
  private readonly gathered: {source: Column<'float32x3'>; target: Column<'float32x3'>};
  private readonly capacities: {slots: number; source: number; target: number};
  private readonly summary: Column<'float32'>;
  private hasPrevious = false;

  constructor(device: Device, inputs: LidarSceneFlowInputs, options: Partial<typeof LIDAR_SCENE_FLOW_DEFAULTS> = {}) {
    const settings = {...LIDAR_SCENE_FLOW_DEFAULTS, ...options};
    const {
      slots, sourceCapacity, targetCapacity, coarse, fine, minimumInlierFraction, maximumResidual, minimumMotionLossGain
    } = settings;
    const points = inputs.points.length;
    const detections = inputs.boxCenters.length;
    if (![slots, sourceCapacity, targetCapacity, coarse.iterations, fine.iterations].every(Number.isSafeInteger) ||
        slots < 1 || sourceCapacity < 3 || targetCapacity < 3 || coarse.iterations < 1 || fine.iterations < 1 ||
        inputs.boxSizes.length !== detections ||
        points * Math.max(sourceCapacity, targetCapacity) > 0xffffffff ||
        !(minimumInlierFraction > 0 && minimumInlierFraction <= 1) ||
        !(maximumResidual > 0 && Number.isFinite(Math.fround(maximumResidual))) ||
        !(minimumMotionLossGain >= 0 && Number.isFinite(Math.fround(minimumMotionLossGain)))) {
      throw new Error('Invalid LiDAR scene-flow budget or confidence settings');
    }
    const pack = (window: typeof coarse, translationTolerance: number, rotationTolerance: number) =>
      getGPUPointCloudICPParameterValues({...window, robustMethod: 'tukey', translationTolerance, rotationTolerance});
    const coarseInitial = pack(coarse, 0.002, 0.001);
    const fineInitial = pack(fine, 0.0003, 0.0002);
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const sourceStride = aligned(sourceCapacity);
      const targetStride = aligned(targetCapacity);
      const tiles = Math.ceil(points / TILE_SIZE);
      this.state = column('lidar-scene-flow-history-ready', 'uint32', 1);
      this.summary = column('lidar-scene-flow-cluster-summary', 'float32', slots * SUMMARY_WORDS);
      this.columns = {
        flow: column('lidar-scene-flow', 'float32x3', points),
        validity: column('lidar-scene-flow-validity', 'uint32', points),
        confidence: column('lidar-scene-flow-confidence', 'float32', points),
        depthPoses: 'none',
        compensationPoses: inputs.egoMotion.poseSource
      };
      const current = column('lidar-scene-flow-current-xyz-and-detection', 'float32x4', points);
      const history = column('lidar-scene-flow-previous-sweep', 'float32x3', points);
      const previous = column('lidar-scene-flow-previous-compensated', 'float32x3', points);
      const slotData = column('lidar-scene-flow-slot-data', 'float32', slots * SLOT_WORDS);
      const detectionSlots = column('lidar-scene-flow-detection-slots', 'uint32', detections);
      const detectionCounts = column('lidar-scene-flow-detection-counts', 'uint32', detections);
      const tileRows = column('lidar-scene-flow-tile-counts', 'uint32', 2 * tiles * slots);
      const totals = column('lidar-scene-flow-gather-counts', 'uint32', 2 * slots);
      const source = column('lidar-scene-flow-source', 'float32x3', slots * sourceStride);
      const target = column('lidar-scene-flow-target', 'float32x3', slots * targetStride);
      this.gathered = {source, target};
      this.capacities = {slots, source: sourceCapacity, target: targetCapacity};
      const passColumns = (pass: string, iterations: number) => ({
        transforms: column(`lidar-scene-flow-${pass}-transforms`, 'float32', slots * ALIGNED),
        parameters: column(`lidar-scene-flow-${pass}-parameters`, 'float32', slots * ALIGNED),
        history: column(`lidar-scene-flow-${pass}-history`, 'float32x3', slots * aligned(iterations)),
        masks: column(`lidar-scene-flow-${pass}-masks`, 'uint32', slots * sourceStride),
        statuses: column(`lidar-scene-flow-${pass}-status`, 'uint32', slots * ALIGNED)
      });
      const wide = passColumns('coarse', coarse.iterations);
      const tight = passColumns('fine', fine.iterations);
      const graph = new StageGraph(device, {id: `lidar-scene-flow-${inputs.egoMotion.poseSource}`});
      addKernel(graph, {
        id: 'lidar-scene-flow-clear-detection-counts',
        invocationCount: detections,
        bindings: [['detectionCounts', detectionCounts, 'write']],
        body: 'detectionCounts[index] = 0u;'
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-pack-points',
        invocationCount: points,
        bindings: [
          ['points', inputs.points], ['count', inputs.pointCount], ['ground', inputs.groundMask],
          ['detections', inputs.pointDetections], ['current', current, 'write'],
          ['detectionCounts', detectionCounts, 'atomic']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL,
        body: /* wgsl */ `
let p = vec3f(points[3u*index], points[3u*index+1u], points[3u*index+2u]);
var detection = -2.0; // Ground, nonfinite or padding.
if (index < count[0] && ground[index] == 0u && finiteVector(p)) {
  detection = -1.0;
  let label = detections[index];
  if (label < ${detections}u) {
    detection = f32(label);
    atomicAdd(&detectionCounts[label], 1u);
  }
}
current[4u*index] = p.x;
current[4u*index+1u] = p.y;
current[4u*index+2u] = p.z;
current[4u*index+3u] = detection;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-compensate-sweep',
        invocationCount: points,
        bindings: [
          ['history', history], ['egoMotion', inputs.egoMotion.column], ['state', this.state],
          ['previous', previous, 'write']
        ],
        declarations: SCENE_FLOW_INVERSE_EGO_WGSL,
        body: /* wgsl */ `
let offset = 3u*index;
let point = vec3f(history[offset], history[offset+1u], history[offset+2u]);
var compensated = vec3f(${SENTINEL});
if (state[0] != 0u && point.x != ${SENTINEL}.0) { compensated = previousToCurrent(point); }
previous[offset] = compensated.x;
previous[offset+1u] = compensated.y;
previous[offset+2u] = compensated.z;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-clear-slots',
        invocationCount: slots * SLOT_WORDS,
        bindings: [['slotData', slotData, 'write']],
        body: 'slotData[index] = -1.0;'
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-select-clusters',
        invocationCount: detections,
        bindings: [
          ['centre', inputs.boxCenters], ['size', inputs.boxSizes], ['detectionCounts', detectionCounts],
          ['state', this.state], ['slotData', slotData, 'write'],
          ['detectionSlots', detectionSlots, 'write']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL + /* wgsl */ `
fn centreAt(row: u32) -> vec3f {
  return vec3f(centre[3u*row], centre[3u*row+1u], centre[3u*row+2u]);
}
fn sizeAt(row: u32) -> vec3f {
  return vec3f(size[3u*row], size[3u*row+1u], size[3u*row+2u]);
}
fn eligible(row: u32) -> bool {
  let extent = sizeAt(row);
  return detectionCounts[row] >= 3u && finiteVector(centreAt(row)) && finiteVector(extent) && all(extent > vec3f(0.0));
}
`,
        body: /* wgsl */ `
detectionSlots[index] = 0xffffffffu;
if (state[0] == 0u || !eligible(index)) { return; }
let p = centreAt(index);
let distance = dot(p, p);
var rank = 0u;
for (var row = 0u; row < ${detections}u; row++) {
  if (!eligible(row)) { continue; }
  let other = centreAt(row);
  let d = dot(other, other);
  if (d < distance || (d == distance && row < index)) {
    rank++;
    if (rank >= ${slots}u) { return; }
  }
}
let extent = 0.5 * sizeAt(index);
let width = length(extent.xy);
let crop = vec3f(width, width, extent.z) + vec3f(${coarse.maximumDistance});
let offset = rank * ${SLOT_WORDS}u;
slotData[offset] = f32(index);
for (var axis = 0u; axis < 3u; axis++) {
  slotData[offset+1u+axis] = p[axis];
  slotData[offset+4u+axis] = crop[axis];
}
detectionSlots[index] = rank;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-initialise-icp',
        invocationCount: slots,
        bindings: [
          ['parameters', wide.parameters, 'write'], ['source', source, 'write'],
          ['targets', target, 'write']
        ],
        body: /* wgsl */ `
let start = index * ${ALIGNED}u;
${Array.from(coarseInitial, (value, word) => `parameters[start+${word}u] = ${value};`).join('\n')}
for (var word = 0u; word < ${3 * sourceCapacity}u; word++) {
  source[index*${3 * sourceStride}u+word] = ${SENTINEL}.0;
}
for (var word = 0u; word < ${3 * targetCapacity}u; word++) {
  targets[index*${3 * targetStride}u+word] = ${SENTINEL}.0;
}
`
      });

      // Count and gather in sweep order. Per-slot tile prefixes make truncation deterministic
      // and let dense clusters sample across the sweep instead of taking its earliest rings.
      const tileSetup = /* wgsl */ `
let base = (index / ${tiles}u) * ${SLOT_WORDS}u;
let detection = slotData[base];
let centre = vec3f(slotData[base+1u], slotData[base+2u], slotData[base+3u]);
let crop = vec3f(slotData[base+4u], slotData[base+5u], slotData[base+6u]);
let start = (index % ${tiles}u) * ${TILE_SIZE}u;
`;
      const tileLoop = /* wgsl */ `
for (var row = start; row < min(start+${TILE_SIZE}u, ${points}u); row++) {
  let sourceMember = current[4u*row+3u] == detection;
  let prior = previousPoint(row);
  let p = prior - centre;
  let targetMember = prior.x != ${SENTINEL}.0 && all(abs(p) <= crop) &&
    all(p >= vec3f(${GRID.origin.join(', ')})) && all(p < vec3f(12, 12, 8));
`;
      addKernel(graph, {
        id: 'lidar-scene-flow-count-tiles',
        invocationCount: slots * tiles,
        bindings: [['slotData', slotData], ['current', current], ['previous', previous], ['tileRows', tileRows, 'write']],
        declarations: POINT_READS,
        body: /* wgsl */ `
${tileSetup}
var count = vec2u(0u);
if (detection >= 0.0) {
  ${tileLoop}
    count += vec2u(u32(sourceMember), u32(targetMember));
  }
}
tileRows[2u*index] = count.x;
tileRows[2u*index+1u] = count.y;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-prefix-tiles',
        invocationCount: slots,
        bindings: [['tileRows', tileRows, 'write'], ['totals', totals, 'write']],
        body: /* wgsl */ `
var count = vec2u(0u);
for (var tile = 0u; tile < ${tiles}u; tile++) {
  let row = 2u*(index*${tiles}u+tile);
  let found = vec2u(tileRows[row], tileRows[row+1u]);
  tileRows[row] = count.x;
  tileRows[row+1u] = count.y;
  count += found;
}
totals[2u*index] = count.x;
totals[2u*index+1u] = count.y;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-gather-tiles',
        invocationCount: slots * tiles,
        bindings: [
          ['slotData', slotData], ['current', current], ['previous', previous], ['tileRows', tileRows],
          ['totals', totals], ['source', source, 'write'], ['targets', target, 'write']
        ],
        declarations: POINT_READS,
        body: /* wgsl */ `
${tileSetup}
if (detection < 0.0) { return; }
let slot = index / ${tiles}u;
let found = max(vec2u(totals[2u*slot], totals[2u*slot+1u]), vec2u(1u));
let kept = min(found, vec2u(${sourceCapacity}u, ${targetCapacity}u));
var order = vec2u(tileRows[2u*index], tileRows[2u*index+1u]);
${tileLoop}
  let before = (order * kept) / found;
  order += vec2u(u32(sourceMember), u32(targetMember));
  let after = (order * kept) / found;
  if (after.x > before.x) {
    let offset = 3u*(slot*${sourceStride}u+before.x);
    let q = currentPoint(row) - centre;
    source[offset] = q.x;
    source[offset+1u] = q.y;
    source[offset+2u] = q.z;
  }
  if (after.y > before.y) {
    let offset = 3u*(slot*${targetStride}u+before.y);
    targets[offset] = p.x;
    targets[offset+1u] = p.y;
    targets[offset+2u] = p.z;
  }
}
`
      });
      const addPass = (name: string, settings: typeof coarse, pass: typeof wide) => {
        for (let slot = 0; slot < slots; slot++) {
          graph.add(new GPUPointCloudICP({
            id: `lidar-scene-flow-icp-${name}-${slot}`,
            metric: 'point-to-point',
            source: graph.view(source, sourceCapacity, slot * sourceStride),
            target: graph.view(target, targetCapacity, slot * targetStride),
            targetGrid: GRID,
            maximumDistance: settings.maximumDistance,
            robust: {method: 'tukey', scale: settings.robustScale},
            maximumIterations: settings.iterations,
            parameters: graph.view(pass.parameters, GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH, slot * ALIGNED),
            output: {
              transform: graph.view(pass.transforms, 16, slot * ALIGNED),
              history: graph.view(pass.history, settings.iterations, slot * aligned(settings.iterations)),
              inlierMask: graph.view(pass.masks, sourceCapacity, slot * sourceStride),
              status: graph.view(pass.statuses, 1, slot * ALIGNED)
            }
          }));
        }
      };
      addPass('coarse', coarse, wide);
      addKernel(graph, {
        id: 'lidar-scene-flow-seed-fine-pass',
        invocationCount: slots,
        bindings: [
          ['coarseTransform', wide.transforms], ['coarseStatus', wide.statuses],
          ['parameters', tight.parameters, 'write']
        ],
        body: /* wgsl */ `
let start = index * ${ALIGNED}u;
${Array.from(fineInitial, (value, word) => `parameters[start+${word}u] = ${value};`).join('\n')}
if (coarseStatus[start] <= 1u) {
  for (var word = 0u; word < 16u; word++) {
    parameters[start+${ICP_POSE_OFFSET}u+word] = coarseTransform[start+word];
  }
}
`
      });
      addPass('fine', fine, tight);

      const motionLoss = column('lidar-scene-flow-motion-loss', 'float32x2', slots * sourceCapacity);
      addKernel(graph, {
        id: 'lidar-scene-flow-score-motion',
        invocationCount: slots * sourceCapacity,
        bindings: [
          ['source', source], ['targets', target], ['totals', totals], ['transforms', tight.transforms],
          ['statuses', tight.statuses], ['loss', motionLoss, 'write']
        ],
        declarations: APPLY_FIT_WGSL,
        body: /* wgsl */ `
let slot = index / ${sourceCapacity}u;
let row = index % ${sourceCapacity}u;
if (row >= totals[2u*slot]) { return; }
// Each hypothesis gets the same capped squared loss, even with no in-radius neighbour.
let cap: f32 = ${fineInitial[1]};
var identityLoss = cap;
var fittedLoss = cap;
if (statuses[slot*${ALIGNED}u] <= 1u) {
  let base = 3u*(slot*${sourceStride}u+row);
  let point = vec3f(source[base], source[base+1u], source[base+2u]);
  let fitted = fittedPoint(slot, point);
  let first = slot * ${targetStride}u;
  let count = min(totals[2u*slot+1u], ${targetCapacity}u);
  for (var candidate = first; candidate < first+count; candidate++) {
    let targetRow = 3u * candidate;
    let q = vec3f(targets[targetRow], targets[targetRow+1u], targets[targetRow+2u]);
    let identityDelta = q - point;
    let fittedDelta = q - fitted;
    identityLoss = min(identityLoss, dot(identityDelta, identityDelta));
    fittedLoss = min(fittedLoss, dot(fittedDelta, fittedDelta));
  }
}
loss[2u*index] = identityLoss;
loss[2u*index+1u] = fittedLoss;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-summarise-clusters',
        invocationCount: slots,
        bindings: [
          ['slotData', slotData], ['totals', totals], ['masks', tight.masks], ['history', tight.history],
          ['statuses', tight.statuses], ['loss', motionLoss], ['summary', this.summary, 'write']
        ],
        body: /* wgsl */ `
let base = index * ${SUMMARY_WORDS}u;
let status = statuses[index*${ALIGNED}u];
let count = min(totals[2u*index], ${sourceCapacity}u);
let targetCount = min(totals[2u*index+1u], ${targetCapacity}u);
var inliers = 0u;
var lossSum = vec2f(0.0);
for (var row = 0u; row < count; row++) {
  inliers += masks[index*${sourceStride}u+row];
  let pair = 2u*(index*${sourceCapacity}u+row);
  lossSum += vec2f(loss[pair], loss[pair+1u]);
}
let meanLoss = lossSum / f32(max(1u, count));
let fraction = f32(inliers) / f32(max(1u, count));
let rms = history[3u*(index*${aligned(fine.iterations)}u+${fine.iterations - 1}u)+1u];
var confidence = 0.0;
if (status <= 1u && inliers >= 3u && fraction >= ${minimumInlierFraction} &&
    rms <= ${maximumResidual} && meanLoss.x - meanLoss.y > ${minimumMotionLossGain}) {
  confidence = fraction / (1.0 + rms / ${maximumResidual});
}
summary[base] = slotData[index*${SLOT_WORDS}u];
summary[base+1u] = f32(count);
summary[base+2u] = f32(targetCount);
summary[base+3u] = f32(status);
summary[base+4u] = f32(inliers);
summary[base+5u] = rms;
summary[base+${CONFIDENCE_WORD}u] = confidence;
summary[base+7u] = meanLoss.x;
summary[base+8u] = meanLoss.y;
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-publish',
        invocationCount: points,
        bindings: [
          ['current', current], ['detectionSlots', detectionSlots], ['slotData', slotData],
          ['transforms', tight.transforms], ['summary', this.summary], ['state', this.state],
          ['flow', this.columns.flow, 'write'], ['validity', this.columns.validity, 'write']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL + APPLY_FIT_WGSL,
        body: /* wgsl */ `
let detection = current[4u*index+3u];
let valid = state[0] != 0u && detection >= -1.0;
var motion = vec3f(0.0);
if (valid && detection >= 0.0) {
  let slot = detectionSlots[u32(detection)];
  if (slot < ${slots}u && summary[slot*${SUMMARY_WORDS}u+${CONFIDENCE_WORD}u] > 0.0) {
    let base = slot * ${SLOT_WORDS}u;
    let p = vec3f(current[4u*index], current[4u*index+1u], current[4u*index+2u]) -
      vec3f(slotData[base+1u], slotData[base+2u], slotData[base+3u]);
    let delta = p - fittedPoint(slot, p);
    if (finiteVector(delta)) { motion = delta; }
  }
}
flow[3u*index] = motion.x;
flow[3u*index+1u] = motion.y;
flow[3u*index+2u] = motion.z;
validity[index] = u32(valid);
`
      });
      addKernel(graph, {
        id: 'lidar-scene-flow-confidence-and-save-sweep',
        invocationCount: points,
        bindings: [
          ['detectionSlots', detectionSlots], ['summary', this.summary], ['current', current],
          ['confidence', this.columns.confidence, 'write'], ['history', history, 'write']
        ],
        declarations: CURRENT_POINT_WGSL,
        body: /* wgsl */ `
let detection = current[4u*index+3u];
var weight = 0.0;
var position = vec3f(${SENTINEL});
if (detection >= -1.0) { position = currentPoint(index); }
if (detection >= 0.0) {
  let slot = detectionSlots[u32(detection)];
  if (slot < ${slots}u) { weight = summary[slot*${SUMMARY_WORDS}u+${CONFIDENCE_WORD}u]; }
}
confidence[index] = weight;
history[3u*index] = position.x;
history[3u*index+1u] = position.y;
history[3u*index+2u] = position.z;
`
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  run(): void {
    this.prepare();
    this.resources.submit(this.graph, 'lidar-scene-flow');
  }

  encode(encoder: CommandEncoder): void {
    this.prepare();
    this.graph.encode(encoder, {parameters: undefined});
  }

  reset(): void {
    this.hasPrevious = false;
  }

  async readSummary() {
    const data = await readColumn(this.summary);
    const clusters = [];
    for (let slot = 0; slot < this.summary.length / SUMMARY_WORDS; slot++) {
      const word = (field: number) => data.getFloat32(4 * (slot * SUMMARY_WORDS + field), true);
      if (word(0) < 0) continue;
      clusters.push({
        detection: word(0), sourceCount: word(1), targetCount: word(2), status: word(3),
        inliers: word(4), residual: word(5), confidence: word(CONFIDENCE_WORD),
        identityLoss: word(7), fittedLoss: word(8)
      });
    }
    return {depthPoses: this.columns.depthPoses, compensationPoses: this.columns.compensationPoses, clusters};
  }

  /** Diagnostic read of one fixed ICP slot, including its padding rows. */
  async readGathered(slot: number): Promise<{source: Float32Array; target: Float32Array}> {
    if (!Number.isInteger(slot) || slot < 0 || slot >= this.capacities.slots) throw new Error('Invalid ICP slot');
    const read = async (kind: 'source' | 'target') => {
      const capacity = this.capacities[kind];
      const bytes = await this.gathered[kind].buffer.readAsync(12 * aligned(capacity) * slot, 12 * capacity);
      return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    const [source, target] = await Promise.all([read('source'), read('target')]);
    return {source, target};
  }

  destroy(): void {
    this.resources.destroy();
  }

  private prepare(): void {
    this.state.buffer.write(Uint32Array.of(Number(this.hasPrevious)));
    this.hasPrevious = true;
  }
}
