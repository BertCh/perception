// Fuse current-sweep LiDAR and projected camera flow, p_now - p_then in metres per sweep and
// current ego axes (x forward, y left, z up). Speed divides by the elapsed sweep seconds.
// LiDAR confidence combines the toolkit ICP's accepted status, inlier fraction and residual.
// Camera confidence requires three samples on the detection, increases with coverage, and drops
// with the cluster's RMS vector scatter and the sample's distance from the mean. A camera vector
// below the confidence floor is ignored. If both estimates agree within 0.35 m, blend by confidence;
// otherwise use the higher confidence (ties favour LiDAR). The static LiDAR fallback has zero
// confidence. Camera vectors are used only within clusters, where agreement can be measured.
// Glue kernels collect moments and apply the rule. CPU functions below provide its oracle.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addKernel, GPUResources, StageGraph, type Column} from '../gpu/resources';
import type {SceneFlowEstimate} from './scene-flow-camera';
import {SCENE_FLOW_FINITE_WGSL} from './scene-flow-ego-motion';
import type {LidarSceneFlowColumns} from './scene-flow-lidar';
import type {SceneFlowVector} from './scene-flow-metrics';

const MIN_SAMPLES = 3;
const FULL_COVERAGE = 0.3;
const SCATTER_SCALE = 0.25;
const SAMPLE_SCALE = 0.4;
const CAMERA_FLOOR = 0.2;
const BLEND_DISTANCE = 0.35;
const CAMERA_LIMIT = 12;
const VECTOR_QUANTISATION = 1024;
const ENERGY_QUANTISATION = 64;
const STATS_WORDS = 6;

// Explicit nearest integer with ties to even, including signed vector components.
function quantiseMoment(value: number): number {
  const lower = Math.floor(value);
  const fraction = value - lower;
  return lower + Number(fraction > 0.5 || (fraction === 0.5 && (lower & 1) !== 0));
}

const QUANTISE_MOMENT_WGSL = /* wgsl */ `
fn quantiseMoment(value: f32) -> i32 {
  let lower = floor(value);
  let fraction = value - lower;
  let odd = (i32(lower) & 1) != 0;
  return i32(lower) + i32(fraction > 0.5 || (fraction == 0.5 && odd));
}
`;

export type CameraClusterStatistics = {mean: SceneFlowVector; weight: number};

// Match the storage and arithmetic precision of WGSL, including the decision thresholds.
const f32 = Math.fround;
const packedVector = ([x, y, z]: SceneFlowVector): SceneFlowVector => [f32(x), f32(y), f32(z)];

function squaredLength([x, y, z]: SceneFlowVector): number {
  return f32(f32(f32(x * x) + f32(y * y)) + f32(z * z));
}

function subtract(a: SceneFlowVector, b: SceneFlowVector): SceneFlowVector {
  return [f32(a[0] - b[0]), f32(a[1] - b[1]), f32(a[2] - b[2])];
}

const SQUARED_LENGTH_WGSL = /* wgsl */ `
fn squaredLength(value: vec3f) -> f32 {
  return (value.x * value.x + value.y * value.y) + value.z * value.z;
}
`;

function packedCoverage(count: number, clusterSize: number): number {
  return Math.min(1, f32(f32(count) / f32(f32(clusterSize) * f32(FULL_COVERAGE))));
}

/** Round on the CPU once so a GPU's division error cannot admit below-floor coverage. */
function minimumCameraSamples(clusterSize: number): number {
  if (clusterSize === 0) return MIN_SAMPLES;
  const floor = f32(CAMERA_FLOOR);
  let count = Math.max(MIN_SAMPLES, Math.ceil(clusterSize * FULL_COVERAGE * CAMERA_FLOOR));
  while (count > MIN_SAMPLES && packedCoverage(count - 1, clusterSize) >= floor) count--;
  while (packedCoverage(count, clusterSize) < floor) count++;
  return count;
}

export function cameraClusterStatistics(
  samples: readonly SceneFlowVector[], clusterSize: number
): CameraClusterStatistics {
  const usable = samples.map(packedVector).filter(sample => f32(Math.sqrt(squaredLength(sample))) <= CAMERA_LIMIT);
  if (!Number.isSafeInteger(clusterSize) || clusterSize <= 0 || usable.length < minimumCameraSamples(clusterSize)) {
    return {mean: [0, 0, 0], weight: 0};
  }
  // Match the bounded fixed-point moments used for the GPU atomic accumulation.
  const sum = [0, 0, 0];
  let energy = 0;
  for (const sample of usable) {
    for (const [axis, value] of sample.entries()) sum[axis] += quantiseMoment(value * VECTOR_QUANTISATION);
    energy += quantiseMoment(squaredLength(sample) * ENERGY_QUANTISATION);
  }
  const count = f32(usable.length);
  const divisor = f32(count * VECTOR_QUANTISATION);
  const mean: SceneFlowVector = [f32(f32(sum[0]) / divisor), f32(f32(sum[1]) / divisor), f32(f32(sum[2]) / divisor)];
  const meanEnergy = f32(f32(energy) / f32(count * ENERGY_QUANTISATION));
  const scatter = f32(Math.sqrt(Math.max(0, f32(meanEnergy - squaredLength(mean)))));
  const coverage = packedCoverage(usable.length, clusterSize);
  const weight = f32(coverage / f32(1 + f32(scatter / SCATTER_SCALE)));
  return {mean, weight};
}

export function fuseSceneFlow(
  lidar: SceneFlowVector, lidarConfidence: number, camera: SceneFlowVector | null,
  statistics: CameraClusterStatistics
): SceneFlowVector {
  if (!camera) return lidar;
  const view = packedVector(camera);
  if (!(f32(Math.sqrt(squaredLength(view))) <= CAMERA_LIMIT)) return lidar;
  const delta = subtract(view, statistics.mean);
  const scale = f32(SAMPLE_SCALE);
  const offset: SceneFlowVector = [f32(delta[0] / scale), f32(delta[1] / scale), f32(delta[2] / scale)];
  const weight = f32(f32(statistics.weight) / f32(1 + squaredLength(offset)));
  if (!(weight >= f32(CAMERA_FLOOR))) return lidar;
  const lidarWeight = f32(lidarConfidence);
  if (lidarWeight <= 0) return camera;
  const disagreement = f32(Math.sqrt(squaredLength(subtract(packedVector(lidar), view))));
  if (disagreement > f32(BLEND_DISTANCE)) return weight > lidarWeight ? camera : lidar;
  const share = f32(weight / f32(weight + lidarWeight));
  return [
    lidar[0] + (camera[0] - lidar[0]) * share,
    lidar[1] + (camera[1] - lidar[1]) * share,
    lidar[2] + (camera[2] - lidar[2]) * share
  ];
}

export type FusedSceneFlowInputs = {
  lidar: LidarSceneFlowColumns;
  camera: SceneFlowEstimate;
  pointDetections: Column<'uint32'>;
  detectionCapacity: number;
};

export class FusedSceneFlowStage {
  readonly columns: SceneFlowEstimate;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;

  constructor(device: Device, inputs: FusedSceneFlowInputs) {
    const {lidar, camera, pointDetections, detectionCapacity: detections} = inputs;
    const points = pointDetections.length;
    if (!Number.isSafeInteger(detections) || detections < 1 || lidar.compensationPoses !== camera.compensationPoses || [lidar.flow, lidar.validity, lidar.confidence,
        camera.flow, camera.validity].some(column => column.length !== points)) {
      throw new Error('Scene flow fusion needs LiDAR and projected camera estimates with the same pose source and rows');
    }
    // Each of the signed fixed-point sums must fit in i32 even if all returns share a detection.
    if (points * Math.ceil(Math.max(CAMERA_LIMIT * VECTOR_QUANTISATION,
        CAMERA_LIMIT ** 2 * ENERGY_QUANTISATION)) > 0x7fffffff) {
      throw new Error('Too many points for scene-flow fusion moments');
    }
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      this.columns = {
        flow: column('fused-scene-flow', 'float32x3', points),
        validity: lidar.validity,
        depthPoses: camera.depthPoses,
        compensationPoses: lidar.compensationPoses
      };
      const moments = column('scene-flow-fusion-moments', 'uint32', detections * STATS_WORDS);
      const cluster = column('scene-flow-fusion-cluster-confidence', 'float32x4', detections);
      const minimumSamples = column('scene-flow-fusion-minimum-camera-samples', 'uint32', points + 1,
        Uint32Array.from({length: points + 1}, (_, clusterSize) => minimumCameraSamples(clusterSize)));
      const candidates = column('scene-flow-fusion-camera-candidates', 'float32x4', points);
      const graph = new StageGraph(device, {id: `fused-scene-flow-${lidar.compensationPoses}`});
      addKernel(graph, {
        id: 'scene-flow-fusion-clear-moments',
        invocationCount: moments.length,
        bindings: [['moments', moments, 'write']],
        body: 'moments[index] = 0u;'
      });
      addKernel(graph, {
        id: 'scene-flow-fusion-accumulate',
        invocationCount: points,
        bindings: [
          ['detections', pointDetections], ['pointValidity', lidar.validity],
          ['camera', camera.flow], ['cameraValidity', camera.validity], ['moments', moments, 'atomic'],
          ['candidates', candidates, 'write']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL + QUANTISE_MOMENT_WGSL + SQUARED_LENGTH_WGSL,
        body: /* wgsl */ `
let candidate = 4u * index;
candidates[candidate+3u] = 0.0;
let detection = detections[index];
if (pointValidity[index] == 0u || detection >= ${detections}u) { return; }
let base = detection * ${STATS_WORDS}u;
atomicAdd(&moments[base], 1u);
if (cameraValidity[index] == 0u) { return; }
let row = 3u * index;
let flow = vec3f(camera[row], camera[row+1u], camera[row+2u]);
if (!finiteVector(flow) || sqrt(squaredLength(flow)) > ${CAMERA_LIMIT}.0) { return; }
atomicAdd(&moments[base+1u], 1u);
for (var axis = 0u; axis < 3u; axis++) {
  atomicAdd(&moments[base+2u+axis], bitcast<u32>(quantiseMoment(flow[axis] * ${VECTOR_QUANTISATION}.0)));
  candidates[candidate+axis] = flow[axis];
}
atomicAdd(&moments[base+5u], u32(quantiseMoment(squaredLength(flow) * ${ENERGY_QUANTISATION}.0)));
candidates[candidate+3u] = 1.0;
`
      });
      addKernel(graph, {
        id: 'scene-flow-fusion-cluster-confidence',
        invocationCount: detections,
        bindings: [['moments', moments], ['minimumSamples', minimumSamples], ['cluster', cluster, 'write']],
        declarations: SQUARED_LENGTH_WGSL,
        body: /* wgsl */ `
let base = index * ${STATS_WORDS}u;
let count = moments[base+1u];
let row = 4u * index;
var mean = vec3f(0.0);
var weight = 0.0;
if (count >= minimumSamples[moments[base]]) {
  mean = vec3f(
    f32(bitcast<i32>(moments[base+2u])), f32(bitcast<i32>(moments[base+3u])), f32(bitcast<i32>(moments[base+4u]))
  ) / (f32(count) * ${VECTOR_QUANTISATION}.0);
  let energy = f32(moments[base+5u]) / (f32(count) * ${ENERGY_QUANTISATION}.0);
  let scatter = sqrt(max(0.0, energy - squaredLength(mean)));
  let coverage = clamp(f32(count) / (f32(moments[base]) * ${FULL_COVERAGE}), ${CAMERA_FLOOR}, 1.0);
  weight = coverage / (1.0 + scatter / ${SCATTER_SCALE});
}
cluster[row] = mean.x;
cluster[row+1u] = mean.y;
cluster[row+2u] = mean.z;
cluster[row+3u] = weight;
`
      });
      addKernel(graph, {
        id: 'scene-flow-fusion-publish',
        invocationCount: points,
        bindings: [
          ['detections', pointDetections], ['lidar', lidar.flow], ['lidarConfidence', lidar.confidence],
          ['candidates', candidates], ['cluster', cluster], ['outputFlow', this.columns.flow, 'write']
        ],
        declarations: SQUARED_LENGTH_WGSL,
        body: /* wgsl */ `
let row = 3u * index;
let candidate = 4u * index;
var flow = vec3f(lidar[row], lidar[row+1u], lidar[row+2u]);
if (candidates[candidate+3u] != 0.0) {
  let slot = 4u * detections[index];
  let cameraFlow = vec3f(candidates[candidate], candidates[candidate+1u], candidates[candidate+2u]);
  let mean = vec3f(cluster[slot], cluster[slot+1u], cluster[slot+2u]);
  let offset = (cameraFlow - mean) / ${SAMPLE_SCALE};
  let weight = cluster[slot+3u] / (1.0 + squaredLength(offset));
  let lidarWeight = lidarConfidence[index];
  if (weight >= ${CAMERA_FLOOR}) {
    if (lidarWeight <= 0.0) {
      flow = cameraFlow;
    } else if (sqrt(squaredLength(flow - cameraFlow)) <= ${BLEND_DISTANCE}) {
      flow = mix(flow, cameraFlow, weight / (weight + lidarWeight));
    } else if (weight > lidarWeight) {
      flow = cameraFlow;
    }
  }
}
outputFlow[row] = flow.x;
outputFlow[row+1u] = flow.y;
outputFlow[row+2u] = flow.z;
`
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  run(): void {
    this.resources.submit(this.graph, 'fused-scene-flow');
  }

  encode(encoder: CommandEncoder): void {
    this.graph.encode(encoder, {parameters: undefined});
  }

  /** Stateless between encodings. The producer stages reset their own history. */
  reset(): void {}

  destroy(): void {
    this.resources.destroy();
  }
}
