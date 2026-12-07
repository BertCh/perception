// Score p_now - p_then on current-sweep LiDAR returns, in metres per sweep and current ego axes
// (x forward, y left, z up). Glue kernels accumulate EPE, coverage and dynamic/static counts
// by reference class. They use the sweep duration and the shared 0.5 m/s threshold. The CPU
// metrics module reduces class totals to reported means and accuracies. The reference is always
// recorded-pose compensation; each prediction carries its own recorded/odometry label.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addKernel, GPUResources, readColumn, StageGraph, type Column} from '../gpu/resources';
import type {SceneFlowEstimate, SceneFlowProvenance} from './scene-flow-camera';
import {SCENE_FLOW_FINITE_WGSL} from './scene-flow-ego-motion';
import {
  emptySceneFlowTotals, SCENE_FLOW_CLASSES, SCENE_FLOW_CLASS_CODE, SCENE_FLOW_PACKED_SPEED_WGSL,
  summarizeSceneFlow, type SceneFlowTotals
} from './scene-flow-metrics';
import type {SceneFlowReferenceColumns} from './scene-flow-reference';

const TILE_SIZE = 128;
const FIELDS = ['evaluated', 'covered', 'errorSum', 'correct'] as const;
const WORDS = SCENE_FLOW_CLASSES.length * FIELDS.length;

export class SceneFlowEvaluationStage implements SceneFlowProvenance {
  readonly depthPoses: SceneFlowProvenance['depthPoses'];
  readonly compensationPoses: SceneFlowProvenance['compensationPoses'];
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly summary: Column<'float32'>;

  constructor(device: Device, inputs: {reference: SceneFlowReferenceColumns; prediction: SceneFlowEstimate}) {
    const {reference, prediction} = inputs;
    this.depthPoses = prediction.depthPoses;
    this.compensationPoses = prediction.compensationPoses;
    const count = reference.classCodes.length;
    if (reference.flow.length !== count || prediction.flow.length !== count || prediction.validity.length !== count) {
      throw new Error('Scene flow evaluation needs estimates in current LiDAR return order');
    }
    this.resources = new GPUResources(device);
    try {
      const tiles = Math.ceil(count / TILE_SIZE);
      const partial = this.resources.column('scene-flow-metric-tiles', 'float32', tiles * WORDS);
      this.summary = this.resources.column('scene-flow-metric-summary', 'float32', WORDS);
      const graph = new StageGraph(device, {id: 'scene-flow-evaluation'});
      addKernel(graph, {
        id: 'scene-flow-score-tiles',
        invocationCount: tiles,
        bindings: [
          ['classes', reference.classCodes], ['truth', reference.flow], ['seconds', reference.seconds],
          ['prediction', prediction.flow], ['validity', prediction.validity], ['partial', partial, 'write']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL + SCENE_FLOW_PACKED_SPEED_WGSL,
        body: /* wgsl */ `
var totals: array<vec4f, ${SCENE_FLOW_CLASSES.length}>;
let first = index * ${TILE_SIZE}u;
for (var row = first; row < min(first + ${TILE_SIZE}u, ${count}u); row++) {
  let code = classes[row];
  if (code == 0u || code > ${SCENE_FLOW_CLASSES.length}u) { continue; }
  let bucket = code - 1u;
  totals[bucket].x += 1.0;
  if (validity[row] == 0u) { continue; }
  let base = 3u * row;
  let flow = vec3f(prediction[base], prediction[base+1u], prediction[base+2u]);
  if (!finiteVector(flow)) { continue; }
  let expected = vec3f(truth[base], truth[base+1u], truth[base+2u]);
  let moving = isDynamicPackedSceneFlow(flow, seconds[0]);
  totals[bucket].y += 1.0;
  totals[bucket].z += length(flow - expected);
  totals[bucket].w += f32(moving == (code == ${SCENE_FLOW_CLASS_CODE.foregroundDynamic}u));
}
for (var bucket = 0u; bucket < ${SCENE_FLOW_CLASSES.length}u; bucket++) {
  for (var field = 0u; field < ${FIELDS.length}u; field++) {
    partial[index * ${WORDS}u + bucket * ${FIELDS.length}u + field] = totals[bucket][field];
  }
}
`
      });
      addKernel(graph, {
        id: 'scene-flow-score-reduce',
        invocationCount: WORDS,
        bindings: [['partial', partial], ['summary', this.summary, 'write']],
        body: /* wgsl */ `
var total = 0.0;
for (var tile = 0u; tile < ${tiles}u; tile++) {
  total += partial[tile * ${WORDS}u + index];
}
summary[index] = total;
`
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  run(): void {
    this.resources.submit(this.graph, 'scene-flow-evaluation');
  }

  encode(encoder: CommandEncoder): void {
    this.graph.encode(encoder, {parameters: undefined});
  }

  reset(): void {
    this.summary.buffer.write(new Float32Array(WORDS));
  }

  async readSummary() {
    const packed = await readColumn(this.summary);
    const totals: SceneFlowTotals = emptySceneFlowTotals();
    for (const [bucket, name] of SCENE_FLOW_CLASSES.entries()) {
      for (const [field, key] of FIELDS.entries()) {
        totals[name][key] = packed.getFloat32(4 * (bucket * FIELDS.length + field), true);
      }
    }
    return {depthPoses: this.depthPoses, compensationPoses: this.compensationPoses, totals, ...summarizeSceneFlow(totals)};
  }

  destroy(): void {
    this.resources.destroy();
  }
}
