// Common ego-motion input for scene flow. Its 12 float32 words are row-major [R | t], current
// ego -> previous ego. Scene flow is attached to the current sweep: p_now - p_then in current
// ego axes (x forward, y left, z up), metres per sweep. Speed uses the elapsed sweep seconds.
// Recorded poses are composed in float64. A glue kernel transposes the odometry storage layout
// on the GPU; neither the camera nor the LiDAR stage needs an odometry readback.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addKernel, GPUResources, readColumn, StageGraph, type Column} from '../gpu/resources';
import {getStep, identityPose} from './odometry-trajectory';

export type SceneFlowPoseSource = 'recorded' | 'odometry';
export type SceneFlowEgoInput = {
  readonly column: Column<'float32'>;
  readonly poseSource: SceneFlowPoseSource;
};

export class SceneFlowEgoMotion implements SceneFlowEgoInput {
  readonly column: Column<'float32'>;
  readonly poseSource: SceneFlowPoseSource;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;

  constructor(device: Device, inputs: {transform?: Column<'float32'>} = {}) {
    const {transform} = inputs;
    if (transform && transform.length !== 16) throw new Error('Scene flow needs a 4 × 4 odometry transform');
    this.poseSource = transform ? 'odometry' : 'recorded';
    this.resources = new GPUResources(device);
    try {
      this.column = this.resources.column('scene-flow-ego-motion', 'float32', 12, Float32Array.from(identityPose()));
      const graph = new StageGraph(device, {id: `scene-flow-ego-${this.poseSource}`});
      if (transform) {
        addKernel(graph, {
          id: 'scene-flow-odometry-layout',
          invocationCount: 12,
          bindings: [['transform', transform], ['motion', this.column, 'write']],
          body: 'motion[index] = transform[(index % 4u) * 4u + index / 4u];'
        });
      }
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Supply the two sweep poses. On the first sweep use its pose for both arguments. */
  setRecorded(previousEgoToLocal: ArrayLike<number>, currentEgoToLocal: ArrayLike<number>): void {
    if (this.poseSource !== 'recorded') throw new Error('This scene-flow motion column is supplied by odometry');
    this.column.buffer.write(Float32Array.from(getStep(previousEgoToLocal, currentEgoToLocal)));
  }

  run(): void {
    if (this.poseSource === 'odometry') this.resources.submit(this.graph, 'scene-flow-ego-odometry');
  }

  encode(encoder: CommandEncoder): void {
    if (this.poseSource === 'odometry') this.graph.encode(encoder, {parameters: undefined});
  }

  reset(): void {
    this.column.buffer.write(Float32Array.from(identityPose()));
  }

  readMotion(): Promise<DataView> {
    return readColumn(this.column);
  }

  destroy(): void {
    this.resources.destroy();
  }
}

/** Shared inverse of a rigid current -> previous pose, for kernels binding `egoMotion`. */
export const SCENE_FLOW_INVERSE_EGO_WGSL = /* wgsl */ `
fn previousToCurrentRotation() -> mat3x3f {
  return mat3x3f(
    vec3f(egoMotion[0], egoMotion[1], egoMotion[2]),
    vec3f(egoMotion[4], egoMotion[5], egoMotion[6]),
    vec3f(egoMotion[8], egoMotion[9], egoMotion[10]));
}

fn previousToCurrent(point: vec3f) -> vec3f {
  return previousToCurrentRotation() * (point - vec3f(egoMotion[3], egoMotion[7], egoMotion[11]));
}
`;

export const SCENE_FLOW_FINITE_WGSL = /* wgsl */ `
fn finiteVector(value: vec3f) -> bool {
  return all((bitcast<vec3u>(value) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u));
}
`;

export function getSweepSeconds(previousNanoseconds: bigint, currentNanoseconds: bigint): number {
  const seconds = Number(currentNanoseconds - previousNanoseconds) / 1e9;
  if (!(seconds > 0) || !Number.isFinite(seconds)) throw new Error('Scene flow needs increasing sweep timestamps');
  return seconds;
}
