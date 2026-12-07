// Sample camera scene flow at current-sweep LiDAR returns. One glue kernel projects using the
// pipeline's rectified camera table. The first camera where the return agrees with the visible
// axial LiDAR depth owns the sample. Unknown flow at that pixel stays unknown.
// Vectors stay p_now - p_then with ego compensation, metres per sweep in current ego axes
// (x forward, y left, z up). Divide their length by elapsed sweep seconds for speed.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addKernel, GPUResources, StageGraph, type Column} from '../gpu/resources';
import {getCameraTableWGSL, WORK_PIXELS} from '../perception/rig';
import type {SceneFlowEstimate} from './scene-flow-camera';
import {SCENE_FLOW_FINITE_WGSL} from './scene-flow-ego-motion';
import type {SceneFlowPoints} from './scene-flow-reference';

export type CameraSceneFlowProjectionInputs = SceneFlowPoints & {
  cameraTable: Column<'float32'>;
  lidarDepth: Column<'float32'>;
  lidarValidity: Column<'uint32'>;
  camera: SceneFlowEstimate;
};

export class CameraSceneFlowProjectionStage {
  readonly columns: SceneFlowEstimate;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;

  constructor(device: Device, inputs: CameraSceneFlowProjectionInputs, settings: {depthTolerance?: number} = {}) {
    const tolerance = settings.depthTolerance ?? 0.05;
    const cameraCount = inputs.lidarDepth.length / WORK_PIXELS;
    if (!Number.isInteger(cameraCount) || cameraCount < 1 ||
        inputs.lidarValidity.length !== inputs.lidarDepth.length ||
        inputs.camera.flow.length !== inputs.lidarDepth.length ||
        inputs.camera.validity.length !== inputs.lidarDepth.length ||
        !Number.isFinite(Math.fround(tolerance)) || tolerance < 0) {
      throw new Error('Invalid scene-flow projection raster or tolerance');
    }
    this.resources = new GPUResources(device);
    try {
      const count = inputs.points.length;
      this.columns = {
        flow: this.resources.column('projected-scene-flow', 'float32x3', count),
        validity: this.resources.column('projected-scene-flow-validity', 'uint32', count),
        depthPoses: inputs.camera.depthPoses,
        compensationPoses: inputs.camera.compensationPoses
      };
      const graph = new StageGraph(device, {id: 'scene-flow-projection'});
      const visiblePixel = this.resources.column('scene-flow-visible-pixel', 'sint32', count);
      addKernel(graph, {
        id: 'scene-flow-find-visible-camera',
        invocationCount: count,
        bindings: [
          ['points', inputs.points], ['pointCount', inputs.pointCount], ['cameraTable', inputs.cameraTable],
          ['depth', inputs.lidarDepth], ['depthValidity', inputs.lidarValidity], ['firstPixel', visiblePixel, 'write']
        ],
        declarations: getCameraTableWGSL(cameraCount) + SCENE_FLOW_FINITE_WGSL,
        body: /* wgsl */ `
firstPixel[index] = -1;
if (index >= pointCount[0]) { return; }
let point = vec3f(points[3u*index], points[3u*index+1u], points[3u*index+2u]);
if (!finiteVector(point)) { return; }
for (var camera = 0u; camera < CAMERA_COUNT; camera++) {
  let projection = projectToRigCamera(loadRigCamera(camera), camera, point);
  if (projection.pixel < 0) { continue; }
  let pixel = u32(projection.pixel);
  if (depthValidity[pixel] != 0u && abs(depth[pixel] - projection.depth) <= ${tolerance}) {
    firstPixel[index] = projection.pixel;
    return;
  }
}
`
      });
      addKernel(graph, {
        id: 'scene-flow-sample-visible-camera',
        invocationCount: count,
        bindings: [
          ['firstPixel', visiblePixel], ['rasterFlow', inputs.camera.flow], ['rasterValidity', inputs.camera.validity],
          ['flow', this.columns.flow, 'write'], ['validity', this.columns.validity, 'write']
        ],
        body: /* wgsl */ `
let pixel = firstPixel[index];
var estimate = vec3f(0.0);
var valid = 0u;
if (pixel >= 0 && rasterValidity[u32(pixel)] != 0u) {
  let base = 3u * u32(pixel);
  estimate = vec3f(rasterFlow[base], rasterFlow[base+1u], rasterFlow[base+2u]);
  valid = 1u;
}
let row = 3u * index;
flow[row] = estimate.x;
flow[row+1u] = estimate.y;
flow[row+2u] = estimate.z;
validity[index] = valid;
`
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  run(): void {
    this.resources.submit(this.graph, 'scene-flow-projection');
  }

  encode(encoder: CommandEncoder): void {
    this.graph.encode(encoder, {parameters: undefined});
  }

  reset(): void {
    this.columns.validity.buffer.write(new Uint32Array(this.columns.validity.length));
  }

  destroy(): void {
    this.resources.destroy();
  }
}
