// A coloured point cloud from per-camera depth: the scene as the cameras alone reconstruct it.
// The toolkit's depth unprojection lifts every valid depth pixel of every ring camera into the ego
// frame, and one kernel places the points in the local frame with their image colours for deck.gl.

import {Buffer, type Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '@luma-contributors/analysis/analysis-core';
import {GPUDepthUnprojection} from '@luma-contributors/analysis/raster-analysis';
import {
  GPUResources,
  StageGraph,
  addKernel,
  rasterBand,
  readColumn,
  type Column
} from '../gpu/resources';
import {WORK_PIXELS, type RigCamera} from '../perception/rig';

/** Inputs in the pipeline's packing: one record or one working image per camera, camera-major. */
export type DepthCloudInputs = {
  rig: readonly Pick<RigCamera, 'index' | 'name' | 'width' | 'height'>[];
  /** `[fx, fy, cx, cy]` per camera. */
  intrinsics: Column<'float32'>;
  /** Camera-to-ego pose per camera. */
  cameraToRig: Column<'float32'>;
  /** Ego-to-local pose of the frame. */
  frameTable: Column<'float32'>;
  /** Packed rgba8 working images. */
  rgb: Column<'uint32'>;
  /** Axial depth in metres, and its validity. */
  depth: Column<'float32'>;
  validity: Column<'uint32'>;
};

/** Where rows without a point are parked, far outside any view. */
const PARKED = 1e6;

export class DepthCloudStage {
  /** One row per working pixel of every camera: local-frame xyz, parked where depth is missing. */
  readonly positions: Column<'float32x3'>;
  /** Packed rgba8 per row, ready as a normalized vertex attribute. */
  readonly colors: Column<'uint32'>;
  readonly pointCapacity: number;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly pointValidity: Column<'uint32'>;
  private readonly complete: Column<'uint32'>[] = [];

  constructor(device: Device, id: string, inputs: DepthCloudInputs) {
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const cameraCount = inputs.rig.length;
      const allPixels = cameraCount * WORK_PIXELS;
      this.pointCapacity = allPixels;
      this.positions = column(`${id}-cloud-positions`, 'float32x3', allPixels, undefined, Buffer.VERTEX);
      this.colors = column(`${id}-cloud-colors`, 'uint32', allPixels, undefined, Buffer.VERTEX);
      this.pointValidity = column(`${id}-point-validity`, 'uint32', allPixels);
      const egoPositions = column(`${id}-ego-positions`, 'float32x3', allPixels);
      const pixelRows = column(`${id}-pixel-rows`, 'uint32', allPixels);
      const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
      const {wordCount: pinholeWords} = GPU_PINHOLE_RECORD_LAYOUT;

      const graph = new StageGraph(device, {id: `${id}-depth-cloud`});
      for (const camera of inputs.rig) {
        const first = camera.index * WORK_PIXELS;
        const scalar = (name: string) => column(`${id}-${camera.name}-unprojection-${name}`, 'uint32', 1);
        const complete = scalar('complete');
        this.complete.push(complete);
        graph.add(
          new GPUDepthUnprojection({
            id: `${id}-${camera.name}-unprojection`,
            grid: {width: camera.width, height: camera.height},
            intrinsics: graph.view(inputs.intrinsics, pinholeWords, camera.index * pinholeWords),
            cameraToWorld: graph.view(inputs.cameraToRig, poseWords, camera.index * poseWords),
            depth: rasterBand(
              `${id}-${camera.name}-depth`,
              graph.view(inputs.depth, WORK_PIXELS, first),
              graph.view(inputs.validity, WORK_PIXELS, first)
            ),
            output: {
              positions: graph.view(egoPositions, WORK_PIXELS, first),
              pixelRows: graph.view(pixelRows, WORK_PIXELS, first),
              validity: graph.view(this.pointValidity, WORK_PIXELS, first),
              status: {
                complete: graph.view(complete),
                approximation: graph.view(scalar('approximation')),
                converged: graph.view(scalar('converged')),
                iterationLimitReached: graph.view(scalar('iteration-limit'))
              }
            }
          })
        );
      }
      addKernel(graph, {
        id: `${id}-place-cloud`,
        invocationCount: allPixels,
        bindings: [
          ['ego', egoPositions],
          ['valid', this.pointValidity],
          ['egoToLocal', inputs.frameTable],
          ['rgb', inputs.rgb],
          ['positions', this.positions, 'write'],
          ['colors', this.colors, 'write']
        ],
        // The unprojection is unstrided, so output row and source pixel share one index.
        body: /* wgsl */ `
          var position = vec3f(${PARKED});
          var color = 0u;
          if (valid[index] != 0u) {
            let point = vec3f(ego[3u * index], ego[3u * index + 1u], ego[3u * index + 2u]);
            position = vec3f(
              dot(vec3f(egoToLocal[0], egoToLocal[1], egoToLocal[2]), point) + egoToLocal[3],
              dot(vec3f(egoToLocal[4], egoToLocal[5], egoToLocal[6]), point) + egoToLocal[7],
              dot(vec3f(egoToLocal[8], egoToLocal[9], egoToLocal[10]), point) + egoToLocal[11]
            );
            color = rgb[index] | 0xff000000u;
          }
          positions[3u * index] = position.x;
          positions[3u * index + 1u] = position.y;
          positions[3u * index + 2u] = position.z;
          colors[index] = color;
        `
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Lifts the depth of the frame the pipeline has just run. */
  run(): void {
    this.resources.submit(this.graph, 'depth-cloud');
  }

  /** Points in the cloud, and whether every camera's unprojection certified its result. */
  async readSummary(): Promise<{pointCount: number; complete: boolean}> {
    const [validity, ...complete] = await Promise.all([
      readColumn(this.pointValidity),
      ...this.complete.map(readColumn)
    ]);
    let pointCount = 0;
    for (let offset = 0; offset < validity.byteLength; offset += 4) {
      if (validity.getUint32(offset, true) !== 0) pointCount++;
    }
    return {pointCount, complete: complete.every(word => word.getUint32(0, true) === 1)};
  }

  destroy(): void {
    this.resources.destroy();
  }
}
