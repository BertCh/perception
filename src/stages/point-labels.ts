// Colours for the LiDAR cloud that show what the object stage made of each return: ground,
// an object instance (one colour per track), or neither.

import {Buffer, type Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUResources, StageGraph, addKernel, type Column} from '../gpu/resources';

export type PointLabelInputs = {
  pointCount: Column<'uint32'>;
  /** Per return: nonzero where the return was classified as ground. */
  groundMask: Column<'uint32'>;
  /** Per return: detection slot of its instance, or 0xffffffff. */
  pointDetections: Column<'uint32'>;
  /** Per detection slot: persistent track id, or 0xffffffff. */
  boxTrackIds: Column<'uint32'>;
};

/** Packed rgba8, red in the low byte. */
const GROUND_COLOR = '0xff466a8cu';
const UNASSIGNED_COLOR = '0xffa8a29cu';

export class PointLabelStage {
  /** Packed rgba8 per return, ready as a normalized vertex attribute. */
  readonly colors: Column<'uint32'>;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;

  constructor(device: Device, inputs: PointLabelInputs) {
    this.resources = new GPUResources(device);
    try {
      const pointCapacity = inputs.groundMask.length;
      this.colors = this.resources.column('label-colors', 'uint32', pointCapacity, undefined, Buffer.VERTEX);
      const graph = new StageGraph(device, {id: 'point-labels'});
      addKernel(graph, {
        id: 'colour-labels',
        invocationCount: pointCapacity,
        bindings: [
          ['pointCount', inputs.pointCount],
          ['ground', inputs.groundMask],
          ['detections', inputs.pointDetections],
          ['trackIds', inputs.boxTrackIds],
          ['colors', this.colors, 'write']
        ],
        declarations: /* wgsl */ `
          // A saturated colour per key, spread around the hue circle by the golden ratio.
          fn getInstanceColor(key: u32) -> u32 {
            let hue = fract(f32(key % 4096u) * 0.61803399);
            let rgb = clamp(abs(fract(vec3f(hue) + vec3f(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
            let bytes = vec3u(round(mix(vec3f(0.25), vec3f(1.0), rgb) * 255.0));
            return bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | 0xff000000u;
          }
        `,
        body: /* wgsl */ `
          var color = 0u;
          if (index < pointCount[0]) {
            let slot = detections[index];
            if (slot != 0xffffffffu) {
              // Tracked instances keep their colour from sweep to sweep.
              let track = trackIds[slot];
              color = getInstanceColor(select(track, slot, track == 0xffffffffu));
            } else if (ground[index] != 0u) {
              color = ${GROUND_COLOR};
            } else {
              color = ${UNASSIGNED_COLOR};
            }
          }
          colors[index] = color;
        `
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Colours the sweep the object stage has just run on. */
  run(): void {
    this.resources.submit(this.graph, 'point-labels');
  }

  destroy(): void {
    this.resources.destroy();
  }
}
