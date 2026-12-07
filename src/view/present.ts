// Presentation passes that read the pipeline's storage columns directly: the camera insets and the
// bird's-eye map image. Nothing is read back to the CPU to draw them.

import {Texture} from '@luma.gl/core';
import {WebGPUBuffer, WebGPUTexture, type WebGPUDevice} from '@luma.gl/core/webgpu';
import {MAP, type MapColumns, type PerceptionPipeline} from '../perception/pipeline';
import {WORK_LONG_SIDE, WORK_PIXELS, WORK_SHORT_SIDE} from '../perception/rig';
import type {Column} from '../gpu/resources';

/** Flow residual, in pixels, drawn as full disagreement. */
const RESIDUAL_FULL_SCALE = 8;
const MAP_FORMAT: GPUTextureFormat = 'rgba8unorm';

// One full-screen triangle. The instance index carries a small per-draw selector.
const QUAD = /* wgsl */ `
struct Screen {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) selector: u32
}

@vertex fn vertexMain(
  @builtin(vertex_index) corner: u32,
  @builtin(instance_index) selector: u32
) -> Screen {
  let point = vec2f(f32((corner << 1u) & 2u), f32(corner & 2u));
  return Screen(vec4f(point * 2.0 - 1.0, 0.0, 1.0), vec2f(point.x, 1.0 - point.y), selector);
}

// Viridis, reversed so that near is bright. Input is 0 (near) to 1 (far).
fn depthRamp(value: f32) -> vec3f {
  let stops = array<vec3f, 5>(
    vec3f(0.993, 0.906, 0.144), vec3f(0.369, 0.789, 0.383), vec3f(0.128, 0.567, 0.551),
    vec3f(0.231, 0.322, 0.545), vec3f(0.267, 0.005, 0.329));
  let scaled = clamp(value, 0.0, 1.0) * 4.0;
  let lower = u32(min(floor(scaled), 3.0));
  return mix(stops[lower], stops[lower + 1u], scaled - f32(lower));
}
`;

// selector: bits 0-3 camera, bit 4 portrait, bit 5 overlay on, bit 6 overlay is a flow residual.
const CAMERA_FRAGMENT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> rgb: array<u32>;
@group(0) @binding(1) var<storage, read> depth: array<f32>;
@group(0) @binding(2) var<storage, read> validity: array<u32>;

@fragment fn fragmentMain(screen: Screen) -> @location(0) vec4f {
  let camera = screen.selector & 15u;
  let portrait = (screen.selector & 16u) != 0u;
  let size = select(
    vec2i(${WORK_LONG_SIDE}, ${WORK_SHORT_SIDE}), vec2i(${WORK_SHORT_SIDE}, ${WORK_LONG_SIDE}),
    portrait);
  let pixel = clamp(vec2i(screen.uv * vec2f(size)), vec2i(0), size - vec2i(1));
  let origin = camera * ${WORK_PIXELS}u;
  var color = unpack4x8unorm(rgb[origin + u32(pixel.y * size.x + pixel.x)]).rgb;
  if ((screen.selector & 32u) != 0u) {
    // A flow residual needs both of its validity bits: a measured flow and a geometric one.
    let residual = (screen.selector & 64u) != 0u;
    // Sparse returns are drawn two pixels wide so that single LiDAR hits stay visible. Among
    // them the nearest depth wins, or the largest residual.
    var found = false;
    var value = 0.0;
    for (var dy = 0; dy <= 1; dy++) {
      for (var dx = 0; dx <= 1; dx++) {
        let other = min(pixel + vec2i(dx, dy), size - vec2i(1));
        let index = origin + u32(other.y * size.x + other.x);
        let valid = select(validity[index] != 0u, (validity[index] & 3u) == 3u, residual);
        if (valid && (!found || ((depth[index] < value) != residual))) {
          value = depth[index];
          found = true;
        }
      }
    }
    if (found && residual) {
      // Agreement in teal, rising to red at ${RESIDUAL_FULL_SCALE} px of disagreement.
      let amount = clamp(value / ${RESIDUAL_FULL_SCALE}.0, 0.0, 1.0);
      color = mix(color, mix(vec3f(0.1, 0.85, 0.75), vec3f(1.0, 0.22, 0.2), amount), 0.9);
    } else if (found) {
      // Log scale from 2 m to 80 m.
      color = mix(color, depthRamp(log2(value / 2.0) / log2(40.0)), 0.85);
    }
  }
  return vec4f(color, 1.0);
}
`;

type MapImageColumns = Pick<MapColumns, 'logOdds' | 'validity'>;

function mapFragment(persistent: boolean): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> logOdds: array<i32>;
@group(0) @binding(1) var<storage, read> validity: array<u32>;

@fragment fn fragmentMain(screen: Screen) -> @location(0) vec4f {
  let size = vec2i(${MAP.width}, ${MAP.height});
  let cell = clamp(vec2i(screen.uv * vec2f(size)), vec2i(0), size - vec2i(1));
  let index = u32(cell.y * size.x + cell.x);
  if (validity[index] == 0u) {
    return vec4f(0.0);
  }
  // Evidence is stored in units of 1/1024. Use the display range of each map.
  let evidence = clamp(f32(logOdds[index]) / ${persistent ? '6144.0' : '4096.0'}, -1.0, 1.0);
  ${persistent ? /* wgsl */ `
  let strength = abs(evidence);
  let color = select(vec3f(0.16, 0.50, 0.62), vec3f(1.0, 0.70, 0.26), evidence > 0.0);
  let alpha = select(0.50, 1.0, evidence > 0.0) * strength;
  let intensity = 0.45 + 0.55 * strength;
  return vec4f(color * intensity * alpha, alpha);
  ` : /* wgsl */ `
  if (evidence > 0.0) {
    let alpha = 0.55 + 0.45 * evidence;
    return vec4f(mix(vec3f(0.93, 0.62, 0.22), vec3f(1.0, 0.93, 0.74), evidence) * alpha, alpha);
  }
  let alpha = 0.16 + 0.34 * -evidence;
  return vec4f(vec3f(0.16, 0.50, 0.62) * alpha, alpha);
  `}
}
`;
}

function makeRenderPipeline(device: WebGPUDevice, format: GPUTextureFormat, fragment: string) {
  const module = device.handle.createShaderModule({code: QUAD + fragment});
  return device.handle.createRenderPipeline({
    layout: 'auto',
    vertex: {module, entryPoint: 'vertexMain'},
    fragment: {module, entryPoint: 'fragmentMain', targets: [{format}]}
  });
}

function makeBindGroup(device: WebGPUDevice, pipeline: GPURenderPipeline, columns: Column[]) {
  return device.handle.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: columns.map(({buffer}, binding) => {
      if (!(buffer instanceof WebGPUBuffer)) throw new Error('Presentation needs WebGPU buffers');
      return {binding, resource: {buffer: buffer.handle}};
    })
  });
}

function drawQuad(
  encoder: GPUCommandEncoder,
  view: GPUTextureView,
  pipeline: GPURenderPipeline,
  bindings: GPUBindGroup,
  selector: number
): void {
  const pass = encoder.beginRenderPass({
    colorAttachments: [{view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0]}]
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindings);
  pass.draw(3, 1, 0, selector);
  pass.end();
}

/**
 * A per-camera raster to draw over the camera insets, in the pipeline's camera packing: depth in
 * metres with a validity word, or a flow residual in pixels with the flow stage's validity bits.
 */
export type CameraOverlay = {
  kind: 'depth' | 'residual';
  values: Column<'float32'>;
  validity: Column<'uint32'>;
};

export class Presenter {
  /** The bird's-eye map as an image, drawn on the ground by the scene view. */
  readonly mapTexture: WebGPUTexture;

  private readonly device: WebGPUDevice;
  private readonly pipeline: PerceptionPipeline;
  private readonly contexts: GPUCanvasContext[] = [];
  private readonly cameraPipeline: GPURenderPipeline;
  private readonly mapPipeline: GPURenderPipeline;
  private persistentMapPipeline?: GPURenderPipeline;
  private readonly cameraBindings = new Map<Column, GPUBindGroup>();
  private readonly mapBindings = new Map<MapImageColumns, GPUBindGroup>();
  private readonly persistentMapBindings = new Map<MapImageColumns, GPUBindGroup>();

  constructor(
    device: WebGPUDevice,
    pipeline: PerceptionPipeline,
    cameraCanvases: HTMLCanvasElement[]
  ) {
    this.device = device;
    this.pipeline = pipeline;
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    try {
      for (const [index, canvas] of cameraCanvases.entries()) {
        const camera = pipeline.rig[index];
        canvas.width = camera.width * 2;
        canvas.height = camera.height * 2;
        const context = canvas.getContext('webgpu');
        if (!context) throw new Error('Unable to configure a camera inset');
        this.contexts.push(context);
        context.configure({device: device.handle, format: canvasFormat, alphaMode: 'opaque'});
      }
      this.cameraPipeline = makeRenderPipeline(device, canvasFormat, CAMERA_FRAGMENT);
      this.mapPipeline = makeRenderPipeline(device, MAP_FORMAT, mapFragment(false));
      const texture = device.createTexture({
        id: 'birds-eye-map-image',
        format: MAP_FORMAT,
        width: MAP.width,
        height: MAP.height,
        usage: Texture.RENDER | Texture.SAMPLE,
        sampler: {minFilter: 'nearest', magFilter: 'nearest'}
      });
      if (!(texture instanceof WebGPUTexture)) throw new Error('Unable to allocate the map image');
      this.mapTexture = texture;
    } catch (error) {
      for (const context of this.contexts) context.unconfigure();
      throw error;
    }
  }

  /** Draws the camera insets, with an optional depth overlay, and the map image. */
  draw(overlay: CameraOverlay | null, map: MapImageColumns, persistent = false): void {
    const mapPipeline = persistent
      ? (this.persistentMapPipeline ??= makeRenderPipeline(this.device, MAP_FORMAT, mapFragment(true)))
      : this.mapPipeline;
    const cache = persistent ? this.persistentMapBindings : this.mapBindings;
    let mapBindings = cache.get(map);
    if (!mapBindings) {
      mapBindings = makeBindGroup(this.device, mapPipeline, [map.logOdds, map.validity]);
      cache.set(map, mapBindings);
    }
    // Without an overlay the shader never reads depth, but the layout still needs the bindings.
    const {columns} = this.pipeline;
    const depth = overlay?.values ?? columns.lidarDepth;
    let cameraBindings = this.cameraBindings.get(depth);
    if (!cameraBindings) {
      cameraBindings = makeBindGroup(this.device, this.cameraPipeline, [
        columns.rgb,
        depth,
        overlay?.validity ?? columns.lidarValidity
      ]);
      this.cameraBindings.set(depth, cameraBindings);
    }

    const encoder = this.device.handle.createCommandEncoder({label: 'perception-presentation'});
    drawQuad(encoder, this.mapTexture.handle.createView(), mapPipeline, mapBindings, 0);
    for (const [index, context] of this.contexts.entries()) {
      const camera = this.pipeline.rig[index];
      const selector =
        index |
        (camera.height > camera.width ? 16 : 0) |
        (overlay ? 32 : 0) |
        (overlay?.kind === 'residual' ? 64 : 0);
      drawQuad(
        encoder,
        context.getCurrentTexture().createView(),
        this.cameraPipeline,
        cameraBindings,
        selector
      );
    }
    this.device.handle.queue.submit([encoder.finish()]);
  }

  releaseMap(map: MapImageColumns): void {
    this.mapBindings.delete(map);
    this.persistentMapBindings.delete(map);
  }

  destroy(): void {
    this.mapBindings.clear();
    this.persistentMapBindings.clear();
    this.cameraBindings.clear();
    for (const context of this.contexts) context.unconfigure();
    this.mapTexture.destroy();
  }
}
