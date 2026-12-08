// Learned metric depth per ring camera: MoGe-2 ViT-S (MIT, Microsoft) through the toolkit's
// GPUImageGeometryEstimate. Every camera runs its own node on its rectified working image; all
// seven share one upload of the weights. The model estimates its own centred pinhole and a metric
// scale from the image alone: no pose, no LiDAR and no other frame.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUImageGeometryEstimate,
  type ImageGeometryWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {GPUResources, StageGraph, addKernel, rasterBand, readColumn, type Column} from '../gpu/resources';
import {WORK_PIXELS, type RigCamera} from '../perception/rig';
import {cameraMembershipFlags, DepthCarry, type DepthCarryPlacement, type DepthRaster} from './depth-carry';

/** Served from the gitignored mirror: see DATA.md for how the shards are produced. */
export const MOGE_WEIGHTS_URL = `${import.meta.env.BASE_URL}data/models/moge-2-vits/`;
const LAYOUT_FILE = 'moge-2-vits-normal-layout.json';

export type MoGeWeights = {
  layout: ImageGeometryWeightLayout & {shardFiles: string[]; sha256: string[]};
  shards: Float32Array[];
};

/** Fetches the packed MoGe-2 shards and checks each against the digest in the layout. */
export async function loadMoGeWeights(base = MOGE_WEIGHTS_URL): Promise<MoGeWeights | null> {
  const response = await fetch(base + LAYOUT_FILE);
  if (!response.ok || !(response.headers.get('content-type') ?? '').includes('json')) return null;
  const layout = (await response.json()) as MoGeWeights['layout'];
  const shards = await Promise.all(
    layout.shardFiles.map(async (file, index) => {
      const bytes = await (await fetch(base + file)).arrayBuffer();
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
      const hex = Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
      if (hex !== layout.sha256[index]) throw new Error(`MoGe-2 shard ${file} fails its digest`);
      return new Float32Array(bytes);
    })
  );
  return {layout, shards};
}

export type LearnedDepthInputs = {
  /** Caller-owned output lets downstream graphs survive a scheduling-mode change. */
  output?: DepthRaster;
  rig: readonly Pick<RigCamera, 'index' | 'name' | 'width' | 'height' | 'intrinsics'>[];
  /** Packed rgba8 working images, camera-major. */
  rgb: Column<'uint32'>;
  /**
   * This frame's camera table and ego-to-local pose. With them, cameras outside the group being
   * estimated are carried forward by the ego motion since their estimate; without them they hold
   * their last depth in place.
   */
  placement?: DepthCarryPlacement;
};

export type LearnedDepthOptions = {
  /** Encoder patch tokens per image. More is sharper and slower; 1200 is MoGe's default. */
  tokenBudget?: number;
  /** Camera-fit iterations; the toolkit default when omitted. The fitted FOV is not used for depth. */
  maximumIterations?: number;
  /**
   * Camera indices per schedulable group; `run(group)` estimates only that group's cameras and
   * carries the others' latest results forward. Default: one group of every camera.
   */
  cameraGroups?: readonly (readonly number[])[];
  /** Compile one estimate per camera so playback can choose any subset. */
  cameraScheduling?: 'dynamic';
};

export class LearnedDepthStage {
  /**
   * Metric axial depth per working pixel, camera-major, on the calibrated camera: the model's range
   * along each pixel's ray, divided by the length of that pixel's calibrated ray. The model fits
   * its own field of view, up to 25% off on this rig; range is what it predicts most directly.
   */
  readonly depth: Column<'float32'>;
  /** The model's own axial depth, in its fitted camera. */
  readonly modelDepth: Column<'float32'>;
  readonly validity: Column<'uint32'>;
  /** Horizontal and vertical field of view the model fitted, in degrees, per camera. */
  readonly fieldOfView: Column<'float32x2'>;

  /** Number of camera groups; `run(group)` takes 0 to groupCount - 1. */
  readonly groupCount: number;

  private readonly resources: GPUResources;
  private readonly graphs: CompiledGPUCommandGraph<undefined>[] = [];
  private readonly complete: Column<'uint32'>;
  private readonly carry: DepthCarry;
  private readonly carryGraphs: CompiledGPUCommandGraph<undefined>[] = [];
  private readonly refreshGraph?: CompiledGPUCommandGraph<undefined>;
  private readonly groups: readonly (readonly number[])[];
  private readonly cameraCount: number;
  private readonly dynamic?: {
    membership: Column<'uint32'>;
    estimates: DepthRaster;
    carry: CompiledGPUCommandGraph<undefined>;
    preview: CompiledGPUCommandGraph<undefined>;
    resolvePreview: CompiledGPUCommandGraph<undefined>;
  };

  constructor(device: Device, id: string, inputs: LearnedDepthInputs, weights: MoGeWeights, options: LearnedDepthOptions = {}) {
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const cameraCount = inputs.rig.length;
      this.cameraCount = cameraCount;
      const allPixels = cameraCount * WORK_PIXELS;
      if (inputs.output && [inputs.output.depth, inputs.output.validity].some(column => column.length !== allPixels)) {
        throw new Error('The shared depth output must match the camera-major working raster');
      }
      const shardColumns = weights.shards.map((shard, index) =>
        column(`${id}-moge-shard-${index}`, 'float32', shard.length, shard)
      );
      const planar = column(`${id}-planar-rgb`, 'float32', 3 * allPixels);
      this.depth = inputs.output?.depth ?? column(`${id}-learned-depth`, 'float32', allPixels);
      this.modelDepth = column(`${id}-learned-model-depth`, 'float32', allPixels);
      this.validity = inputs.output?.validity ?? column(`${id}-learned-validity`, 'uint32', allPixels);
      const estimateValidity = column(`${id}-learned-estimate-validity`, 'uint32', allPixels);
      const estimateDepth = column(`${id}-learned-estimate-depth`, 'float32', allPixels);
      this.carry = new DepthCarry(this.resources, `${id}-learned`, inputs.rig, inputs.placement);
      const estimate = {depth: estimateDepth, validity: estimateValidity};
      this.fieldOfView = column(`${id}-learned-fov`, 'float32x2', cameraCount);
      this.complete = column(`${id}-learned-complete`, 'uint32', cameraCount);
      const pointMap = column(`${id}-learned-points`, 'float32x3', allPixels);
      const scratch = (name: string) => column(`${id}-learned-${name}`, 'uint32', cameraCount);
      const [approximation, converged, iterationLimit, iterationCount, boundary] = [
        'approximation', 'converged', 'iteration-limit', 'iteration-count', 'boundary'
      ].map(scratch);

      const allCameras = inputs.rig.map(camera => camera.index);
      const dynamic = options.cameraScheduling === 'dynamic';
      if (dynamic && allCameras.some((camera, index) => camera !== index)) {
        throw new Error('Dynamic learned depth needs camera-major rig indices');
      }
      const groups = this.groups = options.cameraGroups ?? [allCameras];
      this.groupCount = groups.length;
      const estimateGroups = dynamic ? allCameras.map(camera => [camera]) : groups;
      for (const [group, members] of estimateGroups.entries()) {
        const graph = new StageGraph(device, {id: `${id}-learned-depth-${group}`});
        const dispatchPixels = dynamic ? WORK_PIXELS : allPixels;
        const pixelOffset = dynamic ? members[0] * WORK_PIXELS : 0;
        // Planar layout: camera, then channel, then pixel, so each camera's bands are contiguous.
        addKernel(graph, {
          id: `${id}-unpack-rgb`,
          invocationCount: dispatchPixels,
          bindings: [
            ['rgb', inputs.rgb],
            ['planar', planar, 'write']
          ],
          body: /* wgsl */ `
            let rasterIndex = index + ${pixelOffset}u;
            let camera = rasterIndex / ${WORK_PIXELS}u;
            let pixel = rasterIndex % ${WORK_PIXELS}u;
            let color = unpack4x8unorm(rgb[rasterIndex]);
            let base = camera * ${3 * WORK_PIXELS}u + pixel;
            planar[base] = color.r;
            planar[base + ${WORK_PIXELS}u] = color.g;
            planar[base + ${2 * WORK_PIXELS}u] = color.b;
          `
        });
        const buffers = shardColumns.map(shard => graph.view(shard));
        for (const camera of inputs.rig.filter(camera => members.includes(camera.index))) {
          const first = camera.index * WORK_PIXELS;
          const channel = (offset: number) =>
            rasterBand(`${id}-${camera.name}-rgb-${offset}`, graph.view(planar, WORK_PIXELS, 3 * first + offset * WORK_PIXELS));
          graph.add(
            new GPUImageGeometryEstimate({
              id: `${id}-${camera.name}-moge-${group}`,
              device,
              grid: {width: camera.width, height: camera.height},
              image: [channel(0), channel(1), channel(2)],
              weights: {layout: weights.layout, buffers},
              tokenBudget: options.tokenBudget,
              maximumIterations: options.maximumIterations,
              // The toolkit's blocked and Winograd kernels: about 48 ms a camera against 83 for the
              // reference path, within its checkpoint parity tolerance.
              executionMode: 'optimized',
              output: {
                pointMap: graph.view(pointMap, WORK_PIXELS, first),
                // No normals: the demo never uses them, and without the port the toolkit skips
                // MoGe-2's normal head, about a sixth of its time.
                depth: graph.view(this.modelDepth, WORK_PIXELS, first),
                validity: graph.view(estimateValidity, WORK_PIXELS, first),
                fieldOfView: graph.view(this.fieldOfView, 1, camera.index),
                cameraBoundary: graph.view(boundary, 1, camera.index),
                status: {
                  complete: graph.view(this.complete, 1, camera.index),
                  approximation: graph.view(approximation, 1, camera.index),
                  converged: graph.view(converged, 1, camera.index),
                  iterationLimitReached: graph.view(iterationLimit, 1, camera.index),
                  iterationCount: graph.view(iterationCount, 1, camera.index)
                }
              }
            })
          );
        }
        const intrinsics = inputs.rig.map(camera => `vec4f(${camera.intrinsics.map(v => Math.fround(v)).join(', ')})`);
        addKernel(graph, {
          id: `${id}-learned-range-to-depth`,
          invocationCount: dispatchPixels,
          bindings: [
            ['points', pointMap],
            ['depth', estimateDepth, 'write']
          ],
          declarations: /* wgsl */ `
            const INTRINSICS = array<vec4f, ${cameraCount}>(${intrinsics.join(', ')});
            const WIDTHS = array<u32, ${cameraCount}>(${inputs.rig.map(camera => `${camera.width}u`).join(', ')});
          `,
          body: /* wgsl */ `
            let rasterIndex = index + ${pixelOffset}u;
            let camera = rasterIndex / ${WORK_PIXELS}u;
            let local = rasterIndex % ${WORK_PIXELS}u;
            let k = INTRINSICS[camera];
            let pixel = vec2f(f32(local % WIDTHS[camera]), f32(local / WIDTHS[camera]));
            let ray = vec3f((pixel - k.zw) / k.xy, 1.0);
            let point = vec3f(points[3u * rasterIndex], points[3u * rasterIndex + 1u], points[3u * rasterIndex + 2u]);
            // NaN marks missing geometry and stays NaN; validity is unchanged.
            depth[rasterIndex] = length(point) / length(ray);
          `
        });
        if (!dynamic && groups.length === 1) this.carry.add(graph, members, estimate, this);
        this.graphs.push(this.resources.compile(graph));
        if (!dynamic && groups.length > 1) {
          const carryGraph = new StageGraph(device, {id: `${id}-learned-carry-${group}`});
          this.carry.add(carryGraph, members, estimate, this);
          this.carryGraphs.push(this.resources.compile(carryGraph));
        }
      }
      if (dynamic || groups.length > 1) {
        const graph = new StageGraph(device, {id: `${id}-learned-refresh`});
        this.carry.add(graph, dynamic ? allCameras : groups.flat(), estimate, this);
        this.refreshGraph = this.resources.compile(graph);
      }
      if (dynamic) {
        const membership = column(`${id}-learned-membership`, 'uint32', cameraCount);
        const compileCarry = (name: string, add: (graph: StageGraph) => void) => {
          const graph = new StageGraph(device, {id: `${id}-learned-${name}`});
          add(graph);
          return this.resources.compile(graph);
        };
        this.dynamic = {
          membership,
          estimates: estimate,
          carry: compileCarry('dynamic-carry', graph => this.carry.add(graph, membership, estimate, this)),
          preview: compileCarry('preview-carry', graph => this.carry.addPreview(graph, this)),
          resolvePreview: compileCarry('resolve-preview',
            graph => this.carry.add(graph, membership, estimate, this, 'zero', true))
        };
      }
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /**
   * Estimates one camera group (all cameras by default). Cameras outside it are carried forward
   * from their last estimate by the ego motion since, when the stage has the placement columns.
   */
  run(group = 0): void {
    if (this.dynamic) {
      this.runCameras(this.groups[group]);
      return;
    }
    this.resources.submit(this.graphs[group], 'learned-depth');
    const carryGraph = this.carryGraphs[group];
    if (carryGraph) this.resources.submit(carryGraph, 'learned-depth-carry');
  }

  /** Estimates every group, so every camera is fresh: after a seek, or on a paused frame. */
  runAll(): void {
    for (const graph of this.graphs) this.resources.submit(graph, 'learned-depth');
    if (this.refreshGraph) this.resources.submit(this.refreshGraph, 'learned-depth-refresh');
  }

  /** Publishes a warp of every previous key into depth/validity for pre-inference signals. */
  previewCarry(): void {
    if (!this.dynamic) throw new Error('Enable dynamic camera scheduling to preview carry');
    this.resources.submit(this.dynamic.preview, 'learned-depth-preview');
  }

  /**
   * Queues estimates for this subset. Other rows belong to earlier calls. A caller with its
   * own carry state can consume the estimate columns directly.
   */
  estimateCameras(cameras: readonly number[]): DepthRaster {
    if (!this.dynamic) throw new Error('Enable dynamic camera scheduling to select cameras');
    cameraMembershipFlags(this.cameraCount, cameras);
    this.submitCameras(cameras);
    return this.dynamic.estimates;
  }

  /** After previewCarry at this pose, reuse the warped output for cameras outside the subset. */
  runCameras(cameras: readonly number[], {reusePreview = false} = {}): void {
    if (!this.dynamic) throw new Error('Enable dynamic camera scheduling to select cameras');
    const flags = cameraMembershipFlags(this.cameraCount, cameras);
    this.submitCameras(cameras);
    this.dynamic.membership.buffer.write(flags);
    this.resources.submit(reusePreview ? this.dynamic.resolvePreview : this.dynamic.carry, 'learned-depth-carry');
  }

  private submitCameras(cameras: readonly number[]): void {
    for (const camera of cameras) this.resources.submit(this.graphs[camera], 'learned-depth');
  }

  /** Forgets the last estimates, so nothing from another part of the log is carried forward. */
  reset(): void {
    this.carry.reset();
  }

  async readStatus(): Promise<{complete: boolean[]; fieldOfView: [number, number][]}> {
    const [complete, fov] = await Promise.all([readColumn(this.complete), readColumn(this.fieldOfView)]);
    const count = complete.byteLength / 4;
    return {
      complete: Array.from({length: count}, (_, index) => complete.getUint32(4 * index, true) === 1),
      fieldOfView: Array.from({length: count}, (_, index) => [
        fov.getFloat32(8 * index, true),
        fov.getFloat32(8 * index + 4, true)
      ])
    };
  }

  destroy(): void {
    this.resources.destroy();
  }
}
