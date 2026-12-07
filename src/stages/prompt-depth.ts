// GPU-resident Prompt Depth Anything ViT-S on the rectified working grids.
import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {GPUResources, StageGraph, addKernel, type Column} from '../gpu/resources';
import {PATCH_SIZE, PromptDepthModel} from '../models/prompt-depth/model';
import {prepareSparsePrompt, POSITIVE_DEPTH_WGSL} from '../models/prompt-depth/sparse-prompt';
import {PromptCarryScale, PromptSurfaceSupport} from '../models/prompt-depth/surface-support';
import type {PromptDepthWeights} from '../models/prompt-depth/weights';
import {WORK_PIXELS, type RigCamera} from '../perception/rig';
import {cameraMembershipFlags, DepthCarry, type DepthCarryPlacement, type DepthRaster} from './depth-carry';

export {loadPromptDepthWeights, PROMPTDA_WEIGHTS_URL, type PromptDepthWeights} from '../models/prompt-depth/weights';

export type PromptDepthInputs = {
  /** Caller-owned output lets downstream graphs survive a scheduling-mode change. */
  output?: DepthRaster;
  rig: readonly Pick<RigCamera, 'index' | 'width' | 'height'>[];
  /** Packed rgba8 working images, camera-major. */
  rgb: Column<'uint32'>;
  /** Metric axial prompt at working resolution, such as LiDAR or motion stereo. */
  promptDepth: Column<'float32'>;
  /** Nonzero at input samples. Supply only the fit half when evaluating against held-out LiDAR. */
  promptValidity: Column<'uint32'>;
  /** Current camera and ego poses. Omit to hold earlier estimates in image coordinates. */
  placement?: DepthCarryPlacement;
};

export type PromptDepthOptions = {
  /** Publish the completed metric prompt as a separate raster for comparison with the estimate. */
  captureCompletedPrompt?: boolean;
  /** Keep only depth near current prompt returns and inside their vertical support. */
  surfaceFilter?: boolean;
  /** Camera indices partitioned into groups. Default: one group of every camera. */
  cameraGroups?: readonly (readonly number[])[];
  /** Allow arbitrary camera subsets at playback time. */
  cameraScheduling?: 'dynamic';
};

export class PromptDepthStage {
  /** Metric axial depth per working pixel in camera-major order. Missing depth is NaN. */
  readonly depth: Column<'float32'>;
  readonly validity: Column<'uint32'>;
  /** Last completed prompt for each inferred camera, at the time it was inferred. */
  readonly completedPrompt?: DepthRaster;
  /** Uncorrected warp of the last keys, after previewCarry in dynamic mode. */
  readonly schedulePreview?: DepthRaster;
  readonly groupCount: number;

  private readonly groups: readonly (readonly number[])[];
  private readonly carry?: DepthCarry;
  private readonly outputGraphs: CompiledGPUCommandGraph<undefined>[] = [];
  private readonly refreshGraph?: CompiledGPUCommandGraph<undefined>;
  private readonly resources: GPUResources;
  private readonly camera: Column<'uint32'>;
  private readonly cameraIndex = new Uint32Array(1);
  private readonly cameraGraphs: CompiledGPUCommandGraph<undefined>[] = [];
  private readonly dynamic?: {
    membership: Column<'uint32'>;
    preview: CompiledGPUCommandGraph<undefined>;
    carry: CompiledGPUCommandGraph<undefined>;
    resolvePreview: CompiledGPUCommandGraph<undefined>;
  };

  constructor(
    device: Device, id: string, inputs: PromptDepthInputs, weights: PromptDepthWeights, options: PromptDepthOptions = {}
  ) {
    const allPixels = inputs.rig.length * WORK_PIXELS;
    if (inputs.output && [inputs.output.depth, inputs.output.validity].some(column => column.length !== allPixels)) {
      throw new Error('The shared depth output must match the camera-major working raster');
    }
    if (!allPixels || inputs.rig.some((camera, index) => camera.index !== index || camera.width * camera.height !== WORK_PIXELS) ||
      [inputs.rgb, inputs.promptDepth, inputs.promptValidity].some(column => column.length !== allPixels)) {
      throw new Error('PromptDA-S needs one camera-major working raster per rig camera');
    }
    const allCameras = inputs.rig.map(camera => camera.index);
    this.groups = options.cameraGroups?.map(group => [...group]) ?? [allCameras];
    const scheduled = this.groups.flat();
    if (this.groups.some(group => !group.length) || scheduled.length !== allCameras.length ||
        allCameras.some(camera => !scheduled.includes(camera))) {
      throw new Error('PromptDA-S camera groups must partition the rig');
    }
    this.groupCount = this.groups.length;
    const grouped = this.groupCount > 1;
    const dynamic = options.cameraScheduling === 'dynamic';
    this.resources = new GPUResources(device);
    try {
      const raster = (name: string): DepthRaster => ({
        depth: this.resources.column(`${id}-${name}depth`, 'float32', allPixels),
        validity: this.resources.column(`${id}-${name}validity`, 'uint32', allPixels)
      });
      const output = inputs.output ?? raster('');
      this.depth = output.depth;
      this.validity = output.validity;
      if (options.captureCompletedPrompt) this.completedPrompt = raster('completed-prompt-');
      const support = options.surfaceFilter ? new PromptSurfaceSupport(this.resources, id, inputs.rig) : undefined;
      const estimate = support || grouped || dynamic ? raster('estimate-') : output;
      this.camera = this.resources.column(`${id}-camera`, 'uint32', 1);
      const epsilon = this.resources.column(`${id}-epsilon`, 'float32', 1, new Float32Array([1e-6]));
      const shards = weights.shards.map((shard, index) =>
        this.resources.column(`${id}-weights-${index}`, 'float32', shard.length, shard));
      const shapes = new Map<string, CompiledGPUCommandGraph<undefined>>();
      for (const {width, height} of inputs.rig) {
        const shape = `${width}x${height}`;
        let compiled = shapes.get(shape);
        if (!compiled) {
          const name = `${id}-${shape}`;
          const graph = new StageGraph(device, {id: name});
          this.addCamera(graph, name, width, height, inputs, weights.layout, shards, epsilon, estimate);
          compiled = this.resources.compile(graph);
          shapes.set(shape, compiled);
        }
        this.cameraGraphs.push(compiled);
      }

      const prompt = {depth: inputs.promptDepth, validity: inputs.promptValidity};
      if (grouped || dynamic) {
        const carry = new DepthCarry(this.resources, id, inputs.rig, inputs.placement);
        this.carry = carry;
        const warped = raster('warped-');
        const fresh = support ? raster('supported-estimate-') : estimate;
        const correction = new PromptCarryScale(this.resources, id, inputs.rig.length);
        const outputGraph = (name: string, members: readonly number[], refresh: boolean) => {
          const graph = new StageGraph(device, {id: name});
          support?.addEvidence(graph, name, prompt);
          if (support) addPromptOutput(graph, `${name}-key-support`, estimate, fresh, support);
          carry.add(graph, members, fresh, refresh ? output : warped, 'nan');
          if (!refresh) {
            const flags = allCameras.map(camera => members.includes(camera));
            const membersWGSL = `const MEMBERS = array<bool, ${flags.length}>(${flags.join(', ')});`;
            correction.add(graph, name, prompt, warped, membersWGSL);
            addPromptOutput(graph, name, warped, output, support, {scale: correction.scale, membersWGSL});
          }
          return this.resources.compile(graph);
        };
        if (grouped) {
          for (const [group, members] of this.groups.entries()) {
            this.outputGraphs.push(outputGraph(`${id}-output-${group}`, members, false));
          }
        }
        this.refreshGraph = outputGraph(`${id}-refresh`, allCameras, true);
        if (!grouped) this.outputGraphs.push(this.refreshGraph);
        if (dynamic) {
          this.schedulePreview = warped;
          const membership = this.resources.column(`${id}-membership`, 'uint32', allCameras.length);
          const carriedValidity = this.resources.column(`${id}-carried-only-validity`, 'uint32', allPixels);
          const preview = new StageGraph(device, {id: `${id}-preview`});
          carry.addPreview(preview, warped, 'nan');
          const dynamicOutput = (name: string, reusePreview: boolean) => {
            const graph = new StageGraph(device, {id: name});
            support?.addEvidence(graph, name, prompt);
            if (support) addPromptOutput(graph, `${name}-key-support`, estimate, fresh, support);
            carry.add(graph, membership, fresh, warped, 'nan', reusePreview);
            // The correction only votes on carried cameras. A masked view lets it keep its
            // existing shader and leaves its identity scale in place for freshly inferred ones.
            addKernel(graph, {
              id: `${name}-mask-fresh`,
              invocationCount: allPixels,
              bindings: [['membership', membership], ['validity', warped.validity], ['carried', carriedValidity, 'write']],
              body: `carried[index] = select(validity[index], 0u, membership[index / ${WORK_PIXELS}u] != 0u);`
            });
            const membersWGSL = `const MEMBERS = array<bool, ${allCameras.length}>(${allCameras.map(() => false).join(', ')});`;
            correction.add(graph, name, prompt, {depth: warped.depth, validity: carriedValidity}, membersWGSL);
            addPromptOutput(graph, name, warped, output, support, {scale: correction.scale, membership});
            return this.resources.compile(graph);
          };
          this.dynamic = {
            membership,
            preview: this.resources.compile(preview),
            carry: dynamicOutput(`${id}-dynamic-carry`, false),
            resolvePreview: dynamicOutput(`${id}-resolve-preview`, true)
          };
        }
      } else if (support) {
        const name = `${id}-surface`;
        const graph = new StageGraph(device, {id: name});
        support.addEvidence(graph, name, prompt);
        addPromptOutput(graph, name, estimate, output, support);
        this.outputGraphs.push(this.resources.compile(graph));
      }
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Estimates one camera group and carries earlier estimates to the current view. */
  run(group = 0): void {
    this.estimateCameras(this.groups[group]);
    const outputGraph = this.outputGraphs[group];
    if (outputGraph) this.resources.submit(outputGraph, 'prompt-depth-output');
  }

  /** Refreshes every camera on the current frame, including after a seek. */
  runAll(): void {
    if (!this.refreshGraph) {
      this.run();
      return;
    }
    for (const group of this.groups) this.estimateCameras(group);
    this.resources.submit(this.refreshGraph, 'prompt-depth-refresh');
  }

  /** Publishes an all-camera warp into schedulePreview for pre-inference signals. */
  previewCarry(): void {
    if (!this.dynamic) throw new Error('Enable dynamic camera scheduling to preview carry');
    this.resources.submit(this.dynamic.preview, 'prompt-depth-preview');
  }

  /** Infers this subset, then applies the usual current prompt corrections to carried cameras. */
  runCameras(cameras: readonly number[], {reusePreview = false} = {}): void {
    if (!this.dynamic) throw new Error('Enable dynamic camera scheduling to select cameras');
    const flags = cameraMembershipFlags(this.cameraGraphs.length, cameras);
    this.estimateCameras(cameras);
    this.dynamic.membership.buffer.write(flags);
    this.resources.submit(reusePreview ? this.dynamic.resolvePreview : this.dynamic.carry, 'prompt-depth-output');
  }

  /** Forgets keys so later group runs cannot carry estimates from before a seek. */
  reset(): void {
    this.carry?.reset();
  }

  private estimateCameras(cameras: readonly number[]): void {
    for (const index of cameras) {
      this.cameraIndex[0] = index;
      // Queue writes and submissions are ordered, so shape graphs share their model scratch.
      this.camera.buffer.write(this.cameraIndex);
      this.resources.submit(this.cameraGraphs[index], `prompt-depth-${index}`);
    }
  }

  destroy(): void {
    this.resources.destroy();
  }

  private addCamera(
    graph: StageGraph, id: string, width: number, height: number, inputs: PromptDepthInputs,
    layout: PromptDepthWeights['layout'], shards: readonly Column<'float32'>[], epsilon: Column<'float32'>,
    estimate: DepthRaster
  ): void {
    const model = new PromptDepthModel(this.resources.device, graph, id, layout, shards.map(shard => graph.view(shard)));
    const camera = graph.view(this.camera);
    const rgb = model.image('rgb', width, height, 3);
    model.kernel('unpack-rgb', WORK_PIXELS, {
      packed: graph.view(inputs.rgb), camera, mean: model.weight('_mean'), deviation: model.weight('_std')
    }, {rgb: rgb.values}, /* wgsl */ `
      let base = camera[cameraOffset] * ${WORK_PIXELS}u;
      let color = unpack4x8unorm(packed[packedOffset + base + index]);
      for (var band = 0u; band < 3u; band++) {
        rgb[rgbOffset + band * ${WORK_PIXELS}u + index] =
          (color[band] - mean[meanOffset + band]) / deviation[deviationOffset + band];
      }
    `);
    // Resize to whole patches so the ViT sees the full calibrated field of view. Depth returns
    // to the working grid using the matching half-pixel convention.
    const patchAxis = (size: number) => Math.max(1, Math.round(size / PATCH_SIZE)) * PATCH_SIZE;
    const modelRGB = model.resize('input-rgb', rgb, patchAxis(width), patchAxis(height), false);

    const {prompt, range} = prepareSparsePrompt(model, graph, id, width, height, {
      raw: graph.view(inputs.promptDepth), mask: graph.view(inputs.promptValidity), camera
    });

    const publishMetric = (name: string, prediction: GraphDataView<'float32'>, output: DepthRaster) => {
      model.kernel(name, WORK_PIXELS, {prediction, range, camera}, {
        depth: graph.view(output.depth), validity: graph.view(output.validity)
      }, /* wgsl */ `
        let lower = range[rangeOffset];
        let upper = range[rangeOffset + 1u];
        // Empty prompts have no metric scale. Equal valid samples give a constant metric depth.
        let value = select(lower, lower + prediction[predictionOffset + index] * (upper - lower), upper > lower);
        let valid = positiveDepth(value);
        let pixel = camera[cameraOffset] * ${WORK_PIXELS}u + index;
        // A runtime payload avoids a WGSL constant expression that evaluates to NaN.
        let missing = bitcast<f32>(0x7fc00000u | index);
        depth[depthOffset + pixel] = select(missing, value, valid);
        validity[validityOffset + pixel] = u32(valid);
      `, POSITIVE_DEPTH_WGSL);
    };
    if (this.completedPrompt) publishMetric('publish-completed-prompt', prompt.values, this.completedPrompt);

    const modelDepth = model.run({rgb: modelRGB, prompt, epsilon: graph.view(epsilon)});
    const final = model.resize('working-depth', modelDepth, width, height, false);
    publishMetric('publish', final.values, estimate);
  }
}

function addPromptOutput(
  graph: StageGraph,
  id: string,
  source: DepthRaster,
  output: DepthRaster,
  support?: PromptSurfaceSupport,
  carried?: {scale: Column<'float32'>} & ({membersWGSL: string} | {membership: Column<'uint32'>})
): void {
  const dynamic = carried && 'membership' in carried;
  const isCarried = dynamic ? 'membership[camera] == 0u' : '!MEMBERS[camera]';
  addKernel(graph, {
    id: `${id}-publish-prompt-depth`,
    invocationCount: source.depth.length,
    bindings: [
      ['source', source.depth], ['sourceValidity', source.validity],
      ['depth', output.depth, 'write'], ['validity', output.validity, 'write'],
      ...(support?.bindings ?? []),
      ...(carried ? [['scale', carried.scale]] as const : []),
      ...(dynamic && support ? [['membership', carried.membership]] as const : [])
    ],
    declarations: (support?.declarations ?? '') + (carried && 'membersWGSL' in carried ? carried.membersWGSL : '') + POSITIVE_DEPTH_WGSL,
    body: /* wgsl */ `
      let camera = index / ${WORK_PIXELS}u;
      let local = index % ${WORK_PIXELS}u;
      var value = source[index];
      ${carried ? 'value *= scale[camera];' : ''}
      var valid = sourceValidity[index] != 0u && positiveDepth(value);
      ${support ? /* wgsl */ `
      // Fresh estimates were already masked before recording their key. Carried estimates
      // need current-frame support after warp, hole fill and correction.
      if (valid${carried ? ` && ${isCarried}` : ''}) { valid = supported(camera, local, value); }` : ''}
      depth[index] = select(bitcast<f32>(0x7fc00000u | local), value, valid);
      validity[index] = u32(valid);
    `
  });
}
