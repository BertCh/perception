// PromptDA-S architecture from DepthAnything/PromptDA (Apache-2.0).
// Bicubic position sampling and the erf approximation follow the toolkit's Depth Anything V2 port (MIT).
import type {Device} from '@luma.gl/core';
import {createTransientView, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  GPUNeuralConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm,
  type GPUNeuralActivationKind
} from '@luma-contributors/analysis/analysis-core';
import type {StageGraph} from '../../gpu/resources';
import type {PromptDepthWeights} from './weights';

export const PATCH_SIZE = 14;
const EMBEDDING_WIDTH = 384;
const HEADS = 6;
const HEAD_WIDTH = EMBEDDING_WIDTH / HEADS;
const POSITION_GRID = 37;
const TAPS = [2, 5, 8, 11];

type Values = GraphDataView<'float32'>;
type Image = {values: Values; width: number; height: number; channels: number};

type ModelInputs = {
  rgb: Image;
  prompt: Image;
  epsilon: Values;
};

const BICUBIC_POSITION = /* wgsl */ `
fn cubicWeight(offset: f32) -> f32 {
  let distance = abs(offset);
  if (distance <= 1.0) {
    return ((1.25 * distance - 2.25) * distance) * distance + 1.0;
  }
  if (distance < 2.0) {
    return ((-0.75 * distance + 3.75) * distance - 6.0) * distance + 3.0;
  }
  return 0.0;
}
fn samplePosition(coordinate: vec2f, channel: u32) -> f32 {
  let base = vec2i(floor(coordinate));
  let fraction = coordinate - vec2f(base);
  var result = 0.0;
  for (var ky = -1; ky <= 2; ky++) {
    let y = u32(clamp(base.y + ky, 0, ${POSITION_GRID - 1}));
    var row = 0.0;
    for (var kx = -1; kx <= 2; kx++) {
      let x = u32(clamp(base.x + kx, 0, ${POSITION_GRID - 1}));
      let token = 1u + y * ${POSITION_GRID}u + x;
      row += cubicWeight(f32(kx) - fraction.x) * position[positionOffset + token * ${EMBEDDING_WIDTH}u + channel];
    }
    result += cubicWeight(f32(ky) - fraction.y) * row;
  }
  return result;
}
`;

const GELU = /* wgsl */ `
fn gelu(value: f32) -> f32 {
  // PyTorch's DINOv2 MLP uses the erf form. Preserve its negative tail by evaluating erfc.
  let x = abs(value) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * x);
  let complement = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
    0.284496736) * t + 0.254829592) * t) * exp(-x * x);
  return 0.5 * value * select(complement, 2.0 - complement, value >= 0.0);
}
`;

export class PromptDepthModel {
  private readonly status: GraphDataView<'uint32'>;
  private readonly weights = new Map<string, Values>();

  private readonly device: Device;
  private readonly graph: StageGraph;
  private readonly id: string;
  private readonly layout: PromptDepthWeights['layout'];
  private readonly shards: readonly Values[];

  constructor(device: Device, graph: StageGraph, id: string, layout: PromptDepthWeights['layout'], shards: readonly Values[]) {
    this.device = device;
    this.graph = graph;
    this.id = id;
    this.layout = layout;
    this.shards = shards;
    this.status = createTransientView(graph, `${id}-neural-status`, 'uint32', 1);
  }

  image(name: string, width: number, height: number, channels = 1): Image {
    const values = this.activation(name, width * height * channels);
    return {values, width, height, channels};
  }

  weight(name: string): Values {
    const existing = this.weights.get(name);
    if (existing) return existing;
    const tensor = this.layout.tensors[name];
    if (!tensor) throw new Error(`Missing PromptDA-S tensor ${name}`);
    const shard = this.shards[tensor.buffer];
    const view = this.graph.createDataView(shard.buffer, {
      format: 'float32',
      byteOffset: shard.byteOffset + 4 * tensor.offset,
      length: tensor.shape.reduce((size, axis) => size * axis, 1)
    });
    this.weights.set(name, view);
    return view;
  }

  run({rgb, prompt, epsilon}: ModelInputs): Image {
    const features = this.encode(rgb, epsilon);
    const head = 'depth_head';
    const scratch = `${head}.scratch`;
    const layers = features.map((feature, level) => {
      const projection = this.convolve(`project-${level}`, `${head}.projects.${level}`, feature);
      let scaled = projection;
      if (level < 2) {
        scaled = this.upsamplePatches(projection, level === 0 ? 4 : 2, level);
      } else if (level === 3) {
        scaled = this.convolve('project-stride', `${head}.resize_layers.3`, projection, 2, 1);
      }
      return this.convolve(`reassemble-${level}`, `${scratch}.layer${level + 1}_rn`, scaled, 1, 1);
    });

    let path = layers[3];
    for (let level = 3; level >= 0; level--) {
      const name = `${scratch}.refinenet${level + 1}`;
      const stage = `fusion-${level}`;
      if (level < 3) {
        const skip = this.residualUnit(`${stage}-skip`, `${name}.resConfUnit1`, layers[level]);
        path = this.add(`${stage}-merge`, path, skip);
      }
      path = this.residualUnit(`${stage}-main`, `${name}.resConfUnit2`, path);
      // The prompt branch samples the normalized prompt raster at each level, with half-pixel
      // coordinates. The image feature path uses align_corners=True, as in the upstream decoder.
      let hint = this.resize(`${stage}-prompt`, prompt, path.width, path.height, false);
      for (const layer of [0, 2, 4]) {
        hint = this.convolve(`${stage}-prompt-${layer}`, `${name}.resConfUnit_depth.${layer}`, hint,
          1, 1, layer < 4 ? 'relu' : 'identity');
      }
      const fused = this.add(`${stage}-hint`, path, hint);
      const width = level > 0 ? layers[level - 1].width : 2 * fused.width;
      const height = level > 0 ? layers[level - 1].height : 2 * fused.height;
      path = this.convolve(stage, `${name}.out_conv`, this.resize(`${stage}-resize`, fused, width, height, true));
    }
    const reduced = this.convolve('head-conv1', `${scratch}.output_conv1`, path, 1, 1);
    const full = this.resize('head-resize', reduced, rgb.width, rgb.height, true);
    const headFeatures = this.convolve('head-conv2', `${scratch}.output_conv2.0`, full, 1, 1, 'relu');
    return this.convolve('head-depth', `${scratch}.output_conv2.2`, headFeatures, 1, 0, 'sigmoid');
  }

  resize(name: string, source: Image, width: number, height: number, alignCorners: boolean): Image {
    if (width === source.width && height === source.height) return source;
    const result = this.image(name, width, height, source.channels);
    const inputSize = `vec2f(${source.width}.0, ${source.height}.0)`;
    const outputSize = `vec2f(${width}.0, ${height}.0)`;
    const coordinate = alignCorners
      ? `vec2f(position) * (${inputSize} - vec2f(1.0)) / max(${outputSize} - vec2f(1.0), vec2f(1.0))`
      : `(vec2f(position) + vec2f(0.5)) * ${inputSize} / ${outputSize} - vec2f(0.5)`;
    this.kernel(name, result.values.length, {
      source: source.values
    }, {result: result.values}, /* wgsl */ `
      let pixel = index % ${width * height}u;
      let channel = index / ${width * height}u;
      let position = vec2u(pixel % ${width}u, pixel / ${width}u);
      let coordinate = clamp(${coordinate}, vec2f(0.0), ${inputSize} - vec2f(1.0));
      let first = vec2u(floor(coordinate));
      let second = min(first + vec2u(1u), vec2u(${source.width - 1}u, ${source.height - 1}u));
      let fraction = coordinate - vec2f(first);
      let base = sourceOffset + channel * ${source.width * source.height}u;
      let top = mix(source[base + first.y * ${source.width}u + first.x],
        source[base + first.y * ${source.width}u + second.x], fraction.x);
      let bottom = mix(source[base + second.y * ${source.width}u + first.x],
        source[base + second.y * ${source.width}u + second.x], fraction.x);
      result[resultOffset + index] = mix(top, bottom, fraction.y);
    `);
    return result;
  }

  kernel(
    name: string,
    count: number,
    reads: Record<string, GraphDataView>,
    writes: Record<string, GraphDataView>,
    body: string,
    declarations?: string
  ): void {
    this.graph.add(createWGSLKernelNode(this.graph, {
      id: `${this.id}-${name}`,
      operation: 'PromptDepthAnything',
      invocationCount: count,
      workgroupSize: 64,
      bindings: [
        ...Object.entries(reads).map(([binding, view]) => getWGSLKernelBinding(binding, view)),
        ...Object.entries(writes).map(([binding, view]) => getWGSLKernelBinding(binding, view, 'read_write'))
      ],
      body,
      declarations
    }));
  }

  private activation(name: string, length: number): Values {
    return createTransientView(this.graph, `${this.id}-${name}-values`, 'float32', length);
  }

  private output(values: Values) {
    return {values, status: {complete: this.status}};
  }

  private encode(rgb: Image, epsilon: Values): Image[] {
    const width = EMBEDDING_WIDTH;
    const patches = this.convolve('patch-embedding', 'pretrained.patch_embed.proj', rgb, PATCH_SIZE);
    const patchCount = patches.width * patches.height;
    const tokens = patchCount + 1;
    let hidden = this.activation('tokens', tokens * width);
    this.kernel('tokens', hidden.length, {
      embedding: patches.values,
      position: this.weight('pretrained.pos_embed'),
      classToken: this.weight('pretrained.cls_token')
    }, {destination: hidden}, /* wgsl */ `
      let token = index / ${width}u;
      let channel = index % ${width}u;
      if (token == 0u) {
        destination[destinationOffset + index] = classToken[classTokenOffset + channel] + position[positionOffset + channel];
        return;
      }
      let patchIndex = token - 1u;
      let xy = vec2f(f32(patchIndex % ${patches.width}u), f32(patchIndex / ${patches.width}u));
      // The 0.1 is DINOv2's legacy interpolation scale offset.
      let scale = vec2f(${POSITION_GRID}.0 / (${patches.width}.0 + 0.1), ${POSITION_GRID}.0 / (${patches.height}.0 + 0.1));
      let positional = ${patches.width === POSITION_GRID && patches.height === POSITION_GRID
        ? 'position[positionOffset + index]'
        : 'samplePosition((xy + vec2f(0.5)) * scale - vec2f(0.5), channel)'};
      destination[destinationOffset + index] = embedding[embeddingOffset + channel * ${patchCount}u + patchIndex] + positional;
    `, BICUBIC_POSITION);

    const features: Image[] = [];
    for (let block = 0; block < 12; block++) {
      const name = `pretrained.blocks.${block}`;
      const stage = `block-${block}`;
      const attnInput = this.layerNorm(`${stage}-norm1`, `${name}.norm1`, hidden, epsilon, tokens);
      const attended = this.attention(stage, name, attnInput, tokens);
      const projected = this.linear(`${stage}-attn`, `${name}.attn.proj`, attended, tokens);
      hidden = this.residual(`${stage}-attention-residual`, hidden, projected, this.weight(`${name}.ls1.gamma`));
      const mlpInput = this.layerNorm(`${stage}-norm2`, `${name}.norm2`, hidden, epsilon, tokens);
      const feedForward = this.linear(`${stage}-fc1`, `${name}.mlp.fc1`, mlpInput, tokens);
      const activated = this.activation(`${stage}-gelu`, feedForward.length);
      this.kernel(`${stage}-gelu`, activated.length, {source: feedForward}, {destination: activated},
        'destination[destinationOffset + index] = gelu(source[sourceOffset + index]);', GELU);
      const mlp = this.linear(`${stage}-fc2`, `${name}.mlp.fc2`, activated, tokens);
      hidden = this.residual(`${stage}-mlp-residual`, hidden, mlp, this.weight(`${name}.ls2.gamma`));
      if (!TAPS.includes(block)) continue;
      const normalized = this.layerNorm(`${stage}-tap`, 'pretrained.norm', hidden, epsilon, tokens);
      const feature = this.image(`${stage}-feature`, patches.width, patches.height, width);
      this.kernel(`${stage}-feature`, feature.values.length, {source: normalized}, {destination: feature.values}, /* wgsl */ `
        let token = 1u + index % ${patchCount}u;
        let channel = index / ${patchCount}u;
        destination[destinationOffset + index] = source[sourceOffset + token * ${width}u + channel];
      `);
      features.push(feature);
    }
    return features;
  }

  private linear(stage: string, name: string, input: Values, rows: number): Values {
    const [innerWidth, columnCount] = this.layout.tensors[`${name}.weight`].shape;
    const values = this.activation(stage, rows * columnCount);
    this.graph.add(new GPUNeuralMatMul({
      id: `${this.id}-${stage}`,
      device: this.device,
      rowCount: rows,
      innerWidth,
      columnCount,
      left: input,
      right: {format: 'float32', values: this.weight(`${name}.weight`)},
      bias: this.weight(`${name}.bias`),
      output: this.output(values)
    }));
    return values;
  }

  private layerNorm(stage: string, name: string, input: Values, epsilon: Values, rows: number): Values {
    const values = this.activation(stage, rows * EMBEDDING_WIDTH);
    this.graph.add(new GPUNeuralResidualLayerNorm({
      id: `${this.id}-${stage}`,
      device: this.device,
      rowCount: rows,
      width: EMBEDDING_WIDTH,
      input,
      scale: this.weight(`${name}.weight`),
      shift: this.weight(`${name}.bias`),
      parameters: epsilon,
      output: this.output(values)
    }));
    return values;
  }

  private attention(stage: string, name: string, source: Values, tokens: number): Values {
    const width = EMBEDDING_WIDTH;
    const qkv = this.linear(`${stage}-qkv`, `${name}.attn.qkv`, source, tokens);
    const query = this.activation(`${stage}-query`, tokens * width);
    const key = this.activation(`${stage}-key`, tokens * width);
    const values = this.activation(`${stage}-value`, tokens * width);
    this.kernel(`${stage}-split-qkv`, values.length, {qkv}, {query, key, values}, /* wgsl */ `
      let head = index / ${tokens * HEAD_WIDTH}u;
      let token = (index / ${HEAD_WIDTH}u) % ${tokens}u;
      let channel = head * ${HEAD_WIDTH}u + index % ${HEAD_WIDTH}u;
      let base = qkvOffset + token * ${3 * width}u + channel;
      query[queryOffset + index] = qkv[base];
      key[keyOffset + index] = qkv[base + ${width}u];
      values[valuesOffset + index] = qkv[base + ${2 * width}u];
    `);
    const heads = this.activation(`${stage}-heads`, tokens * width);
    this.graph.add(new GPUNeuralFlashAttention({
      id: `${this.id}-${stage}-attention`,
      device: this.device,
      batchSize: 1,
      headCount: HEADS,
      queryCount: tokens,
      keyCount: tokens,
      queryWidth: HEAD_WIDTH,
      valueWidth: HEAD_WIDTH,
      query,
      key,
      inputValues: values,
      output: this.output(heads)
    }));
    const merged = this.activation(`${stage}-merged-heads`, tokens * width);
    this.kernel(`${stage}-merge-heads`, merged.length, {heads}, {destination: merged}, /* wgsl */ `
      let channel = index % ${width}u;
      let token = index / ${width}u;
      let head = channel / ${HEAD_WIDTH}u;
      destination[destinationOffset + index] = heads[headsOffset + (head * ${tokens}u + token) * ${HEAD_WIDTH}u + channel % ${HEAD_WIDTH}u];
    `);
    return merged;
  }

  private residual(name: string, source: Values, update: Values, gain: Values): Values {
    const result = this.activation(name, source.length);
    this.kernel(name, result.length, {source, update, gain}, {result}, /* wgsl */ `
      result[resultOffset + index] = source[sourceOffset + index] +
        gain[gainOffset + index % ${EMBEDDING_WIDTH}u] * update[updateOffset + index];
    `);
    return result;
  }

  private convolve(
    stage: string, name: string, source: Image, stride = 1, padding = 0,
    activation: GPUNeuralActivationKind = 'identity'
  ): Image {
    const [channels, inputChannels, kernelHeight, kernelWidth] = this.layout.tensors[`${name}.weight`].shape;
    const axis = (size: number, kernel: number) => 1 + Math.floor((size + 2 * padding - kernel) / stride);
    const result = this.image(stage, axis(source.width, kernelWidth), axis(source.height, kernelHeight), channels);
    this.graph.add(new GPUNeuralConvolution({
      id: `${this.id}-${stage}`,
      device: this.device,
      shape: {
        batchSize: 1,
        inputChannels,
        outputChannels: channels,
        inputHeight: source.height,
        inputWidth: source.width,
        kernelHeight,
        kernelWidth,
        strideY: stride,
        strideX: stride,
        paddingY: padding,
        paddingX: padding
      },
      input: source.values,
      weights: {format: 'float32', values: this.weight(`${name}.weight`)},
      bias: this.layout.tensors[`${name}.bias`] ? this.weight(`${name}.bias`) : undefined,
      activation,
      output: this.output(result.values)
    }));
    return result;
  }

  private upsamplePatches(source: Image, stride: number, level: number): Image {
    const convolved = this.convolve(`upsample-project-${level}`, `depth_head.resize_layers.${level}`, source);
    const width = source.width * stride;
    const height = source.height * stride;
    const result = this.image(`upsample-${level}`, width, height, source.channels);
    this.kernel(`upsample-${level}`, result.values.length, {source: convolved.values}, {destination: result.values}, /* wgsl */ `
      let channel = index / ${width * height}u;
      let pixel = index % ${width * height}u;
      let x = pixel % ${width}u;
      let y = pixel / ${width}u;
      let subpixel = (y % ${stride}u) * ${stride}u + x % ${stride}u;
      let feature = channel * ${stride ** 2}u + subpixel;
      let original = (y / ${stride}u) * ${source.width}u + x / ${stride}u;
      destination[destinationOffset + index] = source[sourceOffset + feature * ${source.width * source.height}u + original];
    `);
    return result;
  }

  private add(name: string, left: Image, right: Image): Image {
    const result = this.image(name, left.width, left.height, left.channels);
    this.kernel(name, result.values.length, {left: left.values, right: right.values}, {result: result.values},
      'result[resultOffset + index] = left[leftOffset + index] + right[rightOffset + index];');
    return result;
  }

  private residualUnit(stage: string, name: string, source: Image): Image {
    const activated = this.image(`${stage}-relu`, source.width, source.height, source.channels);
    this.kernel(`${stage}-relu`, activated.values.length, {source: source.values}, {result: activated.values},
      'result[resultOffset + index] = max(source[sourceOffset + index], 0.0);');
    const first = this.convolve(`${stage}-conv1`, `${name}.conv1`, activated, 1, 1, 'relu');
    const second = this.convolve(`${stage}-conv2`, `${name}.conv2`, first, 1, 1);
    return this.add(`${stage}-output`, source, second);
  }
}
