// A GPU reduction reads the current view and the last inferred image for each camera. The
// selection policy sees only the reduced signals and the exact frame ages.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUResources, StageGraph, addKernel, readColumn, type Column} from '../gpu/resources';
import {WORK_PIXELS} from '../perception/rig';
import {cameraMembershipFlags, type DepthRaster} from './depth-carry';

export type InferenceSignals = {
  holeFraction: number;
  evidenceHoleFraction: number;
  nearHoleFraction: number;
  imageChange: number;
  disagreement: number;
  evidenceFraction: number;
};

export type CameraPriority = {
  camera: number;
  age: number;
  signals: InferenceSignals;
  score: number;
  forced: boolean;
};

export const ROUND_ONE_INFERENCE_WEIGHTS = Object.freeze({
  age: 0.35,
  holeFraction: 0.25,
  nearHoleFraction: 0.15,
  imageChange: 0.10,
  disagreement: 0.15,
  evidenceHoleFraction: 0
});

export const SIGNALS_HEAVY_INFERENCE_WEIGHTS = Object.freeze({
  age: 0.15,
  holeFraction: 0.10,
  nearHoleFraction: 0.10,
  imageChange: 0.10,
  disagreement: 0.30,
  evidenceHoleFraction: 0.25
});

export type InferenceRule = {
  deadlineMultiplier: number;
  weights: Readonly<Record<keyof typeof ROUND_ONE_INFERENCE_WEIGHTS, number>>;
};

// The original weights and 1.5× deadline won the frames 1–39 calibration.
export const INFERENCE_DEADLINE_MULTIPLIER = 1.5;
export const INFERENCE_WEIGHTS = ROUND_ONE_INFERENCE_WEIGHTS;
export const INFERENCE_RULE: InferenceRule = Object.freeze({
  deadlineMultiplier: INFERENCE_DEADLINE_MULTIPLIER,
  weights: INFERENCE_WEIGHTS
});

export const RING_INFERENCE_ORDER = [0, 6, 1, 2, 5, 4, 3] as const;

function validateBudget(cameraCount: number, k: number): void {
  if (!Number.isInteger(k) || k < 1 || k > cameraCount) throw new RangeError('Invalid camera inference budget');
}

/** Age at which a camera takes precedence over content scores. */
export function inferenceForceAge(cameraCount: number, k: number, multiplier = INFERENCE_DEADLINE_MULTIPLIER): number {
  validateBudget(cameraCount, k);
  if (!Number.isFinite(multiplier) || multiplier < 1) throw new RangeError('Invalid inference deadline multiplier');
  return Math.ceil(multiplier * Math.ceil(cameraCount / k));
}

function unit(value: number): number {
  return Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
}

/** Ranks by deadline, then by content and age. Equal priorities favour the lower camera index. */
export function selectInferenceCameras(
  signals: readonly InferenceSignals[],
  ages: readonly number[],
  k: number,
  rule: InferenceRule = INFERENCE_RULE
): {cameras: number[]; priorities: CameraPriority[]} {
  if (signals.length !== ages.length || ages.some(age => !Number.isSafeInteger(age) || age < 0)) {
    throw new RangeError('Expected one nonnegative integer age per camera');
  }
  const forceAge = inferenceForceAge(signals.length, k, rule.deadlineMultiplier);
  const weighted = rule.weights;
  const priorities = signals.map((cameraSignals, camera) => {
    const age = ages[camera];
    const score = weighted.age * unit(age / forceAge)
      + weighted.holeFraction * unit(cameraSignals.holeFraction)
      + weighted.nearHoleFraction * unit(cameraSignals.nearHoleFraction)
      + weighted.imageChange * unit(cameraSignals.imageChange)
      + weighted.disagreement * unit(cameraSignals.disagreement)
      + weighted.evidenceHoleFraction * unit(cameraSignals.evidenceHoleFraction);
    return {camera, age, signals: cameraSignals, score, forced: age >= forceAge};
  }).sort((a, b) =>
    Number(b.forced) - Number(a.forced) || (a.forced ? b.age - a.age : b.score - a.score) || a.camera - b.camera);
  return {cameras: priorities.slice(0, k).map(priority => priority.camera), priorities};
}

/** A continuous cursor into the demo's ring order. Playback's first budgeted frame is step zero. */
export function roundRobinInferenceCameras(step: number, k: number): number[] {
  const count = RING_INFERENCE_ORDER.length;
  validateBudget(count, k);
  if (!Number.isSafeInteger(step) || step < 0) throw new RangeError('Invalid round-robin step');
  const start = ((step % count) * k) % count;
  return Array.from({length: k}, (_, offset) => RING_INFERENCE_ORDER[(start + offset) % count]);
}

export type InferenceSignalInputs = {
  cameraCount: number;
  /** Camera-major luminance in [0, 1], on the working grid. */
  luminance: Column<'float32'>;
  /** Preview of all keys at this pose when measuring. */
  carried: DepthRaster;
  /** Fresh output when capturing. Defaults to the preview raster when the stage reuses it. */
  keySource?: DepthRaster;
  /** Current motion-stereo depth, or the FIT half of LiDAR if using a LiDAR anchor. */
  evidence: DepthRaster;
  /** Override for small rasters in tests. */
  pixelsPerCamera?: number;
};

const SUMMARY_WORDS = 6;
export const INFERENCE_SIGNAL_BYTES_PER_CAMERA = SUMMARY_WORDS * Float32Array.BYTES_PER_ELEMENT;
const BINS = 256;
const SHARDS = 16;
// Positive normal f32 depths have log ratios in (-180, 180), leaving room for two sentinels.
const NO_RATIO = 1000;
const EVIDENCE_HOLE = 1001;
const POSITIVE_DEPTH = /* wgsl */ `
  fn positiveDepth(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return bits >= 0x00800000u && bits < 0x7f800000u;
  }
`;

/** Keeps key images and measures every camera with one small readback. */
export class InferenceSignalStage {
  private readonly resources: GPUResources;
  private readonly captureGraph: CompiledGPUCommandGraph<undefined>;
  private readonly measureGraph: CompiledGPUCommandGraph<undefined>;
  private readonly membership: Column<'uint32'>;
  private readonly summary: Column<'float32'>;

  constructor(device: Device, id: string, inputs: InferenceSignalInputs) {
    const {cameraCount, carried, evidence, luminance, pixelsPerCamera = WORK_PIXELS} = inputs;
    const keySource = inputs.keySource ?? carried;
    const pixels = cameraCount * pixelsPerCamera;
    if (!Number.isSafeInteger(cameraCount) || cameraCount < 1 ||
        !Number.isSafeInteger(pixelsPerCamera) || pixelsPerCamera < 1 ||
        [carried.depth, carried.validity, keySource.depth, keySource.validity, evidence.depth, evidence.validity, luminance]
          .some(column => column.length !== pixels)) {
      throw new RangeError('Expected equal camera-major rasters for inference signals');
    }
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const keyImage = column(`${id}-key-image`, 'float32', pixels);
      const keyDepth = column(`${id}-key-depth`, 'float32', pixels);
      this.membership = column(`${id}-membership`, 'uint32', cameraCount);
      this.summary = column(`${id}-summary`, 'float32', cameraCount * SUMMARY_WORDS);
      const capture = new StageGraph(device, {id: `${id}-capture`});
      addKernel(capture, {
        id: `${id}-capture-key`,
        invocationCount: pixels,
        bindings: [
          ['membership', this.membership], ['image', luminance], ['depth', keySource.depth],
          ['validity', keySource.validity], ['keyImage', keyImage, 'write'], ['keyDepth', keyDepth, 'write']
        ],
        declarations: POSITIVE_DEPTH,
        body: /* wgsl */ `
          if (membership[index / ${pixelsPerCamera}u] == 0u) { return; }
          keyImage[index] = image[index];
          keyDepth[index] = select(0.0, depth[index], validity[index] != 0u && positiveDepth(depth[index]));
        `
      });
      this.captureGraph = this.resources.compile(capture);

      const graph = new StageGraph(device, {id: `${id}-measure`});
      const ratios = column(`${id}-log-ratios`, 'float32', pixels);
      const tiles = Math.ceil(pixelsPerCamera / 64);
      const tileWords = 9;
      const partial = column(`${id}-partial`, 'float32', cameraCount * tiles * tileWords);
      const range = column(`${id}-ratio-range`, 'float32', 3 * cameraCount);
      const shards = column(`${id}-histogram-shards`, 'uint32', cameraCount * BINS * SHARDS);
      const histogram = column(`${id}-histogram`, 'uint32', cameraCount * BINS);
      const layout = /* wgsl */ `
        const PIXELS = ${pixelsPerCamera}u;
        const TILES = ${tiles}u;
        const TILE_WORDS = ${tileWords}u;
        const SUMMARY_WORDS = ${SUMMARY_WORDS}u;
        const NO_RATIO = ${NO_RATIO}.0;
        const EVIDENCE_HOLE = ${EVIDENCE_HOLE}.0;
        const BINS = ${BINS}u;
        const SHARDS = ${SHARDS}u;
      `;

      addKernel(graph, {
        id: `${id}-log-ratios`,
        invocationCount: pixels,
        bindings: [
          ['depth', carried.depth], ['validity', carried.validity],
          ['evidence', evidence.depth], ['evidenceValidity', evidence.validity], ['ratios', ratios, 'write']
        ],
        declarations: layout + POSITIVE_DEPTH,
        body: /* wgsl */ `
          var ratio = NO_RATIO;
          if (evidenceValidity[index] != 0u && positiveDepth(evidence[index])) {
            ratio = EVIDENCE_HOLE;
            if (validity[index] != 0u && positiveDepth(depth[index])) {
              ratio = log(depth[index]) - log(evidence[index]);
            }
          }
          ratios[index] = ratio;
        `
      });
      addKernel(graph, {
        id: `${id}-tile-totals`,
        invocationCount: cameraCount * tiles,
        bindings: [
          ['depth', carried.depth], ['validity', carried.validity], ['image', luminance],
          ['keyDepth', keyDepth], ['keyImage', keyImage], ['ratios', ratios], ['partial', partial, 'write']
        ],
        declarations: layout + POSITIVE_DEPTH,
        body: /* wgsl */ `
          let first = index / TILES * PIXELS;
          var keyCount = 0.0;
          var carriedCount = 0.0;
          var keyNear = 0.0;
          var carriedNear = 0.0;
          var change = 0.0;
          var evidenceCount = 0.0;
          var evidenceHoles = 0.0;
          var minimum = NO_RATIO;
          var maximum = -NO_RATIO;
          // Adjacent invocations read adjacent pixels on each iteration.
          for (var local = index % TILES; local < PIXELS; local += TILES) {
            let pixel = first + local;
            if (keyDepth[pixel] > 0.0) {
              keyCount += 1.0;
              keyNear += min(1.0, 10.0 / keyDepth[pixel]);
            }
            if (validity[pixel] != 0u && positiveDepth(depth[pixel])) {
              carriedCount += 1.0;
              carriedNear += min(1.0, 10.0 / depth[pixel]);
            }
            change += abs(image[pixel] - keyImage[pixel]);
            let ratio = ratios[pixel];
            if (ratio == EVIDENCE_HOLE) {
              evidenceHoles += 1.0;
            } else if (ratio != NO_RATIO) {
              minimum = min(minimum, ratio);
              maximum = max(maximum, ratio);
              evidenceCount += 1.0;
            }
          }
          let base = index * TILE_WORDS;
          partial[base] = keyCount;
          partial[base + 1u] = carriedCount;
          partial[base + 2u] = keyNear;
          partial[base + 3u] = carriedNear;
          partial[base + 4u] = change;
          partial[base + 5u] = evidenceCount;
          partial[base + 6u] = minimum;
          partial[base + 7u] = maximum;
          partial[base + 8u] = evidenceHoles;
        `
      });
      addKernel(graph, {
        id: `${id}-camera-totals`,
        invocationCount: cameraCount,
        bindings: [['partial', partial], ['summary', this.summary, 'write'], ['range', range, 'write']],
        declarations: layout,
        body: /* wgsl */ `
          var counts = vec4f(0.0);
          var change = 0.0;
          var evidenceCount = 0.0;
          var evidenceHoles = 0.0;
          var minimum = NO_RATIO;
          var maximum = -NO_RATIO;
          for (var tile = 0u; tile < TILES; tile++) {
            let base = (index * TILES + tile) * TILE_WORDS;
            counts += vec4f(partial[base], partial[base + 1u], partial[base + 2u], partial[base + 3u]);
            change += partial[base + 4u];
            evidenceCount += partial[base + 5u];
            minimum = min(minimum, partial[base + 6u]);
            maximum = max(maximum, partial[base + 7u]);
            evidenceHoles += partial[base + 8u];
          }
          let row = index * SUMMARY_WORDS;
          let keyNearWeight = select(1.0, counts.z, counts.z > 0.0);
          summary[row] = select(0.0, clamp(1.0 - counts.y / max(1.0, counts.x), 0.0, 1.0), counts.x > 0.0);
          summary[row + 1u] = select(0.0, clamp(1.0 - counts.w / keyNearWeight, 0.0, 1.0), counts.z > 0.0);
          summary[row + 2u] = change / f32(PIXELS);
          summary[row + 4u] = evidenceCount / f32(PIXELS);
          summary[row + 5u] = evidenceHoles / f32(PIXELS);
          range[index * 3u] = minimum;
          range[index * 3u + 1u] = maximum;
          range[index * 3u + 2u] = evidenceCount;
        `
      });
      addKernel(graph, {
        id: `${id}-clear-histogram`,
        invocationCount: shards.length,
        bindings: [['shards', shards, 'write']],
        body: 'shards[index] = 0u;'
      });
      addKernel(graph, {
        id: `${id}-bin-ratios`,
        invocationCount: pixels,
        bindings: [['ratios', ratios], ['range', range], ['shards', shards, 'atomic']],
        declarations: layout,
        body: /* wgsl */ `
          let ratio = ratios[index];
          if (ratio == NO_RATIO || ratio == EVIDENCE_HOLE) { return; }
          let camera = index / PIXELS;
          let minimum = range[3u * camera];
          let span = range[3u * camera + 1u] - minimum;
          // Centring the bins at the minimum makes a uniform scale shift cancel.
          let bin = min(u32(f32(BINS) * (ratio - minimum) / max(span, 0.000001)), BINS - 1u);
          atomicAdd(&shards[(camera * BINS + bin) * SHARDS + index % SHARDS], 1u);
        `
      });
      addKernel(graph, {
        id: `${id}-merge-histogram`,
        invocationCount: histogram.length,
        bindings: [['shards', shards], ['histogram', histogram, 'write']],
        declarations: layout,
        body: /* wgsl */ `
          var count = 0u;
          for (var shard = 0u; shard < SHARDS; shard++) {
            count += shards[index * SHARDS + shard];
          }
          histogram[index] = count;
        `
      });
      addKernel(graph, {
        id: `${id}-disagreement`,
        invocationCount: cameraCount,
        bindings: [['histogram', histogram], ['range', range], ['summary', this.summary, 'write']],
        declarations: layout,
        body: /* wgsl */ `
          let total = u32(range[index * 3u + 2u]);
          let span = range[index * 3u + 1u] - range[index * 3u];
          let summaryIndex = index * SUMMARY_WORDS + 3u;
          summary[summaryIndex] = 0.0;
          if (total == 0u || span <= ${Math.log(1.25)}) { return; }
          let first = index * BINS;
          var cumulative = 0u;
          var lower = 0u;
          var upper = 0u;
          for (var bin = 0u; bin < BINS; bin++) {
            let previous = cumulative;
            cumulative += histogram[first + bin];
            if (previous <= (total - 1u) / 2u && cumulative > (total - 1u) / 2u) { lower = bin; }
            if (cumulative > total / 2u) { upper = bin; break; }
          }
          let middle = 0.5 * f32(lower + upper);
          let binWidth = span / f32(BINS);
          var outliers = 0u;
          for (var bin = 0u; bin < BINS; bin++) {
            if (abs(f32(bin) - middle) * binWidth > ${Math.log(1.25)}) {
              outliers += histogram[first + bin];
            }
          }
          summary[summaryIndex] = f32(outliers) / f32(total);
        `
      });
      this.measureGraph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Records image and valid-depth coverage for the cameras just inferred. */
  capture(cameras: readonly number[]): void {
    this.membership.buffer.write(cameraMembershipFlags(this.membership.length, cameras));
    this.resources.submit(this.captureGraph, 'inference-signal-keys');
  }

  /** Requires an all-camera preview and the evidence for this frame to be queued first. */
  async measure(): Promise<InferenceSignals[]> {
    this.resources.submit(this.measureGraph, 'inference-signals');
    const result = await readColumn(this.summary);
    return Array.from({length: this.membership.length}, (_, camera) => {
      const read = (word: number) => result.getFloat32((camera * SUMMARY_WORDS + word) * 4, true);
      return {
        holeFraction: read(0), nearHoleFraction: read(1), imageChange: read(2),
        disagreement: read(3), evidenceFraction: read(4), evidenceHoleFraction: read(5)
      };
    });
  }

  destroy(): void {
    this.resources.destroy();
  }
}
