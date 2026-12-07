// One MoGe-2 estimate per (frame, camera). Every policy owns its depth keys.
import {expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {composePoseRecords, invertPoseRecord} from '@luma-contributors/analysis/analysis-core';
import type {ArgoverseLog, LidarSweep, ObjectAnnotation, Pose} from '../src/argoverse/log';
import {GPUResources, StageGraph} from '../src/gpu/resources';
import {PerceptionPipeline, POINT_CAPACITY, type FrameInputs} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS, type RigCamera} from '../src/perception/rig';
import {cameraMembershipFlags, DepthCarry, type DepthRaster} from '../src/stages/depth-carry';
import {
  inferenceForceAge, INFERENCE_RULE, INFERENCE_SIGNAL_BYTES_PER_CAMERA, InferenceSignalStage,
  RING_INFERENCE_ORDER, ROUND_ONE_INFERENCE_WEIGHTS, roundRobinInferenceCameras, selectInferenceCameras,
  SIGNALS_HEAVY_INFERENCE_WEIGHTS, type InferenceRule, type InferenceSignals
} from '../src/stages/inference-schedule';
import {LearnedDepthStage, loadMoGeWeights} from '../src/stages/learned-depth';
import {loadPromptDepthWeights, PromptDepthStage} from '../src/stages/prompt-depth';
import {PLAYBACK_GROUPS, readDepth, type DepthReadout} from './support/depth-readout';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, openMirroredLog} from './support/gpu';

const TOKEN_BUDGET = 400;
const HISTORY = 3;
const MOVING_SPEED = 0.5;
const HELD_OUT_START = 40;
const REPLAY_FRAMES = 4;
const BUDGETS = [1, 2, 3] as const;
type Budget = (typeof BUDGETS)[number];
type Policy = {name: string; rule?: InferenceRule};
const ROUND_ROBIN = {name: 'roundRobin'};
const AGE_ONLY = {name: 'ageOnly'};
// Four deadlines with the original weights, plus the signals-heavy comparison at 2×.
// With three budgets, six baselines, three oracle keys and the model, this uses 25 carry states.
const ADAPTIVE_VARIANTS = [
  ...[1, 1.5, 2, 3].map(deadlineMultiplier => ({
    name: `original-${deadlineMultiplier}x`, rule: {deadlineMultiplier, weights: ROUND_ONE_INFERENCE_WEIGHTS}
  })),
  {name: 'signals-heavy-2x', rule: {deadlineMultiplier: 2, weights: SIGNALS_HEAVY_INFERENCE_WEIGHTS}}
];
const WARP_CHANGE_LABEL = '3-frame warp holes or depth changes > 25%';
type MovingBox = {egoToBox: Pose; size: ObjectAnnotation['size']};
type Decision = {signals?: InferenceSignals[]; ages: number[]; cameras: number[]; forcedSlots: number};
type Observation = {pixel: number; depth: number; moving: boolean};

const log = await openMirroredLog();
const weights = log ? await loadMoGeWeights() : null;
const promptWeights = log ? await loadPromptDepthWeights() : null;

function splitSweep(sweep: LidarSweep) {
  const count = Math.min(sweep.pointCount, POINT_CAPACITY);
  const fitPositions = new Float32Array(3 * count);
  const heldOut = new Float32Array(3 * count);
  let fitCount = 0;
  let heldOutCount = 0;
  for (let row = 0; row < count; row++) {
    // Same deterministic row partition as prompt-depth.real, before projection and occlusion.
    const fit = ((Math.imul(row, 0x9e3779b1) >>> 16) & 1) === 0;
    const target = fit ? 3 * fitCount++ : 3 * heldOutCount++;
    const positions = fit ? fitPositions : heldOut;
    for (let axis = 0; axis < 3; axis++) positions[target + axis] = sweep.positions[3 * row + axis];
  }
  const fit: LidarSweep = {
    timestampNanoseconds: sweep.timestampNanoseconds, pointCount: fitCount,
    positions: fitPositions.subarray(0, 3 * fitCount), intensities: new Uint8Array(fitCount)
  };
  return {fit, heldOut: heldOut.subarray(0, 3 * heldOutCount)};
}

function movingBoxes(dataset: ArgoverseLog, frame: FrameInputs): MovingBox[] {
  const index = frame.frameIndex;
  const neighbours = [index - 1, index + 1]
    .filter(i => i >= 0 && i < dataset.sweepCount)
    .map(i => {
      const stamp = dataset.sweepTimestamps[i];
      const egoToCity = dataset.getEgoToCity(stamp);
      return {
        seconds: Math.abs(Number(stamp - frame.timestampNanoseconds)) / 1e9,
        tracks: new Map(dataset.getAnnotations(i).map(box => [box.trackId, composePoseRecords(box.boxToEgo, egoToCity)]))
      };
    });
  const egoToCity = dataset.getEgoToCity(frame.timestampNanoseconds);
  return dataset.getAnnotations(index).flatMap(box => {
    const current = composePoseRecords(box.boxToEgo, egoToCity);
    // Use the previous sweep when the track is present, otherwise the next sweep.
    const adjacent = neighbours.find(each => each.tracks.has(box.trackId));
    const previous = adjacent?.tracks.get(box.trackId);
    if (!adjacent || !previous) return [];
    const metres = Math.hypot(current[3] - previous[3], current[7] - previous[7], current[11] - previous[11]);
    return metres > MOVING_SPEED * adjacent.seconds ? [{egoToBox: invertPoseRecord(box.boxToEgo), size: box.size}] : [];
  });
}

function rowDot(pose: Pose, row: number, x: number, y: number, z: number): number {
  const first = 4 * row;
  return pose[first] * x + pose[first + 1] * y + pose[first + 2] * z + pose[first + 3];
}

function projectHeldOut(positions: Float32Array, rig: readonly RigCamera[], frame: FrameInputs, boxes: MovingBox[]): Observation[] {
  const observations: Observation[] = [];
  const inside = new Map<number, boolean>();
  for (const camera of rig) {
    const egoToCamera = invertPoseRecord(frame.cameraToEgo[camera.index]);
    const {width, height, intrinsics: [fx, fy, cx, cy]} = camera;
    const depths = new Float32Array(WORK_PIXELS).fill(Infinity);
    const winningRow = new Int32Array(WORK_PIXELS);
    for (let row = 0; row < positions.length; row += 3) {
      const x = positions[row], y = positions[row + 1], z = positions[row + 2];
      const depth = Math.fround(rowDot(egoToCamera, 2, x, y, z));
      if (!(depth > 0.5)) continue;
      const u = Math.floor(fx * rowDot(egoToCamera, 0, x, y, z) / depth + cx + 0.5);
      const v = Math.floor(fy * rowDot(egoToCamera, 1, x, y, z) / depth + cy + 0.5);
      if (u < 0 || u >= width || v < 0 || v >= height || !(depth < depths[v * width + u])) continue;
      depths[v * width + u] = depth;
      winningRow[v * width + u] = row;
    }
    for (let pixel = 0; pixel < depths.length; pixel++) {
      const depth = depths[pixel];
      if (!Number.isFinite(depth)) continue;
      // The pipeline rejects returns seen through scan gaps. Use only this half's neighbours.
      const x = pixel % width, y = Math.floor(pixel / width);
      let visible = true;
      for (let v = Math.max(0, y - 2); v <= Math.min(height - 1, y + 2) && visible; v++) {
        for (let u = Math.max(0, x - 2); u <= Math.min(width - 1, x + 2); u++) {
          if (depths[v * width + u] < 0.5 * depth) { visible = false; break; }
        }
      }
      if (!visible) continue;
      const row = winningRow[pixel];
      let moving = inside.get(row);
      if (moving === undefined) {
        moving = boxes.some(({egoToBox, size}) => size.every((length, axis) =>
          Math.abs(rowDot(egoToBox, axis, positions[row], positions[row + 1], positions[row + 2])) <= 0.5 * length));
        inside.set(row, moving);
      }
      observations.push({pixel: camera.index * WORK_PIXELS + pixel, depth, moving});
    }
  }
  return observations;
}

function fitScales(fit: DepthReadout, oracle: DepthReadout, cameraCount: number): number[] {
  return Array.from({length: cameraCount}, (_, camera) => {
    const ratios: number[] = [];
    for (let pixel = camera * WORK_PIXELS; pixel < (camera + 1) * WORK_PIXELS; pixel++) {
      if (fit.validity[pixel] && oracle.validity[pixel]) ratios.push(fit.depth[pixel] / oracle.depth[pixel]);
    }
    ratios.sort((a, b) => a - b);
    const middle = ratios.length >> 1;
    return ratios.length ? 0.5 * (ratios[(ratios.length - 1) >> 1] + ratios[middle]) : 1;
  });
}

function hasWarpHoleOrDepthChange(pixel: number, earlier: DepthReadout | null, oracle: DepthReadout): boolean {
  if (!earlier || !oracle.validity[pixel]) return false;
  return !earlier.validity[pixel] || Math.abs(earlier.depth[pixel] / oracle.depth[pixel] - 1) > 0.25;
}

const PIXEL_SETS = ['all', 'moving', 'warpChanged'] as const;
const WINDOWS = ['whole', 'frames1to39', 'frames40to80'] as const;
type PixelSet = (typeof PIXEL_SETS)[number];
type Window = (typeof WINDOWS)[number];

class Scores {
  heldOut = 0;
  matched = 0;
  unscaledDelta = 0;
  unscaledAbsRel = 0;
  scaledDelta = 0;
  scaledAbsRel = 0;

  add(reference: number, estimate: number | undefined, scale: number): void {
    this.heldOut++;
    if (estimate === undefined) return;
    const unscaled = estimate / reference;
    const scaled = scale * unscaled;
    this.matched++;
    this.unscaledDelta += Number(Math.max(unscaled, 1 / unscaled) < 1.25);
    this.unscaledAbsRel += Math.abs(unscaled - 1);
    this.scaledDelta += Number(Math.max(scaled, 1 / scaled) < 1.25);
    this.scaledAbsRel += Math.abs(scaled - 1);
  }

  summary() {
    return {
      heldOut: this.heldOut,
      matched: this.matched,
      coverage: this.matched / this.heldOut,
      unscaled: {
        delta125: this.unscaledDelta / this.matched, absRel: this.unscaledAbsRel / this.matched,
        success: this.unscaledDelta / this.heldOut
      },
      offlineScaled: {
        delta125: this.scaledDelta / this.matched, absRel: this.scaledAbsRel / this.matched,
        success: this.scaledDelta / this.heldOut
      }
    };
  }
}

function makeScores(): Record<Window, Record<PixelSet, Scores>> {
  const sets = () => ({all: new Scores(), moving: new Scores(), warpChanged: new Scores()});
  return {
    whole: sets(), frames1to39: sets(), frames40to80: sets()
  };
}

function estimateAt(depth: DepthReadout, pixel: number): number | undefined {
  const z = depth.depth[pixel];
  return depth.validity[pixel] && Number.isFinite(z) && z > 0 ? z : undefined;
}

function scorePixel(
  scores: Record<PixelSet, Scores>, reference: number, estimate: number | undefined,
  scale: number, moving: boolean, warpChanged: boolean
): void {
  scores.all.add(reference, estimate, scale);
  if (moving) scores.moving.add(reference, estimate, scale);
  if (warpChanged) scores.warpChanged.add(reference, estimate, scale);
}

type PairedScores = {adaptive: ReturnType<typeof makeScores>; roundRobin: ReturnType<typeof makeScores>};

function scoreFrame(
  scores: ReturnType<typeof makeScores>, frame: number, observations: readonly Observation[],
  scales: readonly number[], depth: DepthReadout, warpChanged: Uint8Array,
  pair?: {scores: PairedScores; baseline: DepthReadout}
): void {
  const window = frame < HELD_OUT_START ? 'frames1to39' : 'frames40to80';
  for (const {pixel, depth: reference, moving} of observations) {
    const estimate = estimateAt(depth, pixel);
    const scale = scales[Math.floor(pixel / WORK_PIXELS)];
    const changed = warpChanged[pixel] !== 0;
    scorePixel(scores.whole, reference, estimate, scale, moving, changed);
    scorePixel(scores[window], reference, estimate, scale, moving, changed);
    if (pair) {
      const baseline = estimateAt(pair.baseline, pixel);
      const shared = estimate !== undefined && baseline !== undefined;
      scorePixel(pair.scores.adaptive.whole, reference, shared ? estimate : undefined, scale, moving, changed);
      scorePixel(pair.scores.adaptive[window], reference, shared ? estimate : undefined, scale, moving, changed);
      scorePixel(pair.scores.roundRobin.whole, reference, shared ? baseline : undefined, scale, moving, changed);
      scorePixel(pair.scores.roundRobin[window], reference, shared ? baseline : undefined, scale, moving, changed);
    }
  }
}

function reportScores(scores: ReturnType<typeof makeScores>) {
  return Object.fromEntries(WINDOWS.map(window => [window,
    Object.fromEntries(PIXEL_SETS.map(name => [name, scores[window][name].summary()]))
  ])) as Record<Window, Record<PixelSet, ReturnType<Scores['summary']>>>;
}

function reportLatency(samples: number[]) {
  const sorted = [...samples].sort((a, b) => a - b);
  return samples.length ? {
    count: samples.length,
    meanMs: samples.reduce((sum, ms) => sum + ms, 0) / samples.length,
    p50Ms: sorted[Math.ceil(0.5 * samples.length) - 1],
    p95Ms: sorted[Math.ceil(0.95 * samples.length) - 1]
  } : null;
}

function makeRaster(resources: GPUResources, id: string, cameraCount: number): DepthRaster {
  return {
    depth: resources.column(`${id}-depth`, 'float32', cameraCount * WORK_PIXELS),
    validity: resources.column(`${id}-validity`, 'uint32', cameraCount * WORK_PIXELS)
  };
}

function compile(resources: GPUResources, id: string, add: (graph: StageGraph) => void) {
  const graph = new StageGraph(resources.device, {id});
  add(graph);
  return resources.compile(graph);
}

function oldestFirst(ages: readonly number[], k: number): number[] {
  return ages.map((_, camera) => camera).sort((a, b) => ages[b] - ages[a] || a - b).slice(0, k);
}

function differsFrom(cameras: readonly number[], other: readonly number[]): boolean {
  return cameras.some(camera => !other.includes(camera));
}

function makePolicy(
  resources: GPUResources, pipeline: PerceptionPipeline, estimate: DepthRaster,
  policy: Policy, k: Budget, signals: InferenceSignalStage[]
) {
  const {rig, columns} = pipeline;
  const id = `${policy.name}-k${k}`;
  const cameras = rig.map(camera => camera.index);
  const depth = makeRaster(resources, id, rig.length);
  const membership = resources.column(`${id}-members`, 'uint32', rig.length);
  const carry = new DepthCarry(resources, id, rig, columns);
  const {rule} = policy;
  const refresh = compile(resources, `${id}-refresh`, graph => carry.add(graph, cameras, estimate, depth));
  const advance = compile(resources, `${id}-advance`, graph => carry.add(graph, membership, estimate, depth, 'zero', Boolean(rule)));
  const preview = rule ? compile(resources, `${id}-preview`, graph => carry.addPreview(graph, depth)) : undefined;
  const signalStage = rule ? new InferenceSignalStage(resources.device, id, {
    cameraCount: rig.length, luminance: columns.luminance, carried: depth,
    evidence: {depth: columns.cameraDepth, validity: columns.cameraDepthValidity}
  }) : undefined;
  if (signalStage) signals.push(signalStage);

  const signalMs: number[] = [];
  const frameMs: number[] = [];
  const timedFrames: number[] = [];
  const recorded: Decision[] = [];
  const selectedCount = cameras.map(() => 0);
  const last = cameras.map(() => 0);
  const scores = makeScores();
  const paired = rule ? {adaptive: makeScores(), roundRobin: makeScores()} : undefined;
  let maxAge = 0;

  return {
    policy, k, depth, scores, paired, recorded,
    seed() {
      last.fill(0);
      resources.submit(refresh, `${id}-refresh`);
      signalStage?.capture(cameras);
    },
    async choose(frame: number, measureSignal: boolean, drain: () => Promise<void>): Promise<number[]> {
      const ages = last.map(key => frame - key);
      maxAge = Math.max(maxAge, ...ages);
      let selected: number[];
      let measured: InferenceSignals[] | undefined;
      let forcedSlots = 0;
      if (preview && signalStage && rule) {
        resources.submit(preview, `${id}-preview`);
        if (measureSignal) await drain();
        const start = performance.now();
        measured = await signalStage.measure();
        if (measureSignal) signalMs.push(performance.now() - start);
        const decision = selectInferenceCameras(measured, ages, k, rule);
        selected = decision.cameras;
        forcedSlots = decision.priorities.slice(0, k).filter(priority => priority.forced).length;
      } else {
        selected = policy === AGE_ONLY ? oldestFirst(ages, k) : roundRobinInferenceCameras(frame - 1, k);
      }
      recorded.push({signals: measured, ages, cameras: selected, forcedSlots});
      return selected;
    },
    accept(frame: number, selected: readonly number[]) {
      membership.buffer.write(cameraMembershipFlags(rig.length, selected));
      resources.submit(advance, `${id}-advance`);
      signalStage?.capture(selected);
      for (const camera of selected) {
        last[camera] = frame;
        selectedCount[camera]++;
      }
    },
    time(frame: number, milliseconds: number) {
      timedFrames.push(frame);
      frameMs.push(milliseconds);
    },
    report(ageOnly: readonly Decision[]) {
      return {
        policy: policy.name, rule, k, metrics: reportScores(scores),
        pairedVsRoundRobin: paired && {adaptive: reportScores(paired.adaptive), roundRobin: reportScores(paired.roundRobin)},
        scheduledInferences: cameras.length + 80 * k,
        wholeRun: {
          selectedCount: [...selectedCount], maxAge,
          forcedFrames: recorded.filter(decision => decision.forcedSlots > 0).length,
          forcedSlots: recorded.reduce((count, decision) => count + decision.forcedSlots, 0),
          framesDifferentFromAgeOnly: recorded.filter((decision, i) => differsFrom(decision.cameras, ageOnly[i].cameras)).length,
          framesDifferentFromOldestAtSameAges: recorded.filter(({cameras: selected, ages}) =>
            differsFrom(selected, oldestFirst(ages, k))).length,
          signalPass: reportLatency(signalMs), scheduledDepthStage: reportLatency(frameMs), timedFrames
        }
      };
    },
    assertReplay() {
      const replayLast = cameras.map(() => 0);
      expect(recorded).toHaveLength(80);
      for (const [step, decision] of recorded.entries()) {
        const frame = step + 1;
        const ages = replayLast.map(key => frame - key);
        expect(ages).toEqual(decision.ages);
        const selection = decision.signals
          ? selectInferenceCameras(decision.signals, ages, k, rule).cameras
          : policy === AGE_ONLY ? oldestFirst(ages, k) : roundRobinInferenceCameras(step, k);
        expect(selection).toEqual(decision.cameras);
        expect(selection).toHaveLength(k);
        expect(new Set(selection).size).toBe(k);
        for (const measured of decision.signals ?? []) {
          for (const value of Object.values(measured)) expect(value).toBeGreaterThanOrEqual(0);
          for (const value of Object.values(measured)) expect(value).toBeLessThanOrEqual(1.000001);
        }
        for (const camera of selection) replayLast[camera] = frame;
      }
      const cycle = Math.ceil(cameras.length / k);
      const bound = rule ? inferenceForceAge(cameras.length, k, rule.deadlineMultiplier) + cycle - 1 : cycle;
      expect(maxAge).toBeLessThanOrEqual(bound);
      expect(selectedCount.reduce((a, b) => a + b, 0)).toBe(80 * k);
      if (rule) {
        expect(signalMs.length).toBeGreaterThan(0);
        expect(reportLatency(signalMs)?.meanMs ?? 0).toBeGreaterThan(0);
      }
    }
  };
}

type PolicyReport = Omit<ReturnType<ReturnType<typeof makePolicy>['report']>, 'k'> & {k: Budget | 7};

function calibrationScore(reports: readonly PolicyReport[], policy: string): number {
  const runs = reports.filter(report => report.policy === policy);
  expect(runs.map(report => report.k)).toEqual(BUDGETS);
  // Pre-declared objective: equal weight to each k and each of the all and warp-change sets.
  return runs.reduce((sum, {metrics}) => {
    const {all, warpChanged} = metrics.frames1to39;
    return sum + all.unscaled.success + warpChanged.unscaled.success;
  }, 0) / (2 * BUDGETS.length);
}

const percent = (value: number) => (100 * value).toFixed(1);
const quality = ({delta125, absRel}: {delta125: number; absRel: number}) => `${percent(delta125)} / ${absRel.toFixed(3)}`;

function markdownResults(reports: PolicyReport[]): string {
  const tables = (['whole', 'frames40to80'] as const).map(window => {
    const rows = reports.map(({policy, k, metrics}) => [
      policy, k, ...PIXEL_SETS.map(set => {
        const cell = metrics[window][set];
        return `${quality(cell.unscaled)} / ${percent(cell.coverage)} / ${percent(cell.unscaled.success)}`;
      })
    ]);
    return [
      `### ${window === 'whole' ? 'Frames 1–80' : 'Frames 40–80 (held out)'} · unscaled δ% / AbsRel / coverage% / success%`,
      `| Policy | k | All | Moving | ${WARP_CHANGE_LABEL} |`, '| --- | ---: | --- | --- | --- |',
      ...rows.map(row => `| ${row.join(' | ')} |`)
    ].join('\n');
  });
  const paired = reports.flatMap(({policy, k, pairedVsRoundRobin: pair}) => pair ? [
    `| ${policy} | ${k} | ${PIXEL_SETS.map(set => {
      const a = pair.adaptive.frames40to80[set], r = pair.roundRobin.frames40to80[set];
      return `${quality(a.unscaled)} vs ${quality(r.unscaled)} · ${percent(a.coverage)}%`;
    }).join(' | ')} |`
  ] : []);
  const timing = (value: ReturnType<typeof reportLatency>) =>
    value ? `${value.count} / ${value.p50Ms.toFixed(1)} / ${value.p95Ms.toFixed(1)}` : '—';
  const {whole, frames1to39, frames40to80} = reports.find(({k}) => k === 7)!.metrics;
  return [
    `Moving-object LiDAR pixels: ${whole.moving.heldOut} in frames 1–80, ` +
      `${frames1to39.moving.heldOut} in frames 1–39, ${frames40to80.moving.heldOut} in frames 40–80.`,
    ...tables,
    [
      '### Frames 40–80 · paired unscaled δ% / AbsRel, adaptive vs round-robin · common coverage%',
      `| Policy | k | All | Moving | ${WARP_CHANGE_LABEL} |`, '| --- | ---: | --- | --- | --- |', ...paired
    ].join('\n'),
    [
      '### Whole-run scheduling (80 frames) · timing n / p50 ms / p95 ms',
      '| Policy | k | Max age | Forced frames | Forced slots | Differs from age-only (frames) | Differs at same ages (frames) | Scheduled depth stage | Signal pass |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
      ...reports.map(({policy, k, wholeRun: run}) => `| ${[
        policy, k, run.maxAge, run.forcedFrames, run.forcedSlots, run.framesDifferentFromAgeOnly,
        run.framesDifferentFromOldestAtSameAges, timing(run.scheduledDepthStage), timing(run.signalPass)
      ].join(' | ')} |`)
    ].join('\n')
  ].join('\n\n');
}

const ROUND_TWO_LABELLED = {
  whole: {all: 3_190_613, moving: 4_603, warpChanged: 1_013_831},
  frames1to39: {all: 1_604_886, moving: 1_483, warpChanged: 461_705},
  frames40to80: {all: 1_585_727, moving: 3_120, warpChanged: 552_126}
};

type QualityReference = [delta125: number, absRel: number, coverage: number, success: number];

// Round 2 minima for delta, coverage and success, and maxima for AbsRel across the policies at each budget.
const ROUND_TWO_QUALITY = {
  whole: {
    1: {all: [0.513, 0.373, 0.807, 0.414], moving: [0.387, 0.623, 0.957, 0.379], warpChanged: [0.384, 0.661, 0.578, 0.222]},
    2: {all: [0.528, 0.324, 0.894, 0.478], moving: [0.392, 0.552, 0.984, 0.386], warpChanged: [0.437, 0.504, 0.735, 0.327]},
    3: {all: [0.526, 0.318, 0.929, 0.495], moving: [0.405, 0.536, 0.988, 0.401], warpChanged: [0.456, 0.436, 0.845, 0.398]},
    7: {all: [0.544, 0.284, 0.984, 0.535], moving: [0.475, 0.411, 1, 0.475], warpChanged: [0.492, 0.338, 1, 0.492]}
  },
  frames1to39: {
    1: {all: [0.520, 0.361, 0.804, 0.426], moving: [0.643, 0.205, 0.995, 0.642], warpChanged: [0.340, 0.723, 0.527, 0.193]},
    2: {all: [0.529, 0.319, 0.895, 0.481], moving: [0.630, 0.196, 0.997, 0.628], warpChanged: [0.404, 0.531, 0.703, 0.302]},
    3: {all: [0.535, 0.308, 0.931, 0.501], moving: [0.621, 0.197, 0.999, 0.620], warpChanged: [0.427, 0.467, 0.827, 0.353]},
    7: {all: [0.546, 0.268, 0.989, 0.540], moving: [0.639, 0.194, 1, 0.639], warpChanged: [0.463, 0.319, 1, 0.463]}
  },
  frames40to80: {
    1: {all: [0.496, 0.399, 0.801, 0.398], moving: [0.244, 0.844, 0.937, 0.238], warpChanged: [0.380, 0.656, 0.608, 0.235]},
    2: {all: [0.521, 0.340, 0.892, 0.466], moving: [0.266, 0.726, 0.977, 0.260], warpChanged: [0.444, 0.492, 0.762, 0.338]},
    3: {all: [0.517, 0.335, 0.927, 0.484], moving: [0.284, 0.704, 0.983, 0.279], warpChanged: [0.472, 0.438, 0.861, 0.417]},
    7: {all: [0.542, 0.300, 0.979, 0.530], moving: [0.398, 0.514, 1, 0.398], warpChanged: [0.516, 0.354, 1, 0.516]}
  }
} satisfies Record<Window, Record<Budget | 7, Record<PixelSet, QualityReference>>>;

// Tighter bounds for the frozen original-1.5x policy on the two larger sets.
const ROUND_TWO_ADAPTIVE_QUALITY = {
  whole: {
    1: {all: [0.541, 0.353, 0.816, 0.441], warpChanged: [0.407, 0.633, 0.601, 0.245]},
    2: {all: [0.536, 0.324, 0.906, 0.485], warpChanged: [0.445, 0.491, 0.769, 0.342]},
    3: {all: [0.549, 0.300, 0.942, 0.517], warpChanged: [0.484, 0.397, 0.884, 0.428]}
  },
  frames1to39: {
    1: {all: [0.536, 0.344, 0.819, 0.439], warpChanged: [0.382, 0.683, 0.563, 0.215]},
    2: {all: [0.535, 0.319, 0.909, 0.486], warpChanged: [0.408, 0.531, 0.750, 0.306]},
    3: {all: [0.555, 0.289, 0.946, 0.525], warpChanged: [0.457, 0.402, 0.874, 0.400]}
  },
  frames40to80: {
    1: {all: [0.546, 0.363, 0.813, 0.444], warpChanged: [0.425, 0.596, 0.633, 0.269]},
    2: {all: [0.537, 0.329, 0.902, 0.484], warpChanged: [0.474, 0.459, 0.786, 0.372]},
    3: {all: [0.543, 0.312, 0.939, 0.509], warpChanged: [0.506, 0.392, 0.891, 0.451]}
  }
} satisfies Record<Window, Record<Budget, Record<Exclude<PixelSet, 'moving'>, QualityReference>>>;

const RATE_SLACK = 0.015;
const ABS_REL_SLACK = 0.04;

function assertQuality(reports: readonly PolicyReport[], production: string): void {
  const oracle = reports.find(({k}) => k === 7)!;
  for (const report of reports) {
    const {k, policy} = report;
    const isAdaptive = policy === production && k !== 7;
    const roundRobinReport = reports.find(each => each.k === k && each.policy === ROUND_ROBIN.name);
    for (const window of WINDOWS) {
      for (const set of PIXEL_SETS) {
        const label = `${policy}/${k} ${window} ${set}`;
        const metrics = report.metrics[window][set];
        const [delta, absRel, coverage, success] = isAdaptive && set !== 'moving'
          ? ROUND_TWO_ADAPTIVE_QUALITY[window][k][set]
          : ROUND_TWO_QUALITY[window][k][set];
        expect(metrics.heldOut, label).toBe(oracle.metrics[window][set].heldOut);
        expect(metrics.heldOut, label).toBeGreaterThanOrEqual(Math.floor(ROUND_TWO_LABELLED[window][set] * (1 - RATE_SLACK)));
        expect(metrics.coverage, label).toBeGreaterThanOrEqual(coverage - RATE_SLACK);
        expect(metrics.coverage, label).toBeLessThanOrEqual(1);
        expect(metrics.unscaled.delta125, label).toBeGreaterThanOrEqual(delta - RATE_SLACK);
        expect(metrics.unscaled.absRel, label).toBeLessThanOrEqual(absRel * (1 + ABS_REL_SLACK));
        expect(metrics.unscaled.success, label).toBeGreaterThanOrEqual(success - RATE_SLACK);
        expect(metrics.offlineScaled.delta125, label).toBeGreaterThanOrEqual(0);
        expect(metrics.offlineScaled.delta125, label).toBeLessThanOrEqual(1);
        expect(Number.isFinite(metrics.offlineScaled.absRel), label).toBe(true);
        if (isAdaptive && window === 'frames40to80' && set !== 'moving') {
          expect(metrics.unscaled.success, `${label} success vs round-robin`)
            .toBeGreaterThanOrEqual(roundRobinReport!.metrics[window][set].unscaled.success);
        }
        if (report.pairedVsRoundRobin) {
          const {adaptive, roundRobin} = report.pairedVsRoundRobin;
          const a = adaptive[window][set], r = roundRobin[window][set];
          const baseline = roundRobinReport!.metrics[window][set];
          expect(a.heldOut, label).toBe(metrics.heldOut);
          expect(r.heldOut, label).toBe(metrics.heldOut);
          expect(a.matched, label).toBe(r.matched);
          expect(a.matched, label).toBeGreaterThanOrEqual(Math.max(1, metrics.matched + baseline.matched - metrics.heldOut));
          expect(a.matched, label).toBeLessThanOrEqual(Math.min(metrics.matched, baseline.matched));
          expect(Number.isFinite(a.unscaled.absRel) && Number.isFinite(r.unscaled.absRel), label).toBe(true);
        }
      }
    }
  }
}

function expectSameRaster(actual: DepthReadout, expected: DepthReadout, label: string): void {
  expect(actual.validity.findIndex((valid, pixel) => valid !== expected.validity[pixel]), `${label} validity`).toBe(-1);
  expect(actual.depth.findIndex((z, pixel) => !Object.is(z, expected.depth[pixel])), `${label} depth`).toBe(-1);
}

it.skipIf(!log || !weights)('compares exact-budget schedules on the entire mirrored log', {timeout: 360_000}, async () => {
  if (!log || !weights) return;
  expect(log.sweepCount).toBe(81);
  const rig = makeRig(log);
  const cameras = rig.map(camera => camera.index);
  const device: WebGPUDevice = await createTestDevice();
  const resources = new GPUResources(device);
  const signalStages: InferenceSignalStage[] = [];
  let pipeline: PerceptionPipeline | undefined;
  let model: LearnedDepthStage | undefined;
  let outcome: {reports: PolicyReport[]; frozen: string; winner: string} | undefined;
  try {
    const errors = await collectGPUErrors(device, async () => {
      const resident = pipeline = new PerceptionPipeline(device, rig);
      const {columns} = resident;
      const learned = model = new LearnedDepthStage(device, 'schedule-moge', {
        rig, rgb: columns.rgb, placement: columns
      }, weights, {cameraScheduling: 'dynamic', tokenBudget: TOKEN_BUDGET});
      const estimates = learned.estimateCameras([]);
      const frozen = ADAPTIVE_VARIANTS.find(({rule}) =>
        rule.deadlineMultiplier === INFERENCE_RULE.deadlineMultiplier && rule.weights === INFERENCE_RULE.weights);
      if (!frozen) throw new Error('The production inference rule must be one of the calibration candidates');
      const configurations = BUDGETS.flatMap(k =>
        [ROUND_ROBIN, AGE_ONLY, ...ADAPTIVE_VARIANTS].map(policy => makePolicy(resources, resident, estimates, policy, k, signalStages)));
      const roundRobin = configurations.filter(config => config.policy === ROUND_ROBIN);
      const ageOnly = configurations.filter(config => config.policy === AGE_ONLY);
      const adaptive = configurations.filter(config => config.policy.rule);
      const timedConfigs = configurations.filter(config => config.policy === ROUND_ROBIN || config.policy === frozen);
      const replayConfig = timedConfigs.find(config => config.policy === frozen && config.k === 2)!;
      const replayRasters: DepthReadout[] = [];
      const oracle = makeRaster(resources, 'oracle', rig.length);
      const earlier = makeRaster(resources, 'oracle-preview', rig.length);
      const oracleScores = makeScores();
      const oracleMs: number[] = [];
      const oracleTimedFrames: number[] = [];
      const history = Array.from({length: HISTORY}, (_, index) => {
        const id = `oracle-key-${index}`;
        const carry = new DepthCarry(resources, id, rig, columns);
        const capture = compile(resources, `${id}-capture`, graph => carry.add(graph, cameras, estimates, oracle));
        const preview = compile(resources, `${id}-preview`, graph => carry.addPreview(graph, earlier));
        return {
          capture: () => resources.submit(capture, `${id}-capture`),
          preview: () => resources.submit(preview, `${id}-preview`)
        };
      });
      const drain = () => device.handle.queue.onSubmittedWorkDone();
      const started = performance.now();
      resident.reset();
      for (let index = 0; index < log.sweepCount; index++) {
        const frame = await loadFrame(log, rig, index);
        try {
          const split = splitSweep(frame.sweep);
          resident.upload({...frame, sweep: split.fit});
          resident.run();
          const slot = history[index % HISTORY];
          if (index === 0) {
            learned.estimateCameras(cameras);
            slot.capture();
            for (const config of configurations) config.seed();
            await drain();
            continue;
          }
          if (index >= HISTORY) slot.preview();

          // Time one actual playback path first. Rotate the starting position each seven-frame
          // cycle so round-robin timing samples exercise different parts of the ring.
          const step = index - 1;
          const timingSlots = timedConfigs.length + 1;
          const timed = timedConfigs[(step + Math.floor(step / timingSlots)) % timingSlots];
          await drain();
          const start = performance.now();
          if (timed) {
            const selected = await timed.choose(index, false, drain);
            learned.estimateCameras(selected);
            timed.accept(index, selected);
            await drain();
            timed.time(index, performance.now() - start);
            // Complete the same set of per-camera estimates for all counterfactual policies.
            learned.estimateCameras(cameras.filter(camera => !selected.includes(camera)));
            slot.capture();
          } else {
            learned.estimateCameras(cameras);
            slot.capture();
            await drain();
            oracleMs.push(performance.now() - start);
            oracleTimedFrames.push(index);
          }
          // Sample a rotating adaptive signal pass separately from the scheduled-depth timing.
          // A timed adaptive policy already has its preview and signal work included above.
          const timeSignal = adaptive[step % adaptive.length];
          for (const config of configurations) {
            if (config === timed) continue;
            const selected = await config.choose(index, config === timeSignal, drain);
            config.accept(index, selected);
          }

          const observations = projectHeldOut(split.heldOut, rig, frame, movingBoxes(log, frame));
          const [fresh, old, fit, ...baselineRasters] = await Promise.all([
            readDepth(oracle),
            index >= HISTORY ? readDepth(earlier) : null,
            readDepth({depth: columns.lidarDepth, validity: columns.lidarValidity}),
            ...roundRobin.map(config => readDepth(config.depth))
          ]);
          const scales = fitScales(fit, fresh, rig.length);
          const warpChanged = new Uint8Array(fresh.depth.length);
          for (const {pixel} of observations) warpChanged[pixel] = Number(hasWarpHoleOrDepthChange(pixel, old, fresh));
          scoreFrame(oracleScores, index, observations, scales, fresh, warpChanged);
          for (const [i, config] of roundRobin.entries()) {
            scoreFrame(config.scores, index, observations, scales, baselineRasters[i], warpChanged);
          }
          const otherConfigs = [...ageOnly, ...adaptive];
          // Bound temporary GPU readback buffers and consume each batch before reading the next.
          const batchSize = 4;
          for (let offset = 0; offset < otherConfigs.length; offset += batchSize) {
            const batch = otherConfigs.slice(offset, offset + batchSize);
            const rasters = await Promise.all(batch.map(config => readDepth(config.depth)));
            for (const [i, config] of batch.entries()) {
              const baseline = baselineRasters[BUDGETS.indexOf(config.k)];
              const pair = config.paired && {scores: config.paired, baseline};
              scoreFrame(config.scores, index, observations, scales, rasters[i], warpChanged, pair);
              if (config === replayConfig && index <= REPLAY_FRAMES) replayRasters.push(rasters[i]);
            }
          }
        } finally {
          closeFrame(frame);
        }
      }

      const reports: PolicyReport[] = [
        ...configurations.map(config => config.report(ageOnly[BUDGETS.indexOf(config.k)].recorded)),
        {policy: 'oracle', k: 7, metrics: reportScores(oracleScores), rule: undefined, pairedVsRoundRobin: undefined,
          scheduledInferences: cameras.length + 80 * cameras.length,
          wholeRun: {
            selectedCount: cameras.map(() => 80), maxAge: 1, forcedFrames: 0, forcedSlots: 0,
            framesDifferentFromAgeOnly: 0, framesDifferentFromOldestAtSameAges: 0,
            signalPass: null, scheduledDepthStage: reportLatency(oracleMs), timedFrames: oracleTimedFrames
          }}
      ];
      const calibration = ADAPTIVE_VARIANTS.map(({name}) => ({policy: name, score: calibrationScore(reports, name)}))
        .sort((a, b) => b.score - a.score || a.policy.localeCompare(b.policy, 'en'));
      const baselineCalibration = [ROUND_ROBIN, AGE_ONLY].map(({name}) => ({policy: name, score: calibrationScore(reports, name)}));
      console.log('INFERENCE_SCHEDULE_CALIBRATION\n' +
        'Frame 0 is a shared seven-camera warm start. Each policy spends 7 + 80k inferences.\n\n' +
        `| Frames 1–39 policy | Mean unscaled success % |\n| --- | ---: |\n${[
        ...calibration, ...baselineCalibration
      ].map(({policy, score}) => `| ${policy} | ${(score * 100).toFixed(4)} |`).join('\n')}\n` +
        `\nThe configured rule is ${frozen.name}. The calibration winner is ${calibration[0].policy}.\n\n${markdownResults(reports)}`);
      console.log(`INFERENCE_SCHEDULE_RESULTS ${JSON.stringify({
        frames: log.sweepCount, scoredFrames: 80, warmStart: {frame: 0, inferences: cameras.length},
        tokenBudget: TOKEN_BUDGET, ringOrder: RING_INFERENCE_ORDER, frozen: frozen.name, calibration, baselineCalibration,
        movingSpeedMetresPerSecond: MOVING_SPEED, warpChangeSet: WARP_CHANGE_LABEL,
        readbackBytes: INFERENCE_SIGNAL_BYTES_PER_CAMERA * cameras.length,
        benchmarkMs: performance.now() - started, results: reports
      })}`);
      for (const config of configurations) config.assertReplay();
      expect(reports.flatMap(report => report.wholeRun.timedFrames).sort((a, b) => a - b))
        .toEqual(Array.from({length: 80}, (_, index) => index + 1));
      for (const report of reports.filter(report => report.policy === 'oracle' ||
        report.policy === ROUND_ROBIN.name || report.policy === frozen.name)) {
        expect(report.wholeRun.scheduledDepthStage?.count).toBeGreaterThanOrEqual(10);
        expect(report.wholeRun.scheduledDepthStage?.p95Ms).toBeGreaterThan(0);
      }

      // Re-run actual GPU inference, carry and signal kernels from the same shared warm state.
      const expectedDecisions = replayConfig.recorded.slice(0, REPLAY_FRAMES);
      expect(replayRasters).toHaveLength(REPLAY_FRAMES);
      resident.reset();
      for (let index = 0; index <= REPLAY_FRAMES; index++) {
        const frame = await loadFrame(log, rig, index);
        try {
          resident.upload({...frame, sweep: splitSweep(frame.sweep).fit});
          resident.run();
          if (index === 0) {
            learned.estimateCameras(cameras);
            replayConfig.seed();
            continue;
          }
          const selected = await replayConfig.choose(index, false, drain);
          learned.estimateCameras(selected);
          replayConfig.accept(index, selected);
          expect(selected, `GPU replay frame ${index}`).toEqual(expectedDecisions[index - 1].cameras);
          expectSameRaster(await readDepth(replayConfig.depth), replayRasters[index - 1], `GPU replay frame ${index}`);
        } finally {
          closeFrame(frame);
        }
      }
      outcome = {reports, frozen: frozen.name, winner: calibration[0].policy};
    });
    expect(errors).toEqual([]);
    if (!outcome) throw new Error('The scheduling benchmark produced no results');
    assertQuality(outcome.reports, outcome.frozen);
    expect(outcome.frozen, 'The production rule must equal the frames 1–39 calibration argmax').toBe(outcome.winner);
  } finally {
    for (const signal of signalStages) signal.destroy();
    resources.destroy();
    model?.destroy();
    pipeline?.destroy();
    device.destroy();
  }
});

type PlaybackStage = LearnedDepthStage | PromptDepthStage;
type PlaybackMode = 'fixed' | 'dynamic' | 'reusePreview';

async function checkPlayback(
  dataset: ArgoverseLog,
  build: (device: WebGPUDevice, pipeline: PerceptionPipeline, mode: PlaybackMode) => PlaybackStage
): Promise<void> {
  const device = await createTestDevice();
  const rig = makeRig(dataset);
  let pipeline: PerceptionPipeline | undefined;
  try {
    const errors = await collectGPUErrors(device, async () => {
      const resident = pipeline = new PerceptionPipeline(device, rig);
      const expected: DepthReadout[] = [];
      for (const mode of ['fixed', 'dynamic', 'reusePreview'] as const) {
        resident.reset();
        const stage = build(device, resident, mode);
        try {
          // One all-camera warm start and two distinct subsets on consecutive moving poses.
          for (let offset = 0; offset < 3; offset++) {
            const frame = await loadFrame(dataset, rig, 6 + offset);
            try {
              resident.upload({...frame, sweep: splitSweep(frame.sweep).fit});
              resident.run();
              if (offset === 0) {
                stage.runAll();
              } else if (mode === 'fixed') {
                stage.run(offset - 1);
              } else if (mode === 'reusePreview') {
                stage.previewCarry();
                stage.runCameras(PLAYBACK_GROUPS[offset - 1], {reusePreview: true});
              } else {
                stage.runCameras(PLAYBACK_GROUPS[offset - 1]);
              }
              const actual = await readDepth(stage);
              const label = `${mode} frame ${6 + offset}`;
              if (mode === 'fixed') {
                for (const {index} of rig) {
                  const first = index * WORK_PIXELS;
                  expect(actual.validity.subarray(first, first + WORK_PIXELS).some(Boolean), `${label} camera ${index}`).toBe(true);
                }
                expected.push(actual);
              } else {
                expectSameRaster(actual, expected[offset], label);
              }
            } finally {
              closeFrame(frame);
            }
          }
        } finally {
          stage.destroy();
        }
      }
    });
    expect(errors).toEqual([]);
  } finally {
    pipeline?.destroy();
    device.destroy();
  }
}

it.skipIf(!log || !weights)('matches fixed groups through both public MoGe playback paths', async () => {
  if (!log || !weights) return;
  await checkPlayback(log, (device, {rig, columns}, mode) => new LearnedDepthStage(device, `schedule-moge-${mode}`, {
    rig, rgb: columns.rgb, placement: columns
  }, weights, {
    tokenBudget: TOKEN_BUDGET,
    ...(mode === 'fixed'
      ? {cameraGroups: PLAYBACK_GROUPS}
      // Both dynamic paths must warm-start the whole rig despite the partial group.
      : {cameraScheduling: 'dynamic', cameraGroups: [[0]]})
  }));
});

it.skipIf(!log || !promptWeights)('matches fixed groups through both public surface-filtered PromptDA playback paths', async () => {
  if (!log || !promptWeights) return;
  await checkPlayback(log, (device, {rig, columns}, mode) => new PromptDepthStage(device, `schedule-prompt-${mode}`, {
    rig, rgb: columns.rgb, placement: columns, promptDepth: columns.lidarDepth, promptValidity: columns.lidarValidity
  }, promptWeights, {
    surfaceFilter: true,
    ...(mode === 'fixed' ? {cameraGroups: PLAYBACK_GROUPS} : {cameraScheduling: 'dynamic'})
  }));
});
