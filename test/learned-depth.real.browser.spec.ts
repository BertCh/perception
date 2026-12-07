// MoGe-2 on the Argoverse 2 mirror. Skipped without the mirror or the local converted weights.
// Two seven-frame windows, with two frames for stereo history and two more for scale-field history.
// The three scored frames in each window cover a full playback group cycle. LiDAR only scores depth.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {
  composePoseRecords, invertPoseRecord, projectPinhole, transformPosePoint, unprojectPinhole
} from '@luma-contributors/analysis/analysis-core';
import type {Pose} from '../src/argoverse/log';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS, type RigCamera} from '../src/perception/rig';
import {LearnedDepthStage, loadMoGeWeights} from '../src/stages/learned-depth';
import {LearnedSourceStage, type LearnedSourceInputs} from '../src/stages/learned-source';
import {DepthScores, PLAYBACK_GROUPS, readDepth, readGroupStartup, type DepthReadout} from './support/depth-readout';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, openMirroredLog} from './support/gpu';

const WINDOWS = [[8, 14], [48, 54]] as const;
const FIRST_STEREO_FRAME = 2;
const FIRST_SCORED_FRAME = 4;
const TOKEN_BUDGET = 400;

const log = await openMirroredLog();
const weights = log ? await loadMoGeWeights() : null;

type SourceScores = {cameraRatios: number[][]; overlap: number[]};
type OverlapPair = {from: number; to: number; depthSlope: number; depthOffset: number};

function median(values: number[]): number {
  values.sort((a, b) => a - b);
  return values[values.length >> 1] ?? NaN;
}

function scoreStereoScaled(
  rig: readonly RigCamera[], frameIndex: number, scores: DepthScores,
  estimate: DepthReadout, stereo: DepthReadout, lidar: DepthReadout
): void {
  for (const {index, name} of rig) {
    const first = index * WORK_PIXELS;
    const last = first + WORK_PIXELS;
    const stereoRatios: number[] = [];
    for (let pixel = first; pixel < last; pixel++) {
      if (estimate.validity[pixel] && stereo.validity[pixel]) {
        stereoRatios.push(stereo.depth[pixel] / estimate.depth[pixel]);
      }
    }
    const scale = median(stereoRatios);
    expect(Number.isFinite(scale) && scale > 0, `positive stereo fit for ${name} on frame ${frameIndex}`).toBe(true);
    scores.add(estimate, lidar, first, last, scale);
  }
}

/** Fixed, LiDAR-labelled correspondences for both alignments. Retain pairs visible in both cameras. */
function findOverlapPairs(rig: readonly RigCamera[], poses: readonly Pose[], lidar: DepthReadout): OverlapPair[] {
  const pairs: OverlapPair[] = [];
  const egoToCamera = poses.map(pose => invertPoseRecord(pose));
  for (const camera of rig) {
    const first = camera.index * WORK_PIXELS;
    // One direction per camera pair. Each sample is identified by the source and target pixels.
    const targets = rig.filter(other => other.index > camera.index).map(other => ({
      other,
      pose: composePoseRecords(poses[camera.index], egoToCamera[other.index])
    }));
    for (let local = 0; local < WORK_PIXELS; local++) {
      const pixel = first + local;
      if (!lidar.validity[pixel]) continue;
      const depth = lidar.depth[pixel];
      const point = unprojectPinhole([local % camera.width, Math.floor(local / camera.width)], depth, camera.intrinsics);
      for (const {other, pose} of targets) {
        const there = transformPosePoint(pose, point);
        if (there[2] <= 0.5) continue;
        const [u, v] = projectPinhole(there, other.intrinsics);
        const x = Math.round(u);
        const y = Math.round(v);
        if (x < 0 || x >= other.width || y < 0 || y >= other.height) continue;
        const otherPixel = other.index * WORK_PIXELS + y * other.width + x;
        if (!lidar.validity[otherPixel]) continue;
        // Allow for rounding to working pixel centres, while dropping occluded surfaces.
        if (Math.abs(lidar.depth[otherPixel] - there[2]) > Math.max(0.2, 0.03 * there[2])) continue;
        pairs.push({from: pixel, to: otherPixel, depthSlope: (there[2] - pose[11]) / depth, depthOffset: pose[11]});
      }
    }
  }
  return pairs;
}

function scoreSource(scores: SourceScores, estimate: DepthReadout, lidar: DepthReadout, pairs: readonly OverlapPair[]): void {
  for (let pixel = 0; pixel < lidar.depth.length; pixel++) {
    if (lidar.validity[pixel] && estimate.validity[pixel]) {
      scores.cameraRatios[Math.floor(pixel / WORK_PIXELS)].push(estimate.depth[pixel] / lidar.depth[pixel]);
    }
  }
  for (const {from, to, depthSlope, depthOffset} of pairs) {
    // Transport the source prediction to the target's axial depth along the same calibrated ray.
    const there = depthSlope * estimate.depth[from] + depthOffset;
    const valid = estimate.validity[from] && estimate.validity[to] && there > 0.5 && estimate.depth[to] > 0;
    const error = valid ? Math.abs(Math.log(there / estimate.depth[to])) : Infinity;
    // Missing, unprojectable and large-error predictions all stay in the shared denominator.
    scores.overlap.push(Number.isFinite(error) ? error : Infinity);
  }
}

function summarizeSource(scores: SourceScores) {
  const cameraMedians = scores.cameraRatios.map(median);
  return {
    spread: Math.max(...cameraMedians) - Math.min(...cameraMedians),
    overlapMedian: median(scores.overlap),
    overlapWithin5: scores.overlap.filter(error => error < Math.log(1.05)).length / scores.overlap.length,
    pairs: scores.overlap.length
  };
}

describe.skipIf(!log || !weights)('learned depth on the Argoverse 2 mirror', () => {
  let device: WebGPUDevice;
  let pipeline: PerceptionPipeline;
  let rig: RigCamera[];
  const errors: string[] = [];
  const all = new DepthScores();
  const grouped = new DepthScores();
  let global: SourceScores;
  let field: SourceScores;
  let groupStartup: number[][];

  beforeAll(async () => {
    if (!log || !weights) return;
    rig = makeRig(log);
    const makeSourceScores = (): SourceScores => ({cameraRatios: rig.map(() => []), overlap: []});
    global = makeSourceScores();
    field = makeSourceScores();
    device = await createTestDevice();
    errors.push(...await collectGPUErrors(device, () => { pipeline = new PerceptionPipeline(device, rig); }));
    await measure(all, [[global, null], [field, undefined]]);
    await measure(grouped, [], PLAYBACK_GROUPS);
  }, 120_000);

  async function measure(
    scores: DepthScores, sources: ReadonlyArray<readonly [SourceScores, null | undefined]>,
    cameraGroups?: readonly (readonly number[])[]
  ): Promise<void> {
    if (!log || !weights) return;
    const columns = pipeline.columns;
    let learned: LearnedDepthStage | undefined;
    const calibrated: {stage: LearnedSourceStage; score: SourceScores}[] = [];
    try {
      errors.push(...await collectGPUErrors(device, async () => {
        learned = new LearnedDepthStage(device, 'test-moge', {rig, rgb: columns.rgb, placement: columns}, weights, {
          tokenBudget: TOKEN_BUDGET, cameraGroups
        });
        const inputs: LearnedSourceInputs = {
          rig, learnedDepth: learned.depth, learnedValidity: learned.validity,
          cameraTable: columns.cameraTable, placement: columns,
          cameraDepth: columns.cameraDepth, cameraDepthValidity: columns.cameraDepthValidity,
          lidarDepth: columns.lidarDepth, lidarValidity: columns.lidarValidity
        };
        for (const [score, setting] of sources) {
          const id = setting === null ? 'test-moge-global' : 'test-moge-field';
          calibrated.push({stage: new LearnedSourceStage(device, inputs, setting, id), score});
        }
        for (const [first, last] of WINDOWS) {
          pipeline.reset();
          learned.reset();
          for (const {stage} of calibrated) stage.reset();
          for (let frameIndex = first; frameIndex <= last; frameIndex++) {
            const frame = await loadFrame(log, rig, frameIndex);
            try {
              pipeline.upload(frame);
              pipeline.run();
            } finally {
              closeFrame(frame);
            }
            const offset = frameIndex - first;
            if (offset === 0) learned.runAll();
            else learned.run(offset % learned.groupCount);
            if (offset >= FIRST_STEREO_FRAME) for (const {stage} of calibrated) stage.run();
            if (offset < FIRST_SCORED_FRAME) continue;
            const [estimate, stereo, lidar] = await Promise.all([
              readDepth(learned),
              readDepth({depth: columns.cameraDepth, validity: columns.cameraDepthValidity}),
              readDepth({depth: columns.lidarDepth, validity: columns.lidarValidity})
            ]);
            scoreStereoScaled(rig, frameIndex, scores, estimate, stereo, lidar);
            if (calibrated.length) {
              const pairs = findOverlapPairs(rig, frame.cameraToEgo, lidar);
              for (const {stage, score} of calibrated) scoreSource(score, await readDepth(stage), lidar, pairs);
            }
          }
        }
        if (cameraGroups) {
          pipeline.reset();
          groupStartup = await readGroupStartup(learned, async offset => {
            const frame = await loadFrame(log, rig, WINDOWS[0][0] + offset);
            try {
              pipeline.upload(frame);
              pipeline.run();
            } finally {
              closeFrame(frame);
            }
          });
        }
      }));
    } finally {
      for (const {stage} of calibrated) stage.destroy();
      learned?.destroy();
    }
  }

  afterAll(() => {
    pipeline?.destroy();
    device?.destroy();
  });

  it('runs without GPU errors and scores six frames for both schedules', () => {
    expect(errors).toEqual([]);
    expect(all.pixels).toBe(6 * rig.length * WORK_PIXELS);
    expect(grouped.pixels).toBe(all.pixels);
  });

  it('refreshes only the scheduled cameras and carries the preceding group', () => {
    console.log(`LEARNED-DEPTH startup first=${groupStartup[0]} second=${groupStartup[1]} errors=${errors.length}`);
    expect(groupStartup).toEqual([[0, 1, 6], [0, 1, 2, 5, 6]]);
  });

  /**
   * Measured on frames 12–14 and 52–54 (Apple GPU via Chromium, 400 tokens), after fitting one
   * stereo median per camera and frame. Coverage is the fraction of working pixels with depth.
   *                δ<1.25   coverage   LiDAR pairs
   *   all cameras   0.776    0.824     394,514
   *   three groups  0.766    0.725     368,402
   */
  it('retains LiDAR accuracy and most depth coverage with three camera groups', () => {
    for (const [name, score] of [['all', all], ['3-groups', grouped]] as const) {
      console.log(`LEARNED-DEPTH ${name} delta=${score.delta.toFixed(3)} coverage=${score.coverage.toFixed(3)} pairs=${score.matched} errors=${errors.length}`);
      expect(score.delta, name).toBeGreaterThan(0.74);
      expect(score.matched, name).toBeGreaterThan(200_000);
    }
    expect(all.coverage).toBeGreaterThan(0.78);
    expect(grouped.coverage).toBeGreaterThan(0.67);
    expect(grouped.coverage).toBeGreaterThan(0.8 * all.coverage);
    expect(grouped.delta).toBeGreaterThan(all.delta - 0.035);
  });

  /**
   * Measured on frames 12–14 and 52–54 (Apple GPU via Chromium) on the same 42,020 overlap pairs.
   *                  per-camera median ratio spread   median |log ratio|   within 5%
   *   global fit     0.100                            0.111                0.222
   *   default field  0.060                            0.051                0.489
   */
  it('improves cross-camera depth agreement with the default scale field', () => {
    const baseline = summarizeSource(global);
    const refined = summarizeSource(field);
    for (const [name, score] of [['global', baseline], ['field', refined]] as const) {
      console.log(`LEARNED-SOURCE ${name} spread=${score.spread.toFixed(3)} overlapMedian=${score.overlapMedian.toFixed(3)} within5=${score.overlapWithin5.toFixed(3)} pairs=${score.pairs} errors=${errors.length}`);
      expect(score.pairs, name).toBeGreaterThan(1_000);
    }
    expect(refined.pairs).toBe(baseline.pairs);
    expect(refined.spread).toBeLessThan(0.10);
    expect(refined.spread).toBeLessThan(baseline.spread);
    expect(refined.overlapMedian).toBeLessThan(0.075);
    expect(refined.overlapMedian).toBeLessThan(baseline.overlapMedian);
    expect(refined.overlapWithin5).toBeGreaterThan(0.43);
    expect(refined.overlapWithin5).toBeGreaterThan(baseline.overlapWithin5);
  });
});
