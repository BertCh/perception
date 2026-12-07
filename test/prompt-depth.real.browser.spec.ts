// PromptDA-S on the Argoverse 2 mirror. Skipped without the mirror or the local converted weights.
// Two six-frame windows, scoring one complete camera-group cycle after refreshing and warming up.
// LiDAR rows are partitioned before visibility filtering and before any camera sees the prompt.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import type {LidarSweep} from '../src/argoverse/log';
import {PerceptionPipeline, POINT_CAPACITY} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS, type RigCamera} from '../src/perception/rig';
import {loadPromptDepthWeights, PromptDepthStage, type PromptDepthOptions} from '../src/stages/prompt-depth';
import {DepthScores, PLAYBACK_GROUPS, readDepth, readGroupStartup, type DepthReadout} from './support/depth-readout';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, openMirroredLog, readWords} from './support/gpu';

const WINDOWS = [[6, 11], [46, 51]] as const;
const FIRST_SCORED_FRAME = 3;
const MASK_CHECK_FRAME = WINDOWS[0][0] + FIRST_SCORED_FRAME;
const SKY_MARGIN = 12;
const NO_RETURN = 0x7f800000; // Positive infinity, the production projection's empty z-buffer word.

const log = await openMirroredLog();
const weights = log ? await loadPromptDepthWeights() : null;

type PointPartition = {positions: Float32Array; count: number};

function splitSweep(sweep: LidarSweep) {
  const count = Math.min(sweep.pointCount, POINT_CAPACITY);
  // Zero-pad the upload so the fit buffer contains no withheld rows, even beyond its point count.
  const fit: PointPartition = {positions: new Float32Array(3 * POINT_CAPACITY), count: 0};
  const heldOut: PointPartition = {positions: new Float32Array(3 * POINT_CAPACITY), count: 0};
  for (let row = 0; row < count; row++) {
    const partition = ((Math.imul(row, 0x9e3779b1) >>> 16) & 1) === 0 ? fit : heldOut;
    const source = 3 * row;
    const target = 3 * partition.count++;
    partition.positions[target] = sweep.positions[source];
    partition.positions[target + 1] = sweep.positions[source + 1];
    partition.positions[target + 2] = sweep.positions[source + 2];
  }
  return {fit, heldOut};
}

function skywardCount(rig: readonly RigCamera[], estimate: DepthReadout, fullLidar: DepthReadout): number {
  let count = 0;
  for (const {index, width, height} of rig) {
    const first = index * WORK_PIXELS;
    const top = new Int32Array(width).fill(height);
    // Proxy for sky leakage: pixels well above the first full-sweep return in their column.
    // Columns without returns give no evidence about where the sky starts.
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (fullLidar.validity[first + y * width + x] && top[x] === height) top[x] = y;
      }
    }
    for (let x = 0; x < width; x++) {
      if (top[x] === height) continue;
      for (let y = 0; y + SKY_MARGIN < top[x]; y++) count += Number(estimate.validity[first + y * width + x] !== 0);
    }
  }
  return count;
}

type PromptRun = {scores: DepthScores; skyward: number; stageMs: number; frames: number};
type MaskCheck = {changed: number; fromFullSweep: number; validityMismatch: number; maxRelativeError: number};

describe.skipIf(!log || !weights)('prompt depth on the Argoverse 2 mirror', () => {
  let device: WebGPUDevice;
  let pipeline: PerceptionPipeline;
  let rig: RigCamera[];
  let raw: PromptRun;
  let filtered: PromptRun;
  let grouped: PromptRun;
  let groupStartup: number[][];
  let maskCheck: MaskCheck | undefined;
  const errors: string[] = [];
  const isolationChecks: {fitPoints: number; heldOutPoints: number; labelled: number}[] = [];

  beforeAll(async () => {
    if (!log || !weights) return;
    rig = makeRig(log);
    device = await createTestDevice();
    errors.push(...await collectGPUErrors(device, () => { pipeline = new PerceptionPipeline(device, rig); }));
    raw = await measure('raw', {}, 'split');
    filtered = await measure('filtered', {surfaceFilter: true}, 'mask');
    grouped = await measure('3-groups', {surfaceFilter: true, cameraGroups: PLAYBACK_GROUPS});
  }, 120_000);

  afterAll(() => {
    pipeline?.destroy();
    device?.destroy();
  });

  function project(partition: PointPartition): void {
    const {points, pointCount} = pipeline.columns;
    points.buffer.write(partition.positions);
    pointCount.buffer.write(Uint32Array.of(partition.count));
    pipeline.run();
  }

  async function checkMaskedDepths(stage: PromptDepthStage, baseline: DepthReadout, full: DepthReadout): Promise<MaskCheck> {
    const {lidarDepth, lidarValidity} = pipeline.columns;
    const fit = await readDepth({depth: lidarDepth, validity: lidarValidity});
    let changed = 0;
    let fromFullSweep = 0;
    const modified = fit.depth.map((depth, pixel) => {
      if (fit.validity[pixel]) return depth;
      changed++;
      if (full.validity[pixel]) {
        fromFullSweep++;
        return full.depth[pixel];
      }
      // Plausible metric depths in other masked pixels exercise areas beyond LiDAR support.
      return 5 + pixel % 61;
    });
    lidarDepth.buffer.write(modified);
    try {
      // Run the demo's filtered path again with the same RGB, pose, fit samples and fit mask.
      stage.run();
      const actual = await readDepth(stage);
      const validityMismatch = actual.validity.findIndex((valid, pixel) => valid !== baseline.validity[pixel]);
      let maxRelativeError = 0;
      for (let pixel = 0; pixel < baseline.depth.length; pixel++) {
        if (!baseline.validity[pixel]) continue;
        const error = Math.abs(actual.depth[pixel] - baseline.depth[pixel]) / Math.max(1, baseline.depth[pixel]);
        maxRelativeError = Math.max(maxRelativeError, error);
      }
      return {changed, fromFullSweep, validityMismatch, maxRelativeError};
    } finally {
      lidarDepth.buffer.write(fit.depth);
    }
  }

  async function measure(name: string, options: PromptDepthOptions, proof?: 'split' | 'mask'): Promise<PromptRun> {
    const run = {scores: new DepthScores(), skyward: 0, stageMs: 0, frames: 0};
    if (!log || !weights) return run;
    const {columns} = pipeline;
    const lidar = {depth: columns.lidarDepth, validity: columns.lidarValidity};
    let stage: PromptDepthStage | undefined;
    try {
      errors.push(...await collectGPUErrors(device, async () => {
        stage = new PromptDepthStage(device, `test-prompt-${name}`, {
          rig, rgb: columns.rgb, placement: columns, promptDepth: lidar.depth, promptValidity: lidar.validity
        }, weights, options);
        for (const [first, last] of WINDOWS) {
          pipeline.reset();
          stage.reset();
          for (let frameIndex = first; frameIndex <= last; frameIndex++) {
            const frame = await loadFrame(log, rig, frameIndex);
            try {
              pipeline.upload(frame);
            } finally {
              closeFrame(frame);
            }
            const offset = frameIndex - first;
            const scored = offset >= FIRST_SCORED_FRAME;
            const verify = proof === 'split' && offset === FIRST_SCORED_FRAME;
            const split = splitSweep(frame.sweep);
            // Capture reference depth and validity before replacing the point input with the fit
            // partition. From here on the full-sweep readback is used only on the CPU.
            if (scored) pipeline.run();
            const full = scored ? await readDepth(lidar) : undefined;
            const fullBits = verify ? await readWords(columns.lidarDepthBits.buffer) : undefined;
            project(split.fit);
            const fitBits = scored ? await readWords(columns.lidarDepthBits.buffer) : undefined;
            const fitMask = verify ? await readWords(lidar.validity.buffer) : undefined;
            const started = performance.now();
            if (offset === 0) stage.runAll();
            else stage.run(offset % stage.groupCount);
            if (!full || !fitBits) continue;
            await device.handle.queue.onSubmittedWorkDone();
            run.stageMs += performance.now() - started;
            const estimate = await readDepth(stage);
            // Use the full-sweep visibility filter for the score, and drop any pixel hit by a fit
            // return even if that return was pruned from the prompt by the fit visibility filter.
            const reference = {depth: full.depth, validity: full.validity.map((valid, pixel) =>
              fitBits[pixel] === NO_RETURN ? valid : 0)};
            run.scores.add(estimate, reference);
            run.skyward += skywardCount(rig, estimate, full);
            run.frames++;

            if (proof === 'mask' && frameIndex === MASK_CHECK_FRAME) maskCheck = await checkMaskedDepths(stage, estimate, full);
            if (fullBits && fitMask) {
              // Reproject the other physical partition with the production projector. The full
              // z-buffer must be the union's minimum, and every scoring label must be a withheld
              // return in a pixel that could never have entered the prompt.
              project(split.heldOut);
              const heldBits = await readWords(columns.lidarDepthBits.buffer);
              expect(fullBits.findIndex((bits, pixel) => bits !== Math.min(fitBits[pixel], heldBits[pixel])),
                `partition projection on frame ${frameIndex}`).toBe(-1);
              const heldDepth = new Float32Array(heldBits.buffer);
              expect(reference.validity.findIndex((valid, pixel) => valid !== 0 &&
                (fitMask[pixel] !== 0 || heldBits[pixel] === NO_RETURN || heldDepth[pixel] !== reference.depth[pixel])),
              `fit/held-out isolation on frame ${frameIndex}`).toBe(-1);
              isolationChecks.push({fitPoints: split.fit.count, heldOutPoints: split.heldOut.count,
                labelled: reference.validity.reduce((count, valid) => count + valid, 0)});
            }
          }
        }
        if (options.cameraGroups) {
          pipeline.reset();
          groupStartup = await readGroupStartup(stage, async offset => {
            const frame = await loadFrame(log, rig, WINDOWS[0][0] + offset);
            try {
              pipeline.upload(frame);
            } finally {
              closeFrame(frame);
            }
            project(splitSweep(frame.sweep).fit);
          });
        }
      }));
    } finally {
      stage?.destroy();
    }
    return run;
  }

  it('runs without GPU errors and scores only returns withheld from the prompt', () => {
    expect(errors).toEqual([]);
    expect(isolationChecks).toHaveLength(WINDOWS.length);
    for (const {fitPoints, heldOutPoints, labelled} of isolationChecks) {
      console.log(`PROMPT-DEPTH split fitPoints=${fitPoints} heldOutPoints=${heldOutPoints} heldOutPixels=${labelled} errors=${errors.length}`);
      expect(fitPoints / heldOutPoints).toBeGreaterThan(0.95);
      expect(fitPoints / heldOutPoints).toBeLessThan(1.05);
      expect(labelled).toBeGreaterThan(15_000);
    }
    expect(raw.frames).toBe(6);
    expect(filtered.frames).toBe(raw.frames);
    expect(grouped.frames).toBe(raw.frames);
    expect(filtered.scores.tested).toBe(raw.scores.tested);
    expect(grouped.scores.tested).toBe(raw.scores.tested);
  });

  /** Measured on frame 9: 302,912 replacements, 26,771 from the full sweep, and identical output. */
  it('ignores positive prompt depths wherever the fit mask is zero', () => {
    expect(maskCheck).toBeDefined();
    const {changed, fromFullSweep, validityMismatch, maxRelativeError} = maskCheck!;
    console.log(`PROMPT-DEPTH mask frame=${MASK_CHECK_FRAME} changed=${changed} fullSweep=${fromFullSweep} ` +
      `validityMismatch=${validityMismatch} maxRelativeError=${maxRelativeError} errors=${errors.length}`);
    expect(changed).toBeGreaterThan(250_000);
    expect(fromFullSweep).toBeGreaterThan(15_000);
    expect(validityMismatch).toBe(-1);
    expect(maxRelativeError).toBeLessThan(0.00001);
  });

  it('refreshes only the scheduled cameras and carries the preceding group', () => {
    console.log(`PROMPT-DEPTH startup first=${groupStartup[0]} second=${groupStartup[1]} errors=${errors.length}`);
    expect(groupStartup).toEqual([[0, 1, 6], [0, 1, 2, 5, 6]]);
  });

  /**
   * Measured on frames 9–11 and 49–51 (Apple GPU via Chromium):
   *                          δ<1.25   within 10%   image coverage   held-out retention   sky leak   ms/frame
   *   all cameras, raw       0.866    0.692        1.000            1.000                0.133      601
   *   all cameras, filtered  0.866    0.692        0.849            1.000                0.026      602
   *   3 groups, filtered     0.853    0.679        0.747            0.929                0.023      204
   * Sky leak is the fraction of valid depth above the LiDAR envelope. Timings are diagnostic.
   */
  it('keeps held-out depth accurate while reducing sky leakage and carrying camera groups', () => {
    for (const [name, run, retentionFloor] of [['raw', raw, 0.98], ['filtered', filtered, 0.96], ['3-groups', grouped, 0.88]] as const) {
      const {scores} = run;
      console.log(`PROMPT-DEPTH ${name} delta=${scores.delta.toFixed(3)} within10=${scores.within10.toFixed(3)} ` +
        `coverage=${scores.coverage.toFixed(3)} retained=${scores.retained.toFixed(3)} ` +
        `skyLeak=${(run.skyward / scores.valid).toFixed(3)} ms=${(run.stageMs / run.frames).toFixed(0)} errors=${errors.length}`);
      expect(scores.delta, name).toBeGreaterThan(0.80);
      expect(scores.within10, name).toBeGreaterThan(0.61);
      expect(scores.retained, name).toBeGreaterThan(retentionFloor);
    }
    const rawLeak = raw.skyward / raw.scores.valid;
    expect(rawLeak).toBeGreaterThan(0.08);
    expect(filtered.skyward / filtered.scores.valid).toBeLessThan(0.4 * rawLeak);
    expect(filtered.scores.retained).toBeGreaterThan(0.98 * raw.scores.retained);
    expect(filtered.scores.delta).toBeGreaterThan(raw.scores.delta - 0.015);
    expect(filtered.scores.within10).toBeGreaterThan(raw.scores.within10 - 0.015);
    expect(grouped.skyward / grouped.scores.valid).toBeLessThan(0.4 * rawLeak);
    expect(grouped.scores.retained).toBeGreaterThan(0.87 * filtered.scores.retained);
    expect(grouped.scores.delta).toBeGreaterThan(filtered.scores.delta - 0.04);
    expect(grouped.scores.within10).toBeGreaterThan(filtered.scores.within10 - 0.04);
  });
});
