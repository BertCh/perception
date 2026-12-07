// ObjectStage over the mirrored Argoverse 2 log, scored against the log's own annotations.
// Skipped when the mirror is absent: run `npm run fetch-data` first.
//
// Thresholds sit just below what the stage measured on all 81 mirrored sweeps of log
// 02678d04-cc9f-3148-9f95-1ba66347dff9 (see MEASURED). The run is deterministic, so a drop below
// them is a regression, not noise. False detections are counted within 5 m of the map's drivable
// area, which DrivableStage rasterises each frame, because Argoverse only annotates there.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {Device} from '@luma.gl/core';
import {getDrivableOutlines} from '../src/argoverse/hd-map';
import type {ArgoverseLog, ObjectAnnotation} from '../src/argoverse/log';
import {GPUResources} from '../src/gpu/resources';
import {DrivableStage} from '../src/stages/drivable';
import {
  OBJECT_SETTINGS,
  ObjectStage,
  isFindable,
  orderReferences,
  type ObjectStageInputs,
  type ObjectSummary
} from '../src/stages/objects';
import {createObjectInputs, writeObjectFrame} from './objects.support';
import {createTestDevice, openMirroredLog, readWords} from './support/gpu';

const FRAME_LIMIT = 81;

/**
 * Measured on the 81 sweeps: 535 findable annotations (at least 20 interior returns, centre within
 * 48 m), 443 matched (105 of them at IoU 0.5 or more), 1816 false detections within 5 m of the
 * drivable area (5 % precision without that region: 75 unmatched detections per frame, mostly
 * poles, trees and walls). About 35 ms per frame for the whole stage, run plus summary readback,
 * on an Apple GPU in headless Chromium. Per category: REGULAR_VEHICLE 350 findable, recall 1.0;
 * PEDESTRIAN 65, 0.79; BICYCLIST 28, 0.86; WHEELCHAIR 63, 0.22; BICYCLE 29, 0.14. Wheelchairs and
 * bicycles share one cluster with their rider, and only one of the pair can match it.
 * Ground: 1.2 % of returns on findable objects, above their bottom 0.3 m, are labelled ground; the
 * single-height baseline would put 4.6 % there, and it disagrees with SMRF on 5300 returns per
 * sweep, most of them hillside ground it calls obstacle.
 */
const MEASURED = {
  recall: 0.828,
  vehicleRecall: 1,
  precision: 0.196,
  meanIntersectionOverUnion: 0.352,
  meanCentreError: 0.68,
  identitySwitches: 18,
  groundInsideObjects: 0.012
} as const;

const log = await openMirroredLog();

/** Inside the box, and above its bottom 0.3 m where the road surface may intrude. */
function insideAbove(annotation: ObjectAnnotation, x: number, y: number, z: number): boolean {
  const pose = annotation.boxToEgo;
  const dx = x - pose[3];
  const dy = y - pose[7];
  const dz = z - pose[11];
  // Box axes are the columns of the rotation; project onto each.
  const u = pose[0] * dx + pose[4] * dy + pose[8] * dz;
  const v = pose[1] * dx + pose[5] * dy + pose[9] * dz;
  const w = pose[2] * dx + pose[6] * dy + pose[10] * dz;
  const [length, width, height] = annotation.size;
  return Math.abs(u) <= length / 2 && Math.abs(v) <= width / 2 && w <= height / 2 && w >= 0.3 - height / 2;
}

describe.skipIf(!log)('ObjectStage on the mirrored Argoverse 2 log', () => {
  let device: Device;
  let resources: GPUResources;
  let inputs: ObjectStageInputs;
  let drivable: DrivableStage;
  let stage: ObjectStage;

  beforeAll(async () => {
    const mirror = log as ArgoverseLog;
    device = await createTestDevice();
    resources = new GPUResources(device);
    inputs = createObjectInputs(resources);
    const outlines = getDrivableOutlines(await mirror.loadMap(), mirror.localOrigin);
    drivable = new DrivableStage(device, inputs.frameTable, outlines, []);
    stage = new ObjectStage(device, inputs, {regionOfInterest: drivable.drivable});
  });

  afterAll(() => {
    stage?.destroy();
    drivable?.destroy();
    resources?.destroy();
    device?.destroy();
  });

  it('finds and tracks the annotated objects', async () => {
    const mirror = log as ArgoverseLog;
    const frameCount = Math.min(mirror.sweepCount, FRAME_LIMIT);
    expect(frameCount).toBeGreaterThanOrEqual(10);
    const totals = {findable: 0, matched: 0, falseDetections: 0, switches: 0, iou: 0, error: 0};
    const vehicles = {findable: 0, matched: 0};
    let insideReturns = 0;
    let insideGround = 0;
    let insideBaselineGround = 0;
    const times: number[] = [];
    const summaries: ObjectSummary[] = [];
    for (let frame = 0; frame < frameCount; frame++) {
      const sweep = await mirror.loadSweep(frame);
      const count = writeObjectFrame(inputs, {
        frameIndex: frame,
        timestampMicroseconds: sweep.timestampNanoseconds / 1000n,
        positions: sweep.positions,
        egoToLocal: mirror.getEgoToLocal(sweep.timestampNanoseconds)
      });
      const annotations = mirror.getAnnotations(frame);
      stage.setAnnotations(annotations);
      await readWords(inputs.pointCount.buffer);
      const start = performance.now();
      drivable.run();
      stage.run();
      const summary = await stage.readSummary();
      times.push(performance.now() - start);
      summaries.push(summary);

      expect(summary.componentsComplete).toBe(1);
      expect(summary.tracksComplete).toBe(1);
      expect(summary.unclassifiedPoints).toBe(0);
      expect(summary.references).toBe(Math.min(annotations.length, 256));

      totals.findable += summary.findableReferences;
      totals.matched += summary.matchedReferences;
      totals.falseDetections += summary.falseDetections;
      totals.switches += summary.identitySwitches;
      if (summary.matchedReferences) {
        totals.iou += summary.meanIntersectionOverUnion * summary.matchedReferences;
        totals.error += summary.meanCentreError * summary.matchedReferences;
      }

      const matches = await stage.readReferenceMatches();
      const ordered = orderReferences(annotations);
      const findable = ordered.filter(isFindable);
      expect(findable.length).toBe(summary.findableReferences);
      for (const [row, annotation] of ordered.entries()) {
        if (!isFindable(annotation) || annotation.category !== 'REGULAR_VEHICLE') continue;
        vehicles.findable++;
        if (matches[row].detection >= 0) vehicles.matched++;
      }

      // Ground labels against the annotations: returns on an annotated object, clear of the
      // road under it, are not ground.
      const groundMask = await readWords(stage.groundMask.buffer);
      for (let row = 0; row < count; row++) {
        const [x, y, z] = sweep.positions.subarray(row * 3, row * 3 + 3);
        if (!findable.some(annotation => insideAbove(annotation, x, y, z))) continue;
        insideReturns++;
        insideGround += groundMask[row] ? 1 : 0;
        insideBaselineGround += z < OBJECT_SETTINGS.baselineGroundHeight ? 1 : 0;
      }
    }

    const recall = totals.matched / totals.findable;
    const precision = totals.matched / (totals.matched + totals.falseDetections);
    const meanIntersectionOverUnion = totals.iou / totals.matched;
    const meanCentreError = totals.error / totals.matched;
    const vehicleRecall = vehicles.matched / vehicles.findable;
    const groundInsideObjects = insideGround / insideReturns;
    const warm = times.slice(1).sort((a, b) => a - b);
    console.log(
      JSON.stringify({
        frames: frameCount,
        findable: totals.findable,
        matched: totals.matched,
        falseDetections: totals.falseDetections,
        recall,
        vehicleRecall,
        precision,
        meanIntersectionOverUnion,
        meanCentreError,
        identitySwitches: totals.switches,
        insideReturns,
        groundInsideObjects,
        baselineGroundInsideObjects: insideBaselineGround / insideReturns,
        medianMilliseconds: warm[warm.length >> 1]
      })
    );

    expect(recall).toBeGreaterThanOrEqual(MEASURED.recall - 0.02);
    expect(vehicleRecall).toBeGreaterThanOrEqual(MEASURED.vehicleRecall - 0.02);
    expect(precision).toBeGreaterThanOrEqual(MEASURED.precision - 0.02);
    expect(meanIntersectionOverUnion).toBeGreaterThanOrEqual(MEASURED.meanIntersectionOverUnion - 0.02);
    expect(meanCentreError).toBeLessThanOrEqual(MEASURED.meanCentreError + 0.05);
    expect(totals.switches).toBeLessThanOrEqual(MEASURED.identitySwitches + 5);
    expect(groundInsideObjects).toBeLessThanOrEqual(MEASURED.groundInsideObjects + 0.005);
    // Tracks persist: by the end most live tracks have been confirmed.
    const last = summaries[summaries.length - 1];
    expect(last.confirmedTracks).toBeGreaterThan(0.5 * last.liveTracks);
  });
});

if (!log) {
  describe('ObjectStage on the mirrored Argoverse 2 log', () => {
    it.skip('needs the Argoverse 2 mirror in public/data/av2 (npm run fetch-data)', () => {});
  });
}
