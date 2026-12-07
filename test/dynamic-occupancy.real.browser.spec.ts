// Persistent occupancy on consecutive frames of the mirrored Argoverse 2 Sensor log.
// Both stages ingest the same direct LiDAR and camera evidence. Only ego motion differs.

import {load} from '@loaders.gl/core';
import {ArrowLoader} from '@loaders.gl/tables/arrow';
import type {Table} from 'apache-arrow';
import {describe, expect, it} from 'vitest';
import {getDrivableOutlines} from '../src/argoverse/hd-map';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {makeRig} from '../src/perception/rig';
import {DrivableStage} from '../src/stages/drivable';
import {DynamicOccupancyStage} from '../src/stages/dynamic-occupancy';
import {DynamicOccupancyLidar} from '../src/stages/dynamic-occupancy-lidar';
import {ArgoverseOccupancyReference, DynamicOccupancyMetrics} from '../src/stages/dynamic-occupancy-reference';
import {ObjectStage} from '../src/stages/objects';
import {OdometryStage} from '../src/stages/odometry';
import {getStep, identityPose} from '../src/stages/odometry-trajectory';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, LOG_URL, openMirroredLog, readSignedWords, readWords} from './support/gpu';

const log = await openMirroredLog();

// MEASURED with recorded poses on all 81 sweeps, SMRF masking and a −1.0 nat free-prior limit.
// Object recall .95722, occupied road in boxes .95368, drivable free .97758, occupied .01660.
// 126 occupied moving cell-sweeps, moving-cell mean/median EPE 1.606/.694 m/s,
// moving-object median .664 m/s, and static false motion .00385.
// All-track recall/IoU .07907/.07133 at 1 s and .06198/.05682 at 2 s.
// Supported recall/IoU .16832/.15596 at 1 s and .09868/.08721 at 2 s.
// Track-conditioned estimated recall/IoU .18100/.17090 at 1 s. The no-motion scores were zero.
// With LiDAR odometry (same run): recall .95722, road in boxes .95029, drivable occupied .01665,
// moving-cell mean/median EPE 1.794/.500, moving-object median .437, false motion .00475,
// all-track recall/IoU .0651/.0570 at 1 s and .0165/.0139 at 2 s, supported .1386/.1203 and
// .0263/.0204, track-conditioned estimated .1505/.1382 at 1 s. Bounds sit just below both runs.
const BOUNDS = {
  recordedPoses: {
    objectRecall: 0.951, occupiedRoadShareInBoxes: 0.945, drivableFree: 0.976, drivableOccupied: 0.0175,
    movingCells: 122, movingObjectSweeps: 55, movingTracks: 3,
    movingCellMeanEpe: 1.69, movingCellMedianEpe: 0.73, movingObjectMedianEpe: 0.70,
    staticFalseMotion: 0.0043,
    forecast: [
      {recall: 0.0755, iou: 0.068, supportedRecall: 0.161, supportedIoU: 0.149},
      {recall: 0.0535, iou: 0.049, supportedRecall: 0.0855, supportedIoU: 0.0755}
    ],
    sourceConditionedOneSecond: {recall: 0.17, iou: 0.16}
  },
  lidarOdometry: {
    objectRecall: 0.951, occupiedRoadShareInBoxes: 0.945, drivableFree: 0.976, drivableOccupied: 0.0175,
    movingCells: 122, movingObjectSweeps: 55, movingTracks: 3,
    movingCellMeanEpe: 1.88, movingCellMedianEpe: 0.53, movingObjectMedianEpe: 0.46,
    staticFalseMotion: 0.0052,
    forecast: [
      {recall: 0.062, iou: 0.054, supportedRecall: 0.132, supportedIoU: 0.114},
      {recall: 0.0155, iou: 0.013, supportedRecall: 0.025, supportedIoU: 0.019}
    ],
    sourceConditionedOneSecond: {recall: 0.143, iou: 0.131}
  }
} as const;
const DIAGNOSTIC_HORIZONS = [0.2] as const;

type Report = ReturnType<DynamicOccupancyMetrics['summarize']>;
type PoseSource = keyof typeof BOUNDS;

function expectQuality(poseSource: PoseSource, result: Report, frames: number): void {
  const {occupancy, velocity, forecast, sourceConditionedForecast} = result;
  const bounds = BOUNDS[poseSource];
  expect.soft(result.frames, poseSource).toBe(frames);
  expect.soft(occupancy.objectRecall ?? 0, poseSource).toBeGreaterThanOrEqual(bounds.objectRecall);
  expect.soft(occupancy.occupiedRoadShareInBoxes ?? 0, poseSource)
    .toBeGreaterThanOrEqual(bounds.occupiedRoadShareInBoxes);
  expect.soft(occupancy.drivableFree ?? 0, poseSource).toBeGreaterThanOrEqual(bounds.drivableFree);
  expect.soft(occupancy.drivableOccupied ?? Infinity, poseSource).toBeLessThanOrEqual(bounds.drivableOccupied);
  expect.soft(occupancy.observedGridShare ?? 0, poseSource).toBeGreaterThan(0);
  expect.soft(velocity.movingCoverage.occupiedCells, poseSource).toBeGreaterThanOrEqual(bounds.movingCells);
  expect.soft(velocity.movingCoverage.scoredObjectSweeps, poseSource).toBeGreaterThanOrEqual(bounds.movingObjectSweeps);
  expect.soft(velocity.movingCoverage.scoredTracks, poseSource).toBeGreaterThanOrEqual(bounds.movingTracks);
  expect.soft(velocity.movingCells.mean ?? Infinity, poseSource).toBeLessThanOrEqual(bounds.movingCellMeanEpe);
  expect.soft(velocity.movingCells.median ?? Infinity, poseSource).toBeLessThanOrEqual(bounds.movingCellMedianEpe);
  expect.soft(velocity.movingObjects.median ?? Infinity, poseSource).toBeLessThanOrEqual(bounds.movingObjectMedianEpe);
  expect.soft(velocity.staticFalseMotion ?? Infinity, poseSource).toBeLessThanOrEqual(bounds.staticFalseMotion);
  expect.soft(velocity.movingCoverage.directLidar?.positiveCells ?? 0, poseSource).toBeGreaterThan(0);
  expect(forecast.map(result => result.horizon), poseSource).toEqual([1, 2]);
  for (const [index, stats] of forecast.entries()) {
    const label = `${poseSource}, ${stats.horizon} s`;
    const floor = bounds.forecast[index];
    expect.soft(stats.recall ?? 0, `${label} recall`).toBeGreaterThanOrEqual(floor.recall);
    expect.soft(stats.iou ?? 0, `${label} IoU`).toBeGreaterThanOrEqual(floor.iou);
    expect.soft(stats.withCurrentOccupancy.recall ?? 0, `${label} supported recall`)
      .toBeGreaterThanOrEqual(floor.supportedRecall);
    expect.soft(stats.withCurrentOccupancy.iou ?? 0, `${label} supported IoU`)
      .toBeGreaterThanOrEqual(floor.supportedIoU);
    for (const score of [stats, stats.withCurrentOccupancy]) {
      expect.soft(score.recall ?? 0, label).toBeGreaterThan(score.baselineRecall ?? Infinity);
      expect.soft(score.iou ?? 0, label).toBeGreaterThan(score.baselineIoU ?? Infinity);
    }
  }
  expect(sourceConditionedForecast.map(stats => stats.horizon), poseSource).toEqual([1, 2, 0.2]);
  const {estimated, stationary} = sourceConditionedForecast[0];
  const label = `${poseSource}, source-conditioned 1 s`;
  expect.soft(estimated.recall ?? 0, label).toBeGreaterThanOrEqual(bounds.sourceConditionedOneSecond.recall);
  expect.soft(estimated.iou ?? 0, label).toBeGreaterThanOrEqual(bounds.sourceConditionedOneSecond.iou);
  expect.soft(estimated.recall ?? 0, label).toBeGreaterThan(stationary.recall ?? Infinity);
  expect.soft(estimated.iou ?? 0, label).toBeGreaterThan(stationary.iou ?? Infinity);
  for (const stats of sourceConditionedForecast) {
    const label = `${poseSource}, source-conditioned ${stats.horizon} s`;
    expect.soft(stats.donorCells, label).toBeGreaterThan(0);
    expect.soft(stats.annotated.intersection, label).toBeGreaterThan(0);
  }
}

async function loadLidarOrigin(): Promise<readonly [number, number, number]> {
  const table = await load(`${LOG_URL}calibration/egovehicle_SE3_sensor.feather`, ArrowLoader, {
    worker: false
  }) as unknown as Table;
  const names = table.getChild('sensor_name')!;
  const row = Array.from(names).indexOf('up_lidar');
  if (row < 0) throw new Error('Extrinsic calibration for up_lidar is missing');
  return [
    Number(table.getChild('tx_m')!.get(row)),
    Number(table.getChild('ty_m')!.get(row)),
    Number(table.getChild('tz_m')!.get(row))
  ];
}

describe.skipIf(!log)('Dynamic occupancy on the Argoverse 2 mirror', () => {
  it('measures occupancy, velocity and forecasts with recorded and LiDAR ego steps', async () => {
    if (!log) return;
    const activeLog = log;
    const [origin, map] = await Promise.all([loadLidarOrigin(), activeLog.loadMap()]);
    const outlines = getDrivableOutlines(map, activeLog.localOrigin);
    const rig = makeRig(activeLog);
    const reference = new ArgoverseOccupancyReference(activeLog);
    const device = await createTestDevice();
    const frames = activeLog.sweepCount;
    let pipeline: PerceptionPipeline | undefined;
    let lidar: DynamicOccupancyLidar | undefined;
    let recorded: DynamicOccupancyStage | undefined;
    let estimated: DynamicOccupancyStage | undefined;
    let odometry: OdometryStage | undefined;
    let drivable: DrivableStage | undefined;
    let objects: ObjectStage | undefined;
    try {
      let reports: Record<PoseSource, Report> | undefined;
      let rejectedOdometrySteps = 0;
      const errors = await collectGPUErrors(device, async () => {
        pipeline = new PerceptionPipeline(device, rig);
        drivable = new DrivableStage(device, pipeline.columns.frameTable, outlines, []);
        objects = new ObjectStage(device, pipeline.columns, {regionOfInterest: drivable.drivable});
        lidar = new DynamicOccupancyLidar(device, {...pipeline.columns, groundMask: objects.groundMask}, {origin});
        const inputs = {observations: [
          {id: 'lidar', kind: 'lidar', directRayCast: true, map: lidar.map},
          {id: 'camera', kind: 'camera', map: pipeline.cameraMap}
        ] as const};
        recorded = new DynamicOccupancyStage(device, inputs);
        estimated = new DynamicOccupancyStage(device, inputs);
        odometry = new OdometryStage(device, pipeline.columns);
        const recordedMetrics = new DynamicOccupancyMetrics(recorded.horizons, DIAGNOSTIC_HORIZONS);
        const estimatedMetrics = new DynamicOccupancyMetrics(estimated.horizons, DIAGNOSTIC_HORIZONS);
        const weights = {camera: 0.25};
        let previousPose = activeLog.getEgoToCity(activeLog.sweepTimestamps[0]);
        for (let index = 0; index < frames; index++) {
          const frame = await loadFrame(activeLog, rig, index);
          try {
            pipeline.upload(frame);
            pipeline.run();
            drivable.run();
            objects.setAnnotations(activeLog.getAnnotations(index));
            objects.run();
            lidar.run();
            odometry.run();
          } finally {
            closeFrame(frame);
          }
          const pose = activeLog.getEgoToCity(frame.timestampNanoseconds);
          const seconds = Number(frame.timestampNanoseconds - activeLog.sweepTimestamps[0]) / 1e9;
          recorded.update({seconds, currentToPrevious: getStep(previousPose, pose), weights});
          const step = await odometry.readStep();
          if (index > 0 && !step?.accepted) rejectedOdometrySteps++;
          // Preserve both streams on the same sweeps. A rejected ICP step falls back to identity.
          estimated.update({seconds, currentToPrevious: step?.accepted ? step.currentToPrevious : identityPose(), weights});
          previousPose = pose;
          const truth = reference.getFrame(index, recordedMetrics.referenceHorizons);
          const [road, lidarOdds, a, b] = await Promise.all([
            readWords(drivable.drivable.buffer), readSignedWords(lidar.map.logOdds.buffer),
            recorded.readSnapshot(), estimated.readSnapshot()
          ]);
          recordedMetrics.addFrame(a, road, truth, lidarOdds);
          estimatedMetrics.addFrame(b, road, truth, lidarOdds);
        }
        const a = recordedMetrics.summarize();
        const b = estimatedMetrics.summarize();
        console.log(JSON.stringify({
          test: 'dynamic-occupancy.real', lidarOrigin: origin, groundMask: true, weights, rejectedOdometrySteps,
          recordedPoses: a, lidarOdometry: b
        }));
        reports = {recordedPoses: a, lidarOdometry: b};
      });
      expect(errors).toEqual([]);
      expect(frames).toBeGreaterThanOrEqual(21);
      expect(rejectedOdometrySteps).toBeLessThan(frames - 1);
      expect(reports).toBeDefined();
      expectQuality('recordedPoses', reports!.recordedPoses, frames);
      expectQuality('lidarOdometry', reports!.lidarOdometry, frames);
    } finally {
      odometry?.destroy();
      estimated?.destroy();
      recorded?.destroy();
      lidar?.destroy();
      objects?.destroy();
      drivable?.destroy();
      pipeline?.destroy();
      device.destroy();
    }
  });
});
