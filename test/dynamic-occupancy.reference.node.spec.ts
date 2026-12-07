// Float64 Argoverse reference geometry and aggregate metric definitions.

import {describe, expect, it} from 'vitest';
import type {ObjectAnnotation} from '../src/argoverse/log';
import {MAP, MAP_CELLS} from '../src/perception/birds-eye-map';
import {
  ArgoverseOccupancyReference,
  DynamicOccupancyMetrics,
  forEachOccupancyFootprintCell,
  type OccupancyReferenceBox
} from '../src/stages/dynamic-occupancy-reference';
import {composePoses, invertPose} from '../src/stages/odometry-trajectory';

function pose(x: number, y: number, yaw = 0) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return Float64Array.of(c, -s, 0, x, s, c, 0, y, 0, 0, 1, 0);
}

function box(trackId: string, x: number, y: number, yaw = 0): ObjectAnnotation {
  return {trackId, category: 'VEHICLE', size: [1, 0.5, 1], boxToEgo: pose(x, y, yaw), interiorPointCount: 10};
}

function cell(x: number, y: number): number {
  return Math.floor((y - MAP.minimum) / MAP.cellSize) * MAP.width + Math.floor((x - MAP.minimum) / MAP.cellSize);
}

describe('Argoverse occupancy reference', () => {
  it('uses city-frame central and one-sided track differences in current ego axes', () => {
    const sweeps = [0n, 800_000_000n, 2_000_000_000n];
    const egos = [pose(1000, 2000), pose(1001, 2001, Math.PI / 2), pose(1002, 2002)];
    const rows = sweeps.map((_, i) => {
      const moving = box('moving', 1002 + [0, 2, 10][i], 2003);
      const parked = box('parked', 1004, 2006);
      const boxes = i === 1 ? [moving, parked, box('single', 1005, 2007)] : [moving, parked];
      return boxes.map(annotation => ({
        ...annotation,
        boxToEgo: composePoses(annotation.boxToEgo, invertPose(egos[i]))
      }));
    });
    const reference = new ArgoverseOccupancyReference({
      sweepTimestamps: sweeps,
      getEgoToCity: stamp => egos[sweeps.indexOf(stamp)],
      getAnnotations: index => rows[index]
    });
    const middle = reference.getFrame(1, [1.2, 2]);
    expect(middle.boxes[0].velocity?.[0]).toBeCloseTo(0, 12);
    expect(middle.boxes[0].velocity?.[1]).toBeCloseTo(-5, 12);
    expect(middle.boxes[0].moving).toBe(true);
    expect(middle.boxes[1].velocity).toEqual([0, 0]);
    expect(middle.boxes[1].moving).toBe(false);
    expect(middle.boxes[2].velocity).toBeNull();
    expect(reference.getFrame(0, []).boxes[0].velocity).toEqual([2.5, 0]);
    expect(reference.getFrame(2, []).boxes[0].velocity?.[0]).toBeCloseTo(8 / 1.2, 12);
    expect(middle.future[0]).toHaveLength(1);
    const [future] = middle.future[0];
    expect(future.boxToEgo[3]).toBeCloseTo(2, 12);
    expect(future.boxToEgo[7]).toBeCloseTo(-11, 12);
    expect(future.boxToEgo[4]).toBeCloseTo(-1, 12);
    expect(middle.future[1]).toEqual([]);
  });

  it('rasterises the padded footprint by cell centre, with yaw and grid clipping', () => {
    const cells: number[] = [];
    forEachOccupancyFootprintCell(box('box', -47.75, 0.25, Math.PI / 2), index => cells.push(index));
    expect(cells).toEqual([
      cell(-47.75, -0.25), cell(-47.25, -0.25),
      cell(-47.75, 0.25), cell(-47.25, 0.25),
      cell(-47.75, 0.75), cell(-47.25, 0.75)
    ]);
  });

  it('aggregates detection, velocity and forecast counts on their defined supports', () => {
    const moving: OccupancyReferenceBox = {
      ...box('moving', 0.25, 0.25), eligible: true, moving: true, velocity: [2, 0]
    };
    const parked: OccupancyReferenceBox = {
      ...box('parked', -5.75, 0.25), eligible: true, moving: false, velocity: [0, 0]
    };
    const missing: OccupancyReferenceBox = {
      ...box('missing', -21.75, 0.25), eligible: true, moving: false, velocity: null
    };
    const future = box('moving', 4.25, 0.25);
    const state = new Uint32Array(MAP_CELLS);
    const logOdds = new Int32Array(MAP_CELLS);
    const velocity = new Float32Array(2 * MAP_CELLS);
    const forecast = new Float32Array(MAP_CELLS).fill(0.5);
    const drivable = new Uint32Array(MAP_CELLS);
    const setRoad = (x: number, classification: number, vx = 0, vy = 0) => {
      const i = cell(x, 0.25);
      state[i] = classification;
      logOdds[i] = classification >= 2 ? 2048 : classification === 1 ? -2048 : 0;
      velocity.set([vx, vy], 2 * i);
      drivable[i] = 1;
    };
    setRoad(0.25, 3, 1, 0);
    setRoad(0.75, 3, 4, 0);
    setRoad(-5.75, 2, 0, 0.5);
    setRoad(9.25, 3, 3, 4);
    setRoad(9.75, 1);
    setRoad(10.25, 0);
    forEachOccupancyFootprintCell(future, index => { forecast[index] = 0.9; });
    const metrics = new DynamicOccupancyMetrics([2]);
    expect(metrics.summarize().forecast[0].recall).toBeNull();
    metrics.addFrame({state, velocity, forecast, logOdds}, drivable, {boxes: [moving, parked, missing], future: [[future]]});
    const summary = metrics.summarize();
    expect(summary.occupancy).toEqual({
      eligibleObjects: 3, foundObjects: 2, objectRecall: 2 / 3,
      occupiedRoadCells: 4, occupiedRoadShareInBoxes: 0.75,
      drivableCells: 6, drivableFree: 1 / 6, drivableUnknown: 1 / 6, drivableOccupied: 4 / 6,
      observedGridShare: 5 / MAP_CELLS
    });
    expect(summary.velocity).toEqual({
      movingCells: {count: 2, mean: 1.5, median: 1.5},
      movingObjects: {count: 1, mean: 0.5, median: 0.5},
      movingCoverage: {
        footprintCells: 9, occupiedCells: 2, dynamicCells: 2, directLidar: null, occupiedFootprintShare: 2 / 9,
        eligibleObjectSweeps: 1, scoredObjectSweeps: 1, scoredObjectShare: 1, eligibleTracks: 1, scoredTracks: 1
      },
      staticBoxCells: {count: 1, mean: 0.5, median: 0.5},
      outsideMovingCells: 2, falseDynamicCells: 1, staticFalseMotion: 0.5, staticMeanSpeed: 2.75, falseDynamicMeanSpeed: 5
    });
    expect(summary.forecast[0]).toMatchObject({horizon: 2, recall: 1, iou: 1, baselineRecall: 0, baselineIoU: 0});
  });

  it('scores overlapping objects independently and assigns cells without relying on annotation order', () => {
    const a: OccupancyReferenceBox = {...box('a', 0.25, 0.25), eligible: true, moving: true, velocity: [2, 0]};
    const b: OccupancyReferenceBox = {...box('b', 0.25, 0.25), eligible: true, moving: true, velocity: [6, 0]};
    const state = new Uint32Array(MAP_CELLS);
    const logOdds = new Int32Array(MAP_CELLS);
    const velocity = new Float32Array(2 * MAP_CELLS);
    const forecast = new Float32Array(0);
    const drivable = new Uint32Array(MAP_CELLS);
    const i = cell(0.25, 0.25);
    state[i] = 3;
    logOdds[i] = 2048;
    velocity[2 * i] = 3;
    const score = (boxes: OccupancyReferenceBox[]) => {
      const metrics = new DynamicOccupancyMetrics([]);
      metrics.addFrame({state, velocity, forecast, logOdds}, drivable, {boxes, future: []});
      return metrics.summarize().velocity;
    };
    const scoreAB = score([a, b]);
    expect(scoreAB).toEqual(score([b, a]));
    expect(scoreAB.movingCells).toMatchObject({count: 1, median: 1});
    expect(scoreAB.movingObjects).toMatchObject({count: 2, median: 2});
    expect(scoreAB.movingCoverage).toMatchObject({
      footprintCells: 9, occupiedCells: 1, eligibleObjectSweeps: 2, scoredObjectSweeps: 2,
      eligibleTracks: 2, scoredTracks: 2
    });
  });

  it('scores a nonzero no-motion baseline and keeps the current-occupancy cohort', () => {
    const a: OccupancyReferenceBox = {...box('a', 0.25, 0.25), eligible: true, moving: true, velocity: [2, 0]};
    const b: OccupancyReferenceBox = {...box('b', 12.25, 0.25), eligible: true, moving: true, velocity: [2, 0]};
    const nextA = box('a', 0.75, 0.25);
    const nextB = box('b', 12.75, 0.25);
    const state = new Uint32Array(MAP_CELLS);
    const logOdds = new Int32Array(MAP_CELLS);
    const velocity = new Float32Array(2 * MAP_CELLS);
    const forecast = new Float32Array(MAP_CELLS).fill(0.5);
    const drivable = new Uint32Array(MAP_CELLS);
    forEachOccupancyFootprintCell(a, i => { state[i] = 2; logOdds[i] = 2048; });
    forEachOccupancyFootprintCell(nextA, i => { forecast[i] = 0.9; });
    const metrics = new DynamicOccupancyMetrics([1]);
    metrics.addFrame({state, velocity, forecast, logOdds}, drivable, {boxes: [a, b], future: [[nextA, nextB]]});
    expect(metrics.summarize().forecast[0]).toEqual({
      horizon: 1, futureFootprintCells: 18, intersection: 9, union: 18, baselineIntersection: 6, baselineUnion: 21,
      recall: 9 / 18, iou: 9 / 18, baselineRecall: 6 / 18, baselineIoU: 6 / 21,
      withCurrentOccupancy: {
        futureFootprintCells: 9, intersection: 9, union: 9, baselineIntersection: 6, baselineUnion: 12,
        recall: 1, iou: 1, baselineRecall: 6 / 9, baselineIoU: 6 / 12
      }
    });
  });

  it('compares three displacements of the same donors at the diagnostic horizon', () => {
    const a: OccupancyReferenceBox = {...box('a', 0.25, 0.25), eligible: true, moving: true, velocity: [2.5, 0]};
    const b: OccupancyReferenceBox = {...box('b', 12.25, 0.25), eligible: true, moving: true, velocity: [2.5, 0]};
    const nextA = box('a', 0.75, 0.25);
    const nextB = box('b', 12.75, 0.25);
    const state = new Uint32Array(MAP_CELLS);
    const logOdds = new Int32Array(MAP_CELLS);
    const outlines = new Uint32Array(MAP_CELLS);
    const directLidar = new Int32Array(MAP_CELLS);
    const velocity = new Float32Array(2 * MAP_CELLS);
    const stationaryDonor = cell(-0.25, -0.25);
    forEachOccupancyFootprintCell(a, i => {
      state[i] = i === stationaryDonor ? 2 : 3;
      logOdds[i] = 2048;
      velocity[2 * i] = 2.5;
    });
    // The estimated-velocity diagnostic also moves this static-labelled donor. It lands
    // on another donor's prediction, leaving an empty cell at the leading edge.
    velocity[2 * stationaryDonor] = 5;
    // This unrelated moving return could reach nextB, but it is outside both current footprints.
    const background = cell(10.25, 0.25);
    state[background] = 3;
    logOdds[background] = 2048;
    velocity[2 * background] = 12.5;
    for (const i of [stationaryDonor, cell(0.25, 0.25), cell(12.25, 0.25)]) directLidar[i] = 896;
    const metrics = new DynamicOccupancyMetrics([], [0.2]);
    expect(metrics.referenceHorizons).toEqual([0.2]);
    metrics.addFrame({state, logOdds, velocity, forecast: new Float32Array(0)}, outlines,
      {boxes: [a, b], future: [[nextA, nextB]]}, directLidar);
    const summary = metrics.summarize();
    expect(summary.forecast).toEqual([]);
    expect(summary.velocity.movingCoverage).toMatchObject({
      footprintCells: 18, occupiedCells: 9, dynamicCells: 8,
      directLidar: {positiveCells: 3, occupiedAfterPositive: 2, dynamicAfterPositive: 1}
    });
    expect(summary.sourceConditionedForecast).toEqual([{
      horizon: 0.2, futureFootprintCells: 9, eligibleTrackSweeps: 2, scoredTrackSweeps: 1,
      donorCells: 9, dynamicDonorCells: 8,
      estimated: {intersection: 8, landedCells: 8, union: 9, recall: 8 / 9, iou: 8 / 9},
      stationary: {intersection: 6, landedCells: 9, union: 12, recall: 6 / 9, iou: 0.5},
      annotated: {intersection: 9, landedCells: 9, union: 9, recall: 1, iou: 1}
    }]);
  });

});
