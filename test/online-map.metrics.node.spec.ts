// The map references and comparison statistics against hand-computed examples, without WebGPU.

import {describe, expect, it} from 'vitest';
import {tableFromArrays} from 'apache-arrow';
import {gridForTrajectory, mapCell, mapCellCentre, segmentInRasterMask, type MapXY, type OnlineMapGrid} from '../src/stages/online-map-grid';
import {
  clipToObserved, sampleObservedLines, scoreCurbs, scoreElevation, scoreMarkings, scoreMaskIoU
} from '../src/stages/online-map-metrics';
import {dissolveDrivableBoundaries, packOnlineMapReference, rasteriseMapPolygons} from '../src/stages/online-map-reference';
import {bridgeSparseStripes, filterStripeComponents, isolatedPaintTangents, joinSkeletonPaths, restoreCorridorVertices, traceSkeleton} from '../src/stages/online-map-vectorise';
import {splitAtJunctions, trimRepeatedSegments} from '../src/stages/online-map-line-topology';
import {buildCurbBarriers, findRoadSurface} from '../src/stages/online-map-road';
import {OnlineMapProfiles} from '../src/stages/online-map-profiles';
import {packOnlineMapReflectance, readOnlineMapLaserNumbers} from '../src/stages/online-map-lidar';

const grid: OnlineMapGrid = {origin: [0, 0], width: 4, height: 2, cellSize: 1};
const unitSamples = (points: MapXY[]) => points.map(point => ({point, weight: 1}));

it('uses the trajectory bounds and a fixed margin, snapped to the raster lattice', () => {
  const first = Float64Array.of(1, 0, 0, 6.1, 0, 1, 0, -3.1, 0, 0, 1, 0);
  const second = Float64Array.of(1, 0, 0, 8.9, 0, 1, 0, -1.7, 0, 0, 1, 0);
  expect(gridForTrajectory([first, second], 1, 0.5)).toEqual({origin: [5, -4.5], width: 10, height: 8, cellSize: 0.5});
});

describe('observed map comparisons', () => {
  it('clips the segment against individual observed cells before resampling', () => {
    const observed = Uint32Array.of(1, 1, 0, 1, 0, 0, 0, 0);
    const paths = [[[-1, 0.5], [5, 0.5]]] as const;
    expect(clipToObserved(paths, grid, observed)).toEqual([
      [[0, 0.5], [1, 0.5], [2, 0.5]], [[3, 0.5], [4, 0.5]]
    ]);
    const points = sampleObservedLines(paths, grid, observed);
    expect(points).toHaveLength(30);
    expect(points[0].point[0]).toBeCloseTo(0.05, 10);
    expect(points[19].point[0]).toBeCloseTo(1.95, 10);
    expect(points[20].point[0]).toBeCloseTo(3.05, 10);
    expect(points.at(-1)?.point[0]).toBeCloseTo(3.95, 10);
    expect(clipToObserved([[[0, 1], [4, 1]]], grid, observed)).toEqual([]);
    expect(clipToObserved([[[0.99, 0], [1.03, 0.04]]], grid, Uint32Array.of(1, 0))).toEqual([
      [[0.99, 0], [1, 0.01]]
    ]);
  });

  it('gives both Chamfer means and inclusive directional hit rates', () => {
    const score = scoreMarkings(unitSamples([[0, 0], [2, 0]]), unitSamples([[0, 0], [0, 1], [0, 3]]));
    expect(score.chamfer).toBeCloseTo(7 / 6, 12);
    expect(score.truncatedChamfer).toBeCloseTo(7 / 12, 12);
    expect(score).toMatchObject({
      predictedSamples: 2, referenceSamples: 3,
      precisionHalfMetre: 0.5, recallHalfMetre: 1 / 3, precisionOneMetre: 0.5, recallOneMetre: 2 / 3
    });
    const missed = scoreMarkings([], unitSamples([[0, 0]]));
    expect(missed.chamfer).toBeNaN();
    expect(missed.precisionHalfMetre).toBeNaN();
    expect(missed.recallOneMetre).toBe(0);
  });

  it('gives a 2 cm clipped fragment 2 cm of weight', () => {
    const observed = new Uint32Array(8).fill(1);
    const reference = sampleObservedLines([[[0, 0.5], [1, 0.5]], [[2, 0.5], [2.02, 0.5]]], grid, observed);
    const predicted = sampleObservedLines([[[0, 0.5], [1, 0.5]]], grid, observed);
    expect(reference).toHaveLength(11);
    expect(reference[10].weight).toBeCloseTo(0.02, 10);
    expect(scoreMarkings(predicted, reference).recallHalfMetre).toBeCloseTo(1 / 1.02, 10);
  });

  it('reports directed curb distance and signed elevation bias with missing cells excluded', () => {
    expect(scoreCurbs(unitSamples([[0, 0], [4, 2]]), unitSamples([[0, 0.5], [4, 0.5], [8, 0.5]]))).toEqual({
      curbCells: 2, boundarySamples: 3, medianCurbToBoundary: 1, recallHalfMetre: 1 / 3, recallOneMetre: 1 / 3
    });
    expect(scoreElevation(
      [[0.5, 0.5, 4], [1.5, 0.5, 6], [2.5, 0.5, -100], [4, 0.5, 6]],
      Float32Array.of(5, 3, 7, 4), Uint32Array.of(1, 1, 0, 1), grid
    )).toEqual({archiveVertices: 4, inGrid: 3, vertices: 2, medianAbsoluteError: 2, bias: -1});
  });

  it('rasterises the polygon union, and scores its IoU only on observed cells', () => {
    const reference = rasteriseMapPolygons(grid, [
      [[0, 0], [2, 0], [2, 1], [0, 1]], [[1, 0], [3, 0], [3, 1], [1, 1]]
    ]);
    expect(reference).toEqual(Uint32Array.of(1, 1, 1, 0, 0, 0, 0, 0));
    expect(scoreMaskIoU(
      Uint32Array.of(0, 1, 0, 1, 1, 0, 0, 0), reference, Uint32Array.of(0, 1, 1, 1, 0, 1, 1, 1)
    )).toEqual({iou: 1 / 3, intersection: 1, union: 3, predictedCells: 2, referenceCells: 2});
    expect(scoreMaskIoU(reference, reference, new Uint32Array(reference.length)).iou).toBeNaN();
  });
});

it('dissolves the shared seam of two areas, even when only one subdivides it', () => {
  const exterior = dissolveDrivableBoundaries([
    [[0, 0], [1, 0], [1, 2], [0, 2], [0, 0]],
    [[1, 0], [2, 0], [2, 2], [1, 2], [1, 1], [1, 0]]
  ]);
  expect(exterior).toHaveLength(6);
  expect(exterior.every(edge => edge[0][0] !== 1 || edge[1][0] !== 1)).toBe(true);
  expect(exterior.reduce((sum, [a, b]) => sum + Math.hypot(b[0] - a[0], b[1] - a[1]), 0)).toBe(8);
});

it('grows the road from a trajectory seed until a step or missing ground blocks it', () => {
  const road = findRoadSurface(grid, [[0.5, 0.5]], Uint32Array.of(1, 1, 1, 1, 0, 0, 1, 1),
    Float32Array.of(0, 0, 0.4, 0.4, NaN, NaN, 0.4, 0.4), new Float32Array(8), new Uint32Array(8));
  expect(road).toEqual(Uint32Array.of(1, 1, 0, 0, 0, 0, 0, 0));
});

it('keeps one centreline for a shared double stripe, reverses the crosswalk edge and keeps raw z', () => {
  const a = {x: 100, y: 200, z: 12};
  const b = {x: 103, y: 200, z: 13};
  const c = {x: 100, y: 201, z: 12};
  const d = {x: 103, y: 201, z: 13};
  const lane = (left: unknown[], right: unknown[], leftMark: string, rightMark: string) => ({
    left_lane_boundary: left, right_lane_boundary: right,
    left_lane_mark_type: leftMark, right_lane_mark_type: rightMark
  });
  const reference = packOnlineMapReference({
    lane_segments: {
      first: lane([a, b], [c, d], 'DOUBLE_SOLID_YELLOW', 'NONE'),
      second: lane([c, d], [b, b, a], 'UNKNOWN', 'DOUBLE_SOLID_YELLOW')
    },
    pedestrian_crossings: {crossing: {edge1: [a, b], edge2: [c, d]}},
    drivable_areas: {road: {area_boundary: [a, b, d, c]}}
  }, [100, 200, 10]);
  expect(reference.paintedBoundaries).toEqual([{markType: 'DOUBLE_SOLID_YELLOW', path: [[0, 0, 2], [3, 0, 3]]}]);
  expect(reference.crosswalks).toEqual([[[0, 0, 2], [3, 0, 3], [3, 1, 3], [0, 1, 2]]]);
  expect(reference.drivableBoundaries[0]).toEqual([...reference.crosswalks[0], [0, 0, 2]]);
  expect(reference.elevationVertices).toHaveLength(4);
});

it('traces each arm of a junction and keeps closed loops as one self-edge', () => {
  const mask = (cells: number[]) => Uint32Array.from({length: 25}, (_, i) => Number(cells.includes(i)));
  const tee = traceSkeleton(mask([7, 11, 12, 13, 17, 22]), 5, 5);
  expect(tee.map(line => [...line].sort((a, b) => a - b))).toEqual([[7, 12], [11, 12], [12, 13], [12, 17, 22]]);
  const loop = traceSkeleton(mask([6, 7, 8, 11, 13, 16, 17, 18]), 5, 5);
  expect(loop).toEqual([[6, 7, 8, 13, 18, 17, 16, 11, 6]]);
});

it('joins straight traces across junctions and gaps and prunes only short terminal spurs', () => {
  const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 12, height: 6};
  const traces = [[25, 26, 27], [27, 28], [27, 15], [30, 31, 32], [37, 38]];
  const corridor = new Uint32Array(72).fill(1);
  const x = (paths: MapXY[][]) => paths.map(path => path.map(([x]) => Math.round((x / 0.2) - 0.5)));
  expect(x(joinSkeletonPaths(traces, grid, corridor))).toEqual([[1, 2, 3, 4, 6, 7, 8], [1, 2]]);
  corridor[29] = 0;
  expect(x(joinSkeletonPaths(traces, grid, corridor))).toEqual([[1, 2, 3, 4], [6, 7, 8], [1, 2]]);
});

it('links a directional singleton between paint traces and rejects a wide component', () => {
  const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 14, height: 5};
  const cells = [29, 30, 31, 32, 34, 36, 37, 38, 39];
  const skeleton = Uint32Array.from({length: 70}, (_, i) => Number(cells.includes(i)));
  const orphan = Uint32Array.from({length: 70}, (_, i) => Number(i === 34));
  const tangents = isolatedPaintTangents(grid, skeleton, orphan);
  expect(tangents.get(34)).toEqual([1, 0]);
  const traces = traceSkeleton(skeleton, grid.width, grid.height);
  const joined = joinSkeletonPaths([...traces, [34]], grid, new Uint32Array(70).fill(1), tangents);
  expect(joined).toHaveLength(1);
  expect(joined[0]).toHaveLength(cells.length);
  expect(filterStripeComponents(grid, joined, skeleton).lines).toEqual(joined);
  const wide = skeleton.slice();
  for (const cell of cells) {
    wide[cell - 14] = 1;
    wide[cell + 14] = 1;
  }
  expect(filterStripeComponents(grid, joined, wide).lines).toEqual([]);
});

it('reconstructs a narrow run of separated paint cells without crossing a forbidden gap', () => {
  const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 14, height: 5};
  const cells = [29, 31, 34, 37, 39];
  const skeleton = Uint32Array.from({length: 70}, (_, i) => Number(cells.includes(i)));
  const corridor = new Uint32Array(70).fill(1);
  expect(traceSkeleton(skeleton, grid.width, grid.height)).toEqual([]);
  const runs = bridgeSparseStripes(grid, skeleton, corridor);
  expect(runs).toHaveLength(1);
  expect(filterStripeComponents(grid, runs, skeleton).lines).toHaveLength(1);
  corridor[35] = 0;
  expect(bridgeSparseStripes(grid, skeleton, corridor)).toEqual([]);
});

it('rechecks the fitted stripe and Douglas–Peucker shortcut against the actual raster cells', () => {
  const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 12, height: 4};
  const a: MapXY = [0.70, 0.370];
  const b: MapXY = [1.50, 0.402];
  const stripe: MapXY[] = [[0.30, 0.370], [0.50, 0.370], a, b, [1.70, 0.405], [1.90, 0.406]];
  const paint = new Uint32Array(48);
  const centroids = new Float32Array(96).fill(NaN);
  for (const [x, y] of stripe) {
    const cell = mapCell(grid, x, y);
    paint[cell] = 1;
    centroids.set([x, y], 2 * cell);
  }
  const open = new Uint32Array(48).fill(1);
  const corridor = open.slice();
  corridor[mapCell(grid, 1.30, 0.30)] = 0;
  const centre = ([x, y]: MapXY) => mapCellCentre(grid, mapCell(grid, x, y));
  expect(segmentInRasterMask(grid, corridor, centre(a), centre(b))).toBe(true);
  expect(segmentInRasterMask(grid, corridor, a, b)).toBe(false);
  expect(segmentInRasterMask(grid, corridor, b, a)).toBe(false);
  const linked = bridgeSparseStripes(grid, paint, corridor, centroids);
  expect(linked).toHaveLength(1);
  expect(filterStripeComponents(grid, linked, paint, centroids, open).lines).toHaveLength(1);
  const safe = filterStripeComponents(grid, linked, paint, centroids, corridor).lines;
  expect(safe.map(piece => piece.length)).toEqual([3, 3]);
  expect(safe.every(piece => piece.slice(1).every((point, i) => segmentInRasterMask(grid, corridor, piece[i], point)))).toBe(true);

  // The middle vertex is within 0.10 m of the shortcut, but routes around the excluded cell.
  const detour: MapXY[] = [a, [1.1, 0.425], b];
  expect(detour.slice(1).every((point, i) => segmentInRasterMask(grid, corridor, detour[i], point))).toBe(true);
  expect(restoreCorridorVertices(detour, [0, 2], grid, open)).toEqual([a, b]);
  expect(restoreCorridorVertices(detour, [0, 2], grid, corridor)).toEqual(detour);
});

it('accepts the same slanted stripe when its returns land in different grid phases', () => {
  const points: MapXY[] = Array.from({length: 40}, (_, i) => {
    const x = 0.41 + i * 0.136;
    return [x, 0.42 + 0.43 * x + (i % 2 ? 0.04 : -0.04)];
  });
  for (const origin of [[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1]] as const) {
    const grid: OnlineMapGrid = {origin, cellSize: 0.2, width: 32, height: 20};
    const size = grid.width * grid.height;
    const paint = new Uint32Array(size);
    const centroids = new Float32Array(2 * size).fill(NaN);
    const path: MapXY[] = [];
    let previous = -1;
    for (const [x, y] of points) {
      const cell = mapCell(grid, x, y);
      paint[cell]++;
      if (paint[cell] === 1) centroids.set([x, y], 2 * cell);
      else {
        centroids[2 * cell] += (x - centroids[2 * cell]) / paint[cell];
        centroids[2 * cell + 1] += (y - centroids[2 * cell + 1]) / paint[cell];
      }
      if (cell !== previous) path.push(mapCellCentre(grid, cell));
      previous = cell;
    }
    const {lines} = filterStripeComponents(grid, [path], paint, centroids);
    expect(lines, `grid origin ${origin}`).toHaveLength(1);
    // Two returns 0.136 m apart can share an end cell, moving its centroid by 0.068 m.
    expect(Math.abs(lines[0][0][0] - points[0][0])).toBeLessThan(0.07);
    expect(Math.abs(lines[0].at(-1)![0] - points.at(-1)![0])).toBeLessThan(0.07);
  }
});

it('counts shared intervals once across different tessellations and keeps a T incidence', () => {
  const paths: MapXY[][] = [
    [[0, 0], [1, 0], [2, 0]],
    [[3, 0], [2.5, 0], [0.5, 0]],
    [[1.5, 0], [1.5, 1]]
  ];
  const trimmed = trimRepeatedSegments(paths);
  expect(trimmed).toEqual([paths[0], [[3, 0], [2.5, 0], [2, 0]], paths[2]]);
  const split = splitAtJunctions(trimmed);
  expect(split).toEqual([[[0, 0], [1, 0], [1.5, 0]], [[1.5, 0], [2, 0]], trimmed[1], paths[2]]);
  expect(trimRepeatedSegments([[[0, 0], [2, 0]], [[0, 0.22], [2, 0.22]]])).toHaveLength(2);
});

it('anchors a trimmed, nearly coincident extension on the retained path', () => {
  const through: MapXY[] = [[0, 0], [2, 0]];
  const extension: MapXY[] = [[0, 0], [2, 0.01], [3, 0.01]];
  expect(splitAtJunctions(trimRepeatedSegments([through, extension]))).toEqual([through, [[2, 0], [3, 0.01]]]);
  expect(splitAtJunctions(trimRepeatedSegments([through, extension.toReversed()]))).toEqual([through, [[3, 0.01], [2, 0]]]);

  const branch: MapXY[] = [[0, 0.01], [1, 0.01], [1, 0.4]];
  expect(splitAtJunctions(trimRepeatedSegments([through, branch]))).toEqual([
    [[0, 0], [1, 0]], [[1, 0], [2, 0]], [[1, 0], [1, 0.4]]
  ]);
});

it('keeps a self-edge when tangent joining walks a stem and then revisits its loop junction', () => {
  const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 8, height: 7};
  const mask = new Uint32Array(grid.width * grid.height);
  const cells = [24, 25, 26, 27, 28, 29, 35, 37, 43, 44, 45];
  for (const cell of cells) mask[cell] = 1;
  const traces = traceSkeleton(mask, grid.width, grid.height);
  expect(traces).toHaveLength(2);
  const path = joinSkeletonPaths(traces, grid, new Uint32Array(mask.length).fill(1));
  expect(path).toHaveLength(1);
  const junction = mapCellCentre(grid, 27);
  const edges = splitAtJunctions(trimRepeatedSegments(path));
  expect(edges).toHaveLength(2);
  const loop = edges.find(edge => edge[0][0] === edge.at(-1)![0] && edge[0][1] === edge.at(-1)![1]);
  expect(loop?.[0]).toEqual(junction);
  expect(loop).toHaveLength(9);
  expect(edges.find(edge => edge !== loop)?.at(-1)).toEqual(junction);
});

it('bridges a scan-ring hole but cannot cross a supported curb barrier', () => {
  const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 5, height: 5};
  const evidence = new Uint32Array(25);
  evidence[1] = evidence[21] = 1; // East-facing, with an 0.8 m gap filled along the tangent.
  const barrier = buildCurbBarriers(grid, evidence);
  expect(Array.from(barrier).flatMap((mask, i) => mask ? [i] : [])).toEqual([1, 6, 11, 16, 21]);
  const observed = new Uint32Array(25).fill(1);
  observed[10] = 0;
  const flat = new Float32Array(25);
  const road = findRoadSurface(grid, [[0.1, 0.1]], observed, flat, flat, observed, barrier);
  expect(road[20]).toBe(1);
  expect(road[10]).toBe(0);
  expect(Array.from(road).every((seen, i) => !seen || i % 5 < 2)).toBe(true);
});

it('profiles per-return intensity and signs edge height outward from the road', () => {
  const grid: OnlineMapGrid = {origin: [-2, -2], cellSize: 0.2, width: 20, height: 20};
  const a = [-1, 0, 0] as const;
  const b = [1, 0, 0] as const;
  const profiles = new OnlineMapProfiles(grid, {
    paintedBoundaries: [{markType: 'SOLID_WHITE', path: [a, b]}], crosswalks: [], elevationVertices: [],
    drivableBoundaries: [[a, b, [1, 1, 0], [-1, 1, 0], a]]
  });
  const positions = new Float32Array(21 * 3);
  const intensities = new Uint8Array(21).fill(10);
  for (let i = 0; i < 20; i++) positions.set([0.1, 0.075, 0], 3 * i);
  positions.set([0.1, -0.075, 0.08], 60);
  intensities[20] = 20;
  const sweep = {positions, intensities, pointCount: 21, timestampNanoseconds: 0n};
  profiles.addSweep(sweep, Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0), new Uint32Array(21).fill(1));
  const {intensity, elevation} = profiles.finish(new Uint32Array(400).fill(1), new Float32Array(400));
  expect(intensity.find(row => row.offsetMetres === -0.075)?.ranges[0]).toMatchObject({returns: 20, meanRaw: 10, meanNormalised: 0});
  expect(intensity.find(row => row.offsetMetres === 0.075)?.ranges[0]).toMatchObject({returns: 1, meanRaw: 20, meanNormalised: 10});
  expect(elevation.find(row => row.offsetMetres === 0.075)?.meanRoadRelativeMetres).toBeCloseTo(0.08, 6);
});

it('reads and packs optional row-aligned laser numbers into the reflectance words', () => {
  const numbers = Uint8Array.of(63, 0, 7);
  const intensities = Uint8Array.of(30, 254, 60);
  const table = tableFromArrays({laser_number: numbers, intensity: intensities});
  const words = new Uint32Array(2);
  expect(readOnlineMapLaserNumbers(table, 3)).toEqual(numbers);
  expect(() => readOnlineMapLaserNumbers(table, 4)).toThrow('LiDAR sweep rows');
  expect(readOnlineMapLaserNumbers(tableFromArrays({intensity: intensities}), 3)).toBeUndefined();
  packOnlineMapReflectance(words, {intensities, laserNumbers: numbers}, 3);
  expect(words).toEqual(Uint32Array.of(0x00fe3f1e, 0x0000073c));
  packOnlineMapReflectance(words, {intensities}, 3);
  expect(words).toEqual(Uint32Array.of(0xfffeff1e, 0x0000ff3c));
});

it('compares both intensity residuals on the same returns with a running beam background', () => {
  const grid: OnlineMapGrid = {origin: [-2, -2], cellSize: 0.2, width: 20, height: 20};
  const profiles = new OnlineMapProfiles(grid, {
    paintedBoundaries: [{markType: 'SOLID_WHITE', path: [[-1, 0, 0], [1, 0, 0]]}],
    crosswalks: [], drivableBoundaries: [], elevationVertices: []
  });
  const samples = new Float32Array(64 * 3);
  const intensities = new Uint8Array(64);
  const lasers = new Uint8Array(64);
  for (let i = 0; i < 64; i++) {
    samples.set([0.1, i < 32 ? -0.075 : 0.075, 0], 3 * i);
    intensities[i] = i < 32 ? 90 : 10;
    lasers[i] = i < 32 ? 10 : 11;
  }
  const pose = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
  profiles.addSweep({positions: samples, intensities, pointCount: 64, timestampNanoseconds: 0n}, pose, new Uint32Array(64).fill(1), lasers);
  const {intensity} = profiles.finish(new Uint32Array(400).fill(1), new Float32Array(400));
  expect(intensity.find(row => row.offsetMetres === -0.075)?.ranges[0]).toMatchObject({
    beamCalibratedReturns: 32, meanRaw: 10, meanRangeNormalised: -80, meanNormalised: 0
  });
});
