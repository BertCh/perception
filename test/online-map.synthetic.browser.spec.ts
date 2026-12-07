// World-fixed accumulation and extraction on a known road surface with one curb and one crossing.
// The CPU oracle works directly from the uploaded coordinates, pose and SMRF fixture mask.

import {expect, it} from 'vitest';
import {packOnlineMapReflectance, type OnlineMapReflectance} from '../src/stages/online-map-lidar';
import type {LidarSweep} from '../src/argoverse/log';
import {GPUResources, StageGraph} from '../src/gpu/resources';
import {OnlineMapStage, type OnlineMapGrid} from '../src/stages/online-map';
import {mapCell, mapCellCentre, type MapXYZ} from '../src/stages/online-map-grid';
import {scoreMaskIoU} from '../src/stages/online-map-metrics';
import {rasteriseMapPolygons, type OnlineMapReference} from '../src/stages/online-map-reference';
import {ONLINE_MAP_LINE_KIND, vectoriseOnlineMap} from '../src/stages/online-map-vectorise';
import {addOnlineMapCurbEvidence, addOnlineMapMarkings} from '../src/stages/online-map-kernels';
import {invertPose} from '../src/stages/odometry-trajectory';
import {collectGPUErrors, createTestDevice, readWords} from './support/gpu';

const GRID: OnlineMapGrid = {origin: [-4.8, -4.4], cellSize: 0.2, width: 48, height: 44};
const CELLS = GRID.width * GRID.height;
const RANGE = 6.15;
const CELL = GRID.cellSize;
const CURB_ROW = 34;
const LANE_ROW = 27;
const CURB_LOW_Y = mapCellCentre(GRID, CURB_ROW * GRID.width)[1];
const LANE_Y = mapCellCentre(GRID, LANE_ROW * GRID.width)[1];
const GRADE_X = 0.025;
const GRADE_Y = 0.015;
const ROAD_SLOPE = Math.atan(Math.hypot(GRADE_X, GRADE_Y)) * 180 / Math.PI;

function worldZ(x: number, y: number, uphill: boolean): number {
  // The 0.2 mm offset keeps these cells away from fixed-point rounding ties.
  return -0.7498 + GRADE_X * x + GRADE_Y * y + Number(uphill) * 0.15;
}

function pose(angle: number, x: number, y: number, z: number): Float64Array {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return Float64Array.of(c, -s, 0, x, s, c, 0, y, 0, 0, 1, z);
}

function transform(p: ArrayLike<number>, x: number, y: number, z: number): MapXYZ {
  return [
    p[0] * x + p[1] * y + p[2] * z + p[3],
    p[4] * x + p[5] * y + p[6] * z + p[7],
    p[8] * x + p[9] * y + p[10] * z + p[11]
  ];
}

function onLane(row: number, column: number): boolean {
  // A 0.15 m stripe lies within this row's 0.2 m cell; the fixture samples its centre.
  return row === LANE_ROW && column >= 5 && column <= 40;
}

function onStripe(row: number, column: number): boolean {
  return (row === 8 || row === 11 || row === 14) && column >= 8 && column <= 30;
}

function makeSweep(egoToLocal: Float64Array, frame: number) {
  const localToEgo = invertPose(egoToLocal);
  const points: number[] = [];
  const intensities: number[] = [];
  const ground: number[] = [];
  function add(point: MapXYZ, intensity: number, groundFlag: number) {
    points.push(...transform(localToEgo, ...point));
    intensities.push(intensity);
    ground.push(groundFlag);
  }
  for (let cell = 0; cell < CELLS; cell++) {
    const row = Math.floor(cell / GRID.width);
    const column = cell % GRID.width;
    // One interior cell seen only once and a 2-by-2 hole never admitted as ground.
    if (row === 21 && column === 14 && frame !== 0) continue;
    const hole = (row === 23 || row === 24) && (column === 12 || column === 13);
    const [x, y] = mapCellCentre(GRID, cell);
    const z = worldZ(x, y, row > CURB_ROW);
    const ego = transform(localToEgo, x, y, z);
    const background = 12 + 2 * frame + (Math.hypot(ego[0], ego[1]) < 5 ? 24 : 0) + column % 3 - 1;
    const outsideRoad = row === 38 && column >= 8 && column <= 30;
    add([x, y, z], background + (onLane(row, column) || onStripe(row, column) || outsideRoad ? 45 : 0), Number(!hole));
  }
  add([0.1, 0.1, 7], 250, 0); // A bright, non-ground return above an otherwise valid cell.
  add([0, 7, -0.5], 180, 1); // Outside the grid and range.
  add([NaN, 0, -0.5], 180, 1);
  const sweep: LidarSweep = {
    timestampNanoseconds: BigInt(frame) * 100_000_000n,
    pointCount: ground.length,
    positions: Float32Array.from(points),
    intensities: Uint8Array.from(intensities)
  };
  return {sweep, ground: Uint32Array.from(ground), egoToLocal};
}

type SweepFixture = ReturnType<typeof makeSweep>;

function cpuAccumulation(frames: SweepFixture[]) {
  const groundCount = new Uint32Array(CELLS);
  const heightMillimetres = new Float64Array(CELLS);
  const lidarCount = new Uint32Array(CELLS);
  const brightVotes = new Uint32Array(CELLS);
  const contrastSum = new Float64Array(CELLS);
  for (const {sweep, ground, egoToLocal} of frames) {
    const pose = Float32Array.from(egoToLocal);
    const rings: number[][] = [[], []];
    for (let i = 0; i < sweep.pointCount; i++) {
      const [x, y, z] = sweep.positions.subarray(3 * i, 3 * i + 3);
      const distance = Math.hypot(x, y);
      if (!ground[i] || !Number.isFinite(x + y + z) || distance > RANGE) continue;
      rings[Number(distance >= 5)].push(sweep.intensities[i]);
    }
    const background = rings.map((values, ring) => {
      const support = values.length >= 16 ? values : rings[1 - ring];
      if (support.length < 16) return undefined;
      const median = [...support].sort((a, b) => a - b)[Math.floor(support.length / 2)];
      return 4 * Math.floor(median / 4) + 2;
    });
    for (let i = 0; i < sweep.pointCount; i++) {
      const x = sweep.positions[3 * i];
      const y = sweep.positions[3 * i + 1];
      const z = sweep.positions[3 * i + 2];
      if (!ground[i] || !Number.isFinite(x + y + z) || Math.hypot(x, y) > RANGE) continue;
      const [worldX, worldY, worldHeight] = transform(pose, x, y, z);
      const cell = mapCell(GRID, worldX, worldY);
      if (cell < 0) continue;
      groundCount[cell]++;
      heightMillimetres[cell] += Math.sign(worldHeight) * Math.floor(Math.abs(worldHeight) * 1000 + 0.5);
      const median = background[Number(Math.hypot(x, y) >= 5)];
      if (median !== undefined) {
        const contrast = sweep.intensities[i] - median;
        lidarCount[cell]++;
        contrastSum[cell] += contrast;
        brightVotes[cell] += Number(contrast >= Math.max(5, Math.ceil(0.35 * median)));
      }
    }
  }
  return {groundCount, heightMillimetres, lidarCount, brightVotes, contrastSum};
}

const CROSSWALK: MapXYZ[] = [[-3.2, -2.8, 0], [1.4, -2.8, 0], [1.4, -1.4, 0], [-3.2, -1.4, 0]];
const lanePath: MapXYZ[] = [[-3.7, LANE_Y, worldZ(-3.7, LANE_Y, false)], [3.3, LANE_Y, worldZ(3.3, LANE_Y, false)]];
const reference: OnlineMapReference = {
  paintedBoundaries: [{markType: 'SOLID_WHITE', path: lanePath}], crosswalks: [CROSSWALK],
  drivableBoundaries: [[[-4, CURB_LOW_Y + 0.1, 0], [4, CURB_LOW_Y + 0.1, 0]]],
  elevationVertices: lanePath
};

function reflectanceFixture(resources: GPUResources, capacity: number) {
  const words = new Uint32Array(Math.ceil(capacity / 2));
  const column = resources.column('test-online-map-reflectance', 'uint32', words.length);
  return {
    column,
    write(sweep: OnlineMapReflectance) {
      const count = Math.min(capacity, sweep.intensities.length);
      packOnlineMapReflectance(words, sweep, count);
      if (count) column.buffer.write(words.subarray(0, Math.ceil(count / 2)));
      return sweep;
    }
  };
}

it('accumulates three rotated sweeps exactly and reconstructs the road, curb and paint', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const frames = [pose(0, -0.26, 0.13, 0.25), pose(Math.PI / 2, 0.37, -0.16, -0.15), pose(-0.37, -0.09, 0.42, 0.19)].map(makeSweep);
      const points = resources.column('test-online-map-points', 'float32x3', CELLS + 8);
      const pointCount = resources.column('test-online-map-point-count', 'uint32', 1);
      const groundMask = resources.column('test-online-map-smrf', 'uint32', CELLS + 8);
      const reflectance = reflectanceFixture(resources, points.length);
      const stage = new OnlineMapStage(device, {points, pointCount, groundMask, lidarReflectance: reflectance.column}, GRID, {maximumRange: RANGE, reference});
      function writeFrame({sweep, ground, egoToLocal}: SweepFixture) {
        points.buffer.write(sweep.positions);
        pointCount.buffer.write(Uint32Array.of(sweep.pointCount));
        groundMask.buffer.write(ground);
        stage.run(reflectance.write(sweep), egoToLocal);
      }

      try {
        frames.forEach(writeFrame);
        const expected = cpuAccumulation(frames);
        expect(await stage.readAccumulation()).toEqual(expected);
        await stage.extract();
        const map = await stage.readMap();
        const summary = await stage.readSummary();
        expect(map.sweepCount).toBe(3);
        expect(map.convergence).toEqual({curbThinning: true, markingThinning: true, simplification: true});
        const lane = new Uint32Array(CELLS);
        const curb = new Uint32Array(CELLS);
        const paint = new Uint32Array(CELLS);
        let maximumElevationError = 0;
        let maximumSlopeError = 0;
        let planeSamples = 0;
        expect(map.observed).toEqual(Uint32Array.from(expected.groundCount, count => Number(count >= 3)));
        expect(map.elevation[21 * GRID.width + 14]).toBeNaN();
        expect(map.slopeValidity[24 * GRID.width + 11]).toBe(0);
        expect(map.paintEvidence[38 * GRID.width + 20]).toBe(1);
        expect(map.roadSurface[38 * GRID.width + 20]).toBe(0);
        expect(map.paintMask[38 * GRID.width + 20]).toBe(0);
        for (let cell = 0; cell < CELLS; cell++) {
          if (!map.observed[cell]) continue;
          const column = cell % GRID.width;
          const row = Math.floor(cell / GRID.width);
          const [x, y] = mapCellCentre(GRID, cell);
          lane[cell] = Number(onLane(row, column));
          curb[cell] = Number(row === CURB_ROW && map.observed[cell + GRID.width] !== 0);
          paint[cell] = Number(onLane(row, column) || onStripe(row, column));
          maximumElevationError = Math.max(maximumElevationError, Math.abs(map.elevation[cell] - worldZ(x, y, row > CURB_ROW)));
          if (map.slopeValidity[cell] && Math.abs(row - (CURB_ROW + 0.5)) > 1) {
            planeSamples++;
            maximumSlopeError = Math.max(maximumSlopeError, Math.abs(map.slope[cell] - ROAD_SLOPE));
          }
        }
        expect(maximumElevationError).toBeLessThan(0.00051);
        expect(planeSamples).toBeGreaterThan(1500);
        expect(maximumSlopeError).toBeLessThan(0.16);
        expect(scoreMaskIoU(map.curbMask, curb, map.observed).iou).toBeGreaterThan(0.8);
        expect(scoreMaskIoU(map.paintMask, paint, map.observed).iou).toBeGreaterThan(0.95);
        expect(scoreMaskIoU(map.markingMask, lane, map.observed).iou).toBeGreaterThan(0.8);
        const cpuCrosswalk = scoreMaskIoU(map.crosswalkMask, rasteriseMapPolygons(GRID, [CROSSWALK]), map.observed);
        expect(cpuCrosswalk.iou).toBeGreaterThan(0.65);
        expect(map.crosswalkIoU).toBeCloseTo(cpuCrosswalk.iou, 6);
        expect(summary.agreement?.markings.chamfer).toBeLessThan(0.08);
        expect(summary.agreement?.curbs.medianCurbToBoundary).toBeLessThan(0.15);

        for (const [kind, y] of [[ONLINE_MAP_LINE_KIND.marking, LANE_Y], [ONLINE_MAP_LINE_KIND.curb, CURB_LOW_Y]] as const) {
          const lines = map.lines.filter(line => line.kind === kind && line.path.some(point => Math.abs(point[1] - y) < CELL / 2));
          const longest = Math.max(...lines.map(({path}) => Math.abs(path.at(-1)![0] - path[0][0])));
          expect(longest).toBeGreaterThan(5);
          expect(lines.some(({path}) => path.length === 2 && path.every(point => Math.abs(point[1] - y) < CELL / 2))).toBe(true);
        }
        expect(stage.polylines?.edgeCount).toBe(map.lines.length);
        stage.reset();
        expect(stage.polylines).toBeNull();
        expect((await stage.readAccumulation()).groundCount.every(count => count === 0)).toBe(true);
        [...frames].reverse().forEach(writeFrame);
        expect(await stage.readAccumulation()).toEqual(expected);
      } finally {
        stage.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('bins literal points under a rolled pose with mixed-sign heights and two low-word carries', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const points = resources.column('literal-points', 'float32x3', 5, Float32Array.of(
        0.125, -0.25, 0.0625, 0.125, 0, 0.0625, 0.125, 0.375, 0.0625,
        0.125, 0.4375, 0.0625, 0.375, 0.625, 0.5625
      ));
      const pointCount = resources.column('literal-point-count', 'uint32', 1, Uint32Array.of(5));
      const groundMask = resources.column('literal-ground', 'uint32', 5, new Uint32Array(5).fill(1));
      const reflectance = reflectanceFixture(resources, points.length);
      const stage = new OnlineMapStage(device, {points, pointCount, groundMask, lidarReflectance: reflectance.column}, {
        origin: [-1, -1], cellSize: 0.5, width: 4, height: 3
      });
      try {
        // Roll by +90° about ego x, then translate. Four points land at (0.375, 0.1875),
        // index 10. Heights are -375, -125, +250 and +313 mm. The other point is index 7, 500 mm.
        stage.run(reflectance.write({intensities: Uint8Array.of(80, 0, 90, 15, 4)}),
          Float32Array.of(1, 0, 0, 0.25, 0, 0, -1, 0.25, 0, 1, 0, -0.125));
        const actual = await stage.readAccumulation();
        expect(Array.from(actual.groundCount)).toEqual([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 4, 0]);
        expect(Array.from(actual.heightMillimetres)).toEqual([0, 0, 0, 0, 0, 0, 0, 500, 0, 0, 63, 0]);
        expect(actual.lidarCount.every(value => value === 0)).toBe(true); // Sparse histogram has no support.
      } finally {
        stage.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('checks zebra geometry, a sampling hole and a rounded oblique curb', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  const grid: OnlineMapGrid = {origin: [-6.4, -4.8], cellSize: 0.2, width: 64, height: 48};
  const count = grid.width * grid.height;
  try {
    const errors = await collectGPUErrors(device, async () => {
      const points = resources.column('zebra-points', 'float32x3', count);
      const pointCount = resources.column('zebra-point-count', 'uint32', 1, Uint32Array.of(count));
      const groundMask = resources.column('zebra-ground', 'uint32', count);
      const reflectance = reflectanceFixture(resources, points.length);
      const stage = new OnlineMapStage(device, {points, pointCount, groundMask, lidarReflectance: reflectance.column}, grid);
      function draw(mode: 'negative' | 'zebra' | 'wideZebra' | 'curb') {
        const zebra = mode === 'zebra' || mode === 'wideZebra';
        const wide = mode === 'wideZebra';
        const pitch = wide ? 0.92 : 0.8;
        const halfWidth = wide ? 0.26 : 0.16;
        const angle = Math.PI / 6;
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        const positions = new Float32Array(3 * count);
        const intensity = new Uint8Array(count);
        const flags = new Uint32Array(count);
        for (let cell = 0; cell < count; cell++) {
          const [x, y] = mapCellCentre(grid, cell);
          const along = c * x + s * y;
          const across = -s * x + c * y;
          const rise = mode === 'curb' ? 0.15 * Math.min(1, Math.max(0, ((x + y) / Math.SQRT2 - 0.8) / 0.42)) : 0;
          positions.set([x, y, -0.4 + rise], cell * 3);
          flags[cell] = Number(!zebra || !(Math.abs(along - 0.2) < 0.22 && across > 0.15 && across < 1.05));
          const stripe = Math.abs(along) < 1.9 && [-pitch, 0, pitch].some(offset => Math.abs(across - offset) < halfWidth);
          const lanes = Math.abs(x) < 3.8 && (Math.abs(y - 0.5) < 0.14 || Math.abs(y + 0.5) < 0.14);
          const patches = [[-2.5, 0], [-0.7, 0.05], [1.3, -0.04], [2.9, 0.1], [0.4, 1.8]];
          const speckle = patches.some(([px, py]) => Math.hypot(x - px, y - py) < 0.23);
          intensity[cell] = (Math.hypot(x, y) < 5 ? 30 : 12) + Number(zebra ? stripe : mode === 'negative' && (lanes || speckle)) * 56;
        }
        points.buffer.write(positions);
        groundMask.buffer.write(flags);
        for (let i = 0; i < 3; i++) stage.run(reflectance.write({intensities: intensity}), pose(0, 0, 0, 0));
        return [
          [-1.9, -pitch - halfWidth], [1.9, -pitch - halfWidth],
          [1.9, pitch + halfWidth], [-1.9, pitch + halfWidth]
        ].map(([along, across]): MapXYZ => [c * along - s * across, s * along + c * across, -0.4]);
      }
      try {
        draw('negative');
        await stage.extract();
        const negative = await stage.readMap();
        expect(negative.markingMask.reduce((sum, value) => sum + value, 0)).toBeGreaterThan(40);
        expect(negative.crosswalkMask.some(Boolean)).toBe(false);
        stage.reset();
        const polygon = draw('zebra');
        await stage.extract();
        const positive = await stage.readMap();
        const reference = rasteriseMapPolygons(grid, [polygon]);
        expect(reference.some((inside, i) => inside !== 0 && positive.observed[i] === 0)).toBe(true);
        expect(scoreMaskIoU(positive.crosswalkMask, reference, positive.observed).iou).toBeGreaterThan(0.5);
        stage.reset();
        const widePolygon = draw('wideZebra');
        await stage.extract();
        const wide = await stage.readMap();
        const wideReference = rasteriseMapPolygons(grid, [widePolygon]);
        expect(scoreMaskIoU(wide.crosswalkMask, wideReference, wide.observed).iou).toBeGreaterThan(0.5);
        stage.reset();
        draw('curb');
        await stage.extract();
        const raised = await stage.readMap();
        let matched = 0;
        let total = 0;
        for (let i = 0; i < count; i++) {
          if (!raised.curbMask[i]) continue;
          const [x, y] = mapCellCentre(grid, i);
          total++;
          matched += Number(Math.abs((x + y) / Math.SQRT2 - 0.8) <= 0.28);
        }
        expect(matched).toBeGreaterThan(20);
        expect(matched / total).toBeGreaterThan(0.9);
      } finally {
        stage.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('finds paint through alternating laser gains and clears the beam calibration on reset', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  const grid: OnlineMapGrid = {origin: [-5.2, -3.6], cellSize: 0.2, width: 52, height: 36};
  const count = grid.width * grid.height;
  const truth = new Uint32Array(count);
  const laserNumbers = new Uint8Array(count);
  const positions = new Float32Array(3 * count);
  for (let cell = 0; cell < count; cell++) {
    const row = Math.floor(cell / grid.width);
    const [x, y] = mapCellCentre(grid, cell);
    positions.set([x, y, -0.4], 3 * cell);
    laserNumbers[cell] = row % 4 < 2 ? 7 : 42;
    truth[cell] = Number(cell % grid.width === 26 && row >= 6 && row <= 29);
  }
  try {
    const errors = await collectGPUErrors(device, async () => {
      const points = resources.column('beam-points', 'float32x3', count, positions);
      const pointCount = resources.column('beam-point-count', 'uint32', 1, Uint32Array.of(count));
      const groundMask = resources.column('beam-ground', 'uint32', count, new Uint32Array(count).fill(1));
      const reflectance = reflectanceFixture(resources, points.length);
      const stage = new OnlineMapStage(device, {points, pointCount, groundMask, lidarReflectance: reflectance.column}, grid);
      function replay(gains: readonly [number, number], withMetadata: boolean) {
        const intensities = Uint8Array.from(laserNumbers, (laser, cell) => gains[laser === 7 ? 0 : 1] + 48 * truth[cell]);
        for (let i = 0; i < 3; i++) {
          stage.run(reflectance.write({intensities, laserNumbers: withMetadata ? laserNumbers : undefined}), pose(0, 0, 0, 0));
        }
      }
      try {
        replay([10, 90], false);
        const rangeOnly = await stage.readAccumulation();
        expect(rangeOnly.brightVotes.some((votes, cell) => Number(votes >= 2) !== truth[cell])).toBe(true);
        stage.reset();
        for (const gains of [[10, 90], [94, 18]] as const) {
          replay(gains, true);
          const calibrated = await stage.readAccumulation();
          expect(calibrated.brightVotes).toEqual(Uint32Array.from(truth, value => value * 3));
          await stage.extract();
          const map = await stage.readMap();
          expect(scoreMaskIoU(map.markingMask, truth, map.observed).iou).toBeGreaterThan(0.85);
          expect(map.crosswalkMask.some(Boolean)).toBe(false);
          stage.reset();
        }
      } finally {
        stage.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('requires two distinct lower-flank taps at a diagonal curb', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const side = 15;
      const size = side * side;
      const grid = {origin: [0, 0] as const, cellSize: 0.2, width: side, height: side};
      const mask = new Uint32Array(size).fill(1);
      const z = Float32Array.from(mask, (_, i) => i % side + Math.floor(i / side) > 14 ? 0.15 : 0);
      const observed = resources.column('diagonal-curb-observed', 'uint32', size, mask);
      const elevation = resources.column('diagonal-curb-height', 'float32', size, z);
      const robust = resources.column('diagonal-curb-robust-height', 'float32', size, z);
      const normals = resources.column('diagonal-curb-normals', 'uint32', size);
      const graph = new StageGraph(device, {id: 'diagonal-distinct-curb-taps'});
      addOnlineMapCurbEvidence(graph, grid, observed, elevation, robust, normals);
      const compiled = resources.compile(graph);
      const foot = 7 * side + 7;
      const northEast = 1 << 1;
      resources.submit(compiled, 'all-diagonal-flank-cells');
      expect((await readWords(normals.buffer))[foot] & northEast).toBe(northEast);
      // 0.2 and 0.4 m both round to (6,6); (5,5) is the second distinct lower tap.
      mask[5 * side + 5] = 0;
      observed.buffer.write(mask);
      resources.submit(compiled, 'one-diagonal-flank-cell');
      expect((await readWords(normals.buffer))[foot] & northEast).toBe(0);
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('requires a supported dark road gap between zebra runs', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const width = 32;
      const height = 24;
      const size = width * height;
      const grid = {origin: [0, 0] as const, cellSize: 0.2, width, height};
      const stripe = (x: number) => x === 9 || x === 13 || x === 17;
      const bars = Uint32Array.from({length: size}, (_, i) => Number(stripe(i % width)));
      const all = new Uint32Array(size).fill(1);
      const observed = resources.column('zebra-gap-observed', 'uint32', size, all);
      const road = resources.column('zebra-gap-road', 'uint32', size, all);
      const candidate = resources.column('zebra-gap-candidates', 'uint32', size, bars);
      const fullContrast = Float32Array.from(bars, value => value * 30);
      const contrast = resources.column('zebra-gap-reflectance', 'float32', size, fullContrast);
      const paint = resources.column('zebra-gap-paint', 'uint32', size);
      const core = resources.column('zebra-gap-core', 'uint32', size);
      const mask = resources.column('zebra-gap-mask', 'uint32', size);
      const markings = resources.column('zebra-gap-markings', 'uint32', size);
      const graph = new StageGraph(device, {id: 'zebra-dark-gap-fixture'});
      addOnlineMapMarkings(graph, grid, observed, road, road, candidate, candidate, contrast, paint, core, mask, markings);
      const compiled = resources.compile(graph);
      resources.submit(compiled, 'zebra-supported-gaps');
      expect((await readWords(mask.buffer)).reduce((sum, value) => sum + value, 0)).toBeGreaterThan(100);
      const gap = (x: number) => x > 9 && x < 17 && !stripe(x);
      road.buffer.write(Uint32Array.from(all, (_, i) => Number(!gap(i % width))));
      resources.submit(compiled, 'zebra-off-road-gaps');
      expect((await readWords(mask.buffer)).some(Boolean)).toBe(false);
      road.buffer.write(all);
      contrast.buffer.write(Float32Array.from(fullContrast, (value, i) => gap(i % width) ? NaN : value));
      resources.submit(compiled, 'zebra-unsupported-gaps');
      expect((await readWords(mask.buffer)).some(Boolean)).toBe(false);
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('switches a weak beam from fallback to its own median on the second sweep', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const size = 56;
      const grid = {origin: [-2, -2] as const, cellSize: 0.2, width: 30, height: 22};
      const positions = Float32Array.from({length: size * 3}, (_, i) => i % 3 === 0 ? (i === 0 ? 0.1 : 1.1) : i % 3 === 1 ? 0.1 : -0.4);
      const intensities = Uint8Array.from({length: size}, (_, i) => i === 0 ? 58 : i < 16 ? 10 : 90);
      const laserNumbers = Uint8Array.from({length: size}, (_, i) => i < 16 ? 7 : 42);
      const points = resources.column('threshold-beam-points', 'float32x3', size, positions);
      const pointCount = resources.column('threshold-beam-count', 'uint32', 1, Uint32Array.of(size));
      const groundMask = resources.column('threshold-beam-ground', 'uint32', size, new Uint32Array(size).fill(1));
      const reflectance = reflectanceFixture(resources, points.length);
      const stage = new OnlineMapStage(device, {points, pointCount, groundMask, lidarReflectance: reflectance.column}, grid);
      try {
        const sweep = reflectance.write({intensities, laserNumbers});
        const sensor = pose(0, 0, 0, 0);
        const cell = mapCell(grid, 0.1, 0.1);
        // Each sweep supplies 16 samples from laser 7 and 40 from laser 42. The probe
        // is below the pooled median (90) but bright relative to laser 7's median (10).
        stage.run(sweep, sensor);
        expect((await stage.readAccumulation()).brightVotes[cell]).toBe(0);
        stage.run(sweep, sensor);
        const after = await stage.readAccumulation();
        expect(after.brightVotes[cell]).toBe(1);
        expect(after.contrastSum[cell]).toBe((58 - 90) + (58 - 10));
        stage.reset();
        stage.run(sweep, sensor);
        expect((await stage.readAccumulation()).brightVotes[cell]).toBe(0);
      } finally {
        stage.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('publishes repeating paint fragments once and keeps a shared curb node at a T', async () => {
  const device = await createTestDevice();
  try {
    const errors = await collectGPUErrors(device, async () => {
      const grid: OnlineMapGrid = {origin: [0, 0], cellSize: 0.2, width: 74, height: 26};
      const size = grid.width * grid.height;
      const paint = new Uint32Array(size);
      const curb = new Uint32Array(size);
      const corridor = new Uint32Array(size).fill(1);
      for (let x = 3; x <= 69; x++) if ((x - 3) % 4 !== 3) paint[3 * grid.width + x] = 1;
      for (let x = 15; x <= 39; x++) curb[13 * grid.width + x] = 1;
      for (let y = 14; y <= 20; y++) curb[y * grid.width + 27] = 1;
      const network = await vectoriseOnlineMap(device, grid, paint, curb, corridor, corridor, paint);
      try {
        expect(network.converged).toBe(true);
        const {marking, curb: curbKind} = ONLINE_MAP_LINE_KIND;
        const published = network.lines.filter(line => line.kind === marking);
        const length = published.reduce((sum, {path}) => sum + path.slice(1)
          .reduce((lineSum, [x, y], i) => lineSum + Math.hypot(x - path[i][0], y - path[i][1]), 0), 0);
        const unionLength = (69 - 3) * grid.cellSize;
        expect(length).toBeGreaterThan(unionLength - 0.025);
        expect(length).toBeLessThanOrEqual(unionLength + 0.025);
        const curbLines = network.lines.filter(line => line.kind === curbKind);
        expect(curbLines).toHaveLength(3);
        const degree = new Map<number, number>();
        for (const {nodes} of curbLines) for (const node of nodes) degree.set(node, (degree.get(node) ?? 0) + 1);
        expect([...degree.values()].sort()).toEqual([1, 1, 1, 3]);
      } finally {
        network.resources.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    device.destroy();
  }
});
