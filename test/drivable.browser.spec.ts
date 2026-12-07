// The drivable-area stage against a CPU oracle, on synthetic polygons and a synthetic occupancy
// map. No dataset is needed.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import type {MapLine} from '../src/argoverse/hd-map';
import {GPUResources} from '../src/gpu/resources';
import {MAP, MAP_CELLS} from '../src/perception/pipeline';
import {DrivableStage} from '../src/stages/drivable';
import {createTestDevice, readWords} from './support/gpu';

type Point = [number, number];

// Two polygons in the local frame: a concave L and a rectangle that overlaps its foot, so the
// union rule and the concavity are both exercised. Vertices sit off the cell-centre lattice.
const POLYGONS: Point[][] = [
  [
    [103.13, 41.07],
    [131.71, 41.07],
    [131.71, 52.39],
    [114.57, 52.39],
    [114.57, 83.21],
    [103.13, 83.21]
  ],
  [
    [122.31, 44.61],
    [151.93, 47.83],
    [149.17, 60.29],
    [121.03, 57.77]
  ]
];

// Ego at (120, 60) in the local frame, heading 30 degrees left of local x, level.
const YAW = Math.PI / 6;
const EGO_TO_LOCAL = Float32Array.of(
  Math.cos(YAW), -Math.sin(YAW), 0, 120,
  Math.sin(YAW), Math.cos(YAW), 0, 60,
  0, 0, 1, 2
);

function isInside(polygon: Point[], x: number, y: number): boolean {
  let inside = false;
  for (let index = 0; index < polygon.length; index++) {
    const [startX, startY] = polygon[index];
    const [endX, endY] = polygon[(index + 1) % polygon.length];
    if (startY > y !== endY > y) {
      const crossing = startX + ((y - startY) / (endY - startY)) * (endX - startX);
      if (x < crossing) inside = !inside;
    }
  }
  return inside;
}

/** Distance from a point to the nearest polygon edge, to skip cells float32 could flip. */
function getEdgeDistance(x: number, y: number): number {
  let nearest = Infinity;
  for (const polygon of POLYGONS) {
    for (let index = 0; index < polygon.length; index++) {
      const [startX, startY] = polygon[index];
      const [endX, endY] = polygon[(index + 1) % polygon.length];
      const lengthSquared = (endX - startX) ** 2 + (endY - startY) ** 2;
      const along = Math.max(
        0,
        Math.min(1, ((x - startX) * (endX - startX) + (y - startY) * (endY - startY)) / lengthSquared)
      );
      nearest = Math.min(
        nearest,
        Math.hypot(x - startX - along * (endX - startX), y - startY - along * (endY - startY))
      );
    }
  }
  return nearest;
}

describe('drivable-area agreement', () => {
  let device: WebGPUDevice;
  let resources: GPUResources;

  beforeAll(async () => {
    device = await createTestDevice();
    resources = new GPUResources(device);
  });

  afterAll(() => {
    resources?.destroy();
    device?.destroy();
  });

  it('rasterises map polygons into the ego grid and scores free space against them', async () => {
    // A deterministic occupancy map: unobserved, free and occupied cells in fixed patterns.
    const logOdds = new Int32Array(MAP_CELLS);
    const validity = new Uint32Array(MAP_CELLS);
    for (let index = 0; index < MAP_CELLS; index++) {
      const column = index % MAP.width;
      const row = Math.floor(index / MAP.width);
      validity[index] = (column * 7 + row * 3) % 5 === 0 ? 0 : 1;
      logOdds[index] = (column + 2 * row) % 4 === 0 ? 2048 : -1024;
    }
    const frameTable = resources.column('test-ego-to-local', 'float32', 12, EGO_TO_LOCAL);
    const map = {
      logOdds: resources.column('test-log-odds', 'sint32', MAP_CELLS, logOdds),
      validity: resources.column('test-validity', 'uint32', MAP_CELLS, validity)
    };
    const outlines: MapLine[] = POLYGONS.map(polygon => ({
      path: [...polygon, polygon[0]].map(([x, y]): [number, number, number] => [x, y, 0]),
      color: [0, 0, 0, 0]
    }));

    const stage = new DrivableStage(device, frameTable, outlines, [{id: 'synthetic', map}]);
    try {
      stage.run();
      const drivable = await readWords(stage.drivable.buffer);
      const summary = await stage.readSummary('synthetic');

      const expected = {observed: 0, free: 0, observedDrivable: 0, freeDrivable: 0, union: 0};
      let drivableCells = 0;
      let checkedCells = 0;
      for (let index = 0; index < MAP_CELLS; index++) {
        const egoX = MAP.minimum + ((index % MAP.width) + 0.5) * MAP.cellSize;
        const egoY = MAP.minimum + (Math.floor(index / MAP.width) + 0.5) * MAP.cellSize;
        const x = Math.cos(YAW) * egoX - Math.sin(YAW) * egoY + 120;
        const y = Math.sin(YAW) * egoX + Math.cos(YAW) * egoY + 60;
        const inside = POLYGONS.some(polygon => isInside(polygon, x, y));
        // Cells within a millimetre of an edge may fall either way in float32.
        if (getEdgeDistance(x, y) > 1e-3) {
          checkedCells++;
          expect(drivable[index] !== 0, `cell ${index} at (${x.toFixed(2)}, ${y.toFixed(2)})`).toBe(inside);
        }
        const isDrivable = drivable[index] !== 0;
        if (isDrivable) drivableCells++;
        if (validity[index] === 0) continue;
        const isFree = logOdds[index] < 0;
        expected.observed++;
        if (isFree) expected.free++;
        if (isDrivable) expected.observedDrivable++;
        if (isFree && isDrivable) expected.freeDrivable++;
        if (isFree || isDrivable) expected.union++;
      }

      // The polygons cover roughly 900 square metres of the grid, at four cells per square metre.
      expect(drivableCells).toBeGreaterThan(3000);
      expect(checkedCells).toBeGreaterThan(MAP_CELLS - 50);
      expect(summary.observedCells).toBe(expected.observed);
      expect(summary.freeCells).toBe(expected.free);
      expect(summary.observedDrivableCells).toBe(expected.observedDrivable);
      expect(summary.freeDrivableCells).toBe(expected.freeDrivable);
      expect(summary.intersectionOverUnion).toBeCloseTo(expected.freeDrivable / expected.union, 5);
    } finally {
      stage.destroy();
    }
  });
});
