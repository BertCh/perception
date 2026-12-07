// The occupied-objects stage against a CPU oracle, on a synthetic occupancy map and synthetic
// boxes. No dataset is needed.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import type {ObjectAnnotation} from '../src/argoverse/log';
import {GPUResources} from '../src/gpu/resources';
import {MAP, MAP_CELLS} from '../src/perception/pipeline';
import {MINIMUM_INTERIOR_POINTS, OccupiedObjectsStage} from '../src/stages/occupied-objects';
import {createTestDevice} from './support/gpu';

type Box = {x: number; y: number; yaw: number; length: number; width: number; points: number};

const BOXES: Box[] = [
  // A car ahead with an occupied cell on it.
  {x: 12.3, y: -1.7, yaw: 0.4, length: 4.6, width: 1.9, points: 240},
  // A car with no occupied cell anywhere near it: eligible, not found.
  {x: -20.1, y: 15.4, yaw: -1.1, length: 4.4, width: 1.8, points: 90},
  // A pedestrian too sparse to count, though a cell on it is occupied.
  {x: 5.2, y: 9.6, yaw: 2.2, length: 0.6, width: 0.6, points: MINIMUM_INTERIOR_POINTS - 1},
  // A truck outside the grid.
  {x: 70.0, y: 3.0, yaw: 0.0, length: 9.0, width: 2.6, points: 400},
  // A car overlapping the first one's corner, so one cell can hit two boxes.
  {x: 15.9, y: -0.2, yaw: 1.3, length: 4.2, width: 1.8, points: 55}
];

function toAnnotation(box: Box, index: number): ObjectAnnotation {
  const cosine = Math.cos(box.yaw);
  const sine = Math.sin(box.yaw);
  return {
    trackId: `track-${index}`,
    category: 'REGULAR_VEHICLE',
    size: [box.length, box.width, 1.6],
    boxToEgo: Float64Array.of(cosine, -sine, 0, box.x, sine, cosine, 0, box.y, 0, 0, 1, 0.4),
    interiorPointCount: box.points
  };
}

function getCellCentre(index: number): [number, number] {
  return [
    MAP.minimum + ((index % MAP.width) + 0.5) * MAP.cellSize,
    MAP.minimum + (Math.floor(index / MAP.width) + 0.5) * MAP.cellSize
  ];
}

function getCellIndex(x: number, y: number): number {
  const column = Math.floor((x - MAP.minimum) / MAP.cellSize);
  const row = Math.floor((y - MAP.minimum) / MAP.cellSize);
  return row * MAP.width + column;
}

/** Signed slack of a cell centre inside a box footprint grown by half a cell diagonal. */
function getFootprintSlack(box: Box, x: number, y: number): number {
  const margin = (MAP.cellSize * Math.SQRT2) / 2;
  const along = Math.abs((x - box.x) * Math.cos(box.yaw) + (y - box.y) * Math.sin(box.yaw));
  const across = Math.abs(Math.cos(box.yaw) * (y - box.y) - Math.sin(box.yaw) * (x - box.x));
  return Math.min(box.length / 2 + margin - along, box.width / 2 + margin - across);
}

describe('occupied cells against annotated boxes', () => {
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

  it('counts which annotated objects the map marks occupied', async () => {
    const logOdds = new Int32Array(MAP_CELLS).fill(-1024);
    const validity = new Uint32Array(MAP_CELLS).fill(1);
    const drivable = new Uint32Array(MAP_CELLS);
    for (let index = 0; index < MAP_CELLS; index++) {
      const [x, y] = getCellCentre(index);
      // A road along ego x, eight metres wide.
      drivable[index] = Math.abs(y) < 4 ? 1 : 0;
      // Scattered clutter, deterministic, and a band of cells the sensors did not cover.
      if ((index * 2654435761) % 97 === 0) logOdds[index] = 1024;
      if (x < -40) validity[index] = 0;
    }
    // Occupied cells on the first, third and fifth boxes; the second box's neighbourhood is
    // cleared so that the scattered clutter cannot find it.
    for (const box of [BOXES[0], BOXES[2], BOXES[4]]) logOdds[getCellIndex(box.x, box.y)] = 2048;
    for (let index = 0; index < MAP_CELLS; index++) {
      const [x, y] = getCellCentre(index);
      if (getFootprintSlack(BOXES[1], x, y) > -1) logOdds[index] = -1024;
    }

    const stage = new OccupiedObjectsStage(
      device,
      resources.column('test-drivable', 'uint32', MAP_CELLS, drivable),
      [
        {
          id: 'synthetic',
          map: {
            logOdds: resources.column('test-log-odds', 'sint32', MAP_CELLS, logOdds),
            validity: resources.column('test-validity', 'uint32', MAP_CELLS, validity)
          }
        }
      ]
    );
    try {
      stage.setAnnotations(BOXES.map(toAnnotation));
      stage.run();
      const summary = await stage.readSummary('synthetic');

      const expected = {occupied: 0, inBoxes: 0, road: 0, roadInBoxes: 0};
      const hits = BOXES.map(() => 0);
      for (let index = 0; index < MAP_CELLS; index++) {
        if (validity[index] === 0 || logOdds[index] <= 0) continue;
        const [x, y] = getCellCentre(index);
        let inBox = false;
        BOXES.forEach((box, boxIndex) => {
          const slack = getFootprintSlack(box, x, y);
          // No occupied cell may sit within float32 reach of a footprint edge, or the oracle
          // and the kernel could disagree about it.
          expect(Math.abs(slack), `cell ${index} against box ${boxIndex}`).toBeGreaterThan(1e-4);
          if (slack > 0) {
            hits[boxIndex]++;
            inBox = true;
          }
        });
        expected.occupied++;
        if (inBox) expected.inBoxes++;
        if (drivable[index] !== 0) expected.road++;
        if (drivable[index] !== 0 && inBox) expected.roadInBoxes++;
      }

      // The scenario itself: three boxes in the grid with enough returns, two of them hit.
      expect(hits[0]).toBeGreaterThan(0);
      expect(hits[1]).toBe(0);
      expect(hits[2]).toBeGreaterThan(0);
      expect(hits[4]).toBeGreaterThan(0);
      expect(summary.eligibleObjects).toBe(3);
      expect(summary.foundObjects).toBe(2);

      expect(expected.occupied).toBeGreaterThan(200);
      expect(expected.inBoxes).toBeGreaterThanOrEqual(3);
      expect(summary.occupiedCells).toBe(expected.occupied);
      expect(summary.occupiedCellsInBoxes).toBe(expected.inBoxes);
      expect(summary.occupiedRoadCells).toBe(expected.road);
      expect(summary.occupiedRoadCellsInBoxes).toBe(expected.roadInBoxes);
    } finally {
      stage.destroy();
    }
  });
});
