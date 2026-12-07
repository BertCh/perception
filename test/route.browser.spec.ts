// The route stage against a CPU Dijkstra oracle on a synthetic occupancy map. No dataset needed.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {GPUResources} from '../src/gpu/resources';
import {MAP, MAP_CELLS} from '../src/perception/pipeline';
import {RouteStage, getMapCell, getMapCellCentre, scoreRoute} from '../src/stages/route';
import {createTestDevice, readFloats} from './support/gpu';

/** Least cost from a source cell: 8-connected, each step is its length times the mean friction. */
function solveOnCPU(friction: Float32Array, source: number): Float64Array {
  const costs = new Float64Array(MAP_CELLS).fill(Infinity);
  const settled = new Uint8Array(MAP_CELLS);
  // A binary heap of [cost, cell] pairs.
  const heap: [number, number][] = [[0, source]];
  costs[source] = 0;
  const pop = () => {
    const top = heap[0];
    const last = heap.pop()!;
    if (heap.length > 0) {
      heap[0] = last;
      let index = 0;
      for (;;) {
        let smallest = index;
        for (const child of [2 * index + 1, 2 * index + 2]) {
          if (child < heap.length && heap[child][0] < heap[smallest][0]) smallest = child;
        }
        if (smallest === index) break;
        [heap[index], heap[smallest]] = [heap[smallest], heap[index]];
        index = smallest;
      }
    }
    return top;
  };
  const push = (entry: [number, number]) => {
    heap.push(entry);
    let index = heap.length - 1;
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (heap[parent][0] <= heap[index][0]) break;
      [heap[index], heap[parent]] = [heap[parent], heap[index]];
      index = parent;
    }
  };
  while (heap.length > 0) {
    const [cost, cell] = pop();
    if (settled[cell]) continue;
    settled[cell] = 1;
    const column = cell % MAP.width;
    const row = Math.floor(cell / MAP.width);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const [otherColumn, otherRow] = [column + dx, row + dy];
        if (otherColumn < 0 || otherRow < 0 || otherColumn >= MAP.width || otherRow >= MAP.height) continue;
        const other = otherRow * MAP.width + otherColumn;
        if (!Number.isFinite(friction[other]) || friction[other] < 0) continue;
        const step = Math.hypot(dx, dy) * MAP.cellSize * ((friction[cell] + friction[other]) / 2);
        if (cost + step < costs[other]) {
          costs[other] = cost + step;
          push([cost + step, other]);
        }
      }
    }
  }
  return costs;
}

describe('route through observed free space', () => {
  let device: WebGPUDevice;
  let resources: GPUResources;
  let stage: RouteStage;
  let friction: Float32Array;

  // A wall across the car's path at x = 12 m with one gap to its left, at y in [9, 12). Ground
  // right of y = -30 was never observed, and a closed box sits behind the car.
  const logOdds = new Int32Array(MAP_CELLS).fill(-1024);
  const validity = new Uint32Array(MAP_CELLS).fill(1);
  for (let cell = 0; cell < MAP_CELLS; cell++) {
    const [x, y] = getMapCellCentre(cell);
    if (x > 12 && x < 13 && !(y > 9 && y < 12)) logOdds[cell] = 2048;
    if (y < -30) validity[cell] = 0;
    const onBoxEdge = Math.max(Math.abs(x + 25), Math.abs(y)) > 4 && Math.max(Math.abs(x + 25), Math.abs(y)) < 5;
    if (onBoxEdge) logOdds[cell] = 2048;
  }

  beforeAll(async () => {
    device = await createTestDevice();
    resources = new GPUResources(device);
    stage = new RouteStage(device, {
      logOdds: resources.column('test-log-odds', 'sint32', MAP_CELLS, logOdds),
      validity: resources.column('test-validity', 'uint32', MAP_CELLS, validity)
    });
    stage.setGoal(30, 0);
    stage.run();
    friction = await readFloats(stage.friction.buffer);
  });

  afterAll(() => {
    stage?.destroy();
    resources?.destroy();
    device?.destroy();
  });

  it('turns occupancy into friction with grown obstacles', () => {
    const at = (x: number, y: number) => friction[getMapCell(x, y)!];
    expect(at(6.25, 0.25)).toBe(1);
    // The car's own cell, and unobserved ground.
    expect(at(0.25, 0.25)).toBe(1);
    expect(at(6.25, -35.25)).toBe(5);
    // The wall fills the cells centred on x = 12.25 and 12.75. It and the ring of cells touching
    // it are barriers; the next two rings cost four and two times as much.
    expect(at(12.25, 0.25)).toBeNaN();
    expect(at(11.75, 0.25)).toBeNaN();
    expect(at(11.25, 0.25)).toBe(4);
    expect(at(10.75, 0.25)).toBe(2);
    expect(at(10.25, 0.25)).toBe(1);
    // The three-metre gap is six cells wide: a barrier cell against each jamb, then one cell at
    // the near-obstacle price, and two in the middle beside both jambs.
    expect(at(12.25, 9.25)).toBeNaN();
    expect(at(12.25, 9.75)).toBe(4);
    expect(at(12.25, 10.25)).toBe(2);
    expect(at(12.25, 10.75)).toBe(2);
    expect(at(12.25, 11.25)).toBe(4);
    expect(at(12.25, 11.75)).toBeNaN();
  });

  it('finds the least-cost route through the gap, matching Dijkstra', async () => {
    const route = await stage.readRoute();
    const oracle = solveOnCPU(friction, getMapCell(0, 0)!);
    const goal = getMapCell(30, 0)!;
    expect(route.converged).toBe(true);
    expect(Number.isFinite(oracle[goal])).toBe(true);
    // The toolkit documents a relative cost tolerance of 3e-5 between its CPU and GPU solvers.
    expect(Math.abs(route.cost - oracle[goal]) / oracle[goal]).toBeLessThan(1e-4);

    const costs = await readFloats(stage.costs.buffer);
    let compared = 0;
    for (let cell = 0; cell < MAP_CELLS; cell += 37) {
      if (!Number.isFinite(oracle[cell])) {
        expect(costs[cell], `cell ${cell}`).toBe(Infinity);
        continue;
      }
      expect(Math.abs(costs[cell] - oracle[cell]), `cell ${cell}`).toBeLessThan(1e-4 * oracle[cell] + 1e-4);
      compared++;
    }
    expect(compared).toBeGreaterThan(700);

    // The route runs from the car's cell to the goal's in single 8-connected steps, never on a
    // barrier, through the gap, and its own cost is the cost the field reports at the goal.
    expect(route.path[0]).toEqual(getMapCellCentre(getMapCell(0, 0)!));
    expect(route.path.at(-1)).toEqual(getMapCellCentre(goal));
    let pathCost = 0;
    let crossedGap = false;
    for (let index = 0; index < route.path.length; index++) {
      const [x, y] = route.path[index];
      const cell = getMapCell(x, y)!;
      expect(Number.isFinite(friction[cell])).toBe(true);
      if (x > 12 && x < 13) {
        crossedGap = true;
        expect(y).toBeGreaterThan(9);
        expect(y).toBeLessThan(12);
      }
      if (index === 0) continue;
      const [previousX, previousY] = route.path[index - 1];
      const step = Math.hypot(x - previousX, y - previousY);
      expect(step).toBeLessThanOrEqual(MAP.cellSize * Math.SQRT2 + 1e-9);
      expect(step).toBeGreaterThan(0);
      pathCost += step * ((friction[cell] + friction[getMapCell(previousX, previousY)!]) / 2);
    }
    expect(crossedGap).toBe(true);
    expect(Math.abs(pathCost - oracle[goal]) / oracle[goal]).toBeLessThan(1e-4);

    // Against the straight line a driver without the wall would take: longer, and nine or more
    // metres off it at the gap.
    const score = scoreRoute(route.path, [
      [0, 0],
      [30, 0]
    ])!;
    expect(score.drivenLength).toBeCloseTo(30, 9);
    expect(score.routeLength).toBeGreaterThan(36);
    expect(score.maximumDeviation).toBeGreaterThan(9);
    expect(score.maximumDeviation).toBeLessThan(12);
  });

  it('reports no route to a goal that is walled in or outside the map', async () => {
    stage.setGoal(-25, 0);
    stage.run();
    const enclosed = await stage.readRoute();
    expect(enclosed.converged).toBe(true);
    expect(enclosed.path).toEqual([]);
    expect(enclosed.cost).toBe(Infinity);

    stage.setGoal(80, 0);
    stage.run();
    const outside = await stage.readRoute();
    expect(outside.path).toEqual([]);
    expect(outside.cost).toBe(Infinity);
  });
});
