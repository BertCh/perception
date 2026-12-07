// A route through the observed free space, from the car to where the log says it drove next.
// The fused occupancy becomes a friction raster, the toolkit's cost distance spreads from the
// car's cell, and its path walk returns the cheapest route to the goal. The comparison is the
// trajectory Argoverse recorded: a planner that only sees this frame's map against the driver.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUCostDistance,
  GPUCostDistancePath,
  getGPUBirdsEyeViewFusionRasterGrid,
  getGPUCostDistanceParameterValues,
  GPU_COST_DISTANCE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import {
  GPUResources,
  StageGraph,
  addKernel,
  rasterBand,
  readColumn,
  type Column
} from '../gpu/resources';
import {MAP, MAP_CELLS, type MapColumns} from '../perception/pipeline';

/** Longest route the path walk can return, in cells: several times the grid's width. */
export const ROUTE_CAPACITY = 1024;
/** Unrolled relaxation rounds. Each settles a 16 by 16 tile, so a winding route needs dozens. */
const MAXIMUM_ITERATIONS = 192;
/** The count and overflow flag are separate shader views of one readback buffer. */
const PATH_OVERFLOW_WORD = 64;
/**
 * Cost per metre by what the map says about a cell. Unobserved ground is passable at a price, so
 * a route may cross a gap in coverage but prefers ground the sensors saw.
 */
const FRICTION = {free: 1, unobserved: 5, nearObstacle: 4, besideObstacle: 2} as const;
/** The car's own footprint has no returns, so cells this close to it are taken as free. */
const EGO_CLEAR_RADIUS = 2.5;

const GRID = getGPUBirdsEyeViewFusionRasterGrid(MAP, {
  origin: [MAP.minimum, MAP.minimum],
  cellSize: MAP.cellSize
});

export type Route = {
  /** Whether the cost relaxation certified its result within the iteration budget. */
  converged: boolean;
  /** Route cell centres in the ego frame, from the car to the goal. Empty if unreachable or too long. */
  path: [x: number, y: number][];
  /** Accumulated cost at the goal: metres weighted by friction. Infinite when unreachable. */
  cost: number;
};

export type RouteSettings = {
  /** A/B reference using the toolkit's general-purpose back-links and path walk. */
  referenceSolver?: boolean;
};

/** Grid cell index of an ego-frame position, or null outside the grid. */
export function getMapCell(x: number, y: number): number | null {
  const column = Math.floor((x - MAP.minimum) / MAP.cellSize);
  const row = Math.floor((y - MAP.minimum) / MAP.cellSize);
  if (column < 0 || row < 0 || column >= MAP.width || row >= MAP.height) return null;
  return row * MAP.width + column;
}

export function getMapCellCentre(cell: number): [x: number, y: number] {
  return [
    MAP.minimum + ((cell % MAP.width) + 0.5) * MAP.cellSize,
    MAP.minimum + (Math.floor(cell / MAP.width) + 0.5) * MAP.cellSize
  ];
}

export class RouteStage {
  /** Cost per metre of each cell, NaN where impassable. */
  readonly friction: Column<'float32'>;
  /** Accumulated cost from the car to each cell. */
  readonly costs: Column<'float32'>;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly goal: Column<'uint32'>;
  private readonly converged: Column<'uint32'>;
  private readonly reference: {
    pathCells: Column<'uint32'>;
    pathStatus: Column<'uint32'>;
    goalCost: Column<'float32'>;
  } | null;
  private readonly result: Column<'uint32'> | null;
  private goalCell = 0;

  constructor(device: Device, map: Pick<MapColumns, 'logOdds' | 'validity'>, settings: RouteSettings = {}) {
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      this.friction = column('route-friction', 'float32', MAP_CELLS);
      this.costs = column('route-costs', 'float32', MAP_CELLS);
      this.goal = column('route-goal-cell', 'uint32', 1);
      this.converged = column('route-converged', 'uint32', 1);
      this.reference = settings.referenceSolver ? {
        pathCells: column('route-path-cells', 'uint32', ROUTE_CAPACITY),
        pathStatus: column('route-path-status', 'uint32', PATH_OVERFLOW_WORD + 1),
        goalCost: column('route-goal-cost', 'float32', 1)
      } : null;
      this.result = settings.referenceSolver ? null : column('route-result', 'uint32', ROUTE_CAPACITY + 3);
      const backLinks = settings.referenceSolver ? column('route-back-links', 'uint32', MAP_CELLS) : null;
      const source = getMapCell(0, 0);
      if (source === null) throw new Error('The map does not contain the car.');
      const sources = column('route-source-cell', 'uint32', 1, Uint32Array.of(source));
      const parameters = column(
        'route-cost-parameters',
        'float32',
        GPU_COST_DISTANCE_PARAMETER_LENGTH,
        getGPUCostDistanceParameterValues({}, GRID)
      );

      const graph = new StageGraph(device, {id: 'route'});
      const rowClearance = settings.referenceSolver ? null : column('route-row-clearance', 'uint32', MAP_CELLS);
      if (rowClearance) {
        addKernel(graph, {
          id: 'route-row-clearance',
          invocationCount: MAP_CELLS,
          bindings: [['logOdds', map.logOdds], ['validity', map.validity], ['rowClearance', rowClearance, 'write']],
          body: /* wgsl */ `
            let x = i32(index % ${MAP.width}u);
            let row = index - u32(x);
            var nearest = 4u;
            for (var dx = -3; dx <= 3; dx++) {
              let other = x + dx;
              if (other < 0 || other >= ${MAP.width}) { continue; }
              let cell = row + u32(other);
              if (validity[cell] != 0u && logOdds[cell] > 0) {
                nearest = min(nearest, u32(abs(dx)));
              }
            }
            rowClearance[index] = nearest;
          `
        });
      }
      addKernel(graph, {
        id: 'route-friction-from-occupancy',
        invocationCount: MAP_CELLS,
        bindings: [
          ['logOdds', map.logOdds],
          ['validity', map.validity],
          ['friction', this.friction, 'write'],
          ...(rowClearance ? [['rowClearance', rowClearance] as const] : [])
        ],
        // Obstacles are grown by the car's half width: touching cells are barriers, and the next
        // two rings cost more, so a route keeps clearance where the road allows it.
        body: /* wgsl */ `
          let cell = vec2i(i32(index % ${MAP.width}u), i32(index / ${MAP.width}u));
          let position = vec2f(${MAP.minimum}.0) + (vec2f(cell) + 0.5) * ${MAP.cellSize};
          if (length(position) < ${EGO_CLEAR_RADIUS}) {
            friction[index] = ${FRICTION.free}.0;
            return;
          }
          var clearance = 4;
          ${rowClearance ? /* wgsl */ `
          // Within a row, the closest obstacle in x also has the smallest Chebyshev distance
          // to this cell. Combining the seven rows gives the same clearance as the 7x7 scan.
          for (var dy = -3; dy <= 3; dy++) {
            let row = cell.y + dy;
            if (row < 0 || row >= ${MAP.height}) { continue; }
            let other = u32(row * ${MAP.width} + cell.x);
            clearance = min(clearance, max(i32(rowClearance[other]), abs(dy)));
          }
          ` : /* wgsl */ `
          for (var dy = -3; dy <= 3; dy++) {
            for (var dx = -3; dx <= 3; dx++) {
              let other = cell + vec2i(dx, dy);
              if (other.x < 0 || other.y < 0 || other.x >= ${MAP.width} || other.y >= ${MAP.height}) {
                continue;
              }
              let otherIndex = u32(other.y * ${MAP.width} + other.x);
              if (validity[otherIndex] != 0u && logOdds[otherIndex] > 0) {
                clearance = min(clearance, max(abs(dx), abs(dy)));
              }
            }
          }
          `}
          var cost = ${FRICTION.unobserved}.0;
          if (validity[index] != 0u && logOdds[index] < 0) { cost = ${FRICTION.free}.0; }
          if (clearance <= 1) {
            // WGSL rejects a constant NaN, so the bits pass through a variable first.
            var barrierBits = 0x7fc00000u;
            friction[index] = bitcast<f32>(barrierBits);
          } else if (clearance == 2) {
            friction[index] = cost * ${FRICTION.nearObstacle}.0;
          } else if (clearance == 3) {
            friction[index] = cost * ${FRICTION.besideObstacle}.0;
          } else {
            friction[index] = cost;
          }
        `
      });
      graph.add(
        new GPUCostDistance({
          id: 'route-cost-distance',
          grid: GRID,
          friction: rasterBand('route-friction', graph.view(this.friction)),
          parameters: graph.view(parameters),
          sources: graph.view(sources),
          maximumIterations: MAXIMUM_ITERATIONS,
          output: {
            costs: graph.view(this.costs),
            backLinks: backLinks ? graph.view(backLinks) : undefined,
            status: {converged: graph.view(this.converged)}
          }
        })
      );
      if (backLinks && this.reference) {
        const {pathCells, pathStatus, goalCost} = this.reference;
        graph.add(
          new GPUCostDistancePath({
            id: 'route-path',
            grid: GRID,
            backLinks: graph.view(backLinks),
            target: graph.view(this.goal),
            output: {
              path: {
                ids: graph.view(pathCells),
                status: {count: graph.view(pathStatus, 1), overflow: graph.view(pathStatus, 1, PATH_OVERFLOW_WORD)}
              }
            }
          })
        );
        addKernel(graph, {
          id: 'route-publish-goal-cost',
          invocationCount: 1,
          bindings: [
            ['costs', this.costs],
            ['goal', this.goal],
            ['goalCost', goalCost, 'write']
          ],
          body: /* wgsl */ `
            var unreachedBits = 0x7f800000u;
            goalCost[index] = bitcast<f32>(unreachedBits);
            if (goal[0] < ${MAP_CELLS}u) { goalCost[index] = costs[goal[0]]; }
          `
        });
      } else if (this.result) {
        // Every edge costs at least 0.5 m, so there are no equal-cost predecessors. Follow
        // tight, strictly descending D8 steps only at the cells the goal's path actually needs.
        addKernel(graph, {
          id: 'route-trace-costs',
          invocationCount: 1,
          bindings: [
            ['costs', this.costs],
            ['friction', this.friction],
            ['goal', this.goal],
            ['converged', this.converged],
            ['result', this.result, 'write']
          ],
          body: /* wgsl */ `
            let none = 0xffffffffu;
            var cell = goal[0];
            result[0] = 0u;
            result[1] = converged[0];
            result[2] = 0x7f800000u;
            if (cell >= ${MAP_CELLS}u) { return; }
            result[2] = bitcast<u32>(costs[cell]);
            if (converged[0] == 0u || result[2] >= 0x7f800000u) { return; }
            let moves = array<vec2i, 8>(
              vec2i(1, 0), vec2i(1, 1), vec2i(0, 1), vec2i(-1, 1),
              vec2i(-1, 0), vec2i(-1, -1), vec2i(0, -1), vec2i(1, -1)
            );
            // Leave the path empty if the car's cell cannot be reached within the buffer.
            for (var step = 0u; step < ${ROUTE_CAPACITY}u; step++) {
              result[3u + step] = cell;
              if (cell == ${source}u) {
                result[0] = step + 1u;
                return;
              }
              let xy = vec2i(i32(cell % ${MAP.width}u), i32(cell / ${MAP.width}u));
              let currentCost = costs[cell];
              let currentFriction = friction[cell];
              var best = none;
              var bestCost = currentCost * (1.0 + 4.76837158e-7);
              for (var direction = 0u; direction < 8u; direction++) {
                let next = xy + moves[direction];
                if (any(next < vec2i(0)) || any(next >= vec2i(${MAP.width}, ${MAP.height}))) {
                  continue;
                }
                let neighbor = u32(next.y) * ${MAP.width}u + u32(next.x);
                let neighborCost = costs[neighbor];
                if (neighborCost >= currentCost) { continue; }
                let distance = select(${MAP.cellSize}, sqrt(2.0 * ${MAP.cellSize} * ${MAP.cellSize}),
                  (direction & 1u) != 0u);
                let candidate = neighborCost + distance * (0.5 * (friction[neighbor] + currentFriction));
                // Match the toolkit's four-ulp allowance for rounding the edge and sum.
                if (candidate < bestCost || (best == none && candidate == bestCost)) {
                  best = neighbor;
                  bestCost = candidate;
                }
              }
              if (best == none) { return; }
              cell = best;
            }
          `
        });
      }
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Sets the goal as an ego-frame position. A goal outside the grid leaves no route. */
  setGoal(x: number, y: number): void {
    const cell = getMapCell(x, y) ?? 0xffffffff;
    if (cell === this.goalCell) return;
    this.goal.buffer.write(Uint32Array.of(cell));
    this.goalCell = cell;
  }

  /** Plans over the map of the frame the pipeline has just run. */
  run(): void {
    this.resources.submit(this.graph, 'route');
  }

  async readRoute(): Promise<Route> {
    if (this.result) {
      const result = await readColumn(this.result);
      const path: Route['path'] = [];
      for (let index = result.getUint32(0, true) - 1; index >= 0; index--) {
        path.push(getMapCellCentre(result.getUint32(12 + index * 4, true)));
      }
      return {converged: result.getUint32(4, true) === 1, path, cost: result.getFloat32(8, true)};
    }
    const {pathCells, pathStatus, goalCost} = this.reference!;
    const [cells, status, converged, cost] = await Promise.all([
      readColumn(pathCells),
      readColumn(pathStatus),
      readColumn(this.converged),
      readColumn(goalCost)
    ]);
    const length = status.getUint32(PATH_OVERFLOW_WORD * 4, true) ? 0 : status.getUint32(0, true);
    const path: Route['path'] = [];
    // The walk lists cells from the goal back to the car.
    for (let index = length - 1; index >= 0; index--) {
      path.push(getMapCellCentre(cells.getUint32(index * 4, true)));
    }
    return {converged: converged.getUint32(0, true) === 1, path, cost: cost.getFloat32(0, true)};
  }

  destroy(): void {
    this.resources.destroy();
  }
}

export type RouteScore = {
  routeLength: number;
  drivenLength: number;
  /** Mean distance from the route's cells to the driven path, in metres. */
  meanDeviation: number;
  maximumDeviation: number;
};

/** Compares a planned route with the path the car drove, both as ego-frame polylines. */
export function scoreRoute(
  route: readonly (readonly [number, number])[],
  driven: readonly (readonly [number, number])[]
): RouteScore | null {
  if (route.length < 2 || driven.length < 2) return null;
  const getLength = (line: readonly (readonly [number, number])[]) => {
    let length = 0;
    for (let index = 1; index < line.length; index++) {
      length += Math.hypot(line[index][0] - line[index - 1][0], line[index][1] - line[index - 1][1]);
    }
    return length;
  };
  let total = 0;
  let maximumDeviation = 0;
  for (const [x, y] of route) {
    let nearest = Infinity;
    for (let index = 1; index < driven.length; index++) {
      const [startX, startY] = driven[index - 1];
      const [endX, endY] = driven[index];
      const lengthSquared = (endX - startX) ** 2 + (endY - startY) ** 2;
      const along =
        lengthSquared === 0
          ? 0
          : Math.max(
              0,
              Math.min(1, ((x - startX) * (endX - startX) + (y - startY) * (endY - startY)) / lengthSquared)
            );
      nearest = Math.min(
        nearest,
        Math.hypot(x - startX - along * (endX - startX), y - startY - along * (endY - startY))
      );
    }
    total += nearest;
    maximumDeviation = Math.max(maximumDeviation, nearest);
  }
  return {
    routeLength: getLength(route),
    drivenLength: getLength(driven),
    meanDeviation: total / route.length,
    maximumDeviation
  };
}
