// Grow a local carriageway over the sensor surface from the trajectory. Oriented curb evidence
// blocks links climbing out of it, and single scan-ring gaps may be crossed when heights agree.

import {mapCell, mapCellCentre, type MapXY, type OnlineMapGrid} from './online-map-grid';

/** 1.2 m allows for the gap under the rig and the rear-axle ego origin. */
const SEED_RADIUS = 1.2;
/** 11 m on the surface covers neighbouring lanes. */
const ROAD_REACH = 11;
const MAXIMUM_SLOPE = 19;
const MAXIMUM_NEIGHBOUR_GRADE = 0.25;
const HEIGHT_ALLOWANCE = 0.008;
const CARDINAL = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const CURB_NORMALS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
// E, NE, N, NW, W, SW, S, SE normal bits grouped by cardinal crossing direction.
const ACROSS_NORMALS = [0b10000011, 0b00001110, 0b00111000, 0b11100000];

/** Connect like-oriented curb evidence across short holes along the edge tangent. */
export function buildCurbBarriers(grid: OnlineMapGrid, normals: Uint32Array): Uint32Array {
  const {width, height, cellSize} = grid;
  const barriers = normals.slice();
  for (let cell = 0; cell < normals.length; cell++) {
    if (!normals[cell]) continue;
    const x = cell % width;
    const y = Math.floor(cell / width);
    for (const [direction, [nx, ny]] of CURB_NORMALS.entries()) {
      const bit = 1 << direction;
      if (!(normals[cell] & bit)) continue;
      const limit = Math.floor(0.85 / (cellSize * Math.hypot(nx, ny)));
      for (let t = 2; t <= limit; t++) {
        const endX = x - t * ny;
        const endY = y + t * nx;
        if (endX < 0 || endX >= width || endY < 0 || endY >= height) break;
        if (!(normals[endY * width + endX] & bit)) continue;
        for (let j = 1; j < t; j++) barriers[(y + j * nx) * width + x - j * ny] |= bit;
        break;
      }
    }
  }
  return barriers;
}

export function findRoadSurface(
  grid: OnlineMapGrid, trajectory: readonly MapXY[], observed: Uint32Array,
  elevation: Float32Array, slope: Float32Array, slopeValidity: Uint32Array, barriers?: Uint32Array
): Uint32Array {
  const {width, height, cellSize} = grid;
  const road = new Uint32Array(observed.length);
  const maxStep = Math.floor(ROAD_REACH / cellSize);
  const queues: number[][] = Array.from({length: maxStep + 1}, () => []);
  const seedCells = Math.ceil(SEED_RADIUS / cellSize);
  const seen = (cell: number) => observed[cell] && (!slopeValidity[cell] || slope[cell] <= MAXIMUM_SLOPE);
  for (const [x, y] of trajectory) {
    const cell = mapCell(grid, x, y);
    if (cell < 0) continue;
    const cx = cell % width;
    const cy = Math.floor(cell / width);
    let nearest = -1;
    let bestDistance = SEED_RADIUS;
    for (let row = Math.max(0, cy - seedCells); row <= Math.min(height - 1, cy + seedCells); row++) {
      for (let column = Math.max(0, cx - seedCells); column <= Math.min(width - 1, cx + seedCells); column++) {
        const candidate = row * width + column;
        if (!seen(candidate)) continue;
        const [sx, sy] = mapCellCentre(grid, candidate);
        const distance = Math.hypot(sx - x, sy - y);
        if (distance <= bestDistance) {
          nearest = candidate;
          bestDistance = distance;
        }
      }
    }
    if (nearest >= 0 && !road[nearest]) {
      road[nearest] = 1;
      queues[0].push(nearest);
    }
  }
  const maxRise = MAXIMUM_NEIGHBOUR_GRADE * cellSize + HEIGHT_ALLOWANCE;
  const blocked = (from: number, to: number, d: number) => barriers &&
    ((barriers[from] & ACROSS_NORMALS[d]) || (barriers[to] & ACROSS_NORMALS[(d + 2) % 4]));
  const inside = (x: number, y: number) => x >= 0 && x < width && y >= 0 && y < height;
  for (let distance = 0; distance < maxStep; distance++) {
    for (const cell of queues[distance]) {
      // A steep Horn stencil may straddle a curb. Keep the reachable lower cell as
      // a frontier, without growing through the break.
      if (road[cell] !== distance + 1 || !seen(cell)) continue;
      const x = cell % width;
      const y = Math.floor(cell / width);
      for (const [d, [dx, dy]] of CARDINAL.entries()) {
        if (!inside(x + dx, y + dy)) continue;
        const first = cell + dy * width + dx;
        if (blocked(cell, first, d)) continue;
        const step = observed[first] ? 1 : 2;
        if (distance + step > maxStep || !inside(x + step * dx, y + step * dy)) continue;
        const next = cell + step * (dy * width + dx);
        const reached = distance + step + 1;
        if ((road[next] && road[next] <= reached) || !observed[next] ||
            (step === 2 && blocked(first, next, d)) || Math.abs(elevation[cell] - elevation[next]) > maxRise) continue;
        road[next] = reached;
        queues[distance + step].push(next);
      }
    }
  }
  for (let i = 0; i < road.length; i++) road[i] = Number(road[i] > 0);
  return road;
}

/** A 0.4 m stand-off from curbs and the road exterior. Close one-cell raster gaps for
 * the distance test so that missing scan rings do not count as road edges. */
export function paintInterior(grid: OnlineMapGrid, road: Uint32Array, curb: Uint32Array): Uint32Array {
  const {width, height, cellSize} = grid;
  const filled = road.slice();
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const cell = y * width + x;
    if (!road[cell] && !curb[cell] && ((road[cell - 1] && road[cell + 1]) || (road[cell - width] && road[cell + width]))) {
      filled[cell] = 1;
    }
  }
  const result = new Uint32Array(road.length);
  const radius = Math.floor(0.4 / cellSize + 1e-8);
  const neighbours: number[][] = [];
  for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
    if (Math.hypot(dx, dy) * cellSize <= 0.4 + 1e-8) neighbours.push([dx, dy]);
  }
  for (let cell = 0; cell < road.length; cell++) {
    if (!filled[cell]) continue;
    const x = cell % width;
    const y = Math.floor(cell / width);
    result[cell] = Number(neighbours.every(([dx, dy]) => {
      const r = y + dy;
      const c = x + dx;
      const q = r * width + c;
      return r >= 0 && r < height && c >= 0 && c < width && filled[q] && !curb[q];
    }));
  }
  return result;
}
