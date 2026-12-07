// Argoverse 2 vector references in city coordinates minus the log's local origin, with their
// original heights. Display offsets from hd-map.ts would bias the elevation comparison.

import {type MapXY, type MapXYZ, type OnlineMapGrid, mapCellCentre} from './online-map-grid';

type CityPoint = {x: number; y: number; z: number};
type Boundary = 'left' | 'right';
type Lane = Record<`${Boundary}_lane_boundary`, CityPoint[]> & Record<`${Boundary}_lane_mark_type`, string>;
type MapArchive = {
  lane_segments?: Record<string, Lane>;
  pedestrian_crossings?: Record<string, {edge1: CityPoint[]; edge2: CityPoint[]}>;
  drivable_areas?: Record<string, {area_boundary: CityPoint[]}>;
};

export type OnlineMapReference = {
  paintedBoundaries: {markType: string; path: MapXYZ[]}[];
  crosswalks: MapXYZ[][];
  drivableBoundaries: MapXYZ[][];
  elevationVertices: MapXYZ[];
};

// The archive serialises map vertices to centimetres. Canonical XY keys collapse neighbouring
// lanes' coincident paths in either order, as well as repeated consecutive vertices.
function centimetreKey(point: readonly number[]): string {
  return point.map(value => Math.round(value * 100)).join(',');
}

function boundaryKey(path: readonly MapXYZ[]): string {
  const keys = path.map(([x, y]) => centimetreKey([x, y])).filter((key, i, keys) => key !== keys[i - 1]);
  const forward = keys.join(';');
  const backward = keys.reverse().join(';');
  return forward < backward ? forward : backward;
}

export function packOnlineMapReference(archive: unknown, localOrigin: MapXYZ): OnlineMapReference {
  const map = (archive ?? {}) as MapArchive;
  const painted = new Map<string, OnlineMapReference['paintedBoundaries'][number]>();
  const elevation = new Map<string, MapXYZ>();
  const toLocal = (points: CityPoint[]): MapXYZ[] => points.map(({x, y, z}) => {
    const point: MapXYZ = [x - localOrigin[0], y - localOrigin[1], z - localOrigin[2]];
    elevation.set(centimetreKey(point), point);
    return point;
  });

  for (const lane of Object.values(map.lane_segments ?? {})) {
    for (const side of ['left', 'right'] as const) {
      const path = toLocal(lane[`${side}_lane_boundary`]);
      const markType = lane[`${side}_lane_mark_type`];
      // AV2's UNKNOWN and NONE do not specify paint. DOUBLE_* uses one annotated centreline.
      if (path.length < 2 || !/_(WHITE|YELLOW|BLUE)$/.test(markType)) continue;
      const key = boundaryKey(path);
      if (!painted.has(key)) painted.set(key, {markType, path});
    }
  }
  const crosswalks = Object.values(map.pedestrian_crossings ?? {}).map(crossing => {
    const first = toLocal(crossing.edge1);
    const second = toLocal(crossing.edge2);
    return [...first, ...second.reverse()];
  });
  const drivableBoundaries = Object.values(map.drivable_areas ?? {}).map(area => {
    const path = toLocal(area.area_boundary);
    if (path.length && centimetreKey(path[0]) !== centimetreKey(path[path.length - 1])) path.push(path[0]);
    return path;
  });
  return {
    paintedBoundaries: [...painted.values()], crosswalks, drivableBoundaries,
    elevationVertices: [...elevation.values()]
  };
}

function containsXY(polygon: readonly MapXY[], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, previous = polygon.length - 1; i < polygon.length; previous = i++) {
    const [x0, y0] = polygon[previous];
    const [x1, y1] = polygon[i];
    if ((y0 > y) !== (y1 > y) && x < x0 + (y - y0) * (x1 - x0) / (y1 - y0)) inside = !inside;
  }
  return inside;
}

/** Split outline segments at neighbouring polygon edges, then keep only pieces with drivable
 * area on one side. Closed-ring output has the road on the left of each directed segment.
 * Coincident seams dissolve even when one polygon subdivides the seam. */
export function dissolveDrivableBoundaries(paths: readonly (readonly MapXY[])[]): MapXY[][] {
  const isRing = (path: readonly MapXY[]) => path.length >= 4 &&
    path[0][0] === path[path.length - 1][0] && path[0][1] === path[path.length - 1][1];
  const rings = paths.filter(isRing);
  const open = paths.filter(path => !isRing(path)).map(path => [...path]);
  const edges = rings.flatMap((ring, index) => ring.slice(1).map((b, i) => ({a: ring[i], b, index})));
  const exterior = new Map<string, MapXY[]>();
  const epsilon = 1e-5;
  const pointKey = (p: MapXY) => `${Math.round(p[0] / epsilon)},${Math.round(p[1] / epsilon)}`;
  for (const {a: [x, y], b: [u, v], index} of edges) {
    const dx = u - x;
    const dy = v - y;
    const length = Math.hypot(dx, dy);
    if (length <= epsilon) continue;
    const cuts = [0, 1];
    const insert = (t: number) => {
      if (t > epsilon / length && t < 1 - epsilon / length) cuts.push(t);
    };
    for (const {a, b, index: other} of edges) {
      if (index === other) continue;
      const [ax, ay] = a;
      const [bx, by] = b;
      if (Math.max(x, u) + epsilon < Math.min(ax, bx) || Math.min(x, u) - epsilon > Math.max(ax, bx) ||
          Math.max(y, v) + epsilon < Math.min(ay, by) || Math.min(y, v) - epsilon > Math.max(ay, by)) continue;
      const ex = bx - ax;
      const ey = by - ay;
      const determinant = dx * ey - dy * ex;
      const offset = (ax - x) * dy - (ay - y) * dx;
      if (Math.abs(determinant) < 1e-10) {
        if (Math.abs(offset) / length > epsilon) continue;
        insert(((ax - x) * dx + (ay - y) * dy) / (length * length));
        insert(((bx - x) * dx + (by - y) * dy) / (length * length));
      } else {
        const otherT = offset / determinant;
        if (otherT >= -1e-8 && otherT <= 1 + 1e-8) {
          insert(((ax - x) * ey - (ay - y) * ex) / determinant);
        }
      }
    }
    cuts.sort((a, b) => a - b);
    const nx = -dy / length * epsilon;
    const ny = dx / length * epsilon;
    for (let i = 1; i < cuts.length; i++) {
      const start = cuts[i - 1];
      const end = cuts[i];
      if ((end - start) * length <= epsilon) continue;
      const mid = (start + end) / 2;
      const mx = x + mid * dx;
      const my = y + mid * dy;
      const left = rings.some(ring => containsXY(ring, mx + nx, my + ny));
      const right = rings.some(ring => containsXY(ring, mx - nx, my - ny));
      if (left === right) continue;
      const path: MapXY[] = [[x + start * dx, y + start * dy], [x + end * dx, y + end * dy]];
      if (right) path.reverse();
      exterior.set(path.map(pointKey).sort().join(';'), path);
    }
  }
  return [...open, ...exterior.values()];
}

/** Union of filled polygons sampled at cell centres, with an even–odd test per polygon. */
export function rasteriseMapPolygons(grid: OnlineMapGrid, polygons: readonly (readonly MapXY[])[]): Uint32Array {
  const mask = new Uint32Array(grid.width * grid.height);
  for (const polygon of polygons) {
    if (polygon.length < 3) continue;
    let left = Infinity;
    let right = -Infinity;
    let bottom = Infinity;
    let top = -Infinity;
    for (const [x, y] of polygon) {
      left = Math.min(left, x);
      right = Math.max(right, x);
      bottom = Math.min(bottom, y);
      top = Math.max(top, y);
    }
    const columnAt = (x: number) => Math.floor((x - grid.origin[0]) / grid.cellSize);
    const rowAt = (y: number) => Math.floor((y - grid.origin[1]) / grid.cellSize);
    for (let row = Math.max(0, rowAt(bottom)); row <= Math.min(grid.height - 1, rowAt(top)); row++) {
      for (let column = Math.max(0, columnAt(left)); column <= Math.min(grid.width - 1, columnAt(right)); column++) {
        const cell = row * grid.width + column;
        if (mask[cell]) continue;
        const [x, y] = mapCellCentre(grid, cell);
        mask[cell] = Number(containsXY(polygon, x, y));
      }
    }
  }
  return mask;
}
