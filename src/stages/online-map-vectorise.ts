// Trace the toolkit's thinned rasters into a CSR-style network on demand, then simplify their
// polylines with the toolkit's GPU Douglas–Peucker operator. XY positions are in the log frame.

import {Buffer, type Device} from '@luma.gl/core';
import {GPULineSimplification, getGPULineSimplificationParameterValues} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPUResources, StageGraph, readColumn, type Column} from '../gpu/resources';
import {mapCell, mapCellCentre, segmentInRasterMask, type MapXY, type OnlineMapGrid} from './online-map-grid';
import {splitAtJunctions, topologyKey, trimRepeatedSegments} from './online-map-line-topology';

/** Keep sub-cell detail in Douglas–Peucker, dropping bends smaller than half a default cell. */
const SIMPLIFICATION_TOLERANCE = 0.1;
/** Bridge up to three missing cell steps along supported tangents. */
const MAXIMUM_GAP = 0.65;
const MINIMUM_ALIGNMENT = 0.77;
/** Remove one- or two-step terminal branches from a junction, retaining independent short traces. */
const MAXIMUM_SPUR_LENGTH = 0.45;
const OFFSETS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
const STRIPE_AXES: MapXY[] = Array.from({length: 24}, (_, i) => [Math.cos(i * Math.PI / 24), Math.sin(i * Math.PI / 24)]);
export const ONLINE_MAP_LINE_KIND = {marking: 1, curb: 2} as const;
type LineKind = (typeof ONLINE_MAP_LINE_KIND)[keyof typeof ONLINE_MAP_LINE_KIND];

export type OnlineMapPolyline = {kind: LineKind; path: MapXY[]; nodes: readonly [number, number]};
export type OnlineMapVectorColumns = {
  /** Compact XY rows delimited by offsets. The terminal offset gives the used vertex count. */
  vertices: Column<'float32x2'>;
  offsets: Column<'uint32'>;
  kinds: Column<'uint32'>;
  /** Two node indices per edge and one XY row per node. */
  endpoints: Column<'uint32'>;
  nodes: Column<'float32x2'>;
  edgeCount: number;
  nodeCount: number;
};

/** Walk each undirected edge once, cutting at junctions and keeping closed degree-two cycles.
 * A diagonal is redundant when a cardinal path already connects its two ends across the corner. */
export function traceSkeleton(mask: Uint32Array, width: number, height: number): number[][] {
  const links = new Uint8Array(mask.length);
  const visited = new Uint8Array(mask.length);
  const degrees = new Uint8Array(mask.length);
  for (let cell = 0; cell < mask.length; cell++) {
    if (!mask[cell]) continue;
    const x = cell % width;
    const y = Math.floor(cell / width);
    for (let d = 0; d < OFFSETS.length; d++) {
      const [dx, dy] = OFFSETS[d];
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || nx >= width || ny < 0 || ny >= height || !mask[ny * width + nx]) continue;
      if (dx && dy && (mask[y * width + nx] || mask[ny * width + x])) continue;
      links[cell] |= 1 << d;
      degrees[cell]++;
    }
  }

  const lines: number[][] = [];
  function traceFrom(start: number): void {
    let remaining = links[start] & ~visited[start];
    while (remaining) {
      const path = [start];
      let cell = start;
      do {
        const direction = 31 - Math.clz32(remaining & -remaining);
        const [dx, dy] = OFFSETS[direction];
        const next = cell + dx + dy * width;
        visited[cell] |= 1 << direction;
        visited[next] |= 1 << ((direction + 4) % 8);
        path.push(next);
        cell = next;
        remaining = links[cell] & ~visited[cell];
      } while (cell !== start && degrees[cell] === 2 && remaining);
      lines.push(path);
      remaining = links[start] & ~visited[start];
    }
  }
  for (let cell = 0; cell < mask.length; cell++) {
    if (degrees[cell] !== 2 && links[cell]) traceFrom(cell);
  }
  for (let cell = 0; cell < mask.length; cell++) {
    if (links[cell] !== visited[cell]) traceFrom(cell);
  }
  return lines;
}

function pathLength(path: readonly MapXY[]): number {
  let length = 0;
  for (let i = 1; i < path.length; i++) {
    length += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
  }
  return length;
}

function paintPosition(grid: OnlineMapGrid, cell: number, centroids?: Float32Array): MapXY {
  if (centroids) {
    const x = centroids[2 * cell];
    const y = centroids[2 * cell + 1];
    if (Number.isFinite(x) && Number.isFinite(y)) return [x, y];
  }
  return mapCellCentre(grid, cell);
}

function splitAtExcludedLinks(path: MapXY[], grid: OnlineMapGrid, corridor: Uint32Array): MapXY[][] {
  const pieces: MapXY[][] = [];
  let begin = 0;
  for (let i = 1; i < path.length; i++) {
    if (segmentInRasterMask(grid, corridor, path[i - 1], path[i])) continue;
    if (i - begin > 1) pieces.push(path.slice(begin, i));
    begin = i;
  }
  if (path.length - begin > 1) pieces.push(begin === 0 ? path : path.slice(begin));
  return pieces;
}

/** Use the Douglas–Peucker IDs except where a shortcut leaves the allowed cells.
 * In that span keep the original fitted vertices, which preserve the supported route. */
export function restoreCorridorVertices(
  source: readonly MapXY[], selected: readonly number[], grid: OnlineMapGrid, corridor: Uint32Array
): MapXY[] {
  if (selected.length < 2) return selected.map(id => source[id]);
  const path = [source[selected[0]]];
  for (let i = 1; i < selected.length; i++) {
    const from = selected[i - 1];
    const to = selected[i];
    if (!segmentInRasterMask(grid, corridor, source[from], source[to])) {
      for (let id = from + 1; id < to; id++) path.push(source[id]);
    }
    path.push(source[to]);
  }
  return path;
}

/** Pair outward tangents at junctions, then link the remaining free ends across short gaps.
 * Gaps need two mutually aligned tangents and must stay in the supplied sensor corridor. */
export function joinSkeletonPaths(
  paths: number[][], grid: OnlineMapGrid, bridgeAllowed: Uint32Array,
  singletons: ReadonlyMap<number, MapXY> = new Map(), pruneSpurs = true
): MapXY[][] {
  const points = paths.map(path => path.map(cell => mapCellCentre(grid, cell)));
  const byCell = new Map<number, number[]>();
  const directions: MapXY[] = [];
  const paired = new Int32Array(2 * paths.length).fill(-1);
  for (const [i, path] of paths.entries()) {
    for (let side = 0; side < 2; side++) {
      const end = 2 * i + side;
      const at = side === 0 ? 0 : path.length - 1;
      const sign = side === 0 ? 1 : -1;
      let inner = at + sign;
      while (inner + sign >= 0 && inner + sign < path.length && Math.abs(inner - at) < 3) inner += sign;
      const p = points[i][at];
      const q = points[i][inner] ?? p;
      const dx = p[0] - q[0];
      const dy = p[1] - q[1];
      const distance = Math.hypot(dx, dy);
      const cell = path[at];
      const tangent = singletons.get(cell);
      directions[end] = distance ? [dx / distance, dy / distance] : tangent ? [sign * tangent[0], sign * tangent[1]] : [0, 0];
      const group = byCell.get(cell) ?? [];
      group.push(end);
      byCell.set(cell, group);
    }
  }

  function pair(candidates: {a: number; b: number; cost: number}[]) {
    candidates.sort((a, b) => a.cost - b.cost || a.a - b.a || a.b - b.b);
    for (const {a, b} of candidates) {
      if (paired[a] !== -1 || paired[b] !== -1) continue;
      paired[a] = b;
      paired[b] = a;
    }
  }
  const dot = (a: MapXY, b: MapXY) => a[0] * b[0] + a[1] * b[1];
  const junctionPairs: {a: number; b: number; cost: number}[] = [];
  for (const ends of byCell.values()) {
    for (const a of ends) for (const b of ends) {
      if (a >= b || (a >> 1) === (b >> 1)) continue;
      const alignment = -dot(directions[a], directions[b]);
      if (alignment >= MINIMUM_ALIGNMENT) junctionPairs.push({a, b, cost: 1 - alignment});
    }
  }
  pair(junctionPairs);

  const gapPairs: {a: number; b: number; cost: number}[] = [];
  const radius = Math.ceil(MAXIMUM_GAP / grid.cellSize);
  const freeEnds = (ends: number[]) => ends.length === 1 || (ends.length === 2 && paths[ends[0] >> 1].length === 1);
  for (const [cell, ends] of byCell) {
    const x = cell % grid.width;
    const y = Math.floor(cell / grid.width);
    for (const a of ends) {
      if (paired[a] !== -1 || !freeEnds(ends)) continue;
      const p = mapCellCentre(grid, cell);
      for (let row = Math.max(0, y - radius); row <= Math.min(grid.height - 1, y + radius); row++) {
        for (let column = Math.max(0, x - radius); column <= Math.min(grid.width - 1, x + radius); column++) {
          const otherCell = row * grid.width + column;
          const next = byCell.get(otherCell);
          if (!next || !freeEnds(next) || cell === otherCell) continue;
          const q = mapCellCentre(grid, otherCell);
          const dx = q[0] - p[0];
          const dy = q[1] - p[1];
          const distance = Math.hypot(dx, dy);
          if (distance > MAXIMUM_GAP) continue;
          const fromAlignment = dot(directions[a], [dx / distance, dy / distance]);
          if (fromAlignment < MINIMUM_ALIGNMENT) continue;
          const steps = Math.ceil(distance / (grid.cellSize * 0.5));
          let supported = true;
          for (let s = 1; s < steps && supported; s++) {
            supported = Boolean(bridgeAllowed[mapCell(grid, p[0] + dx * s / steps, p[1] + dy * s / steps)]);
          }
          if (!supported) continue;
          for (const b of next) {
            if (a >= b || paired[b] !== -1 || (a >> 1) === (b >> 1)) continue;
            const alignment = Math.min(fromAlignment, dot(directions[b], [-dx / distance, -dy / distance]));
            if (alignment >= MINIMUM_ALIGNMENT) gapPairs.push({a, b, cost: distance + 0.5 * (1 - alignment)});
          }
        }
      }
    }
  }
  pair(gapPairs);

  const visited = new Uint8Array(paths.length);
  const joined: MapXY[][] = [];
  function walk(start: number) {
    const result: MapXY[] = [];
    let end = start;
    let terminal = start;
    do {
      const i = end >> 1;
      if (visited[i]) break;
      visited[i] = 1;
      const oriented = end % 2 ? [...points[i]].reverse() : points[i];
      const last = result.at(-1);
      const begin = last && last[0] === oriented[0][0] && last[1] === oriented[0][1] ? 1 : 0;
      for (let j = begin; j < oriented.length; j++) result.push(oriented[j]);
      terminal = end ^ 1;
      end = paired[terminal];
    } while (end !== -1);
    if (end === start) {
      const first = result[0];
      const last = result[result.length - 1];
      if (first[0] !== last[0] || first[1] !== last[1]) result.push(first);
    }
    const degree = (end: number) => {
      const path = paths[end >> 1];
      return path.length === 1 ? 1 : byCell.get(end % 2 ? path.at(-1)! : path[0])!.length;
    };
    const spur = (degree(start) >= 3 && degree(terminal) === 1) || (degree(terminal) >= 3 && degree(start) === 1);
    if (result.length >= 2 && (!pruneSpurs || !spur || pathLength(result) > MAXIMUM_SPUR_LENGTH)) joined.push(result);
  }
  for (let end = 0; end < paired.length; end++) {
    if (paired[end] === -1 && !visited[end >> 1]) walk(end);
  }
  for (let i = 0; i < paths.length; i++) if (!visited[i]) walk(2 * i);
  return joined;
}

/** A singleton needs two nearby cells within one narrow line corridor. Its axis is used only
 * to seek a mutually aligned bridge. A point that gains no edge still has no line length. */
export function isolatedPaintTangents(
  grid: OnlineMapGrid, skeleton: Uint32Array, untraced: Uint32Array
): Map<number, MapXY> {
  const tangents = new Map<number, MapXY>();
  const {width, height, cellSize} = grid;
  const radius = Math.ceil(MAXIMUM_GAP / cellSize);
  for (let cell = 0; cell < untraced.length; cell++) {
    if (!untraced[cell]) continue;
    const x = cell % width;
    const y = Math.floor(cell / width);
    const neighbours: MapXY[] = [];
    for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
      if ((!dx && !dy) || x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height) continue;
      if (skeleton[cell + dy * width + dx] && Math.hypot(dx, dy) * cellSize <= MAXIMUM_GAP) {
        neighbours.push([dx * cellSize, dy * cellSize]);
      }
    }
    let bestScore = -Infinity;
    for (const axis of STRIPE_AXES) {
      let lo = 0;
      let hi = 0;
      let count = 0;
      let residual = 0;
      for (const [dx, dy] of neighbours) {
        const across = Math.abs(dx * axis[1] - dy * axis[0]);
        if (across > 0.15) continue;
        const along = dx * axis[0] + dy * axis[1];
        lo = Math.min(lo, along);
        hi = Math.max(hi, along);
        residual += across;
        count++;
      }
      if (count < 2 || hi - lo < 0.4) continue;
      const score = hi - lo - 2 * residual / count;
      if (score > bestScore) {
        bestScore = score;
        tangents.set(cell, axis);
      }
    }
  }
  return tangents;
}

/** Recover a narrow run whose quantised steps gave its short traces inconsistent endpoint
 * tangents. Gather aligned skeleton centres over a longer window, then keep one run for each
 * set of such centres. This gives isolated cells a second way into supported line geometry. */
export function bridgeSparseStripes(
  grid: OnlineMapGrid, skeleton: Uint32Array, corridor: Uint32Array, centroids?: Float32Array
): MapXY[][] {
  const {width, height, cellSize} = grid;
  const halfSpan = 2.1;
  const radius = Math.ceil(halfSpan / cellSize);
  // The near-range paint peaks span about 0.15 m per bar. Leave room for the angular
  // spacing of the sampled axes when comparing positions within a bar.
  const lateralTolerance = centroids ? 0.19 : 0.17;
  const candidates: {cells: number[]; score: number}[] = [];
  for (let seed = 0; seed < skeleton.length; seed++) {
    if (!skeleton[seed]) continue;
    const x = seed % width;
    const y = Math.floor(seed / width);
    const [seedX, seedY] = paintPosition(grid, seed, centroids);
    const nearby: {cell: number; x: number; y: number}[] = [];
    for (let row = Math.max(0, y - radius); row <= Math.min(height - 1, y + radius); row++) {
      for (let col = Math.max(0, x - radius); col <= Math.min(width - 1, x + radius); col++) {
        const cell = row * width + col;
        if (!skeleton[cell]) continue;
        const [sx, sy] = paintPosition(grid, cell, centroids);
        nearby.push({cell, x: sx - seedX, y: sy - seedY});
      }
    }
    if (nearby.length < 5) continue;
    let best: {cells: number[]; score: number} | undefined;
    for (const [dx, dy] of STRIPE_AXES) {
      const along: {cell: number; t: number; error: number}[] = [];
      for (const p of nearby) {
        const t = p.x * dx + p.y * dy;
        const error = Math.abs(p.x * dy - p.y * dx);
        if (Math.abs(t) <= halfSpan && error <= lateralTolerance) along.push({cell: p.cell, t, error});
      }
      if (along.length < 5) continue;
      along.sort((a, b) => a.t - b.t);
      const pivot = along.findIndex(p => p.cell === seed);
      let first = pivot;
      let last = pivot;
      // Check the corridor more densely than its cell size. This prevents a connection
      // over a curb or across a missing patch that is wider than one scan ring.
      function supported(from: number, to: number): boolean {
        if (along[to].t - along[from].t > 1.15) return false;
        const [ax, ay] = mapCellCentre(grid, along[from].cell);
        const [bx, by] = mapCellCentre(grid, along[to].cell);
        const pieces = Math.ceil(Math.hypot(bx - ax, by - ay) / (0.5 * cellSize));
        for (let p = 1; p < pieces; p++) {
          if (!corridor[mapCell(grid, ax + (bx - ax) * p / pieces, ay + (by - ay) * p / pieces)]) return false;
        }
        return true;
      }
      while (first > 0 && supported(first - 1, first)) first--;
      while (last + 1 < along.length && supported(last, last + 1)) last++;
      const span = along[last].t - along[first].t;
      if (last - first < 4 || span + cellSize < 1.5) continue;
      const run = along.slice(first, last + 1);
      const score = span + 0.1 * run.length - run.reduce((sum, p) => sum + p.error, 0) / run.length;
      if (!best || score > best.score) best = {cells: run.map(p => p.cell), score};
    }
    if (best) candidates.push(best);
  }
  const covered = new Uint8Array(skeleton.length);
  const paths: MapXY[][] = [];
  candidates.sort((a, b) => b.score - a.score);
  for (const {cells} of candidates) {
    if (cells.filter(cell => !covered[cell]).length < 3) continue;
    for (const cell of cells) covered[cell] = 1;
    paths.push(cells.map(cell => mapCellCentre(grid, cell)));
  }
  return paths;
}

/** Estimate the stroke width from the median transverse span of its paint cross-sections.
 * Fit the actual bright-return centroids when available, and allow for the unsampled paint
 * footprint. Use two staggered section origins so a pair of taps cannot straddle every bin. */
export function filterStripeComponents(
  grid: OnlineMapGrid, paths: readonly MapXY[][], paint: Uint32Array, centroids?: Float32Array, corridor?: Uint32Array
): {lines: MapXY[][]; mask: Uint32Array} {
  const mask = new Uint32Array(paint.length);
  const lines: MapXY[][] = [];
  // Prefer the full stripe when short and long proposals overlap. A later proposal can
  // still extend the reconstruction when it contributes several independent paint cells.
  const ordered = paths.map(path => ({path, length: pathLength(path)})).sort((a, b) => b.length - a.length);
  for (const {path} of ordered) {
    const support = new Set<number>();
    for (const [x, y] of path) {
      const cell = mapCell(grid, x, y);
      const row = Math.floor(cell / grid.width);
      const col = cell % grid.width;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const q = cell + dy * grid.width + dx;
        if (col + dx >= 0 && col + dx < grid.width && row + dy >= 0 && row + dy < grid.height && paint[q]) support.add(q);
      }
    }
    if (support.size < 3) continue;
    // Do not reject a whole stripe for overlapping an earlier proposal. Shared line
    // intervals are trimmed after validation without discarding its supported extension.
    const fitted = centroids ? path.map(([x, y]) => paintPosition(grid, mapCell(grid, x, y), centroids)) : path;
    let xMean = 0;
    let yMean = 0;
    for (const [x, y] of fitted) {
      xMean += x / fitted.length;
      yMean += y / fitted.length;
    }
    let xx = 0;
    let yy = 0;
    let xy = 0;
    for (const [x, y] of fitted) {
      xx += (x - xMean) ** 2;
      yy += (y - yMean) ** 2;
      xy += (x - xMean) * (y - yMean);
    }
    const theta = 0.5 * Math.atan2(2 * xy, xx - yy);
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    let first = Infinity;
    let last = -Infinity;
    const traceAcross: number[] = [];
    for (const [x, y] of fitted) {
      const along = cos * (x - xMean) + sin * (y - yMean);
      first = Math.min(first, along);
      last = Math.max(last, along);
      traceAcross.push(-sin * (x - xMean) + cos * (y - yMean));
    }
    const length = last - first + grid.cellSize;
    if (length < 1.5) continue;
    const sections = [new Map<number, {min: number; max: number}>(), new Map<number, {min: number; max: number}>()];
    for (const cell of support) {
      const [x, y] = paintPosition(grid, cell, centroids);
      const along = cos * (x - xMean) + sin * (y - yMean);
      const across = -sin * (x - xMean) + cos * (y - yMean);
      for (const [phase, slices] of sections.entries()) {
        const slice = Math.floor((along - first + phase * grid.cellSize) / (2 * grid.cellSize));
        const section = slices.get(slice);
        if (section) {
          section.min = Math.min(section.min, across);
          section.max = Math.max(section.max, across);
        } else {
          slices.set(slice, {min: across, max: across});
        }
      }
    }
    const widths = sections.flatMap(slices => [...slices.values()].map(s => s.max - s.min)).sort((a, b) => a - b);
    traceAcross.sort((a, b) => a - b);
    const trim = Math.floor(0.1 * traceAcross.length);
    const drift = traceAcross[traceAcross.length - trim - 1] - traceAcross[trim];
    // A centroid represents several returns, not a whole cell. A nominal 12 cm footprint
    // and 6 cm of tolerance reflect the mirror's ~15 cm painted bars and incidence spread.
    const footprint = centroids ? 0.12 : grid.cellSize;
    const uncertainty = centroids ? 0.06 : 0;
    const width = Math.max(drift, widths[widths.length >> 1]) + footprint;
    if (width > 0.45 + uncertainty || length < 4 * (width - uncertainty)) continue;
    // A link tested at cell centres can leave the corridor after the sub-cell fit.
    const pieces = corridor ? splitAtExcludedLinks(fitted, grid, corridor) : [fitted];
    if (!pieces.length) continue;
    for (const piece of pieces) lines.push(piece);
    for (const cell of support) mask[cell] = 1;
  }
  const trimmed = trimRepeatedSegments(lines);
  return {lines: corridor ? trimmed.flatMap(path => splitAtExcludedLinks(path, grid, corridor)) : trimmed, mask};
}

function publishNetwork(
  resources: GPUResources, byKind: ReadonlyMap<LineKind, MapXY[][]>, grid: OnlineMapGrid, markingCorridor: Uint32Array
) {
  const vertices: number[] = [];
  const offsets = [0];
  const kinds: number[] = [];
  const endpoints: number[] = [];
  const nodePositions: number[] = [];
  const lines: OnlineMapPolyline[] = [];
  for (const [kind, paths] of byKind) {
    const nodeRows = new Map<string, number>();
    function nodeAt(point: MapXY): number {
      const key = topologyKey(point);
      const existing = nodeRows.get(key);
      if (existing !== undefined) return existing;
      const row = nodePositions.length / 2;
      nodePositions.push(point[0], point[1]);
      nodeRows.set(key, row);
      return row;
    }
    const split = splitAtJunctions(trimRepeatedSegments(paths));
    // Trimming can move an attachment. Check again at the precision used by the scene buffers.
    const published = kind === ONLINE_MAP_LINE_KIND.marking
      ? split.flatMap(path => splitAtExcludedLinks(path.map(([x, y]): MapXY => [Math.fround(x), Math.fround(y)]), grid, markingCorridor))
      : split;
    for (const path of published) {
      const nodes = [nodeAt(path[0]), nodeAt(path[path.length - 1])] as const;
      lines.push({kind, path, nodes});
      for (const [x, y] of path) vertices.push(x, y);
      offsets.push(vertices.length / 2);
      kinds.push(kind);
      endpoints.push(...nodes);
    }
  }
  const edgeCount = kinds.length;
  const nodeCount = nodePositions.length / 2;
  const columns: OnlineMapVectorColumns = {
    vertices: resources.column('online-map-line-vertices', 'float32x2', Math.max(1, vertices.length / 2),
      Float32Array.from(vertices.length ? vertices : [0, 0]), Buffer.VERTEX),
    offsets: resources.column('online-map-line-offsets', 'uint32', edgeCount + 1, Uint32Array.from(offsets)),
    kinds: resources.column('online-map-line-kinds', 'uint32', Math.max(1, edgeCount), Uint32Array.from(kinds.length ? kinds : [0])),
    endpoints: resources.column('online-map-line-endpoints', 'uint32', Math.max(2, endpoints.length), Uint32Array.from(endpoints.length ? endpoints : [0, 0])),
    nodes: resources.column('online-map-line-nodes', 'float32x2', Math.max(1, nodeCount), Float32Array.from(nodeCount ? nodePositions : [0, 0]), Buffer.VERTEX),
    edgeCount, nodeCount
  };
  return {columns, lines};
}

/** Owns the baked network columns between extractions. Scratch graphs only live during bake. */
export async function vectoriseOnlineMap(
  device: Device, grid: OnlineMapGrid, marking: Uint32Array, curb: Uint32Array,
  markingCorridor: Uint32Array, curbCorridor: Uint32Array, markingCandidates: Uint32Array, centroids?: Float32Array
): Promise<{
  resources: GPUResources;
  columns: OnlineMapVectorColumns;
  lines: OnlineMapPolyline[];
  tracedMarkings: MapXY[][];
  linkedMarkings: MapXY[][];
  tracedVertices: Uint32Array;
  isolatedCells: number;
  linkedSingletons: number;
  markingMask: Uint32Array;
  converged: boolean;
}> {
  const vertices: number[] = [];
  const offsets = [0];
  const kinds: LineKind[] = [];
  const markingTraces = traceSkeleton(marking, grid.width, grid.height);
  const tracedMarkings = markingTraces.map(path => path.map(cell => mapCellCentre(grid, cell)));
  const tracedVertices = new Uint32Array(marking.length);
  for (const trace of markingTraces) for (const cell of trace) tracedVertices[cell] = 1;
  let isolatedCells = 0;
  const isolated = Uint32Array.from(marking, (value, i) => {
    const orphan = Number(value !== 0 && tracedVertices[i] === 0);
    isolatedCells += orphan;
    return orphan;
  });
  const singletons = isolatedPaintTangents(grid, marking, isolated);
  const joined = joinSkeletonPaths([...markingTraces, ...Array.from(singletons.keys(), cell => [cell])], grid, markingCorridor, singletons, false);
  const sparse = bridgeSparseStripes(grid, marking, markingCorridor, centroids);
  const linkedMarkings = [...joined, ...sparse];
  const recovered = new Set<number>();
  for (const path of linkedMarkings) for (const [x, y] of path) {
    const cell = mapCell(grid, x, y);
    if (isolated[cell]) recovered.add(cell);
  }
  const stripeComponents = filterStripeComponents(grid, linkedMarkings, markingCandidates, centroids, markingCorridor);
  const diagnostics = {tracedMarkings, linkedMarkings: trimRepeatedSegments(linkedMarkings), tracedVertices, isolatedCells,
    linkedSingletons: recovered.size, markingMask: stripeComponents.mask};
  const curbTraces = traceSkeleton(curb, grid.width, grid.height);
  for (const [paths, kind] of [
    [stripeComponents.lines, ONLINE_MAP_LINE_KIND.marking],
    [trimRepeatedSegments(joinSkeletonPaths(curbTraces, grid, curbCorridor)), ONLINE_MAP_LINE_KIND.curb]
  ] as const) {
    for (const path of splitAtJunctions(paths)) {
      for (const [x, y] of path) vertices.push(x, y);
      offsets.push(vertices.length / 2);
      kinds.push(kind);
    }
  }

  const resources = new GPUResources(device);
  const scratch = new GPUResources(device);
  try {
    const count = vertices.length / 2;
    const edgeCount = kinds.length;
    const byKind = new Map<LineKind, MapXY[][]>();
    if (!edgeCount) return {resources, ...publishNetwork(resources, byKind, grid, markingCorridor), ...diagnostics, converged: true};

    const graph = new StageGraph(device, {id: 'online-map-simplify'});
    const rawVertices = Float32Array.from(vertices);
    const positions = scratch.column('online-map-traced-vertices', 'float32x2', count, rawVertices);
    const lineOffsets = scratch.column('online-map-traced-offsets', 'uint32', offsets.length, Uint32Array.from(offsets));
    const parameterValues = getGPULineSimplificationParameterValues({tolerance: SIMPLIFICATION_TOLERANCE});
    const parameters = scratch.column('online-map-simplification-settings', 'float32', parameterValues.length, parameterValues);
    const importance = scratch.column('online-map-douglas-peucker-importance', 'float32', count);
    const ids = scratch.column('online-map-kept-vertices', 'uint32', count);
    const kept = scratch.column('online-map-kept-count', 'uint32', 1);
    const overflow = scratch.column('online-map-line-overflow', 'uint32', 1);
    const starts = scratch.column('online-map-simplified-starts', 'uint32', edgeCount);
    const convergence = scratch.column('online-map-lines-converged', 'uint32', 1);
    graph.add(new GPULineSimplification({
      positions: graph.view(positions), lineOffsets: graph.view(lineOffsets), parameters: graph.view(parameters),
      importance: graph.view(importance), maximumIterations: 64, finishSpanLimit: 64,
      output: {
        ids: graph.view(ids), lineStarts: graph.view(starts),
        status: {count: graph.view(kept), overflow: graph.view(overflow), converged: graph.view(convergence)}
      }
    }));
    scratch.submit(scratch.compile(graph), 'online-map-simplify');
    const [selected, lineStarts, vertexCount, status] = await Promise.all([
      readColumn(ids), readColumn(starts), readColumn(kept), readColumn(convergence)
    ]);
    const vertexAt = (row: number): MapXY => [rawVertices[2 * row], rawVertices[2 * row + 1]];
    for (const [line, kind] of kinds.entries()) {
      const retained: number[] = [];
      const end = line + 1 === edgeCount ? vertexCount.getUint32(0, true) : lineStarts.getUint32(4 * (line + 1), true);
      for (let row = lineStarts.getUint32(4 * line, true); row < end; row++) {
        retained.push(selected.getUint32(4 * row, true));
      }
      let path: MapXY[];
      if (kind === ONLINE_MAP_LINE_KIND.marking) {
        const first = offsets[line];
        const original = Array.from({length: offsets[line + 1] - first}, (_, i) => vertexAt(first + i));
        path = restoreCorridorVertices(original, retained.map(id => id - first), grid, markingCorridor);
      } else {
        path = retained.map(vertexAt);
      }
      const paths = byKind.get(kind) ?? [];
      paths.push(path);
      byKind.set(kind, paths);
    }
    // Simplification can make previously offset segments coincide. Publish and score the
    // same trimmed, junction-split geometry, including any such newly shared intervals.
    return {resources, ...publishNetwork(resources, byKind, grid, markingCorridor), ...diagnostics, converged: status.getUint32(0, true) !== 0};
  } catch (error) {
    resources.destroy();
    throw error;
  } finally {
    scratch.destroy();
  }
}
