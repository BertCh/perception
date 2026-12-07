// Planar agreement with the HD map, evaluated over the observed ground raster. All distances
// are in metres. The nearest-neighbour searches below keep the continuous resampled coordinates.

import {mapCell, mapCellCentre, rasterSegmentCuts, type MapXY, type MapXYZ, type OnlineMapGrid} from './online-map-grid';

export const SAMPLE_SPACING = 0.1;
export const CHAMFER_CAP = 1;
export type MapSample = {point: MapXY; weight: number};

function along(a: MapXY, b: MapXY, t: number): MapXY {
  return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
}

/** Clips to the union of observed half-open raster cells. A gap ends the current polyline. */
export function clipToObserved(
  paths: readonly (readonly MapXY[])[], grid: OnlineMapGrid, observed: Uint32Array
): MapXY[][] {
  const clipped: MapXY[][] = [];
  for (const path of paths) {
    let current: MapXY[] | undefined;
    for (let i = 1; i < path.length; i++) {
      const a = path[i - 1];
      const b = path[i];
      if (a[0] === b[0] && a[1] === b[1]) continue;
      const cuts = rasterSegmentCuts(grid, a, b);
      if (cuts[0] !== 0) current = undefined;
      for (let k = 1; k < cuts.length; k++) {
        const t0 = cuts[k - 1];
        const t1 = cuts[k];
        if (t1 - t0 < 1e-12) continue;
        const [x, y] = along(a, b, (t0 + t1) / 2);
        if (!observed[mapCell(grid, x, y)]) {
          current = undefined;
          continue;
        }
        if (!current) {
          current = [along(a, b, t0)];
          clipped.push(current);
        }
        current.push(along(a, b, t1));
      }
      if (cuts.at(-1) !== 1) current = undefined;
    }
  }
  return clipped;
}

/** Uniform arclength samples at interval midpoints, with spacing at most 0.1 m per fragment. */
export function sampleObservedLines(
  paths: readonly (readonly MapXY[])[], grid: OnlineMapGrid, observed: Uint32Array
): MapSample[] {
  const points: MapSample[] = [];
  for (const path of clipToObserved(paths, grid, observed)) {
    const lengths = [0];
    for (let i = 1; i < path.length; i++) {
      lengths.push(lengths[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
    }
    const length = lengths[lengths.length - 1];
    const count = Math.ceil(length / SAMPLE_SPACING - 1e-10);
    let i = 1;
    for (let s = 0; s < count; s++) {
      const offset = ((s + 0.5) / count) * length;
      while (lengths[i] < offset) i++;
      points.push({
        point: along(path[i - 1], path[i], (offset - lengths[i - 1]) / (lengths[i] - lengths[i - 1])),
        weight: length / count
      });
    }
  }
  return points;
}

type NearestNode = {point: MapXY; left?: NearestNode; right?: NearestNode};

function buildTree(points: MapXY[], axis: 0 | 1): NearestNode | undefined {
  if (!points.length) return undefined;
  points.sort((a, b) => a[axis] - b[axis]);
  const middle = points.length >> 1;
  const next = axis === 0 ? 1 : 0;
  return {
    point: points[middle],
    left: buildTree(points.slice(0, middle), next),
    right: buildTree(points.slice(middle + 1), next)
  };
}

function nearestSquared(point: MapXY, node: NearestNode | undefined, axis: 0 | 1, best: number): number {
  if (!node) return best;
  const offset = point[axis] - node.point[axis];
  const next = axis === 0 ? 1 : 0;
  const near = offset < 0 ? node.left : node.right;
  const far = offset < 0 ? node.right : node.left;
  const distance = (point[0] - node.point[0]) ** 2 + (point[1] - node.point[1]) ** 2;
  const bound = nearestSquared(point, near, next, Math.min(distance, best));
  return offset ** 2 < bound ? nearestSquared(point, far, next, bound) : bound;
}

function nearestDistances(from: readonly MapXY[], to: readonly MapXY[]): number[] {
  const root = buildTree([...to], 0);
  return from.map(point => Math.sqrt(nearestSquared(point, root, 0, Infinity)));
}

const mean = (values: readonly number[]): number => values.reduce((sum, value) => sum + value, 0) / values.length;
const totalWeight = (samples: readonly MapSample[]) => samples.reduce((sum, {weight}) => sum + weight, 0);

/** Cell-centre diagnostics give each occupied square equal weight. */
export function maskSamples(grid: OnlineMapGrid, mask: Uint32Array, observed: Uint32Array): MapSample[] {
  const samples: MapSample[] = [];
  for (let cell = 0; cell < mask.length; cell++) {
    if (mask[cell] && observed[cell]) {
      samples.push({point: mapCellCentre(grid, cell), weight: 1});
    }
  }
  return samples;
}

function directedDistances(from: readonly MapSample[], to: readonly MapSample[]) {
  const distances = nearestDistances(from.map(s => s.point), to.map(s => s.point));
  const weight = totalWeight(from);
  return {
    samples: from.length, distances,
    statistic: (value: (distance: number) => number) =>
      distances.reduce((sum, distance, i) => sum + from[i].weight * value(distance), 0) / weight
  };
}

function median(values: number[]): number {
  if (!values.length) return NaN;
  values.sort((a, b) => a - b);
  return (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2;
}

/** Symmetric mean of the two directed mean NN distances. Capped Chamfer caps each NN at 1 m.
 * Directed means and hit rates weight each sample by its represented arclength (or by unit
 * weight for raster-centre diagnostics). The distance gates are inclusive.
 * With an empty source set the directed statistic is NaN, with an empty target all distances are infinite.
 * The symmetric quantities require both sample sets; report sample counts alongside them. */
export function scoreMarkings(predicted: readonly MapSample[], reference: readonly MapSample[]) {
  const forward = directedDistances(predicted, reference);
  const backward = directedDistances(reference, predicted);
  const cap = (distance: number) => Math.min(distance, CHAMFER_CAP);
  const halfMetre = (distance: number) => Number(distance <= 0.5);
  const metre = (distance: number) => Number(distance <= 1);
  return {
    predictedSamples: forward.samples, referenceSamples: backward.samples,
    chamfer: (forward.statistic(d => d) + backward.statistic(d => d)) / 2,
    truncatedChamfer: (forward.statistic(cap) + backward.statistic(cap)) / 2,
    precisionHalfMetre: forward.statistic(halfMetre), recallHalfMetre: backward.statistic(halfMetre),
    precisionOneMetre: forward.statistic(metre), recallOneMetre: backward.statistic(metre)
  };
}

/** Median directed NN distance from curb cell centres to boundary samples. Boundary recall
 * counts the fraction of boundary samples within each inclusive gate of a detected curb centre. */
export function scoreCurbs(curbCentres: readonly MapSample[], boundary: readonly MapSample[]) {
  const reverse = directedDistances(boundary, curbCentres);
  return {
    curbCells: curbCentres.length,
    boundarySamples: boundary.length,
    medianCurbToBoundary: median(directedDistances(curbCentres, boundary).distances),
    recallHalfMetre: reverse.statistic(d => Number(d <= 0.5)),
    recallOneMetre: reverse.statistic(d => Number(d <= 1))
  };
}

/** Samples the containing cell at each observed reference vertex. Bias is mean reconstructed z
 * minus reference z. The median uses absolute per-vertex errors. Both are in metres. */
export function scoreElevation(
  vertices: readonly MapXYZ[], elevation: Float32Array, observed: Uint32Array, grid: OnlineMapGrid
) {
  const errors: number[] = [];
  let inGrid = 0;
  for (const [x, y, z] of vertices) {
    const cell = mapCell(grid, x, y);
    if (cell >= 0) inGrid++;
    if (observed[cell]) errors.push(elevation[cell] - z);
  }
  return {archiveVertices: vertices.length, inGrid, vertices: errors.length, medianAbsoluteError: median(errors.map(Math.abs)), bias: mean(errors)};
}

/** Intersection divided by union of binary masks on observed cells. NaN for an empty union. */
export function scoreMaskIoU(prediction: Uint32Array, reference: Uint32Array, observed: Uint32Array) {
  let intersection = 0;
  let union = 0;
  let predictedCells = 0;
  let referenceCells = 0;
  for (let cell = 0; cell < observed.length; cell++) {
    if (!observed[cell]) continue;
    const predicted = prediction[cell] !== 0;
    const expected = reference[cell] !== 0;
    intersection += Number(predicted && expected);
    union += Number(predicted || expected);
    predictedCells += Number(predicted);
    referenceCells += Number(expected);
  }
  return {iou: intersection / union, intersection, union, predictedCells, referenceCells};
}
