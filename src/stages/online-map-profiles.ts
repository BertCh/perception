// The replay's CPU cross-sections. References are used here to locate transects for measurement.
// Reconstruction consumes neither the profiles nor their reference geometry.

import type {LidarSweep} from '../argoverse/log';
import {mapCell, type MapXY, type OnlineMapGrid} from './online-map-grid';
import {
  INTENSITY_BUCKET_COUNT, INTENSITY_RANGE_BIN, LASER_BACKGROUND_SUPPORT,
  ONLINE_MAP_LASER_COUNT, RANGE_BACKGROUND_SUPPORT
} from './online-map-lidar';
import {dissolveDrivableBoundaries, type OnlineMapReference} from './online-map-reference';

const LIMIT = 2.5;
const BIN = 0.05;
const BINS = Math.round(2 * LIMIT / BIN);
const RANGE_BANDS = ['0–10 m', '10–20 m', '20–25 m'];
const RINGS = 25 / INTENSITY_RANGE_BIN;
const BEAM_ROWS = RINGS * ONLINE_MAP_LASER_COUNT;
const NO_BACKGROUND = 256;
const ringAt = (distance: number) => Math.min(RINGS - 1, Math.floor(distance / INTENSITY_RANGE_BIN));

/** Mirrors the GPU's exact ring and beam support rules, using one CPU bin per four codes. */
function backgroundForSweep(
  sweep: LidarSweep, mask: Uint32Array, count: number, history: Uint32Array, laserNumbers?: Uint8Array
) {
  const histogram = new Uint32Array(RINGS * INTENSITY_BUCKET_COUNT);
  const totals = new Uint32Array(RINGS);
  for (let i = 0; i < count; i++) {
    if (mask[i] === 0 || !Number.isFinite(sweep.positions[3 * i + 2])) continue;
    const range = Math.hypot(sweep.positions[3 * i], sweep.positions[3 * i + 1]);
    if (!(range <= 25)) continue;
    const ring = ringAt(range);
    const bucket = sweep.intensities[i] >> 2;
    histogram[ring * INTENSITY_BUCKET_COUNT + bucket]++;
    const laser = laserNumbers?.[i];
    if (laser !== undefined && laser < ONLINE_MAP_LASER_COUNT) {
      history[(laser * RINGS + ring) * INTENSITY_BUCKET_COUNT + bucket]++;
    }
    totals[ring]++;
  }

  function median(bins: Uint32Array, row: number, total: number): number {
    let sum = 0;
    for (let bucket = 0; bucket < INTENSITY_BUCKET_COUNT; bucket++) {
      sum += bins[row * INTENSITY_BUCKET_COUNT + bucket];
      if (sum > total / 2) return bucket * 4 + 2;
    }
    return NO_BACKGROUND;
  }

  const rangeMedians = Uint32Array.from(totals, (_, ring) => {
    let nearest = -1;
    for (let i = 0; i < RINGS; i++) {
      if (totals[i] < RANGE_BACKGROUND_SUPPORT || (nearest >= 0 && Math.abs(i - ring) >= Math.abs(nearest - ring))) continue;
      nearest = i;
    }
    return nearest < 0 ? NO_BACKGROUND : median(histogram, nearest, totals[nearest]);
  });
  const beamMedians = new Uint32Array(BEAM_ROWS).fill(NO_BACKGROUND);
  if (laserNumbers) {
    for (let row = 0; row < BEAM_ROWS; row++) {
      let total = 0;
      for (let k = 0; k < INTENSITY_BUCKET_COUNT; k++) total += history[row * INTENSITY_BUCKET_COUNT + k];
      if (total >= LASER_BACKGROUND_SUPPORT) beamMedians[row] = median(history, row, total);
    }
  }
  return {rangeMedians, beamMedians};
}

type Segment = {x: number; y: number; dx: number; dy: number; nx: number; ny: number; length: number; first: number; steps: number};
type Station = {x: number; y: number; nx: number; ny: number};
type Hit = {station: number; refCell: number; bin: number};

class Transects {
  readonly stations: Station[] = [];
  private readonly grid: OnlineMapGrid;
  private readonly index = new Map<number, Segment[]>();

  constructor(grid: OnlineMapGrid, paths: readonly (readonly MapXY[])[]) {
    this.grid = grid;
    for (const path of paths) for (let i = 1; i < path.length; i++) {
      const [x, y] = path[i - 1];
      const [u, v] = path[i];
      const length = Math.hypot(u - x, v - y);
      if (length === 0) continue;
      const dx = (u - x) / length;
      const dy = (v - y) / length;
      const left = Math.max(0, Math.floor((Math.min(x, u) - LIMIT - grid.origin[0]) / grid.cellSize));
      const right = Math.min(grid.width - 1, Math.floor((Math.max(x, u) + LIMIT - grid.origin[0]) / grid.cellSize));
      const bottom = Math.max(0, Math.floor((Math.min(y, v) - LIMIT - grid.origin[1]) / grid.cellSize));
      const top = Math.min(grid.height - 1, Math.floor((Math.max(y, v) + LIMIT - grid.origin[1]) / grid.cellSize));
      if (right < left || top < bottom) continue;
      const segment: Segment = {x, y, dx, dy, nx: dy, ny: -dx, length, first: this.stations.length, steps: Math.ceil(length / grid.cellSize)};
      for (let j = 0; j <= segment.steps; j++) {
        const along = j * length / segment.steps;
        this.stations.push({x: x + along * dx, y: y + along * dy, nx: dy, ny: -dx});
      }
      for (let row = bottom; row <= top; row++) for (let column = left; column <= right; column++) {
        const cell = row * grid.width + column;
        const segments = this.index.get(cell);
        if (segments) segments.push(segment);
        else this.index.set(cell, [segment]);
      }
    }
  }

  /** Closest perpendicular projection onto a segment interior. Each return is counted once. */
  at(cell: number, x: number, y: number): Hit | undefined {
    const candidates = this.index.get(cell);
    if (!candidates) return undefined;
    let distance = LIMIT;
    let hit: Hit | undefined;
    for (const s of candidates) {
      const u = x - s.x;
      const v = y - s.y;
      const along = u * s.dx + v * s.dy;
      const signed = u * s.nx + v * s.ny;
      if (along < 0 || along > s.length || Math.abs(signed) >= distance) continue;
      const refCell = mapCell(this.grid, s.x + along * s.dx, s.y + along * s.dy);
      if (refCell < 0) continue;
      distance = Math.abs(signed);
      hit = {station: s.first + Math.round(along * s.steps / s.length), refCell, bin: Math.floor((signed + LIMIT) / BIN)};
    }
    return hit;
  }
}

export type OnlineMapCrossSections = {
  intensity: {offsetMetres: number; ranges: {
    range: string;
    returns: number;
    beamCalibratedReturns: number;
    meanNormalised: number | null;
    meanRangeNormalised: number | null;
    normalisedStdDev: number | null;
    rangeNormalisedStdDev: number | null;
    meanRaw: number | null;
  }[]}[];
  elevation: {offsetMetres: number; returns: number; meanRoadRelativeMetres: number | null}[];
};

function paintTotals() {
  return {count: 0, calibrated: 0, raw: 0, range: 0, normalised: 0, rangeSquares: 0, normalisedSquares: 0};
}

export class OnlineMapProfiles {
  private readonly grid: OnlineMapGrid;
  private readonly paint: Transects;
  private readonly curbs: Transects;
  private readonly paintSums = new Map<number, ReturnType<typeof paintTotals>>();
  private readonly curbSums = new Map<number, {count: number; z: number}>();
  private readonly laserHistogram = new Uint32Array(BEAM_ROWS * INTENSITY_BUCKET_COUNT);

  constructor(grid: OnlineMapGrid, reference: OnlineMapReference) {
    this.grid = grid;
    this.paint = new Transects(grid, reference.paintedBoundaries.map(line => line.path));
    this.curbs = new Transects(grid, dissolveDrivableBoundaries(reference.drivableBoundaries));
  }

  addSweep(sweep: LidarSweep, pose: ArrayLike<number>, ground: Uint32Array, laserNumbers?: Uint8Array): void {
    const count = Math.min(sweep.pointCount, ground.length);
    const {rangeMedians, beamMedians} = backgroundForSweep(sweep, ground, count, this.laserHistogram, laserNumbers);
    const p = Float32Array.from(pose);
    for (let i = 0; i < count; i++) {
      if (!ground[i]) continue;
      const ex = sweep.positions[3 * i];
      const ey = sweep.positions[3 * i + 1];
      const ez = sweep.positions[3 * i + 2];
      const range = Math.hypot(ex, ey);
      if (!(range <= 25) || !Number.isFinite(ez)) continue;
      const x = p[0] * ex + p[1] * ey + p[2] * ez + p[3];
      const y = p[4] * ex + p[5] * ey + p[6] * ez + p[7];
      const cell = mapCell(this.grid, x, y);
      if (cell < 0) continue;
      const paint = this.paint.at(cell, x, y);
      const ring = ringAt(range);
      const rangeMedian = rangeMedians[ring];
      if (paint && rangeMedian !== NO_BACKGROUND) {
        const rangeBand = range < 10 ? 0 : range < 20 ? 1 : 2;
        const key = BINS * (RANGE_BANDS.length * paint.refCell + rangeBand) + paint.bin;
        let sum = this.paintSums.get(key);
        if (!sum) this.paintSums.set(key, sum = paintTotals());
        const laser = laserNumbers?.[i];
        const beam = laser !== undefined && laser < ONLINE_MAP_LASER_COUNT ? beamMedians[laser * RINGS + ring] : NO_BACKGROUND;
        const rangeContrast = sweep.intensities[i] - rangeMedian;
        const contrast = beam === NO_BACKGROUND ? rangeContrast : sweep.intensities[i] - beam;
        sum.count++;
        sum.calibrated += Number(beam !== NO_BACKGROUND);
        sum.raw += sweep.intensities[i];
        sum.range += rangeContrast;
        sum.normalised += contrast;
        sum.rangeSquares += rangeContrast * rangeContrast;
        sum.normalisedSquares += contrast * contrast;
      }
      const edge = this.curbs.at(cell, x, y);
      if (edge) {
        const z = p[8] * ex + p[9] * ey + p[10] * ez + p[11];
        const key = BINS * edge.station + edge.bin;
        let sum = this.curbSums.get(key);
        if (!sum) this.curbSums.set(key, sum = {count: 0, z: 0});
        sum.count++;
        sum.z += z;
      }
    }
  }

  finish(observed: Uint32Array, elevation: Float32Array): OnlineMapCrossSections {
    const paint = Array.from({length: BINS * RANGE_BANDS.length}, paintTotals);
    for (const [key, sum] of this.paintSums) {
      if (!observed[Math.floor(key / paint.length)]) continue;
      const out = paint[key % paint.length];
      out.count += sum.count;
      out.calibrated += sum.calibrated;
      out.raw += sum.raw;
      out.range += sum.range;
      out.normalised += sum.normalised;
      out.rangeSquares += sum.rangeSquares;
      out.normalisedSquares += sum.normalisedSquares;
    }

    // Establish the road-side z separately per 20 cm station. Using the inside taps avoids
    // treating a drivable boundary vertex's map z as a measurement of the actual road.
    const baselines = this.curbs.stations.map(({x, y, nx, ny}) => {
      if (!observed[mapCell(this.grid, x, y)]) return NaN;
      const taps = new Set<number>();
      for (const distance of [0.45, 0.65, 0.85]) {
        const cell = mapCell(this.grid, x - nx * distance, y - ny * distance);
        if (observed[cell]) taps.add(cell);
      }
      const heights = [...taps].map(cell => elevation[cell]).sort((a, b) => a - b);
      if (heights.length < 2) return NaN;
      return (heights[Math.floor((heights.length - 1) / 2)] + heights[Math.floor(heights.length / 2)]) / 2;
    });
    const curb = Array.from({length: BINS}, () => ({count: 0, z: 0}));
    for (const [key, sum] of this.curbSums) {
      const baseline = baselines[Math.floor(key / BINS)];
      if (!Number.isFinite(baseline)) continue;
      const bin = curb[key % BINS];
      bin.count += sum.count;
      bin.z += sum.z - baseline * sum.count;
    }
    return {
      intensity: curb.map((_, i) => ({
        offsetMetres: Number(((i + 0.5) * BIN - LIMIT).toFixed(3)),
        ranges: RANGE_BANDS.map((range, r) => {
          const p = paint[r * BINS + i];
          const average = (sum: number) => p.count ? sum / p.count : null;
          const deviation = (sum: number, squares: number) => p.count ? Math.sqrt(Math.max(0, squares / p.count - (sum / p.count) ** 2)) : null;
          return {
            range, returns: p.count, beamCalibratedReturns: p.calibrated, meanRaw: average(p.raw),
            meanNormalised: average(p.normalised), meanRangeNormalised: average(p.range),
            normalisedStdDev: deviation(p.normalised, p.normalisedSquares),
            rangeNormalisedStdDev: deviation(p.range, p.rangeSquares)
          };
        })
      })),
      elevation: curb.map(({count, z}, i) => ({
        offsetMetres: Number(((i + 0.5) * BIN - LIMIT).toFixed(3)), returns: count, meanRoadRelativeMetres: count ? z / count : null
      }))
    };
  }
}
