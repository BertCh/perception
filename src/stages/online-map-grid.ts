// The fixed, north-going raster shared by reconstruction, reference rasterisation and scoring.

export type MapXY = readonly [number, number, ...number[]];
export type MapXYZ = readonly [number, number, number];
export type OnlineMapGrid = {origin: MapXY; cellSize: number; width: number; height: number};

/** A 0.2 m cell represents a 0.15 m paint stripe at roughly one cell across. */
export const ONLINE_MAP_CELL_SIZE = 0.2;
/** Horizontal range about the ego origin, chosen from the mirror's road-height return density. */
export const ONLINE_MAP_RANGE = 25;

export function gridForTrajectory(
  poses: readonly ArrayLike<number>[], margin = ONLINE_MAP_RANGE, cellSize = ONLINE_MAP_CELL_SIZE
): OnlineMapGrid {
  if (!poses.length || !Number.isFinite(margin) || margin <= 0 || !Number.isFinite(cellSize) || cellSize <= 0) {
    throw new Error('Online map needs a trajectory, a positive margin and a positive cell size');
  }
  let minimumX = Infinity;
  let minimumY = Infinity;
  let maximumX = -Infinity;
  let maximumY = -Infinity;
  for (const pose of poses) {
    minimumX = Math.min(minimumX, pose[3]);
    minimumY = Math.min(minimumY, pose[7]);
    maximumX = Math.max(maximumX, pose[3]);
    maximumY = Math.max(maximumY, pose[7]);
  }
  const left = Math.floor((minimumX - margin) / cellSize);
  const bottom = Math.floor((minimumY - margin) / cellSize);
  return {
    origin: [left * cellSize, bottom * cellSize],
    cellSize,
    width: Math.ceil((maximumX + margin) / cellSize) - left,
    height: Math.ceil((maximumY + margin) / cellSize) - bottom
  };
}

export function mapCell(grid: OnlineMapGrid, x: number, y: number): number {
  const column = Math.floor((x - grid.origin[0]) / grid.cellSize);
  const row = Math.floor((y - grid.origin[1]) / grid.cellSize);
  return column >= 0 && column < grid.width && row >= 0 && row < grid.height ? row * grid.width + column : -1;
}

export function mapCellCentre(grid: OnlineMapGrid, cell: number): MapXY {
  return [
    grid.origin[0] + (cell % grid.width + 0.5) * grid.cellSize,
    grid.origin[1] + (Math.floor(cell / grid.width) + 0.5) * grid.cellSize
  ];
}

/** Split a segment at the cell edges it crosses, after clipping it to the raster rectangle. */
export function rasterSegmentCuts(grid: OnlineMapGrid, a: MapXY, b: MapXY): number[] {
  let start = 0;
  let end = 1;
  const axes = [
    [(a[0] - grid.origin[0]) / grid.cellSize, (b[0] - a[0]) / grid.cellSize, grid.width],
    [(a[1] - grid.origin[1]) / grid.cellSize, (b[1] - a[1]) / grid.cellSize, grid.height]
  ];
  for (const [from, delta, limit] of axes) {
    if (delta === 0) {
      if (from < 0 || from >= limit) return [];
      continue;
    }
    const lower = -from / delta;
    const upper = (limit - from) / delta;
    start = Math.max(start, Math.min(lower, upper));
    end = Math.min(end, Math.max(lower, upper));
  }
  if (start >= end) return [];
  const cuts = [start, end];
  for (const [from, delta, limit] of axes) {
    if (delta === 0) continue;
    const first = from + start * delta;
    const last = from + end * delta;
    const lower = Math.max(1, Math.ceil(Math.min(first, last)));
    const upper = Math.min(limit - 1, Math.floor(Math.max(first, last)));
    for (let edge = lower; edge <= upper; edge++) {
      const t = (edge - from) / delta;
      if (t > start && t < end) cuts.push(t);
    }
  }
  return cuts.sort((a, b) => a - b);
}

/** A raster DDA over the actual vertices. Each positive-length interval lies in one half-open
 * cell, including cells entered just before an edge crossing. Check the endpoint cells too. */
export function segmentInRasterMask(grid: OnlineMapGrid, mask: Uint32Array, a: MapXY, b: MapXY): boolean {
  if (!mask[mapCell(grid, a[0], a[1])] || !mask[mapCell(grid, b[0], b[1])]) return false;
  const cuts = rasterSegmentCuts(grid, a, b);
  for (let i = 1; i < cuts.length; i++) {
    if (cuts[i] === cuts[i - 1]) continue;
    const t = (cuts[i - 1] + cuts[i]) / 2;
    if (!mask[mapCell(grid, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))]) return false;
  }
  return true;
}
