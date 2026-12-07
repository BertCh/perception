// The whole-log LiDAR map published as spatiotemporal tiles, moved into the demo's local frame.
// It is the reference the live stages are compared against: every return of the log, coloured
// from the ring cameras by the tile build, where the demo sees one sweep at a time.

import {STTArchive} from '@poopdeck.gl/core';
import {getCityFrame, getCityFromMapArchive} from './city-frame';
import type {ArgoverseLog} from './log';

/** Hosted bundles are named by the first block of the log id. */
const DEFAULT_TILE_ROOT = 'https://tiles.poopdeck.gl/data';
/** Coarsest zoom of the LiDAR stream: one spatial tile per time bucket holds every return. */
const LIDAR_ZOOM = 14;

export type ReferenceCloud = {
  pointCount: number;
  /** Packed xyz in the log's local frame. */
  positions: Float32Array;
  /** Packed rgba, 8 bits per channel. */
  colors: Uint8Array;
  source: string;
};

export function getReferenceTileUrl(log: ArgoverseLog): string {
  const root = (import.meta.env.VITE_STT_BASE_URL as string | undefined) ?? DEFAULT_TILE_ROOT;
  return `${root.replace(/\/$/, '')}/argoverse-${log.manifest.logId.split('-')[0]}`;
}

/**
 * Loads the hosted LiDAR stream of a log. Rejects when the bundle is unreachable or the log has
 * no hosted bundle; callers treat that as "no reference layer".
 */
export async function loadReferenceCloud(log: ArgoverseLog): Promise<ReferenceCloud> {
  const city = getCityFromMapArchive(log.manifest.mapArchive);
  if (!city) throw new Error('The log has no map archive to name its city frame.');
  const cityFrame = getCityFrame(city);
  const source = `${getReferenceTileUrl(log)}/lidar/manifest.json`;
  const archive = new STTArchive(source);
  const metadata = await archive.getMetadata();
  const tileIds = await archive.getTileIdsInBounds(
    metadata.bounds,
    Math.max(metadata.minZoom, Math.min(metadata.maxZoom, LIDAR_ZOOM)),
    metadata.timeRange
  );
  const tiles = await Promise.all(tileIds.map(tileId => archive.getTile(tileId)));

  let capacity = 0;
  for (const tile of tiles) {
    for (const layer of tile?.layers ?? []) capacity += layer.features.featureCount;
  }
  const positions = new Float32Array(capacity * 3);
  const colors = new Uint8Array(capacity * 4);
  const [originX, originY, originZ] = log.localOrigin;
  let pointCount = 0;
  for (const tile of tiles) {
    for (const layer of tile?.layers ?? []) {
      const features = layer.features;
      const heights = features.numericProps.z;
      const rgba = features.vectorProps?.point_rgba?.value;
      const stride = features.positionDimensions ?? 2;
      if (!heights) continue;
      for (let row = 0; row < features.featureCount; row++) {
        const [x, y] = cityFrame.fromLongitudeLatitude(
          features.positions[row * stride],
          features.positions[row * stride + 1]
        );
        // The tiles keep each return's height above its own sweep's ego origin, not a city
        // height, so the ego pose at the return's time anchors it. Pitch and roll were dropped by
        // the tile build; on this log that tilts distant returns by a few decimetres.
        const milliseconds = features.timeOffset + (features.startTimes?.[row] ?? 0);
        const egoToCity = log.getEgoToCity(BigInt(Math.round(milliseconds)) * 1_000_000n);
        positions[pointCount * 3] = x - originX;
        positions[pointCount * 3 + 1] = y - originY;
        positions[pointCount * 3 + 2] = egoToCity[11] + heights[row] - originZ;
        if (rgba) {
          colors.set(rgba.subarray(row * 4, row * 4 + 4), pointCount * 4);
        } else {
          colors.set([150, 165, 185, 255], pointCount * 4);
        }
        pointCount++;
      }
    }
  }
  return {
    pointCount,
    positions: positions.subarray(0, pointCount * 3),
    colors: colors.subarray(0, pointCount * 4),
    source
  };
}
