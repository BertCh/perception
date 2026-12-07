// Optional online-map reflectance metadata. The Arrow table has the same row order as the
// position/intensity table decoded by ArgoverseLog.loadSweep.

import {load} from '@loaders.gl/core';
import {ArrowLoader} from '@loaders.gl/tables/arrow';
import type {Table} from 'apache-arrow';

export const ONLINE_MAP_LASER_COUNT = 64;
export const UNKNOWN_LASER = 255;
export const INTENSITY_RANGE_BIN = 5;
export const INTENSITY_BUCKET_COUNT = 64;
export const RANGE_BACKGROUND_SUPPORT = 16;
export const LASER_BACKGROUND_SUPPORT = 32;

export type OnlineMapReflectance = {intensities: Uint8Array; laserNumbers?: Uint8Array};

/** Missing metadata is supported. An existing column must describe exactly the same rows. */
export function readOnlineMapLaserNumbers(table: Table, expectedRows: number): Uint8Array | undefined {
  const column = table.getChild('laser_number');
  if (!column) return undefined;
  if (table.numRows !== expectedRows || column.length !== expectedRows || column.nullCount) {
    throw new Error('Argoverse laser_number does not match the LiDAR sweep rows');
  }
  const numbers = new Uint8Array(expectedRows);
  let row = 0;
  for (const chunk of column.data) {
    const values = chunk.values;
    if (!(values instanceof Uint8Array)) throw new Error('Argoverse laser_number must be uint8');
    numbers.set(values.subarray(0, chunk.length), row);
    row += chunk.length;
  }
  return numbers;
}

export async function loadOnlineMapLaserNumbers(
  base: string, timestamp: bigint, pointCount: number
): Promise<Uint8Array | undefined> {
  const prefix = base.endsWith('/') ? base : `${base}/`;
  const table = (await load(`${prefix}sensors/lidar/${timestamp}.feather`, ArrowLoader, {worker: false})) as unknown as Table;
  return readOnlineMapLaserNumbers(table, pointCount);
}

/** Each 16-bit sample has intensity in the low byte and laser number in the high byte. Two
 * samples share one storage word, keeping the existing eight-buffer accumulation layout. */
export function packOnlineMapReflectance(target: Uint32Array, sweep: OnlineMapReflectance, count: number): void {
  const {intensities, laserNumbers} = sweep;
  if (laserNumbers && laserNumbers.length !== intensities.length) {
    throw new Error('Online map intensity and laser arrays must be row-aligned');
  }
  for (let row = 0; row < count; row += 2) {
    const first = intensities[row] | ((laserNumbers?.[row] ?? UNKNOWN_LASER) << 8);
    const second = row + 1 < count ? intensities[row + 1] | ((laserNumbers?.[row + 1] ?? UNKNOWN_LASER) << 8) : 0;
    target[row >> 1] = first | (second << 16);
  }
}
