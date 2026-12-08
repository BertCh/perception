// Shared by the inference-schedule real-data spec and its whole-log benchmark.

import {expect} from 'vitest';
import type {LidarSweep} from '../src/argoverse/log';
import {POINT_CAPACITY} from '../src/perception/pipeline';
import type {DepthReadout} from './support/depth-readout';

export const TOKEN_BUDGET = 400;

/** Deterministic fit/held-out row partition of a sweep: the fit half drives the pipeline. */
export function splitSweep(sweep: LidarSweep) {
  const count = Math.min(sweep.pointCount, POINT_CAPACITY);
  const fitPositions = new Float32Array(3 * count);
  const heldOut = new Float32Array(3 * count);
  let fitCount = 0;
  let heldOutCount = 0;
  for (let row = 0; row < count; row++) {
    // Same deterministic row partition as prompt-depth.real, before projection and occlusion.
    const fit = ((Math.imul(row, 0x9e3779b1) >>> 16) & 1) === 0;
    const target = fit ? 3 * fitCount++ : 3 * heldOutCount++;
    const positions = fit ? fitPositions : heldOut;
    for (let axis = 0; axis < 3; axis++) positions[target + axis] = sweep.positions[3 * row + axis];
  }
  const fit: LidarSweep = {
    timestampNanoseconds: sweep.timestampNanoseconds, pointCount: fitCount,
    positions: fitPositions.subarray(0, 3 * fitCount), intensities: new Uint8Array(fitCount)
  };
  return {fit, heldOut: heldOut.subarray(0, 3 * heldOutCount)};
}

export function expectSameRaster(actual: DepthReadout, expected: DepthReadout, label: string): void {
  expect(actual.validity.findIndex((valid, pixel) => valid !== expected.validity[pixel]), `${label} validity`).toBe(-1);
  expect(actual.depth.findIndex((z, pixel) => !Object.is(z, expected.depth[pixel])), `${label} depth`).toBe(-1);
}
