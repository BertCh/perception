// Inputs for ObjectStage without the full perception pipeline: the four columns it reads, filled
// the way PerceptionPipeline.upload fills them. Camera frames play no part in this stage, so the
// tests skip decoding them.

import {packGPUFrameStamp} from '@luma-contributors/analysis/analysis-core';
import {GPUResources} from '../src/gpu/resources';
import type {ObjectStageInputs} from '../src/stages/objects';

export const POINT_CAPACITY = 131072;

export function createObjectInputs(resources: GPUResources): ObjectStageInputs {
  return {
    points: resources.column('test-points', 'float32x3', POINT_CAPACITY),
    pointCount: resources.column('test-point-count', 'uint32', 1),
    frameTable: resources.column('test-ego-to-local', 'float32', 12),
    frameStamp: resources.column('test-frame-stamp', 'uint32', 4)
  };
}

export type ObjectFrame = {
  frameIndex: number;
  timestampMicroseconds: bigint;
  /** Packed ego-frame xyz. */
  positions: Float32Array;
  /** Row-major 3 × 4 ego-to-local pose. */
  egoToLocal: ArrayLike<number>;
};

export function writeObjectFrame(inputs: ObjectStageInputs, frame: ObjectFrame): number {
  const count = Math.min(frame.positions.length / 3, POINT_CAPACITY);
  inputs.points.buffer.write(frame.positions.subarray(0, count * 3));
  inputs.pointCount.buffer.write(Uint32Array.of(count));
  inputs.frameTable.buffer.write(Float32Array.from(frame.egoToLocal));
  inputs.frameStamp.buffer.write(
    packGPUFrameStamp({frameIndex: frame.frameIndex, timestampMicroseconds: frame.timestampMicroseconds})
  );
  return count;
}
