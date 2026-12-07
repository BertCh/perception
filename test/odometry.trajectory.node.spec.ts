// The pure trajectory helper: chaining steps and scoring them against reference poses.

import {describe, expect, it} from 'vitest';
import {
  chainSteps,
  composePoses,
  getRotationAngle,
  getStep,
  identityPose,
  poseFromColumnMajor,
  poseToColumnMajor,
  scoreTrajectory
} from '../src/stages/odometry-trajectory';

function yawPose(yaw: number, x: number, y: number): Float64Array {
  const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
  return Float64Array.of(c, -s, 0, x, s, c, 0, y, 0, 0, 1, 0);
}

describe('odometry trajectory', () => {
  it('round-trips the column-major ICP layout', () => {
    const pose = yawPose(0.3, 1, 2);
    expect(Array.from(poseFromColumnMajor(poseToColumnMajor(pose)))).toEqual(Array.from(pose));
  });

  it('recovers absolute poses by chaining the steps between them', () => {
    const reference = [0, 1, 2, 3, 4].map(index => yawPose(0.05 * index, 10 * Math.cos(index), index));
    const steps = reference.slice(1).map((pose, index) => getStep(reference[index], pose));
    const chained = chainSteps(reference[0], steps);
    for (const [index, pose] of chained.entries()) {
      for (let word = 0; word < 12; word++) expect(pose[word]).toBeCloseTo(reference[index][word], 12);
    }
    const score = scoreTrajectory(steps, reference);
    expect(score.maximumTranslationError).toBeLessThan(1e-12);
    expect(score.finalPositionError).toBeLessThan(1e-12);
  });

  it('measures a constant per-step bias and the drift it accumulates', () => {
    // A straight 1 m per step drive, estimated 2 cm short each step.
    const reference = Array.from({length: 11}, (_, index) => yawPose(0, index, 0));
    const steps = Array.from({length: 10}, () => yawPose(0, 0.98, 0));
    const score = scoreTrajectory(steps, reference);
    expect(score.meanTranslationError).toBeCloseTo(0.02, 12);
    expect(score.pathLength).toBeCloseTo(10, 12);
    expect(score.finalPositionError).toBeCloseTo(0.2, 12);
    expect(score.relativeDrift).toBeCloseTo(0.02, 12);
  });

  it('chains a failed step as zero motion and leaves it out of the step statistics', () => {
    const reference = Array.from({length: 4}, (_, index) => yawPose(0, index, 0));
    const steps = [yawPose(0, 1, 0), null, yawPose(0, 1, 0)];
    const score = scoreTrajectory(steps, reference);
    expect(score.steps).toHaveLength(2);
    expect(score.finalPositionError).toBeCloseTo(1, 12);
  });

  it('resolves small rotation angles', () => {
    const angle = 1e-5;
    expect(getRotationAngle(yawPose(angle, 0, 0))).toBeCloseTo(angle, 12);
    expect(getRotationAngle(composePoses(yawPose(0.4, 0, 0), yawPose(-0.4, 0, 0)))).toBeLessThan(1e-12);
    expect(getRotationAngle(identityPose())).toBe(0);
  });
});
