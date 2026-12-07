// Chains LiDAR odometry steps into a trajectory and scores it against the dataset's own ego poses
// (Argoverse `city_SE3_egovehicle`). Pure float64 CPU code, so it runs in Node tests as well.
//
// A step is the pose of the current ego frame expressed in the previous ego frame: it maps points
// in the current ego frame to the previous one, which is exactly what ICP estimates when the
// current sweep is the source and the previous sweep the target. Chaining is then
// `egoToWorld[k] = egoToWorld[k - 1] ∘ step[k]`.

import {composePoseRecords, invertPoseRecord} from '@luma-contributors/analysis/analysis-core';
import type {Pose} from '../argoverse/log';

/** Row-major 3 × 4 identity pose. */
export function identityPose(): Pose {
  return Float64Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
}

/** Converts a column-major 4 × 4 rigid matrix (the ICP output layout) to a row-major 3 × 4 pose. */
export function poseFromColumnMajor(matrix: ArrayLike<number>): Pose {
  const pose = new Float64Array(12);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 4; column++) pose[row * 4 + column] = matrix[column * 4 + row];
  }
  return pose;
}

/** Converts a row-major 3 × 4 pose to a column-major 4 × 4 matrix. */
export function poseToColumnMajor(pose: ArrayLike<number>): number[] {
  const matrix = new Array<number>(16).fill(0);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 4; column++) matrix[column * 4 + row] = pose[row * 4 + column];
  }
  matrix[15] = 1;
  return matrix;
}

/** Applies `first`, then `second`: the pose `second ∘ first`. */
export function composePoses(first: ArrayLike<number>, second: ArrayLike<number>): Pose {
  return composePoseRecords(first, second);
}

export function invertPose(pose: ArrayLike<number>): Pose {
  return invertPoseRecord(pose);
}

/** The step between two absolute ego poses: current ego frame to previous ego frame. */
export function getStep(previousEgoToWorld: ArrayLike<number>, currentEgoToWorld: ArrayLike<number>): Pose {
  return composePoses(currentEgoToWorld, invertPose(previousEgoToWorld));
}

export function getTranslationNorm(pose: ArrayLike<number>): number {
  return Math.hypot(pose[3], pose[7], pose[11]);
}

/**
 * Rotation angle of a pose in radians. The trace alone loses small angles (its cosine is flat
 * near zero, so float32 rounding of a rotation reads as about 0.02°); the skew part keeps them.
 */
export function getRotationAngle(pose: ArrayLike<number>): number {
  const cosine = (pose[0] + pose[5] + pose[10] - 1) / 2;
  const sine = Math.hypot(pose[9] - pose[6], pose[2] - pose[8], pose[4] - pose[1]) / 2;
  return Math.atan2(sine, cosine);
}

/** Absolute poses from a start pose and a list of steps; the result has `steps.length + 1` poses. */
export function chainSteps(start: ArrayLike<number>, steps: readonly ArrayLike<number>[]): Pose[] {
  const poses: Pose[] = [Float64Array.from(start)];
  for (const step of steps) poses.push(composePoses(step, poses[poses.length - 1]));
  return poses;
}

export type StepError = {
  /** Norm of the translation of `inverse(reference step) ∘ estimated step`, in metres. */
  translation: number;
  /** Rotation angle of the same error transform, in radians. */
  rotation: number;
  /** Length of the reference step, in metres. */
  referenceDistance: number;
};

export type TrajectoryScore = {
  steps: StepError[];
  meanTranslationError: number;
  maximumTranslationError: number;
  meanRotationError: number;
  maximumRotationError: number;
  /** Distance travelled along the reference trajectory, in metres. */
  pathLength: number;
  /** Position error of the chained trajectory at its last pose, in metres. */
  finalPositionError: number;
  /** `finalPositionError / pathLength`, the usual relative drift. */
  relativeDrift: number;
  /** Rotation angle between the chained and reference final orientations, in radians. */
  finalRotationError: number;
  /** Chained estimate, anchored at the first reference pose. */
  estimated: Pose[];
};

/**
 * Scores estimated steps against reference absolute poses. `referenceEgoToWorld` holds one pose
 * per sweep, so it has one more entry than `steps`. Steps may be null for failed registrations: a
 * failed step is replaced by identity when chaining (the honest fallback for a frame loop with no
 * other motion source) and is left out of the per-step statistics.
 */
export function scoreTrajectory(
  steps: readonly (ArrayLike<number> | null)[],
  referenceEgoToWorld: readonly ArrayLike<number>[]
): TrajectoryScore {
  if (referenceEgoToWorld.length !== steps.length + 1) {
    throw new Error('scoreTrajectory needs one more reference pose than steps');
  }
  const errors: StepError[] = [];
  let pathLength = 0;
  for (const [index, step] of steps.entries()) {
    const reference = getStep(referenceEgoToWorld[index], referenceEgoToWorld[index + 1]);
    const referenceDistance = getTranslationNorm(reference);
    pathLength += referenceDistance;
    if (!step) continue;
    const error = composePoses(step, invertPose(reference));
    errors.push({
      translation: getTranslationNorm(error),
      rotation: getRotationAngle(error),
      referenceDistance
    });
  }
  const estimated = chainSteps(
    referenceEgoToWorld[0],
    steps.map(step => step ?? identityPose())
  );
  const last = estimated[estimated.length - 1];
  const referenceLast = referenceEgoToWorld[referenceEgoToWorld.length - 1];
  const finalError = composePoses(last, invertPose(referenceLast));
  const finalPositionError = Math.hypot(
    last[3] - referenceLast[3],
    last[7] - referenceLast[7],
    last[11] - referenceLast[11]
  );
  const mean = (values: number[]) =>
    values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : NaN;
  const translations = errors.map(error => error.translation);
  const rotations = errors.map(error => error.rotation);
  return {
    steps: errors,
    meanTranslationError: mean(translations),
    maximumTranslationError: translations.length ? Math.max(...translations) : NaN,
    meanRotationError: mean(rotations),
    maximumRotationError: rotations.length ? Math.max(...rotations) : NaN,
    pathLength,
    finalPositionError,
    relativeDrift: pathLength > 0 ? finalPositionError / pathLength : NaN,
    finalRotationError: getRotationAngle(finalError),
    estimated
  };
}
