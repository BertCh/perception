// Argoverse 2 annotations as the reference rows the toolkit's box metric scores against.
// Packing is CPU work on at most a few hundred boxes per sweep; everything after it is on the GPU.

import type {ObjectAnnotation} from '../argoverse/log';

/**
 * Reference boxes uploaded per sweep: the toolkit box metric's limit. Rows go nearest first, and
 * only annotations within 48 m are scored, so the far ones a busy sweep loses do not matter.
 */
export const REFERENCE_CAPACITY = 256;
/** Distinct annotation tracks remembered for counting identity switches until the next reset. */
export const ANNOTATION_TRACK_CAPACITY = 4096;
/**
 * An annotated object counts as findable when the LiDAR put at least this many returns inside its
 * box and its centre lies inside the evaluated square. Below this the dataset still annotates the
 * object (from other sweeps or cameras), but one sweep holds too little of it to cluster.
 */
export const FINDABLE_INTERIOR_POINTS = 20;
/** Half side of the evaluated ego-centred square, in metres, inside the 50 m object grid. */
export const EVALUATION_HALF_SIDE = 48;

const MISSING = 0xffffffff;

export type PackedReferences = {
  /** Centre x, y, z and yaw about ego +z, per row; unused rows are NaN. */
  centerYaw: Float32Array;
  /** Length, width, height per row; unused rows are NaN. */
  size: Float32Array;
  /** Two words per row (findable flag, annotation track index), then the row count. */
  info: Uint32Array;
  rowCount: number;
  findableCount: number;
};

/** Ego-frame yaw of a box: its local x axis measured from ego x towards ego y. */
export function getAnnotationYaw(annotation: ObjectAnnotation): number {
  const pose = annotation.boxToEgo;
  return Math.atan2(pose[4], pose[0]);
}

export function isFindable(annotation: ObjectAnnotation): boolean {
  const pose = annotation.boxToEgo;
  return (
    annotation.interiorPointCount >= FINDABLE_INTERIOR_POINTS &&
    Math.abs(pose[3]) <= EVALUATION_HALF_SIDE &&
    Math.abs(pose[7]) <= EVALUATION_HALF_SIDE
  );
}

/**
 * The annotations that become reference rows, in row order: nearest first, so a sweep with more
 * annotations than rows drops the far ones.
 */
export function orderReferences(annotations: readonly ObjectAnnotation[]): ObjectAnnotation[] {
  const distance = (annotation: ObjectAnnotation) =>
    Math.hypot(annotation.boxToEgo[3], annotation.boxToEgo[7]);
  return [...annotations].sort((a, b) => distance(a) - distance(b)).slice(0, REFERENCE_CAPACITY);
}

/**
 * Packs the nearest REFERENCE_CAPACITY annotations. `trackIndices` maps Argoverse track UUIDs to
 * small integers and persists across sweeps, so identity switches can be counted on the GPU.
 */
export function packReferences(
  annotations: readonly ObjectAnnotation[],
  trackIndices: Map<string, number>
): PackedReferences {
  const centerYaw = new Float32Array(REFERENCE_CAPACITY * 4).fill(Number.NaN);
  const size = new Float32Array(REFERENCE_CAPACITY * 3).fill(Number.NaN);
  const info = new Uint32Array(REFERENCE_CAPACITY * 2 + 1).fill(MISSING);
  const rows = orderReferences(annotations);
  let findableCount = 0;
  for (const [row, annotation] of rows.entries()) {
    const pose = annotation.boxToEgo;
    centerYaw.set([pose[3], pose[7], pose[11], getAnnotationYaw(annotation)], row * 4);
    size.set(annotation.size, row * 3);
    let trackIndex = trackIndices.get(annotation.trackId);
    if (trackIndex === undefined && trackIndices.size < ANNOTATION_TRACK_CAPACITY) {
      trackIndex = trackIndices.size;
      trackIndices.set(annotation.trackId, trackIndex);
    }
    const findable = isFindable(annotation);
    if (findable) findableCount++;
    info[row * 2] = findable ? 1 : 0;
    info[row * 2 + 1] = trackIndex ?? MISSING;
  }
  info[REFERENCE_CAPACITY * 2] = rows.length;
  return {centerYaw, size, info, rowCount: rows.length, findableCount};
}
