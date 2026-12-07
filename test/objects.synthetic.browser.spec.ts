// ObjectStage on a synthetic sweep with a known answer: a tilted ground plane (a 4 % grade along
// x and 2 % along y, so the far ground sits 1.8 m above the near ground) and three box-shaped
// objects, two of them moving, over five frames while the ego vehicle drives forward.
//
// The CPU oracle is the generator itself: it knows which returns are ground and where each box
// is. Tolerances: ground labels 99 %, box centre 0.2 m, box size 0.3 m (the fitted box encloses
// the sampled surface and the terrain under it is SMRF's 1 m cells), yaw 3 degrees.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {Device} from '@luma.gl/core';
import type {ObjectAnnotation} from '../src/argoverse/log';
import {GPUResources} from '../src/gpu/resources';
import {
  DETECTION_CAPACITY,
  ObjectStage,
  type ObjectStageInputs,
  type ObjectSummary
} from '../src/stages/objects';
import {createObjectInputs, writeObjectFrame} from './objects.support';
import {createTestDevice, readFloats, readWords} from './support/gpu';

const FRAME_COUNT = 5;
const EGO_SPEED = 0.5; // metres per 100 ms frame
const GROUND_SPACING = 0.3;
const SURFACE_SPACING = 0.08;
const GROUND_EXTENT = 45;
const GRADE_X = 0.04;
const GRADE_Y = 0.02;

type SyntheticObject = {
  name: string;
  /** Local-frame centre xy at frame 0, and its motion per frame. */
  start: readonly [number, number];
  step: readonly [number, number];
  size: readonly [number, number, number];
  yaw: number;
};

const OBJECTS: readonly SyntheticObject[] = [
  {name: 'car', start: [12, 5], step: [1, 0], size: [4.5, 1.9, 1.5], yaw: 0},
  {name: 'van', start: [-15, -8], step: [0, 0], size: [5, 2.1, 2.2], yaw: Math.PI / 6},
  {name: 'pedestrian', start: [6, -10], step: [0, 0.15], size: [0.7, 0.7, 1.7], yaw: 0}
];

/** Ego-frame ground height. */
function groundHeight(x: number, y: number): number {
  return -0.35 + GRADE_X * x + GRADE_Y * y;
}

/** Small deterministic jitter so the ground is not a perfect lattice. */
function jitter(seed: number): number {
  const value = Math.sin(seed * 12.9898) * 43758.5453;
  return (value - Math.floor(value) - 0.5) * 0.02;
}

type FrameTruth = {
  positions: Float32Array;
  isGround: Uint8Array;
  boxes: {centre: [number, number, number]; size: readonly [number, number, number]; yaw: number}[];
  annotations: ObjectAnnotation[];
  egoToLocal: Float64Array;
};

function makeFrame(frame: number): FrameTruth {
  const egoX = frame * EGO_SPEED;
  // The ego climbs the grade, so the ground is one fixed plane in the local frame.
  const egoToLocal = Float64Array.of(1, 0, 0, egoX, 0, 1, 0, 0, 0, 0, 1, GRADE_X * egoX);
  const boxes = OBJECTS.map(object => {
    const x = object.start[0] + object.step[0] * frame - egoX;
    const y = object.start[1] + object.step[1] * frame;
    const bottom = groundHeight(x, y);
    return {
      centre: [x, y, bottom + object.size[2] / 2] as [number, number, number],
      size: object.size,
      yaw: object.yaw
    };
  });
  const values: number[] = [];
  const ground: number[] = [];
  const insideFootprint = (x: number, y: number) =>
    boxes.some(box => {
      const dx = x - box.centre[0];
      const dy = y - box.centre[1];
      const along = Math.cos(box.yaw) * dx + Math.sin(box.yaw) * dy;
      const across = -Math.sin(box.yaw) * dx + Math.cos(box.yaw) * dy;
      return Math.abs(along) < box.size[0] / 2 + 0.1 && Math.abs(across) < box.size[1] / 2 + 0.1;
    });
  let seed = frame * 1e6;
  for (let x = -GROUND_EXTENT; x <= GROUND_EXTENT; x += GROUND_SPACING) {
    for (let y = -GROUND_EXTENT; y <= GROUND_EXTENT; y += GROUND_SPACING) {
      if (insideFootprint(x, y)) continue;
      values.push(x + jitter(seed++), y + jitter(seed++), groundHeight(x, y) + jitter(seed++));
      ground.push(1);
    }
  }
  for (const box of boxes) {
    const [length, width, height] = box.size;
    const cos = Math.cos(box.yaw);
    const sin = Math.sin(box.yaw);
    const emit = (u: number, v: number, w: number) => {
      values.push(box.centre[0] + cos * u - sin * v, box.centre[1] + sin * u + cos * v, box.centre[2] + w);
      ground.push(0);
    };
    const steps = (extent: number) => Math.max(2, Math.round(extent / SURFACE_SPACING));
    const [nu, nv, nw] = [steps(length), steps(width), steps(height)];
    for (let i = 0; i <= nu; i++) {
      for (let k = 0; k <= nw; k++) {
        const u = -length / 2 + (length * i) / nu;
        const w = -height / 2 + (height * k) / nw;
        emit(u, -width / 2, w);
        emit(u, width / 2, w);
      }
    }
    for (let j = 1; j < nv; j++) {
      const v = -width / 2 + (width * j) / nv;
      for (let k = 0; k <= nw; k++) {
        const w = -height / 2 + (height * k) / nw;
        emit(-length / 2, v, w);
        emit(length / 2, v, w);
      }
      for (let i = 1; i < nu; i++) emit(-length / 2 + (length * i) / nu, v, height / 2);
    }
  }
  const annotations = boxes.map((box, index): ObjectAnnotation => {
    const cos = Math.cos(box.yaw);
    const sin = Math.sin(box.yaw);
    return {
      trackId: OBJECTS[index].name,
      category: 'REGULAR_VEHICLE',
      size: box.size,
      boxToEgo: Float64Array.of(cos, -sin, 0, box.centre[0], sin, cos, 0, box.centre[1], 0, 0, 1, box.centre[2]),
      interiorPointCount: 500
    };
  });
  return {positions: Float32Array.from(values), isGround: Uint8Array.from(ground), boxes, annotations, egoToLocal};
}

/** Difference of two yaws modulo a half turn, since a box is symmetric under a 180 degree turn. */
function yawDifference(a: number, b: number): number {
  const difference = (((a - b) % Math.PI) + Math.PI) % Math.PI;
  return Math.min(difference, Math.PI - difference);
}

describe('ObjectStage on a synthetic sloped scene', () => {
  let device: Device;
  let resources: GPUResources;
  let inputs: ObjectStageInputs;
  let stage: ObjectStage;

  beforeAll(async () => {
    device = await createTestDevice();
    resources = new GPUResources(device);
    inputs = createObjectInputs(resources);
    stage = new ObjectStage(device, inputs);
  });

  afterAll(() => {
    stage?.destroy();
    resources?.destroy();
    device?.destroy();
  });

  it('labels ground, fits boxes, keeps track IDs and scores itself against the truth', async () => {
    const trackIds: number[][] = OBJECTS.map(() => []);
    const summaries: ObjectSummary[] = [];
    for (let frame = 0; frame < FRAME_COUNT; frame++) {
      const truth = makeFrame(frame);
      const count = writeObjectFrame(inputs, {
        frameIndex: frame,
        timestampMicroseconds: 1_000_000n + BigInt(frame) * 100_000n,
        positions: truth.positions,
        egoToLocal: truth.egoToLocal
      });
      expect(count).toBe(truth.isGround.length);
      stage.setAnnotations(truth.annotations);
      stage.run();
      const summary = await stage.readSummary();
      summaries.push(summary);

      // Ground labels against the generator.
      const groundMask = await readWords(stage.groundMask.buffer);
      let groundRight = 0;
      let groundTotal = 0;
      let objectRight = 0;
      let objectTotal = 0;
      for (let row = 0; row < count; row++) {
        const z = truth.positions[row * 3 + 2];
        const height = z - groundHeight(truth.positions[row * 3], truth.positions[row * 3 + 1]);
        if (truth.isGround[row]) {
          groundTotal++;
          groundRight += groundMask[row] ? 1 : 0;
        } else if (height > 0.4) {
          objectTotal++;
          objectRight += groundMask[row] ? 0 : 1;
        }
      }
      expect(groundRight / groundTotal).toBeGreaterThan(0.99);
      expect(objectRight / objectTotal).toBeGreaterThan(0.99);
      // The tilted plane defeats the single-height baseline across most of the far ground.
      expect(summary.baselineDisagreements).toBeGreaterThan(0.2 * groundTotal);

      // Boxes against the generator.
      const centres = await readFloats(stage.boxCenters.buffer);
      const sizes = await readFloats(stage.boxSizes.buffer);
      const headings = await readFloats(stage.boxHeadings.buffer);
      const ids = await readWords(stage.boxTrackIds.buffer);
      const validity = await readWords(stage.boxValidity.buffer);
      const velocities = await readFloats(stage.boxVelocities.buffer);
      const live = Array.from({length: DETECTION_CAPACITY}, (_, slot) => slot).filter(slot => validity[slot]);
      expect(live.length).toBe(OBJECTS.length);
      for (const [index, box] of truth.boxes.entries()) {
        const slot = live.find(
          row => Math.hypot(centres[row * 3] - box.centre[0], centres[row * 3 + 1] - box.centre[1]) < 1
        );
        expect(slot, `${OBJECTS[index].name} detected in frame ${frame}`).toBeDefined();
        if (slot === undefined) continue;
        for (let axis = 0; axis < 3; axis++) {
          expect(Math.abs(centres[slot * 3 + axis] - box.centre[axis])).toBeLessThan(0.2);
        }
        // Length and width may swap for a square footprint; compare them as a sorted pair.
        const fitted = [sizes[slot * 3], sizes[slot * 3 + 1]].sort((a, b) => a - b);
        const expected = [box.size[0], box.size[1]].sort((a, b) => a - b);
        expect(Math.abs(fitted[0] - expected[0])).toBeLessThan(0.3);
        expect(Math.abs(fitted[1] - expected[1])).toBeLessThan(0.3);
        expect(Math.abs(sizes[slot * 3 + 2] - box.size[2])).toBeLessThan(0.3);
        if (box.size[0] - box.size[1] > 0.5) {
          expect(yawDifference(headings[slot], box.yaw)).toBeLessThan((3 * Math.PI) / 180);
        }
        // The track lifter differences median positions across frames: every object has a
        // velocity from its second frame on, matching the generator's motion over the ground.
        // The per-axis median moves in steps of the 0.08 m surface sampling as the obstacle
        // height cut shifts along the grade, so one frame's velocity can be 0.8 m/s off.
        const velocity = [velocities[slot * 3], velocities[slot * 3 + 1], velocities[slot * 3 + 2]];
        if (frame === 0) {
          expect(velocity.every(Number.isNaN)).toBe(true);
        } else {
          const [stepX, stepY] = OBJECTS[index].step;
          const climb = GRADE_X * stepX + GRADE_Y * stepY;
          expect(Math.abs(velocity[0] - stepX * 10)).toBeLessThan(1);
          expect(Math.abs(velocity[1] - stepY * 10)).toBeLessThan(1);
          expect(Math.abs(velocity[2] - climb * 10)).toBeLessThan(1);
        }
        trackIds[index].push(ids[slot]);
      }

      expect(summary.findableReferences).toBe(OBJECTS.length);
      expect(summary.matchedReferences).toBe(OBJECTS.length);
      expect(summary.falseDetections).toBe(0);
      expect(summary.meanIntersectionOverUnion).toBeGreaterThan(0.75);
      expect(summary.meanCentreError).toBeLessThan(0.2);
      expect(summary.identitySwitches).toBe(0);
    }

    // One persistent ID per object, distinct between objects.
    for (const ids of trackIds) expect(new Set(ids).size).toBe(1);
    expect(new Set(trackIds.map(ids => ids[0])).size).toBe(OBJECTS.length);
    const last = summaries[summaries.length - 1];
    expect(last.liveTracks).toBe(OBJECTS.length);
    expect(last.confirmedTracks).toBe(OBJECTS.length);
    expect(last.newTracks).toBe(0);
    expect(summaries[0].newTracks).toBe(OBJECTS.length);

    // A reset restarts the ID sequence and forgets the tracks.
    stage.reset();
    const truth = makeFrame(0);
    writeObjectFrame(inputs, {
      frameIndex: 0,
      timestampMicroseconds: 1_000_000n,
      positions: truth.positions,
      egoToLocal: truth.egoToLocal
    });
    stage.setAnnotations(truth.annotations);
    stage.run();
    const afterReset = await stage.readSummary();
    expect(afterReset.newTracks).toBe(OBJECTS.length);
    expect(afterReset.liveTracks).toBe(OBJECTS.length);
    const ids = await readWords(stage.boxTrackIds.buffer);
    const validity = await readWords(stage.boxValidity.buffer);
    const restarted = [...ids].filter((_, slot) => validity[slot]).sort((a, b) => a - b);
    expect(restarted).toEqual([0, 1, 2]);
  });
});
