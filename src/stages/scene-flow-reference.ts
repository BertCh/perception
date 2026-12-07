// Argoverse box reference on the current sweep. A glue kernel tests oriented-box membership
// and applies CPU-packed displacement transforms from recorded poses. Flow is p_now - p_then,
// in current ego axes (x forward, y left, z up), metres per sweep. Sweep timing gives m/s.
// New tracks leave their interior returns unknown. Other unmatched returns outside all boxes
// are static background. The mirror has no AV2 ground-height raster, so we use ObjectStage's
// SMRF mask. The ego-body exclusion uses the odometry stage's footprint.

import type {CommandEncoder, Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {ObjectAnnotation} from '../argoverse/log';
import {addKernel, GPUResources, StageGraph, type Column} from '../gpu/resources';
import {composePoses, getStep, invertPose} from './odometry-trajectory';
import {getSweepSeconds, SCENE_FLOW_FINITE_WGSL} from './scene-flow-ego-motion';
import {
  isDynamicPackedSceneFlow, SCENE_FLOW_CLASS_CODE, SCENE_FLOW_PACKED_SPEED_WGSL,
  type SceneFlowClassCode, type SceneFlowVector
} from './scene-flow-metrics';

const HALF_RANGE = 50;
const EGO_BOX = {rear: -2, front: 5, halfWidth: 1.5};
const BOX_WORDS = 28;
const ZERO: SceneFlowVector = [0, 0, 0];

type Annotation = Pick<ObjectAnnotation, 'trackId' | 'size' | 'boxToEgo'>;
export type SceneFlowReferenceFrame = {
  timestampNanoseconds: bigint;
  egoToLocal: ArrayLike<number>;
  annotations: readonly Annotation[];
};

export type SceneFlowReferenceBox = {
  egoToBox: Float64Array;
  size: Annotation['size'];
  currentToPreviousSurface: Float64Array | null;
};

export function referenceBoxes(
  previous: SceneFlowReferenceFrame, current: SceneFlowReferenceFrame
): SceneFlowReferenceBox[] {
  const previousToCurrent = invertPose(getStep(previous.egoToLocal, current.egoToLocal));
  const byTrack = new Map(previous.annotations.map(box => [box.trackId, box]));
  return current.annotations.map(box => {
    const egoToBox = invertPose(box.boxToEgo);
    const before = byTrack.get(box.trackId);
    return {
      egoToBox,
      size: box.size,
      currentToPreviousSurface: before
        ? composePoses(composePoses(egoToBox, before.boxToEgo), previousToCurrent)
        : null
    };
  });
}

export function transformSceneFlowPoint(pose: ArrayLike<number>, [x, y, z]: SceneFlowVector): SceneFlowVector {
  return [
    pose[0] * x + pose[1] * y + pose[2] * z + pose[3],
    pose[4] * x + pose[5] * y + pose[6] * z + pose[7],
    pose[8] * x + pose[9] * y + pose[10] * z + pose[11]
  ];
}

function packDisplacement(currentToPreviousSurface: Float64Array): Float32Array {
  // For the previous position R*p+t, compute [(I-R) | -t] before narrowing to preserve small motion.
  return Float32Array.from(currentToPreviousSurface, (value, word) =>
    Number(word === 0 || word === 5 || word === 10) - value);
}

function transformPackedPoint(pose: ArrayLike<number>, point: SceneFlowVector): SceneFlowVector {
  const f32 = Math.fround;
  const [x, y, z] = point;
  const row = (base: number) =>
    f32(f32(f32(f32(pose[base] * x) + f32(pose[base + 1] * y)) + f32(pose[base + 2] * z)) + pose[base + 3]);
  return [row(0), row(4), row(8)];
}

export function sceneFlowReferenceAt(
  point: SceneFlowVector, ground: boolean, boxes: readonly SceneFlowReferenceBox[], seconds: number
): {classCode: SceneFlowClassCode; flow: SceneFlowVector} {
  const packedPoint: SceneFlowVector = [Math.fround(point[0]), Math.fround(point[1]), Math.fround(point[2])];
  const [x, y] = packedPoint;
  if (ground || !packedPoint.every(Number.isFinite) || Math.abs(x) >= HALF_RANGE || Math.abs(y) >= HALF_RANGE ||
      (x > EGO_BOX.rear && x < EGO_BOX.front && Math.abs(y) < EGO_BOX.halfWidth)) {
    return {classCode: SCENE_FLOW_CLASS_CODE.invalid, flow: ZERO};
  }
  for (const box of boxes) {
    const local = transformPackedPoint(Float32Array.from(box.egoToBox), packedPoint);
    if (!local.every((coordinate, axis) => Math.abs(coordinate) <= Math.fround(box.size[axis] / 2))) continue;
    if (!box.currentToPreviousSurface) return {classCode: SCENE_FLOW_CLASS_CODE.invalid, flow: ZERO};
    const flow = transformPackedPoint(packDisplacement(box.currentToPreviousSurface), packedPoint);
    return {
      classCode: isDynamicPackedSceneFlow(flow, seconds)
        ? SCENE_FLOW_CLASS_CODE.foregroundDynamic : SCENE_FLOW_CLASS_CODE.foregroundStatic,
      flow
    };
  }
  return {classCode: SCENE_FLOW_CLASS_CODE.background, flow: ZERO};
}

export type SceneFlowPoints = {points: Column<'float32x3'>; pointCount: Column<'uint32'>};
export type SceneFlowReferenceColumns = {
  flow: Column<'float32x3'>;
  classCodes: Column<'uint32'>;
  seconds: Column<'float32'>;
};

export class SceneFlowReferenceStage {
  readonly columns: SceneFlowReferenceColumns;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly boxData: Column<'float32'>;
  private readonly boxCount: Column<'uint32'>;
  private readonly boxCapacity: number;

  constructor(device: Device, inputs: SceneFlowPoints & {groundMask: Column<'uint32'>}, settings: {boxCapacity?: number} = {}) {
    this.boxCapacity = settings.boxCapacity ?? 512;
    if (!Number.isSafeInteger(this.boxCapacity) || this.boxCapacity < 1) {
      throw new Error('Scene flow reference box capacity must be a positive integer');
    }
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const capacity = inputs.points.length;
      this.boxData = column('scene-flow-reference-boxes', 'float32', this.boxCapacity * BOX_WORDS);
      this.boxCount = column('scene-flow-reference-box-count', 'uint32', 1);
      this.columns = {
        flow: column('scene-flow-reference-flow', 'float32x3', capacity),
        classCodes: column('scene-flow-reference-class', 'uint32', capacity),
        seconds: column('scene-flow-reference-seconds', 'float32', 1)
      };
      const graph = new StageGraph(device, {id: 'scene-flow-reference'});
      addKernel(graph, {
        id: 'scene-flow-reference-label',
        invocationCount: capacity,
        bindings: [
          ['points', inputs.points], ['pointCount', inputs.pointCount], ['ground', inputs.groundMask],
          ['boxes', this.boxData], ['boxCount', this.boxCount], ['seconds', this.columns.seconds],
          ['flow', this.columns.flow, 'write'], ['classCodes', this.columns.classCodes, 'write']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL + SCENE_FLOW_PACKED_SPEED_WGSL + /* wgsl */ `
fn applyBoxTransform(base: u32, position: vec3f) -> vec3f {
  let p = vec4f(position, 1);
  return vec3f(
    dot(p, vec4f(boxes[base], boxes[base+1u], boxes[base+2u], boxes[base+3u])),
    dot(p, vec4f(boxes[base+4u], boxes[base+5u], boxes[base+6u], boxes[base+7u])),
    dot(p, vec4f(boxes[base+8u], boxes[base+9u], boxes[base+10u], boxes[base+11u])));
}
`,
        body: /* wgsl */ `
let row = 3u * index;
flow[row] = 0.0;
flow[row+1u] = 0.0;
flow[row+2u] = 0.0;
classCodes[index] = 0u;
if (seconds[0] <= 0.0 || index >= pointCount[0] || ground[index] != 0u) { return; }
let p = vec3f(points[row], points[row+1u], points[row+2u]);
if (!finiteVector(p) || any(abs(p.xy) >= vec2f(${HALF_RANGE})) ||
    (p.x > ${EGO_BOX.rear}.0 && p.x < ${EGO_BOX.front}.0 && abs(p.y) < ${EGO_BOX.halfWidth})) { return; }
for (var box = 0u; box < boxCount[0]; box++) {
  let base = box * ${BOX_WORDS}u;
  let halfSize = vec3f(boxes[base+12u], boxes[base+13u], boxes[base+14u]);
  if (all(abs(applyBoxTransform(base, p)) <= halfSize)) {
    if (boxes[base+15u] != 0.0) {
      let motion = applyBoxTransform(base+16u, p);
      flow[row] = motion.x;
      flow[row+1u] = motion.y;
      flow[row+2u] = motion.z;
      classCodes[index] = select(${SCENE_FLOW_CLASS_CODE.foregroundStatic}u, ${SCENE_FLOW_CLASS_CODE.foregroundDynamic}u,
        isDynamicPackedSceneFlow(motion, seconds[0]));
    }
    return;
  }
}
classCodes[index] = ${SCENE_FLOW_CLASS_CODE.background}u;
`
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  setFrames(previous: SceneFlowReferenceFrame | null, current: SceneFlowReferenceFrame): void {
    if (!previous) {
      this.reset();
      return;
    }
    const seconds = getSweepSeconds(previous.timestampNanoseconds, current.timestampNanoseconds);
    const boxes = referenceBoxes(previous, current);
    if (boxes.length > this.boxCapacity) {
      throw new Error(`Scene flow reference needs capacity for ${boxes.length} annotated boxes`);
    }
    const packed = new Float32Array(boxes.length * BOX_WORDS);
    for (const [index, box] of boxes.entries()) {
      const base = index * BOX_WORDS;
      packed.set(box.egoToBox, base);
      packed.set(box.size.map(value => value / 2), base + 12);
      if (box.currentToPreviousSurface) {
        packed[base + 15] = 1;
        packed.set(packDisplacement(box.currentToPreviousSurface), base + 16);
      }
    }
    if (packed.length) this.boxData.buffer.write(packed);
    this.boxCount.buffer.write(Uint32Array.of(boxes.length));
    this.columns.seconds.buffer.write(Float32Array.of(seconds));
  }

  run(): void {
    this.resources.submit(this.graph, 'scene-flow-reference');
  }

  encode(encoder: CommandEncoder): void {
    this.graph.encode(encoder, {parameters: undefined});
  }

  reset(): void {
    this.columns.seconds.buffer.write(Float32Array.of(0));
    this.boxCount.buffer.write(Uint32Array.of(0));
  }

  destroy(): void {
    this.resources.destroy();
  }
}
