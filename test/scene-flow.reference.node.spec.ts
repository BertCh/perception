import {describe, expect, it} from 'vitest';
import {identityPose} from '../src/stages/odometry-trajectory';
import {
  referenceBoxes, sceneFlowReferenceAt, transformSceneFlowPoint, type SceneFlowReferenceFrame
} from '../src/stages/scene-flow-reference';
import {SCENE_FLOW_CLASS_CODE as classes, scoreSceneFlow, summarizeSceneFlow} from '../src/stages/scene-flow-metrics';

const pose = (x = 0, y = 0, yaw = 0) => Float64Array.of(
  Math.cos(yaw), -Math.sin(yaw), 0, x, Math.sin(yaw), Math.cos(yaw), 0, y, 0, 0, 1, 0
);
const box = (trackId: string, boxToEgo: Float64Array) => ({trackId, boxToEgo, size: [4, 2, 2] as const});

describe('AV2 scene-flow reference and metrics', () => {
  it('transforms each return rigidly, including box rotation and ego rotation', () => {
    const previous: SceneFlowReferenceFrame = {
      timestampNanoseconds: 0n, egoToLocal: identityPose(), annotations: [box('moving', pose(10, 1))]
    };
    const current: SceneFlowReferenceFrame = {
      timestampNanoseconds: 100_000_000n,
      egoToLocal: pose(1, 2, Math.PI / 2),
      annotations: [box('moving', pose(8, 3, Math.PI / 2)), box('new', pose(12, 3))]
    };
    const boxes = referenceBoxes(previous, current);
    const point = transformSceneFlowPoint(current.annotations[0].boxToEgo, [1, 0, 0]);
    const result = sceneFlowReferenceAt(point, false, boxes, 0.1);
    // Same box-local point was (11, 1, 0) in old ego, or (-1, -10, 0) in new ego.
    expect(result.classCode).toBe(classes.foregroundDynamic);
    result.flow.forEach((value, axis) => expect(value).toBeCloseTo([9, 14, 0][axis], 12));
    expect(sceneFlowReferenceAt([12, 3, 0], false, boxes, 0.1).classCode).toBe(classes.invalid);
    expect(sceneFlowReferenceAt([8, 4, 0], true, boxes, 0.1).classCode).toBe(classes.invalid);
    expect(sceneFlowReferenceAt([1, 0, 0], false, boxes, 0.1).classCode).toBe(classes.invalid);
    expect(sceneFlowReferenceAt([50, 0, 0], false, boxes, 0.1).classCode).toBe(classes.invalid);
    expect(sceneFlowReferenceAt([14, 10, 0], false, boxes, 0.1)).toEqual({
      classCode: classes.background, flow: [0, 0, 0]
    });
  });

  it('compensates a parked box and includes exactly 0.5 m/s in the static class', () => {
    const previous = {timestampNanoseconds: 0n, egoToLocal: identityPose(), annotations: [box('car', pose(10))]};
    const current = {timestampNanoseconds: 2_000_000_000n, egoToLocal: pose(1), annotations: [box('car', pose(9))]};
    expect(sceneFlowReferenceAt([9, 0, 0], false, referenceBoxes(previous, current), 2)).toEqual({
      classCode: classes.foregroundStatic, flow: [0, 0, 0]
    });
    current.annotations = [box('car', pose(10))];
    expect(sceneFlowReferenceAt([10, 0, 0], false, referenceBoxes(previous, current), 2)).toEqual({
      classCode: classes.foregroundStatic, flow: [1, 0, 0]
    });
  });

  it('treats the packed 0.5 m/s cutoff as static and the next float32 displacement as dynamic', () => {
    const estimate = Float32Array.of(0.05, 0, 0, 0.050000004, 0, 0);
    const totals = scoreSceneFlow([classes.background, classes.foregroundDynamic],
      Float32Array.of(0, 0, 0, 0.1, 0, 0), estimate, Uint32Array.of(1, 1), 0.1);
    expect(totals.background.correct).toBe(1);
    expect(totals.foregroundDynamic.correct).toBe(1);
  });

  it.each([
    {previousX: 9.95, previousY: 0, ns: 100_000_000n, code: classes.foregroundStatic, expected: [0.05, 0, 0]},
    {previousX: 9.9375, previousY: -0.00002, ns: 125_000_000n,
      code: classes.foregroundDynamic, expected: [0.0625, 0.00002, 0]}
  ])('scores perfect packed reference at the motion cutoff ($code)', ({previousX, previousY, ns, code, expected}) => {
    const previous = {timestampNanoseconds: 0n, egoToLocal: identityPose(), annotations: [box('car', pose(previousX, previousY))]};
    const current = {timestampNanoseconds: ns, egoToLocal: identityPose(), annotations: [box('car', pose(10))]};
    const seconds = Number(ns) / 1e9;
    const {classCode, flow} = sceneFlowReferenceAt([10, 0, 0], false, referenceBoxes(previous, current), seconds);
    expect(classCode).toBe(code);
    expect(flow).toEqual([...Float32Array.from(expected)]);
    const summary = summarizeSceneFlow(scoreSceneFlow([classCode], flow, flow, [1], seconds));
    expect(summary.epe3Way).toBe(0);
    expect(code === classes.foregroundStatic ? summary.staticAccuracy : summary.dynamicAccuracy).toBe(1);
  });

  it('balances EPE across classes and counts unknown estimates as uncovered', () => {
    const codes = [classes.foregroundStatic, classes.foregroundDynamic, classes.foregroundDynamic,
      classes.background, classes.background, classes.background, classes.invalid];
    const truth = [0.01, 0.2, 0.3, 0, 0, 0, 1].flatMap(x => [x, 0, 0]);
    const estimate = [0.04, 0.3, 0, 0.1, 0, NaN, 3].flatMap(x => [x, 0, 0]);
    const totals = scoreSceneFlow(codes, truth, estimate, [1, 1, 1, 1, 0, 1, 1], 0.1);
    const metrics = summarizeSceneFlow(totals);
    expect(metrics.epe.foregroundStatic).toBeCloseTo(0.03);
    expect(metrics.epe.foregroundDynamic).toBeCloseTo(0.2);
    expect(metrics.epe.background).toBeCloseTo(0.1);
    expect(metrics.epe3Way).toBeCloseTo((0.03 + 0.2 + 0.1) / 3);
    expect(metrics.dynamicCount).toBe(2);
    expect(metrics.staticCount).toBe(4);
    expect(metrics.dynamicAccuracy).toBe(0.5);
    expect(metrics.coveredDynamicCount).toBe(2);
    expect(metrics.dynamicAccuracyCovered).toBe(0.5);
    expect(metrics.coveredStaticCount).toBe(2);
    expect(metrics.staticAccuracyCovered).toBe(0.5);
    expect(metrics.staticAccuracy).toBe(0.25);
    expect(metrics.coverage).toBe(4 / 6);
    const onlyBackground = summarizeSceneFlow(scoreSceneFlow([3], [0, 0, 0], [0.1, 0, 0], [1], 0.1));
    expect(onlyBackground.epe3Way).toBeCloseTo(0.1);
    expect(onlyBackground.dynamicAccuracy).toBeNull();
  });
});
