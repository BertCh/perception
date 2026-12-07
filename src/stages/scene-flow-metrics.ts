// Pure CPU scene-flow metrics and the shared class and summary layout used by the GPU scorer.
// Flow is p_now - p_then (ego compensated), in metres per current sweep, in current ego axes.
// A vector is dynamic when its length / elapsed sweep seconds exceeds 0.5 m/s. EPE uses covered
// returns; accuracy uses every evaluated return, so an unknown prediction earns no correct count.

export const SCENE_FLOW_DYNAMIC_SPEED = 0.5;
export const SCENE_FLOW_CLASSES = ['foregroundStatic', 'foregroundDynamic', 'background'] as const;
export type SceneFlowClass = (typeof SCENE_FLOW_CLASSES)[number];
export type SceneFlowVector = readonly [number, number, number];

export const SCENE_FLOW_CLASS_CODE = {
  invalid: 0,
  foregroundStatic: 1,
  foregroundDynamic: 2,
  background: 3
} as const;
export type SceneFlowClassCode = (typeof SCENE_FLOW_CLASS_CODE)[keyof typeof SCENE_FLOW_CLASS_CODE];

export type SceneFlowClassTotals = {
  evaluated: number;
  covered: number;
  errorSum: number;
  correct: number;
};
export type SceneFlowTotals = Record<SceneFlowClass, SceneFlowClassTotals>;

export function emptySceneFlowTotals(): SceneFlowTotals {
  const empty = () => ({evaluated: 0, covered: 0, errorSum: 0, correct: 0});
  return {foregroundStatic: empty(), foregroundDynamic: empty(), background: empty()};
}

export function isDynamicSceneFlow(flow: SceneFlowVector, seconds: number): boolean {
  return Math.hypot(...flow) > SCENE_FLOW_DYNAMIC_SPEED * seconds;
}

// For packed estimates, round the interval, components and squared comparison to float32.
// Comparing squared lengths keeps an axial displacement at exactly the cutoff static.
export function isDynamicPackedSceneFlow([x, y, z]: SceneFlowVector, seconds: number): boolean {
  const f32 = Math.fround;
  const threshold = f32(f32(seconds) * SCENE_FLOW_DYNAMIC_SPEED);
  const squared = (value: number) => f32(f32(value) ** 2);
  const squaredLength = f32(f32(squared(x) + squared(y)) + squared(z));
  return squaredLength > squared(threshold);
}

export const SCENE_FLOW_PACKED_SPEED_WGSL = /* wgsl */ `
fn isDynamicPackedSceneFlow(flow: vec3f, seconds: f32) -> bool {
  let threshold = seconds * ${SCENE_FLOW_DYNAMIC_SPEED};
  let squaredLength = (flow.x * flow.x + flow.y * flow.y) + flow.z * flow.z;
  return squaredLength > threshold * threshold;
}
`;

export function scoreSceneFlow(
  classCodes: ArrayLike<number>,
  reference: ArrayLike<number>,
  prediction: ArrayLike<number>,
  validity: ArrayLike<number>,
  seconds: number
): SceneFlowTotals {
  const totals = emptySceneFlowTotals();
  for (let row = 0; row < classCodes.length; row++) {
    const code = classCodes[row];
    const name = SCENE_FLOW_CLASSES[code - 1];
    if (!name) continue;
    const bucket = totals[name];
    bucket.evaluated++;
    const base = 3 * row;
    const estimate: SceneFlowVector = [prediction[base], prediction[base + 1], prediction[base + 2]];
    if (!validity[row] || !estimate.every(Number.isFinite)) continue;
    bucket.covered++;
    bucket.errorSum += Math.hypot(
      estimate[0] - reference[base], estimate[1] - reference[base + 1], estimate[2] - reference[base + 2]
    );
    if (isDynamicPackedSceneFlow(estimate, seconds) === (code === SCENE_FLOW_CLASS_CODE.foregroundDynamic)) {
      bucket.correct++;
    }
  }
  return totals;
}

export function mergeSceneFlowTotals(destination: SceneFlowTotals, source: SceneFlowTotals): void {
  for (const name of SCENE_FLOW_CLASSES) {
    const row = destination[name];
    const added = source[name];
    row.evaluated += added.evaluated;
    row.covered += added.covered;
    row.errorSum += added.errorSum;
    row.correct += added.correct;
  }
}

export function summarizeSceneFlow(totals: SceneFlowTotals) {
  const mean = (sum: number, count: number) => count ? sum / count : null;
  const epe = {
    foregroundStatic: mean(totals.foregroundStatic.errorSum, totals.foregroundStatic.covered),
    foregroundDynamic: mean(totals.foregroundDynamic.errorSum, totals.foregroundDynamic.covered),
    background: mean(totals.background.errorSum, totals.background.covered)
  };
  const classMeans = Object.values(epe).filter((value): value is number => value !== null);
  const dynamicCount = totals.foregroundDynamic.evaluated;
  const staticCount = totals.foregroundStatic.evaluated + totals.background.evaluated;
  const coveredDynamicCount = totals.foregroundDynamic.covered;
  const coveredStaticCount = totals.foregroundStatic.covered + totals.background.covered;
  const correctStatic = totals.foregroundStatic.correct + totals.background.correct;
  const covered = coveredDynamicCount + coveredStaticCount;
  const evaluated = dynamicCount + staticCount;
  return {
    epe,
    epe3Way: mean(classMeans.reduce((sum, value) => sum + value, 0), classMeans.length),
    dynamicAccuracy: mean(totals.foregroundDynamic.correct, dynamicCount),
    staticAccuracy: mean(correctStatic, staticCount),
    dynamicAccuracyCovered: mean(totals.foregroundDynamic.correct, coveredDynamicCount),
    staticAccuracyCovered: mean(correctStatic, coveredStaticCount),
    dynamicCount,
    staticCount,
    coveredDynamicCount,
    coveredStaticCount,
    dynamicCoverage: mean(coveredDynamicCount, dynamicCount),
    covered,
    evaluated,
    coverage: mean(covered, evaluated)
  };
}
