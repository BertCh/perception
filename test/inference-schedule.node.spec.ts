import {expect, it} from 'vitest';
import {cameraMembershipFlags} from '../src/stages/depth-carry';
import {
  inferenceForceAge, INFERENCE_RULE, ROUND_ONE_INFERENCE_WEIGHTS, roundRobinInferenceCameras,
  selectInferenceCameras, SIGNALS_HEAVY_INFERENCE_WEIGHTS, type InferenceSignals
} from '../src/stages/inference-schedule';

const unset: InferenceSignals = {
  holeFraction: 0, evidenceHoleFraction: 0, nearHoleFraction: 0, imageChange: 0, disagreement: 0, evidenceFraction: 0
};
const FORCE_AGES = {1: 11, 2: 6, 3: 5};

function oracleScore(signals: InferenceSignals, age: number, limit: number): number {
  return 0.35 * Math.min(age, limit) / limit + 0.25 * signals.holeFraction + 0.15 * signals.nearHoleFraction
    + 0.10 * signals.imageChange + 0.15 * signals.disagreement;
}

it('gives content a fixed weight, forces older keys and breaks ties by camera index', () => {
  const signals = [
    unset,
    {...unset, holeFraction: 0.8, nearHoleFraction: 0.65},
    {...unset, holeFraction: 0.8, nearHoleFraction: 0.65},
    {...unset, imageChange: 0.5, disagreement: 1},
    {...unset, disagreement: 0.9, evidenceFraction: 0.8},
    unset,
    {...unset, holeFraction: 1, nearHoleFraction: 1}
  ];
  const ages = [1, 2, 2, 5, 3, 6, 1];
  for (const k of [1, 2, 3] as const) {
    const candidates = [0, 1, 2, 3, 4, 5, 6];
    const limit = FORCE_AGES[k];
    const priority = (camera: number) =>
      ages[camera] >= limit ? 1 + ages[camera] : oracleScore(signals[camera], ages[camera], limit);
    const expected: number[] = [];
    while (expected.length < k) {
      const best = candidates.reduce((a, b) => priority(b) > priority(a) ? b : a);
      expected.push(best);
      candidates.splice(candidates.indexOf(best), 1);
    }
    const {cameras, priorities} = selectInferenceCameras(signals, ages, k);
    expect(cameras).toEqual(expected);
    for (const {camera, age, score, forced} of priorities) {
      expect(score).toBeCloseTo(oracleScore(signals[camera], age, limit), 6);
      expect(forced).toBe(age >= limit);
    }
  }
  expect(selectInferenceCameras(signals.map(() => unset), [0, 0, 0, 0, 0, 0, 0], 3).cameras).toEqual([0, 1, 2]);
  expect(selectInferenceCameras(signals.map(() => unset), [7, 7, 7, 7, 8, 9, 7], 2).cameras).toEqual([5, 4]);
});

it('uses the calibrated 1.5× deadline and rounds up to a whole frame', () => {
  expect(INFERENCE_RULE).toEqual({deadlineMultiplier: 1.5, weights: ROUND_ONE_INFERENCE_WEIGHTS});
  expect([1, 2, 3].map(k => inferenceForceAge(7, k))).toEqual([11, 6, 5]);
});

it('can prioritize a hole with current evidence using the signals-heavy rule', () => {
  const signals = [unset, {...unset, evidenceHoleFraction: 0.9}];
  const rule = {deadlineMultiplier: 2, weights: SIGNALS_HEAVY_INFERENCE_WEIGHTS};
  expect(selectInferenceCameras(signals, [3, 1], 1, rule).cameras).toEqual([1]);
  expect(selectInferenceCameras(signals, [4, 1], 1, rule).cameras).toEqual([0]);
  expect(selectInferenceCameras(signals, [2, 1], 1).cameras).toEqual([0]);
});

it('bounds ages with adversarial signals after a simultaneous warm start', () => {
  for (const k of [1, 2, 3]) {
    const last = Array<number>(7).fill(0);
    const cycle = Math.ceil(7 / k);
    for (let frame = 1; frame < 150; frame++) {
      const ages = last.map(key => frame - key);
      // Maximise content on a rotating set of the freshest cameras.
      const signals = ages.map((age, index) => age <= 1 || (frame + index) % 5 === 0 ? {
        ...unset, holeFraction: 1, nearHoleFraction: 1, imageChange: 1, disagreement: 1, evidenceHoleFraction: 1
      } : unset);
      const {cameras} = selectInferenceCameras(signals, ages, k);
      expect(new Set(cameras).size).toBe(k);
      expect(Math.max(...ages)).toBeLessThanOrEqual(inferenceForceAge(7, k) + cycle - 1);
      for (const camera of cameras) last[camera] = frame;
    }
  }
});

it('round-robin spends exactly k and covers the ring in every full window', () => {
  const order = [0, 6, 1, 2, 5, 4, 3];
  for (const k of [1, 2, 3]) {
    const cycle = Math.ceil(7 / k);
    for (let step = 0; step < 21; step++) {
      const selected = roundRobinInferenceCameras(step, k);
      expect(selected).toEqual(Array.from({length: k}, (_, i) => order[(step * k + i) % 7]));
      expect(new Set(selected).size).toBe(k);
      const window = Array.from({length: cycle}, (_, i) => roundRobinInferenceCameras(step + i, k)).flat();
      expect(new Set(window).size).toBe(7);
    }
  }
});

it('rejects invalid schedules and makes masks in camera index order', () => {
  expect(cameraMembershipFlags(7, [6, 2])).toEqual(Uint32Array.of(0, 0, 1, 0, 0, 0, 1));
  expect(() => cameraMembershipFlags(7, [2, 2])).toThrow(RangeError);
  expect(() => cameraMembershipFlags(7, [7])).toThrow(RangeError);
  expect(() => roundRobinInferenceCameras(0, 0)).toThrow(RangeError);
  expect(() => selectInferenceCameras([unset], [NaN], 1)).toThrow(RangeError);
});
