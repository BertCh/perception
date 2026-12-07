// Optional learned depth backends on the same mirrored data and recorded box reference. Run
// every camera every sweep in this window; carried images could otherwise reuse depth from
// a different capture. PromptDA uses the demo's LiDAR fit split. Scene flow still uses the
// common LiDAR-return evaluation set, so this is an end-to-end score with those prompts.

import {describe, expect, it} from 'vitest';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {makeRig} from '../src/perception/rig';
import {FlowStage} from '../src/stages/flow';
import {FusionStage} from '../src/stages/fusion';
import {LearnedDepthStage, loadMoGeWeights} from '../src/stages/learned-depth';
import {LearnedSourceStage} from '../src/stages/learned-source';
import {ObjectStage} from '../src/stages/objects';
import {OdometryStage} from '../src/stages/odometry';
import {loadPromptDepthWeights, PromptDepthStage} from '../src/stages/prompt-depth';
import {CameraSceneFlowStage, type SceneFlowDepthPoses, type SceneFlowDepthTiming} from '../src/stages/scene-flow-camera';
import {getSweepSeconds, SceneFlowEgoMotion} from '../src/stages/scene-flow-ego-motion';
import {SceneFlowEvaluationStage} from '../src/stages/scene-flow-evaluation';
import {emptySceneFlowTotals, mergeSceneFlowTotals, summarizeSceneFlow} from '../src/stages/scene-flow-metrics';
import {CameraSceneFlowProjectionStage} from '../src/stages/scene-flow-projection';
import {SceneFlowReferenceStage, type SceneFlowReferenceFrame} from '../src/stages/scene-flow-reference';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, openMirroredLog} from './support/gpu';

const log = await openMirroredLog();
const [mogeWeights, promptWeights] = log ? await Promise.all([loadMoGeWeights(), loadPromptDepthWeights()]) : [null, null];
if (!log) console.warn('scene-flow.learned: skipped, no Argoverse mirror at public/data/av2/.');
if (log && !mogeWeights) console.warn('scene-flow.learned: MoGe-2 skipped, no weights at public/data/models/.');
if (log && !promptWeights) console.warn('scene-flow.learned: PromptDA skipped, no weights at public/data/models/.');

const WINDOWS = [
  {name: 'static', first: 20, modelStart: 22, last: 25},
  {name: 'dynamic', first: 74, modelStart: 76, last: 80}
] as const;

type Backend = 'moge' | 'promptda';
type Bounds = {
  maxForegroundStatic: number;
  maxBackground: number;
  maxThreeWay: number;
  minCoverage: number;
  minStaticAccuracy: number;
  minCoveredStaticAccuracy: number;
  dynamic?: {maxEpe: number; minCovered: number; minAccuracy: number; minCoveredAccuracy: number};
};

// Round-three measurements with room for both compensation modes.
const BOUNDS = {
  static: {
    moge: {maxForegroundStatic: 0.55, maxBackground: 0.65, maxThreeWay: 0.60,
      minCoverage: 0.35, minStaticAccuracy: 0.005, minCoveredStaticAccuracy: 0.014},
    promptda: {maxForegroundStatic: 0.40, maxBackground: 0.44, maxThreeWay: 0.42,
      minCoverage: 0.37, minStaticAccuracy: 0.033, minCoveredStaticAccuracy: 0.082}
  },
  dynamic: {
    moge: {maxForegroundStatic: 0.94, maxBackground: 0.84, maxThreeWay: 0.75,
      minCoverage: 0.19, minStaticAccuracy: 0.0023, minCoveredStaticAccuracy: 0.011,
      dynamic: {maxEpe: 0.52, minCovered: 120, minAccuracy: 0.095, minCoveredAccuracy: 0.98}},
    promptda: {maxForegroundStatic: 0.44, maxBackground: 0.74, maxThreeWay: 0.54,
      minCoverage: 0.30, minStaticAccuracy: 0.0033, minCoveredStaticAccuracy: 0.010,
      dynamic: {maxEpe: 0.47, minCovered: 200, minAccuracy: 0.155, minCoveredAccuracy: 0.97}}
  }
} satisfies Record<(typeof WINDOWS)[number]['name'], Record<Backend, Bounds>>;

describe.skipIf(!log || (!mogeWeights && !promptWeights))('learned depth scene flow on the Argoverse 2 mirror', () => {
  it.each(WINDOWS)('scores available learned rasters in the $name window with both pose sources', async window => {
    if (!log) return;
    expect(log.sweepCount).toBeGreaterThan(window.last);
    const device = await createTestDevice();
    const resources: {destroy(): void}[] = [];
    const own = <T extends {destroy(): void}>(resource: T): T => {
      resources.push(resource);
      return resource;
    };
    try {
      const errors = await collectGPUErrors(device, async () => {
        const rig = makeRig(log);
        const pipeline = own(new PerceptionPipeline(device, rig));
        const columns = pipeline.columns;
        const placement = columns;
        const rgb = columns.rgb;
        const optical = own(new FlowStage(device, columns, rig, {compactSummary: false}));
        const depthFusion = promptWeights ? own(new FusionStage(device, {rig, ...columns, placement})) : null;
        const objects = own(new ObjectStage(device, columns));
        const odometry = own(new OdometryStage(device, columns));
        const reference = own(new SceneFlowReferenceStage(device, {...columns, groundMask: objects.groundMask}));
        const recorded = own(new SceneFlowEgoMotion(device));
        const estimated = own(new SceneFlowEgoMotion(device, {transform: odometry.columns.transform}));
        const moge = mogeWeights ? own(new LearnedDepthStage(device, 'scene-flow-moge',
          {rig, rgb, placement}, mogeWeights, {tokenBudget: 400})) : null;
        const prompt = promptWeights && depthFusion ? own(new PromptDepthStage(device, 'scene-flow-prompt',
          {rig, rgb, placement, promptDepth: columns.lidarDepth, promptValidity: depthFusion.fitValidity},
          promptWeights, {surfaceFilter: true})) : null;
        const sources: {
          backend: Backend; variant: string; depth: LearnedSourceStage; depthPoses: SceneFlowDepthPoses; depthTiming: SceneFlowDepthTiming;
        }[] = [];
        if (moge) {
          sources.push({backend: 'moge', variant: 'camera / learned depth', depthPoses: 'recorded', depthTiming: 'capture', depth: own(new LearnedSourceStage(device, {
            ...columns, rig, placement, learnedDepth: moge.depth, learnedValidity: moge.validity
          }, undefined, 'scene-flow-learned'))});
        }
        if (prompt && depthFusion) {
          sources.push({backend: 'promptda', variant: 'camera / learned + LiDAR depth', depthPoses: 'none', depthTiming: 'sweep', depth: own(new LearnedSourceStage(device, {
            ...columns, rig, placement, learnedDepth: prompt.depth, learnedValidity: prompt.validity,
            anchor: {depth: columns.lidarDepth, validity: depthFusion.fitValidity},
            scoreValidity: depthFusion.heldOutValidity
          }, undefined, 'scene-flow-learned-lidar'))});
        }
        const variants = [recorded, estimated].flatMap(egoMotion => sources.map(({backend, variant, depth, depthPoses, depthTiming}) => {
          const raster = own(new CameraSceneFlowStage(device, {...columns, rig, depth, depthPoses, depthTiming, opticalFlow: optical.columns, egoMotion}));
          const points = own(new CameraSceneFlowProjectionStage(device, {...columns, camera: raster.columns}));
          const score = own(new SceneFlowEvaluationStage(device, {reference: reference.columns, prediction: points.columns}));
          return {backend, variant, raster, points, score, totals: emptySceneFlowTotals()};
        }));
        let previous: SceneFlowReferenceFrame | null = null;
        let previousCaptures: bigint[] = [];
        for (let index = window.first; index <= window.last; index++) {
          const frame = await loadFrame(log, rig, index);
          try {
            pipeline.upload(frame);
            pipeline.run();
            odometry.run();
            // Warm up motion stereo and odometry before running the optional depth models.
            if (index < window.modelStart) continue;
            optical.run();
            objects.run();
            depthFusion?.run();
            moge?.runAll();
            prompt?.runAll();
            for (const {depth} of sources) depth.run();
            const current = {
              timestampNanoseconds: frame.timestampNanoseconds, egoToLocal: frame.egoToLocal,
              annotations: log.getAnnotations(index)
            };
            const captures = rig.map(camera => log.getCameraTimestamp(camera.name, index));
            recorded.setRecorded(previous?.egoToLocal ?? current.egoToLocal, current.egoToLocal);
            estimated.run();
            reference.setFrames(previous, current);
            reference.run();
            for (const {raster, points, score, totals} of variants) {
              if (previous) {
                raster.setCaptureTimes(previousCaptures, captures,
                  getSweepSeconds(previous.timestampNanoseconds, current.timestampNanoseconds));
              }
              raster.run();
              points.run();
              if (previous) {
                score.run();
                mergeSceneFlowTotals(totals, (await score.readSummary()).totals);
              }
            }
            previous = current;
            previousCaptures = captures;
          } finally {
            closeFrame(frame);
          }
        }
        const results = variants.map(({backend, variant, score, totals}) => {
          const {epe, ...metrics} = summarizeSceneFlow(totals);
          return {backend, variant, depthPoses: score.depthPoses, compensationPoses: score.compensationPoses, ...epe, ...metrics};
        });
        const format = (value: number | null) => value === null ? '–' : value.toFixed(4);
        console.log([
          `Argoverse 2 learned depth scene flow, ${window.name} window (EPE in metres per sweep)`,
          'Variant | Depth poses | Compensation poses | FG static EPE | FG dynamic EPE | BG EPE | EPE 3-way | Dynamic acc | Static acc | Dynamic acc covered | Static acc covered | Coverage | Dynamic count | Dynamic covered | Static count | Static covered',
          ...results.map(row => [
            row.variant, row.depthPoses, row.compensationPoses, format(row.foregroundStatic), format(row.foregroundDynamic),
            format(row.background), format(row.epe3Way), format(row.dynamicAccuracy), format(row.staticAccuracy),
            format(row.dynamicAccuracyCovered), format(row.staticAccuracyCovered), format(row.coverage),
            row.dynamicCount, row.coveredDynamicCount, row.staticCount, row.coveredStaticCount
          ].join(' | '))
        ].join('\n'));
        expect(results).toHaveLength(2 * sources.length);
        for (const result of results) {
          const bound: Bounds = BOUNDS[window.name][result.backend];
          const what = `${result.variant} (${result.compensationPoses})`;
          expect(result.staticCount, what).toBeGreaterThan(window.name === 'static' ? 200000 : 260000);
          expect(result.coverage ?? 0, what).toBeGreaterThan(bound.minCoverage);
          expect(result.epe3Way ?? Infinity, what).toBeLessThan(bound.maxThreeWay);
          expect(result.foregroundStatic ?? Infinity, what).toBeLessThan(bound.maxForegroundStatic);
          expect(result.background ?? Infinity, what).toBeLessThan(bound.maxBackground);
          expect(result.staticAccuracy ?? 0, what).toBeGreaterThan(bound.minStaticAccuracy);
          expect(result.staticAccuracyCovered ?? 0, what).toBeGreaterThan(bound.minCoveredStaticAccuracy);
          if (bound.dynamic) {
            expect(result.dynamicCount, what).toBeGreaterThanOrEqual(1200);
            expect(result.coveredDynamicCount, what).toBeGreaterThanOrEqual(bound.dynamic.minCovered);
            expect(result.foregroundDynamic ?? Infinity, what).toBeLessThan(bound.dynamic.maxEpe);
            expect(result.dynamicAccuracy ?? 0, what).toBeGreaterThan(bound.dynamic.minAccuracy);
            expect(result.dynamicAccuracyCovered ?? 0, what).toBeGreaterThan(bound.dynamic.minCoveredAccuracy);
          } else {
            expect(result.dynamicCount).toBe(0);
            expect(result.coveredDynamicCount).toBe(0);
            expect(result.foregroundDynamic).toBeNull();
            expect(result.dynamicAccuracy).toBeNull();
            expect(result.dynamicAccuracyCovered).toBeNull();
          }
        }
      });
      expect(errors).toEqual([]);
    } finally {
      for (const resource of resources.reverse()) resource.destroy();
      device.destroy();
    }
  }, 240_000);
});
