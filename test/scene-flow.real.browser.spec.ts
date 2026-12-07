// Score the static regression and late moving-object windows on identical reference returns.
// Geometric flow controls in the static window isolate the effect of sampling previous LiDAR
// depth. Only the controls read per-point vectors, to report an exact median.

import {describe, expect, it} from 'vitest';
import {GPUResources} from '../src/gpu/resources';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {makeRig} from '../src/perception/rig';
import {FlowStage, GEOMETRIC_FLOW_VALID} from '../src/stages/flow';
import {FusionStage} from '../src/stages/fusion';
import {ObjectStage} from '../src/stages/objects';
import {OdometryStage} from '../src/stages/odometry';
import {
  CAMERA_SCENE_FLOW_DEFAULTS, CameraSceneFlowStage,
  type SceneFlowDepth, type SceneFlowDepthPoses, type SceneFlowDepthTiming, type SceneFlowEstimate
} from '../src/stages/scene-flow-camera';
import {getSweepSeconds, SceneFlowEgoMotion} from '../src/stages/scene-flow-ego-motion';
import {SceneFlowEvaluationStage} from '../src/stages/scene-flow-evaluation';
import {FusedSceneFlowStage} from '../src/stages/scene-flow-fused';
import {LidarSceneFlowStage} from '../src/stages/scene-flow-lidar';
import {
  emptySceneFlowTotals, mergeSceneFlowTotals, SCENE_FLOW_CLASS_CODE, summarizeSceneFlow,
  type SceneFlowTotals
} from '../src/stages/scene-flow-metrics';
import {CameraSceneFlowProjectionStage} from '../src/stages/scene-flow-projection';
import {SceneFlowReferenceStage, type SceneFlowReferenceFrame} from '../src/stages/scene-flow-reference';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, openMirroredLog, readFloats, readWords} from './support/gpu';

const log = await openMirroredLog();
if (!log) console.warn('scene-flow.real: skipped, no Argoverse mirror at public/data/av2/.');

const WINDOWS = [
  {name: 'static', first: 20, firstScored: 23, last: 28},
  {name: 'dynamic', first: 64, firstScored: 68, last: 80}
] as const;

type Variant = 'zero flow' | 'LiDAR' | 'camera / LiDAR depth' | 'camera / camera depth' |
  'camera / fused depth' | 'fused scene flow';
type Bounds = {
  maxForegroundStatic: number;
  maxBackground: number;
  maxThreeWay: number;
  minCoverage: number;
  minStaticAccuracy: number;
  minCoveredStaticAccuracy: number;
  dynamic?: {
    maxEpe: number;
    minCovered: number;
    minAccuracy: number;
    minCoveredAccuracy: number;
  };
};

// Round-three measurements with margin across both compensation modes.
const BOUNDS = {
  static: {
    'zero flow': {maxForegroundStatic: 0.007, maxBackground: 0.00001, maxThreeWay: 0.004,
      minCoverage: 0.999, minStaticAccuracy: 0.999, minCoveredStaticAccuracy: 0.999},
    LiDAR: {maxForegroundStatic: 0.017, maxBackground: 0.019, maxThreeWay: 0.017,
      minCoverage: 0.999, minStaticAccuracy: 0.915, minCoveredStaticAccuracy: 0.915},
    'camera / LiDAR depth': {maxForegroundStatic: 0.15, maxBackground: 0.19, maxThreeWay: 0.17,
      minCoverage: 0.15, minStaticAccuracy: 0.055, minCoveredStaticAccuracy: 0.33},
    'camera / camera depth': {maxForegroundStatic: 0.31, maxBackground: 0.38, maxThreeWay: 0.35,
      minCoverage: 0.064, minStaticAccuracy: 0.005, minCoveredStaticAccuracy: 0.075},
    'camera / fused depth': {maxForegroundStatic: 0.17, maxBackground: 0.20, maxThreeWay: 0.18,
      minCoverage: 0.19, minStaticAccuracy: 0.065, minCoveredStaticAccuracy: 0.31},
    'fused scene flow': {maxForegroundStatic: 0.066, maxBackground: 0.025, maxThreeWay: 0.046,
      minCoverage: 0.999, minStaticAccuracy: 0.885, minCoveredStaticAccuracy: 0.885}
  },
  dynamic: {
    'zero flow': {maxForegroundStatic: 0.008, maxBackground: 0.00001, maxThreeWay: 0.17,
      minCoverage: 0.999, minStaticAccuracy: 0.999, minCoveredStaticAccuracy: 0.999,
      dynamic: {maxEpe: 0.49, minCovered: 2200, minAccuracy: 0, minCoveredAccuracy: 0}},
    LiDAR: {maxForegroundStatic: 0.015, maxBackground: 0.010, maxThreeWay: 0.114,
      minCoverage: 0.999, minStaticAccuracy: 0.945, minCoveredStaticAccuracy: 0.945,
      dynamic: {maxEpe: 0.32, minCovered: 2200, minAccuracy: 0.55, minCoveredAccuracy: 0.55}},
    'camera / LiDAR depth': {maxForegroundStatic: 0.155, maxBackground: 0.48, maxThreeWay: 0.29,
      minCoverage: 0.135, minStaticAccuracy: 0.022, minCoveredStaticAccuracy: 0.145,
      dynamic: {maxEpe: 0.24, minCovered: 100, minAccuracy: 0.043, minCoveredAccuracy: 0.94}},
    'camera / camera depth': {maxForegroundStatic: 0.37, maxBackground: 0.35, maxThreeWay: 0.42,
      minCoverage: 0.035, minStaticAccuracy: 0.0032, minCoveredStaticAccuracy: 0.08,
      dynamic: {maxEpe: 0.56, minCovered: 35, minAccuracy: 0.014, minCoveredAccuracy: 0.79}},
    'camera / fused depth': {maxForegroundStatic: 0.15, maxBackground: 0.46, maxThreeWay: 0.29,
      minCoverage: 0.15, minStaticAccuracy: 0.024, minCoveredStaticAccuracy: 0.145,
      dynamic: {maxEpe: 0.25, minCovered: 100, minAccuracy: 0.044, minCoveredAccuracy: 0.94}},
    'fused scene flow': {maxForegroundStatic: 0.047, maxBackground: 0.014, maxThreeWay: 0.123,
      minCoverage: 0.999, minStaticAccuracy: 0.92, minCoveredStaticAccuracy: 0.92,
      dynamic: {maxEpe: 0.315, minCovered: 2200, minAccuracy: 0.57, minCoveredAccuracy: 0.57}}
  }
} satisfies Record<(typeof WINDOWS)[number]['name'], Record<Variant, Bounds>>;

const CONTROL_BOUNDS = {
  'geometric control / 1.5 m taps': {minCoverage: 0.25, maxBackground: 0.50, maxMedianBackground: 0.026},
  'geometric control / 0.3 m taps': {minCoverage: 0.20, maxBackground: 0.51, maxMedianBackground: 0.020},
  'geometric control / default': {minCoverage: 0.22, maxBackground: 0.068, maxMedianBackground: 0.022}
};
type Control = keyof typeof CONTROL_BOUNDS;

// Comparison labels match the rows supplied by the round-two headless run.
const ROUND_TWO_LIDAR_ACCURACY = {
  static: {
    recorded: {staticAccuracy: 0.9102, dynamicAccuracy: null},
    odometry: {staticAccuracy: 0.8997, dynamicAccuracy: null}
  },
  dynamic: {
    recorded: {staticAccuracy: 0.9248, dynamicAccuracy: 0.6060},
    odometry: {staticAccuracy: 0.9185, dynamicAccuracy: 0.6056}
  }
};

const NO_RAY_LIMIT = 3.4028234663852886e38;

function median(values: number[]): number | null {
  if (!values.length) return null;
  values.sort((a, b) => a - b);
  return (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2;
}

function result<Name extends string>(
  variant: Name,
  stage: SceneFlowEvaluationStage,
  totals: SceneFlowTotals,
  diagnostics?: {all: number[]; background: number[]}
) {
  const {epe, ...metrics} = summarizeSceneFlow(totals);
  const totalError = totals.foregroundStatic.errorSum + totals.foregroundDynamic.errorSum + totals.background.errorSum;
  return {
    variant, depthPoses: stage.depthPoses, compensationPoses: stage.compensationPoses, ...epe, ...metrics,
    mean: metrics.covered ? totalError / metrics.covered : null,
    median: diagnostics ? median(diagnostics.all) : null,
    backgroundMedian: diagnostics ? median(diagnostics.background) : null
  };
}

function printTable(window: (typeof WINDOWS)[number], rows: ReturnType<typeof result>[]) {
  const format = (value: number | null) => value === null ? '–' : value.toFixed(4);
  console.log([
    `Argoverse 2 scene flow, ${window.name} window, scored ${window.firstScored}–${window.last} (EPE in metres per sweep)`,
    'Variant | Depth poses | Compensation poses | FG static EPE | FG dynamic EPE | BG EPE | EPE 3-way | Mean EPE | Median EPE | Median BG EPE | Dynamic acc | Static acc | Dynamic acc covered | Static acc covered | Coverage | Dynamic count | Dynamic covered | Static count | Static covered',
    ...rows.map(row => [
      row.variant, row.depthPoses, row.compensationPoses, format(row.foregroundStatic), format(row.foregroundDynamic),
      format(row.background), format(row.epe3Way), format(row.mean), format(row.median), format(row.backgroundMedian),
      format(row.dynamicAccuracy), format(row.staticAccuracy), format(row.dynamicAccuracyCovered),
      format(row.staticAccuracyCovered), format(row.coverage), row.dynamicCount, row.coveredDynamicCount,
      row.staticCount, row.coveredStaticCount
    ].join(' | '))
  ].join('\n'));
}

describe.skipIf(!log)('scene flow on the Argoverse 2 mirror', () => {
  it.each(WINDOWS)('scores the $name window with both pose sources and a zero baseline', async window => {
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
        const optical = own(new FlowStage(device, columns, rig, {compactSummary: false}));
        const depthFusion = own(new FusionStage(device, {rig, ...columns, placement: columns}));
        const odometry = own(new OdometryStage(device, columns));
        const objects = own(new ObjectStage(device, columns));
        const reference = own(new SceneFlowReferenceStage(device, {...columns, groundMask: objects.groundMask}));
        const recordedMotion = own(new SceneFlowEgoMotion(device));
        const odometryMotion = own(new SceneFlowEgoMotion(device, {transform: odometry.columns.transform}));
        const zero = own(new GPUResources(device));
        const zeroFlow = zero.column('zero-scene-flow', 'float32x3', columns.points.length);
        const zeroValidity = zero.column('zero-scene-flow-validity', 'uint32', columns.points.length,
          new Uint32Array(columns.points.length).fill(1));
        const lidarDepth = {depth: columns.lidarDepth, validity: columns.lidarValidity};
        const rasters: [Variant, SceneFlowDepth, SceneFlowDepthPoses, SceneFlowDepthTiming][] = [
          ['camera / LiDAR depth', lidarDepth, 'none', 'sweep'],
          ['camera / camera depth', {depth: columns.cameraDepth, validity: columns.cameraDepthValidity}, 'recorded', 'capture'],
          ['camera / fused depth', depthFusion, 'recorded', 'sweep']
        ];
        const addScore = <Name extends string>(variant: Name, prediction: SceneFlowEstimate) => ({
          variant,
          stage: own(new SceneFlowEvaluationStage(device, {reference: reference.columns, prediction})),
          totals: emptySceneFlowTotals()
        });
        const addCamera = <Name extends string>(
          egoMotion: SceneFlowEgoMotion, variant: Name, depth: SceneFlowDepth, depthPoses: SceneFlowDepthPoses,
          depthTiming: SceneFlowDepthTiming, control?: {maximumDepthDifference: number; maximumRayMotion: number}
        ) => {
          const opticalFlow = control ? {flow: optical.columns.geometricFlow, validity: optical.columns.validity} : optical.columns;
          const raster = own(new CameraSceneFlowStage(device, {...columns, rig, depth, depthPoses, depthTiming, opticalFlow, egoMotion},
            control && {...control, opticalValidityBit: GEOMETRIC_FLOW_VALID}));
          const projected = own(new CameraSceneFlowProjectionStage(device, {...columns, camera: raster.columns}));
          return {raster, projected, score: addScore(variant, projected.columns)};
        };
        const modes = [recordedMotion, odometryMotion].map(egoMotion => {
          const lidar = own(new LidarSceneFlowStage(device, {
            ...columns, egoMotion,
            groundMask: objects.groundMask, pointDetections: objects.pointDetections,
            boxCenters: objects.boxCenters, boxSizes: objects.boxSizes
          }));
          const cameras = rasters.map(args => addCamera(egoMotion, ...args));
          const fused = own(new FusedSceneFlowStage(device, {
            lidar: lidar.columns, camera: cameras[2].projected.columns,
            pointDetections: objects.pointDetections, detectionCapacity: objects.boxCenters.length
          }));
          const baseline = addScore('zero flow', {
            flow: zeroFlow, validity: zeroValidity, depthPoses: 'none', compensationPoses: egoMotion.poseSource
          });
          return {lidar, cameras, fused, scores: [baseline, addScore('LiDAR', lidar.columns),
            ...cameras.map(camera => camera.score), addScore('fused scene flow', fused.columns)]};
        });
        const controlSettings = [
          {variant: 'geometric control / 1.5 m taps', maximumDepthDifference: 1.5, maximumRayMotion: NO_RAY_LIMIT},
          {variant: 'geometric control / 0.3 m taps', maximumDepthDifference: 0.3, maximumRayMotion: NO_RAY_LIMIT},
          {variant: 'geometric control / default', ...CAMERA_SCENE_FLOW_DEFAULTS}
        ] satisfies {variant: Control; maximumDepthDifference: number; maximumRayMotion: number}[];
        const controls = window.name === 'static' ? controlSettings.map(({variant, ...settings}) => ({
          ...addCamera(recordedMotion, variant, lidarDepth, 'none', 'sweep', settings),
          diagnostics: {all: [] as number[], background: [] as number[]}
        })) : [];
        const scores = [...modes.flatMap(mode => mode.scores), ...controls.map(control => control.score)];
        let before: SceneFlowReferenceFrame | null = null;
        let previousCaptures: bigint[] = [];
        for (let index = window.first; index <= window.last; index++) {
          const frame = await loadFrame(log, rig, index);
          try {
            pipeline.upload(frame);
            pipeline.run();
            optical.run();
            depthFusion.run();
            odometry.run();
            objects.run();
            const current: SceneFlowReferenceFrame = {
              timestampNanoseconds: frame.timestampNanoseconds, egoToLocal: frame.egoToLocal,
              annotations: log.getAnnotations(index)
            };
            const captures = rig.map(camera => log.getCameraTimestamp(camera.name, index));
            const seconds = before ? getSweepSeconds(before.timestampNanoseconds, current.timestampNanoseconds) : 0;
            recordedMotion.setRecorded(before?.egoToLocal ?? current.egoToLocal, current.egoToLocal);
            odometryMotion.run();
            reference.setFrames(before, current);
            reference.run();
            const runCamera = ({raster, projected}: ReturnType<typeof addCamera>) => {
              if (seconds > 0) raster.setCaptureTimes(previousCaptures, captures, seconds);
              raster.run();
              projected.run();
            };
            for (const {lidar, cameras, fused} of modes) {
              lidar.run();
              for (const camera of cameras) runCamera(camera);
              fused.run();
            }
            for (const control of controls) runCamera(control);
            if (index >= window.firstScored) {
              for (const score of scores) score.stage.run();
              const summaries = await Promise.all(scores.map(score => score.stage.readSummary()));
              for (const [row, score] of scores.entries()) mergeSceneFlowTotals(score.totals, summaries[row].totals);
              if (controls.length) {
                const [classes, truth] = await Promise.all([
                  readWords(reference.columns.classCodes.buffer), readFloats(reference.columns.flow.buffer)
                ]);
                for (const {projected, diagnostics} of controls) {
                  const [validity, flow] = await Promise.all([
                    readWords(projected.columns.validity.buffer), readFloats(projected.columns.flow.buffer)
                  ]);
                  for (let point = 0; point < classes.length; point++) {
                    if (!classes[point] || !validity[point]) continue;
                    const base = 3 * point;
                    const epe = Math.hypot(flow[base] - truth[base],
                      flow[base+1] - truth[base+1], flow[base+2] - truth[base+2]);
                    diagnostics.all.push(epe);
                    if (classes[point] === SCENE_FLOW_CLASS_CODE.background) diagnostics.background.push(epe);
                  }
                }
              }
            }
            before = current;
            previousCaptures = captures;
          } finally {
            closeFrame(frame);
          }
        }
        const predictions = modes.flatMap(mode => mode.scores.map(({variant, stage, totals}) => result(variant, stage, totals)));
        const diagnostics = controls.map(({score, diagnostics}) => result(score.variant, score.stage, score.totals, diagnostics));
        printTable(window, [...predictions, ...diagnostics]);
        const gainRows = predictions.filter(row => row.variant === 'LiDAR').map(row => {
          const before = ROUND_TWO_LIDAR_ACCURACY[window.name][row.compensationPoses];
          return {
            compensationPoses: row.compensationPoses,
            staticAccuracyChange: row.staticAccuracy === null ? null : row.staticAccuracy - before.staticAccuracy,
            dynamicAccuracyChange: row.dynamicAccuracy === null || before.dynamicAccuracy === null
              ? null : row.dynamicAccuracy - before.dynamicAccuracy
          };
        });
        console.log(`LiDAR accuracy change vs round two, ${window.name} window: ${JSON.stringify(gainRows)}`);
        expect(predictions).toHaveLength(12);
        for (const row of predictions) {
          const bound: Bounds = BOUNDS[window.name][row.variant];
          const what = `${row.variant} (${row.compensationPoses})`;
          expect(row.staticCount, what).toBeGreaterThan(window.name === 'static' ? 400000 : 810000);
          expect(row.coverage ?? 0, what).toBeGreaterThan(bound.minCoverage);
          expect(row.foregroundStatic ?? Infinity, what).toBeLessThan(bound.maxForegroundStatic);
          expect(row.background ?? Infinity, what).toBeLessThan(bound.maxBackground);
          expect(row.epe3Way ?? Infinity, what).toBeLessThan(bound.maxThreeWay);
          expect(row.staticAccuracy ?? 0, what).toBeGreaterThan(bound.minStaticAccuracy);
          expect(row.staticAccuracyCovered ?? 0, what).toBeGreaterThan(bound.minCoveredStaticAccuracy);
          if (bound.dynamic) {
            expect(row.dynamicCount, what).toBeGreaterThanOrEqual(2200);
            expect(row.coveredDynamicCount, what).toBeGreaterThanOrEqual(bound.dynamic.minCovered);
            expect(row.foregroundDynamic ?? Infinity, what).toBeLessThan(bound.dynamic.maxEpe);
            expect(row.dynamicAccuracy ?? -1, what).toBeGreaterThanOrEqual(bound.dynamic.minAccuracy);
            expect(row.dynamicAccuracyCovered ?? -1, what).toBeGreaterThanOrEqual(bound.dynamic.minCoveredAccuracy);
            if (row.variant === 'zero flow') {
              expect(row.coveredDynamicCount).toBe(row.dynamicCount);
              expect(row.dynamicAccuracy).toBe(0);
              expect(row.dynamicAccuracyCovered).toBe(0);
            }
          } else {
            expect(row.dynamicCount).toBe(0);
            expect(row.coveredDynamicCount).toBe(0);
            expect(row.foregroundDynamic).toBeNull();
            expect(row.dynamicAccuracy).toBeNull();
            expect(row.dynamicAccuracyCovered).toBeNull();
          }
        }
        if (window.name === 'dynamic') {
          for (const compensationPoses of ['recorded', 'odometry']) {
            const rows = predictions.filter(row => row.compensationPoses === compensationPoses);
            const lidar = rows.find(row => row.variant === 'LiDAR');
            const baseline = rows.find(row => row.variant === 'zero flow');
            expect(lidar?.foregroundDynamic ?? Infinity).toBeLessThan(baseline?.foregroundDynamic ?? 0);
          }
        } else {
          for (const row of diagnostics) {
            const bound = CONTROL_BOUNDS[row.variant];
            expect(row.coverage ?? 0, row.variant).toBeGreaterThan(bound.minCoverage);
            expect(row.background ?? Infinity, row.variant).toBeLessThan(bound.maxBackground);
            expect(row.backgroundMedian ?? Infinity, row.variant).toBeLessThan(bound.maxMedianBackground);
          }
          expect(diagnostics[2].background ?? Infinity).toBeLessThan(diagnostics[0].background ?? 0);
        }
      });
      expect(errors).toEqual([]);
    } finally {
      for (const resource of resources.reverse()) resource.destroy();
      device.destroy();
    }
  }, 300_000);
});
