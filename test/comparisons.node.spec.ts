import {describe, expect, it} from 'vitest';
import {
  getDynamicOccupancyComparison, getInferenceScheduleComparison, getOnlineMapComparison, getSceneFlowComparison, type Comparison
} from '../src/comparisons';
import {DynamicOccupancyMetrics} from '../src/stages/dynamic-occupancy-reference';
import {selectInferenceCameras} from '../src/stages/inference-schedule';
import {emptySceneFlowTotals, summarizeSceneFlow} from '../src/stages/scene-flow-metrics';

const values = ({metrics}: Comparison) => Object.fromEntries(metrics.map(({label, value}) => [label, value]));

describe('opt-in comparison rows', () => {
  it('names selected cameras and distinguishes deadline, priority, carry and full refresh', () => {
    const labels = ['Front', 'Right', 'Left'];
    const signal = {
      holeFraction: 0.4, nearHoleFraction: 0.2, imageChange: 0.1,
      disagreement: 0.3, evidenceFraction: 0.5, evidenceHoleFraction: 0.1
    };
    const decision = selectInferenceCameras([signal, signal, signal], [4, 2, 1], 2);
    const row = getInferenceScheduleComparison({frameIndex: 4, k: 2, ...decision, refreshReason: null}, labels);
    expect(row.id).toBe('inference-schedule');
    expect(values(row)).toEqual({
      'Cameras inferred': '2 / 3 · Front, Right',
      Front: 'Ran · deadline',
      Right: 'Ran · priority',
      Left: 'Carried'
    });
    expect(row.metrics[1].hint).toContain('holes 0.100');
    expect(row.metrics[1].hint).toContain('evidence coverage 50%');
    expect(row.metrics[1].hint).toContain('evidence holes 0.000');
    const refresh = getInferenceScheduleComparison({
      frameIndex: 4, k: 2, cameras: [0, 1, 2], priorities: [], refreshReason: 'seek'
    }, labels);
    expect(values(refresh)).toMatchObject({'Cameras inferred': '3 / 3 · full refresh', Front: 'Ran · refresh'});
    expect(refresh.metrics[0].hint).toContain('seek');
  });

  it('labels occupancy poses and formats forecast cohorts, stationary baselines and missing metrics', () => {
    const report = new DynamicOccupancyMetrics([1, 2]).summarize();
    const missing = values(getDynamicOccupancyComparison(report, 'recorded'));
    expect(missing).toMatchObject({
      'Ego poses': 'Recorded',
      'Annotated objects occupied': '–',
      'Drivable free / unknown / occupied': '– / – / –',
      'Moving-cell / moving-object median EPE': '– / –',
      '1 s forecast · all tracks': '– / – · stationary – / –'
    });
    report.occupancy.objectRecall = 0.957;
    report.velocity.movingObjects.median = 0.44;
    Object.assign(report.forecast[1].withCurrentOccupancy, {recall: 0.026, iou: 0.020, baselineRecall: 0, baselineIoU: 0});
    const row = getDynamicOccupancyComparison(report, 'odometry');
    expect(row.id).toBe('dynamic-occupancy');
    expect(values(row)).toMatchObject({
      'Ego poses': 'LiDAR odometry',
      'Annotated objects occupied': '96%',
      'Moving-cell / moving-object median EPE': '– / 0.44 m/s',
      '2 s forecast · tracks with current occupancy': '3% / 2% · stationary 0.0% / 0.0%'
    });
  });

  it('labels scene flow variants and poses, with em dashes for unscored classes', () => {
    expect(values(getSceneFlowComparison())).toMatchObject({'EPE 3-way': '—', Coverage: '—'});
    const totals = emptySceneFlowTotals();
    totals.background = {evaluated: 10, covered: 8, errorSum: 0.4, correct: 6};
    const row = getSceneFlowComparison({
      variant: 'LiDAR ICP', depthPoses: 'none', compensationPoses: 'odometry', totals, ...summarizeSceneFlow(totals)
    });
    expect(row.title).toBe('3D scene flow · LiDAR ICP');
    expect(row.id).toBe('scene-flow');
    expect(values(row)).toMatchObject({
      'Depth poses / compensation': 'none / odometry',
      'EPE 3-way': '0.050 m',
      'FG static / dynamic / BG EPE': '— / — / 0.050 m',
      Coverage: '80%',
      'Dynamic accuracy / covered': '— / —',
      'Static accuracy / covered': '60% / 75%',
      'Colour by speed': 'Slate → cyan → orange'
    });
    expect(row.metrics.find(metric => metric.label === 'Coverage')?.hint).toContain('8 of 10');
  });
});

it('labels online map pose and snapshot sweep, with missing values until scores exist', () => {
  const empty = getOnlineMapComparison(null, 'recorded');
  expect(empty.id).toBe('online-map');
  expect(empty.title).toBe('Online HD map');
  expect(values(empty)).toMatchObject({
    'Ego poses': 'Recorded', 'Extracted at sweep': '–', 'Lane Chamfer / capped': '– / –', 'Crosswalk IoU': '–'
  });
  const summary = {
    sweepCount: 20, observedCells: 500, roadCells: 250, curbCells: 0, markingCells: 0, crosswalkCells: 0,
    curbLines: 0, markingLines: 0, agreement: null,
    convergence: {curbThinning: true, markingThinning: true, simplification: true},
    tracing: {isolatedCells: 0, linkedSingletons: 0}
  };
  expect(values(getOnlineMapComparison(summary, 'odometry', 43, 1000))).toMatchObject({
    'Ego poses': 'LiDAR odometry', 'Extracted at sweep': '44',
    'Accumulated sweeps': '20', 'Observed grid / road cells': '500 (50%) / 250'
  });
  const nonfinite = {...summary, observedCells: Infinity, roadCells: NaN};
  expect(values(getOnlineMapComparison(nonfinite, 'odometry', 43, 1000))['Observed grid / road cells']).toBe('– (–) / –');
});
