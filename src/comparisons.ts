// Readouts that set each toolkit result beside the Argoverse 2 data it is checked against.

import type {DepthMetrics} from './perception/pipeline';
import type {DrivableSummary} from './stages/drivable';
import {MINIMUM_INTERIOR_POINTS, type OccupiedObjectsSummary} from './stages/occupied-objects';
import type {FlowSummary} from './stages/flow';
import type {OnlineMapSummary} from './stages/online-map';
import type {PoseSource} from './feature-options';
import type {FusionSummary} from './stages/fusion';
import type {LearnedCameraSummary} from './stages/learned-source';
import type {ObjectSummary} from './stages/objects';
import type {OdometryStep} from './stages/odometry';
import type {TrajectoryScore} from './stages/odometry-trajectory';
import type {Route, RouteScore} from './stages/route';
import type {DynamicOccupancyMetrics} from './stages/dynamic-occupancy-reference';
import {INFERENCE_WEIGHTS, inferenceForceAge} from './stages/inference-schedule';
import type {InferenceDecision} from './stages/learned-schedule';
import type {SceneFlowProvenance} from './stages/scene-flow-camera';
import type {SceneFlowEvaluationStage} from './stages/scene-flow-evaluation';

/** One toolkit capability beside the Argoverse data it is checked against. */
export type Comparison = {
  id: string;
  title: string;
  /** Toolkit operators that produce the live result. */
  toolkit: string;
  /** The Argoverse 2 data the result is compared with. */
  reference: string;
  metrics: {label: string; value: string; hint: string}[];
};

const MISSING = '–';

function formatShare(part: number, whole: number): string {
  if (!(whole > 0)) return MISSING;
  const share = (100 * part) / whole;
  // Shares near the ends keep a decimal so that "100%" is not a rounding of 99.6%.
  return `${share > 99 || share < 1 ? share.toFixed(1) : share.toFixed(0)}%`;
}

function formatNumber(value: number, digits: number, unit = ''): string {
  return Number.isFinite(value) ? `${value.toFixed(digits)}${unit}` : MISSING;
}

/** Camera depth from motion stereo, scored against the LiDAR depth seen through the same pixels. */
export function getDepthComparison(metrics: readonly DepthMetrics[]): Comparison {
  const scored = metrics.filter(camera => camera.valid && camera.validCount > 0);
  const pairs = scored.reduce((total, camera) => total + camera.validCount, 0);
  const mean = (pick: (camera: DepthMetrics) => number) =>
    pairs === 0
      ? Number.NaN
      : scored.reduce((total, camera) => total + pick(camera) * camera.validCount, 0) / pairs;
  const byAccuracy = [...scored].sort((first, second) => first.deltaBelow125 - second.deltaBelow125);
  const describe = (camera: DepthMetrics | undefined) =>
    camera
      ? `${camera.camera.replace('ring_', '').replace('_', ' ')} ${(100 * camera.deltaBelow125).toFixed(0)}%`
      : MISSING;
  return {
    id: 'depth',
    title: 'Camera depth',
    toolkit: 'GPUImagePlaneSweepDepth · GPUPerceptionMetrics',
    reference: 'LiDAR sweep',
    metrics: [
      {
        label: 'Within 25% of LiDAR',
        value: formatShare(mean(camera => camera.deltaBelow125), 1),
        hint: 'Share of pixels where the camera depth and the LiDAR depth differ by a ratio below 1.25, over all seven cameras. Camera depth needs two earlier frames, so it is empty just after a seek.'
      },
      {
        label: 'Absolute relative error',
        value: formatNumber(mean(camera => camera.absoluteRelative), 3),
        hint: 'Mean of |camera − LiDAR| / LiDAR over pixels where both have depth.'
      },
      {
        label: 'Best camera',
        value: describe(byAccuracy.at(-1)),
        hint: 'The camera with the largest share of pixels within 25% of LiDAR.'
      },
      {
        label: 'Worst camera',
        value: describe(byAccuracy[0]),
        hint: 'The camera with the smallest share of pixels within 25% of LiDAR. Repeating structure and glare mislead motion stereo.'
      },
      {
        label: 'Pixels compared',
        value: pairs.toLocaleString(),
        hint: 'Working pixels where both the camera depth and a LiDAR return are present.'
      }
    ]
  };
}

export function getOccupancyComparison(summary: DrivableSummary): Comparison {
  return {
    id: 'occupancy',
    title: 'Free space',
    toolkit: 'GPUBirdsEyeViewFusion · GPUPerceptionMetrics',
    reference: 'HD map drivable area',
    metrics: [
      {
        label: 'Drivable area seen free',
        value: formatShare(summary.freeDrivableCells, summary.observedDrivableCells),
        hint: 'Share of the map’s drivable cells in view that the fused occupancy found free. The rest is occupied, mostly by vehicles.'
      },
      {
        label: 'Free space on the road',
        value: formatShare(summary.freeDrivableCells, summary.freeCells),
        hint: 'Share of observed free space that lies inside the drivable area. Pavements, lawns and car parks are free but not drivable.'
      },
      {
        label: 'Mask IoU',
        value: formatNumber(summary.intersectionOverUnion, 2),
        hint: 'Intersection over union of observed free space and drivable area, on covered cells.'
      }
    ]
  };
}

export function getObstacleComparison(summary: OccupiedObjectsSummary): Comparison {
  return {
    id: 'obstacles',
    title: 'Obstacles',
    toolkit: 'GPUBirdsEyeViewFusion',
    reference: '3D box annotations',
    metrics: [
      {
        label: 'Annotated objects occupied',
        value: `${summary.foundObjects} of ${summary.eligibleObjects}`,
        hint: `Annotated objects inside the map, with at least ${MINIMUM_INTERIOR_POINTS} LiDAR returns, whose footprint holds an occupied cell.`
      },
      {
        label: 'Road obstacles annotated',
        value: formatShare(summary.occupiedRoadCellsInBoxes, summary.occupiedRoadCells),
        hint: 'Share of occupied cells inside the drivable area that lie in an annotated box. The rest is unannotated structure, or depth error lifting the road into the obstacle band.'
      }
    ]
  };
}

export function getRouteComparison(route: Route, score: RouteScore | null): Comparison {
  const reached = score !== null;
  return {
    id: 'route',
    title: 'Route',
    toolkit: 'GPUCostDistance · GPUCostDistancePath',
    reference: 'trajectory the car drove (ego poses)',
    metrics: [
      {
        label: 'Planned / driven length',
        value: reached
          ? `${score.routeLength.toFixed(1)} / ${score.drivenLength.toFixed(1)} m`
          : route.converged
            ? 'no route'
            : 'unresolved',
        hint: 'Length of the cheapest route through this frame’s occupancy, from the car to where the log says it was up to five seconds later, beside the length it drove.'
      },
      {
        label: 'Mean deviation',
        value: reached ? formatNumber(score.meanDeviation, 2, ' m') : MISSING,
        hint: 'Mean distance from the planned route to the driven path.'
      },
      {
        label: 'Largest deviation',
        value: reached ? formatNumber(score.maximumDeviation, 2, ' m') : MISSING,
        hint: 'Largest distance from the planned route to the driven path.'
      }
    ]
  };
}

/** LiDAR odometry chained since the last seek, against the ego poses the log recorded. */
export function getOdometryComparison(
  step: OdometryStep | null,
  score: TrajectoryScore | null
): Comparison {
  const last = score?.steps.at(-1);
  return {
    id: 'odometry',
    title: 'Ego-motion',
    toolkit: 'GPUPointCloudICP · GPUPointCloudVoxelDownsample · GPUPointCloudFeatures',
    reference: 'ego poses (city_SE3_egovehicle)',
    metrics: [
      {
        label: 'This step',
        value: last
          ? `${(100 * last.translation).toFixed(1)} cm · ${((last.rotation * 180) / Math.PI).toFixed(2)}°`
          : MISSING,
        hint: 'Error of the sweep-to-sweep motion from point-to-plane ICP against the motion between the log’s two ego poses. Empty on the first sweep after a seek.'
      },
      {
        label: 'Drift since seek',
        value:
          score && score.pathLength > 0
            ? `${score.finalPositionError.toFixed(2)} m over ${score.pathLength.toFixed(0)} m`
            : MISSING,
        hint: 'Position error of the chained odometry at the current sweep, and the distance driven since the trail was started.'
      },
      {
        label: 'Relative drift',
        value: score && score.pathLength > 0 ? formatShare(score.relativeDrift, 1) : MISSING,
        hint: 'Drift as a share of the distance driven.'
      },
      {
        label: 'ICP',
        value: step
          ? `${step.status} · ${step.coarseIterations} + ${step.iterations} iterations`
          : MISSING,
        hint: 'Status and iteration counts of the coarse and fine registration passes.'
      }
    ]
  };
}

/** Dense image motion against the motion a static world would show, from LiDAR depth and ego poses. */
export function getFlowComparison(summary: FlowSummary | null): Comparison {
  const cameras = summary?.cameras.filter(camera => camera.validCount > 0) ?? [];
  const pixels = cameras.reduce((total, camera) => total + camera.validCount, 0);
  const above =
    cameras.reduce((total, camera) => total + camera.aboveThresholdFraction * camera.validCount, 0) /
    pixels;
  const byError = [...cameras].sort(
    (first, second) => first.medianEndPointError - second.medianEndPointError
  );
  const describe = (index: number) => {
    const camera = byError.at(index);
    return camera
      ? `${camera.camera.replace('ring_', '').replace('_', ' ')} ${camera.medianEndPointError.toFixed(2)} px`
      : MISSING;
  };
  return {
    id: 'flow',
    title: 'Image motion',
    toolkit: 'GPURasterDenseDisplacement',
    reference: 'static-world flow from LiDAR depth and ego poses',
    metrics: [
      {
        label: 'Best camera, median error',
        value: describe(0),
        hint: 'Median distance between the measured flow and the static-world flow, for the camera where they agree best.'
      },
      {
        label: 'Worst camera, median error',
        value: describe(-1),
        hint: 'The camera where they agree least. Lucas–Kanade flow loses track beyond roughly 10 to 20 px of motion per frame, which near structure beside the car exceeds.'
      },
      {
        label: `Residual above ${summary?.residualThreshold ?? 3} px`,
        value: pixels > 0 ? formatShare(above, 1) : MISSING,
        hint: 'Share of compared pixels where the two flows disagree by more than the threshold: independently moving objects, or flow that lost track.'
      },
      {
        label: 'Pixels compared',
        value: pixels > 0 ? pixels.toLocaleString() : MISSING,
        hint: 'Pixels with both a measured flow that passed its forward–backward check and a LiDAR return. Empty on the first frame after a seek.'
      }
    ]
  };
}

/**
 * Camera depth before and after the LiDAR-fitted scale, on LiDAR returns held out of the fit.
 */
export function getFusionComparison(summary: FusionSummary): Comparison {
  const scored = summary.cameras.filter(
    camera => camera.corrected && camera.before.valid && camera.after.valid && camera.after.validCount > 0
  );
  const pairs = scored.reduce((total, camera) => total + camera.after.validCount, 0);
  const mean = (pick: (camera: FusionSummary['cameras'][number]) => number) =>
    pairs === 0
      ? Number.NaN
      : scored.reduce((total, camera) => total + pick(camera) * camera.after.validCount, 0) / pairs;
  const scales = summary.cameras.filter(camera => camera.corrected).map(camera => camera.scale);
  const percent = (share: number) => (Number.isFinite(share) ? `${(100 * share).toFixed(0)}%` : MISSING);
  return {
    id: 'fusion',
    title: 'Fused depth',
    toolkit: 'GPUDepthScaleConsistency · GPUPerceptionMetrics',
    reference: 'LiDAR returns held out of the fit',
    metrics: [
      {
        label: 'Within 25%, before → after',
        value: `${percent(mean(camera => camera.before.deltaBelow125))} → ${percent(mean(camera => camera.after.deltaBelow125))}`,
        hint: 'Share of camera depth pixels within a ratio of 1.25 of LiDAR, as estimated and after each camera’s fitted scale. Scored only on the half of the LiDAR returns the fit did not use.'
      },
      {
        label: 'Relative error, before → after',
        value: `${formatNumber(mean(camera => camera.before.absoluteRelative), 3)} → ${formatNumber(mean(camera => camera.after.absoluteRelative), 3)}`,
        hint: 'Mean of |camera − LiDAR| / LiDAR on the held-out returns. One scale per camera removes a bias; it cannot repair wrong matches.'
      },
      {
        label: 'Scale, smallest to largest',
        value: scales.length
          ? `${Math.min(...scales).toFixed(3)} – ${Math.max(...scales).toFixed(3)}`
          : MISSING,
        hint: 'The filtered factor applied to each camera’s depth. Above one means motion stereo read near.'
      },
      {
        label: 'Fused pixels, from LiDAR',
        value: `${summary.fusedCount.toLocaleString()}, ${formatShare(summary.lidarCount, summary.fusedCount)}`,
        hint: 'Pixels with depth after fusion, and the share that are LiDAR returns. The rest is scaled camera depth filling in between them.'
      }
    ]
  };
}

/** Boxes and tracks from the LiDAR sweep alone, against the annotated boxes and track ids. */
export function getObjectComparison(summary: ObjectSummary, identitySwitches: number): Comparison {
  const scoredDetections = summary.matchedReferences + summary.falseDetections;
  return {
    id: 'objects',
    title: 'Objects and tracks',
    toolkit:
      'GPUPointCloudSMRF · GPURasterConnectedComponents · GPUObjectBoxes3D · GPUObjectTracks3D',
    reference: '3D box annotations and track ids',
    metrics: [
      {
        label: 'Annotated objects found',
        value: `${summary.matchedReferences} of ${summary.findableReferences}`,
        hint: 'Annotated objects within 48 m holding at least 20 LiDAR returns, with a detection whose centre is their mutual nearest within 2 m.'
      },
      {
        label: 'Detections that are annotated',
        value: `${summary.matchedReferences} of ${scoredDetections}`,
        hint: 'Of the detections within 5 m of the drivable area, where Argoverse annotates. Nothing classifies the clusters, so poles, trees and wall fragments are detected too.'
      },
      {
        label: 'Box overlap (IoU)',
        value: formatNumber(summary.meanIntersectionOverUnion, 2),
        hint: 'Mean 3D intersection over union of matched detections with their annotations. LiDAR sees only the near faces of an object, so fitted boxes come out small.'
      },
      {
        label: 'Centre error',
        value: formatNumber(summary.meanCentreError, 2, ' m'),
        hint: 'Mean distance between matched detection and annotation centres.'
      },
      {
        label: 'Tracks confirmed / live',
        value: `${summary.confirmedTracks} / ${summary.liveTracks}`,
        hint: 'Tracks with enough consecutive hits to be confirmed, of all tracks alive this sweep.'
      },
      {
        label: 'Identity switches since seek',
        value: `${identitySwitches}`,
        hint: 'Times an annotated track was matched to a detection with a different track id than at its previous match.'
      }
    ]
  };
}

/**
 * MoGe-2 per camera with its scale fitted to an anchor, against LiDAR: motion stereo (LiDAR is
 * never seen), or half the LiDAR returns (scored on the other half).
 */
export function getLearnedComparison(
  readout: {cameras: readonly LearnedCameraSummary[]; coverage: number} | null,
  anchor: 'stereo' | 'lidar',
  model: 'MoGe-2' | 'PromptDA' = 'MoGe-2'
): Comparison {
  const cameras = readout?.cameras ?? null;
  const coverage = readout?.coverage ?? Number.NaN;
  const percent = (share: number) => (Number.isFinite(share) ? `${(100 * share).toFixed(0)}%` : MISSING);
  const mean = (pick: (camera: LearnedCameraSummary) => LearnedCameraSummary['raw']) => {
    const scored = (cameras ?? []).filter(camera => pick(camera).valid && pick(camera).validCount > 0);
    const pairs = scored.reduce((total, camera) => total + pick(camera).validCount, 0);
    const average = (value: (score: LearnedCameraSummary['raw']) => number) =>
      pairs === 0 ? Number.NaN : scored.reduce((total, camera) => total + value(pick(camera)) * pick(camera).validCount, 0) / pairs;
    return {delta: average(score => score.deltaBelow125), relative: average(score => score.absoluteRelative)};
  };
  const raw = mean(camera => camera.raw);
  const aligned = mean(camera => camera.aligned);
  const scales = (cameras ?? []).map(camera => camera.scale).filter(Number.isFinite);
  return {
    id: anchor === 'stereo' ? 'learned' : 'learned-lidar',
    title: anchor === 'stereo' ? 'Learned depth (cameras only)' : 'Learned depth + LiDAR',
    toolkit:
      model === 'PromptDA'
        ? 'Prompt Depth Anything ViT-S, LiDAR-prompted · GPUDepthScaleConsistency · GPUPerceptionMetrics'
        : 'GPUImageGeometryEstimate (MoGe-2) · GPUDepthScaleConsistency · GPUPerceptionMetrics',
    reference:
      anchor === 'stereo'
        ? 'LiDAR sweep (not used by the model or the scale)'
        : 'LiDAR returns held out of the scale fit',
    metrics: cameras
      ? [
          {
            label: 'Within 25%, model → aligned',
            value: `${percent(raw.delta)} → ${percent(aligned.delta)}`,
            hint: 'Share of pixels within a ratio of 1.25 of LiDAR: with the model’s own metric scale, then after each camera’s scale and local scale field are fitted to its anchor and its neighbouring cameras.'
          },
          {
            label: 'Relative error, model → aligned',
            value: `${formatNumber(raw.relative, 3)} → ${formatNumber(aligned.relative, 3)}`,
            hint: 'Mean of |learned − LiDAR| / LiDAR over pixels where both have depth.'
          },
          {
            label: 'Pixels with depth',
            value: percent(coverage),
            hint: 'Share of all working pixels with aligned learned depth. Motion stereo reaches 15–20%; the model also covers untextured road and walls.'
          },
          {
            label: 'Scale, smallest to largest',
            value: scales.length ? `${Math.min(...scales).toFixed(3)} – ${Math.max(...scales).toFixed(3)}` : MISSING,
            hint: 'Filtered factor applied to the model’s depth per camera before the local field.'
          }
        ]
      : [{label: 'Status', value: anchor === 'stereo' ? 'Select “Learned” to run' : 'Select “Learned + LiDAR” to run', hint: `${model} runs only while its source is on display: it costs tens to hundreds of milliseconds per camera.`}]
  };
}

export function getInferenceScheduleComparison(
  decision: InferenceDecision,
  rigLabels: readonly string[]
): Comparison {
  const total = rigLabels.length;
  const forceAge = inferenceForceAge(total, decision.k);
  const {cameras, priorities, refreshReason} = decision;
  const contribution = (value: number, weight: number) =>
    (weight * (Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0)).toFixed(3);
  return {
    id: 'inference-schedule',
    title: 'Inference schedule',
    toolkit: 'GPU signal kernels · MoGe-2 or PromptDA',
    reference: 'Motion-stereo depth or LiDAR prompt returns',
    metrics: [
      {
        label: 'Cameras inferred',
        value: refreshReason
          ? `${total} / ${total} · full refresh`
          : `${cameras.length} / ${total} · ${cameras.map(camera => rigLabels[camera]).join(', ')}`,
        hint: refreshReason
          ? `Full refresh due to ${refreshReason}. Every camera gets a fresh key for this frame.`
          : `Budget of ${decision.k} cameras. At age ${forceAge} frames, a camera takes priority over content scores.`
      },
      ...rigLabels.map((label, camera) => {
        const priority = priorities.find(each => each.camera === camera);
        if (refreshReason) return {label, value: 'Ran · refresh', hint: 'A fresh key was measured on this frame.'};
        if (!priority) return {label, value: MISSING, hint: 'No priority was measured for this camera.'};
        const {age, score, signals, forced} = priority;
        const weights = INFERENCE_WEIGHTS;
        const weighted = [
          `age ${contribution(age / forceAge, weights.age)}`,
          `holes ${contribution(signals.holeFraction, weights.holeFraction)}`,
          `near holes ${contribution(signals.nearHoleFraction, weights.nearHoleFraction)}`,
          `image change ${contribution(signals.imageChange, weights.imageChange)}`,
          `disagreement ${contribution(signals.disagreement, weights.disagreement)} (evidence coverage ${formatShare(signals.evidenceFraction, 1)})`
        ];
        if (Number.isFinite(signals.evidenceHoleFraction)) {
          weighted.push(`evidence holes ${contribution(signals.evidenceHoleFraction, weights.evidenceHoleFraction)}`);
        }
        return {
          label,
          value: cameras.includes(camera) ? (forced ? 'Ran · deadline' : 'Ran · priority') : 'Carried',
          hint: `Age ${age} frames, score ${score.toFixed(3)}. Score weights contribute ${weighted.join(' · ')}.`
        };
      })
    ]
  };
}

export type DynamicOccupancyReport = ReturnType<DynamicOccupancyMetrics['summarize']>;

export function getDynamicOccupancyComparison(
  report: DynamicOccupancyReport,
  poseSource: 'recorded' | 'odometry'
): Comparison {
  const {occupancy, velocity, forecast} = report;
  const share = (value: number | null) => value === null ? MISSING : formatShare(value, 1);
  const speed = (value: number | null) => formatNumber(value ?? NaN, 2, ' m/s');
  return {
    id: 'dynamic-occupancy',
    title: 'Persistent occupancy and flow',
    toolkit: 'GPUVolumeOccupancyFusion · GPURasterReprojection · GPURasterDenseDisplacement',
    reference: 'Argoverse boxes and tracks · HD map',
    metrics: [
      {
        label: 'Ego poses',
        value: poseSource === 'recorded' ? 'Recorded' : 'LiDAR odometry',
        hint: `Pose source used to carry the grid forward. Scores aggregate ${report.frames} ${report.frames === 1 ? 'sweep' : 'sweeps'} since the last restart.`
      },
      {
        label: 'Annotated objects occupied',
        value: share(occupancy.objectRecall),
        hint: `${occupancy.foundObjects} of ${occupancy.eligibleObjects} in-grid annotated objects with at least ${MINIMUM_INTERIOR_POINTS} LiDAR returns have an occupied cell.`
      },
      {
        label: 'Occupied road within boxes',
        value: share(occupancy.occupiedRoadShareInBoxes),
        hint: 'Share of occupied drivable cells inside an annotated footprint.'
      },
      {
        label: 'Drivable free / unknown / occupied',
        value: [occupancy.drivableFree, occupancy.drivableUnknown, occupancy.drivableOccupied].map(share).join(' / '),
        hint: 'Shares of all cells in the HD map drivable mask.'
      },
      {
        label: 'Observed grid',
        value: share(occupancy.observedGridShare),
        hint: 'Share of grid cells with a valid occupancy state.'
      },
      {
        label: 'Moving footprint occupied',
        value: share(velocity.movingCoverage.occupiedFootprintShare),
        hint: 'Share of cells within moving annotated boxes that are occupied and scored for velocity.'
      },
      {
        label: 'Moving-cell / moving-object median EPE',
        value: [velocity.movingCells.median, velocity.movingObjects.median].map(speed).join(' / '),
        hint: 'Median vector error against annotated track velocity, per occupied cell and for one median velocity per scored box-sweep.'
      },
      {
        label: 'Static-box median EPE',
        value: speed(velocity.staticBoxCells.median),
        hint: 'Median velocity vector error on occupied cells in static annotated boxes.'
      },
      {
        label: 'Static false motion',
        value: share(velocity.staticFalseMotion),
        hint: 'Share of occupied cells outside moving boxes that are marked dynamic.'
      },
      ...forecast.flatMap(stats => [
        {label: 'all tracks', scores: stats},
        {label: 'tracks with current occupancy', scores: stats.withCurrentOccupancy}
      ].map(({label, scores}) => ({
        label: `${stats.horizon} s forecast · ${label}`,
        value: `${share(scores.recall)} / ${share(scores.iou)} · stationary ${share(scores.baselineRecall)} / ${share(scores.baselineIoU)}`,
        hint: 'Recall and intersection over union for forecast cells above 0.5 probability against future moving-box footprints, beside the scores if current occupancy stays in place.'
      })))
    ]
  };
}

export type SceneFlowReadout = Awaited<ReturnType<SceneFlowEvaluationStage['readSummary']>> & {variant: string};

export function getSceneFlowComparison(
  summary?: SceneFlowReadout,
  variant?: {variant: string} & Pick<SceneFlowProvenance, 'compensationPoses'> & Partial<Pick<SceneFlowProvenance, 'depthPoses'>>
): Comparison {
  const missing = '—';
  const details = summary ?? variant;
  const metres = (value?: number | null) => value == null || !Number.isFinite(value) ? missing : formatNumber(value, 3, ' m');
  const share = (value?: number | null) => value == null || !Number.isFinite(value) ? missing : formatShare(value, 1);
  return {
    id: 'scene-flow',
    title: details ? `3D scene flow · ${details.variant}` : '3D scene flow',
    toolkit: 'GPURasterSceneFlow · GPUPointCloudICP',
    reference: 'Argoverse 2 box tracks and recorded ego motion',
    metrics: [
      {
        label: 'Depth poses / compensation',
        value: details ? `${details.depthPoses ?? missing} / ${details.compensationPoses}` : missing,
        hint: 'Pose source used to estimate raster depth and pose source used to remove inter-sweep ego motion. Camera poses use the recorded capture-to-sweep bridge.'
      },
      {
        label: 'EPE 3-way',
        value: metres(summary?.epe3Way),
        hint: 'Mean of the available foreground-static, foreground-dynamic and background EPEs, giving each represented class equal weight.'
      },
      {
        label: 'FG static / dynamic / BG EPE',
        value: [summary?.epe.foregroundStatic, summary?.epe.foregroundDynamic, summary?.epe.background].map(metres).join(' / '),
        hint: 'Mean Euclidean vector error in metres per sweep on covered returns in each class. Foreground comes from box tracks. Reference speed above 0.5 m/s is dynamic.'
      },
      {
        label: 'Coverage',
        value: share(summary?.coverage),
        hint: summary
          ? `${summary.covered.toLocaleString()} of ${summary.evaluated.toLocaleString()} evaluated LiDAR returns have a valid estimate.`
          : 'Fraction of evaluated LiDAR returns with a valid estimate.'
      },
      {
        label: 'Dynamic accuracy / covered',
        value: `${share(summary?.dynamicAccuracy)} / ${share(summary?.dynamicAccuracyCovered)}`,
        hint: 'Fraction of reference-dynamic returns predicted above 0.5 m/s, first over all evaluated dynamic returns and then over those with an estimate.'
      },
      {
        label: 'Static accuracy / covered',
        value: `${share(summary?.staticAccuracy)} / ${share(summary?.staticAccuracyCovered)}`,
        hint: 'Fraction of foreground-static and background returns predicted at or below 0.5 m/s, first over all such evaluated returns and then over those with an estimate.'
      },
      {
        label: 'Colour by speed',
        value: 'Slate → cyan → orange',
        hint: 'Slate marks static returns, cyan marks motion just above 0.5 m/s and orange marks speeds of 8 m/s or more. Muted grey marks returns without flow. Camera mode shows the selected depth cloud.'
      }
    ]
  };
}

export function getOnlineMapComparison(
  summary: OnlineMapSummary | null, poseSource: PoseSource, frameIndex?: number, gridCells = 0
): Comparison {
  const share = (value?: number) => value !== undefined && Number.isFinite(value) ? formatShare(value, 1) : MISSING;
  const metres = (value?: number) => formatNumber(value ?? NaN, 3, ' m');
  const count = (value?: number) => value !== undefined && Number.isFinite(value) ? value.toLocaleString() : MISSING;
  const coverage = summary && Number.isFinite(summary.observedCells) && Number.isFinite(gridCells)
    ? formatShare(summary.observedCells, gridCells)
    : MISSING;
  const markings = summary?.agreement?.markings;
  const curbs = summary?.agreement?.curbs;
  const elevation = summary?.agreement?.elevation;
  return {
    id: 'online-map',
    title: 'Online HD map',
    toolkit: 'GPUTerrainDerivatives · GPURasterRankFilter · GPURasterSkeleton · GPULineSimplification · GPUPerceptionMetrics',
    reference: 'Argoverse painted lane boundaries, crosswalks, drivable edges and vector-map elevations',
    metrics: [
      {
        label: 'Ego poses',
        value: poseSource === 'recorded' ? 'Recorded' : 'LiDAR odometry',
        hint: 'Pose source used to place successive LiDAR sweeps in the local map.'
      },
      {
        label: 'Extracted at sweep',
        value: summary && frameIndex !== undefined ? count(frameIndex + 1) : MISSING,
        hint: 'One-based log sweep of the latest completed map. Scores and layers use this snapshot.'
      },
      {
        label: 'Accumulated sweeps',
        value: count(summary?.sweepCount),
        hint: 'Sweeps in the snapshot since the accumulation restarted.'
      },
      {
        label: 'Observed grid / road cells',
        value: summary ? `${count(summary.observedCells)} (${coverage}) / ${count(summary.roadCells)}` : MISSING,
        hint: 'Grid cells with observed elevation and cells on the reconstructed road surface.'
      },
      {
        label: 'Lane Chamfer / capped',
        value: `${metres(markings?.chamfer)} / ${metres(markings?.truncatedChamfer)}`,
        hint: 'Mean of the two directed nearest distances between sampled lane markings and painted reference lines on observed cells. The second metric caps each distance at 1 m.'
      },
      {
        label: 'Lane precision / recall within 0.5 m',
        value: `${share(markings?.precisionHalfMetre)} / ${share(markings?.recallHalfMetre)}`,
        hint: 'Share of reconstructed marking samples near a painted reference line, then share of reference samples near a reconstruction, on observed cells.'
      },
      {
        label: 'Lane precision / recall within 1 m',
        value: `${share(markings?.precisionOneMetre)} / ${share(markings?.recallOneMetre)}`,
        hint: 'The same two directed shares with a 1 m gate.'
      },
      {
        label: 'Crosswalk IoU',
        value: share(summary?.agreement?.crosswalks.iou),
        hint: 'Intersection over union of detected and annotated crossing cells within the observed mask.'
      },
      {
        label: 'Median curb distance',
        value: metres(curbs?.medianCurbToBoundary),
        hint: 'Median distance from a detected curb cell centre to the dissolved drivable-area boundary.'
      },
      {
        label: 'Curb recall within 0.5 m / 1 m',
        value: `${share(curbs?.recallHalfMetre)} / ${share(curbs?.recallOneMetre)}`,
        hint: 'Share of observed reference boundary samples within each distance of a detected curb cell.'
      },
      {
        label: 'Elevation median error / bias',
        value: `${metres(elevation?.medianAbsoluteError)} / ${metres(elevation?.bias)}`,
        hint: `Median absolute error and mean signed error (reconstructed minus reference) at ${count(elevation?.vertices)} observed reference vertices.`
      }
    ]
  };
}
