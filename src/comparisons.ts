// Readouts that set each toolkit result beside the Argoverse 2 data it is checked against.

import type {DepthMetrics} from './perception/pipeline';
import type {DrivableSummary} from './stages/drivable';
import {MINIMUM_INTERIOR_POINTS, type OccupiedObjectsSummary} from './stages/occupied-objects';
import type {FlowSummary} from './stages/flow';
import type {FusionSummary} from './stages/fusion';
import type {LearnedCameraSummary} from './stages/learned-source';
import type {ObjectSummary} from './stages/objects';
import type {OdometryStep} from './stages/odometry';
import type {TrajectoryScore} from './stages/odometry-trajectory';
import type {Route, RouteScore} from './stages/route';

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
