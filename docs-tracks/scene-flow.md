# 3D scene flow

## Method and conventions

Outputs are attached to the current LiDAR return or camera pixel. A flow vector is
`p_now − p_then`, with the earlier surface position expressed in the current ego frame.
The axes are x forward, y left and z up. The units are metres per sweep. Speed is the
vector length divided by the interval between LiDAR timestamps, and dynamic means strictly
above 0.5 m/s. CPU and GPU scoring compare packed predictions with float32 squared lengths
and a float32 threshold. An axial displacement stored as float32 0.05 m over 100 ms is static.

**Ego motion and provenance.** All estimators share a row-major, 12-word float32 column for
current ego to previous ego. Recorded mode composes
`inverse(previousEgoToLocal) · currentEgoToLocal` in float64 before upload. Odometry mode
reorders the toolkit's GPU column-major 4 × 4, with no pose readback. `compensationPoses`
labels this choice. `depthPoses` is `recorded` for motion stereo, fused depth and
stereo-anchored MoGe-2. It is `none` for direct LiDAR flow, LiDAR depth and the full-refresh
PromptDA depth anchored to LiDAR. Fused scene flow inherits its camera input's depth label.
The camera capture-to-sweep bridge in `ArgoverseLog.getCameraToEgoAt` uses recorded poses for
all camera variants.

**Camera flow.** One `CameraSceneFlowStage` per depth and compensation pair retains the prior
depth, validity and camera extrinsics. Glue packs `GPURasterSceneFlow` calibration on the GPU
and splits interleaved current-to-previous image flow into U and V. The operator uses inverse
depth interpolation and returns previous minus current, which the stage negates. For
`depthTiming: 'capture'` (stereo, MoGe-2), it scales displacement by sweep interval divided
by capture interval, assuming constant velocity, and rejects nonpositive or more-than-double
capture intervals. For `depthTiming: 'sweep'` (LiDAR, fused depth, LiDAR-prompted PromptDA),
it preserves displacement and rejects a nonpositive capture interval or more than 20%
relative mismatch by default. The depth range is [0.5, 200] m. Positive-weight taps must
span at most 0.6 m. Sweep displacement along the previous viewing ray is limited to 1.5 m.
Projection uses the first camera with a valid axial LiDAR depth within 5 cm of the return.
The chosen pixel's flow validity controls coverage.

**LiDAR flow.** Glue compensates the previous non-ground sweep and selects up to 32 clusters
by current box-centre distance. Selection uses pose-free object labels, centres and sizes,
with a minimum of three labelled non-ground returns. Each slot gathers up to 256 current
points and 512 prior points. It samples in sweep order and pads its aligned buffers outside
the local search grid. The previous crop follows current box geometry expanded by 2.1 m.
Two `GPUPointCloudICP` calls use point-to-point fitting and Tukey weights. The 12-iteration
coarse pass starts at identity with a 2.1 m radius and 1.8 m Tukey scale. It seeds the
eight-iteration fine pass with a 0.6 m radius and 0.45 m Tukey scale. Fits need accepted
status, three inliers, at least 35% inliers and RMS at most 0.4 m. The motion gate compares
the fitted transform and identity on the same gathered returns with mean squared
nearest-neighbour loss. Unmatched rows pay the squared fine radius. Measured flow is
published when improvement exceeds 0.0016 m². Confidence is the inlier fraction divided
by `1 + RMS/0.4`. Other non-ground returns get valid zero flow and zero fit confidence.

**Fused flow.** Camera confidence uses at least three samples per detection, coverage,
within-cluster RMS scatter and each sample's deviation from the cluster mean. GPU atomics
accumulate fixed-point vector and energy moments with nearest rounding and ties to even,
as does the CPU oracle. Coverage, scatter and confidence comparisons use float32 on
both paths. A camera sample at or above the confidence floor blends with LiDAR
within 0.35 m. For larger disagreements the higher-confidence estimate wins. Ties favour
LiDAR. Missing or low-confidence pairs use the LiDAR fallback. The operation runs in
LiDAR return order.

**Reference and metrics.** Recorded poses and matched AV2 tracks define
`p_then = inverse(M) · B_previous · inverse(B_current) · p_now`. The GPU applies a displacement
transform `[(I − R) | −t]`, formed in float64 from the transform `[R | t]` for `p_then`.
This preserves small displacements at longer range. New-track interiors are
excluded. Background has zero flow. The first covering box in annotation order owns
overlapping returns. Scoring uses SMRF because the mirror has no AV2 ground-height raster.
It also excludes ego-body returns and requires `abs(x) < 50` and `abs(y) < 50` m. Class
EPE is mean Euclidean error on covered foreground-static, foreground-dynamic or
background returns. EPE 3-way averages available class means equally. All-return accuracy
includes uncovered returns in its denominator. Covered accuracy uses covered returns
only. Coverage is the fraction of evaluated returns with a prediction. The GPU reduces
each result to twelve words, and pure TypeScript pools counts and sums before taking means.

## Files

| File | Responsibility |
| --- | --- |
| `src/stages/scene-flow-ego-motion.ts` | Recorded-pose upload, odometry layout conversion and sweep timing |
| `src/stages/scene-flow-camera.ts` | Toolkit camera lift, history, timing policy and depth rejection |
| `src/stages/scene-flow-projection.ts` | Camera estimate sampling at visible LiDAR returns |
| `src/stages/scene-flow-lidar.ts` | Cluster gathering, coarse/fine toolkit ICP and significance testing |
| `src/stages/scene-flow-fused.ts` | GPU confidence fusion and CPU oracle |
| `src/stages/scene-flow-reference.ts` | AV2 reference builder and GPU class labels |
| `src/stages/scene-flow-metrics.ts` | Pure scoring, accumulation and reported metrics |
| `src/stages/scene-flow-evaluation.ts` | Compact GPU score reduction |
| `test/scene-flow.reference.node.spec.ts` | Reference transforms, exclusions, class scores and packed speed boundary |
| `test/scene-flow.synthetic.browser.spec.ts` | Pose packing, camera timing and visibility, ICP and loss cap, gather capacity, fusion and GPU/CPU scoring |
| `test/scene-flow.real.browser.spec.ts` | Two real windows, both compensation modes, zero baselines and geometric controls |
| `test/scene-flow.learned.real.browser.spec.ts` | Full-refresh MoGe-2 and PromptDA real-window tests for both modes |
| `docs-tracks/scene-flow.md` | Track report, measurements and integration diffs |

## Measured results

These are the supplied round-three headless measurements. The supplied round-four run
reproduced the tables unchanged. EPE is in metres per sweep. FG and BG mean foreground and background. A static window
has no evaluable dynamic returns, so its dynamic EPE and accuracy are undefined. The
zero-flow estimate is evaluated in both pose groups using the same zeros and validity.
The CPU reference check found zero evaluable dynamic returns through frame 50. Frame 51
had 17, and frames 73–80 had 141–477 per frame.

### Main static window, scored frames 23–28

After warm-up from frame 20, each row evaluated 408,060 static and zero dynamic returns.

| Variant | Depth poses | Compensation | FG static EPE | BG EPE | EPE 3-way | Mean EPE | Static accuracy | Covered static accuracy | Coverage | Static covered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero flow | none | recorded | 0.0057 | 0.0000 | 0.0029 | 0.0001 | 1.0000 | 1.0000 | 1.0000 | 408060 |
| LiDAR | none | recorded | 0.0117 | 0.0130 | 0.0123 | 0.0130 | 0.9438 | 0.9438 | 1.0000 | 408060 |
| Camera / LiDAR depth | none | recorded | 0.1321 | 0.1661 | 0.1491 | 0.1651 | 0.0659 | 0.3924 | 0.1678 | 68486 |
| Camera / camera depth | recorded | recorded | 0.2747 | 0.3385 | 0.3066 | 0.3360 | 0.0062 | 0.0868 | 0.0715 | 29183 |
| Camera / fused depth | recorded | recorded | 0.1491 | 0.1715 | 0.1603 | 0.1708 | 0.0768 | 0.3635 | 0.2112 | 86185 |
| Fused scene flow | recorded | recorded | 0.0568 | 0.0162 | 0.0365 | 0.0170 | 0.9200 | 0.9200 | 1.0000 | 408060 |
| Zero flow | none | odometry | 0.0057 | 0.0000 | 0.0029 | 0.0001 | 1.0000 | 1.0000 | 1.0000 | 408060 |
| LiDAR | none | odometry | 0.0117 | 0.0151 | 0.0134 | 0.0151 | 0.9246 | 0.9246 | 1.0000 | 408060 |
| Camera / LiDAR depth | none | odometry | 0.1300 | 0.1679 | 0.1490 | 0.1668 | 0.0628 | 0.3744 | 0.1678 | 68486 |
| Camera / camera depth | recorded | odometry | 0.2753 | 0.3388 | 0.3071 | 0.3364 | 0.0060 | 0.0838 | 0.0715 | 29175 |
| Camera / fused depth | recorded | odometry | 0.1470 | 0.1730 | 0.1600 | 0.1721 | 0.0734 | 0.3477 | 0.2112 | 86185 |
| Fused scene flow | recorded | odometry | 0.0561 | 0.0183 | 0.0372 | 0.0190 | 0.9026 | 0.9026 | 1.0000 | 408060 |

### Main dynamic window, scored frames 68–80

After warm-up from frame 64, each row evaluated 823,731 static and 2,249 dynamic returns.

| Variant | Depth poses | Compensation | FG static EPE | FG dynamic EPE | BG EPE | EPE 3-way | Mean EPE | Dynamic accuracy | Static accuracy | Covered dynamic accuracy | Covered static accuracy | Coverage | Dynamic covered | Static covered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero flow | none | recorded | 0.0062 | 0.4662 | 0.0000 | 0.1575 | 0.0013 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 2249 | 823731 |
| LiDAR | none | recorded | 0.0106 | 0.2820 | 0.0064 | 0.0997 | 0.0072 | 0.6060 | 0.9680 | 0.6060 | 0.9680 | 1.0000 | 2249 | 823731 |
| Camera / LiDAR depth | none | recorded | 0.1329 | 0.2046 | 0.4330 | 0.2568 | 0.4317 | 0.0520 | 0.0254 | 1.0000 | 0.1696 | 0.1498 | 117 | 123578 |
| Camera / camera depth | recorded | recorded | 0.3281 | 0.4978 | 0.3091 | 0.3783 | 0.3096 | 0.0169 | 0.0038 | 0.8837 | 0.0935 | 0.0406 | 43 | 33523 |
| Camera / fused depth | recorded | recorded | 0.1285 | 0.2169 | 0.4085 | 0.2513 | 0.4071 | 0.0525 | 0.0288 | 1.0000 | 0.1693 | 0.1699 | 118 | 140244 |
| Fused scene flow | recorded | recorded | 0.0362 | 0.2728 | 0.0097 | 0.1062 | 0.0105 | 0.6336 | 0.9505 | 0.6336 | 0.9505 | 1.0000 | 2249 | 823731 |
| Zero flow | none | odometry | 0.0062 | 0.4662 | 0.0000 | 0.1575 | 0.0013 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 2249 | 823731 |
| LiDAR | none | odometry | 0.0085 | 0.2809 | 0.0077 | 0.0990 | 0.0084 | 0.6056 | 0.9574 | 0.6056 | 0.9574 | 1.0000 | 2249 | 823731 |
| Camera / LiDAR depth | none | odometry | 0.1347 | 0.2048 | 0.4309 | 0.2568 | 0.4296 | 0.0520 | 0.0262 | 1.0000 | 0.1744 | 0.1498 | 117 | 123577 |
| Camera / camera depth | recorded | odometry | 0.3289 | 0.5021 | 0.3076 | 0.3795 | 0.3081 | 0.0173 | 0.0039 | 0.9070 | 0.0957 | 0.0406 | 43 | 33523 |
| Camera / fused depth | recorded | odometry | 0.1292 | 0.2171 | 0.4065 | 0.2509 | 0.4052 | 0.0525 | 0.0296 | 1.0000 | 0.1741 | 0.1699 | 118 | 140243 |
| Fused scene flow | recorded | odometry | 0.0364 | 0.2718 | 0.0109 | 0.1064 | 0.0117 | 0.6332 | 0.9399 | 0.6332 | 0.9399 | 1.0000 | 2249 | 823731 |

LiDAR beat the 0.4662 m zero-flow baseline at full coverage with either compensation
source. Relative to round two, the motion gate improved LiDAR static accuracy by
**3.36 / 2.49 percentage points** in the static window and **4.32 / 3.89 points** in the
dynamic window, in recorded / odometry order. Dynamic accuracy held at **0.6060 / 0.6056**
to four decimals. Fused flow reached 0.6336 / 0.6332 dynamic accuracy with 0.9505 / 0.9399
static accuracy in the dynamic window.

### Learned static window, scored frames 23–25

Each row evaluated 204,617 static and zero dynamic returns. The model backends ran all
cameras per sweep during scoring.

| Variant | Depth poses | Compensation | FG static EPE | BG EPE | EPE 3-way | Static accuracy | Covered static accuracy | Coverage | Static covered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MoGe-2 | recorded | recorded | 0.4940 | 0.5869 | 0.5404 | 0.0063 | 0.0162 | 0.3866 | 79096 |
| PromptDA + LiDAR | none | recorded | 0.3519 | 0.3878 | 0.3699 | 0.0423 | 0.1035 | 0.4084 | 83556 |
| MoGe-2 | recorded | odometry | 0.4925 | 0.5856 | 0.5391 | 0.0065 | 0.0169 | 0.3867 | 79116 |
| PromptDA + LiDAR | none | odometry | 0.3506 | 0.3869 | 0.3687 | 0.0388 | 0.0951 | 0.4084 | 83560 |

### Learned dynamic window, scored frames 77–80

Each row evaluated 266,431 static and 1,239 dynamic returns. PromptDA used the LiDAR fit
half for its prompt and scale anchor. The common return set used for scoring includes
the fit-half returns.

| Variant | Depth poses | Compensation | FG static EPE | FG dynamic EPE | BG EPE | EPE 3-way | Dynamic accuracy | Static accuracy | Covered dynamic accuracy | Covered static accuracy | Coverage | Dynamic covered | Static covered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MoGe-2 | recorded | recorded | 0.8442 | 0.4463 | 0.7523 | 0.6809 | 0.1122 | 0.0029 | 1.0000 | 0.0136 | 0.2133 | 139 | 56952 |
| PromptDA + LiDAR | none | recorded | 0.3881 | 0.3970 | 0.6567 | 0.4806 | 0.1816 | 0.0041 | 0.9912 | 0.0123 | 0.3346 | 227 | 89323 |
| MoGe-2 | recorded | odometry | 0.8449 | 0.4461 | 0.7502 | 0.6804 | 0.1122 | 0.0031 | 1.0000 | 0.0146 | 0.2131 | 139 | 56899 |
| PromptDA + LiDAR | none | odometry | 0.3823 | 0.3955 | 0.6558 | 0.4779 | 0.1816 | 0.0047 | 0.9912 | 0.0141 | 0.3345 | 227 | 89314 |

### Geometric controls, scored frames 23–28

The camera lift used recorded static-world correspondences from `FlowStage.geometricFlow`
with LiDAR depth. Every control evaluated 408,060 static returns. The first two controls
allow unlimited along-ray motion. The default uses a 0.6 m tap spread and a 1.5 m/sweep
ray limit.

| Control | Depth poses | Compensation | FG static EPE | Mean BG EPE | EPE 3-way | Mean EPE | Median EPE | Median BG EPE | Static accuracy | Covered static accuracy | Coverage | Static covered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5 m taps | none | recorded | 0.0922 | 0.4498 | 0.2710 | 0.4428 | 0.0230 | 0.0227 | 0.1834 | 0.6703 | 0.2736 | 111646 |
| 0.3 m taps | none | recorded | 0.0689 | 0.4556 | 0.2622 | 0.4490 | 0.0169 | 0.0167 | 0.1723 | 0.7791 | 0.2212 | 90250 |
| Default | none | recorded | 0.0645 | 0.0544 | 0.0595 | 0.0546 | 0.0187 | 0.0184 | 0.1804 | 0.7451 | 0.2421 | 98789 |

Tight taps reduce the median and can still admit a coherent but incorrect depth surface.
The default ray guard reduces the heavy tail. In round two the legacy-to-default background
mean/median changed from **0.4503 / 0.0227 m** to **0.0544 / 0.0185 m**, with coverage changing
from **0.2736 to 0.2421**. Early CPU controls supported the 0.6 m compromise. With the same
1.5 m ray guard on a height-filtered background set, moving from 0.3 m to 0.6 m taps increased
coverage from 19.44% to 22.12% while increasing mean BG EPE from 0.0416 m to 0.0548 m.

## Test commands and status

```sh
npm run test:node
npm run typecheck:test
npx vitest run --project headless test/scene-flow*.spec.ts
```

The supplied round-three run passed 14/14 main synthetic and real specs and 2/2 learned
specs. The round-three Node suite passed 46 tests and test typecheck passed. Browser specs
skip with a warning when the local mirror is absent. The learned spec skips each backend
whose weights are absent.

The round-four regressions cover the 1 m ICP radius and a 1 m² unmatched loss, an exact
half-integer fusion energy with a hand-checked camera winner, and the float32 0.5 m/s
boundary. The main assertions protect the LiDAR static gains with floors of 0.915 and
0.945 for the static and dynamic windows, retaining the dynamic accuracy floor and the
zero-flow comparison. The learned assertions use per-backend, per-window EPE and accuracy
bounds, with dynamic coverage floors of 120 MoGe-2 returns and 200 PromptDA returns.
Round four passed 16/16 headless tests across the synthetic, main real and learned
specs, 50 Node tests and `npm run typecheck:test`. Its measurement tables match round three.
The final follow-up adds a three-of-fifty camera-confidence case and a box moving
from 39.949999 m to 40 m at the reference speed cutoff. The follow-up passed 51 Node
tests and `npm run typecheck:test`. The final headless run passed 18/18 (synthetic, main
real and learned specs), with measurement tables identical to rounds three and four.

Review: gpt-6.2-astra reviewed four rounds. Its round-four findings were fixed in the
follow-up, except the ICP velocity seed, which was declined (see Open findings). Astra did
not re-review the follow-up; the lead verified it with the full test run above.

## Integration plan

The proposal adds opt-in playback with `?sceneFlow=recorded` or `?sceneFlow=odometry`.
`sceneFlowView=fused` is the default. `lidar` chooses LiDAR ICP and `camera` chooses camera
flow for the depth source on display.

1. **Construction.** In `Demo`, after the pipeline, fusion, learned producers, objects,
   odometry and optical-flow stages exist, construct one ego-motion provider, one AV2
   reference, one LiDAR flow stage, and one camera lift plus LiDAR projection per available
   depth source. Construct fused flow from the fused-depth projected camera variant.
   Allocate one evaluator for each projected camera estimate, LiDAR and fused flow. Allocate
   one GPU colour graph for the selected LiDAR or fused display mode.
2. **Per-frame order.** Upload and run the pipeline. Run depth fusion, the selected learned
   producers, LiDAR odometry and image flow. In the existing objects pass, run objects and
   point labels. Immediately afterwards, update the inter-sweep pose column and build the
   recorded reference. Run LiDAR ICP, each camera lift and projection, then the fused stage.
   Run the selected speed-colour graph and the ready evaluators. Submit the route as before.
   Read the compact evaluation summaries in the existing per-frame readback group before
   presenting. The image-flow summary is read when the image overlay requests it.
3. **Reset.** On a seek or nonconsecutive sweep, reset the existing upstream histories and
   the scene-flow stages and clear the previous reference frame. Skip the score and the speed
   recolour on the first sweep. A learned camera stage that missed a sweep restarts its own
   history when selected again. Full-refresh PromptDA (`?groups=1`) and direct LiDAR depth
   report `depthPoses: 'none'`, as does the full-refresh MoGe-2 fallback with a LiDAR
   anchor. Grouped learned depth and stereo-anchored depth use recorded poses.
   Destroy the colour graph and then the scene-flow stages in reverse dependency order.
4. **Comparison panel.** Add one **3D scene flow** row for the selected variant. Depth and
   compensation poses identify those independent inputs. EPE 3-way explains equal class
   weighting. The FG static / dynamic / BG EPE hover defines the covered-return mean, units
   and class threshold. Coverage shows covered and evaluated counts in its hover. The
   dynamic and static accuracy hovers distinguish all-return and covered denominators.
   Static combines background and foreground-static. Undefined values display an em dash.
5. **3D view.** In LiDAR or fused mode use the same LiDAR positions
   `pipeline.columns.cloudPositions`, with GPU-packed `uint32` vertex colours computed from
   `LidarSceneFlowStage.columns.flow/validity` or `FusedSceneFlowStage.columns.flow/validity`,
   `reference.columns.seconds` and `pipeline.columns.pointCount`. Use slate through 0.5 m/s,
   cyan up to orange across 0.5–8 m/s, and muted grey for invalid real returns. Reuse the
   existing deck.gl LiDAR point cloud and bind the colour buffer directly. First-sweep and
   camera-only presentation use the normal selected cloud. The row contains the speed legend.

### Proposed demo, comparison and view diff

```diff
--- a/src/demo.ts
+++ b/src/demo.ts
@@ -16,6 +16,8 @@
   getOccupancyComparison,
   getOdometryComparison,
   getRouteComparison,
+  getSceneFlowComparison,
+  type SceneFlowReadout,
   type Comparison
 } from './comparisons';
 import {
@@ -40,7 +42,14 @@
 import {PointLabelStage} from './stages/point-labels';
 import {OdometryStage, type OdometryStep} from './stages/odometry';
 import {scoreTrajectory, type TrajectoryScore} from './stages/odometry-trajectory';
-import {SceneView, type SceneCloud, type SceneLayers, type ScenePaths} from './view/scene-view';
+import {CameraSceneFlowStage, type SceneFlowDepth, type SceneFlowEstimate} from './stages/scene-flow-camera';
+import {getSweepSeconds, SceneFlowEgoMotion, type SceneFlowPoseSource} from './stages/scene-flow-ego-motion';
+import {SceneFlowEvaluationStage} from './stages/scene-flow-evaluation';
+import {FusedSceneFlowStage} from './stages/scene-flow-fused';
+import {LidarSceneFlowStage} from './stages/scene-flow-lidar';
+import {CameraSceneFlowProjectionStage} from './stages/scene-flow-projection';
+import {SceneFlowReferenceStage, type SceneFlowReferenceFrame} from './stages/scene-flow-reference';
+import {SceneFlowColours, SceneView, type SceneCloud, type SceneLayers, type ScenePaths} from './view/scene-view';
 
 export const DEFAULT_LOG_ID = '02678d04-cc9f-3148-9f95-1ba66347dff9';
 /** Sweeps arrive at 10 Hz. */
@@ -60,6 +69,9 @@
  */
 export type DepthSource = 'lidar' | 'camera' | 'fused' | LearnedKind;
 export const DEPTH_SOURCES: readonly DepthSource[] = ['lidar', 'camera', 'fused', 'learned', 'learned-lidar'];
+type SceneFlowKey = DepthSource | 'lidar-flow' | 'fused-flow';
+type SceneFlowScore = {key: SceneFlowKey; variant: string; stage: SceneFlowEvaluationStage};
+type SceneFlowReadouts = Partial<Record<SceneFlowKey, SceneFlowReadout>>;
 /**
  * The learned sources share one MoGe-2 run and differ in what fixes its scale: motion stereo
  * (camera-only), or half of the LiDAR returns, the other half scoring it.
@@ -114,6 +126,7 @@
   recordedTrail: Pose[];
   /** Image motion, or null while the flow overlay is off: the stage then does not run. */
   flow: FlowSummary | null;
+  sceneFlow: SceneFlowReadouts;
 };
 
 /** What is drawn over the camera strip. */
@@ -214,6 +227,9 @@
   private readonly profile = new URLSearchParams(location.search).has('profile');
   private readonly odometry: OdometryStage;
   private readonly flow: FlowStage;
+  private readonly sceneFlow: ReturnType<Demo['buildSceneFlow']> | null;
+  private readonly sceneFlowView: 'lidar' | 'fused' | 'camera';
+  private sceneFlowPrevious: SceneFlowReferenceFrame | null = null;
   /** Sweep-to-sweep motion since the last seek, and the log's pose at each of those sweeps. */
   private trail: {steps: (Pose | null)[]; recorded: Pose[]} = {steps: [], recorded: []};
   private readonly presenter: Presenter;
@@ -345,6 +361,13 @@
     });
     this.odometry = new OdometryStage(device, columns);
     this.flow = new FlowStage(device, columns, rig);
+    const search = new URLSearchParams(location.search);
+    const flowView = search.get('sceneFlowView');
+    this.sceneFlowView = flowView === 'lidar' || flowView === 'camera' ? flowView : 'fused';
+    const sceneFlowPose = search.get('sceneFlow');
+    this.sceneFlow = sceneFlowPose === 'recorded' || sceneFlowPose === 'odometry'
+      ? this.buildSceneFlow(sceneFlowPose)
+      : null;
     this.presenter = new Presenter(device, this.pipeline, cameraCanvases);
     this.scene = new SceneView(device, sceneCanvas, this.pipeline, this.presenter.mapTexture);
     this.scene.setFollow(options.follow);
@@ -614,6 +637,8 @@
     this.frames.clear();
     this.scene.destroy();
     this.presenter.destroy();
+    this.sceneFlow?.colours?.destroy();
+    for (const stage of this.sceneFlow?.stages.slice().reverse() ?? []) stage.destroy();
     this.flow.destroy();
     this.odometry.destroy();
     this.fusedCloud.destroy();
@@ -664,6 +689,116 @@
       });
   }
 
+  private buildSceneFlow(poseSource: SceneFlowPoseSource) {
+    const {device, pipeline, objects, rig} = this;
+    const columns = pipeline.columns;
+    const stages: {reset(): void; destroy(): void}[] = [];
+    const own = <T extends {reset(): void; destroy(): void}>(stage: T): T => {
+      stages.push(stage);
+      return stage;
+    };
+    try {
+      const motion = own(new SceneFlowEgoMotion(device, {
+        transform: poseSource === 'odometry' ? this.odometry.columns.transform : undefined
+      }));
+      const reference = own(new SceneFlowReferenceStage(device, {...columns, groundMask: objects.groundMask}));
+      const evaluate = (prediction: SceneFlowEstimate) =>
+        own(new SceneFlowEvaluationStage(device, {reference: reference.columns, prediction}));
+      const lidar = own(new LidarSceneFlowStage(device, {
+        ...columns, egoMotion: motion, groundMask: objects.groundMask,
+        pointDetections: objects.pointDetections, boxCenters: objects.boxCenters, boxSizes: objects.boxSizes
+      }));
+      const depths: [DepthSource, SceneFlowDepth][] = [
+        ['lidar', {depth: columns.lidarDepth, validity: columns.lidarValidity}],
+        ['camera', {depth: columns.cameraDepth, validity: columns.cameraDepthValidity}],
+        ['fused', this.fusion]
+      ];
+      if (this.learned) {
+        for (const kind of LEARNED_KINDS) depths.push([kind, this.learned.variants[kind].source]);
+      }
+      const cameras = depths.map(([source, depth]) => {
+        const prompt = source === 'learned-lidar' ? this.learned?.prompt : null;
+        const lidarAnchored = source === 'lidar' || source === 'learned-lidar';
+        const learnedBackend = source === 'learned-lidar' ? prompt ?? this.learned?.depth : null;
+        const carriesDepth = (learnedBackend?.groupCount ?? 1) > 1;
+        const raster = own(new CameraSceneFlowStage(device, {
+          ...columns, depth, rig, depthPoses: lidarAnchored && !carriesDepth ? 'none' : 'recorded',
+          depthTiming: source === 'lidar' || source === 'fused' || prompt ? 'sweep' : 'capture',
+          opticalFlow: this.flow.columns, egoMotion: motion
+        }));
+        const projection = own(new CameraSceneFlowProjectionStage(device, {...columns, camera: raster.columns}));
+        return {source, raster, projection, score: evaluate(projection.columns), lastFrame: -Infinity};
+      });
+      const fused = own(new FusedSceneFlowStage(device, {
+        camera: cameras[2].projection.columns, lidar: lidar.columns,
+        pointDetections: objects.pointDetections, detectionCapacity: objects.boxCenters.length
+      }));
+      const lidarScore = evaluate(lidar.columns);
+      const fusedScore = evaluate(fused.columns);
+      const colours = this.sceneFlowView === 'camera' ? null : new SceneFlowColours(device,
+        this.sceneFlowView === 'lidar' ? lidar.columns : fused.columns, columns.pointCount, reference.columns.seconds);
+      return {motion, reference, lidar, cameras, fused, lidarScore, fusedScore, colours, stages};
+    } catch (error) {
+      for (const stage of stages.reverse()) stage.destroy();
+      throw error;
+    }
+  }
+
+  private runSceneFlow(
+    frame: FrameInputs, annotations: SceneFlowReferenceFrame['annotations'], learnedSource: DepthSource | null
+  ): SceneFlowScore[] {
+    const sceneFlow = this.sceneFlow;
+    if (!sceneFlow) return [];
+    const previous = this.sceneFlowPrevious;
+    const current = {egoToLocal: frame.egoToLocal, timestampNanoseconds: frame.timestampNanoseconds, annotations};
+    if (sceneFlow.motion.poseSource === 'recorded') {
+      sceneFlow.motion.setRecorded(previous?.egoToLocal ?? current.egoToLocal, current.egoToLocal);
+    } else {
+      sceneFlow.motion.run();
+    }
+    sceneFlow.reference.setFrames(previous, current);
+    sceneFlow.reference.run();
+    sceneFlow.lidar.run();
+    const scores: SceneFlowScore[] = [{key: 'lidar-flow', variant: 'LiDAR ICP', stage: sceneFlow.lidarScore}];
+    const captureTimes = (index: number) => this.rig.map(view => this.log.getCameraTimestamp(view.name, index));
+    const captures = captureTimes(frame.frameIndex);
+    const previousCaptures = previous ? captureTimes(frame.frameIndex - 1) : [];
+    for (const camera of sceneFlow.cameras) {
+      if (isLearned(camera.source) && camera.source !== learnedSource) continue;
+      const consecutive = previous && camera.lastFrame === frame.frameIndex - 1;
+      if (consecutive) {
+        camera.raster.setCaptureTimes(previousCaptures, captures,
+          getSweepSeconds(previous.timestampNanoseconds, current.timestampNanoseconds));
+      } else {
+        camera.raster.reset();
+      }
+      camera.raster.run();
+      camera.projection.run();
+      if (consecutive) {
+        scores.push({key: camera.source, variant: `Camera / ${camera.source} depth`, stage: camera.score});
+      }
+      camera.lastFrame = frame.frameIndex;
+    }
+    sceneFlow.fused.run();
+    scores.push({key: 'fused-flow', variant: 'Fused', stage: sceneFlow.fusedScore});
+    this.sceneFlowPrevious = current;
+    if (!previous) return [];
+    sceneFlow.colours?.run();
+    for (const {stage} of scores) stage.run();
+    return scores;
+  }
+
+  private async readSceneFlow(scores: readonly SceneFlowScore[]): Promise<SceneFlowReadouts> {
+    const pairs = await Promise.all(scores.map(async ({key, variant, stage}) =>
+      [key, {variant, ...await stage.readSummary()}] as const));
+    return Object.fromEntries(pairs);
+  }
+
+  private sceneFlowKey(source: DepthSource): SceneFlowKey {
+    if (this.sceneFlowView === 'camera') return source;
+    return this.sceneFlowView === 'lidar' ? 'lidar-flow' : 'fused-flow';
+  }
+
   private async step(frameIndex: number): Promise<void> {
     const frame = await this.loadFrame(frameIndex);
     if (this.destroyed) return;
@@ -672,6 +807,8 @@
     const restarted = frameIndex !== this.state.frameIndex + 1 || this.trail.recorded.length === 0;
     if (restarted) {
       this.pipeline.reset();
+      for (const stage of this.sceneFlow?.stages ?? []) stage.reset();
+      this.sceneFlowPrevious = null;
       this.odometry.reset();
       this.flow.reset();
       this.fusion.reset();
@@ -710,10 +847,9 @@
       );
     }
     await submit('LiDAR odometry', () => this.odometry.run());
-    // Image flow serves only its overlay and its row, so it runs only while the overlay is on. It
-    // compares with the previous frame, so a gap in its run restarts it.
-    const flowRuns = this.options.overlay === 'flow';
-    if (flowRuns) {
+    // Image flow compares with the previous frame, so a gap in its run restarts it.
+    const showImageFlow = this.options.overlay === 'flow';
+    if (showImageFlow || this.sceneFlow) {
       if (this.flowFrame !== frameIndex - 1) this.flow.reset();
       await submit('Image flow', () => this.flow.run());
       this.flowFrame = frameIndex;
@@ -732,6 +868,12 @@
       this.objects.run();
       this.pointLabels.run();
     });
+    let flowScores: SceneFlowScore[] = [];
+    if (this.sceneFlow) {
+      await submit('3D scene flow', () => {
+        flowScores = this.runSceneFlow(frame, annotations, learnedRuns ? this.options.source : null);
+      });
+    }
     // Only the route over the map on display is planned; a switch plans the other on demand.
     const {source} = this.options;
     await submit('Route', () => this.planRoute(source, goal));
@@ -740,17 +882,18 @@
     const readStart = performance.now();
 
     // Results are read before the frame is shown, so the scene and its numbers describe one frame.
-    const [depth, cloud, selected, learnedReadouts, odometryStep, flow, fusion, objectFrame] =
+    const [depth, cloud, selected, learnedReadouts, odometryStep, flow, fusion, objectFrame, sceneFlow] =
       await Promise.all([
         this.pipeline.readDepthMetrics(),
         this.cameraCloud.readSummary(),
         this.readSource(source, driven),
         learnedRuns ? this.readLearned() : null,
         this.odometry.readStep(),
-        flowRuns ? this.flow.readSummary() : null,
+        showImageFlow ? this.flow.readSummary() : null,
         this.fusion.readSummary(),
         // One staging copy for the summary and every box column.
-        this.objects.readFrame()
+        this.objects.readFrame(),
+        this.readSceneFlow(flowScores)
       ]);
     if (this.destroyed) return;
     const {summary: objects, boxes: detections} = objectFrame;
@@ -787,7 +930,8 @@
       odometryStep,
       trajectory: scoreTrajectory(this.trail.steps, this.trail.recorded),
       recordedTrail: [...this.trail.recorded],
-      flow
+      flow,
+      sceneFlow
     };
     this.present();
     this.emit({
@@ -850,7 +994,8 @@
         getObjectComparison(results.objects, results.identitySwitches),
         getRouteComparison(selected.route, selected.score),
         getOdometryComparison(results.odometryStep, results.trajectory),
-        getFlowComparison(results.flow)
+        getFlowComparison(results.flow),
+        ...(this.sceneFlow ? [getSceneFlowComparison(results.sceneFlow[this.sceneFlowKey(source)])] : [])
       ]
     };
   }
@@ -927,6 +1072,13 @@
     };
     this.presenter.draw(overlays[overlay], this.getMap(source));
     this.scene.setCloud(clouds[source]);
+    const speedColours = this.sceneFlow?.colours?.colors;
+    const speedCloud = speedColours && results.sceneFlow[this.sceneFlowKey(source)] ? {
+      positions: columns.cloudPositions,
+      colors: speedColours,
+      length: Math.min(columns.cloudPositions.length, frame.sweep.pointCount)
+    } : null;
+    this.scene.setSceneFlowCloud(speedCloud);
     this.scene.show({
       egoToLocal: frame.egoToLocal,
       annotations: this.log.getAnnotations(frame.frameIndex),
--- a/src/comparisons.ts
+++ b/src/comparisons.ts
@@ -4,6 +4,7 @@
 import type {DrivableSummary} from './stages/drivable';
 import {MINIMUM_INTERIOR_POINTS, type OccupiedObjectsSummary} from './stages/occupied-objects';
 import type {FlowSummary} from './stages/flow';
+import type {SceneFlowEvaluationStage} from './stages/scene-flow-evaluation';
 import type {FusionSummary} from './stages/fusion';
 import type {LearnedCameraSummary} from './stages/learned-source';
 import type {ObjectSummary} from './stages/objects';
@@ -245,6 +246,58 @@
         label: 'Pixels compared',
         value: pixels > 0 ? pixels.toLocaleString() : MISSING,
         hint: 'Pixels with both a measured flow that passed its forward–backward check and a LiDAR return. Empty on the first frame after a seek.'
+      }
+    ]
+  };
+}
+
+export type SceneFlowReadout = Awaited<ReturnType<SceneFlowEvaluationStage['readSummary']>> & {variant: string};
+
+export function getSceneFlowComparison(summary?: SceneFlowReadout): Comparison {
+  const metres = (value?: number | null) => formatNumber(value ?? Number.NaN, 3, ' m');
+  const share = (value?: number | null) => value == null ? MISSING : formatShare(value, 1);
+  return {
+    id: 'scene-flow',
+    title: summary ? `3D scene flow · ${summary.variant}` : '3D scene flow',
+    toolkit: 'GPURasterSceneFlow · GPUPointCloudICP',
+    reference: 'Argoverse 2 box tracks and recorded ego motion',
+    metrics: [
+      {
+        label: 'Depth poses / compensation',
+        value: summary ? `${summary.depthPoses} / ${summary.compensationPoses}` : MISSING,
+        hint: 'Pose source used to estimate raster depth and pose source used to remove inter-sweep ego motion. Camera poses use the recorded capture-to-sweep bridge.'
+      },
+      {
+        label: 'EPE 3-way',
+        value: metres(summary?.epe3Way),
+        hint: 'Mean of the available foreground-static, foreground-dynamic and background EPEs, giving each represented class equal weight.'
+      },
+      {
+        label: 'FG static / dynamic / BG EPE',
+        value: [summary?.epe.foregroundStatic, summary?.epe.foregroundDynamic, summary?.epe.background].map(metres).join(' / '),
+        hint: 'Mean Euclidean vector error in metres per sweep on covered returns in each class. Foreground comes from box tracks. Reference speed above 0.5 m/s is dynamic.'
+      },
+      {
+        label: 'Coverage',
+        value: share(summary?.coverage),
+        hint: summary
+          ? `${summary.covered.toLocaleString()} of ${summary.evaluated.toLocaleString()} evaluated LiDAR returns have a valid estimate.`
+          : 'Fraction of evaluated LiDAR returns with a valid estimate.'
+      },
+      {
+        label: 'Dynamic accuracy / covered',
+        value: `${share(summary?.dynamicAccuracy)} / ${share(summary?.dynamicAccuracyCovered)}`,
+        hint: 'Fraction of reference-dynamic returns predicted above 0.5 m/s, first over all evaluated dynamic returns and then over those with an estimate.'
+      },
+      {
+        label: 'Static accuracy / covered',
+        value: `${share(summary?.staticAccuracy)} / ${share(summary?.staticAccuracyCovered)}`,
+        hint: 'Fraction of foreground-static and background returns predicted at or below 0.5 m/s, first over all such evaluated returns and then over those with an estimate.'
+      },
+      {
+        label: 'Colour by speed',
+        value: 'Slate → cyan → orange',
+        hint: 'Slate marks static returns, cyan marks motion just above 0.5 m/s and orange marks speeds of 8 m/s or more. Muted grey marks returns without flow. Camera mode shows the selected depth cloud.'
       }
     ]
   };
--- a/src/view/scene-view.ts
+++ b/src/view/scene-view.ts
@@ -3,13 +3,17 @@
 
 import {Deck, OrbitView, type Layer, type OrbitViewState} from '@deck.gl/core';
 import {BitmapLayer, LineLayer, PathLayer, PointCloudLayer} from '@deck.gl/layers';
-import type {Device, Texture} from '@luma.gl/core';
+import {Buffer, type Device, type Texture} from '@luma.gl/core';
+import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
 import {transformPosePoint} from '@luma-contributors/analysis/analysis-core';
 import type {ObjectAnnotation, Pose} from '../argoverse/log';
 import type {DetectedBox} from '../stages/objects';
 import type {MapLine} from '../argoverse/hd-map';
 import type {ReferenceCloud} from '../argoverse/reference-tiles';
-import type {Column} from '../gpu/resources';
+import {addKernel, GPUResources, StageGraph, type Column} from '../gpu/resources';
+import type {SceneFlowEstimate} from '../stages/scene-flow-camera';
+import {SCENE_FLOW_FINITE_WGSL} from '../stages/scene-flow-ego-motion';
+import {SCENE_FLOW_DYNAMIC_SPEED, SCENE_FLOW_PACKED_SPEED_WGSL} from '../stages/scene-flow-metrics';
 import {MAP, POINT_CAPACITY, type PerceptionPipeline} from '../perception/pipeline';
 
 type Position = [number, number, number];
@@ -128,6 +132,57 @@
   layers: SceneLayers;
 };
 
+export class SceneFlowColours {
+  readonly colors: Column<'uint32'>;
+  private readonly resources: GPUResources;
+  private readonly graph: CompiledGPUCommandGraph<undefined>;
+
+  constructor(device: Device, estimate: SceneFlowEstimate, pointCount: Column<'uint32'>, seconds: Column<'float32'>) {
+    this.resources = new GPUResources(device);
+    try {
+      this.colors = this.resources.column('scene-flow-colours', 'uint32', estimate.flow.length, undefined, Buffer.VERTEX);
+      const graph = new StageGraph(device, {id: 'scene-flow-colours'});
+      addKernel(graph, {
+        id: 'colour-scene-flow-speed',
+        invocationCount: estimate.flow.length,
+        bindings: [
+          ['flow', estimate.flow], ['validity', estimate.validity], ['pointCount', pointCount],
+          ['seconds', seconds], ['colors', this.colors, 'write']
+        ],
+        declarations: SCENE_FLOW_FINITE_WGSL + SCENE_FLOW_PACKED_SPEED_WGSL,
+        body: /* wgsl */ `
+colors[index] = 0u;
+if (index >= pointCount[0]) { return; }
+var rgb = vec3f(0.26, 0.27, 0.30);
+let row = 3u * index;
+let flowVector = vec3f(flow[row], flow[row+1u], flow[row+2u]);
+if (validity[index] != 0u && seconds[0] > 0.0 && finiteVector(flowVector)) {
+  rgb = vec3f(0.36, 0.49, 0.63);
+  if (isDynamicPackedSceneFlow(flowVector, seconds[0])) {
+    let speed = length(flowVector) / seconds[0];
+    let amount = clamp((speed - ${SCENE_FLOW_DYNAMIC_SPEED}) / (8.0 - ${SCENE_FLOW_DYNAMIC_SPEED}), 0.0, 1.0);
+    rgb = mix(vec3f(0.20, 0.83, 0.89), vec3f(1.0, 0.43, 0.10), amount);
+  }
+}
+colors[index] = pack4x8unorm(vec4f(rgb, 1.0));
+`
+      });
+      this.graph = this.resources.compile(graph);
+    } catch (error) {
+      this.resources.destroy();
+      throw error;
+    }
+  }
+
+  run(): void {
+    this.resources.submit(this.graph, 'scene-flow-colours');
+  }
+
+  destroy(): void {
+    this.resources.destroy();
+  }
+}
+
 export class SceneView {
   private readonly deck: Deck<OrbitView>;
   private readonly mapImage: Texture;
@@ -137,6 +192,7 @@
   private drivableOutlines: readonly MapLine[] = [];
   private referenceCloud: ReferenceCloud | null = null;
   private cloud: SceneCloud;
+  private sceneFlowCloud: SceneCloud | null = null;
 
   constructor(device: Device, canvas: HTMLCanvasElement, pipeline: PerceptionPipeline, mapImage: Texture) {
     this.cloud = {
@@ -185,6 +241,10 @@
   /** Chooses the live cloud: GPU-resident positions and packed colours, drawn in place. */
   setCloud(cloud: SceneCloud): void {
     this.cloud = cloud;
+  }
+
+  setSceneFlowCloud(cloud: SceneCloud | null): void {
+    this.sceneFlowCloud = cloud;
   }
 
   setFollow(follow: boolean): void {
@@ -255,7 +315,7 @@
     const edge = MAP.minimum + MAP.width * MAP.cellSize;
     const corner = (x: number, y: number) =>
       [...transformPosePoint(egoToLocal, [x, y, GROUND_HEIGHT])] as Position;
-    const cloud = this.cloud;
+    const cloud = this.sceneFlowCloud ?? this.cloud;
     const toGround = (line: ScenePaths['planned'], lift: number) =>
       line.map(([x, y]) => [...transformPosePoint(egoToLocal, [x, y, GROUND_HEIGHT + lift])] as Position);
     const pathLines: MapLine[] = [];

```

### Proposed odometry-driven motion stereo diff

Opt in with `pipeline.upload(frame, {deferMotionStereo: true})`. Run odometry on the
uploaded LiDAR points, then pass the chained odometry ego-to-local pose to
`setMotionStereoFrame` before `pipeline.run()`. Start its chain at identity. For an accepted
step compose `composePoses(step.currentToPrevious, previousOdometryEgoToLocal)`.
Use the existing odometry step readback with this proposal. Pass `null` for a rejected step
to clear history and restart the chain. Switching pose sources also requires a reset.
The stereo history then uses the chosen sweep poses. Intra-sweep camera alignment still
uses the recorded capture bridge.

```diff
--- a/src/perception/pipeline.ts
+++ b/src/perception/pipeline.ts
@@ -170,7 +170,7 @@
   }
 
   /** Copies one synchronized sensor frame into the resident input columns. */
-  upload(frame: FrameInputs): void {
+  upload(frame: FrameInputs, options: {deferMotionStereo?: boolean} = {}): void {
     const {columns, rig} = this;
     const pointCount = Math.min(frame.sweep.pointCount, POINT_CAPACITY);
     columns.points.buffer.write(frame.sweep.positions.subarray(0, pointCount * 3));
@@ -203,13 +203,11 @@
 
     // Motion stereo: ring slots and relative poses of each camera's earlier frames. Until the
     // history holds every source frame, the sweeps' input certificate keeps them unresolved.
-    const {slots, extrinsics, ready} = this.history.advance(
-      frame.frameIndex,
-      rig.map(camera => getCameraToLocal(frame.cameraToEgo[camera.index], frame.egoToLocal))
-    );
-    columns.sweepSlots.buffer.write(slots);
-    columns.sweepExtrinsics.buffer.write(extrinsics);
-    columns.sweepReady.buffer.write(new Uint32Array(rig.length).fill(ready ? 1 : 0));
+    if (options.deferMotionStereo) {
+      columns.sweepReady.buffer.write(new Uint32Array(rig.length));
+    } else {
+      this.setMotionStereoFrame(frame, frame.egoToLocal);
+    }
 
     // Decoded frames go bitmap -> texture -> storage column without visiting the CPU.
     const encoder = this.device.createCommandEncoder({id: 'upload-camera-frames'});
@@ -229,6 +227,25 @@
     } finally {
       encoder.destroy();
     }
+  }
+
+  /** Set the sweep pose after odometry has consumed the uploaded points. */
+  setMotionStereoFrame(
+    frame: Pick<FrameInputs, 'frameIndex' | 'cameraToEgo'>, sweepEgoToLocal: Pose | null
+  ): void {
+    const {columns, rig} = this;
+    if (sweepEgoToLocal === null) {
+      this.history.reset();
+      columns.sweepReady.buffer.write(new Uint32Array(rig.length));
+      return;
+    }
+    const {slots, extrinsics, ready} = this.history.advance(
+      frame.frameIndex,
+      rig.map(camera => getCameraToLocal(frame.cameraToEgo[camera.index], sweepEgoToLocal))
+    );
+    columns.sweepSlots.buffer.write(slots);
+    columns.sweepExtrinsics.buffer.write(extrinsics);
+    columns.sweepReady.buffer.write(new Uint32Array(rig.length).fill(ready ? 1 : 0));
   }
 
   /** Submits every stage for the uploaded frame. */
```

## Open findings

- The objects tracker's velocities use recorded poses. Using them as seeds only in recorded
  mode would change both the compensation and the initial registration between the two modes.
  Both use the identity-seeded coarse pass, whose 2.1 m radius covers the largest motion
  in this log (about 1.25 m/sweep at 12.5 m/s). Faster objects or a lower sweep rate would
  need a pose-consistent seed, such as stage-owned constant-velocity memory driven by
  the stage's own ego-motion column or an ICP-Flow-style translation histogram.
- Previous-cluster target selection still uses an expanded crop. Retaining pose-free prior
  components could reject nearby structures. Compare compensated overlap and support, and
  test a moving cluster beside a denser static surface.
- Fusion currently borrows camera evidence per covered return. A cluster-wide motion choice
  could compare robust optical-flow residuals for identity and ICP across distinct pixels.
  The camera/fused-depth estimate covered 118 of 2,249 dynamic points.
- Mixed fused depth uses one sweep-timing policy for the whole raster. Per-pixel provenance
  could recover some coverage on mismatched intervals when both endpoints are capture-timed.
- PromptDA's current score includes returns used to prompt or anchor its depth. A separate
  held-out view could quantify generalisation while retaining the common-point comparison.
- The proposed demo UI and the pipeline's odometry-driven stereo remain integration work.

## Toolkit issues and gaps

- The raster scene-flow parameter layout is defined in
  `modules/analysis/src/raster-analysis/optical-flow/scene-flow/scene-flow-parameters.ts`
  as `SCENE_FLOW_PARAMETER_LAYOUT` and lacks a public export. The available packer runs on
  the CPU. The stage mirrors the layout in its GPU packer and verifies it against that
  exported CPU packer. The proposed export below would allow shared offsets.
- `GPUPointCloudICP` has a fixed source and target per operation. A batched or segmented
  registration API could reuse target indexing and reduce dispatch work across the 32
  independent coarse/fine pairs. The toolkit's runtime parameter view allows the current
  GPU seed. Its history reports pre-update RMS, so confidence uses the last history RMS
  along with the final inlier mask.
- The optional raster-scene-flow visibility port needs an independently predicted prior
  depth. A static-world prediction would discard moving surfaces, so the implementation
  uses the flow consistency mask, depth-tap check and viewing-ray bound instead.
- `OdometryStage` publishes a transform without a GPU acceptance column. The odometry
  variants use the published transform, including an iterate retained on rejected fits.
- The round-one browser run caught the local `target` WGSL binding name. The binding became
  `targets`. Round four adds explicit float32 typing for an integer-valued ICP loss cap.

### Proposed toolkit layout export diff

```diff
--- a/modules/analysis/src/raster-analysis/optical-flow/scene-flow/index.ts
+++ b/modules/analysis/src/raster-analysis/optical-flow/scene-flow/index.ts
@@ -11,7 +11,8 @@
   GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH,
   GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH,
   MAXIMUM_RASTER_SCENE_FLOW_AXIS,
-  MAXIMUM_RASTER_SCENE_FLOW_PIXELS
+  MAXIMUM_RASTER_SCENE_FLOW_PIXELS,
+  SCENE_FLOW_PARAMETER_LAYOUT
 } from './scene-flow-parameters';
 export type {GPURasterSceneFlowParameters} from './scene-flow-parameters';
 export {GPU_RASTER_SCENE_FLOW_ROW_STATUS} from './scene-flow-visibility';
--- a/modules/analysis/src/raster-analysis/optical-flow/index.ts
+++ b/modules/analysis/src/raster-analysis/optical-flow/index.ts
@@ -34,7 +34,8 @@
   GPURasterSceneFlow,
   GPURasterSceneFlowOperation,
   MAXIMUM_RASTER_SCENE_FLOW_AXIS,
-  MAXIMUM_RASTER_SCENE_FLOW_PIXELS
+  MAXIMUM_RASTER_SCENE_FLOW_PIXELS,
+  SCENE_FLOW_PARAMETER_LAYOUT
 } from './scene-flow/index';
 export type {
   GPURasterSceneFlowOutput,
--- a/modules/analysis/src/raster-analysis/index.ts
+++ b/modules/analysis/src/raster-analysis/index.ts
@@ -870,7 +870,8 @@
   GPURasterSceneFlow,
   GPURasterSceneFlowOperation,
   MAXIMUM_RASTER_SCENE_FLOW_AXIS,
-  MAXIMUM_RASTER_SCENE_FLOW_PIXELS
+  MAXIMUM_RASTER_SCENE_FLOW_PIXELS,
+  SCENE_FLOW_PARAMETER_LAYOUT
 } from './optical-flow/index';
 export type {
   GPURasterSceneFlowOutput,
```

## Provisional timings

GPU stage timings, frame overhead and the proposed speed-colour cost are unmeasured.
The track did not run profiling while the GPU is shared.
