# Persistent dynamic occupancy

`DynamicOccupancyStage` keeps a 192 × 192 ego-centred field at 0.5 m resolution. The grid matches
`MAP` and `MAP_GRID`, with x forward, y left, x fastest, and minimum x and y of −48 m. It publishes
the same signed occupancy and validity columns used by the existing map consumers. The full
snapshot also contains velocity and diagonal variance, age, source provenance, evidence by
kind, classification, and horizon-major occupancy probabilities in current ego coordinates.

## Frame update

1. Submit the observation producers before calling `update`. The stage takes each source's
   current-frame signed inverse-sensor evidence and validity. Source IDs and column identities
   are fixed at construction. A per-frame weight of zero suppresses a source, including its
   provenance bit. Valid zero evidence can still refresh age. Provide increasing sweep times
   in seconds and a current-to-previous ego pose. Use `reset()` or `update({…, reset: true})`
   for a seek, a restart or a change of pose source.
2. Gather the previous state at each destination cell centre transformed by the input step's
   XY translation and yaw. Bilinear taps outside the grid contribute the unknown prior. Gather
   log odds through zero and velocity moments through positive evidence. Inverse-yaw rotation
   expresses vectors and the diagonal covariance in the new ego axes. Age and the uint32
   provenance bitmask come from the strongest previously observed tap. Apply exponential
   decay to log odds and per-kind evidence, advance age and add a velocity variance increment
   of `(accelerationNoise × dt)²` per axis.
3. Move positive evidence only when the estimated speed and its squared Mahalanobis distance
   both pass their gates. Bilinearly splat mass, two first moments and two second moments.
   Static positive and negative evidence stays in its resampled cell. Reconstruct velocity and
   diagonal variance from the incoming mass and any local positive mass. A moved source leaves
   no positive evidence behind, although its earlier observation metadata can still decay there.
   An incoming donor can supply age and provenance at its destination. Choose the freshest
   donor in centiseconds, breaking ties by cell index. Prefer its metadata when it is newer,
   the local occupancy moved, or the local prior odds are neutral. Observation evidence stays
   in the observed cells after ego resampling. Velocity evidence moves with the occupied mass,
   apportioned across taps.
4. A sufficiently supported positive observation from a direct ray-cast source can limit the
   retained negative prior. Qualification uses the weighted net vote, the raw return count in
   that BEV cell, and the configured number of neighbouring cells with both an endpoint and a
   positive net vote. The neighbouring cells come from the same sweep and source, with no
   wrapping at grid edges. The selected settings use ground masking, a minimum weighted direct
   vote of +0.5 nat, at least one hit and a −1.0 nat limit on the opposing prior. Two +0.875 nat
   hits in the same voxel produce +0.75 nat after a saturated free prior is limited. All
   same-sweep observations still add normally. Clamp the full update once, set age to zero
   and replace provenance with the bitmask of sources that observed the cell.
   Sum the absolute weighted increments into the LiDAR, camera and learned evidence bands.
   The motion evidence band adds the inverse variance of each accepted velocity measurement.
   Published evidence values are decayed accumulators. They can outlive a classification.
5. Estimate velocity on the observation rasters from the two successive sweeps. Backward
   Lucas–Kanade maps current cells to the ego-aligned prior observation. Bilinearly sample the
   forward estimate at its landing point and reject a match when the two displacements fail
   to cancel. Both rasters carry direct observation masks, and the matched location needs prior
   observed occupancy. Negate the backward vector, swap row and column, and multiply by cell
   size divided by elapsed seconds. A match can correct velocity after agreeing with the
   previous sweep's measurement at the matched location, rotated into current ego axes.
   Both candidates must meet the raw observation support check before they enter history.
   Correct currently occupied cells with independent scalar Kalman updates, using higher
   measurement variance for poorly textured windows. Cells without velocity evidence start
   at zero with broad variance. Confirmed LK speeds below the motion floor correct toward zero.
   Valid external BEV velocity can correct the state immediately, with one variance for both axes. Publish unknown
   when age is the never-observed sentinel (`1e9` s) or absolute log odds fall below threshold.
6. Predict each horizon independently with constant velocity. Splat occupied probability
   and landing coverage. Static occupied cells stay at their centres. Average overlapping
   contributions and blend with the destination prior by coverage, capped at one. Uncovered
   fractions retain the current free probability for free cells and 0.5 elsewhere. This keeps
   thin arrivals from turning confidently free fringe cells into scored hits. The forecast
   uses no future observations or covariance spreading.

The per-frame graph records a bounded number of passes per cell, source and horizon. The only CPU
uploads are frame weights, time and pose parameters, including the toolkit reprojection affine.
Readback is optional. Each source contributes at most 32,768 mass units to any destination,
so 36,864 sources can sum to at most 1,207,959,552. Normalised first and second moments and
velocity evidence retain another 16 fractional bits. Each fine accumulator uses two uint32
words with sign extension and carry. The worst-case magnitude is below 2⁴⁷. Bilinear taps still
quantise occupancy mass. The 16-bit donor index covers the full grid.

## Operators and settings

- `GPUVolumeOccupancyFusion` walks direct LiDAR rays in a 192 × 192 × 3 slab with
  `0 ≤ z < 1.5` m. Both volume and BEV use x-fastest order. A ground return below the slab
  contributes free evidence only. A return above the slab can contribute free evidence along
  the segment inside it. With a per-return ground mask, SMRF-labelled ground inside the slab
  also produces a free-only ray. The label clears the toolkit's hit flag while leaving its ray
  mask active, and excludes the endpoint from both hit tallies. A z-collapse kernel uses the
  strongest positive voxel if present, otherwise the strongest negative voxel, and preserves
  validity when the net evidence is zero.
  Each toolkit batch publishes the signed difference between hit and traversal counts using
  one integer tick per vote. A second kernel counts in-band endpoints. Subtract the full sweep
  net from the hit tally to recover free traversals, then apply weights and clamp once.
  The BEV map also publishes `returnCount`, the sum of raw hit endpoints across all three
  layers. Traversals, excluded points, ground-labelled returns and endpoints outside the slab
  are excluded. Defaults are −0.0625 nat per traversal, +0.875 nat per endpoint hit and
  ±4 nat after collapse.
  Direct LiDAR uses a common origin for the sweep. The mirror's upper and lower lidar
  translations are respectively `[1.35018, 0, 1.64042]` m and
  `[1.3508351668, −0.0016672599, 1.5246523326]` m. The test reads the calibrated upper
  origin. The decoded sweep supplies no per-point sensor origin. Using that one origin for
  every ray approximates the combined sweep and omits intra-sweep sensor motion. The direct
  slab includes taller returns than the camera stage's `[0, 0.8]` m obstacle band.
  Pass `ObjectStage.groundMask` in the default configuration. The LiDAR adapter also accepts
  unlabelled returns. Uphill road can then deposit hits inside the fixed ego-z slab, which
  restores the road-grade clutter measured in the sweep. Use `{directHitEnabled: false}`
  on the occupancy stage in that configuration.
- `GPUBirdsEyeViewFusion` supplies the signed observations from the existing camera-depth and
  learned-depth graphs, including their free-ray traversals. Only register a fused map if its
  weight accounts for its shared inputs. The real test uses direct LiDAR at weight 1 and camera
  depth at weight 0.25. These starting weights are uncalibrated. Mark direct ray casts with
  `directRayCast: true`. A positive net vote in that map requires an in-band endpoint.
  Each incoming log-odds value
  is bounded to ±32 nat, and each accumulated evidence band is bounded to 1,024.
- `GPURasterReprojection` uses a per-frame rotated destination affine to gather the previous
  float observation into the current grid. A coupled custom gather handles state bands. One
  reprojection per band would still require a moment-weighting pass, vector and covariance
  rotation, and coordinated selection of age and integer provenance. The custom gather shares
  taps and preserves source bits exactly.
- `GPURasterDenseDisplacement` runs in both directions, with a four-cell window radius, three
  pyramid levels and seven warps per level. The raster is positive observed log odds divided by
  two and clamped to [0, 1]. Measured free cells provide valid zero-valued support. Unobserved
  cells are masked. Affine reprojection renormalises observed taps, and motion confirmation
  requires at least half the landing point's raw bilinear support to be observed. Velocity
  also requires positive occupancy at both match ends, sufficient gradient confidence, a
  forward–backward check, and consistent ground-relative velocity on a second consecutive
  match. Changing visibility, weak edges and errors in ego registration can still mimic
  motion. The measurement variance
  is `velocityVarianceFloor + flowNoise × (cellSize/dt)² / confidence`, with a cap on the
  second term. Confidence measures gradient conditioning. The forward–backward residual adds
  a separate consistency gate.
- `GPUParticleFilterLocalization` estimates a distribution over global poses. Ego motion is
  already supplied by the caller. `GPUEnsembleKalmanFilter` carries scalar ensembles. A pair
  of analytic scalar updates is cheaper for each of 36,864 cells. Particle advection and
  occupancy frontiers are optional visual effects. The first overlay can draw cell vectors
  directly from the published field.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `occupancyTau`, `evidenceTau` | 1.5 s each | Exponential decay time constants. |
| `maximumLogOdds`, `unknownLogOdds` | 6, 0.15 nat | Symmetric clamp and minimum absolute odds for classification. |
| `directHitEnabled` | true | Allow selected direct LiDAR observations to limit the retained negative prior. |
| `directHitMinimumReturns`, `directHitMinimumAdjacentCells` | 1, 0 | Minimum raw endpoints in the current cell and minimum positive-hit neighbours among the eight adjacent cells. More than one endpoint or any adjacency gate requires `returnCount`. |
| `directHitMinimumLogOdds`, `directHitFreePriorLimit` | 0.5, 1.0 nat | Minimum weighted direct endpoint evidence and maximum opposing retained free odds for that update. |
| `minimumSpeed`, `motionGate` | 1 m/s, 5.99 | Speed floor and squared diagonal Mahalanobis threshold. |
| `maximumSpeed` | 35 m/s | Reject faster measurements and cap transported velocities. |
| `initialVariance`, `maximumVariance` | 36, 225 (m/s)² | Per-axis prior and process variance cap. |
| `accelerationNoise` | 3 m/s² | Standard deviation used in the velocity random walk. |
| `velocityVarianceFloor` | 0.09 (m/s)² | Minimum velocity measurement variance. |
| `flowNoise`, `flowMinimumConfidence` | 0.001, 0.0001 | Confidence-dependent noise scale and the smallest usable LK window eigenvalue. |
| `flowConsistencyPixels` | 0.75 cells | Forward–backward tolerance, plus 5% of the backward displacement. |
| `flowPersistenceTolerance` | 1.25 m/s | Maximum change from the preceding matched velocity, plus 15% of current speed. |
| `estimateVelocity` | true | Run toolkit flow. External velocity can also be used on its own. |
| `horizons` | 1 s, 2 s | Increasing time offsets for the forecast stack. |

Bayesian accumulation assumes independent evidence. Correlations between depth sources and
sweeps create overconfidence, bounded by the log-odds clamp and decay. Fractional resampling and
advection diffuse boundaries. A cell can represent only one velocity distribution and the
diagonal covariance drops cross-axis correlations after yaw. Free evidence is an inverse-sensor
update even where a predicted occupied cell arrives. The endpoint rule applies only to the
opposing prior. This preserves previously observed free space when the current evidence is weak
or comes from depth maps, and keeps the ±6 nat clamp elsewhere. Contradictions with strong
current free evidence can still leave an endpoint cell free. Occupied motion vacates toward unknown.

## Verification and results

### Round-one GPU baseline

The driver ran both browser specs in headless Chromium. The standalone LK and LiDAR synthetic
tests and the real-log test passed. The synthetic oracle found a 0.253720 nat error at frame 3,
cell 16428. Rounding each packed moment changed the squared Mahalanobis distance from 6.133
to 5.905, across the 5.99 advection gate. A local CPU replay reproduced the driver error.
With the new moment precision it measured 0.000186 nat at that cell and a maximum of
0.000674 nat over ten frames. The synthetic test retains the original global tolerance
and explicitly checks that cell.

| 81 sweeps, round one | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Eligible objects found | 534 / 561 (95.2%) | 534 / 561 (95.2%) |
| Occupied road cells in boxes | 82.5% | 82.2% |
| Drivable free / unknown / occupied | 97.52% / 0.61% / 1.87% | 97.52% / 0.61% / 1.87% |
| Observed grid share | 60.11% | 60.07% |
| Occupied moving cells scored | 83 / 1,137 (7.3%) | 83 / 1,137 (7.3%) |
| Scored moving box-sweeps, round-one attribution | 29 / 73 | 29 / 73 |
| Moving-cell EPE, mean / median | 0.975 / 0.733 m/s | 1.024 / 0.792 m/s |
| Moving-object median EPE, round-one attribution | 0.703 m/s | 0.781 m/s |
| Static-box EPE, mean / median | 0.742 / 0.468 m/s | 0.729 / 0.463 m/s |
| Dynamic outside grown moving boxes | 30,796 / 260,827 (11.81%) | 30,614 / 260,020 (11.77%) |
| Mean speed on that support / among false dynamic cells | 1.60 / 5.36 m/s | 1.67 / 5.56 m/s |
| 1 s forecast recall / IoU | 18.76% / 17.07% | 19.38% / 17.53% |
| 2 s forecast recall / IoU | 17.36% / 15.38% | 16.12% / 14.13% |
| 1 s and 2 s unadvected recall / IoU | 0 / 0 | 0 / 0 |

The reference contains 645 in-grid moving footprint cell-sweeps at 1 s and 242 at 2 s.
The first 41 sweeps contain zero at either horizon. Of the full-log totals, 149 and 73
respectively belong exclusively to tracks whose current footprints lie entirely outside the
grid. The reviewer found in-slab LiDAR endpoints in 152 of the 1,137 current moving footprint
cell-sweeps. The original cell and box EPE metrics therefore covered a small part of the
annotation support. The round-one JSON did not report baseline union counts or the
current-occupancy cohort.

### Round-two GPU results

All five synthetic GPU tests passed. The real test logged both pose streams and failed its
provisional all-track forecast floors. The mask and persistence fixes reduced static false motion
by more than eight percentage points in each stream. The remaining dynamic false positives were
faster on average, and all-track forecast recall and IoU dropped at both horizons.

| 81 sweeps, round two | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Eligible objects found | 532 / 561 (94.83%) | 534 / 561 (95.19%) |
| Occupied road cells in boxes | 81.83% | 81.47% |
| Drivable free / unknown / occupied | 97.498% / 0.611% / 1.891% | 97.494% / 0.610% / 1.896% |
| Observed grid share | 60.21% | 60.22% |
| Occupied moving cells scored | 70 / 1,137 (6.16%) | 74 / 1,137 (6.51%) |
| Scored moving box-sweeps | 55 / 73 | 57 / 73 |
| Scored moving tracks | 3 / 4 | 3 / 4 |
| Moving-cell EPE, mean / median | 2.057 / 0.841 m/s | 1.150 / 0.512 m/s |
| Moving-object EPE, mean / median | 1.702 / 0.609 m/s | 0.863 / 0.489 m/s |
| Static-box EPE, mean / median | 0.558 / 0.386 m/s | 0.534 / 0.347 m/s |
| Dynamic outside grown moving boxes | 8,335 / 258,589 (3.22%) | 7,433 / 258,703 (2.87%) |
| Mean speed on that support / among false dynamic cells | 0.667 / 6.647 m/s | 0.645 / 6.615 m/s |

Each forecast entry gives recall and IoU numerators and denominators. Baseline columns give the
union, with zero intersections on each cohort. Ground-truth counts are the recall denominators
for both the forecast and its baseline.

| Pose source | Horizon | All-track forecast recall / IoU | All-track baseline union | Supported forecast recall / IoU | Supported baseline union |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded | 1 s | 15/645 · 15/729 | 749 | 15/286 · 15/324 | 344 |
| Recorded | 2 s | 7/242 · 7/274 | 284 | 7/152 · 7/182 | 192 |
| LiDAR odometry | 1 s | 21/645 · 21/713 | 751 | 21/303 · 21/325 | 363 |
| LiDAR odometry | 2 s | 5/242 · 5/271 | 283 | 5/152 · 5/179 | 191 |

All four supported cohorts had the same intersection as the corresponding all-track forecast.
The recorded-pose moving-cell mean error more than doubled despite its median rising only
0.11 m/s. The new bounds guard both. The prior lower box-sweep count came from assigning cells
in overlapping annotations to one box. Round two scores each box's own occupied footprint.

### Round-three GPU results

The reviewer's direct-LiDAR replay with recorded poses isolated the occupancy update on 81
sweeps. Of 1,137 moving footprint cells, 152 contained an in-band endpoint and 130 would
classify occupied from neutral history. Temporal fusion left 62 occupied, including one observed
cell that went from a fresh +4 nat hit to a −0.495 nat posterior. With annotated motion,
fresh-LiDAR donors produced 68 and 31 hits at 1 s and 2 s. Temporally fused donors produced 33
and 10 hits, compared with 15 and 7 in the recorded-pose GPU run. Round three therefore
limits the opposing prior only at cells with strong direct endpoint evidence, leaving the ordinary
free clamp in place. The sparse-face synthetic case takes a single LiDAR return into a
different previously saturated free cell on each 100 ms sweep.

All seven synthetic GPU tests passed. In the real run, moving-cell occupancy doubled while
the share of occupied road cells inside boxes fell from about 82% to 46%. The real test failed
its provisional drivable occupancy and static false-motion bounds for both pose streams, plus
the moving-cell mean EPE ceiling for LiDAR odometry.

| 81 sweeps, round three | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Eligible objects found | 537 / 561 (95.72%) | 537 / 561 (95.72%) |
| Occupied road cells in boxes | 46.02% | 45.79% |
| Drivable free / unknown / occupied | 95.548% / 0.756% / 3.696% | 95.538% / 0.749% / 3.713% |
| Moving occupied and dynamic cells | 130 occupied / 95 dynamic | 130 occupied / 94 dynamic |
| Positive direct LiDAR cells that stayed occupied | 125 / 130 | 125 / 130 |
| Scored moving box-sweeps | 58 / 73 | 58 / 73 |
| Moving-cell EPE, mean / median | 1.647 / 0.610 m/s | 1.620 / 0.604 m/s |
| Moving-object median EPE | 0.568 m/s | 0.561 m/s |
| Dynamic outside grown moving boxes | 13,997 / 302,296 (4.63%) | 11,793 / 301,994 (3.91%) |
| 1 s all-track forecast recall / IoU | 7.60% / 6.82% | 6.82% / 6.08% |
| 2 s all-track forecast recall / IoU | 5.79% / 5.09% | 4.13% / 3.69% |
| 1 s supported forecast recall / IoU | 16.17% / 14.85% | 14.52% / 13.10% |
| 2 s supported forecast recall / IoU | 9.21% / 7.65% | 6.58% / 5.59% |

The spatial and source-conditioned stationary baselines had zero intersection at 1 s and 2 s.
At 0.2 s, the recorded-pose source-conditioned recall was 224/777 with estimated velocity,
63/777 with zero velocity and 250/777 with annotated displacement. The corresponding LiDAR
odometry results were 229/777, 63/777 and 249/777. At 1 s estimated velocities landed 100/558 cells for recorded poses
and 92/558 for LiDAR odometry. Annotated displacement landed 133/558 and 131/558 respectively.

### Round-four configuration sweep

The driver compared eight direct-hit configurations over the 81 sweeps with recorded poses.
All used the same camera map, direct LiDAR rays and LK history qualification. The three
baselines carried into round five are the disabled rule, the single-return rule with prior
limited to −0.25 nat, and the single-return rule with prior limited to −1.0 nat.
All enabled configurations used a +0.5 nat minimum weighted direct vote.

| Candidate | Object recall | Occupied road in boxes | Drivable occupied / free | False motion | Moving occupied cells | Moving-cell EPE median / mean (m/s) | Moving-object median EPE (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disabled | 94.83% | 81.83% | 1.89% / 97.50% | 3.22% | 70 | 0.841 / 2.057 | 0.609 |
| Single return, −0.25 nat | 95.72% | 46.02% | 3.70% / 95.55% | 4.63% | 130 | 0.610 / 1.647 | 0.568 |
| Single return, −0.6 nat | 95.72% | 48.64% | 3.43% / 95.73% | 4.32% | 130 | 0.620 / 1.661 | 0.610 |
| Single return, −1.0 nat | 95.72% | 51.32% | 3.21% / 96.03% | 4.36% | 127 | 0.636 / 1.594 | 0.635 |
| Two returns | 95.72% | 47.07% | 3.52% / 95.75% | 4.78% | 130 | 0.610 / 1.647 | 0.568 |
| One neighbour | 95.72% | 45.87% | 3.68% / 95.56% | 4.67% | 130 | 0.610 / 1.647 | 0.568 |
| One neighbour, −0.6 nat | 95.72% | 48.56% | 3.42% / 95.74% | 4.33% | 130 | 0.620 / 1.661 | 0.610 |
| Two returns with one neighbour | 95.72% | 47.04% | 3.51% / 95.75% | 4.79% | 130 | 0.610 / 1.647 | 0.568 |

| Candidate | All 1 s recall / IoU | All 2 s recall / IoU | Supported 1 s recall / IoU | Supported 2 s recall / IoU | Source-conditioned 1 s recall / IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disabled | 2.33% / 2.06% | 2.89% / 2.55% | 5.24% / 4.63% | 4.61% / 3.85% | 5.70% / 5.21% |
| Single return, −0.25 nat | 7.60% / 6.82% | 5.79% / 5.09% | 16.17% / 14.85% | 9.21% / 7.65% | 17.92% / 17.06% |
| Single return, −0.6 nat | 7.60% / 6.84% | 5.79% / 5.11% | 16.17% / 14.94% | 9.21% / 7.69% | 17.56% / 16.72% |
| Single return, −1.0 nat | 7.29% / 6.57% | 6.20% / 5.49% | 15.51% / 14.37% | 9.87% / 8.29% | 16.85% / 16.10% |
| Two returns | 7.60% / 6.84% | 5.79% / 5.09% | 16.17% / 14.85% | 9.21% / 7.65% | 17.92% / 17.06% |
| One neighbour | 7.60% / 6.82% | 5.79% / 5.09% | 16.17% / 14.85% | 9.21% / 7.65% | 17.92% / 17.06% |
| One neighbour, −0.6 nat | 7.60% / 6.84% | 5.79% / 5.11% | 16.17% / 14.94% | 9.21% / 7.69% | 17.56% / 16.72% |
| Two returns with one neighbour | 7.60% / 6.84% | 5.79% / 5.09% | 16.17% / 14.85% | 9.21% / 7.65% | 17.92% / 17.06% |

The stationary source-conditioned baseline has zero recall and IoU at 1 s for every row.
Return-count and adjacency gates left most of the extra road occupancy. A −1 nat cap brought
drivable occupancy from 3.70% to 3.21%, still above the 1.89% measured with the prior rule
disabled. The measurements are consistent with dense in-slab returns producing the excess
occupancy. One likely contributor is road grade. Where the road rises relative to the ego
origin, the fixed `[0, 1.5)` m band admits terrain returns that ordinarily pass below it.
The [ObjectStage real-data test](../test/objects.argoverse.browser.spec.ts) also documents
hillside ground classified as obstacles. The stronger negative prior had been suppressing
some of these hits before the direct-hit rule was added.

### Round-five ground-mask sweep

The driver ran the six combinations below with recorded poses on all 81 sweeps. The camera
pipeline and ObjectStage each ran once per sweep. Two LiDAR adapters shared those inputs,
with three occupancy stages per mask setting.

| Ground mask / direct-hit prior | Object recall | Occupied road cells | Occupied road in boxes | Drivable occupied / free | False motion | Moving occupied cells | Moving-cell EPE median / mean (m/s) | Moving-object median EPE (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off / disabled | 94.83% | 6,102 | 81.83% | 1.89% / 97.50% | 3.22% | 70 | 0.841 / 2.057 | 0.609 |
| Off / −0.25 nat | 95.72% | 11,923 | 46.02% | 3.70% / 95.55% | 4.63% | 130 | 0.610 / 1.647 | 0.568 |
| Off / −1.0 nat | 95.72% | 10,356 | 51.32% | 3.21% / 96.03% | 4.36% | 127 | 0.636 / 1.594 | 0.635 |
| On / disabled | 95.19% | 5,020 | 95.88% | 1.56% / 97.87% | 0.38% | 82 | 0.631 / 1.186 | 0.620 |
| On / −0.25 nat | 95.72% | 5,545 | 95.18% | 1.72% / 97.70% | 0.37% | 130 | 0.681 / 1.641 | 0.661 |
| **On / −1.0 nat** | **95.72%** | **5,354** | **95.37%** | **1.66% / 97.76%** | **0.39%** | **126** | **0.694 / 1.606** | **0.664** |

| Ground mask / direct-hit prior | All 1 s recall / IoU | All 2 s recall / IoU | Supported 1 s recall / IoU | Supported 2 s recall / IoU | Source-conditioned 1 s recall / IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off / disabled | 2.33% / 2.06% | 2.89% / 2.55% | 5.24% / 4.63% | 4.61% / 3.85% | 5.70% / 5.21% |
| Off / −0.25 nat | 7.60% / 6.82% | 5.79% / 5.09% | 16.17% / 14.85% | 9.21% / 7.65% | 17.92% / 17.06% |
| Off / −1.0 nat | 7.29% / 6.57% | 6.20% / 5.49% | 15.51% / 14.37% | 9.87% / 8.29% | 16.85% / 16.10% |
| On / disabled | 6.67% / 6.06% | 6.20% / 5.66% | 14.19% / 13.40% | 9.87% / 8.67% | 15.23% / 14.68% |
| On / −0.25 nat | 7.91% / 7.12% | 5.37% / 4.89% | 16.83% / 15.55% | 8.55% / 7.47% | 18.10% / 17.09% |
| **On / −1.0 nat** | **7.91% / 7.13%** | **6.20% / 5.68%** | **16.83% / 15.60%** | **9.87% / 8.72%** | **18.10% / 17.09%** |

The stationary source-conditioned baseline had zero recall and IoU at 1 s for all six runs.
The ground-mask toggle at −1.0 nat cut occupied road cells from 10,356 to 5,354 and false
motion from 4.36% to 0.39%, with moving support changing from 127 to 126 cells. That is
consistent with road-grade returns accounting for much of the clutter in the unmasked setting.

### Round-six defaults and regression bounds

Use ObjectStage's SMRF ground mask and the −1.0 nat free-prior limit. Compared with the
−0.25 nat masked variant, this preserved 51 hits on the 645-cell 1 s truth set and raised the
2 s hits from 13 to 15 on 242 cells, with 191 fewer occupied road cell-sweeps. It retained
126 occupied moving cell-sweeps, compared with 130 for the −0.25 nat variant and 82 with the
masked rule disabled.

Final two-pose run (81 sweeps, ObjectStage SMRF ground mask, −1.0 nat free-prior limit,
LiDAR weight 1, camera-depth weight 0.25). Ego motion comes either from the recorded
`city_SE3_egovehicle` poses or from the demo's own LiDAR odometry (`OdometryStage`, 0 rejected
steps); both streams see identical observations.

| Metric | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Annotated objects with an occupied cell (≥ 10 returns, in grid) | 537/561 (95.7%) | 537/561 (95.7%) |
| Occupied road cells inside annotated boxes | 95.4% | 95.0% |
| Drivable cells free / unknown / occupied | 97.8% / 0.6% / 1.7% | 97.7% / 0.6% / 1.7% |
| Observed share of the grid | 60.4% | 60.4% |
| Moving-footprint cell-sweeps occupied | 126/1,137 (11.1%) | 126/1,137 |
| Moving-cell EPE mean / median (m/s) | 1.61 / 0.69 | 1.79 / 0.50 |
| Moving-object median EPE (m/s), 58 box-sweeps, 3 tracks | 0.66 | 0.44 |
| Static-box cell EPE median (m/s) | 0.25 | 0.27 |
| Static false motion (occupied cells off moving boxes classified dynamic) | 0.39% | 0.48% |
| Forecast 1 s recall / IoU, all tracks (stationary baseline 0 / 0) | 7.9% / 7.1% (51/645) | 6.5% / 5.7% |
| Forecast 2 s recall / IoU, all tracks (baseline 0 / 0) | 6.2% / 5.7% (15/242) | 1.7% / 1.4% (4/242) |
| Forecast 1 s / 2 s recall, tracks with current occupancy | 16.8% / 9.9% | 13.9% / 2.6% |
| Same donors moved 1 s: estimated / stationary / annotated recall | 18.1% / 0% / 23.3% | 15.1% / 0% / 23.3% |
| Same donors moved 0.2 s: estimated / stationary / annotated recall | 29.5% / 7.9% / 31.7% | 26.0% / 7.9% / 31.4% |

Round history (recorded poses): round 1 static false motion 11.8%, moving-cell median EPE 0.73,
1 s forecast recall 18.8% but against an unscored baseline; round 2 (masked LK, two-match
confirmation) false motion 3.2%, 1 s recall 2.3%; round 3 (direct-hit prior relaxation) 1 s
recall 7.6% but drivable occupied 3.7% and road-in-box share 0.46 from road-grade ground
returns; round 5–6 (SMRF ground mask) road-in-box 0.95, drivable occupied 1.7%, false motion
0.39%, 1 s recall 7.9%.

The 2 s forecast under odometry is weak (4/242 hits) and a single lost hit would fail its floor;
draw the 2 s contour only as an indication. Bounds in the real test sit just below both runs; the
run is deterministic. GPU timings are not measured (other tracks were running): treat any
timing as provisional and profile with `?profile` after integration.

## Toolkit issues

- The volume operator rejects `POINT_CAPACITY × (192 + 192 + 3 − 2)` before dispatch.
  It also clamps each submission at ±32 nat. To recover the exact whole-sweep counts from
  the installed API, reset batches of up to 32,768 rays and configure a single 1/1024 nat tick
  per hit or traversal. No batch can saturate at that scale. Add the net tick totals and
  count the endpoints separately using the same half-open grid. Apply the configured weights
  just once. Exporting raw hit and traversal tallies from the toolkit would remove duplicate
  endpoint binning and allow larger batches. The operator also requires one origin row per
  endpoint, so the stage duplicates the constant origin on allocation.
- LK reports displacement in row-column order. The world port yields x-y, but the reverse
  lookup operates in pixel coordinates, so the stage binds the pixel outputs and
  converts after the check. The scalar confidence cannot replace a match-consistency
  check and says little on a flat interior or a single long edge.
- `GPURasterReprojection` publishes one scalar band per node. Variance and provenance
  require shared support across state fields, which motivates the packed custom gather.
- ObjectStage already publishes `groundMask` from `GPUPointCloudSMRF`. Its interpolated
  height-above-ground column is private. The occupancy adapter uses the mask through
  `GPUVolumeOccupancyFusion.hits` and keeps the original segment for free traversal.

## Open limitations

- Open review minor (not fixed): the direct-hit fixtures do not test the weighted threshold at
  the default single-return setting (one +0.875 nat hit on a saturated free prior should publish
  −128 ticks; weighted evidence just below +0.5 nat should keep the decayed free prior).

- The selected accuracy comes from one 81-sweep Pittsburgh log. Only 126 of 1,137 moving
  footprint cell-sweeps are occupied even though at least one occupied cell is found for
  537 of 561 eligible boxes. The all-track forecast reaches 7.91% recall at 1 s and 6.20%
  at 2 s in the recorded run. The zero stationary score at those horizons reflects the
  geometry of this log. The source-conditioned 0.2 s diagnostic supplies shorter-range context.
- The LiDAR slab and the camera obstacle band are fixed in ego z. SMRF handles much of the
  graded road on this log. Errors in ground labelling, occlusion and different road profiles
  still affect both inverse-sensor evidence and the direct-hit rule. Each sweep uses one ray
  origin for the combined LiDAR data.
- Raster LK relies on observed overlap and texture and can confuse changes in visibility
  with motion. Prediction uses constant velocity, diagonal uncertainty and a single velocity
  per cell. Occupancy and velocity quality depend on the chosen ego steps, and the forecasts
  carry neither semantic intent nor a future turn model.
- The integrated playback and optional scene-flow measurements require evaluation after
  wiring. The full metrics readback and particle overlay cost also need profiling in playback.

## Integration changes

Ordering (from review): keep fusion and any active learned-map production ahead of
`drivable.run()`, which also scores those maps. Then run objects (for the ground mask), the
masked LiDAR observation, the persistent update, and occupied-object scoring. On a pose-source
switch, reset occupancy and recreate the metrics accumulator so the comparison row reports
only its labelled pose source. Forecast slices are taken by zero-based horizon index
(`forecast.subarray(i * MAP_CELLS, (i + 1) * MAP_CELLS)`) and labelled by `horizons[i]` seconds.

1. In `src/argoverse/log.ts`, add `private readonly sensorToEgo = new Map<string, Pose>();` to
   `ArgoverseLog`. In its constructor replace `const sensorToEgo = new Map<string, Pose>();`
   with `const {sensorToEgo} = this;`. Add a method next to `getCalibration`:

   ```ts
   getLidarOrigin(sensor = 'up_lidar'): readonly [number, number, number] {
     const pose = this.sensorToEgo.get(sensor);
     if (!pose) throw new Error(`LiDAR sensor ${sensor} has no extrinsic calibration`);
     return [pose[3], pose[7], pose[11]];
   }
   ```

   In the real spec replace `loadLidarOrigin()` with `activeLog.getLidarOrigin()` and remove
   the calibration loader and its imports.
2. In `src/demo.ts` import `DynamicOccupancyLidar`, `DynamicOccupancyStage`,
   `DynamicOccupancyObservation`, `DynamicOccupancySnapshot`, `ArgoverseOccupancyReference`,
   `DynamicOccupancyMetrics`, `getStep` and `identityPose`. Add fields for the LiDAR observation,
   the persistent stage, the reference, and the metrics accumulator. Construct the existing
   `DrivableStage` with the per-depth-source maps, then construct `ObjectStage` with
   `regionOfInterest: this.drivable.drivable`. Construct the LiDAR observation with
   `new DynamicOccupancyLidar(device, {...columns, groundMask: this.objects.groundMask},
   {origin: log.getLidarOrigin()})` when ground filtering is selected. Construct the persistent stage
   with observations `{id: 'lidar-rays', kind: 'lidar', directRayCast: true, map: this.occupancyLidar.map}` and
   `{id: 'camera-depth', kind: 'camera', map: this.pipeline.cameraMap}`. For available model
   variants, append `{id, kind: 'learned', map: variant.source.map}`, using their `LearnedKind`
   IDs. Type the list as `DynamicOccupancyObservation[]`. Construct the reference with the log
   and the accumulator with `this.dynamicOccupancy.horizons` and optional diagnostic horizons
   `[0.2]`.
3. Append `{id: 'persistent', map: this.dynamicOccupancy}` to the `OccupiedObjectsStage`
   source list. Its drivable reference is the raster already published by `DrivableStage`.
   On `restarted`, reset the persistent stage, clear its previous ego pose and recreate the
   metric accumulator. In `step()`, run `pipeline.upload` and `pipeline.run`, then
   `drivable.run()`, `objects.setAnnotations(annotations)`, `objects.run()` and
   `occupancyLidar.run()` in that order. After the learned and odometry submissions and
   before scoring obstacles, compute the default recorded step with
   `getStep(previousEgoToCity, egoToCity)` or use `identityPose()` for the first sweep.
   Fetch `egoToCity` with `this.log.getEgoToCity(frame.timestampNanoseconds)` and save it
   after a successful update. When offering LiDAR odometry, move the existing
   `this.odometry.readStep()` before the persistent update and pass
   `odometryStep?.accepted ? odometryStep.currentToPrevious : identityPose()`. Reuse that
   result in `FrameResults`, reset occupancy when changing pose source, and label the source
   in the comparison row. Submit the persistent update with
   `seconds: this.log.getSeconds(frame.timestampNanoseconds)` and `weights: {'camera-depth':
   0.25, learned: 0, 'learned-lidar': 0}` as the initial configuration. If a learned model
   is enabled for fusion, give it a nonzero weight only when its map was produced on that
   sweep, and calibrate for temporal carry of camera groups. A paused overlay or source switch
   should redraw the current state without submitting a second update for the same timestamp.
4. Add `dynamicOccupancy` and `occupancyReport` fields to `FrameResults` using
   `DynamicOccupancySnapshot` and `ReturnType<DynamicOccupancyMetrics['summarize']>`. At the
   existing readback point call `this.dynamicOccupancy.readSnapshot()` and read the
   `this.drivable.drivable` uint32 column and the signed `this.occupancyLidar.map.logOdds`
   column. Call `this.occupancyMetrics.addFrame(snapshot, drivableMask,
   this.occupancyReference.getFrame(frameIndex, this.occupancyMetrics.referenceHorizons), lidarOdds)`.
   Store the snapshot for arrows and the summary for comparisons. `getMap(source)` supplies
   the per-depth-source diagnostics and route planning. Destroy consuming stages before the
   persistent stage, then destroy the LiDAR observation before ObjectStage and the pipeline.
   For production playback the comparison snapshot can move to its own gated readback path.
5. In `src/view/present.ts`, change `Presenter.draw` and the key type of its map-binding cache
   to `Pick<MapColumns, 'logOdds' | 'validity'>`. In `Demo.present()`, pass
   `this.dynamicOccupancy` as the second argument to `this.presenter.draw`. Use the existing
   map fragment colours, with teal for valid negative log odds and amber for valid positive
   log odds. Let absolute odds set intensity and alpha. Emit transparent pixels where
   `validity == 0` so blank cells represent unknown space. Keep the texture placement
   supplied by the existing BEV ground-plane layer.
6. In `src/comparisons.ts` import `DynamicOccupancyMetrics` as a type and add
   `getDynamicOccupancyComparison(report: ReturnType<DynamicOccupancyMetrics['summarize']>,
   poseSource: 'recorded' | 'odometry'): Comparison`. Use ID `dynamic-occupancy`, the title
   “Persistent occupancy and flow”, and “Argoverse boxes and tracks · HD map” as the reference.
   Add the pose source, object recall, occupied road within boxes, drivable free/unknown/occupied
   shares, observed grid share, moving-footprint coverage, moving-cell and moving-object median
   EPE, static-box EPE, and false motion. Use the existing percentage and number formatters
   and display null as `MISSING`. Show 1 s and 2 s recall and IoU alongside their stationary
   baselines for both cohorts. Call the function in `Demo.describe` with the accumulator
   summary and the pose source saved in `FrameResults`.
7. In `src/view/scene-view.ts`, add `flowField` and `occupancyForecast` boolean controls to
   `SceneLayers`. Add optional `dynamicOccupancy: DynamicOccupancySnapshot` and
   `occupancyHorizons: readonly number[]` fields to `SceneFrame`. Pass the snapshot and
   `this.dynamicOccupancy.horizons` from `Demo.present()`. In `SceneView.show`, sample
   every fourth row and column with `state === 3` for velocity arrows. At each selected cell,
   draw a segment from the MAP centre at `GROUND_HEIGHT + 0.05` to the centre plus
   `0.4 * velocity` in ego axes. Add a short V-shaped head at the tip and transform all
   endpoints with `transformPosePoint(egoToLocal, …)`. Add a `LineLayer<Segment>` named
   `occupancy-velocity` using the box layer's source and target accessors.
8. When `layers.occupancyForecast` is on, take each verified horizon's slice
   `forecast.subarray(h * MAP_CELLS, (h + 1) * MAP_CELLS)`. For every cell with `p > 0.5`,
   emit an edge segment on each side whose four-neighbour cell has `p <= 0.5` or is outside
   the grid. Use `MAP.minimum + column * MAP.cellSize` and the analogous row coordinate
   for the lower corner. Transform the segment ends at `GROUND_HEIGHT + 0.08` with the same
   ego-to-local pose. Add a separate `LineLayer<Segment>` per horizon with distinct colours
   and a horizon label on the overlay control. In `src/App.tsx`, add both booleans to
   `DEFAULT_OPTIONS.layers` with value `false` and add “Occupancy velocity” and
   “Occupancy forecast” to `LAYER_LABELS`.
9. For optional particle trails, add a GPU stage after the occupancy update. Copy
   `dynamicOccupancy.velocity` into a packed `float32x2` field, writing NaN for cells with
   `state !== 3`. Bind it to `GPUParticleAdvection` with MAP width and height. Pack the
   float parameters with `getGPUParticleAdvectionParameterValues` using
   `fieldPlacement: {origin: [-48, -48], cellSize: [0.5, 0.5]}` and `timeStep: dt` in
   seconds. Pack frame index and reset through `getGPUParticleAdvectionUint32ParameterValues`.
   Before advancing a
   consecutive frame, transform saved particle positions and trail-ring points from the
   previous ego frame to the current ego frame with the inverse planar step. Set the
   particle reset flag on a seek or pose-source change. Render the trail ring in logical
   age order through the same ego-to-local transform used by the arrows.

### Scene-flow input

Use `LidarSceneFlowStage.columns` or `FusedSceneFlowStage.columns` from the scene-flow track
once its current-sweep output is available. The vector is `p_now - p_then` in metres per
sweep, expressed in current ego axes. Require the flow's compensation pose source to match
the occupancy pose source. Build a BEV reduction stage before constructing
`DynamicOccupancyStage`. Give it columns shaped as
`{velocity: Column<'float32x2'>, variance: Column<'float32'>, validity: Column<'uint32'>}`
with `MAP_CELLS` rows and pass them as `velocityEvidence`.

On each consecutive sweep, clear the reduction, admit finite valid flow with positive
matching confidence, and bin each point's current XY position into its MAP cell. Use positive
LiDAR confidence when that column is available. For fused flow, expose a measurement confidence
or retain the underlying per-point confidence and exclude static fallback vectors explicitly.
Divide the XY displacement by elapsed sweep seconds to get m/s. Reduce confidence
weighted first and second moments, using sample scatter and the confidence of the estimate
to choose a shared variance in (m/s)². A cell without valid support publishes validity zero.
Submit the reduction after scene flow and before `dynamicOccupancy.update`, and clear
velocity validity for the first frame after a seek or a rejected registration in odometry mode.
The occupancy stage corrects occupied cells with this measurement after LK. If the two
estimates share the same evidence, calibrate their combined confidence or set
`estimateVelocity: false` for the comparison against the external field alone.
