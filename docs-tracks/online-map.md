# Track: online HD map reconstruction (classical)

Both pose sources use the same LiDAR sweeps and SMRF flags. Round 5 after pinning is the
final measured Chromium baseline. It measures both pose sources at four offsets of the world
grid and fits lane geometry using the positions of bright returns within each cell.

## Data available in the mirror (log 02678d04, 81 sweeps)

- `ArgoverseLog.loadSweep` decodes the `intensity` column into `LidarSweep.intensities` as one
  uint8 per return. The auxiliary loader reads the row-aligned `laser_number` column from the
  same Feather file. The mirror uses IDs 0–63. The pipeline uploads `points` and `pointCount`.
  `OnlineMapStage` packs and uploads intensity and optional laser numbers together.
- **Ground-height raster: no.** The fetch script keeps only `map/*.json`
  (`scripts/fetch-argoverse.mjs`, the `name.startsWith('map/') && name.endsWith('.json')` filter),
  so `map/<log>_ground_height_surface____PIT.npy` is not mirrored. The matching
  `<log>___img_Sim2_city.json` (city → raster: R = I, t = (-6621.3, -1489.8), s = 3.333 px/m,
  i.e. 0.30 m cells) *is* mirrored, because it is JSON.
- **Vector map**: 92 lane segments (89 vehicle, 3 bike), 9 pedestrian crossings, 7 drivable areas.
  Lane mark types over the 184 boundary references: NONE 145, DOUBLE_SOLID_YELLOW 32,
  SOLID_WHITE 7. Every map vertex has a city-frame z, which serves as the elevation reference
  while the ground-height raster is absent.

## Reconstruction

The row-major raster increases east along columns and north along rows. Positions are in city
coordinates minus `log.localOrigin`, including z. `gridForTrajectory` snaps the bounding box of
the supplied poses plus the requested margin to the cell lattice. The replay test uses a 27 m
margin, comprising the 25 m accumulation radius and 2 m of allowance for odometry drift. The
mirrored trajectory gives a 458 × 665 grid (304,570 cells). A 0.20 m cell puts a 0.15 m stripe
roughly one cell across while leaving enough support after repeated sweeps. Raster support and
connectivity are still cell-wise. The sub-cell bright-return centroids refine the vector geometry.

`run(sweep, egoToLocal)` reads `points`, `pointCount` and `ObjectStage.groundMask`. It packs
two returns per `uint32` storage word, with one intensity byte and one laser byte per return.
It also uploads the row-major 3 × 4 pose.
A ground return contributes to the containing world cell within a 25 m horizontal ego-frame
range. The terrain band stores a count and a signed two-word sum of heights rounded to the nearest
millimetre. Each sweep builds ground intensity histograms in the same 5 m range bins measured
below, with 64 intensity buckets, four codes per bucket and eight contention shards. A second
histogram accumulates across sweeps per laser and range bin, including the current sweep. With
at least 32 ground returns in a beam/range bin, its upper-median bucket centre is the background.
Other returns use the sweep's range-only median with a minimum of 16 returns, borrowing the
nearest supported ring if needed. A return votes bright when it exceeds its background by at
least five codes and 35% of that background. The real browser spec uses laser metadata for both
pose sources. Calling `run` with intensity alone uses range-only calibration.

The independent LiDAR paint channel stores supported returns within 10 m, bright votes and a
signed two-word sum of background-subtracted intensity. It also sums both fractional cell
coordinates of each bright return in unsigned two-word fixed point, at 1/256 cell resolution,
to derive the per-cell bright-return centroid. Both yellow stripes resolve at this range.
Beyond 10 m the measured peaks weaken sharply. The zebra channel uses stronger bars,
keeps independent votes and contrast, and accumulates to the same 25 m limit as terrain.
Carry comes from the old low word returned by `atomicAdd`. Terrain and range-only evidence
are independent of point and sweep order for fixed pose inputs. The running beam calibration
is deterministic for a fixed chronological sweep order. Reset clears the beam histogram.
Counts use 32-bit words, sufficient even if all returns in the mirror hit one cell. `run` uses
four small compute passes with at most eight storage bindings and no readback. Queue order keeps
the uploads, histogram and accumulation together. Another channel, such as ground-projected
camera paint confidence, can accumulate its own votes and support on the same raster.

`extract()` publishes terrain means and masks on demand. A cell is observed from three admitted
ground returns. `GPUTerrainDerivatives` computes Horn slope in degrees and supplies its own
validity band for the complete 3 × 3 neighbourhood. `GPURasterRankFilter` supplies a radius-one
validity-aware median height for the curb flank taps. The curb kernel tests eight normals and
fits a median height using at least two distinct raster taps per side, reaching 0.6 m down the lower
flank and 0.8 m into the upper flank. The measured cross-section rose about 0.08 m across 0.4 m.
The kernel therefore looks for a 0.055–0.38 m step, at least 0.03 m above flank spread, with a
0.016 m rise near the foot and 0.043 m at the far tap. The far tap uses 0.4 m or advances
one raster step if the nominal distances round to the same cell. It checks matching sections to both sides at
0.4 m or to one side at 0.6 m. Coverage still depends on SMRF retaining the flanks.

A CPU flood seeds the nearest eligible supported cell within 1.2 m of each supplied pose, then
follows four-neighbour ground for up to 11 m. A link can change height by at most 25% of one cell
plus 8 mm. A single missing cell can be crossed at the same height tolerance to reduce scan-ring
striping. A valid Horn slope above 19° stops further growth. Oriented curb evidence blocks links
across the rise, including gaps of up to 0.85 m spanned by like-oriented evidence along the curb.
Only measured breaks whose lower side is reachable publish curb detections. Ramps and longer
gaps can still connect the flood to pavement.

A paint candidate needs at least two votes and a 20% bright-return share in an observed road
cell. Two radius-three rank filters give road-only local medians for vote share and mean
normalised intensity. A candidate must exceed the vote median by 8 percentage points or 20%
of its value, whichever is larger, and exceed the normalised intensity median by two codes.
The lighter early gate preserves connected fragments for the geometric stripe filter.
Background estimation ignores unsupported cells. A 0.4 m stand-off from curb evidence and the
road exterior removes gutter and sidewalk transitions. One-cell scan gaps are filled only for
the exterior distance test and the linking corridor. The cell needs two neighbours along one of
twelve tangent directions within about 0.6 m, and cannot have candidate paint on both sides
0.4 m across that tangent. The vote threshold and local contrast were chosen with the
recorded-pose CPU probe described below.
The zebra detector works on observed road with at least two votes, a 35% bright share, and a
16-code contrast above the road-only local lower quartile. Zebra evidence bypasses the lane
stand-off, directional width, and component aspect gates. The template searches twelve
directions for three runs separated by dark gaps on observed road with supported crossing-channel
reflectance. This condition applies on the main transect and the adjacent alignment checks.
A run can be up to 0.70 m wide on the
raster. The centre spacings must be 0.44–1.08 m and agree within 0.24 m, with at least 1.0 m total
normal span. At least three neighbouring transects must see aligned runs and dark gaps over a
tangential span of at least 1.2 m. Stripe ends within two cells of the certified core extend the
footprint. The zebra footprint is removed from the lane mask before thinning and tracing.

`GPURasterSkeleton` applies Zhang–Suen thinning independently to the curb and lane-marking masks.
On readback the tracer omits redundant diagonal shortcuts and walks each undirected skeleton
edge once. Outward tangents within about 40° of a straight continuation pair up at junctions.
Free ends can bridge a gap of up to 0.65 m when both tangents align and the gap lies on the
sensor road. Isolated skeleton cells can contribute when neighbouring cells establish their
tangent and a bridge connects them to other evidence. A second pass searches 24 axes over
±2.1 m to recover narrow runs broken by quantisation, with at least five skeleton cells and gaps
up to 1.15 m. It keeps proposals that add at least three previously uncovered centres. Both
linking passes exclude the crossing footprint. The curb tracer removes short terminal spurs.
The lane tracer leaves them for component confirmation and tries longer compatible geometry
first. Lane components target a 1.5 m minimum length, a 4:1 length-to-width ratio and a maximum
width of 0.45 m. The sparse linker compares bright-return positions. Acceptance combines their
transverse drift and median sectional paint width, with two staggered 0.4 m sections, a 0.12 m
footprint estimate and a 0.06 m allowance for sparse sampling. The footprint and allowance are
based on the near-range paint profile, where each stripe spans roughly 0.15 m.
Raster traversal checks the fitted lane segments against the linking corridor and splits them
at excluded links. One trace contributes each shared interval. Nearly coincident portions within
0.025 m and 5.7° are trimmed separately for paint and curbs, with extensions anchored on the
retained segment. The tracer splits through-lines at retained branch positions and nonconsecutive
revisits so a loop joined to a stem keeps its self-edge.
`GPULineSimplification` selects Douglas–Peucker vertices at 0.10 m tolerance. The stage restores
the fitted vertices wherever a shortcut crosses an excluded cell. It trims shared intervals again
and checks the published marking geometry at the precision used by the scene buffers. The GPU
output stores compact XY vertices, offsets with a terminal offset, endpoint nodes, two node
indices per edge, and edge kinds. Thinning and
simplification expose convergence in the snapshot. The GPU vector buffers belong to the current
snapshot. Reacquire them after `extract()` and release scene references before publishing a new
snapshot, resetting or destroying the stage.

## Comparison on observed cells

- **Lane markings.** Keep painted AV2 boundary types and de-duplicate shared paths by canonical
  centimetre XY vertex order, allowing reversed paths. The mirror has 21 unique painted
  boundaries from 39 references. AV2's `DOUBLE_SOLID_YELLOW` centreline represents two stripes
  typically 0.2–0.3 m apart. Both are compared to that one centreline. Clip detected polylines and
  reference geometry to the union of observed grid cells and split at holes. Resample each
  surviving fragment uniformly by arclength at approximately 0.10 m using interval midpoints.
  Each sample carries the arclength it represents. Chamfer distance is the symmetric mean of
  the two arclength-weighted mean nearest-sample XY distances. Truncated Chamfer caps each nearest
  distance at 1 m before averaging. Precision and recall are the respective fractions of detected
  and reference length within inclusive distance gates of 0.5 m and 1 m. The staged diagnostics
  measure paint, skeleton, represented trace vertices and accepted component cells with unit
  weight, and raw, linked and final lines with arclength weights. Isolated-cell and linked-singleton
  counts show how much skeleton evidence reaches the vector geometry.
- **Crosswalks.** Concatenate `edge1` and reversed `edge2` into a closed footprint and rasterise
  the polygon union at cell centres. `GPUPerceptionMetrics` computes binary mask intersection over
  union using the observed mask. The summary treats an empty observed union as undefined and
  reports false-positive cell area, including when reference coverage is zero.
- **Curbs.** Dissolve internal drivable-area seams by splitting overlapping or intersecting
  outline segments and keeping only sections with drivable area on one side. Clip and resample
  this union boundary with the same rule as lane boundaries.
  Report the median nearest distance from detected curb cell centres to the clipped outline
  samples, and the fraction of boundary arclength within 0.5 m or 1 m of a detected curb centre.
  Count detected curb cells inside and outside the filled drivable union.
  Tile cuts, span joins, and road edges without raised pavement can all appear in the reference.
- **Elevation.** At each distinct lane-boundary, crosswalk-edge and drivable-area vertex in an
  observed cell, subtract the unshifted map vertex z from that cell's reconstructed mean z.
  Report the median absolute error and the arithmetic mean signed error (bias). The Argoverse
  ground-height raster is absent from the mirror, so the score uses vector vertices. Report the
  distinct archive, in-grid and observed vertex counts beside the score.

Each pose source is scored over its own observed mask at all four grid offsets. The two
unshifted runs are also scored over the intersection of their observed masks. The common-mask
crosswalk calculation uses the CPU equivalent of the binary mask IoU.

## Measurements and tests

The range check decoded every tenth sweep of the 81-sweep mirror, starting at frame zero.
Road-height candidates were returns at −0.60 to −0.10 m in ego z. Density is the candidate count
divided by the full annulus area and by nine sweeps. This coarse proxy includes some non-road
returns and misses ground on changing grades. The density drop and intensity distribution
support the 25 m cutoff and sweep-local range background normalisation.

| Range (m) | Candidates per m² per sweep | Intensity median | Intensity p90 |
| --- | ---: | ---: | ---: |
| 0–5 | 15.23 | 18 | 43 |
| 5–10 | 16.68 | 13 | 32 |
| 10–15 | 6.94 | 12 | 39 |
| 15–20 | 3.07 | 8 | 31 |
| 20–25 | 1.39 | 7 | 30 |
| 25–30 | 0.89 | 7 | 27 |
| 30–35 | 0.42 | 9 | 26 |
| 35–40 | 0.21 | 10 | 26 |

The first Chromium run passed the original synthetic spec and reached the crosswalk assertion
after replaying all 81 sweeps for both pose sources. The baseline below uses the original
detector, seam-inclusive curb reference and equal sample weights. The review measured 57.3%,
56.9%, 29.3% and 6.3% recorded-pose recall at 0.5 m over marking cells, skeleton cells, raw traces
and final lines respectively. About 94% of recorded curb cells lay outside the drivable union.

| First Chromium run | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Observed cells | 66,162 | 66,064 |
| Accumulation median / p95 (ms) | 0.40 / 0.50 | 0.30 / 0.40 |
| Extraction / summary (ms) | 204.1 / 20.3 | 191.1 / 20.1 |
| Lane Chamfer / capped Chamfer (m) | 5.796 / 0.941 | 6.185 / 0.983 |
| Lane precision / recall at 0.5 m | 7.08% / 6.27% | 1.65% / 1.94% |
| Lane precision / recall at 1 m | 7.08% / 10.59% | 1.65% / 3.79% |
| False-positive crossing area (m²) | 2.36 | 2.76 |
| Median curb distance (m) | 6.783 | 6.126 |
| Curb recall at 0.5 m / 1 m | 20.97% / 32.87% | 24.91% / 38.13% |
| Elevation median absolute error / bias (m) | 0.035 / −0.012 | 0.043 / 0.071 |

The first run saw no rejected odometry steps and 0.454 m final position error. There were 1,807
distinct elevation reference vertices in the archive, 104 in the grid and 81 supported in each
pose run. The nearest annotated crossing footprint was 43.65 m from any of the recorded sweep
origins. All nine crossing polygons rasterise to zero cells even before observation masking.
This is a negative crossing test. A positive real-data check needs a user-selected mirror window
that reaches a crossing, using `npm run fetch-data -- --start <s>`.

### Round 2 Chromium replay

The real test passed over all 81 sweeps. Both runs reported zero false-positive crossing area
and convergence for thinning and simplification. Their common observation mask had 62,419 cells.
The curb metric uses dissolved drivable outlines and lane scores weight represented arclength.

| Round 2 measurement | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Observed cells | 66,162 | 66,064 |
| Road cells | 37,862 | 37,436 |
| Accumulation median / p95 (ms) | 0.50 / 0.60 | 0.40 / 0.50 |
| Extraction / summary (ms) | 73.3 / 40.3 | 69.1 / 38.2 |
| Paint-cell precision / recall at 0.5 m | 4.87% / 32.35% | 5.63% / 33.27% |
| Skeleton recall at 0.5 m | 32.35% | 32.82% |
| Raw trace recall at 0.5 m | 15.36% | 19.65% |
| Final marking precision / recall at 0.5 m | 4.04% / 15.18% | 3.78% / 19.65% |
| Final marking precision / recall at 1 m | 4.16% / 23.87% | 3.90% / 29.78% |
| Lane Chamfer / capped Chamfer (m) | 4.050 / 0.913 | 3.970 / 0.895 |
| Detected curb cells | 54 | 57 |
| Median curb distance (m) | 0.072 | 0.145 |
| Curb recall at 0.5 m / 1 m | 12.19% / 20.69% | 12.75% / 23.14% |
| Elevation median absolute error / bias (m) | 0.0350 / −0.0121 | 0.0429 / 0.0715 |

LiDAR odometry had no rejected steps. Its mean/max step errors were 0.0115/0.0434 m and
0.0342°/0.0891°. Its mean/max absolute errors across sweeps were 0.1417/0.4541 m and
0.3893°/0.7957°. Elevation has 1,807 archive vertices, 104 in-grid, 81 supported per run and 80
on the common mask.

### Round 3 sensor cross-sections

The real spec reads the GPU SMRF ground flags after each sweep and profiles the original
LiDAR returns with the recorded pose. Each return goes into the nearest perpendicular
reference segment projection inside 2.5 m, with 0.05 m offset bins. The projection must fall in
an observed cell. Lane offsets are positive to the right of the stored reference path direction.
The intensity measurement subtracts the median background of the return's 5 m annulus from its
raw code before averaging. It reports raw mean intensity on the same returns, separately for
0–10, 10–20 and 20–25 m sensor range. For curbs, dissolved segments are oriented with road on
the left, so the road side is negative. Ground z is relative to the median supported surface
0.45, 0.65 and 0.85 m inboard at each boundary station.

These tables are from the local CPU probe using the same histogram, profile and recorded-pose
code with the CPU approximation of SMRF. That probe found 66,163 observed cells versus 66,162
in the Round 2 GPU replay. The Round 3 GPU-flag profile reproduced the near-range means given
here. The 0–10 m intensity has two peaks near −0.15 m and +0.10 m. The −0.175 and
+0.125 m bins averaged 15.55 and 15.84 raw codes (−1.14 and −1.19 normalised), versus 6.75 and
9.30 raw codes in the two centre bins immediately beside zero. By 20–25 m the contrast across
the two stripe offsets is about one raw code or less. This supports preferring near-range
returns over using a higher global intensity cutoff.

The road-side elevation stays near −0.007 m beside the outline. It rises to +0.019 m at
+0.05–0.15 m, +0.045 m at +0.15–0.25 m, and +0.072 m at +0.35–0.50 m relative to the same
road-side baseline. Aggregation across outlines smears sections with distinct curbs and sections
without a raised edge. The measured 0.08 m rise explains why the original 0.085 m minimum and
steeper flank tests missed many rounded edges.

<details>
<summary>Intensity profile, all 0.05 m bins</summary>

Each range column shows mean normalised / mean raw intensity in codes, with the return count in
parentheses.

| Signed offset (m) | 0–10 m | 10–20 m | 20–25 m |
| ---: | ---: | ---: | ---: |
| -2.475 | -7.45 / 8.78 (1,032) | -6.72 / 4.94 (748) | -3.27 / 4.73 (158) |
| -2.425 | -7.78 / 8.42 (1,075) | -6.85 / 4.88 (742) | -3.34 / 4.54 (166) |
| -2.375 | -7.82 / 8.48 (1,067) | -6.43 / 5.23 (750) | -3.16 / 4.80 (179) |
| -2.325 | -8.26 / 8.05 (1,135) | -6.95 / 4.87 (753) | -3.14 / 4.94 (173) |
| -2.275 | -8.13 / 8.25 (1,136) | -6.77 / 4.94 (739) | -2.75 / 5.08 (155) |
| -2.225 | -8.78 / 7.63 (1,153) | -6.86 / 4.89 (777) | -3.11 / 4.82 (176) |
| -2.175 | -8.56 / 7.88 (1,152) | -6.83 / 4.89 (757) | -3.02 / 5.00 (174) |
| -2.125 | -8.25 / 8.25 (1,175) | -6.69 / 5.01 (790) | -3.12 / 4.90 (174) |
| -2.075 | -8.15 / 8.40 (1,157) | -7.03 / 4.80 (782) | -3.08 / 4.86 (169) |
| -2.025 | -8.54 / 8.04 (1,191) | -7.00 / 4.70 (784) | -2.81 / 5.05 (155) |
| -1.975 | -8.79 / 7.88 (1,205) | -7.12 / 4.63 (800) | -3.34 / 4.70 (173) |
| -1.925 | -9.39 / 7.47 (1,219) | -7.14 / 4.58 (771) | -3.28 / 4.81 (174) |
| -1.875 | -9.22 / 7.56 (1,186) | -7.12 / 4.66 (770) | -2.93 / 4.78 (168) |
| -1.825 | -9.45 / 7.39 (1,202) | -7.21 / 4.48 (775) | -3.37 / 4.67 (159) |
| -1.775 | -9.49 / 7.31 (1,200) | -7.21 / 4.54 (790) | -3.15 / 4.75 (181) |
| -1.725 | -9.48 / 7.31 (1,192) | -7.30 / 4.45 (796) | -3.53 / 4.61 (165) |
| -1.675 | -9.58 / 7.24 (1,214) | -7.35 / 4.39 (799) | -3.29 / 4.64 (180) |
| -1.625 | -9.70 / 7.17 (1,208) | -7.50 / 4.31 (762) | -3.28 / 4.60 (159) |
| -1.575 | -9.92 / 6.92 (1,212) | -7.46 / 4.25 (799) | -3.52 / 4.57 (180) |
| -1.525 | -9.68 / 7.11 (1,205) | -7.45 / 4.30 (796) | -3.51 / 4.64 (175) |
| -1.475 | -9.82 / 7.03 (1,223) | -7.48 / 4.24 (787) | -3.21 / 4.54 (151) |
| -1.425 | -9.78 / 7.10 (1,203) | -7.54 / 4.18 (791) | -3.52 / 4.45 (175) |
| -1.375 | -9.89 / 6.96 (1,210) | -7.56 / 4.19 (792) | -3.60 / 4.52 (164) |
| -1.325 | -9.86 / 7.01 (1,211) | -7.61 / 4.21 (790) | -3.41 / 4.59 (180) |
| -1.275 | -9.84 / 6.98 (1,227) | -7.45 / 4.21 (796) | -3.19 / 4.68 (158) |
| -1.225 | -9.60 / 7.18 (1,176) | -7.42 / 4.31 (782) | -3.42 / 4.57 (171) |
| -1.175 | -9.27 / 7.44 (1,132) | -7.32 / 4.40 (788) | -3.52 / 4.59 (165) |
| -1.125 | -9.07 / 7.65 (1,118) | -7.27 / 4.42 (777) | -3.38 / 4.65 (168) |
| -1.075 | -9.34 / 7.42 (1,153) | -7.30 / 4.40 (787) | -3.44 / 4.63 (168) |
| -1.025 | -9.33 / 7.39 (1,185) | -7.20 / 4.47 (776) | -3.18 / 4.76 (165) |
| -0.975 | -9.47 / 7.30 (1,205) | -7.23 / 4.47 (786) | -3.41 / 4.82 (176) |
| -0.925 | -9.12 / 7.57 (1,190) | -7.09 / 4.65 (787) | -3.22 / 4.75 (165) |
| -0.875 | -8.74 / 7.78 (1,188) | -7.09 / 4.58 (781) | -3.19 / 4.90 (166) |
| -0.825 | -8.61 / 8.05 (1,205) | -7.01 / 4.75 (793) | -3.39 / 4.69 (173) |
| -0.775 | -8.21 / 8.31 (1,174) | -6.79 / 4.85 (785) | -2.86 / 4.99 (175) |
| -0.725 | -8.05 / 8.56 (1,202) | -6.64 / 5.09 (799) | -2.98 / 5.10 (166) |
| -0.675 | -7.86 / 8.83 (1,200) | -6.49 / 5.26 (794) | -2.95 / 5.21 (165) |
| -0.625 | -7.66 / 9.06 (1,203) | -6.19 / 5.52 (777) | -2.74 / 5.33 (166) |
| -0.575 | -7.47 / 9.28 (1,208) | -5.84 / 5.86 (778) | -2.18 / 5.62 (180) |
| -0.525 | -7.23 / 9.51 (1,244) | -5.56 / 6.05 (756) | -2.89 / 5.33 (169) |
| -0.475 | -7.02 / 9.78 (1,238) | -5.25 / 6.48 (762) | -2.01 / 5.92 (172) |
| -0.425 | -6.87 / 9.88 (1,258) | -4.86 / 6.67 (746) | -2.16 / 5.88 (178) |
| -0.375 | -6.64 / 10.15 (1,241) | -4.67 / 6.99 (734) | -2.04 / 5.92 (161) |
| -0.325 | -6.42 / 10.33 (1,288) | -4.54 / 7.10 (719) | -2.02 / 5.98 (178) |
| -0.275 | -6.01 / 10.71 (1,285) | -4.31 / 7.38 (712) | -1.74 / 6.32 (171) |
| -0.225 | -3.66 / 13.10 (1,295) | -3.02 / 8.61 (708) | -1.99 / 5.98 (152) |
| -0.175 | -1.14 / 15.55 (1,279) | -3.88 / 7.87 (698) | -2.36 / 5.59 (148) |
| -0.125 | -1.71 / 15.15 (1,249) | -4.47 / 7.08 (614) | -2.72 / 5.24 (157) |
| -0.075 | -6.11 / 10.65 (1,217) | -6.45 / 5.15 (570) | -3.28 / 4.91 (137) |
| -0.025 | -10.11 / 6.75 (1,337) | -7.60 / 4.07 (659) | -3.09 / 4.67 (163) |
| +0.025 | -7.41 / 9.30 (1,411) | -5.89 / 5.66 (654) | -3.10 / 4.94 (149) |
| +0.075 | -1.09 / 15.83 (1,391) | -4.93 / 6.81 (647) | -2.56 / 5.29 (160) |
| +0.125 | -1.19 / 15.84 (1,418) | -5.20 / 6.38 (628) | -2.93 / 5.25 (138) |
| +0.175 | -4.08 / 12.98 (1,367) | -5.51 / 6.16 (590) | -2.88 / 5.08 (165) |
| +0.225 | -6.74 / 10.40 (1,407) | -5.70 / 5.99 (620) | -2.46 / 5.29 (144) |
| +0.275 | -7.25 / 9.92 (1,454) | -5.94 / 5.68 (623) | -2.82 / 5.17 (141) |
| +0.325 | -7.08 / 10.15 (1,481) | -6.00 / 5.63 (628) | -2.51 / 5.26 (152) |
| +0.375 | -7.56 / 9.80 (1,491) | -6.09 / 5.51 (635) | -3.21 / 5.04 (140) |
| +0.425 | -8.01 / 9.31 (1,514) | -6.47 / 5.14 (605) | -2.63 / 5.14 (140) |
| +0.475 | -8.10 / 9.30 (1,510) | -6.62 / 5.00 (620) | -3.41 / 4.66 (139) |
| +0.525 | -8.27 / 9.09 (1,516) | -6.65 / 4.90 (619) | -2.87 / 4.96 (156) |
| +0.575 | -8.29 / 9.09 (1,550) | -6.86 / 4.72 (637) | -3.18 / 4.60 (144) |
| +0.625 | -8.34 / 8.91 (1,525) | -6.93 / 4.70 (633) | -3.18 / 4.78 (143) |
| +0.675 | -8.29 / 8.98 (1,526) | -7.01 / 4.66 (639) | -3.06 / 4.82 (143) |
| +0.725 | -8.31 / 8.95 (1,568) | -7.07 / 4.63 (626) | -3.44 / 4.62 (146) |
| +0.775 | -8.34 / 8.96 (1,552) | -7.24 / 4.45 (685) | -2.92 / 4.68 (150) |
| +0.825 | -8.01 / 9.20 (1,570) | -7.23 / 4.38 (668) | -3.47 / 4.58 (142) |
| +0.875 | -7.89 / 9.36 (1,594) | -7.17 / 4.48 (678) | -3.25 / 4.86 (152) |
| +0.925 | -7.36 / 9.80 (1,591) | -7.06 / 4.59 (711) | -3.21 / 4.53 (131) |
| +0.975 | -7.15 / 10.01 (1,605) | -7.00 / 4.68 (678) | -3.22 / 4.76 (156) |
| +1.025 | -6.94 / 10.19 (1,598) | -6.91 / 4.80 (690) | -3.43 / 4.61 (122) |
| +1.075 | -6.66 / 10.46 (1,596) | -6.95 / 4.74 (696) | -3.17 / 4.74 (155) |
| +1.125 | -6.81 / 10.33 (1,606) | -6.94 / 4.79 (700) | -3.25 / 4.56 (135) |
| +1.175 | -6.76 / 10.38 (1,610) | -6.86 / 4.89 (693) | -3.23 / 4.63 (144) |
| +1.225 | -6.28 / 10.89 (1,652) | -6.70 / 5.10 (723) | -3.46 / 4.75 (143) |
| +1.275 | -5.44 / 11.77 (1,643) | -6.55 / 5.23 (709) | -2.94 / 4.83 (142) |
| +1.325 | -4.91 / 12.23 (1,677) | -6.45 / 5.26 (731) | -3.01 / 4.83 (139) |
| +1.375 | -4.78 / 12.38 (1,676) | -6.45 / 5.28 (729) | -3.17 / 4.74 (134) |
| +1.425 | -4.72 / 12.36 (1,703) | -6.45 / 5.26 (709) | -3.09 / 4.75 (137) |
| +1.475 | -4.67 / 12.31 (1,698) | -6.48 / 5.22 (725) | -3.12 / 4.57 (147) |
| +1.525 | -4.79 / 12.17 (1,690) | -6.17 / 5.51 (745) | -3.13 / 4.99 (117) |
| +1.575 | -4.35 / 12.64 (1,721) | -6.57 / 5.21 (720) | -2.80 / 4.89 (149) |
| +1.625 | -4.96 / 12.13 (1,746) | -6.71 / 5.05 (699) | -2.86 / 4.97 (127) |
| +1.675 | -5.27 / 11.67 (1,697) | -6.68 / 5.06 (702) | -3.28 / 4.59 (143) |
| +1.725 | -5.51 / 11.42 (1,708) | -6.98 / 4.83 (705) | -3.04 / 4.68 (123) |
| +1.775 | -5.78 / 11.15 (1,694) | -6.91 / 4.81 (691) | -3.12 / 4.59 (138) |
| +1.825 | -5.72 / 11.06 (1,736) | -7.17 / 4.65 (715) | -2.99 / 4.68 (122) |
| +1.875 | -5.70 / 11.12 (1,790) | -7.20 / 4.57 (718) | -3.16 / 4.48 (127) |
| +1.925 | -5.87 / 10.96 (1,836) | -7.18 / 4.58 (668) | -3.19 / 4.55 (131) |
| +1.975 | -6.11 / 10.80 (1,893) | -7.31 / 4.40 (724) | -3.13 / 4.44 (117) |
| +2.025 | -6.48 / 10.45 (1,904) | -7.56 / 4.25 (684) | -3.15 / 4.47 (136) |
| +2.075 | -6.92 / 10.03 (1,946) | -7.65 / 4.20 (692) | -3.77 / 4.07 (122) |
| +2.125 | -6.67 / 10.29 (2,010) | -7.52 / 4.19 (701) | -3.52 / 4.27 (136) |
| +2.175 | -6.86 / 10.11 (2,113) | -7.74 / 4.03 (687) | -3.45 / 4.19 (124) |
| +2.225 | -7.28 / 9.82 (2,197) | -7.95 / 3.88 (690) | -3.71 / 4.19 (139) |
| +2.275 | -7.61 / 9.85 (2,338) | -7.97 / 3.78 (702) | -3.53 / 4.15 (131) |
| +2.325 | -8.18 / 9.78 (2,739) | -7.87 / 3.94 (674) | -3.48 / 4.32 (124) |
| +2.375 | -8.23 / 10.25 (3,281) | -7.56 / 4.09 (705) | -3.71 / 4.03 (159) |
| +2.425 | -7.24 / 11.12 (3,351) | -7.69 / 4.05 (721) | -3.32 / 4.47 (123) |
| +2.475 | -7.26 / 10.96 (2,346) | -7.47 / 4.36 (674) | -3.54 / 4.10 (156) |

</details>

<details>
<summary>Elevation profile, all 0.05 m bins</summary>

| Signed offset (m) | Mean ground z above the local road-side baseline (cm) | Returns |
| ---: | ---: | ---: |
| -2.475 | +3.31 | 4,562 |
| -2.425 | +3.19 | 4,562 |
| -2.375 | +2.98 | 4,381 |
| -2.325 | +3.03 | 4,496 |
| -2.275 | +2.93 | 4,518 |
| -2.225 | +2.85 | 4,537 |
| -2.175 | +2.83 | 4,524 |
| -2.125 | +2.73 | 4,586 |
| -2.075 | +2.56 | 4,853 |
| -2.025 | +2.45 | 5,014 |
| -1.975 | +2.34 | 4,994 |
| -1.925 | +2.12 | 4,777 |
| -1.875 | +2.21 | 4,491 |
| -1.825 | +2.14 | 4,213 |
| -1.775 | +2.91 | 4,034 |
| -1.725 | +2.87 | 3,862 |
| -1.675 | +2.42 | 3,896 |
| -1.625 | +2.00 | 3,756 |
| -1.575 | +1.94 | 3,794 |
| -1.525 | +1.65 | 3,763 |
| -1.475 | +1.51 | 3,723 |
| -1.425 | +1.37 | 3,699 |
| -1.375 | +1.36 | 3,665 |
| -1.325 | +1.25 | 3,664 |
| -1.275 | +1.12 | 3,672 |
| -1.225 | +1.05 | 3,649 |
| -1.175 | +0.82 | 3,753 |
| -1.125 | +0.82 | 3,869 |
| -1.075 | +0.63 | 3,908 |
| -1.025 | +0.59 | 3,824 |
| -0.975 | +0.47 | 3,854 |
| -0.925 | +0.44 | 3,800 |
| -0.875 | +0.37 | 3,797 |
| -0.825 | +0.30 | 3,798 |
| -0.775 | +0.21 | 3,794 |
| -0.725 | +0.12 | 3,846 |
| -0.675 | +0.05 | 3,939 |
| -0.625 | -0.02 | 4,036 |
| -0.575 | -0.10 | 4,073 |
| -0.525 | -0.22 | 4,060 |
| -0.475 | -0.23 | 4,213 |
| -0.425 | -0.37 | 4,276 |
| -0.375 | -0.44 | 4,265 |
| -0.325 | -0.52 | 4,180 |
| -0.275 | -0.61 | 4,249 |
| -0.225 | -0.69 | 4,278 |
| -0.175 | -0.74 | 4,267 |
| -0.125 | -0.76 | 4,332 |
| -0.075 | -0.84 | 4,461 |
| -0.025 | -0.76 | 4,837 |
| +0.025 | -0.66 | 4,935 |
| +0.075 | +1.03 | 6,660 |
| +0.125 | +2.75 | 7,208 |
| +0.175 | +3.75 | 10,063 |
| +0.225 | +5.37 | 9,089 |
| +0.275 | +6.48 | 6,002 |
| +0.325 | +6.85 | 4,994 |
| +0.375 | +7.05 | 4,881 |
| +0.425 | +7.15 | 5,006 |
| +0.475 | +7.47 | 5,457 |
| +0.525 | +7.56 | 5,448 |
| +0.575 | +7.60 | 5,351 |
| +0.625 | +7.45 | 5,469 |
| +0.675 | +7.64 | 5,521 |
| +0.725 | +7.87 | 5,612 |
| +0.775 | +7.91 | 6,037 |
| +0.825 | +8.28 | 6,665 |
| +0.875 | +8.89 | 6,095 |
| +0.925 | +8.79 | 6,029 |
| +0.975 | +8.90 | 5,752 |
| +1.025 | +9.38 | 4,632 |
| +1.075 | +9.67 | 4,257 |
| +1.125 | +9.89 | 4,129 |
| +1.175 | +9.91 | 4,135 |
| +1.225 | +10.04 | 4,309 |
| +1.275 | +10.45 | 4,521 |
| +1.325 | +10.72 | 4,900 |
| +1.375 | +10.41 | 5,076 |
| +1.425 | +10.16 | 4,755 |
| +1.475 | +9.81 | 5,168 |
| +1.525 | +10.73 | 4,528 |
| +1.575 | +11.44 | 4,146 |
| +1.625 | +11.61 | 4,081 |
| +1.675 | +11.60 | 4,183 |
| +1.725 | +11.98 | 4,505 |
| +1.775 | +11.55 | 3,934 |
| +1.825 | +11.32 | 3,814 |
| +1.875 | +11.29 | 3,807 |
| +1.925 | +11.44 | 4,026 |
| +1.975 | +11.47 | 3,760 |
| +2.025 | +11.76 | 3,577 |
| +2.075 | +11.91 | 3,570 |
| +2.125 | +12.14 | 3,638 |
| +2.175 | +12.42 | 3,720 |
| +2.225 | +12.57 | 3,820 |
| +2.275 | +12.47 | 3,930 |
| +2.325 | +12.63 | 4,015 |
| +2.375 | +12.69 | 4,167 |
| +2.425 | +13.04 | 4,215 |
| +2.475 | +13.67 | 4,760 |

</details>

### Round 3 CPU diagnostic replay

Replaying the Round 2 detector in the CPU probe found 212 isolated skeleton cells. Reference
recall at 0.5 m fell from 0.337 on all skeleton centres to 0.175 on centres incident to traced
edges, then to 0.170 on the resampled raw traces. Most of the loss preceded junction stitching
and simplification. Using near-range paint, the curb barrier, road-interior stand-off, and the
new coherent links and width filter gave the following recorded-pose results in the proxy.
This probe measures accepted geometry before the final GPU Douglas–Peucker pass.

| Metric | Round 3 CPU recorded-pose probe |
| --- | ---: |
| Road cells / paint-interior cells before observed gate | 36,343 / 30,230 |
| Paint-cell precision / recall at 0.5 m | 21.5% / 52.1% |
| Skeleton / raw-trace recall at 0.5 m | 51.7% / 31.8% |
| Accepted line precision / recall at 0.5 m | 15.0% / 17.4% |
| Published curb cells | 600 |
| Curb median distance / recall at 0.5 m | 0.483 m / 42.0% |

The narrow and elongated component check improves selectivity at the cost of some stripe
coverage. The more sensitive curb stencil improves recall at the cost of a higher median
boundary distance.

### Round 3 Chromium replay

The real spec passed. The synthetic rotated zebra with a sampling hole regressed to 0.24 IoU
against its 0.50 gate. The lane road-interior exclusion was also masking the zebra flanks.
Round 4 uses a separate zebra signal and preserves the 0.50 assertion for that fixture. A
second positive fixture uses 0.52 m bars. The real window remains a crossing negative case.

| Round 3 measurement | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Observed / road cells | 66,162 / 36,343 | 66,064 / 36,256 |
| Accumulation median / p95 (ms) | 0.40 / 0.70 | 0.40 / 0.50 |
| Extraction / summary (ms) | 314.4 / 42.4 | 299.5 / 28.3 |
| Paint-cell precision / recall at 0.5 m | 20.27% / 48.29% | 20.63% / 43.58% |
| Skeleton / raw trace / linked recall at 0.5 m | 47.84% / 29.47% / 36.73% | 42.95% / 29.06% / 34.34% |
| Final lane precision / recall at 0.5 m | 15.08% / 18.14% | 19.09% / 15.14% |
| Final lane recall at 1 m | 23.31% | 18.33% |
| Lane Chamfer / capped Chamfer (m) | 3.919 / 0.851 | 4.693 / 0.848 |
| Curb cells | 600 | 683 |
| Median curb distance (m) | 0.483 | 0.634 |
| Curb recall at 0.5 m / 1 m | 41.99% / 57.26% | 44.72% / 61.33% |
| False-positive crossing area (m²) | 0 | 0 |
| Elevation median absolute error / bias (m) | 0.0350 / −0.0121 | 0.0429 / 0.0715 |

The common mask again contained 62,419 cells.

### Round 4 per-laser comparison

The recorded-pose CPU probe repeated the cross-section with the 64 laser IDs and the same
running histogram as the GPU path. Each entry below is the paired mean residual in intensity
codes, range-only → per-laser. Offsets combine the corresponding 0.05 m bins. The actual
browser replay logs both residual distributions and their standard deviations on identical
returns using the GPU SMRF mask. Raw means and the elevation profile remain comparable to
the previous tables.

| Offset interval (m) | 0–10 m | 10–20 m | 20–25 m |
| --- | ---: | ---: | ---: |
| −0.75 to −0.40 | −7.44 → −6.58 | −5.84 → −4.17 | −2.55 → −2.77 |
| −0.20 to −0.10 (stripe) | −1.42 → −0.55 | −4.15 → −2.80 | −2.54 → −2.36 |
| −0.05 to +0.05 (centre gap) | −8.73 → −8.53 | −6.75 → −5.41 | −3.10 → −2.71 |
| +0.05 to +0.15 (stripe) | −1.14 → −0.89 | −5.06 → −3.63 | −2.73 → −2.48 |
| +0.40 to +0.75 | −8.23 → −7.78 | −6.81 → −5.30 | −3.11 → −2.71 |

All 148,096, 72,050 and 15,349 paired returns in the three respective range bands used a
supported beam median in the CPU probe. At 0–10 m the two stripe contrasts above the centre
gap changed from 7.31 and 7.59 codes to 7.98 and 7.64. That is a modest gain, mostly on one
side. Individual near-range residual standard deviations went both ways. The gain correction
does not establish that every visible scan ring is gone. At 20–25 m, the stripe contrasts still
remain below half a code against the gap in the beam-calibrated profile.

The same CPU replay compared reconstruction with the previous range-only calibration and the
new beam calibration. With only the calibration switched and the previous stroke gates held,
paint-cell precision/recall at 0.5 m rose from 21.6%/52.1% to 26.2%/54.7%. With the lighter
early evidence gate and revised gap stitching, the beam-calibrated run had 56.9% skeleton recall,
44.2% raw trace recall, and 52.1% linked recall at 0.5 m. Accepted geometry before GPU
simplification measured 32.2% precision and 43.0% recall. Those are recorded-pose CPU proxy
results. The revised GPU run measures the final polylines and both pose modes.

The CPU zebra geometry check kept the synthetic narrow and wide cases at approximately 0.78
and 0.73 IoU, and found zero cells in the parallel-lane/scattered-paint case. The 16-code lower
quartile gate also gave zero false crossing cells in the recorded CPU replay.

### Round 4 Chromium replay

Both browser specs passed, including the rotated crossing with a sampling hole and the
alternating laser-gain fixture. The recorded browser cross-section measured near-range
stripe-to-centre contrasts of 7.31 → 7.99 and 7.59 → 7.64 codes after per-laser calibration.

| Round 4 measurement at the original grid origin | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Observed / road cells | 66,162 / 36,343 | 66,064 / 36,256 |
| Accumulation median / p95 (ms) | 0.60 / 0.70 | 0.60 / 0.70 |
| Extraction / summary (ms) | 308.3 / 42.7 | 271.5 / 31.0 |
| Paint-cell precision / recall at 0.5 m | 21.50% / 55.84% | 19.43% / 49.49% |
| Skeleton / raw-trace / linked recall at 0.5 m | 55.29% / 44.03% / 50.64% | 48.31% / 31.05% / 39.63% |
| Final precision / recall at 0.5 m | 31.37% / 40.44% | 14.30% / 18.15% |
| Final precision / recall at 1 m | 31.37% / 44.69% | 14.30% / 21.80% |
| Chamfer / capped Chamfer (m) | 3.405 / 0.687 | 4.156 / 0.864 |
| Detected / reference crossing cells | 0 / 0 | 0 / 0 |
| Curb cells (inside / outside drivable union) | 600 (114 / 486) | 683 (175 / 508) |
| Median curb distance (m) | 0.483 | 0.634 |
| Curb recall at 0.5 m / 1 m | 41.99% / 57.26% | 44.72% / 61.33% |
| Elevation archive / in-grid / observed vertices | 1,807 / 104 / 81 | 1,807 / 104 / 81 |
| Elevation median absolute error / bias (m) | 0.0350 / −0.0121 | 0.0429 / 0.0715 |

All three operators converged for both reconstructions. There were 62,419 common observed cells.
On that intersection, the recorded and odometry final recalls were 41.40% and 18.72% at 0.5 m.
Odometry had zero rejected steps, a mean / maximum per-sweep position error of 0.142 / 0.454 m,
and a mean / maximum per-sweep rotation error of 0.389° / 0.796°.

### Round 5 grid-phase check

With Round 4 code, the reviewer's recorded-pose CPU control moved accepted-line precision /
recall at 0.5 m from 32.2% / 43.0% to 11.3% / 17.9% by shifting the grid origin 0.10 m on both
axes. The table below shows the Round 5 recorded CPU proxy using bright-return centroids,
distinct curb taps and interval trimming. It uses CPU ground and raster approximations and
measures geometry before the final GPU Douglas–Peucker pass.

| Origin offset (east, north) in m | Accepted P / R at 0.5 m | Accepted P / R at 1 m |
| --- | ---: | ---: |
| (0, 0) | 22.97% / 49.18% | 23.00% / 54.53% |
| (0.10, 0) | 25.31% / 48.54% | 25.31% / 55.67% |
| (0, 0.10) | 21.28% / 45.51% | 21.28% / 52.11% |
| (0.10, 0.10) | 22.93% / 42.95% | 23.06% / 47.51% |
| Mean | 23.12% / 46.55% | 23.16% / 52.46% |
| Minimum | 21.28% / 42.95% | 21.28% / 47.51% |

The browser check accumulates eight maps with one points upload, SMRF run and odometry step
per sweep. It reports each phase and the mean, minimum and maximum of all four final rates and
both Chamfers for each pose source.

### Round 5 Chromium replay after pinning

All nine GPU tests passed, including the eight synthetic cases. The real spec passed three
consecutive Chromium runs after pinning. The single-origin table below is from that pinned
run, before the corridor and topology fixes from the final review; the four-phase marking
statistics are given both after (final) and before those fixes. Review: gpt-6.2-astra approved
in round 4.

| Round 5 measurement at the original grid origin | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Observed / road cells | 66,162 / 37,142 | 66,064 / 36,661 |
| Accumulation median / p95 (ms per sweep) | 0.60 / 0.80 | 0.50 / 0.70 |
| Extraction / summary (ms) | 182.1 / 47.3 | 147.8 / 36.5 |
| Paint-cell precision / recall at 0.5 m | 21.54% / 55.84% | 19.33% / 47.59% |
| Skeleton / raw-trace / linked recall at 0.5 m | 55.29% / 44.03% / 52.64% | 46.78% / 29.61% / 39.65% |
| Final precision / recall at 0.5 m | 22.63% / 49.09% | 17.05% / 32.46% |
| Final precision / recall at 1 m | 22.66% / 54.44% | 17.09% / 38.83% |
| Chamfer / capped Chamfer (m) | 3.103 / 0.686 | 3.623 / 0.784 |
| Detected / reference crossing cells | 0 / 0 | 0 / 0 |
| Curb cells (inside / outside drivable union) | 617 (114 / 503) | 828 (261 / 567) |
| Median curb distance (m) | 0.512 | 0.800 |
| Mean of four phase curb medians (m) | 0.477 | 0.820 |
| Curb recall at 0.5 m / 1 m | 41.23% / 54.67% | 44.75% / 60.92% |
| Four-phase mean curb recall at 0.5 m | 42.26% | 44.56% |
| Elevation archive / in-grid / observed vertices | 1,807 / 104 / 81 | 1,807 / 104 / 81 |
| Elevation median absolute error / bias (m) | 0.0350 / −0.0121 | 0.0429 / +0.0715 |
| Mean of four phase elevation median absolute errors (m) | 0.0324 | 0.0445 |

**Final, after the corridor and topology fixes** (Chromium, all 9 GPU tests and 22 node tests
pass; recall is unchanged, only precision moved):

| Final metric across four phases, post-fix | Recorded mean / min / max | Odometry mean / min / max |
| --- | ---: | ---: |
| Precision at 0.5 m | 21.74% / 19.50% / 23.26% | 17.15% / 15.93% / 19.03% |
| Recall at 0.5 m | 44.17% / 39.29% / 49.09% | 32.94% / 29.01% / 37.04% |
| Precision at 1 m | 21.75% / 19.50% / 23.29% | 17.23% / 15.93% / 19.29% |
| Recall at 1 m | 49.68% / 45.42% / 54.44% | 38.80% / 33.58% / 43.47% |
| Chamfer (m) | 3.233 / 3.087 / 3.362 | 3.572 / 3.357 / 3.725 |
| Capped Chamfer (m) | 0.710 / 0.683 / 0.730 | 0.783 / 0.770 / 0.803 |

The same statistics before those fixes (the run the bounds were pinned on):

| Final metric across four phases, pre-fix | Recorded mean / min / max | Odometry mean / min / max |
| --- | ---: | ---: |
| Precision at 0.5 m | 21.19% / 18.96% / 22.63% | 16.66% / 15.30% / 18.59% |
| Recall at 0.5 m | 44.17% / 39.29% / 49.09% | 32.94% / 29.01% / 37.04% |
| Precision at 1 m | 21.19% / 18.96% / 22.66% | 16.74% / 15.30% / 18.87% |
| Recall at 1 m | 49.68% / 45.42% / 54.44% | 38.80% / 33.58% / 43.47% |
| Chamfer (m) | 3.245 / 3.103 / 3.378 | 3.576 / 3.364 / 3.733 |
| Capped Chamfer (m) | 0.712 / 0.686 / 0.733 | 0.785 / 0.772 / 0.805 |

Both thinning passes and simplification converged in all eight maps. Seven maps reported zero
crossing cells. Odometry at (0.10, 0.10) m reported eight false-positive cells (0.32 m²).
Shifted extraction took 250–295 ms for recorded poses and 275–291 ms for odometry.
The common mask contained 62,419 cells and 80 observed elevation vertices.

| Final metric on the common mask | Recorded poses | LiDAR odometry |
| --- | ---: | ---: |
| Precision / recall at 0.5 m | 22.67% / 50.38% | 17.09% / 32.96% |
| Precision / recall at 1 m | 22.70% / 55.61% | 17.14% / 39.67% |
| Chamfer / capped Chamfer (m) | 3.068 / 0.680 | 3.578 / 0.781 |
| Curb median distance (m) | 0.515 | 0.810 |
| Curb recall at 0.5 m / 1 m | 41.88% / 55.59% | 45.67% / 62.39% |

The real spec sets per-source limits from the weakest relevant phase, with about 7% headroom
and separate limits for the unshifted curb distance and common-mask scores. Phase means have
their own limits. The allowed mean-to-minimum loss is 2.4–5.3 percentage points per recorded
rate and 1.5–5.7 points per odometry rate, based on the measured spreads.

## Open findings

- Recorded-pose precision at 0.5 m fell from 31.37% in Round 4 to 22.63% at the original
  origin while recall rose from 40.44% to 49.09%. Odometry still trails recorded poses by
  11.23 percentage points of recall on average across phases.
- The unshifted odometry curb median grew from 0.634 m to 0.800 m and reached 0.862 m on a
  shifted grid. Boundary recall at 0.5 m stayed around 45% at the original origin while
  the number of detected cells grew from 683 to 828.
- The mirrored window has zero reference crossing coverage. The shifted odometry false
  positives are capped at the observed eight cells. The synthetic cases exercise crossing
  detection where a crossing is present.
- Elevation agreement uses archive vertices because the ground-height raster is absent from
  the mirror.
- Centroid fitting could move a valid bridge into an excluded road or crosswalk cell.
  The segment traversal now splits such bridges and restores original vertices when
  simplification proposes an unsafe shortcut. A Node fixture covers the 0.20 m grid reproduction.
- Trimming a nearly coincident approach could leave its extension disconnected. The trim now
  puts the extension endpoint on the retained trace, including attachments inside a segment.
  A Node fixture checks both directions of the 1 cm offset and an interior branch.
- Tangent joining could leave the loop of a stem-and-loop trace inside one graph edge.
  Nonconsecutive revisits now create junctions. A Node fixture checks that tracing and joining
  the shape still produces a stem and a self-edge.

## Running the checks

Vitest hides the console output of passing browser specs by default. Use `--silent=false` to
inspect the cross-sections, stage scores and timings.

```sh
npx vitest run --project node test/online-map
npm run typecheck:test
npx vitest run --project headless --silent=false test/online-map.synthetic.browser.spec.ts test/online-map.real.browser.spec.ts
VITE_ONLINE_MAP_DEBUG=1 npx vitest run --project headless --silent=false test/online-map.real.browser.spec.ts
```

Debug output in `.vitest/online-map/` includes five layers per pose source. The full-size PNGs
are north-up at one pixel per cell. Each layer also has a 40 × 60 m crop around the recorded
trajectory midpoint at four pixels per cell with nearest-neighbour scaling. Both sizes have
clean and annotated versions. Thin dashed overlays use cyan for drivable outlines, amber for
painted reference lines and lime for the pose trajectory.

## Toolkit gaps

- `GPUPointCloudRasterize` publishes per-invocation statistics and has no persistent accumulator
  port for appending sweeps. Its standard outputs include extrema, variance and IDW which this
  update does not consume. The stage transforms, gates and bins returns directly into fixed-point
  sums alongside the sweep-local range histogram passes. `GPUPointCloudGroundHeight` answers height-above-ground queries on
  scattered ground points and has no appendable raster output. `ObjectStage` owns SMRF.
- `GPUTerrainDerivatives` already implements the Horn gradient. It does not classify local
  step/slope discontinuities. The curb kernel compares oriented robust flanks and checks support
  along the edge. Connected-components labelling alone cannot constrain each traversed link by
  height difference or impose a maximum road distance from trajectory seeds. The bounded flood
  supplies those constraints when deriving the road mask.
- The toolkit rank filter gives median elevations and local paint-evidence backgrounds. The per-sweep range profile and
  paint votes, directional continuity and repeated-stripe recognition use WGSL glue. The zebra
  detector can miss crossings with other paint patterns or poorly observed gaps.
- `GPURasterSkeletonNetwork` is capped at 262,144 cells, below the replay grid's 304,570. Full-grid
  `GPURasterSkeleton` plus a CPU trace retains the 0.20 m lattice and avoids tile seams. Cropping to
  the sensor road can fit individual slices, but the stage accepts larger grids and a road crop's
  rectangular bound can still exceed the cap. The network operator also returns contracted
  junctions and graph edges without the intermediate skeleton mask used for score diagnostics.
  Tiling would still require cross-tile tangents and seam joining. Zhang–Suen
  can erase isolated 2 × 2 blocks and slightly shorten thick bar ends. The extraction reports
  whether thinning and simplification reached their fixed points.
- Raster distance fields measure between raster samples. The line metric uses exact planar nearest
  neighbours between vector samples after clipping, without rounding them back to cell centres.
  The filled crosswalk reference is a CPU cell-centre even–odd rasterisation and the IoU is GPU.

## Integration plan

In `vitest.config.ts` add `'@luma-contributors/analysis/gpu-terrain'` and
`'@luma-contributors/analysis/gpu-spatial-analysis'` to `optimizeDeps.include`. On the first
Chromium run Vite re-optimised these two dependencies while the tests were loading and the real
spec did not load until the retry.

1. In `src/demo.ts`, pass `packOnlineMapReference(map, log.localOrigin)` from `Demo.create` to the
   constructor. At the `new ObjectStage(...)` call, build `const onlineMapInputs = {...columns,
   groundMask: this.objects.groundMask}`. Compute `gridForTrajectory(log.sweepTimestamps.map(t =>
   log.getEgoToLocal(t)), ONLINE_MAP_RANGE + 2)`. Create two `OnlineMapStage` instances with those
   inputs, the same grid and `{reference: onlineMapReference}`. Destroy both alongside `objects`.
2. Call `recordedMap.run(frame.sweep, frame.egoToLocal)` after the object dispatch, once per
   accumulated frame. After the existing `odometry.readStep()` resolves, start `chainedPose` at
   `frame.egoToLocal` on a restart. Otherwise update it with
   `composePoses(odometryStep.currentToPrevious, chainedPose)` for accepted steps and hold it for
   rejected steps. Call `odometryMap.run(frame.sweep, chainedPose)` before the next points upload.
   For the existing seek restart, clear both maps when no extraction is in flight and anchor the
   chain at the seek frame. To show an entire log after a seek, replay the missing prefix in order
   before resuming accumulation. Use the same reset rule when playback wraps, so frames are not
   accumulated twice.
3. Run `await map.extract()` when the map is requested, at the last sweep, or periodically such as
   every 20 accumulated sweeps. Serialize extraction with scene publication and reset. In
   `src/comparisons.ts`, add `getOnlineMapComparison(summary: OnlineMapSummary | null, poseSource)`
   with coverage, the two Chamfer distances, both lane precision/recall gates, crosswalk IoU,
   curb distance/recall and vertex elevation error/bias. Format non-finite values as missing.
   In `src/demo.ts`, call it from the existing comparison list with the latest cached results of
   `readSummary()` for the two maps.
4. In `src/view/scene-view.ts`, add a `setOnlineMap(grid, snapshot)` method and draw the latest
   snapshot in world coordinates alongside the reference map. For a first `PathLayer`, use
   `snapshot.lines`, colour by `kind` and set each point's z from the containing observed elevation
   cell. For a resident view, use the new vector `vertices`, `offsets`, `kinds`, `endpoints` and
   `nodes` columns and the persistent raster columns. The raster quad is at `grid.origin` with
   dimensions `width × cellSize` by `height × cellSize`. Add an online-map checkbox to `SceneLayers`
   and the existing layer controls in `src/App.tsx` when the overlay is wired up.
5. In `src/argoverse/log.ts`, add `laserNumbers?: Uint8Array` to `LidarSweep` and import
   `readOnlineMapLaserNumbers` from `../stages/online-map-lidar`. Call it on the table already
   decoded in `loadSweep` to preserve row order and leave the field absent on metadata-free
   sweeps. This replaces the auxiliary Feather read on the mirror path.

   ```ts
   const laserNumbers = readOnlineMapLaserNumbers(table, table.numRows);
   return {timestampNanoseconds, pointCount: table.numRows, positions, intensities,
     ...(laserNumbers ? {laserNumbers} : {})};
   ```

6. In `src/perception/pipeline.ts`, add `lidarReflectance: column('lidar-reflectance', 'uint32',
   Math.ceil(POINT_CAPACITY / 2))` alongside `points` and `pointCount`. Import
   `packOnlineMapReflectance` from `../stages/online-map-lidar` and keep a reusable
   `private readonly lidarReflectanceWords = new Uint32Array(Math.ceil(POINT_CAPACITY / 2))`.
   In `upload`, use the same clamped `pointCount` for positions and reflectance.

   ```ts
   packOnlineMapReflectance(this.lidarReflectanceWords, frame.sweep, pointCount);
   if (pointCount > 0) {
     columns.lidarReflectance.buffer.write(this.lidarReflectanceWords.subarray(0, Math.ceil(pointCount / 2)));
   }
   ```

   Wire `columns.lidarReflectance` into `OnlineMapStage` in place of its private reflectance
   upload, keeping the pose and laser-presence flag supplied to `run`. Both consumers then read
   the same clamped row prefix from the pipeline upload.

### What fetch-argoverse would need for the ground-height raster

1. In `scripts/fetch-argoverse.mjs`, widen the map filter to
   `name.startsWith('map/') && (name.endsWith('.json') || name.endsWith('.npy'))`.
2. Add `groundHeightRaster: string | null` to the manifest, found like `mapArchive` with
   `/^map\/.*_ground_height_surface____[A-Z]{3}\.npy$/`.
3. In `src/argoverse/log.ts`, add `loadGroundHeight()` to parse the `.npy` header (dtype and
   shape) and return the float array and Sim2 (`R`, `t`, `s`). Resolve the Sim2 sidecar in the
   browser with ``fetch(`${this.base}map/${this.manifest.logId}___img_Sim2_city.json`)``
   so a city point maps to pixel `s * (R · p + t)`.
