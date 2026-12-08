# Perception

**Live demo: <https://bertch.github.io/perception/>** (needs a browser with WebGPU, such as Chrome or Edge)

A WebGPU perception demo on one real [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) log.
Everything between the decoded sensor frames and the pixels on screen runs on the GPU with the
`@luma-contributors/analysis` toolkit on luma.gl 10, deck.gl 10 and loaders.gl 5. Each toolkit
result is shown beside the data Argoverse ships for the same thing: its LiDAR, its 3D box
annotations and track ids, its HD map and its ego poses.

The scene can be built five ways:

- **LiDAR**: the sweep, seen through the seven ring cameras.
- **Cameras**: depth from the ring cameras alone, by motion stereo over each camera's own earlier
  frames. No LiDAR is used.
- **Fused**: LiDAR returns where there are any, and camera depth, rescaled per camera to agree
  with LiDAR, in between.
- **Learned**: MoGe-2 ViT-S depth on every camera image, scaled to motion stereo and to its
  neighbouring cameras where their views overlap. No LiDAR is used.
- **Learned + LiDAR**: Prompt Depth Anything ViT-S on every camera image, prompted with half of the
  LiDAR returns and scored on the other half.

The two learned sources need model weights, which are not in this repository (see
[DATA.md](DATA.md#model-weights)). Without them their buttons are disabled.

## Running it

The toolkit is a peer checkout, built, at `../luma-contributors`. A browser with WebGPU is needed
(Chrome or Edge).

```sh
npm install
npm run fetch-data   # mirrors 8 s of one log, about 330 MB, into public/data (gitignored)
npm run dev
```

`fetch-data` also writes uncompressed Arrow copies of the LZ4 Feather tables, which the reader
parses in under a millisecond instead of about 90 ms per LiDAR sweep. For a mirror fetched before
that step, run `npm run convert-data` once (see [DATA.md](DATA.md)).

`.npmrc` sets `install-links=true`, so npm copies the toolkit build into `node_modules` instead of
linking it. After rebuilding the toolkit, reinstall it to pick the build up
(`rm -rf node_modules/@luma-contributors && npm install`).

The data is CC BY-NC-SA 4.0 and is not in this repository. See [DATA.md](DATA.md).

The demo is deployed to GitHub Pages, with its data, by `.github/workflows/pages.yml`. See
[DATA.md](DATA.md#github-pages).

Add `?profile` to the URL to list GPU time per stage in the left panel. Profiling waits for the
queue after every stage, so playback is slower while it is on.

The learned models cost tens of milliseconds per camera, so during playback they run on one group
of cameras per frame and carry the others forward by the car's motion since their last estimate.
`?groups=1` runs every camera every frame; `?groups=2`, `3` (the default) or `4` split the ring
into that many groups. After a seek, or when a learned source is selected on a paused frame, every
camera runs. `?tokens=<n>` sets MoGe-2's patch tokens per image (default 400).

The optional features have live controls in the Display panel. The URL sets their initial values,
and the controls update those parameters. Changing a feature setting restarts processing on the
displayed sweep while paused or on the next sweep during playback. Layer controls redraw the scene.

- **Learned scheduling** switches between fixed groups and Adaptive. `?schedule=adaptive&k=2`
  starts in Adaptive with a two-camera budget. Use **Cameras per frame** or `k=1`, `2` or `3`
  (default 2). The model refreshes all seven at startup or after a gap and reuses the current
  decision on a repeat of the same frame.
- **Persistent occupancy** enables a persistent grid and velocity field. `?occupancy=recorded`
  carries it forward using recorded ego poses and `?occupancy=odometry` uses LiDAR odometry.
- **Scene flow** enables 3D scene flow. `?sceneFlow=recorded` or `?sceneFlow=odometry` chooses the
  poses for ego-motion compensation. Set **Scene flow view** or `sceneFlowView=fused` (default),
  `lidar` or `camera` to choose the result. Camera mode uses the depth source on display.
- **Online HD map** accumulates elevation, curbs and road paint from LiDAR. Start it with
  `?onlineMap=recorded` or `?onlineMap=odometry`. The panel shows the latest snapshot and its
  sweep number. It extracts on the first sweep after enabling or resetting, every 20 accumulated
  sweeps and at the last sweep. While paused, it extracts whenever the latest sweep is newer
  than the snapshot.

### Sharing a view

The URL always describes what is on screen, so it can be copied as is, or with **Copy link** in the
transport bar. Only choices that differ from the defaults appear:

- `source=` `camera`, `fused`, `learned` or `learned-lidar` (default `lidar`), and `overlay=`
  `none` or `flow` (default `depth`).
- One flag per scene layer: `cloud`, `occupancyMap`, `boxes`, `detections`, `lanes`, `drivable`,
  `referenceMap`, `route`, `trajectory`, `occupancyVelocity`, `occupancyForecast`,
  `onlineMapLines` and `onlineMapElevation`. A bare flag turns the layer on, `=0` turns it off.
  `labelColors` colours LiDAR by ground and object; `follow=0` parks the camera.
- `frame=` is the sweep, counted from 1 as in the transport. It updates while paused; Copy link
  takes the current frame during playback too.
- `camera=orbit,pitch,zoom`, in degrees and deck.gl zoom, then `,x,y,z` in log-local metres when
  the camera is not following the car.

A link that names a learned source falls back to LiDAR when the weights cannot be loaded.

## What is compared

The right-hand panel has one row per capability. Hover a number for its definition.

| Row | Toolkit operators | Argoverse reference |
| --- | --- | --- |
| Camera depth | `GPUImagePlaneSweepDepth`, `GPUPerceptionMetrics` | LiDAR sweep |
| Fused depth | `GPUDepthScaleConsistency`, `GPUPerceptionMetrics` | LiDAR returns held out of the fit |
| Learned depth (cameras only) | `GPUImageGeometryEstimate` (MoGe-2), `GPUDepthScaleConsistency`, `GPUPerceptionMetrics` | LiDAR sweep |
| Learned depth + LiDAR | Prompt Depth Anything (in `src/models/prompt-depth`), `GPUDepthScaleConsistency`, `GPUPerceptionMetrics` | LiDAR returns held out of the prompt |
| Free space | `GPUBirdsEyeViewFusion`, `GPUPerceptionMetrics` (masks) | HD map drivable area |
| Obstacles | `GPUBirdsEyeViewFusion` | 3D box annotations |
| Objects and tracks | `GPUPointCloudSMRF`, `GPUPointCloudHeight`, `GPUPointCloudRasterize`, `GPURasterConnectedComponents`, `GPUObjectBoxes3D`, `GPUObjectTracks3D`, `GPUPerceptionMetrics` (boxes) | 3D box annotations and track ids |
| Route | `GPUCostDistance`, `GPUCostDistancePath` | The path the car drove (ego poses) |
| Ego-motion | `GPUPointCloudVoxelDownsample`, `GPUPointCloudNeighborhoods`, `GPUPointCloudFeatures`, `GPUPointCloudICP` | Ego poses |
| Image motion | `GPURasterDenseDisplacement` | Flow of a static world, from LiDAR depth and ego poses |
| Inference schedule (`schedule=adaptive`, while a learned source is on display) | Signal reductions via `createWGSLKernelNode`, with `GPUImageGeometryEstimate` for MoGe-2 or the app's Prompt Depth Anything model | Motion stereo or the fit half of LiDAR for scheduling signals, held-out LiDAR in the MoGe-2 benchmark |
| Persistent occupancy and flow (`occupancy`) | `GPUVolumeOccupancyFusion`, `GPURasterReprojection`, `GPURasterDenseDisplacement` | 3D boxes and track velocities, future box footprints and HD map drivable area |
| 3D scene flow (`sceneFlow`) | `GPURasterDenseDisplacement`, `GPURasterSceneFlow`, `GPUPointCloudICP` | Rigid motion of annotated boxes and the recorded ego poses |
| Online HD map (`onlineMap`) | `GPUTerrainDerivatives`, `GPURasterRankFilter`, `GPURasterSkeleton`, `GPULineSimplification`, `GPUPerceptionMetrics` | Painted lane boundaries, crosswalks, drivable edges and vector-map vertex elevations |

Image flow runs while the camera strip shows flow or 3D scene flow is enabled. The Image motion
row is read while the flow overlay is on. The displayed source determines which map the route
uses and which learned model runs.

The scene also draws the point cloud of the selected source (`GPUDepthUnprojection` for the camera
and fused clouds), the occupancy map, annotated and detected boxes, the lane map and drivable
area, the planned and driven paths, and the odometry trail beside the recorded one. "Whole-log
LiDAR map" overlays Argoverse's LiDAR for the whole log from hosted spatiotemporal tiles.
"Colour LiDAR by ground and object" shows the segmentation behind the detections. With persistent
occupancy enabled, the ground texture shows accumulated free (teal) and occupied (amber) evidence,
with unknown cells transparent. "Occupancy velocity" shows cell velocity arrows and "Occupancy
forecast" shows 1 s and 2 s contours. LiDAR and fused scene-flow views colour LiDAR returns by
speed after the first sweep. Ground and object colours take precedence when selected. "Online map
markings and curbs" draws reconstructed paint in gold and curbs in cyan at their estimated
heights. "Online map elevation" colours the observed cells on a world-fixed ground quad.

## Measured results

Measured on the mirrored log (`02678d04`, Pittsburgh, 81 sweeps), on an Apple GPU in Chromium.
Unless a row says otherwise, the test suite asserts thresholds just below these numbers.

| Capability | Result |
| --- | --- |
| Camera depth | Per camera, 87% to 98% of pixels within a ratio of 1.25 of LiDAR (96% overall); relative error 0.04 to 0.15. Depth is found for 12% to 33% of pixels. Median depth ratio to LiDAR 0.99 to 1.00: no scale bias. Rear right is the weakest (fence bars and lens flare). |
| Fused depth | One scale per camera, 0.98 to 1.02: motion stereo has no bias left for it to remove, and it changes no camera by more than 0.1 point. Scored on LiDAR returns the fit did not use. |
| Learned depth (cameras only) | MoGe-2 scaled per camera to motion stereo: 79% of pixels within 1.25 of LiDAR at 73% to 83% coverage. With the local scale field and cross-camera votes: 81%, and where two cameras see the same point their depths differ by a median 2.9% (68% within 5%), against 12% with one scale per camera. |
| Learned depth + LiDAR | Prompt Depth Anything prompted with half of the LiDAR: 86% to 87% of held-out returns within 1.25 (MoGe-2 scaled to the same half: 84%), on 75% to 85% of pixels after the surface filter, which drops sky and canopy the LiDAR does not reach (13% to 2.6% of kept pixels above every return). |
| Fused map | Keeps 90% of the cells LiDAR marks occupied and decides 7% more cells than LiDAR alone. 83% of its occupied cells are LiDAR's; for cameras alone that share is 17%. |
| Obstacles | The LiDAR map marks 56 of 61 annotated objects occupied. Measured once over 9 frames while choosing the obstacle height band; the suite does not assert it. |
| Objects and tracks | Finds 443 of 535 annotated objects (83%), every car among them. Precision is weak: 20% near the road, because nothing classifies clusters and poles and trees are detected too. Mean box IoU 0.35. 18 identity switches. |
| Ego-motion | Mean step error 1.2 cm and 0.03°. Drift 0.43 m over 87 m (0.5%). |
| Image motion | Median error 0.3 px on the front camera, up to 18 px on the side cameras, where motion per frame exceeds what Lucas–Kanade flow can follow. |
| Route | On the frames checked by eye, the planned route stays within about half a metre of the driven path. This has no whole-log test. |
| Inference schedule (MoGe-2, recorded poses) | On frames 1–80, adaptive vs round-robin success on held-out LiDAR was 44.1% vs 41.4%, 48.5% vs 48.5% and 51.7% vs 50.6% at k = 1, 2 and 3, with 53.5% for all seven cameras. Calibrated on frames 1–39 of one log, the policy scored 44.4% vs 39.8%, 48.4% vs 48.1% and 50.9% vs 49.7% on the later frames 40–80 of the same log, scored on held-out LiDAR (oracle 53.0%), with a provisional standalone signal pass at 0.6–0.7 ms p50 across budgets. |
| Persistent occupancy (recorded / odometry, 81 sweeps) | Both pose sources marked 537 of 561 eligible objects occupied and observed 60.4% of the grid. Occupied road cells lay in annotated boxes at 95.4% / 95.0%, and the free, unknown and occupied road shares were 97.8%, 0.6%, 1.7% / 97.7%, 0.6%, 1.7%. |
| Occupancy velocity (recorded / odometry) | Both occupied 126 of 1,137 moving-footprint cell-sweeps, with moving-cell mean and median EPE of 1.61 and 0.69 m/s / 1.79 and 0.50 m/s. Over 58 box-sweeps from 3 tracks, moving-object median EPE was 0.66 / 0.44 m/s, static-box cell median EPE was 0.25 / 0.27 m/s and static false motion was 0.39% / 0.48%. |
| Occupancy forecast (recorded / odometry) | All-track recall and IoU were 7.9% and 7.1% / 6.5% and 5.7% at 1 s and 6.2% and 5.7% / 1.7% and 1.4% at 2 s (stationary baseline zero), with recall of 16.8% / 13.9% and 9.9% / 2.6% for tracks with current occupancy. For the same donor cells, estimated, stationary and annotated motion gave 18.1%, 0%, 23.3% / 15.1%, 0%, 23.3% recall at 1 s and 29.5%, 7.9%, 31.7% / 26.0%, 7.9%, 31.4% at 0.2 s. |
| 3D scene flow (recorded / odometry compensation, recorded depth poses for stereo camera and fused flow, no depth poses for LiDAR ICP and zero flow) | On frames 68–80, LiDAR dynamic EPE was 0.282 / 0.281 m per sweep with 60.6% / 60.6% dynamic accuracy, fused was 0.273 / 0.272 m with 63.4% / 63.3%, and zero flow was 0.466 m with 0% for both pose sources (3-way EPE 0.100 / 0.099 m for LiDAR, 0.106 / 0.106 m for fused and 0.158 m for zero flow). On static frames 23–28, static accuracy was 94.4% / 92.5% for LiDAR and 92.0% / 90.3% for fused (zero flow 100%), and camera-only with stereo depth reached 1.7% / 1.7% dynamic accuracy at 4.1% coverage on frames 68–80 and 0.6% / 0.6% static accuracy on frames 23–28. |
| Online HD map (recorded / LiDAR odometry) | Across four grid offsets, mean lane precision and recall at 0.5 m were 21.74% and 44.17% / 17.15% and 32.94%, with Chamfer of 3.233 / 3.572 m (capped 0.710 / 0.783 m). Mean median curb distance was 0.477 / 0.820 m and mean median absolute vertex elevation error was 0.0324 / 0.0445 m. Seven of eight reconstructions found no crossing cells, and one odometry run found eight false positives. |

## Speed

GPU time per stage, from `?profile`, during playback with the source on display:

| Stage | Cameras or LiDAR | Learned | Learned + LiDAR |
| --- | --- | --- | --- |
| Rectification, LiDAR depth, camera depth, LiDAR and camera maps | 91 ms | 91 ms | 93 ms |
| Learned depth, scale, map and cloud (one camera group) | – | 123 ms | 178 ms |
| LiDAR odometry | 20 ms | 20 ms | 23 ms |
| Objects and tracks | 20 ms | 20 ms | 20 ms |
| Depth fusion and fused map | 6 ms | 6 ms | 13 ms |
| Route, depth clouds, drivable area, obstacles | 8 ms | 8 ms | 8 ms |
| Reading results back | 10 ms | 13 ms | 11 ms |
| Frame | about 150 ms | about 280 ms | about 350 ms |

Image flow adds 33 ms a frame while its overlay is on. A learned source's first frame after a seek
runs every camera and takes 0.7 to 1 s. The integrated adaptive schedule, persistent occupancy
and 3D scene-flow paths have yet to be profiled. In the standalone online-map replay,
accumulation took 0.5–0.6 ms median per sweep and extraction took about 150–295 ms depending on
grid offset and pose source, before scoring.

## Tests

```sh
npm test               # node and headless WebGPU projects
npm run test:node      # geometry and trajectory maths
npm run test:headless  # GPU stages in headless Chromium
npm run test:bench     # whole-log calibrations (*.bench.browser.spec.ts), about a minute of GPU
npm run typecheck:test
```

Each GPU stage has a synthetic test against a CPU oracle, which needs no data. Camera depth,
fusion, odometry, flow, objects and the learned sources also have tests on the mirrored log, which
are skipped when the mirror or the model weights are absent. The inference-schedule,
dynamic-occupancy, scene-flow and online-map specs cover their synthetic and mirrored-log cases.
`demo-options.real.browser.spec.ts` exercises live controls through `Demo.setOptions`, including
source switches during odometry and scheduler readbacks, and an online-map extraction with a
queued seek and disable. `demo-layer-url.browser.spec.ts` covers the layer controls and URL persistence through a reload.
Node specs cover frame and options handoff
(`frame-work.node.spec.ts`), adaptive decision reuse (`learned-schedule.node.spec.ts`), comparison
formatting (`comparisons.node.spec.ts`) and scheduling and reference maths.

## Layout

| Path | Contents |
| --- | --- |
| `src/argoverse/` | Log reader (Arrow feather, images, poses, annotations), HD map, city frame, hosted tiles |
| `src/perception/` | The resident pipeline: rectification, LiDAR depth, camera depth, bird's-eye maps |
| `src/stages/` | One module per further capability, with GPU resources owned by each stage |
| `src/stages/online-map*.ts` | World-fixed LiDAR accumulation, terrain and feature extraction, and HD map comparisons |
| `src/stages/learned-schedule.ts` | Adaptive per-model decisions and camera history |
| `src/frame-work.ts` | Frame and options handoff and live resource ownership |
| `src/feature-options.ts` | URL parameters for opt-in features |
| `src/view-url.ts` | The shareable view: display choices, frame and camera in the URL |
| `test/` | Node and WebGPU specs |
| `src/models/prompt-depth/` | Prompt Depth Anything ViT-S in WGSL, its sparse prompt and surface filter |
| `src/view/` | Camera strip and occupancy texture (luma.gl), 3D scene (deck.gl) |
| `src/comparisons.ts` | The readouts in the comparison panel |
| `src/demo.ts` | The frame loop |
| `scripts/fetch-argoverse.mjs` | Mirrors a slice of a log from the dataset's public bucket |
| `scripts/convert-promptda.py` | Packs the Prompt Depth Anything checkpoint into verified shards |

## Not included

- Model weights other than MoGe-2 ViT-S and Prompt Depth Anything ViT-S (segmentation, RAFT
  optical flow, point tracking, larger depth models). Only small, permissively licensed checkpoints
  are used.
- `PerceptionScheduler` has no per-frame camera priority or exact count quota. The adaptive
  learned path selects its camera budget directly.
- Scene-flow velocity input to persistent occupancy. This needs a BEV reduction of point
  velocities and their uncertainty.
- Occupancy particle trails.
- The Argoverse ground-height raster. The online map is scored against vector-map vertex heights.
- Online-map prefix replay after a seek. Accumulation restarts at the seek sweep.
- Odometry-driven motion stereo. Camera depth still uses recorded poses in scene-flow odometry mode.
- `GPUDepthTSDFFusion`, rig calibration, place recognition and pose-graph operators.
