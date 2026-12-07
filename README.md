# Perception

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

`.npmrc` sets `install-links=true`, so npm copies the toolkit build into `node_modules` instead of
linking it. After rebuilding the toolkit, reinstall it to pick the build up
(`rm -rf node_modules/@luma-contributors && npm install`).

The data is CC BY-NC-SA 4.0 and is not in this repository. See [DATA.md](DATA.md).

Add `?profile` to the URL to list GPU time per stage in the left panel. Profiling waits for the
queue after every stage, so playback is slower while it is on.

The learned models cost tens of milliseconds per camera, so during playback they run on one group
of cameras per frame and carry the others forward by the car's motion since their last estimate.
`?groups=1` runs every camera every frame; `?groups=2`, `3` (the default) or `4` split the ring
into that many groups. After a seek, or when a learned source is selected on a paused frame, every
camera runs. `?tokens=<n>` sets MoGe-2's patch tokens per image (default 400).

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

Image motion is computed only while the camera strip shows flow, and a route is planned only over
the map of the source on display; the other rows are computed every frame.

The scene also draws the point cloud of the selected source (`GPUDepthUnprojection` for the camera
and fused clouds), the occupancy map, annotated and detected boxes, the lane map and drivable
area, the planned and driven paths, and the odometry trail beside the recorded one. "Whole-log
LiDAR map" overlays Argoverse's LiDAR for the whole log from hosted spatiotemporal tiles.
"Colour LiDAR by ground and object" shows the segmentation behind the detections.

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
runs every camera and takes 0.7 to 1 s.

## Tests

```sh
npm test               # node and headless WebGPU projects
npm run test:node      # geometry and trajectory maths
npm run test:headless  # GPU stages in headless Chromium
npm run typecheck:test
```

Each GPU stage has a synthetic test against a CPU oracle, which needs no data. Camera depth,
fusion, odometry, flow, objects and the learned sources also have tests on the mirrored log, which
are skipped when the mirror or the model weights are absent.

## Layout

| Path | Contents |
| --- | --- |
| `src/argoverse/` | Log reader (Arrow feather, images, poses, annotations), HD map, city frame, hosted tiles |
| `src/perception/` | The resident pipeline: rectification, LiDAR depth, camera depth, bird's-eye maps |
| `src/stages/` | One module per further capability, each with its own GPU resources |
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
- `PerceptionScheduler`. Stages run every sweep rather than at scheduled rates within a budget.
- `GPUDepthTSDFFusion`, rig calibration, place recognition and pose-graph operators.
