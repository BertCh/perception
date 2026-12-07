# Uncertainty-driven inference scheduling

The scheduler chooses exactly one, two or three of the seven ring cameras on each budgeted frame. Each camera keeps the original depth and pose of its last inference. At the next frame, DepthCarry previews all seven keys with the usual ego-motion warp and hole fill. The signal stage reduces the preview on the GPU and reads back six float32 values per camera, 168 bytes for the rig. The CPU ranks the cameras and queues only the selected estimates. After a preview, carry can publish the selected estimates into their own camera rows and retain the already warped rows for the other cameras.

`LearnedDepthStage` and `PromptDepthStage` accept `cameraScheduling: 'dynamic'`. Their `previewCarry()` and `runCameras(cameras, {reusePreview: true})` methods use an indexed membership column, with one flag per camera. The flag buffer lets the same compiled graph handle every subset. `runCameras(cameras)` also works without a preview. The existing group option and fixed-group path remain the default. The largest dynamic DepthCarry kernel uses eight storage bindings. PromptDA's publish kernel also fits within eight, including the current surface support, scale correction and membership. Its preview comes from the geometric warp before the current prompt correction.

## Signals and priority

| Signal | Definition | Original weights | Signals-heavy weights |
| --- | --- | ---: | ---: |
| Age | Current frame index minus the camera's last inferred frame, divided by the force threshold and capped at 1. | 0.35 | 0.15 |
| Holes | Positive loss of valid pixel count from the key to the carried raster, divided by the key valid count. An empty key contributes zero. | 0.25 | 0.10 |
| Near holes | Positive loss in valid-depth weight. Each valid pixel contributes `min(1, 10 m / axial depth)`. An empty key contributes zero. | 0.15 | 0.10 |
| Image change | Mean absolute luminance difference on the working grid against the image saved at the last inference. | 0.10 | 0.10 |
| Disagreement | Among paired valid pixels, fraction of log depth ratios farther than `log(1.25)` from the camera's current median. Zero pairs contribute zero. | 0.15 | 0.30 |
| Evidence holes | Fraction of working pixels where current evidence has valid depth and the carried raster has a hole. Counts these holes at their own pixels. | 0.00 | 0.25 |

Disagreement uses a 256-bin histogram spanning the camera's current log ratios. A common multiplicative scale shifts all log ratios together and cancels in exact arithmetic. Histogram quantisation affects ratios near the threshold. Evidence coverage reports the paired fraction of working pixels for interpreting disagreement and has zero score weight. The real-data policy uses motion stereo as evidence. A LiDAR-prompted deployment can pass the fit half as evidence. Near-depth weight measures proximity and annotations are reserved for scoring.

The production rule uses the original weights and `INFERENCE_DEADLINE_MULTIPLIER = 1.5`. The force threshold is `ceil(1.5 * ceil(7 / k))` frames, giving thresholds of 11, 6 and 5 for k = 1, 2 and 3. Cameras at or above the threshold rank first, in descending age. The others rank by descending weighted score. Equal ranks favour the lower camera index. Once a camera reaches the threshold, at most six cameras can precede it. Refreshed cameras return to age zero, so the maximum pre-inference age is the threshold plus `ceil(7 / k) - 1`. The production bounds are 17, 9 and 7 frames. Start-up, seeks and playback gaps refresh all cameras.

## Whole-log evaluation

`test/inference-schedule.real.browser.spec.ts` uses the 81-sweep mirror and local MoGe-2 weights. Each frame runs the resident pipeline once and estimates each of the seven camera images once at 400 tokens. Configurations share those estimates, keep independent carry keys and accept only the estimates they select. Frame 0 is a shared seven-camera warm start. Each policy spends `7 + 80k` inferences over the simulated playback and scores frames 1–80. Exact-k round-robin takes k consecutive entries from `[0, 6, 1, 2, 5, 4, 3]` each step. The age-only baseline selects oldest first and breaks ties by ascending camera index. These different orders lead to different selections even with the same age bounds. The oracle refreshes all seven.

LiDAR rows use the same pre-projection hash split as the PromptDA real test. The pipeline receives only the fit half. The held-out half is projected independently using each camera's capture-time extrinsics and rectified working intrinsics. The nearest return wins each pixel. The scan-gap rule discards returns with a neighbour closer than half their depth within two pixels, using neighbours from the held-out half. The primary results use metric depth at the model's original scale. For the offline diagnostic, the test gets one shared scoring scale per camera and frame from the median ratio of fit LiDAR depth to fresh all-camera oracle depth. It applies the scale after carry and uses scale 1 for an empty fit. The diagnostic requires fresh estimates from all cameras.

For each set, coverage is matched pixels divided by held-out pixels. Matched delta (δ < 1.25) and AbsRel use the matched count. Success is the number of held-out pixels with a valid estimate within the delta threshold divided by the full held-out count. It equals coverage × matched delta. The paired delta and AbsRel comparison restricts both adaptive and same-k round-robin to the intersection of their valid estimates and reports common coverage against the same held-out set.

The sets are all held-out returns, moving-object returns and **3-frame warp holes or depth changes > 25%**. A moving return lies inside an annotated box whose centre travels faster than 0.5 m/s in the city frame between adjacent sweeps of the same track. The previous sweep is preferred, with the next sweep used when the track was absent. The warp-change set requires valid fresh oracle depth and either a hole in the oracle key warped from three frames earlier or a depth difference greater than 25% of fresh depth. It starts on frame 3. It can include occluding foreground, revealed background, or changes in model scale or prediction.

### Calibration and held-out protocol

The grid tests the original weights at 1×, 1.5×, 2× and 3× deadlines, and signals-heavy weights at 2×, at each of k = 1, 2 and 3. This uses 15 adaptive carry states, six baseline states, three scoring history states and one model carry state. The signals-heavy crosses at 1×, 1.5× and 3× were omitted to keep the main run at 25 carry states.

The rule is chosen only by unscaled success on frames 1–39, with equal weight across budgets and across the all and warp-change sets. Exact ties use ascending policy name. The two baselines are reported against the same objective. Round 2 selected `original-1.5x` on this objective. The test prints the calibration winner and full tables before asserting that it matches the production constants. Round 1 results on frames 40–80 had already been seen when the candidate grid was revised, so those frames provide a temporal evaluation split on this log. Independent confirmation requires a separate log.

Forced frames count frames that spent at least one slot on a deadline. Forced slots count those camera selections out of `80k`. The run also counts unordered selected sets that differ from the independently played age-only baseline and from oldest-first rankings computed on the policy's own ages. The second count isolates the choice at the same history.

### Timing and regression checks

The benchmark times the **scheduled depth stage** on one rotating path per frame among round-robin, the production-rule candidate and the oracle. It begins at a drained queue and ends when that policy's estimates and output are complete. Adaptive timing includes preview, signal kernels and readback, CPU selection, inference, output publication and signal-key capture. The remaining cameras are estimated after the timed section. Standalone signal samples use a rotating candidate after its preview finishes, with timings reported for the reduction and readback. Both diagnostics report whole-run sample counts, p50 and p95. They are host and GPU wall times on different frames across configurations, excluding sensor upload, the resident pipeline, offline scoring and presentation. Maximum age is the whole-run pre-inference maximum.

The test prints `INFERENCE_SCHEDULE_RESULTS <json>` and Markdown tables for calibration, whole and held-out quality, held-out paired quality and scheduling. The JSON includes all three windows, matched and held-out counts, and offline scaled diagnostics. Run with `--silent=false` to see the output. Regression checks cover exact spending, age bounds, sample counts and WebGPU errors. Round 2 supplies per-window quality bounds, with 1.5 percentage points of slack on delta, coverage and success and 4% relative slack on AbsRel. For the production policy on all and warp-change pixels, the bounds use its measured rows. The other checks use the worst measurement per budget, window and set across the compared policies. The held-out production success check requires at least round-robin's success on all and warp-change pixels at each budget. A repeat of the first four scheduled GPU frames at k = 2 compares choices and rasters to the first pass. Short independent playback tests compare the fixed-group, dynamic and preview-reuse paths for MoGe-2 and for PromptDA with fit-only prompts and surface filtering.

## Results

Round 2 supersedes the Round 1 quality and scheduling results.

### Calibration, frames 1–39

| Policy | Mean unscaled success % |
| --- | ---: |
| Adaptive (original-1.5x) | 39.5191 |
| signals-heavy-2x | 39.4150 |
| original-1x | 39.1124 |
| original-2x | 38.8339 |
| original-3x | 38.5845 |
| Round-robin | 38.4600 |
| Age-only | 38.7791 |

The original weights with the 1.5× deadline scored 39.5191% and became the production rule. It led the next candidate by 0.1041 percentage points on the calibration objective.

### Production policy and baselines

Quality cells show unscaled δ% / AbsRel / coverage% / success%. Each oracle row is the shared seven-camera reference for the three budgets.

#### Frames 1–80

| Policy | k | All | Moving | 3-frame warp holes or depth changes > 25% |
| --- | ---: | --- | --- | --- |
| Round-robin | 1 | 51.3 / 0.373 / 80.8 / 41.4 | 38.7 / 0.608 / 97.9 / 37.9 | 38.7 / 0.647 / 57.9 / 22.4 |
| Age-only | 1 | 53.6 / 0.361 / 80.7 / 43.2 | 40.8 / 0.607 / 97.3 / 39.7 | 38.4 / 0.661 / 57.8 / 22.2 |
| Adaptive (original-1.5x) | 1 | 54.1 / 0.353 / 81.6 / 44.1 | 39.2 / 0.623 / 98.2 / 38.5 | 40.7 / 0.633 / 60.1 / 24.5 |
| Round-robin | 2 | 53.9 / 0.319 / 90.0 / 48.5 | 42.1 / 0.550 / 99.3 / 41.8 | 44.3 / 0.489 / 75.5 / 33.4 |
| Age-only | 2 | 54.3 / 0.323 / 89.4 / 48.5 | 42.5 / 0.516 / 99.3 / 42.2 | 44.5 / 0.504 / 73.5 / 32.7 |
| Adaptive (original-1.5x) | 2 | 53.6 / 0.324 / 90.6 / 48.5 | 46.7 / 0.544 / 99.2 / 46.3 | 44.5 / 0.491 / 76.9 / 34.2 |
| Round-robin | 3 | 54.1 / 0.306 / 93.5 / 50.6 | 41.3 / 0.492 / 99.1 / 40.9 | 46.8 / 0.416 / 86.3 / 40.4 |
| Age-only | 3 | 54.0 / 0.313 / 92.9 / 50.2 | 45.8 / 0.473 / 99.8 / 45.6 | 47.1 / 0.436 / 84.5 / 39.8 |
| Adaptive (original-1.5x) | 3 | 54.9 / 0.300 / 94.2 / 51.7 | 40.5 / 0.536 / 98.9 / 40.1 | 48.4 / 0.397 / 88.4 / 42.8 |
| All-camera oracle | 7 | 54.4 / 0.284 / 98.4 / 53.5 | 47.5 / 0.411 / 100.0 / 47.5 | 49.2 / 0.338 / 100.0 / 49.2 |

#### Frames 40–80 (held out)

| Policy | k | All | Moving | 3-frame warp holes or depth changes > 25% |
| --- | ---: | --- | --- | --- |
| Round-robin | 1 | 49.6 / 0.399 / 80.3 / 39.8 | 25.3 / 0.805 / 97.0 / 24.6 | 40.3 / 0.645 / 61.2 / 24.6 |
| Age-only | 1 | 51.2 / 0.388 / 80.9 / 41.4 | 26.5 / 0.816 / 96.2 / 25.4 | 38.0 / 0.656 / 62.0 / 23.5 |
| Adaptive (original-1.5x) | 1 | 54.6 / 0.363 / 81.3 / 44.4 | 24.4 / 0.844 / 97.6 / 23.8 | 42.5 / 0.596 / 63.3 / 26.9 |
| Round-robin | 2 | 53.6 / 0.329 / 89.7 / 48.1 | 29.4 / 0.726 / 99.1 / 29.2 | 46.8 / 0.472 / 77.4 / 36.2 |
| Age-only | 2 | 52.2 / 0.340 / 89.2 / 46.6 | 32.1 / 0.670 / 99.0 / 31.8 | 44.4 / 0.492 / 76.2 / 33.8 |
| Adaptive (original-1.5x) | 2 | 53.7 / 0.329 / 90.2 / 48.4 | 37.5 / 0.714 / 99.0 / 37.1 | 47.4 / 0.459 / 78.6 / 37.2 |
| Round-robin | 3 | 53.4 / 0.318 / 93.1 / 49.7 | 30.6 / 0.635 / 98.7 / 30.2 | 49.1 / 0.412 / 87.1 / 42.8 |
| Age-only | 3 | 54.3 / 0.318 / 92.7 / 50.3 | 37.3 / 0.606 / 99.6 / 37.2 | 50.7 / 0.411 / 86.1 / 43.6 |
| Adaptive (original-1.5x) | 3 | 54.3 / 0.312 / 93.9 / 50.9 | 28.4 / 0.704 / 98.5 / 27.9 | 50.6 / 0.392 / 89.1 / 45.1 |
| All-camera oracle | 7 | 54.2 / 0.300 / 97.9 / 53.0 | 39.8 / 0.514 / 100.0 / 39.8 | 51.6 / 0.354 / 100.0 / 51.6 |

### Ablations

#### Frames 1–80

| Policy | k | All | Moving | 3-frame warp holes or depth changes > 25% |
| --- | ---: | --- | --- | --- |
| original-1x | 1 | 53.1 / 0.349 / 80.9 / 42.9 | 45.6 / 0.481 / 96.3 / 43.9 | 39.4 / 0.606 / 58.1 / 22.9 |
| original-2x | 1 | 53.3 / 0.350 / 81.2 / 43.3 | 41.8 / 0.598 / 95.7 / 40.0 | 39.9 / 0.614 / 59.9 / 23.9 |
| original-3x | 1 | 52.0 / 0.356 / 81.2 / 42.2 | 43.0 / 0.605 / 95.9 / 41.2 | 38.5 / 0.614 / 60.3 / 23.2 |
| signals-heavy-2x | 1 | 53.0 / 0.353 / 81.1 / 43.0 | 41.8 / 0.592 / 95.7 / 40.0 | 40.7 / 0.587 / 60.8 / 24.7 |
| original-1x | 2 | 53.5 / 0.319 / 90.5 / 48.4 | 39.2 / 0.552 / 98.5 / 38.6 | 43.8 / 0.475 / 76.5 / 33.5 |
| original-2x | 2 | 53.1 / 0.323 / 90.6 / 48.1 | 40.4 / 0.549 / 98.4 / 39.7 | 44.0 / 0.482 / 77.4 / 34.1 |
| original-3x | 2 | 52.8 / 0.321 / 90.5 / 47.8 | 41.0 / 0.549 / 99.1 / 40.6 | 43.7 / 0.465 / 77.6 / 33.9 |
| signals-heavy-2x | 2 | 54.0 / 0.317 / 90.5 / 48.8 | 41.8 / 0.534 / 98.9 / 41.3 | 43.9 / 0.473 / 77.1 / 33.9 |
| original-1x | 3 | 53.7 / 0.314 / 94.2 / 50.6 | 42.0 / 0.528 / 99.4 / 41.8 | 46.3 / 0.430 / 88.3 / 40.9 |
| original-2x | 3 | 54.8 / 0.300 / 94.3 / 51.7 | 42.2 / 0.509 / 98.8 / 41.7 | 48.4 / 0.394 / 88.4 / 42.8 |
| original-3x | 3 | 52.6 / 0.318 / 94.1 / 49.5 | 41.8 / 0.518 / 99.3 / 41.5 | 45.6 / 0.436 / 87.7 / 40.0 |
| signals-heavy-2x | 3 | 54.0 / 0.296 / 94.1 / 50.8 | 47.2 / 0.476 / 99.2 / 46.9 | 47.4 / 0.385 / 87.5 / 41.4 |

#### Frames 40–80 (held out)

| Policy | k | All | Moving | 3-frame warp holes or depth changes > 25% |
| --- | ---: | --- | --- | --- |
| original-1x | 1 | 52.4 / 0.367 / 80.1 / 42.0 | 36.3 / 0.629 / 94.7 / 34.3 | 41.7 / 0.582 / 60.8 / 25.4 |
| original-2x | 1 | 54.5 / 0.339 / 80.6 / 43.9 | 27.1 / 0.819 / 93.7 / 25.4 | 44.3 / 0.532 / 62.5 / 27.7 |
| original-3x | 1 | 51.8 / 0.356 / 80.4 / 41.6 | 28.9 / 0.827 / 94.2 / 27.3 | 41.1 / 0.554 / 62.8 / 25.8 |
| signals-heavy-2x | 1 | 54.1 / 0.350 / 80.3 / 43.4 | 27.0 / 0.801 / 93.8 / 25.4 | 44.8 / 0.540 / 62.8 / 28.1 |
| original-1x | 2 | 52.3 / 0.328 / 90.1 / 47.1 | 26.6 / 0.726 / 97.9 / 26.0 | 45.4 / 0.451 / 78.2 / 35.5 |
| original-2x | 2 | 53.3 / 0.330 / 90.2 / 48.1 | 28.1 / 0.723 / 97.7 / 27.5 | 47.0 / 0.463 / 78.9 / 37.1 |
| original-3x | 2 | 52.6 / 0.333 / 89.9 / 47.3 | 30.5 / 0.719 / 98.7 / 30.1 | 45.5 / 0.464 / 78.6 / 35.8 |
| signals-heavy-2x | 2 | 52.1 / 0.324 / 90.1 / 46.9 | 31.0 / 0.697 / 98.5 / 30.5 | 45.8 / 0.442 / 78.7 / 36.1 |
| original-1x | 3 | 52.6 / 0.331 / 93.7 / 49.3 | 30.2 / 0.693 / 99.1 / 30.0 | 48.2 / 0.428 / 89.1 / 43.0 |
| original-2x | 3 | 54.2 / 0.311 / 93.9 / 50.8 | 30.8 / 0.664 / 98.3 / 30.3 | 50.7 / 0.387 / 89.2 / 45.2 |
| original-3x | 3 | 51.7 / 0.335 / 93.6 / 48.4 | 32.1 / 0.672 / 99.0 / 31.7 | 47.2 / 0.438 / 88.3 / 41.7 |
| signals-heavy-2x | 3 | 53.1 / 0.306 / 93.6 / 49.7 | 39.1 / 0.611 / 98.9 / 38.7 | 49.0 / 0.382 / 88.2 / 43.2 |

### Paired quality, frames 40–80

Cells show adaptive δ% / AbsRel vs round-robin δ% / AbsRel, followed by common coverage.

| Policy | k | All | Moving | 3-frame warp holes or depth changes > 25% |
| --- | ---: | --- | --- | --- |
| original-1x | 1 | 52.0 / 0.366 vs 49.6 / 0.397 · 70.8% | 36.0 / 0.632 vs 25.9 / 0.799 · 93.6% | 37.8 / 0.631 vs 38.3 / 0.694 · 45.4% |
| Adaptive (original-1.5x) | 1 | 54.7 / 0.361 vs 49.5 / 0.398 · 71.6% | 23.1 / 0.860 vs 24.9 / 0.811 · 94.9% | 40.1 / 0.646 vs 38.5 / 0.692 · 47.0% |
| original-2x | 1 | 54.2 / 0.340 vs 49.8 / 0.391 · 71.4% | 26.5 / 0.826 vs 25.7 / 0.805 · 92.3% | 40.9 / 0.585 vs 39.0 / 0.674 · 46.6% |
| original-3x | 1 | 51.6 / 0.354 vs 49.3 / 0.398 · 71.8% | 28.9 / 0.831 vs 25.0 / 0.812 · 93.3% | 38.0 / 0.590 vs 38.3 / 0.685 · 47.7% |
| signals-heavy-2x | 1 | 53.9 / 0.354 vs 49.2 / 0.395 · 70.5% | 26.6 / 0.807 vs 25.7 / 0.807 · 92.5% | 41.7 / 0.603 vs 38.0 / 0.678 · 45.9% |
| original-1x | 2 | 52.2 / 0.328 vs 53.5 / 0.327 · 85.6% | 26.6 / 0.726 vs 28.9 / 0.732 · 97.5% | 44.0 / 0.473 vs 45.3 / 0.489 · 67.1% |
| Adaptive (original-1.5x) | 2 | 53.7 / 0.328 vs 53.8 / 0.325 · 85.3% | 37.7 / 0.713 vs 29.4 / 0.726 · 98.5% | 46.4 / 0.480 vs 46.0 / 0.482 · 66.6% |
| original-2x | 2 | 53.4 / 0.327 vs 53.6 / 0.327 · 86.1% | 28.1 / 0.724 vs 28.8 / 0.733 · 97.2% | 46.1 / 0.474 vs 46.0 / 0.483 · 69.0% |
| original-3x | 2 | 52.6 / 0.332 vs 53.7 / 0.329 · 85.4% | 30.5 / 0.719 vs 29.5 / 0.726 · 98.4% | 44.1 / 0.483 vs 46.1 / 0.491 · 67.5% |
| signals-heavy-2x | 2 | 52.3 / 0.321 vs 53.7 / 0.324 · 85.3% | 31.1 / 0.696 vs 29.6 / 0.725 · 98.2% | 45.3 / 0.452 vs 45.7 / 0.481 · 67.1% |
| original-1x | 3 | 52.5 / 0.332 vs 53.3 / 0.319 · 90.5% | 30.1 / 0.696 vs 30.6 / 0.635 · 98.5% | 47.5 / 0.440 vs 48.5 / 0.422 · 81.5% |
| Adaptive (original-1.5x) | 3 | 54.1 / 0.313 vs 53.4 / 0.318 · 90.5% | 28.3 / 0.706 vs 30.8 / 0.628 · 97.8% | 49.9 / 0.403 vs 48.9 / 0.419 · 81.5% |
| original-2x | 3 | 54.1 / 0.312 vs 53.5 / 0.317 · 90.7% | 30.6 / 0.666 vs 30.9 / 0.629 · 97.6% | 50.2 / 0.397 vs 49.0 / 0.417 · 81.8% |
| original-3x | 3 | 51.6 / 0.336 vs 53.4 / 0.318 · 89.9% | 31.9 / 0.674 vs 30.6 / 0.636 · 98.4% | 46.5 / 0.451 vs 48.7 / 0.421 · 79.9% |
| signals-heavy-2x | 3 | 53.1 / 0.306 vs 53.4 / 0.316 · 90.4% | 38.8 / 0.614 vs 30.8 / 0.634 · 98.1% | 48.5 / 0.389 vs 48.7 / 0.415 · 81.0% |

### Whole-run scheduling and provisional latency

Latency cells show sample count / p50 ms / p95 ms from the Round 3 run with the frozen `original-1.5x` rule. The standalone signal pass for the production rule took 0.6–0.7 ms at p50. These timings are provisional because other tracks shared the GPU and the rotating timing paths sampled different frames. Compare times only within each run.

| Policy | k | Max age | Forced frames | Forced slots | Differs from age-only (frames) | Differs at same ages (frames) | Scheduled depth stage | Signal pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Round-robin | 1 | 7 | 0 | 0 | 68 | 3 | 11 / 59.9 / 60.5 | — |
| Age-only | 1 | 7 | 0 | 0 | 0 | 0 | — | — |
| original-1x | 1 | 8 | 74 | 74 | 58 | 6 | — | 6 / 0.8 / 1.0 |
| Adaptive (original-1.5x) | 1 | 10 | 0 | 0 | 59 | 36 | 11 / 60.2 / 60.8 | 5 / 0.7 / 0.7 |
| original-2x | 1 | 10 | 0 | 0 | 64 | 37 | — | 6 / 0.6 / 0.9 |
| original-3x | 1 | 10 | 0 | 0 | 68 | 41 | — | 6 / 0.6 / 0.7 |
| signals-heavy-2x | 1 | 11 | 0 | 0 | 72 | 44 | — | 6 / 0.6 / 0.7 |
| Round-robin | 2 | 4 | 0 | 0 | 75 | 46 | 11 / 116.6 / 117.2 | — |
| Age-only | 2 | 4 | 0 | 0 | 0 | 0 | — | — |
| original-1x | 2 | 4 | 77 | 79 | 80 | 75 | — | 5 / 0.6 / 0.6 |
| Adaptive (original-1.5x) | 2 | 5 | 0 | 0 | 78 | 80 | 11 / 117.1 / 118.3 | 4 / 0.6 / 0.7 |
| original-2x | 2 | 6 | 0 | 0 | 79 | 73 | — | 5 / 0.6 / 0.6 |
| original-3x | 2 | 6 | 0 | 0 | 78 | 72 | — | 5 / 0.6 / 0.6 |
| signals-heavy-2x | 2 | 6 | 0 | 0 | 75 | 63 | — | 5 / 0.6 / 0.7 |
| Round-robin | 3 | 3 | 0 | 0 | 78 | 58 | 12 / 173.7 / 174.7 | — |
| Age-only | 3 | 3 | 0 | 0 | 0 | 0 | — | — |
| original-1x | 3 | 3 | 78 | 78 | 80 | 80 | — | 5 / 0.6 / 0.7 |
| Adaptive (original-1.5x) | 3 | 4 | 0 | 0 | 80 | 80 | 12 / 174.4 / 175.4 | 4 / 0.6 / 0.7 |
| original-2x | 3 | 4 | 0 | 0 | 80 | 80 | — | 5 / 0.6 / 0.6 |
| original-3x | 3 | 4 | 0 | 0 | 76 | 80 | — | 5 / 0.6 / 0.7 |
| signals-heavy-2x | 3 | 5 | 0 | 0 | 79 | 80 | — | 5 / 0.6 / 0.7 |
| All-camera oracle | 7 | 1 | 0 | 0 | 0 | 0 | 12 / 401.4 / 403.4 | — |

### Interpretation

At k = 1, held-out all-pixel success rose from 39.8% with round-robin to 44.4% with adaptive scheduling. Warp-change success rose from 24.6% to 26.9%. At k = 2 the gains were 0.3 and 1.1 percentage points, respectively. At k = 3 they were 1.3 and 2.3 points. On common pixels, production delta and AbsRel both improved on the warp-change set at every budget. All-pixel paired quality was nearly tied at k = 2.

The table measures how much of the round-robin-to-oracle success gap adaptive selection closes at the same budget. The seven-camera oracle reached 53.0% on all held-out pixels and 51.6% on warp-change pixels.

| k | All gap closed | All gap remaining (pp) | Warp-change gap closed | Warp-change gap remaining (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 34% | 8.7 | 8% | 24.7 |
| 2 | 7% | 4.6 | 7% | 14.4 |
| 3 | 37% | 2.1 | 26% | 6.5 |

The moving-object set is inconclusive. It contains 4,603 labelled pixels across frames 1–80, with 1,483 in calibration and 3,120 in frames 40–80. The production policy matched 3,045, 3,088 and 3,072 of the 3,120 at k = 1, 2 and 3, respectively. Success swings by about 10 percentage points between some neighbouring variants. The benchmark reports the moving results and uses a regression envelope across policies without requiring any direction of change.

The production rule never spent a forced slot in this run. Its maximum ages were 10, 5 and 4 frames, each a frame below its force threshold. Its selected set differed from oldest-first on 36, 80 and 80 frames, respectively, when both policies used the same ages.

## Demo integration

1. In `src/demo.ts`, parse `search.get('schedule') === 'adaptive'` next to the existing `groups` lookup. The adaptive flag accepts `?k=` values of 1, 2 or 3, with a default of 2 when the parameter is missing or invalid. For example, `?schedule=adaptive&k=2` enables a constant two-camera budget. Pass `cameraScheduling: 'dynamic'` to the MoGe-2 and PromptDA constructors and omit `cameraGroups` in that branch. The default mode passes `cameraGroups: groups` and rotates `learnedGroup` / `promptGroup`.
2. In `buildLearned`, add one `InferenceSignalStage` and one array of last-inference frame indices per model. Set `luminance: columns.luminance`. For MoGe pass `carried: depth` and evidence `{depth: columns.cameraDepth, validity: columns.cameraDepthValidity}`. For Prompt pass `carried: prompt.schedulePreview!`, `keySource: prompt` and evidence `{depth: columns.lidarDepth, validity: this.fusion.fitValidity}`. Reuse the same MoGe schedule state for both learned variants when Prompt weights are absent.
3. Capture the requested source and its resolved model and scheduler at the start of `step`, before any await. Pass them to the asynchronous `runLearnedStages`. Use the captured source throughout the step for scale, map and cloud work, route planning, result reads, presentation and `describe`. Take the same snapshot in the paused `runLearned()` path. While busy, `setOptions` should retain the latest requested source. After publication and release of the busy flag, service any pending source change on the displayed frame through the learned activation or `showSource` path, then resume queued playback. Use the same handoff after a paused activation so a second switch during that work is also serviced.

   Handle a duplicate request for the displayed frame before the restart branch clears history. For a display-only repeat or source toggle, reuse an already-computed `(model, frame)` output and decision first, including when both learned sources share MoGe. Run any source-specific work still needed for presentation. A full refresh is reserved for a real discontinuity (initial frame, seek to a different frame, playback gap or gap in the model's history) or activation of a model without a result for the displayed frame. Call `model.runAll()` and `scheduler.signal.capture(allCameras)`, fill the last-inference indices with `frameIndex`, and record the reason for the refresh.

   After pipeline and fusion submission in `step`, advance the captured model before running its scale and cloud stages. On consecutive model frames that need a new decision, the body is:

   ```ts
   model.previewCarry();
   const signals = await scheduler.signal.measure();
   if (this.destroyed) return;
   const ages = scheduler.lastInference.map(last => frameIndex - last);
   const decision = selectInferenceCameras(signals, ages, scheduler.k);
   model.runCameras(decision.cameras, {reusePreview: true});
   scheduler.signal.capture(decision.cameras);
   for (const camera of decision.cameras) scheduler.lastInference[camera] = frameIndex;
   scheduler.decision = {frameIndex, ...decision};
   ```

   The selector defaults to `INFERENCE_RULE`, which uses `INFERENCE_DEADLINE_MULTIPLIER = 1.5`. Use `inferenceForceAge(rig.length, k)` for the corresponding threshold in the readout. In `step`, change `submit` to accept `() => void | Promise<void>` and await its work before its optional profiling fence. Check `this.destroyed` after the readback and before later submissions. In the paused `runLearned()` path, await `runLearnedStages` before route planning and reading results, preserving the four scale passes when needed. Clear the per-model decision/index state alongside the existing model resets in `step`, and destroy the signal stages in `destroy()`.
4. In `src/comparisons.ts`, add `getInferenceScheduleComparison(readout, rigLabels): Comparison`. Use id `inference-schedule` and title `Inference schedule`. The first metric should show the actual budget and the selected camera labels, or `7 / 7 · full refresh` after a reset. Add one metric per camera. Use `Ran · deadline` for a selected forced camera, `Ran · priority` for an ordinary selection, `Ran · refresh` after the all-camera path, and `Carried` otherwise. Put age, score and the weighted contributions in each metric's hint, with evidence coverage next to disagreement. Include the evidence-hole contribution when present. Pass the active model's decision into this row from `describe` only if the frame stamp matches `this.current?.frameIndex`. Append it to the existing comparisons array in adaptive mode. The existing comparison panel renders the row and its per-camera reasons through `Comparison.metrics`.
5. In the later integration test, defer the signal readback on a consecutive MoGe step and switch to PromptDA while the readback is pending. Resolve the readback and verify that the step publishes its MoGe map, route, source readouts and schedule for that frame. Then verify that the pending switch activates PromptDA on the same frame and publishes its results after PromptDA has advanced. Also check that a duplicate frame request or a same-model source toggle reuses the existing decision without resetting history or spending an inference slot.

## Toolkit gap and open issues

`PerceptionScheduler` ranks due stages by critical, requested and periodic classes, then by oldest last submitted frame. Equal stage costs and a fixed estimated GPU-time budget can approximate the oldest-first baseline. Requests provide a class and persist until serviced. They provide no per-stage score or ordered admission within the class. Marking only the chosen k stages as on-demand requests would put the real policy in the caller and duplicate admission. Queue-busy handling, period gates, observed costs and dependencies can also change the admitted count. The useful toolkit addition would be caller-supplied per-frame priorities, an explicit count quota for homogeneous stages, and a way to expose admission reasons to the panel.

PromptDA uses the same dynamic carry interface. The quality and timing comparison here covers MoGe-2. The global staleness signals can miss losses when newly valid pixels compensate for lost ones. The local evidence-hole signal can detect those losses where motion stereo provides depth. The 256-bin histogram coarsens as the ratio range grows. The test uses one Pittsburgh log and one core-limit WebGPU implementation per run.
