// MoGe-2 and PromptDA playback on the Argoverse 2 mirror: the fixed camera groups and both dynamic
// scheduling paths must produce identical rasters. The whole-log schedule calibration lives in
// inference-schedule.bench.browser.spec.ts (`npm run test:bench`).
import {expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import type {ArgoverseLog} from '../src/argoverse/log';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {makeRig, WORK_PIXELS} from '../src/perception/rig';
import {LearnedDepthStage, loadMoGeWeights} from '../src/stages/learned-depth';
import {loadPromptDepthWeights, PromptDepthStage} from '../src/stages/prompt-depth';
import {expectSameRaster, splitSweep, TOKEN_BUDGET} from './inference-schedule.support';
import {PLAYBACK_GROUPS, readDepth, type DepthReadout} from './support/depth-readout';
import {closeFrame, collectGPUErrors, createTestDevice, loadFrame, openMirroredLog} from './support/gpu';

const log = await openMirroredLog();
const [weights, promptWeights] = log ? await Promise.all([loadMoGeWeights(), loadPromptDepthWeights()]) : [null, null];

type PlaybackStage = LearnedDepthStage | PromptDepthStage;
type PlaybackMode = 'fixed' | 'dynamic' | 'reusePreview';

async function checkPlayback(
  dataset: ArgoverseLog,
  build: (device: WebGPUDevice, pipeline: PerceptionPipeline, mode: PlaybackMode) => PlaybackStage
): Promise<void> {
  const device = await createTestDevice();
  const rig = makeRig(dataset);
  let pipeline: PerceptionPipeline | undefined;
  try {
    const errors = await collectGPUErrors(device, async () => {
      const resident = pipeline = new PerceptionPipeline(device, rig);
      const expected: DepthReadout[] = [];
      for (const mode of ['fixed', 'dynamic', 'reusePreview'] as const) {
        resident.reset();
        const stage = build(device, resident, mode);
        try {
          // One all-camera warm start and two distinct subsets on consecutive moving poses.
          for (let offset = 0; offset < 3; offset++) {
            const frame = await loadFrame(dataset, rig, 6 + offset);
            try {
              resident.upload({...frame, sweep: splitSweep(frame.sweep).fit});
              resident.run();
              if (offset === 0) {
                stage.runAll();
              } else if (mode === 'fixed') {
                stage.run(offset - 1);
              } else if (mode === 'reusePreview') {
                stage.previewCarry();
                stage.runCameras(PLAYBACK_GROUPS[offset - 1], {reusePreview: true});
              } else {
                stage.runCameras(PLAYBACK_GROUPS[offset - 1]);
              }
              const actual = await readDepth(stage);
              const label = `${mode} frame ${6 + offset}`;
              if (mode === 'fixed') {
                for (const {index} of rig) {
                  const first = index * WORK_PIXELS;
                  expect(actual.validity.subarray(first, first + WORK_PIXELS).some(Boolean), `${label} camera ${index}`).toBe(true);
                }
                expected.push(actual);
              } else {
                expectSameRaster(actual, expected[offset], label);
              }
            } finally {
              closeFrame(frame);
            }
          }
        } finally {
          stage.destroy();
        }
      }
    });
    expect(errors).toEqual([]);
  } finally {
    pipeline?.destroy();
    device.destroy();
  }
}

it.skipIf(!log || !weights)('matches fixed groups through both public MoGe playback paths', async () => {
  if (!log || !weights) return;
  await checkPlayback(log, (device, {rig, columns}, mode) => new LearnedDepthStage(device, `schedule-moge-${mode}`, {
    rig, rgb: columns.rgb, placement: columns
  }, weights, {
    tokenBudget: TOKEN_BUDGET,
    ...(mode === 'fixed'
      ? {cameraGroups: PLAYBACK_GROUPS}
      // Both dynamic paths must warm-start the whole rig despite the partial group.
      : {cameraScheduling: 'dynamic', cameraGroups: [[0]]})
  }));
});

it.skipIf(!log || !promptWeights)('matches fixed groups through both public surface-filtered PromptDA playback paths', async () => {
  if (!log || !promptWeights) return;
  await checkPlayback(log, (device, {rig, columns}, mode) => new PromptDepthStage(device, `schedule-prompt-${mode}`, {
    rig, rgb: columns.rgb, placement: columns, promptDepth: columns.lidarDepth, promptValidity: columns.lidarValidity
  }, promptWeights, {
    surfaceFilter: true,
    ...(mode === 'fixed' ? {cameraGroups: PLAYBACK_GROUPS} : {cameraScheduling: 'dynamic'})
  }));
});
