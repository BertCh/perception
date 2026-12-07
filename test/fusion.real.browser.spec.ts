// Depth fusion on the mirrored Argoverse 2 log. Skipped when the mirror has not been fetched
// (`npm run fetch-data`).
//
// Two windows of seven consecutive frames (8-14 and 48-54); the first two of each only fill the
// motion-stereo history. Scores are on LiDAR returns that the scale fit did not use.

import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import type {ArgoverseLog} from '../src/argoverse/log';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {makeRig, type RigCamera} from '../src/perception/rig';
import {FusionStage, type FusionSummary} from '../src/stages/fusion';
import {
  closeFrame,
  collectGPUErrors,
  createTestDevice,
  loadFrame,
  openMirroredLog,
  readSignedWords,
  readWords
} from './support/gpu';

const WINDOWS = [
  [8, 14],
  [48, 54]
] as const;
const WARM_UP_FRAMES = 2;

type CameraResult = {
  camera: string;
  scale: number;
  before: number;
  after: number;
  deltaBefore: number;
  deltaAfter: number;
  pairs: number;
};

const log: ArgoverseLog | null = await openMirroredLog();

describe.skipIf(!log)('depth fusion on the Argoverse 2 mirror', () => {
  let device: WebGPUDevice;
  let pipeline: PerceptionPipeline;
  let fusion: FusionStage;
  let rig: RigCamera[];
  const errors: string[] = [];
  const summaries: FusionSummary[] = [];
  // Bird's-eye cells summed over the scored frames: occupied per source, and those LiDAR shares.
  const maps = {
    lidarOccupied: 0,
    fusedOccupied: 0,
    fusedOccupiedOnLidar: 0,
    cameraOccupied: 0,
    cameraOccupiedOnLidar: 0,
    lidarDecided: 0,
    fusedDecided: 0
  };

  beforeAll(async () => {
    if (!log) return;
    rig = makeRig(log);
    device = await createTestDevice();
    errors.push(
      ...(await collectGPUErrors(device, () => {
        pipeline = new PerceptionPipeline(device, rig);
        fusion = new FusionStage(device, {rig, ...pipeline.columns, placement: pipeline.columns});
      }))
    );
    for (const [first, last] of WINDOWS) {
      pipeline.reset();
      fusion.reset();
      for (let frameIndex = first; frameIndex <= last; frameIndex++) {
        const frame = await loadFrame(log, rig, frameIndex);
        errors.push(
          ...(await collectGPUErrors(device, () => {
            pipeline.upload(frame);
            pipeline.run();
          }))
        );
        errors.push(...(await collectGPUErrors(device, () => fusion.run())));
        closeFrame(frame);
        if (frameIndex - first < WARM_UP_FRAMES) continue;
        summaries.push(await fusion.readSummary());
        const [lidarOdds, lidarValid, fusedOdds, fusedValid, cameraOdds, cameraValid] = await Promise.all(
          [pipeline.lidarMap, fusion.map, pipeline.cameraMap].flatMap(map => [
            readSignedWords(map.logOdds.buffer),
            readWords(map.validity.buffer)
          ])
        );
        for (let cell = 0; cell < lidarOdds.length; cell++) {
          const lidar = lidarValid[cell] !== 0 && lidarOdds[cell] > 0;
          const fused = fusedValid[cell] !== 0 && fusedOdds[cell] > 0;
          const camera = cameraValid[cell] !== 0 && cameraOdds[cell] > 0;
          maps.lidarDecided += Number(lidarValid[cell] !== 0 && lidarOdds[cell] !== 0);
          maps.fusedDecided += Number(fusedValid[cell] !== 0 && fusedOdds[cell] !== 0);
          maps.lidarOccupied += Number(lidar);
          maps.fusedOccupied += Number(fused);
          maps.cameraOccupied += Number(camera);
          maps.fusedOccupiedOnLidar += Number(fused && lidar);
          maps.cameraOccupiedOnLidar += Number(camera && lidar);
        }
      }
    }
  }, 240_000);

  afterAll(() => {
    fusion?.destroy();
    pipeline?.destroy();
    device?.destroy();
  });

  function getResults(): CameraResult[] {
    return rig.map(camera => {
      const frames = summaries.map(summary => summary.cameras[camera.index]).filter(frame => frame.after.valid);
      const pairs = frames.reduce((total, frame) => total + frame.after.validCount, 0);
      const mean = (pick: (frame: (typeof frames)[number]) => number) =>
        frames.reduce((total, frame) => total + pick(frame) * frame.after.validCount, 0) / pairs;
      return {
        camera: camera.name,
        scale: frames.reduce((total, frame) => total + frame.scale, 0) / frames.length,
        before: mean(frame => frame.before.absoluteRelative),
        after: mean(frame => frame.after.absoluteRelative),
        deltaBefore: mean(frame => frame.before.deltaBelow125),
        deltaAfter: mean(frame => frame.after.deltaBelow125),
        pairs
      };
    });
  }

  it('runs without GPU errors and finds a scale for every camera', () => {
    expect(errors).toEqual([]);
    expect(summaries).toHaveLength(WINDOWS.length * (7 - WARM_UP_FRAMES));
    for (const summary of summaries) {
      for (const camera of summary.cameras) {
        expect(camera.fresh, camera.camera).toBe(true);
        // Motion stereo is unbiased on this log (0.983 to 1.022 over these frames), so each scale
        // stays near one. A scale far from one would mean the stereo depth has drifted again.
        expect(camera.scale, camera.camera).toBeGreaterThan(0.95);
        expect(camera.scale, camera.camera).toBeLessThan(1.05);
      }
    }
  });

  /**
   * Measured on frames 10-14 and 50-54 (Apple GPU via Chromium), on held-out LiDAR returns:
   *
   *   camera             AbsRel          δ<1.25
   *   ring_front_center  0.065 -> 0.065  0.973 -> 0.973
   *   ring_front_left    0.041 -> 0.041  0.980 -> 0.980
   *   ring_front_right   0.060 -> 0.059  0.955 -> 0.955
   *   ring_side_left     0.038 -> 0.037  0.978 -> 0.978
   *   ring_side_right    0.082 -> 0.081  0.915 -> 0.915
   *   ring_rear_left     0.041 -> 0.040  0.975 -> 0.975
   *   ring_rear_right    0.148 -> 0.148  0.869 -> 0.870
   *
   * Once the images stopped being distorted a second time and matching tolerated brightness
   * changes, motion stereo has no scale bias left to remove: one scale per camera changes little.
   * It must still never make depth worse, and it stays as the guard should the stereo drift.
   */
  it('keeps camera depth at least as close to LiDAR returns the fit never saw', () => {
    const results = getResults();
    const pairs = results.reduce((total, result) => total + result.pairs, 0);
    const overall = (pick: (result: CameraResult) => number) =>
      results.reduce((total, result) => total + pick(result) * result.pairs, 0) / pairs;
    expect(overall(result => result.deltaBefore)).toBeGreaterThan(0.93);
    expect(overall(result => result.deltaAfter)).toBeGreaterThanOrEqual(overall(result => result.deltaBefore) - 0.002);
    expect(overall(result => result.after)).toBeLessThanOrEqual(overall(result => result.before) + 0.002);
    for (const result of results) {
      expect(result.deltaAfter, result.camera).toBeGreaterThan(result.deltaBefore - 0.01);
    }
  });

  /**
   * Measured over the same ten frames, in bird's-eye cells: LiDAR alone marks 5,682 occupied and
   * decides 111,276. The fused map marks 6,226 occupied, 5,137 of them LiDAR's (90% of LiDAR's
   * kept, 83% of the fused map's confirmed), and decides 119,314. Cameras alone mark 3,915, of
   * which 657 are LiDAR's. Fused depth covers about 113,000 pixels per frame against 67,000 from
   * LiDAR. The stage takes about 9 ms per frame.
   */
  it('fills in between LiDAR returns without losing the LiDAR map', () => {
    for (const summary of summaries) {
      expect(summary.fusedCount).toBeGreaterThan(1.4 * summary.lidarCount);
    }
    expect(maps.fusedOccupiedOnLidar / maps.lidarOccupied).toBeGreaterThan(0.82);
    expect(maps.fusedOccupiedOnLidar / maps.fusedOccupied).toBeGreaterThan(0.72);
    expect(maps.fusedDecided).toBeGreaterThan(maps.lidarDecided);
    // The fused map agrees with LiDAR far more than the cameras alone do.
    expect(maps.fusedOccupiedOnLidar / maps.fusedOccupied).toBeGreaterThan(
      2 * (maps.cameraOccupiedOnLidar / maps.cameraOccupied)
    );
  });
});
