// No model weights or mirror needed. The reductions are checked against a CPU raster oracle.
import {expect, it} from 'vitest';
import {GPUResources, StageGraph} from '../src/gpu/resources';
import {CAMERA_TABLE, CAMERA_TABLE_STRIDE, WORK_PIXELS} from '../src/perception/rig';
import {cameraMembershipFlags, DepthCarry, type DepthRaster} from '../src/stages/depth-carry';
import {InferenceSignalStage, selectInferenceCameras, type InferenceSignals} from '../src/stages/inference-schedule';
import {readDepth, type DepthReadout} from './support/depth-readout';
import {collectGPUErrors, createTestDevice} from './support/gpu';

const CAMERAS = 7;
const PIXELS = 80;
const validDepth = (raster: DepthReadout, pixel: number) =>
  raster.validity[pixel] && Number.isFinite(raster.depth[pixel]) && raster.depth[pixel] > 0 ? raster.depth[pixel] : 0;

function cpuSignals(key: DepthReadout, keyImage: Float32Array, warp: DepthReadout, image: Float32Array, evidence: DepthReadout) {
  return Array.from({length: CAMERAS}, (_, camera): InferenceSignals => {
    let keyCount = 0, keyWeight = 0, warpCount = 0, warpWeight = 0, change = 0, evidenceHoles = 0;
    const ratios: number[] = [];
    for (let pixel = camera * PIXELS; pixel < (camera + 1) * PIXELS; pixel++) {
      const before = validDepth(key, pixel);
      const after = validDepth(warp, pixel);
      const anchor = validDepth(evidence, pixel);
      keyCount += Number(before > 0);
      warpCount += Number(after > 0);
      if (before) keyWeight += Math.min(1, 10 / before);
      if (after) warpWeight += Math.min(1, 10 / after);
      change += Math.abs(image[pixel] - keyImage[pixel]);
      if (!after && anchor) evidenceHoles++;
      if (after && anchor) ratios.push(Math.log(after / anchor));
    }
    ratios.sort((a, b) => a - b);
    const middle = (ratios[(ratios.length - 1) >> 1] + ratios[ratios.length >> 1]) / 2;
    const outliers = ratios.filter(ratio => Math.abs(ratio - middle) > Math.log(1.25)).length;
    return {
      holeFraction: keyCount ? Math.max(0, 1 - warpCount / keyCount) : 0,
      evidenceHoleFraction: evidenceHoles / PIXELS,
      nearHoleFraction: keyWeight ? Math.max(0, 1 - warpWeight / keyWeight) : 0,
      imageChange: change / PIXELS,
      disagreement: ratios.length ? outliers / ratios.length : 0,
      evidenceFraction: ratios.length / PIXELS
    };
  });
}

function raster(resources: GPUResources, name: string, pixels: number): DepthRaster {
  return {
    depth: resources.column(`${name}-depth`, 'float32', pixels),
    validity: resources.column(`${name}-validity`, 'uint32', pixels)
  };
}

function upload(raster: DepthRaster, data: DepthReadout): void {
  raster.depth.buffer.write(data.depth);
  raster.validity.buffer.write(data.validity);
}

function expectSignals(actual: InferenceSignals[], expected: InferenceSignals[]): void {
  for (const [camera, values] of actual.entries()) {
    for (const signal of Object.keys(values) as (keyof InferenceSignals)[]) {
      expect(values[signal], `camera ${camera}, ${signal}`).toBeCloseTo(expected[camera][signal], 5);
    }
  }
}

it('reduces synthetic holes, images and scale-independent depth disagreement', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  let stage: InferenceSignalStage | undefined;
  try {
    const errors = await collectGPUErrors(device, async () => {
      const pixels = CAMERAS * PIXELS;
      const carried = raster(resources, 'signals-carried', pixels);
      const keySource = raster(resources, 'signals-fresh', pixels);
      const evidence = raster(resources, 'signals-evidence', pixels);
      const luminance = resources.column('signals-luminance', 'float32', pixels);
      stage = new InferenceSignalStage(device, 'signals-test', {
        cameraCount: CAMERAS, pixelsPerCamera: PIXELS, carried, evidence, luminance, keySource
      });

      const key: DepthReadout = {depth: new Float32Array(pixels), validity: new Uint32Array(pixels)};
      const warp: DepthReadout = {depth: new Float32Array(pixels), validity: new Uint32Array(pixels)};
      const anchor: DepthReadout = {depth: new Float32Array(pixels), validity: new Uint32Array(pixels)};
      const keyImage = new Float32Array(pixels);
      const image = new Float32Array(pixels);
      for (let pixel = 0; pixel < pixels; pixel++) {
        const local = pixel % PIXELS, camera = Math.floor(pixel / PIXELS);
        key.depth[pixel] = local < 40 ? 4 : 40;
        key.validity[pixel] = Number(camera !== 6 && local < 73);
        warp.depth[pixel] = key.depth[pixel];
        warp.validity[pixel] = Number(local >= camera * 4 && local < 70);
        anchor.depth[pixel] = warp.depth[pixel] / (2 * (local % (camera + 3) === 0 ? 1.6 : 1));
        anchor.validity[pixel] = Number(camera !== 0 && local % 5 !== 0);
        keyImage[pixel] = (local % 8) / 16;
        image[pixel] = keyImage[pixel] + camera / 16;
      }
      key.depth[65] = NaN;
      warp.depth[67] = Infinity;
      anchor.depth[PIXELS + 9] = -5;
      upload(keySource, key);
      luminance.buffer.write(keyImage);
      stage.capture([0, 1, 2, 3, 4, 5, 6]);
      upload(carried, warp);
      upload(evidence, anchor);
      luminance.buffer.write(image);

      const expected = cpuSignals(key, keyImage, warp, image, anchor);
      const actual = await stage.measure();
      expectSignals(actual, expected);
      expect(actual[4].holeFraction).toBeGreaterThan(0);
      expect(actual[4].nearHoleFraction).toBeGreaterThan(actual[4].holeFraction);
      expect(actual[4].disagreement).toBeGreaterThan(0);
      expect(actual[0].evidenceFraction).toBeCloseTo(0, 6);
      expect(actual[6].holeFraction).toBeCloseTo(0, 6);
      const ages = [1, 2, 2, 5, 0, 6, 2];
      // The production deadline at k = 3 forces cameras 5 and 3. Camera 2's outliers lack valid evidence.
      const cpu = selectInferenceCameras(expected, ages, 3);
      expect(expected[2].disagreement).toBe(0);
      expect(cpu.priorities.find(priority => priority.camera === 1)?.score).toBeCloseTo(0.225374, 6);
      expect(cpu.priorities.find(priority => priority.camera === 2)?.score).toBeCloseTo(0.217373, 6);
      expect(cpu.cameras).toEqual([5, 3, 1]);
      expect(selectInferenceCameras(actual, ages, 3).cameras).toEqual([5, 3, 1]);

      anchor.depth = anchor.depth.map(value => value * 3.25);
      upload(evidence, anchor);
      expectSignals(await stage.measure(), expected);

      // Recapture only two cameras. Others must still measure against the original image and key.
      upload(keySource, warp);
      stage.capture([0, 3]);
      for (const camera of [0, 3]) {
        const first = camera * PIXELS, end = first + PIXELS;
        keyImage.set(image.subarray(first, end), first);
        key.depth.set(warp.depth.subarray(first, end), first);
        key.validity.set(warp.validity.subarray(first, end), first);
      }
      const next = await stage.measure();
      expectSignals(next, cpuSignals(key, keyImage, warp, image, anchor));

      // Shift one hole to an evidenced pixel of the same depth. Global counts and near weights cancel.
      const first = 3 * PIXELS;
      warp.validity[first + 11] = 1;
      warp.validity[first + 13] = 0;
      anchor.validity[first + 11] = 0;
      const beforeShift = cpuSignals(key, keyImage, key, image, anchor);
      upload(carried, warp);
      upload(evidence, anchor);
      const shifted = await stage.measure();
      expectSignals(shifted, cpuSignals(key, keyImage, warp, image, anchor));
      expect(shifted[3].holeFraction).toBeCloseTo(0, 6);
      expect(shifted[3].nearHoleFraction).toBeCloseTo(0, 6);
      expect(shifted[3].evidenceHoleFraction).toBeCloseTo(beforeShift[3].evidenceHoleFraction + 1 / PIXELS, 5);
    });
    expect(errors).toEqual([]);
  } finally {
    stage?.destroy();
    resources.destroy();
    device.destroy();
  }
});

it('matches fixed carry when one membership buffer changes subset and reuses a preview', async () => {
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const rig = [0, 1, 2].map(index => ({index, width: 256, height: 192}));
      const allPixels = rig.length * WORK_PIXELS;
      const cameraTableData = new Float32Array(rig.length * CAMERA_TABLE_STRIDE);
      const ego = (x: number) => Float32Array.of(1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0);
      for (const {index, width, height} of rig) {
        const first = index * CAMERA_TABLE_STRIDE;
        cameraTableData.set(ego(0), first + CAMERA_TABLE.egoToCamera);
        cameraTableData.set([128, 128, 128, 96], first + CAMERA_TABLE.workIntrinsics);
        cameraTableData.set([width, height], first + CAMERA_TABLE.workSize);
      }
      const cameraTable = resources.column('schedule-rig', 'float32', cameraTableData.length, cameraTableData);
      const frameTable = resources.column('schedule-pose', 'float32', 12, ego(0));
      const estimate = raster(resources, 'schedule-estimate', allPixels);
      const actual = raster(resources, 'schedule-actual', allPixels);
      const expected = raster(resources, 'schedule-expected', allPixels);
      const membership = resources.column('schedule-members', 'uint32', rig.length);
      const placement = {cameraTable, frameTable};
      const fixed = new DepthCarry(resources, 'schedule-fixed', rig, placement);
      const dynamic = new DepthCarry(resources, 'schedule-dynamic', rig, placement);
      const graph = (id: string, build: (commands: StageGraph) => void) => {
        const commands = new StageGraph(device, {id});
        build(commands);
        const compiled = resources.compile(commands);
        return () => resources.submit(compiled, id);
      };
      const seed = graph('schedule-seed', commands => fixed.add(commands, [0, 1, 2], estimate, expected));
      const publish = graph('schedule-subset', commands => dynamic.add(commands, membership, estimate, actual));
      const preview = graph('schedule-preview', commands => dynamic.addPreview(commands, actual));
      const replace = graph('schedule-preview-subset', commands => dynamic.add(commands, membership, estimate, actual, 'zero', true));
      const fixedFirst = graph('schedule-fixed-first', commands => fixed.add(commands, [1], estimate, expected));
      const fixedSecond = graph('schedule-fixed-second', commands => fixed.add(commands, [0, 2], estimate, expected));
      const fixedWarp = graph('schedule-fixed-warp', commands => fixed.addPreview(commands, expected));

      const pixel = 90 * rig[0].width + 124;
      const samples: DepthReadout = {depth: new Float32Array(allPixels), validity: new Uint32Array(allPixels)};
      for (const {index} of rig) {
        samples.depth[index * WORK_PIXELS + pixel] = 8 + index;
        samples.validity[index * WORK_PIXELS + pixel] = 1;
      }
      upload(estimate, samples);
      membership.buffer.write(cameraMembershipFlags(rig.length, [0, 1, 2]));
      seed();
      publish();

      async function check() {
        const [warped, oracle] = await Promise.all([readDepth(actual), readDepth(expected)]);
        expect(warped.validity.findIndex((valid, index) => valid !== oracle.validity[index])).toBe(-1);
        expect(warped.depth.findIndex((depth, index) => depth !== oracle.depth[index])).toBe(-1);
        for (const {index} of rig) {
          expect(warped.validity.subarray(index * WORK_PIXELS, (index + 1) * WORK_PIXELS).some(Boolean)).toBe(true);
        }
        return warped;
      }

      frameTable.buffer.write(ego(0.25));
      samples.depth[pixel + WORK_PIXELS] = 5;
      upload(estimate, samples);
      membership.buffer.write(cameraMembershipFlags(rig.length, [1]));
      publish();
      fixedFirst();
      const first = await check();
      expect(first.depth[pixel + WORK_PIXELS]).toBe(5);
      expect(first.depth[pixel - 4]).toBe(8);
      expect(first.validity[pixel]).toBe(0);

      frameTable.buffer.write(ego(0.5));
      preview();
      fixedWarp();
      await check();
      upload(estimate, {...samples, depth: samples.depth.map(value => value / 2)});
      membership.buffer.write(cameraMembershipFlags(rig.length, [2, 0]));
      replace();
      fixedSecond();
      const second = await check();
      expect(second.depth[pixel]).toBe(4);
      expect(second.depth[pixel + 2 * WORK_PIXELS]).toBe(5);
      expect(second.validity[pixel + WORK_PIXELS]).toBe(0);
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
});
