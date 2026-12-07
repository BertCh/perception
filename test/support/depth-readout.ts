import type {DepthRaster} from '../../src/stages/depth-carry';
import {WORK_PIXELS} from '../../src/perception/rig';
import {readFloats, readWords} from './gpu';

export type DepthReadout = {depth: Float32Array; validity: Uint32Array};

export async function readDepth(raster: DepthRaster): Promise<DepthReadout> {
  const [depth, validity] = await Promise.all([
    readFloats(raster.depth.buffer), readWords(raster.validity.buffer)
  ]);
  return {depth, validity};
}

export class DepthScores {
  pixels = 0;
  valid = 0;
  tested = 0;
  matched = 0;
  good = 0;
  tight = 0;

  add(estimate: DepthReadout, reference: DepthReadout, first = 0, last = estimate.depth.length, scale = 1): void {
    this.pixels += last - first;
    for (let pixel = first; pixel < last; pixel++) {
      const referenceValid = reference.validity[pixel] !== 0;
      this.tested += Number(referenceValid);
      const depth = scale * estimate.depth[pixel];
      if (!estimate.validity[pixel] || !Number.isFinite(depth) || depth <= 0) continue;
      this.valid++;
      if (!referenceValid) continue;
      const ratio = depth / reference.depth[pixel];
      this.matched++;
      this.good += Number(Math.max(ratio, 1 / ratio) < 1.25);
      this.tight += Number(Math.abs(ratio - 1) < 0.1);
    }
  }

  get delta(): number { return this.good / this.matched; }
  get within10(): number { return this.tight / this.matched; }
  get coverage(): number { return this.valid / this.pixels; }
  get retained(): number { return this.matched / this.tested; }
}

// The demo's three playback groups, in ring-camera index order (see makeRig).
export const PLAYBACK_GROUPS = [[0, 6, 1], [2, 5], [4, 3]] as const;

/** Which camera rasters become valid during the first two consecutive group calls after reset. */
export async function readGroupStartup(
  stage: Pick<DepthRaster, 'validity'> & {reset(): void; run(group: number): void},
  prepareFrame: (offset: number) => Promise<void>
): Promise<number[][]> {
  const frames: number[][] = [];
  stage.reset();
  for (const group of [0, 1]) {
    await prepareFrame(group);
    stage.run(group);
    const validity = await readWords(stage.validity.buffer);
    const active = [];
    for (let first = 0; first < validity.length; first += WORK_PIXELS) {
      if (validity.subarray(first, first + WORK_PIXELS).some(valid => valid !== 0)) active.push(first / WORK_PIXELS);
    }
    frames.push(active);
  }
  return frames;
}
