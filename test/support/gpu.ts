// Headless test helpers: a WebGPU device created the way the demo creates one (default 'core'
// limits, so the 8-storage-buffer budget is exercised), and the demo's frame decode.

import {luma} from '@luma.gl/core';
import {webgpuAdapter, WebGPUDevice} from '@luma.gl/core/webgpu';
import {ArgoverseLog} from '../../src/argoverse/log';
import type {FrameInputs} from '../../src/perception/pipeline';
import type {RigCamera} from '../../src/perception/rig';

export async function createTestDevice(): Promise<WebGPUDevice> {
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  if (!(device instanceof WebGPUDevice)) {
    device.destroy();
    throw new Error('The headless project needs Chromium with WebGPU enabled');
  }
  return device;
}

export const LOG_ID = '02678d04-cc9f-3148-9f95-1ba66347dff9';
export const LOG_URL = `/data/av2/${LOG_ID}/`;

/** Opens the mirrored log, or returns null when the mirror has not been fetched. */
export async function openMirroredLog(): Promise<ArgoverseLog | null> {
  const response = await fetch(`${LOG_URL}manifest.json`);
  const type = response.headers.get('content-type') ?? '';
  // Vite answers unknown paths with index.html, so a missing mirror can still be HTTP 200.
  if (!response.ok || !type.includes('json')) return null;
  return ArgoverseLog.open(LOG_URL);
}

/** Same decode as the demo's frame loop (src/demo.ts), which tests cannot import. */
export async function loadFrame(
  log: ArgoverseLog,
  rig: readonly RigCamera[],
  frameIndex: number
): Promise<FrameInputs> {
  const timestampNanoseconds = log.sweepTimestamps[frameIndex];
  const captures = rig.map(camera => log.getCameraTimestamp(camera.name, frameIndex));
  const [sweep, ...images] = await Promise.all([
    log.loadSweep(frameIndex),
    ...rig.map((camera, index) =>
      log.loadImage(camera.name, captures[index], {
        width: camera.decodeWidth,
        height: camera.decodeHeight
      })
    )
  ]);
  return {
    frameIndex,
    timestampNanoseconds,
    sweep,
    images,
    egoToLocal: log.getEgoToLocal(timestampNanoseconds),
    cameraToEgo: rig.map((camera, index) =>
      log.getCameraToEgoAt(camera.name, captures[index], timestampNanoseconds)
    )
  };
}

export function closeFrame(frame: FrameInputs): void {
  for (const image of frame.images) image.close();
}

export async function readFloats(buffer: {readAsync(): Promise<Uint8Array>}): Promise<Float32Array> {
  const bytes = await buffer.readAsync();
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4).slice();
}

export async function readWords(buffer: {readAsync(): Promise<Uint8Array>}): Promise<Uint32Array> {
  const bytes = await buffer.readAsync();
  return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4).slice();
}

export async function readSignedWords(buffer: {readAsync(): Promise<Uint8Array>}): Promise<Int32Array> {
  const bytes = await buffer.readAsync();
  return new Int32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4).slice();
}

/**
 * Runs GPU work inside validation and out-of-memory error scopes and returns any errors. Shader
 * compile and binding errors are asynchronous: they surface here, not as exceptions.
 */
export async function collectGPUErrors(device: WebGPUDevice, work: () => Promise<void> | void): Promise<string[]> {
  device.handle.pushErrorScope('validation');
  device.handle.pushErrorScope('out-of-memory');
  try {
    await work();
  } finally {
    await device.handle.queue.onSubmittedWorkDone();
  }
  const errors = await Promise.all([device.handle.popErrorScope(), device.handle.popErrorScope()]);
  return errors.filter(error => error !== null).map(error => error.message);
}
