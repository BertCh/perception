import {describe, expect, it, vi} from 'vitest';
import {LearnedSchedule} from '../src/stages/learned-schedule';
import type {InferenceSignals} from '../src/stages/inference-schedule';
import {FrameWork} from '../src/frame-work';

type Source = 'learned' | 'learned-lidar' | 'camera';
type Model = 'MoGe-2' | 'PromptDA';

const signals: InferenceSignals[] = Array.from({length: 7}, () => ({
  holeFraction: 0,
  nearHoleFraction: 0,
  imageChange: 0,
  disagreement: 0,
  evidenceFraction: 0,
  evidenceHoleFraction: 0
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return {promise, resolve};
}

function fakeStages() {
  return {
    model: {previewCarry: vi.fn(), runAll: vi.fn(), runCameras: vi.fn()},
    signal: {measure: vi.fn(async (): Promise<InferenceSignals[]> => signals), capture: vi.fn()}
  };
}

function setup(promptAvailable = true) {
  const moge = fakeStages();
  const prompt = fakeStages();
  const schedule = new LearnedSchedule<Source, Model>(2, 7, source => {
    if (source === 'camera') return null;
    return source === 'learned-lidar' && promptAvailable ? 'PromptDA' : 'MoGe-2';
  }, () => false);
  schedule.addModel('MoGe-2', moge.model, moge.signal);
  if (promptAvailable) schedule.addModel('PromptDA', prompt.model, prompt.signal);
  return {schedule, moge, prompt};
}

describe('adaptive learned source coordination', () => {
  it('publishes the captured MoGe frame before activating the latest source on that frame', async () => {
    const {schedule, moge, prompt} = setup();
    const frame = 7;
    await schedule.advance(schedule.snapshot('learned'), frame - 1, 'initial frame');
    const signalRead = deferred<InferenceSignals[]>();
    const activationRead = deferred<void>();
    const activationReady = deferred<void>();
    moge.signal.measure.mockReturnValueOnce(signalRead.promise);
    const published: object[] = [];
    const publish = (source: Source) => published.push({
      frame, map: source, route: source, readouts: source,
      schedule: schedule.decisionFor(source, frame)?.refreshReason
    });

    let displayed = frame - 1;
    const coordinator = new FrameWork<Source>('learned', {
      displayedFrame: () => displayed,
      playing: () => false,
      stopped: () => false,
      settingsChanged: () => false,
      keepSettings: (_previous, next) => next,
      configure: vi.fn(),
      step: async ({frameIndex}, source) => {
        await schedule.advance(schedule.snapshot(source), frameIndex, null);
        displayed = frameIndex;
        publish(source);
      },
      showOptions: async (_previous, source) => {
        await schedule.advance(schedule.snapshot(source), displayed, 'source activation');
        if (source === 'learned-lidar') {
          activationReady.resolve();
          await activationRead.promise;
        }
        publish(source);
      },
      fail: error => { throw error; }
    });
    const pending = coordinator.request(frame);
    expect(coordinator.busy).toBe(true);
    expect(moge.model.previewCarry).toHaveBeenCalledOnce();
    await coordinator.setOptions('camera');
    await coordinator.setOptions('learned-lidar');
    expect(published).toEqual([]);
    expect(prompt.model.runAll).not.toHaveBeenCalled();
    signalRead.resolve(signals);

    await activationReady.promise;
    const mogePublication = {frame, map: 'learned', route: 'learned', readouts: 'learned', schedule: null};
    expect(published).toEqual([mogePublication]);
    expect(moge.model.runCameras).toHaveBeenCalledExactlyOnceWith([0, 1], {reusePreview: true});
    expect(moge.signal.capture).toHaveBeenLastCalledWith([0, 1]);
    expect(prompt.model.runAll).toHaveBeenCalledOnce();
    expect(prompt.signal.measure).not.toHaveBeenCalled();

    // A second switch during paused activation must also finish before the caller's next upload.
    await coordinator.setOptions('learned');
    activationRead.resolve();
    await pending;
    expect(published).toEqual([
      mogePublication,
      {frame, map: 'learned-lidar', route: 'learned-lidar', readouts: 'learned-lidar', schedule: 'source activation'},
      mogePublication
    ]);
    expect(moge.model.runAll).toHaveBeenCalledOnce();
    expect(moge.model.runCameras).toHaveBeenCalledTimes(1);
    expect(coordinator.busy).toBe(false);
  });

  it('reuses duplicate frames and shared model decisions, then refreshes on a seek', async () => {
    const {schedule, moge} = setup(false);
    const frame = 1;
    await schedule.advance(schedule.snapshot('learned'), 0, 'initial frame');
    await schedule.advance(schedule.snapshot('learned'), frame, null);
    const decision = schedule.decisionFor('learned', frame);

    expect(await schedule.advance(schedule.snapshot('learned'), frame, 'seek')).toBe(false);
    expect(await schedule.advance(schedule.snapshot('learned-lidar'), frame, 'source activation')).toBe(false);
    expect(schedule.decisionFor('learned-lidar', frame)).toBe(decision);
    expect(moge.signal.measure).toHaveBeenCalledOnce();
    expect(moge.model.runAll).toHaveBeenCalledOnce();
    expect(moge.model.runCameras).toHaveBeenCalledOnce();
    expect(moge.signal.capture).toHaveBeenCalledTimes(2);

    schedule.reset();
    expect(schedule.decisionFor('learned', frame)).toBeNull();
    await schedule.advance(schedule.snapshot('learned-lidar'), 2, 'seek');
    expect(moge.model.runAll).toHaveBeenCalledTimes(2);
    expect(moge.signal.capture).toHaveBeenLastCalledWith([0, 1, 2, 3, 4, 5, 6]);
    expect(schedule.decisionFor('learned', 2)?.refreshReason).toBe('seek');

    await schedule.advance(schedule.snapshot('learned'), 3, null);
    expect(schedule.decisionFor('learned', 3)?.priorities.map(camera => camera.age)).toEqual(Array(7).fill(1));
  });

  it('refreshes a model after a history gap and stops submitting when destroyed during a read', async () => {
    const {moge} = setup();
    let stopped = false;
    const schedule = new LearnedSchedule(2, 7, () => 'MoGe-2', () => stopped);
    schedule.addModel('MoGe-2', moge.model, moge.signal);
    await schedule.advance(schedule.snapshot('learned'), 1, 'initial frame');
    await schedule.advance(schedule.snapshot('learned'), 3, null);
    expect(schedule.decisionFor('learned', 3)?.refreshReason).toBe('model gap');

    const signalRead = deferred<InferenceSignals[]>();
    moge.signal.measure.mockReturnValueOnce(signalRead.promise);
    const advance = schedule.advance(schedule.snapshot('learned'), 4, null);
    stopped = true;
    signalRead.resolve(signals);
    expect(await advance).toBe(false);
    expect(moge.model.runCameras).not.toHaveBeenCalled();
    expect(moge.signal.capture).toHaveBeenCalledTimes(2);
    expect(schedule.decisionFor('learned', 4)).toBeNull();
  });
});
