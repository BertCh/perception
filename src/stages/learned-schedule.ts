// Advances the model captured for a frame and tracks its per-camera inference history.

import {selectInferenceCameras, type CameraPriority, type InferenceSignals} from './inference-schedule';

export type RefreshReason = 'initial frame' | 'seek' | 'playback gap' | 'options change' | 'model gap' | 'source activation';
export type InferenceDecision = {
  frameIndex: number;
  k: number;
  cameras: readonly number[];
  priorities: readonly CameraPriority[];
  refreshReason: RefreshReason | null;
};

type ScheduleModel = {
  previewCarry(): void;
  runAll(): void;
  runCameras(cameras: readonly number[], options: {reusePreview: boolean}): void;
};
type ScheduleSignal = {
  measure(): Promise<readonly InferenceSignals[]>;
  capture(cameras: readonly number[]): void;
};
type ModelSchedule = {
  model: ScheduleModel;
  signal: ScheduleSignal;
  lastInference: number[];
  decision: InferenceDecision | null;
};

/** The key identifies a model, so two display sources backed by MoGe share one output. */
export class LearnedSchedule<Source, ModelKey> {
  private readonly schedules = new Map<ModelKey, ModelSchedule>();
  private readonly cameras: number[];
  private readonly k: number;
  private readonly resolveModel: (source: Source) => ModelKey | null;
  private readonly stopped: () => boolean;

  constructor(
    k: number,
    cameraCount: number,
    resolveModel: (source: Source) => ModelKey | null,
    stopped: () => boolean
  ) {
    this.k = k;
    this.resolveModel = resolveModel;
    this.stopped = stopped;
    this.cameras = Array.from({length: cameraCount}, (_, index) => index);
  }

  addModel(key: ModelKey, model: ScheduleModel, signal: ScheduleSignal): void {
    this.schedules.set(key, {model, signal, lastInference: this.cameras.map(() => NaN), decision: null});
  }

  snapshot(source: Source) {
    const key = this.resolveModel(source);
    return {source, schedule: key === null ? undefined : this.schedules.get(key)};
  }

  decisionFor(source: Source, frameIndex: number): InferenceDecision | null {
    const decision = this.snapshot(source).schedule?.decision;
    return decision?.frameIndex === frameIndex ? decision : null;
  }

  reset(): void {
    for (const schedule of this.schedules.values()) {
      schedule.lastInference.fill(NaN);
      schedule.decision = null;
    }
  }

  async advance(
    {schedule}: ReturnType<LearnedSchedule<Source, ModelKey>['snapshot']>,
    frameIndex: number,
    refresh: RefreshReason | null
  ): Promise<boolean> {
    if (!schedule || this.stopped() || schedule.decision?.frameIndex === frameIndex) return false;
    const {model, signal, lastInference} = schedule;
    const refreshReason = refresh ?? (schedule.decision?.frameIndex !== frameIndex - 1 ? 'model gap' : null);
    if (refreshReason) {
      model.runAll();
      signal.capture(this.cameras);
      lastInference.fill(frameIndex);
      schedule.decision = {frameIndex, k: this.k, cameras: this.cameras, priorities: [], refreshReason};
      return true;
    }

    model.previewCarry();
    const signals = await signal.measure();
    if (this.stopped()) return false;
    const ages = lastInference.map(last => frameIndex - last);
    const decision = selectInferenceCameras(signals, ages, this.k);
    model.runCameras(decision.cameras, {reusePreview: true});
    signal.capture(decision.cameras);
    for (const camera of decision.cameras) lastInference[camera] = frameIndex;
    schedule.decision = {frameIndex, k: this.k, ...decision, refreshReason: null};
    return true;
  }
}
