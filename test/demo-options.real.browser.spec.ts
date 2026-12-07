// Exercise Demo.setOptions on a resident real frame while its odometry read is suspended.
import {expect, it, vi} from 'vitest';
import type {Deck, OrbitView, OrbitViewState} from '@deck.gl/core';
import {ArgoverseLog} from '../src/argoverse/log';
import {loadReferenceCloud, type ReferenceCloud} from '../src/argoverse/reference-tiles';
import {Demo, INITIAL_STATE, type DemoOptions, type DemoState} from '../src/demo';
import {DrivableStage} from '../src/stages/drivable';
import {LearnedDepthStage, MOGE_WEIGHTS_URL} from '../src/stages/learned-depth';
import {LearnedSourceStage} from '../src/stages/learned-source';
import {OccupiedObjectsStage} from '../src/stages/occupied-objects';
import {OdometryStage} from '../src/stages/odometry';
import {InferenceSignalStage} from '../src/stages/inference-schedule';
import {FlowStage, type FlowSummary} from '../src/stages/flow';
import {OnlineMapStage} from '../src/stages/online-map';
import {PromptDepthStage} from '../src/stages/prompt-depth';
import type {RouteStage} from '../src/stages/route';
import {SceneFlowColours, SceneView} from '../src/view/scene-view';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {PerceptionPipeline} from '../src/perception/pipeline';
import {collectGPUErrors, LOG_URL} from './support/gpu';

vi.mock('../src/argoverse/reference-tiles', () => ({
  loadReferenceCloud: vi.fn(() => new Promise<ReferenceCloud>(() => {}))
}));

async function hasJson(url: string): Promise<boolean> {
  const response = await fetch(url);
  return response.ok && (response.headers.get('content-type') ?? '').includes('json');
}

const mirrorAvailable = await hasJson(`${LOG_URL}manifest.json`);
const available = mirrorAvailable && await hasJson(`${MOGE_WEIGHTS_URL}moge-2-vits-normal-layout.json`);

function deferred<Value = void>() {
  let resolve!: (value: Value) => void;
  const promise = new Promise<Value>(done => { resolve = done; });
  return {promise, resolve};
}

const options: DemoOptions = {
  source: 'lidar', follow: true, labelColors: false, overlay: 'depth',
  features: {schedule: 'fixed', k: 2, occupancy: 'odometry', sceneFlow: 'recorded', sceneFlowView: 'camera', onlineMap: 'off'},
  layers: {
    cloud: true, map: true, boxes: false, detections: false, lanes: false, drivable: false, reference: false,
    route: true, trajectory: false, flowField: false, occupancyForecast: false, onlineMapLines: false, onlineMapElevation: false
  }
};
const row = (state: DemoState, id: string) => state.comparisons.find(comparison => comparison.id === id);

const polls = {timeout: 45_000, interval: 25};

function fixture() {
  const root = document.createElement('div');
  const scene = document.createElement('canvas');
  scene.width = 640;
  scene.height = 360;
  const cameras = Array.from({length: 7}, () => document.createElement('canvas'));
  root.append(scene, ...cameras);
  document.body.append(root);
  return {root, scene, cameras};
}

it.skipIf(!available)('publishes the captured source, then activates the queued source and live settings', async () => {
  const {root, scene, cameras} = fixture();

  let state = INITIAL_STATE;
  let demo: Demo | undefined;
  const publications: DemoState[] = [];
  const arrived = deferred();
  const release = deferred();
  const releaseSignals = deferred();
  const events: string[] = [];
  const originalRead = OdometryStage.prototype.readStep;
  const drivableRun = DrivableStage.prototype.run;
  const occupiedRun = OccupiedObjectsStage.prototype.run;
  const learnedRun = LearnedSourceStage.prototype.run;

  try {
    demo = await Demo.create(scene, cameras, options, next => {
      state = next;
      publications.push(next);
    });
    await vi.waitFor(() => expect(state.phase).toBe('running'), polls);
    expect(state.learnedAvailable).toBe(true);
    const view: SceneView = Reflect.get(demo, 'scene');
    const deck: Deck<OrbitView> = Reflect.get(view, 'deck');
    await vi.waitFor(() => expect(deck.isInitialized).toBe(true), polls);
    const drawScene = deck._drawLayers.bind(deck);
    const publishedLayers: boolean[] = [];
    const draw = vi.spyOn(deck, '_drawLayers').mockImplementation((...args) => {
      if (state.frameIndex === 1 && state.source === 'lidar') {
        const boxes = deck.props.layers.find(layer => layer && 'id' in layer && layer.id === 'boxes');
        const installed: unknown[] = Reflect.get(deck, 'layerManager').getLayers();
        publishedLayers.push(installed.includes(boxes));
      }
      drawScene(...args);
    });
    const upload = vi.spyOn(PerceptionPipeline.prototype, 'upload');
    const learnedRead = vi.spyOn(LearnedSourceStage.prototype, 'readSummary');
    const promptAvailable = row(state, 'learned-lidar')?.toolkit.startsWith('Prompt Depth Anything');
    vi.spyOn(DrivableStage.prototype, 'run').mockImplementation(function (this: DrivableStage) {
      events.push('drivable');
      drivableRun.call(this);
    });
    vi.spyOn(OccupiedObjectsStage.prototype, 'run').mockImplementation(function (this: OccupiedObjectsStage) {
      events.push('obstacles');
      occupiedRun.call(this);
    });
    vi.spyOn(LearnedSourceStage.prototype, 'run').mockImplementation(function (this: LearnedSourceStage) {
      events.push('learned');
      learnedRun.call(this);
    });
    const read = vi.spyOn(OdometryStage.prototype, 'readStep').mockImplementationOnce(async function (this: OdometryStage) {
      const step = originalRead.call(this);
      arrived.resolve();
      await release.promise;
      return step;
    });

    demo.play();
    await vi.waitFor(() => expect(read).toHaveBeenCalledOnce(), polls);
    await arrived.promise;
    demo.pause();
    demo.setOptions({...options, source: 'learned'});
    demo.seek(1);
    expect(state.frameIndex).toBe(0);
    expect(state.source).toBe('lidar');

    draw.mockClear();
    const orbit = (delta: number) => {
      const previous = deck.props.viewState as OrbitViewState;
      const viewState = {...previous, rotationOrbit: (previous.rotationOrbit ?? 0) + delta};
      deck.props.onViewStateChange({viewId: 'scene', viewState, interactionState: {isRotating: true}});
      deck.redraw('test orbit');
      return viewState.rotationOrbit;
    };
    const heldOrbit = orbit(15);
    await new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
    expect(draw).not.toHaveBeenCalled();
    release.resolve();

    await vi.waitFor(() => {
      expect(state.source).toBe('learned');
      expect(state.frameIndex).toBe(1);
    }, polls);
    expect(draw).toHaveBeenCalled();
    expect(publishedLayers[0]).toBe(true);
    expect((deck.props.viewState as OrbitViewState).rotationOrbit).toBe(heldOrbit);
    draw.mockClear();
    orbit(5);
    expect(draw).toHaveBeenCalledOnce();

    const lidarFrame = publications.findIndex(next => next.frameIndex === 1 && next.source === 'lidar');
    const learnedFrame = publications.findIndex(next => next.frameIndex === 1 && next.source === 'learned');
    expect(lidarFrame).toBeGreaterThan(-1);
    expect(learnedFrame).toBeGreaterThan(lidarFrame);
    expect(publications[lidarFrame].pointSource).toBe('lidar');
    expect(row(publications[lidarFrame], 'scene-flow')?.title).toBe('3D scene flow · Camera / LiDAR depth');
    expect(state.pointCount).toBeGreaterThan(0);
    expect(row(state, 'dynamic-occupancy')?.metrics[0].hint).toContain('2 sweeps');
    expect(upload).toHaveBeenCalledOnce();
    expect(learnedRead).toHaveBeenCalledTimes(promptAvailable ? 1 : 2);
    expect(row(state, 'learned-lidar')?.metrics[0].label)
      .toBe(promptAvailable ? 'Status' : 'Within 25%, model → aligned');
    expect(events.slice(events.lastIndexOf('learned'))).toEqual(['learned', 'drivable', 'obstacles']);

    demo.setOptions({...options, source: 'camera'});
    await vi.waitFor(() => expect(state.source).toBe('camera'), polls);
    demo.setOptions(options);
    await vi.waitFor(() => {
      expect(state.source).toBe('lidar');
      expect(row(state, 'scene-flow')?.title).toBe('3D scene flow · Camera / LiDAR depth');
    }, polls);

    expect(state.pointSource).toBe('lidar');
    demo.setOptions({...options, source: 'learned'});
    await vi.waitFor(() => expect(state.source).toBe('learned'), polls);
    expect(upload).toHaveBeenCalledOnce();

    demo.play();
    await vi.waitFor(() => {
      const next = publications.find(published => published.frameIndex === 2 && published.source === 'learned');
      expect(row(next ?? INITIAL_STATE, 'scene-flow')?.metrics.find(metric => metric.label === 'Coverage')?.value)
        .toMatch(/%$/);
    }, polls);
    demo.pause();

    const adaptive: DemoOptions = {
      ...options, source: 'learned', features: {...options.features, schedule: 'adaptive', occupancy: 'recorded'}
    };
    demo.setOptions(adaptive);
    await vi.waitFor(() => {
      expect(row(state, 'inference-schedule')?.metrics[0].value).toBe('7 / 7 · full refresh');
      expect(row(state, 'dynamic-occupancy')?.metrics[0].value).toBe('Recorded');
      expect(row(state, 'dynamic-occupancy')?.metrics[0].hint).toContain('1 sweep since the last restart');
    }, polls);
    const frame = state.frameIndex + 1;
    const measureSignals = InferenceSignalStage.prototype.measure;
    const measure = vi.spyOn(InferenceSignalStage.prototype, 'measure').mockImplementationOnce(async function (this: InferenceSignalStage) {
      const signal = measureSignals.call(this);
      await releaseSignals.promise;
      return signal;
    });
    const moge = vi.spyOn(LearnedDepthStage.prototype, 'runCameras');
    const prompt = vi.spyOn(PromptDepthStage.prototype, 'runAll');
    const routes: Record<DemoOptions['source'], RouteStage> = Reflect.get(demo, 'routes');
    const mogeRoute = vi.spyOn(routes.learned, 'run');
    const promptRoute = vi.spyOn(routes['learned-lidar'], 'run');
    const skippedRoute = vi.spyOn(routes.camera, 'run');

    demo.play();
    await vi.waitFor(() => expect(measure).toHaveBeenCalledOnce(), polls);
    demo.pause();
    demo.setOptions({...adaptive, source: 'camera'});
    demo.setOptions({...adaptive, source: 'learned-lidar'});
    expect(state.frameIndex).toBe(frame - 1);
    expect(moge).not.toHaveBeenCalled();
    expect(mogeRoute).not.toHaveBeenCalled();
    releaseSignals.resolve();
    await vi.waitFor(() => {
      expect(state.frameIndex).toBe(frame);
      expect(state.source).toBe('learned-lidar');
      expect(promptRoute).toHaveBeenCalledOnce();
    }, polls);
    const onFrame = publications.filter(next => next.frameIndex === frame && next.message === '');
    const captured = onFrame.find(next => next.source === 'learned');
    const activated = onFrame.find(next => next.source === 'learned-lidar');
    expect(captured && row(captured, 'inference-schedule')?.metrics[0].value).toMatch(/^2 \/ 7/);
    expect(captured && row(captured, 'scene-flow')?.title).toBe('3D scene flow · Camera / learned depth');
    expect(activated && row(activated, 'inference-schedule')?.metrics[0].value)
      .toMatch(promptAvailable ? /^7 \/ 7 · full refresh$/ : /^2 \/ 7/);
    expect(activated && row(activated, 'scene-flow')?.title).toBe('3D scene flow · Camera / learned + LiDAR depth');
    expect(onFrame.indexOf(captured!)).toBeLessThan(onFrame.indexOf(activated!));
    expect(onFrame.some(next => next.source === 'camera')).toBe(false);
    expect(moge).toHaveBeenCalledExactlyOnceWith(expect.arrayContaining([expect.any(Number)]), {reusePreview: true});
    expect(prompt).toHaveBeenCalledTimes(promptAvailable ? 1 : 0);
    expect(skippedRoute).not.toHaveBeenCalled();
    expect(mogeRoute).toHaveBeenCalledOnce();
    expect(mogeRoute.mock.invocationCallOrder[0]).toBeLessThan(promptRoute.mock.invocationCallOrder[0]);

    demo.setOptions({...options, features: {...options.features, sceneFlow: 'off', occupancy: 'off'}});
    await vi.waitFor(() => {
      expect(state.source).toBe('lidar');
      expect(row(state, 'inference-schedule')).toBeUndefined();
      expect(row(state, 'dynamic-occupancy')).toBeUndefined();
      expect(row(state, 'scene-flow')).toBeUndefined();
    }, polls);
  } finally {
    release.resolve();
    releaseSignals.resolve();
    demo?.destroy();
    vi.restoreAllMocks();
    root.remove();
  }
});

it.skipIf(!mirrorAvailable)('reconciles the speed cloud before release and keeps paused image flow on the resident sweep', async () => {
  const {root, scene, cameras} = fixture();
  const fused: DemoOptions = {
    ...options, features: {...options.features, occupancy: 'off', sceneFlowView: 'fused'}
  };
  let state = INITIAL_STATE;
  let demo: Demo | undefined;
  let stopAt = 1;
  try {
    demo = await Demo.create(scene, cameras, fused, next => {
      state = next;
      if (state.playing && state.frameIndex >= stopAt) demo?.pause();
    });
    await vi.waitFor(() => expect(state.phase).toBe('running'), polls);
    const device: WebGPUDevice = Reflect.get(demo, 'device');
    const view: SceneView = Reflect.get(demo, 'scene');
    const deck = Reflect.get(view, 'deck');
    const speedLayerInstalled = () => Reflect.get(deck, 'layerManager')?.getLayers()
      .some((layer: {id: string}) => layer.id.includes('scene-flow-colours'));
    const errors = await collectGPUErrors(device, async () => {
      demo!.play();
      await vi.waitFor(() => {
        expect(state.frameIndex).toBe(1);
        expect(state.playing).toBe(false);
        expect(speedLayerInstalled()).toBe(true);
      }, polls);
      const imageRun = vi.spyOn(FlowStage.prototype, 'run');
      demo!.setOptions({...fused, overlay: 'flow'});
      await vi.waitFor(() => expect(row(state, 'flow')?.metrics.at(-1)?.value).toMatch(/\d/), polls);
      expect(imageRun).not.toHaveBeenCalled();

      const destroyColours = SceneFlowColours.prototype.destroy;
      const retired = vi.spyOn(SceneFlowColours.prototype, 'destroy').mockImplementationOnce(function (this: SceneFlowColours) {
        const stillBound = speedLayerInstalled();
        destroyColours.call(this);
        // Force another draw inside the same stack, before Deck's next animation update.
        view.redrawScene();
        expect(stillBound).toBe(false);
      });
      const off: DemoOptions = {...fused, features: {...fused.features, sceneFlow: 'off'}};
      demo!.setOptions({...off, overlay: 'flow'});
      await vi.waitFor(() => {
        expect(retired).toHaveBeenCalledOnce();
        expect(row(state, 'scene-flow')).toBeUndefined();
      }, polls);

      demo!.setOptions(off);
      stopAt = 4;
      demo!.play();
      await vi.waitFor(() => {
        expect(state.frameIndex).toBe(4);
        expect(state.playing).toBe(false);
      }, polls);
      imageRun.mockClear();
      const reset = vi.spyOn(FlowStage.prototype, 'reset');
      const summary = vi.spyOn(FlowStage.prototype, 'readSummary');
      demo!.setOptions({...off, overlay: 'flow'});
      await vi.waitFor(() => {
        expect(summary).toHaveBeenCalledOnce();
        expect(imageRun).toHaveBeenCalledOnce();
        expect(reset).toHaveBeenCalledOnce();
      }, polls);
      const readout: FlowSummary = await summary.mock.results[0].value;
      expect(readout.cameras.every(camera => camera.validCount === 0)).toBe(true);
      expect(row(state, 'flow')?.metrics.at(-1)?.value).toBe('–');
      expect(state.frameIndex).toBe(4);
    });
    expect(errors).toEqual([]);
  } finally {
    demo?.destroy();
    vi.restoreAllMocks();
    root.remove();
  }
});

it.skipIf(!mirrorAvailable)('publishes the online map extraction before handling a seek and Off', async () => {
  const {root, scene, cameras} = fixture();
  const base: DemoOptions = {...options, features: {...options.features, occupancy: 'off', sceneFlow: 'off'}};
  const release = deferred();
  const releaseSeek = deferred();
  const events: string[] = [];
  let state = INITIAL_STATE;
  let demo: Demo | undefined;
  try {
    demo = await Demo.create(scene, cameras, base, next => {
      state = next;
      if (row(next, 'online-map')?.metrics.find(metric => metric.label === 'Extracted at sweep')?.value === '3') {
        events.push('publish sweep 3');
      }
    });
    await vi.waitFor(() => expect(state.phase).toBe('running'), polls);
    const device: WebGPUDevice = Reflect.get(demo, 'device');
    const extract = OnlineMapStage.prototype.extract;
    const destroy = OnlineMapStage.prototype.destroy;
    const onlineExtract = vi.spyOn(OnlineMapStage.prototype, 'extract').mockImplementationOnce(async function (this: OnlineMapStage) {
      events.push('extract sweep 3');
      await release.promise;
      await extract.call(this);
    });
    vi.spyOn(OnlineMapStage.prototype, 'destroy').mockImplementation(function (this: OnlineMapStage) {
      events.push('dispose map');
      destroy.call(this);
    });
    const upload = vi.spyOn(PerceptionPipeline.prototype, 'upload');
    const readDepth = PerceptionPipeline.prototype.readDepthMetrics;
    const seekRead = vi.spyOn(PerceptionPipeline.prototype, 'readDepthMetrics').mockImplementationOnce(
      async function (this: PerceptionPipeline) {
        const result = await readDepth.call(this);
        await releaseSeek.promise;
        return result;
      }
    );
    const errors = await collectGPUErrors(device, async () => {
      demo!.seek(1);
      await vi.waitFor(() => expect(seekRead).toHaveBeenCalledOnce(), polls);
      expect(state.frameIndex).toBe(0);

      const enabled: DemoOptions = {...base, features: {...base.features, onlineMap: 'recorded'}};
      demo!.setOptions(enabled);
      demo!.play();
      demo!.setOptions({...enabled, layers: {...base.layers, onlineMapLines: true, onlineMapElevation: true}});
      releaseSeek.resolve();

      await vi.waitFor(() => expect(onlineExtract).toHaveBeenCalledOnce(), polls);
      expect(state.playing).toBe(true);
      expect(state.frameIndex).toBe(2);
      demo!.pause();
      expect(row(state, 'online-map')?.metrics[0].value).toBe('Recorded');
      demo!.seek(3);
      demo!.setOptions(base);
      expect(upload).toHaveBeenCalledTimes(2);
      expect(events).toEqual(['extract sweep 3']);
      release.resolve();
      await vi.waitFor(() => {
        expect(state.frameIndex).toBe(3);
        expect(row(state, 'online-map')).toBeUndefined();
      }, polls);
      expect(events).toEqual(['extract sweep 3', 'publish sweep 3', 'dispose map']);
      expect(onlineExtract).toHaveBeenCalledOnce();

      const odometryRead = vi.spyOn(OdometryStage.prototype, 'readStep');
      demo!.setOptions({
        ...base, features: {...base.features, onlineMap: 'odometry', occupancy: 'odometry'},
        layers: {...base.layers, onlineMapLines: true, onlineMapElevation: true}
      });
      await vi.waitFor(() => {
        expect(row(state, 'online-map')?.metrics[0].value).toBe('LiDAR odometry');
        expect(row(state, 'online-map')?.metrics[1].value).toBe('4');
        const view: SceneView = Reflect.get(demo!, 'scene');
        const deck = Reflect.get(view, 'deck');
        const layers: {id: string}[] = Reflect.get(deck, 'layerManager')?.getLayers() ?? [];
        expect(layers.some(layer => layer.id === 'online-map-elevation')).toBe(true);
        expect(layers.some(layer => layer.id === 'online-map-markings-and-curbs')).toBe(true);
      }, polls);
      expect(odometryRead).toHaveBeenCalledOnce();
    });
    expect(errors).toEqual([]);
  } finally {
    releaseSeek.resolve();
    release.resolve();
    demo?.destroy();
    vi.restoreAllMocks();
    root.remove();
  }
});

it.skipIf(!mirrorAvailable).each([
  {sequence: 'pausing with a queued enable', playback: true, frameIndex: 1},
  {sequence: 'reverting a pose change during the first readback', playback: false, frameIndex: 0}
])('extracts the first online map snapshot after $sequence', async ({playback, frameIndex}) => {
  const {root, scene, cameras} = fixture();
  const base: DemoOptions = {...options, features: {...options.features, occupancy: 'off', sceneFlow: 'off'}};
  const recorded: DemoOptions = {...base, features: {...base.features, onlineMap: 'recorded'}};
  const release = deferred();
  let state = INITIAL_STATE;
  let demo: Demo | undefined;
  try {
    demo = await Demo.create(scene, cameras, base, next => { state = next; });
    await vi.waitFor(() => expect(state.phase).toBe('running'), polls);
    const readDepth = PerceptionPipeline.prototype.readDepthMetrics;
    const read = vi.spyOn(PerceptionPipeline.prototype, 'readDepthMetrics').mockImplementationOnce(
      async function (this: PerceptionPipeline) {
        const result = await readDepth.call(this);
        await release.promise;
        return result;
      }
    );
    const extract = vi.spyOn(OnlineMapStage.prototype, 'extract');

    if (playback) demo.play();
    else demo.setOptions(recorded);
    await vi.waitFor(() => expect(read).toHaveBeenCalledOnce(), polls);
    expect(extract).not.toHaveBeenCalled();

    if (playback) {
      demo.setOptions(recorded);
      demo.pause();
    } else {
      demo.setOptions({...recorded, features: {...recorded.features, onlineMap: 'odometry'}});
      demo.setOptions(recorded);
    }
    release.resolve();

    await vi.waitFor(() => {
      expect(state.frameIndex).toBe(frameIndex);
      expect(state.playing).toBe(false);
      expect(row(state, 'online-map')?.metrics[0].value).toBe('Recorded');
      expect(row(state, 'online-map')?.metrics[1].value).toBe(String(frameIndex + 1));
    }, polls);
    expect(extract).toHaveBeenCalledOnce();
  } finally {
    release.resolve();
    demo?.destroy();
    vi.restoreAllMocks();
    root.remove();
  }
});

it.skipIf(!mirrorAvailable).each(['camera inset', 'lane record'])('cleans up on a startup failure in the %s', async failure => {
  const {root, scene, cameras} = fixture();
  const base: DemoOptions = {...options, features: {...options.features, occupancy: 'off', sceneFlow: 'off'}};
  let demo: Demo | undefined;
  try {
    const first = cameras[0].getContext('webgpu')!;
    const unconfigure = vi.spyOn(first, 'unconfigure');
    const finalizeScene = vi.spyOn(SceneView.prototype, 'destroy');
    if (failure === 'camera inset') {
      cameras[1].getContext('2d');
    } else {
      vi.spyOn(ArgoverseLog.prototype, 'loadMap').mockResolvedValueOnce({lane_segments: {broken: {}}});
    }
    const creation = Demo.create(scene, cameras, base, () => {}).then(created => {
      demo = created;
      return created;
    });
    await expect(creation).rejects.toThrow(failure === 'camera inset' ? 'Unable to configure a camera inset' : /map/);
    expect(unconfigure).toHaveBeenCalledOnce();
    expect(finalizeScene).toHaveBeenCalledTimes(failure === 'lane record' ? 1 : 0);
  } finally {
    demo?.destroy();
    vi.restoreAllMocks();
    root.remove();
  }
});

it.skipIf(!mirrorAvailable)('keeps the scene empty when reference tiles arrive after a failed frame', async () => {
  const {root, scene, cameras} = fixture();
  const base: DemoOptions = {
    ...options, layers: {...options.layers, reference: true},
    features: {...options.features, occupancy: 'off', sceneFlow: 'off'}
  };
  const reference = deferred<ReferenceCloud>();
  const cloud: ReferenceCloud = {
    pointCount: 1, positions: Float32Array.of(5, 0, 0),
    colors: Uint8Array.of(255, 255, 255, 255), source: 'test tiles'
  };
  vi.mocked(loadReferenceCloud).mockReturnValueOnce(reference.promise);
  let state = INITIAL_STATE;
  let demo: Demo | undefined;
  try {
    demo = await Demo.create(scene, cameras, base, next => { state = next; });
    const view: SceneView = Reflect.get(demo, 'scene');
    const deck: Deck<OrbitView> = Reflect.get(view, 'deck');
    const layers = () => Reflect.get(deck, 'layerManager').getLayers();
    await vi.waitFor(() => {
      expect(state.phase).toBe('running');
      expect(layers().length).toBeGreaterThan(0);
    }, polls);

    const upload = vi.spyOn(PerceptionPipeline.prototype, 'upload');
    const failure = new Error('Injected failure after upload');
    vi.spyOn(PerceptionPipeline.prototype, 'readDepthMetrics').mockRejectedValueOnce(failure);
    const reportError = vi.spyOn(console, 'error').mockImplementation(() => {});
    demo.seek(2);
    await vi.waitFor(() => expect(state.phase).toBe('failed'), polls);
    expect(reportError).toHaveBeenCalledWith(failure);
    expect(upload).toHaveBeenCalledOnce();
    expect(layers()).toEqual([]);

    reference.resolve(cloud);
    await vi.waitFor(() => expect(state.reference.status).toBe('ready'), polls);
    deck.redraw('test late reference');
    expect(deck.props.layers).toEqual([]);
    expect(layers()).toEqual([]);
  } finally {
    demo?.destroy();
    reference.resolve(cloud);
    vi.restoreAllMocks();
    root.remove();
  }
});
