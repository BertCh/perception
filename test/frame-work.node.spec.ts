import {describe, expect, it, vi} from 'vitest';
import {FrameWork, FeatureResource} from '../src/frame-work';
import {readFeatureOptions, writeFeatureOptions} from '../src/feature-options';
import {DEFAULT_OPTIONS, DEFAULT_SCENE_CAMERA, formatSearch, readViewUrl, writeViewUrl} from '../src/view-url';

function defer() {
  let resolve!: () => void;
  const promise = new Promise<void>(done => { resolve = done; });
  return {resolve, promise};
}

function setup() {
  type Options = {source: string; pose: 'off' | 'recorded' | 'odometry'};
  const initial: Options = {source: 'lidar', pose: 'off'};
  let playing = false;
  let displayed = 4;
  const events: unknown[] = [];
  const readback = defer();
  const fail = vi.fn();
  const work = new FrameWork(initial, {
    displayedFrame: () => displayed,
    playing: () => playing,
    stopped: () => false,
    settingsChanged: (a, b) => a.pose !== b.pose,
    keepSettings: (a, b) => ({...b, pose: a.pose}),
    configure: (_a, b) => events.push(['configure', b.pose]),
    showOptions: async (a, b) => {
      if (a.source !== b.source) events.push(['show', displayed, b.source, b.pose]);
    },
    step: async ({frameIndex}, options, invalidated) => {
      events.push(['upload', frameIndex, options.source, options.pose, invalidated]);
      if (frameIndex === 5 && !invalidated) await readback.promise;
      displayed = frameIndex;
      events.push(['publish', frameIndex, options.source, options.pose]);
    },
    fail
  });
  return {work, readback, events, fail, play: () => { playing = true; }};
}

describe('frame and options handoff', () => {
  it('finishes the captured frame, applies the latest paused change as a restart, then uploads', async () => {
    const {work, readback, events, fail} = setup();
    const frame = work.request(5);
    await work.setOptions({source: 'camera', pose: 'recorded'});
    await work.setOptions({source: 'learned', pose: 'odometry'});
    await work.request(6);
    expect(events).toEqual([['upload', 5, 'lidar', 'off', false]]);
    readback.resolve();
    await frame;
    expect(fail).not.toHaveBeenCalled();
    expect(events).toEqual([
      ['upload', 5, 'lidar', 'off', false],
      ['publish', 5, 'lidar', 'off'],
      ['configure', 'odometry'],
      ['upload', 5, 'learned', 'odometry', true],
      ['publish', 5, 'learned', 'odometry'],
      ['upload', 6, 'learned', 'odometry', false],
      ['publish', 6, 'learned', 'odometry']
    ]);
  });

  it('applies a playback setting at the next upload after showing the pending source', async () => {
    const {work, readback, events, play} = setup();
    play();
    const frame = work.request(5);
    await work.setOptions({source: 'camera', pose: 'recorded'});
    await work.setOptions({source: 'learned', pose: 'odometry'});
    await work.request(6);
    readback.resolve();
    await frame;
    expect(events).toEqual([
      ['upload', 5, 'lidar', 'off', false],
      ['publish', 5, 'lidar', 'off'],
      ['show', 5, 'learned', 'off'],
      ['configure', 'odometry'],
      ['upload', 6, 'learned', 'odometry', true],
      ['publish', 6, 'learned', 'odometry']
    ]);
  });

  it('allocates at most one resource, reuses an equal key and frees each allocation once', () => {
    let serial = 0;
    const live = new Set<number>();
    const allocate = vi.fn((mode: string) => {
      expect(live.size).toBe(0);
      const allocation = {mode, serial: ++serial};
      live.add(allocation.serial);
      return allocation;
    });
    const dispose = vi.fn(({serial}: {serial: number}) => {
      expect(live.delete(serial)).toBe(true);
    });
    const slot = new FeatureResource(allocate, dispose);
    expect(slot.value).toBeNull();
    slot.set('recorded');
    const first = slot.value;
    slot.set('recorded');
    expect(slot.value).toBe(first);
    slot.set(null);
    slot.set(null);
    slot.set('recorded');
    expect(slot.value).not.toBe(first);
    slot.set('odometry');
    slot.set(null);
    expect(allocate.mock.calls.map(([key]) => key)).toEqual(['recorded', 'recorded', 'odometry']);
    expect(dispose).toHaveBeenCalledTimes(3);
    expect(live.size).toBe(0);
  });
});

describe('feature URL settings', () => {
  it('uses URL values at startup and updates only the named feature group', () => {
    const params = new URLSearchParams('schedule=adaptive&k=3&occupancy=recorded&sceneFlow=odometry&sceneFlowView=lidar&onlineMap=recorded&profile&groups=1&tokens=500&log=abc');
    const initial = readFeatureOptions(params);
    expect(initial).toEqual({schedule: 'adaptive', k: 3, occupancy: 'recorded', sceneFlow: 'odometry', sceneFlowView: 'lidar', onlineMap: 'recorded'});
    writeFeatureOptions(params, {...initial, k: 2}, 'schedule');
    expect(params.has('k')).toBe(false);
    writeFeatureOptions(params, {...initial, occupancy: 'off'}, 'occupancy');
    expect(params.has('occupancy')).toBe(false);
    expect(params.get('sceneFlowView')).toBe('lidar');
    writeFeatureOptions(params, {...initial, sceneFlowView: 'fused'}, 'sceneFlow');
    expect(params.has('sceneFlowView')).toBe(false);
    expect(params.get('sceneFlow')).toBe('odometry');
    writeFeatureOptions(params, {...initial, schedule: 'fixed'}, 'schedule');
    writeFeatureOptions(params, {...initial, sceneFlow: 'off'}, 'sceneFlow');
    writeFeatureOptions(params, {...initial, onlineMap: 'off'}, 'onlineMap');
    expect(Object.fromEntries(params)).toEqual({profile: '', groups: '1', tokens: '500', log: 'abc'});
  });
});

describe('shareable view URL', () => {
  const unrelated = 'tokens=400&profile&groups=4&log=abc';

  it('keeps the original layer flags working', () => {
    const {options} = readViewUrl(new URLSearchParams('occupancy=recorded&occupancyVelocity&onlineMapLines'));
    expect(options.layers).toEqual({...DEFAULT_OPTIONS.layers, flowField: true, onlineMapLines: true});
    expect(options.features.occupancy).toBe('recorded');
  });

  it('writes nothing for the defaults and leaves unrelated parameters alone', () => {
    const params = new URLSearchParams(unrelated);
    const view = readViewUrl(params);
    expect(view).toEqual({
      options: {...DEFAULT_OPTIONS, features: readFeatureOptions(new URLSearchParams())},
      frame: 0,
      camera: DEFAULT_SCENE_CAMERA
    });
    writeViewUrl(params, view);
    expect(params.toString()).toBe(new URLSearchParams(unrelated).toString());
  });

  it('round-trips every display choice, the frame and a parked camera', () => {
    const params = new URLSearchParams(unrelated);
    const view = {
      options: {
        source: 'fused' as const,
        overlay: 'flow' as const,
        labelColors: true,
        follow: false,
        layers: {...DEFAULT_OPTIONS.layers, cloud: false, map: false, reference: true, occupancyForecast: true},
        features: {...readFeatureOptions(new URLSearchParams()), schedule: 'adaptive' as const, k: 3 as const, sceneFlow: 'odometry' as const}
      },
      frame: 41,
      camera: {orbit: -95.04, pitch: 61.2, zoom: 4.123, target: [12.34, -5.66, 0.04] as [number, number, number]}
    };
    writeViewUrl(params, view);
    expect(Object.fromEntries(params)).toMatchObject({
      source: 'fused', overlay: 'flow', labelColors: '', follow: '0', cloud: '0', occupancyMap: '0',
      referenceMap: '', occupancyForecast: '', schedule: 'adaptive', k: '3', sceneFlow: 'odometry',
      frame: '42', camera: '-95,61.2,4.12,12.3,-5.7,0', tokens: '400', profile: '', groups: '4', log: 'abc'
    });
    expect(readViewUrl(new URLSearchParams(params.toString()))).toEqual({
      ...view,
      camera: {orbit: -95, pitch: 61.2, zoom: 4.12, target: [12.3, -5.7, 0]}
    });
  });

  it('formats a readable query that parses back to the same parameters', () => {
    const params = new URLSearchParams('camera=-40,60,4.5&cloud=0&referenceMap&log=a b');
    expect(formatSearch(params)).toBe('?camera=-40,60,4.5&cloud=0&referenceMap&log=a+b');
    expect(Object.fromEntries(new URLSearchParams(formatSearch(params)))).toEqual(Object.fromEntries(params));
    expect(formatSearch(new URLSearchParams())).toBe('');
  });

  it('drops the camera target while following, and ignores values it cannot read', () => {
    const params = new URLSearchParams('camera=10,20,30,1,2,3&source=sonar&overlay=x&frame=-4');
    const view = readViewUrl(params);
    expect(view.camera).toEqual({orbit: 10, pitch: 20, zoom: 8, target: null});
    expect(view.options.source).toBe(DEFAULT_OPTIONS.source);
    expect(view.options.overlay).toBe(DEFAULT_OPTIONS.overlay);
    expect(view.frame).toBe(0);
    expect(readViewUrl(new URLSearchParams('camera=1,2')).camera).toEqual(DEFAULT_SCENE_CAMERA);
  });
});

it('publishes a resident extraction before applying Off and a queued seek', async () => {
  const gate = defer();
  const events: string[] = [];
  let extractOnPause = true;
  const slot = new FeatureResource(() => ({}), () => events.push('destroy map'));
  slot.set(true);
  const work = new FrameWork<'recorded' | 'off'>('recorded', {
    displayedFrame: () => 4,
    playing: () => false,
    stopped: () => false,
    settingsChanged: (previous, next) => previous !== next,
    keepSettings: previous => previous,
    configure: (_previous, next) => slot.set(next === 'off' ? null : true),
    showOptions: async () => {},
    step: async ({frameIndex}, mode) => { events.push(`upload ${frameIndex} ${mode}`); },
    settled: () => {
      if (!extractOnPause) return;
      extractOnPause = false;
      events.push('extract 4');
      return gate.promise.then(() => { events.push('publish snapshot 4'); });
    },
    fail: error => { throw error; }
  });
  const extraction = work.flush();
  await work.request(20, true);
  await work.setOptions('off');
  expect(events).toEqual(['extract 4']);
  expect(slot.value).not.toBeNull();
  gate.resolve();
  await extraction;
  expect(events).toEqual([
    'extract 4', 'publish snapshot 4', 'destroy map', 'upload 4 off', 'upload 20 off'
  ]);
});
