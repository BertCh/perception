import {useEffect, useRef, useState} from 'react';
import {
  DEPTH_SOURCES,
  OVERLAY_KINDS,
  Demo,
  INITIAL_STATE,
  type DemoOptions,
  type DemoState,
  type DepthSource,
  type OverlayKind
} from './demo';
import {RING_CAMERA_NAMES} from './argoverse/log';
import type {FeatureOptions} from './feature-options';
import {formatSearch, readViewUrl, writeViewUrl, type SceneCamera} from './view-url';

/** Left-to-right order of the camera strip, as a panorama around the car. */
const STRIP_ORDER = [
  'ring_rear_left',
  'ring_side_left',
  'ring_front_left',
  'ring_front_center',
  'ring_front_right',
  'ring_side_right',
  'ring_rear_right'
];
const STRIP_LABELS: Record<string, string> = {
  ring_rear_left: 'Rear left',
  ring_side_left: 'Side left',
  ring_front_left: 'Front left',
  ring_front_center: 'Front',
  ring_front_right: 'Front right',
  ring_side_right: 'Side right',
  ring_rear_right: 'Rear right'
};

const SOURCE_LABELS: Record<DepthSource, string> = {
  lidar: 'LiDAR',
  camera: 'Cameras',
  fused: 'Fused',
  learned: 'Learned',
  'learned-lidar': 'Learned + LiDAR'
};
const POINT_LABELS: Record<DepthSource, string> = {
  lidar: 'LiDAR returns',
  camera: 'Camera depth points',
  fused: 'Fused depth points',
  learned: 'Learned depth points',
  'learned-lidar': 'Learned + LiDAR depth points'
};

const OVERLAY_LABELS: Record<OverlayKind, string> = {none: 'Off', depth: 'Depth', flow: 'Flow'};

const LAYER_LABELS: [keyof DemoOptions['layers'], string][] = [
  ['cloud', 'Point cloud'],
  ['map', 'Occupancy map'],
  ['boxes', 'Annotated boxes'],
  ['detections', 'Detected boxes and tracks'],
  ['lanes', 'Lane map'],
  ['drivable', 'Drivable area'],
  ['reference', 'Whole-log LiDAR map'],
  ['route', 'Route and driven path'],
  ['trajectory', 'Odometry and recorded trail'],
  ['flowField', 'Occupancy velocity'],
  ['occupancyForecast', 'Occupancy forecast'],
  ['onlineMapLines', 'Online map markings and curbs'],
  ['onlineMapElevation', 'Online map elevation']
];

const SCHEDULE_CHOICES = [['fixed', 'Fixed groups'], ['adaptive', 'Adaptive']] as const;
const BUDGET_CHOICES = [[1, '1'], [2, '2'], [3, '3']] as const;
const POSE_CHOICES = [['off', 'Off'], ['recorded', 'Recorded poses'], ['odometry', 'Odometry poses']] as const;
const FLOW_VIEW_CHOICES = [['fused', 'Fused'], ['lidar', 'LiDAR'], ['camera', 'Cameras']] as const;

function FeatureControl<Value extends string | number>({label, value, choices, onChange}: {
  label: string;
  value: Value;
  choices: readonly (readonly [Value, string])[];
  onChange: (value: Value) => void;
}) {
  return (
    <>
      <h2>{label}</h2>
      <div className="segmented feature-control" role="radiogroup" aria-label={label}>
        {choices.map(([choice, name]) => (
          <label key={choice}>
            <input
              type="radio"
              name={label}
              checked={value === choice}
              onChange={() => onChange(choice)}
            />
            <span>{name}</span>
          </label>
        ))}
      </div>
    </>
  );
}

export default function App() {
  const sceneCanvas = useRef<HTMLCanvasElement>(null);
  const cameraCanvases = useRef<(HTMLCanvasElement | null)[]>([]);
  const demo = useRef<Demo | null>(null);
  const [state, setState] = useState<DemoState>(INITIAL_STATE);
  const [initial] = useState(() => readViewUrl(new URLSearchParams(location.search)));
  const [options, setOptions] = useState<DemoOptions>(initial.options);
  const latestOptions = useRef(options);
  // The frame the URL names until the first frame is up, then the paused frame; playback leaves it alone.
  const urlFrame = useRef(initial.frame);
  const camera = useRef<SceneCamera>(initial.camera);
  const cameraWrite = useRef(0);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const scene = sceneCanvas.current;
    const cameras = cameraCanvases.current.filter(canvas => canvas !== null);
    if (!scene || cameras.length !== RING_CAMERA_NAMES.length) return;
    let disposed = false;
    const onCamera = (next: SceneCamera) => {
      camera.current = next;
      // Dragging fires per pointer move; write the URL once the camera settles.
      clearTimeout(cameraWrite.current);
      cameraWrite.current = window.setTimeout(writeUrl, 300);
    };
    Demo.create(scene, cameras, latestOptions.current, next => {
      if (!disposed) setState(next);
    }, {...initial, onCamera}).then(
      created => {
        if (disposed) created.destroy();
        else {
          demo.current = created;
          created.setOptions(latestOptions.current);
        }
      },
      (error: unknown) => {
        console.error(error);
        if (!disposed) {
          setState({
            ...INITIAL_STATE,
            phase: 'failed',
            message: error instanceof Error ? error.message : String(error)
          });
        }
      }
    );
    return () => {
      disposed = true;
      clearTimeout(cameraWrite.current);
      demo.current?.destroy();
      demo.current = null;
    };
  }, [initial]);

  // Changes apply to the latest options, not the ones captured by the last render, so that two
  // changes in one tick both land.
  function update(change: (current: DemoOptions) => DemoOptions) {
    const next = change(latestOptions.current);
    latestOptions.current = next;
    setOptions(next);
    demo.current?.setOptions(next);
  }

  function updateFeature<Key extends keyof FeatureOptions>(key: Key, value: FeatureOptions[Key]) {
    update(current => ({...current, features: {...current.features, [key]: value}}));
  }

  function updateLayer(key: keyof DemoOptions['layers'], checked: boolean) {
    update(current => ({...current, layers: {...current.layers, [key]: checked}}));
  }

  function shareUrl(frame = urlFrame.current): URL {
    const url = new URL(location.href);
    const params = new URLSearchParams(url.search);
    writeViewUrl(params, {options: latestOptions.current, frame, camera: camera.current});
    url.search = formatSearch(params);
    return url;
  }

  function writeUrl() {
    const url = shareUrl();
    if (url.href !== location.href) history.replaceState(history.state, '', url);
  }

  async function copyLink() {
    const url = shareUrl(ready ? state.frameIndex : urlFrame.current);
    try {
      await navigator.clipboard.writeText(url.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch (error) {
      console.warn('Could not copy the link', error);
    }
  }

  const ready = state.phase === 'running';
  useEffect(() => {
    if (ready && !state.playing) urlFrame.current = state.frameIndex;
    writeUrl();
    // writeUrl reads the latest options and camera from refs.
  }, [options, ready, state.playing, state.frameIndex]);

  // A link may name a learned source on a browser that could not load the weights.
  useEffect(() => {
    if (ready && !state.learnedAvailable && latestOptions.current.source.startsWith('learned')) {
      update(current => ({...current, source: 'lidar'}));
    }
  }, [ready, state.learnedAvailable]);

  const {features} = options;
  return (
    <div className="app">
      <header className="masthead">
        <h1>Perception</h1>
        <p>Argoverse 2 · Pittsburgh · seven ring cameras and LiDAR · luma.gl toolkit on WebGPU</p>
        <span className={`status status-${state.phase}`}>
          {state.phase === 'running'
            ? state.mapComplete === false
              ? 'Map incomplete'
              : 'WebGPU'
            : state.message}
        </span>
      </header>

      <section className="strip" aria-label="Ring cameras">
        {STRIP_ORDER.map(name => {
          const index = RING_CAMERA_NAMES.indexOf(name as (typeof RING_CAMERA_NAMES)[number]);
          return (
            <figure key={name} className={name === 'ring_front_center' ? 'feed portrait' : 'feed'}>
              <canvas
                ref={canvas => {
                  cameraCanvases.current[index] = canvas;
                }}
              />
              <figcaption>{STRIP_LABELS[name]}</figcaption>
            </figure>
          );
        })}
      </section>

      <main className="stage">
        <canvas ref={sceneCanvas} className="scene" />

        <aside className="panel display" aria-label="Display">
          <h2>Scene built from</h2>
          <div className="segmented sources" role="radiogroup" aria-label="Scene built from">
            {DEPTH_SOURCES.map(source => (
              <button
                key={source}
                role="radio"
                aria-checked={options.source === source}
                className={options.source === source ? 'selected' : ''}
                disabled={source.startsWith('learned') && !state.learnedAvailable}
                title={
                  source === 'learned'
                    ? 'MoGe-2 depth per camera, scaled by motion stereo and neighbouring cameras. No LiDAR. Slow.'
                    : source === 'learned-lidar'
                      ? 'Prompt Depth Anything per camera, prompted with half the LiDAR returns and scored on the other half. Slow.'
                      : undefined
                }
                onClick={() => update(current => ({...current, source}))}
              >
                {SOURCE_LABELS[source]}
              </button>
            ))}
          </div>

          <h2>Drawn on cameras</h2>
          <div className="segmented" role="radiogroup" aria-label="Drawn on cameras">
            {OVERLAY_KINDS.map(overlay => (
              <button
                key={overlay}
                role="radio"
                aria-checked={options.overlay === overlay}
                className={options.overlay === overlay ? 'selected' : ''}
                onClick={() => update(current => ({...current, overlay}))}
              >
                {OVERLAY_LABELS[overlay]}
              </button>
            ))}
          </div>

          {state.learnedAvailable && (
            <FeatureControl label="Learned scheduling" value={features.schedule} choices={SCHEDULE_CHOICES}
              onChange={value => updateFeature('schedule', value)} />
          )}
          {state.learnedAvailable && features.schedule === 'adaptive' && (
            <FeatureControl label="Cameras per frame" value={features.k} choices={BUDGET_CHOICES}
              onChange={value => updateFeature('k', value)} />
          )}
          <FeatureControl label="Persistent occupancy" value={features.occupancy} choices={POSE_CHOICES}
            onChange={value => updateFeature('occupancy', value)} />
          <FeatureControl label="Scene flow" value={features.sceneFlow} choices={POSE_CHOICES}
            onChange={value => updateFeature('sceneFlow', value)} />
          {features.sceneFlow !== 'off' && (
            <FeatureControl label="Scene flow view" value={features.sceneFlowView} choices={FLOW_VIEW_CHOICES}
              onChange={value => updateFeature('sceneFlowView', value)} />
          )}

          <FeatureControl label="Online HD map" value={features.onlineMap} choices={POSE_CHOICES}
            onChange={value => updateFeature('onlineMap', value)} />

          <h2>Scene</h2>
          {LAYER_LABELS.filter(([key]) =>
            (features.occupancy !== 'off' || (key !== 'flowField' && key !== 'occupancyForecast')) &&
            (features.onlineMap !== 'off' || (key !== 'onlineMapLines' && key !== 'onlineMapElevation'))
          ).map(([key, label]) => (
            <label
              key={key}
              className="toggle"
              title={key === 'occupancyForecast' ? '1 s forecast in yellow · 2 s forecast in pink' : undefined}
            >
              <input
                type="checkbox"
                checked={options.layers[key]}
                onChange={event => updateLayer(key, event.target.checked)}
              />
              {label}
            </label>
          ))}
          <label
            className="toggle"
            title="Colour LiDAR returns by what the toolkit made of them: ground in brown, each tracked object in its own colour, everything else in grey. Only the LiDAR cloud has per-return labels."
          >
            <input
              type="checkbox"
              checked={options.labelColors}
              disabled={state.pointSource !== 'lidar'}
              onChange={event => update(current => ({...current, labelColors: event.target.checked}))}
            />
            Colour LiDAR by ground and object
          </label>
          <label className="toggle">
            <input
              type="checkbox"
              checked={options.follow}
              onChange={event => update(current => ({...current, follow: event.target.checked}))}
            />
            Follow the car
          </label>

          <dl className="readout">
            <div>
              <dt>Frame time</dt>
              <dd>{state.frameMilliseconds > 0 ? `${state.frameMilliseconds.toFixed(0)} ms` : '–'}</dd>
            </div>
            {state.stageTimes.map(time => (
              <div key={time.stage} className="stage-time">
                <dt>{time.stage}</dt>
                <dd>{time.milliseconds.toFixed(0)} ms</dd>
              </div>
            ))}
            <div>
              <dt>{POINT_LABELS[state.pointSource]}</dt>
              <dd>{ready ? state.pointCount.toLocaleString() : '–'}</dd>
            </div>
            <div>
              <dt>Annotated objects</dt>
              <dd>{ready ? state.objectCount : '–'}</dd>
            </div>
          </dl>
        </aside>

        {state.comparisons.length > 0 && (
          <aside className="panel comparisons" aria-label="Toolkit against Argoverse">
            <h2>Toolkit against Argoverse</h2>
            {state.comparisons.map(comparison => (
              <details key={comparison.id} className="comparison">
                <summary title={comparison.metrics[0]?.hint}>
                  <span className="headline">
                    <strong>{comparison.title}</strong>
                    <span>{comparison.metrics[0]?.value}</span>
                  </span>
                  <span className="sources">
                    <code>{comparison.toolkit}</code>
                    <span>vs {comparison.reference}</span>
                  </span>
                </summary>
                <dl className="readout">
                  {comparison.metrics.map(metric => (
                    <div key={metric.label} title={metric.hint}>
                      <dt>{metric.label}</dt>
                      <dd>{metric.value}</dd>
                    </div>
                  ))}
                </dl>
              </details>
            ))}
          </aside>
        )}

        {state.phase === 'failed' && <p className="failure">{state.message}</p>}
      </main>

      <footer className="transport">
        <button
          className="play"
          disabled={!ready}
          onClick={() => (state.playing ? demo.current?.pause() : demo.current?.play())}
        >
          {state.playing ? 'Pause' : 'Play'}
        </button>
        <input
          type="range"
          aria-label="Frame"
          min={0}
          max={Math.max(0, state.frameCount - 1)}
          value={state.frameIndex}
          disabled={!ready}
          onChange={event => demo.current?.seek(Number(event.target.value))}
        />
        <output>
          {state.seconds.toFixed(1)} s · frame {state.frameIndex + 1} of {state.frameCount}
        </output>
        <button
          className="share"
          title="Copy a link to this view: the display choices, the frame and the camera"
          onClick={() => void copyLink()}
        >
          {copied ? 'Copied' : 'Copy link'}
        </button>
        <small>{state.attribution}</small>
      </footer>
    </div>
  );
}
