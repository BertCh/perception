// Frame loop: loads synchronized sensor frames, runs the resident pipeline and presents it.

import {luma} from '@luma.gl/core';
import {invertPoseRecord, transformPosePoint} from '@luma-contributors/analysis/analysis-core';
import {webgpuAdapter, WebGPUDevice} from '@luma.gl/core/webgpu';
import {ArgoverseLog, type Pose} from './argoverse/log';
import {getDrivableOutlines, getMapLines, type MapLine} from './argoverse/hd-map';
import {loadReferenceCloud} from './argoverse/reference-tiles';
import {
  getDepthComparison,
  getFlowComparison,
  getFusionComparison,
  getLearnedComparison,
  getObjectComparison,
  getObstacleComparison,
  getOccupancyComparison,
  getOdometryComparison,
  getRouteComparison,
  type Comparison
} from './comparisons';
import {
  PerceptionPipeline,
  type DepthMetrics,
  type FrameInputs,
  type MapColumns,
  type MapStatus
} from './perception/pipeline';
import {makeRig, type RigCamera} from './perception/rig';
import {Presenter, type CameraOverlay} from './view/present';
import {DrivableStage, type DrivableSummary} from './stages/drivable';
import {OccupiedObjectsStage, type OccupiedObjectsSummary} from './stages/occupied-objects';
import {RouteStage, scoreRoute, type Route, type RouteScore} from './stages/route';
import {DepthCloudStage} from './stages/depth-cloud';
import {FlowStage, type FlowSummary} from './stages/flow';
import {FusionStage, type FusionSummary} from './stages/fusion';
import {LearnedDepthStage, loadMoGeWeights, type MoGeWeights} from './stages/learned-depth';
import {loadPromptDepthWeights, PromptDepthStage, type PromptDepthWeights} from './stages/prompt-depth';
import {LearnedSourceStage, type LearnedCameraSummary} from './stages/learned-source';
import {ObjectStage, type DetectedBox, type ObjectSummary} from './stages/objects';
import {PointLabelStage} from './stages/point-labels';
import {OdometryStage, type OdometryStep} from './stages/odometry';
import {scoreTrajectory, type TrajectoryScore} from './stages/odometry-trajectory';
import {SceneView, type SceneCloud, type SceneLayers, type ScenePaths} from './view/scene-view';

export const DEFAULT_LOG_ID = '02678d04-cc9f-3148-9f95-1ba66347dff9';
/** Sweeps arrive at 10 Hz. */
const FRAME_MILLISECONDS = 100;
/** How far ahead the route's goal is taken from the recorded trajectory, in 100 ms pose steps. */
const ROUTE_HORIZON_STEPS = 50;
/** The goal stays this far inside the bird's-eye grid, whose half width is 48 m. */
const ROUTE_GOAL_REACH = 42;
/** Frames decoded ahead of the play head. */
const PREFETCH_FRAMES = 4;

export type {Comparison};

/**
 * Which depth builds the scene: LiDAR returns, motion stereo on the ring cameras alone, the two
 * fused, or a learned model (MoGe-2) on each camera image, scaled by motion stereo.
 */
export type DepthSource = 'lidar' | 'camera' | 'fused' | LearnedKind;
export const DEPTH_SOURCES: readonly DepthSource[] = ['lidar', 'camera', 'fused', 'learned', 'learned-lidar'];
/**
 * The learned sources share one MoGe-2 run and differ in what fixes its scale: motion stereo
 * (camera-only), or half of the LiDAR returns, the other half scoring it.
 */
export type LearnedKind = 'learned' | 'learned-lidar';
export const LEARNED_KINDS: readonly LearnedKind[] = ['learned', 'learned-lidar'];
const isLearned = (source: DepthSource): source is LearnedKind => source === 'learned' || source === 'learned-lidar';
type LearnedReadout = {cameras: LearnedCameraSummary[]; coverage: number};
type LearnedWeights = {moge: MoGeWeights; prompt: PromptDepthWeights | null};
/** MoGe-2 encoder tokens per camera image; `?tokens=` overrides. The working images hold ~250 patches. */
const LEARNED_TOKEN_BUDGET = 400;
/**
 * Camera groups for playback, by number of groups: one group is estimated per frame and the
 * others are carried forward by the ego motion. Groups alternate around the ring (front, front
 * right, side right, rear right, rear left, side left, front left), so every overlap has a fresh
 * camera on at least one side. Indices follow RING_CAMERA_NAMES.
 */
const LEARNED_GROUPS: Record<number, number[][]> = {
  1: [[0, 1, 2, 3, 4, 5, 6]],
  2: [[0, 4, 5, 1], [2, 6, 3]],
  3: [[0, 6, 1], [2, 5], [4, 3]],
  4: [[0, 5], [2, 3], [4, 1], [6]]
};
const DEFAULT_LEARNED_GROUP_COUNT = 3;

/** What one depth source made of a frame, read back once and kept for display. */
type SourceResults = {
  status: MapStatus;
  drivable: DrivableSummary;
  objects: OccupiedObjectsSummary;
  route: Route;
  score: RouteScore | null;
};

type FrameResults = {
  driven: [number, number][];
  depth: DepthMetrics[];
  /** Points in each source's cloud. */
  pointCounts: Record<DepthSource, number>;
  /** Results of the sources computed for this frame: the one on display, and any shown since. */
  sources: Partial<Record<DepthSource, SourceResults>>;
  fusion: FusionSummary;
  /** Learned depth per camera and anchor, or null when it has not run since the last seek. */
  learned: Record<LearnedKind, LearnedReadout | null>;
  objects: ObjectSummary;
  detections: DetectedBox[];
  /** Track identity switches since the last seek. */
  identitySwitches: number;
  odometryStep: OdometryStep | null;
  /** Chained odometry since the last seek, scored against the log's poses. */
  trajectory: TrajectoryScore;
  recordedTrail: Pose[];
  /** Image motion, or null while the flow overlay is off: the stage then does not run. */
  flow: FlowSummary | null;
};

/** What is drawn over the camera strip. */
export type OverlayKind = 'none' | 'depth' | 'flow';
export const OVERLAY_KINDS: readonly OverlayKind[] = ['none', 'depth', 'flow'];

export type DemoOptions = {
  source: DepthSource;
  /**
   * Colour LiDAR returns by what the object stage made of them (ground, object instance, other)
   * instead of by the camera that sees them. Only the LiDAR cloud has per-return labels.
   */
  labelColors: boolean;
  overlay: OverlayKind;
  layers: SceneLayers;
  follow: boolean;
};

export type DemoState = {
  phase: 'starting' | 'running' | 'failed';
  message: string;
  attribution: string;
  cameras: {name: string; label: string; portrait: boolean}[];
  frameIndex: number;
  frameCount: number;
  seconds: number;
  playing: boolean;
  source: DepthSource;
  /** Points in the scene's live cloud: LiDAR returns, or pixels the cameras found depth for. */
  pointCount: number;
  objectCount: number;
  /** Whether the bird's-eye fusion certified the last frame, or null before the first read. */
  mapComplete: boolean | null;
  comparisons: Comparison[];
  /** Wall time of the last frame, from upload to results read back. */
  frameMilliseconds: number;
  /**
   * With `?profile` in the URL: GPU time per stage, measured by waiting for the queue after each
   * one. That serialises the frame, so profiled playback is slower than normal playback.
   */
  stageTimes: {stage: string; milliseconds: number}[];
  /** The hosted whole-log reference map: point count once loaded, or why it is missing. */
  reference: {status: 'loading' | 'ready' | 'unavailable'; pointCount: number; detail: string};
  /** Whether the MoGe-2 weights are in the mirror, so the learned source can run. */
  learnedAvailable: boolean;
};

export const INITIAL_STATE: DemoState = {
  phase: 'starting',
  message: 'Starting…',
  attribution: '',
  cameras: [],
  frameIndex: 0,
  frameCount: 0,
  seconds: 0,
  playing: false,
  source: 'lidar',
  pointCount: 0,
  objectCount: 0,
  mapComplete: null,
  comparisons: [],
  frameMilliseconds: 0,
  stageTimes: [],
  reference: {status: 'loading', pointCount: 0, detail: ''},
  learnedAvailable: false
};

export class Demo {
  private readonly device: WebGPUDevice;
  private readonly log: ArgoverseLog;
  private readonly rig: RigCamera[];
  private readonly pipeline: PerceptionPipeline;
  private readonly drivable: DrivableStage;
  private readonly occupiedObjects: OccupiedObjectsStage;
  private readonly routes: Record<DepthSource, RouteStage>;
  private readonly fusion: FusionStage;
  private readonly objects: ObjectStage;
  private readonly pointLabels: PointLabelStage;
  private readonly cameraCloud: DepthCloudStage;
  private readonly fusedCloud: DepthCloudStage;
  private readonly learned: {
    depth: LearnedDepthStage;
    /** PromptDA-S prompted with the fit half of the LiDAR, when its weights are in the mirror. */
    prompt: PromptDepthStage | null;
    variants: Record<LearnedKind, {source: LearnedSourceStage; cloud: DepthCloudStage}>;
  } | null;
  /** The frame the learned depth was last estimated for, and the camera group estimated then. */
  private learnedFrame = Number.NaN;
  /** The same for PromptDA, which keeps its own estimates and groups. */
  private promptFrame = Number.NaN;
  private promptGroup = 0;
  /** The frame image flow last ran on. */
  private flowFrame = Number.NaN;
  private learnedGroup = 0;
  /** Last learned readouts, kept while another source is on display. */
  private learnedResults: Record<LearnedKind, LearnedReadout | null> = {learned: null, 'learned-lidar': null};
  private identitySwitches = 0;
  private readonly profile = new URLSearchParams(location.search).has('profile');
  private readonly odometry: OdometryStage;
  private readonly flow: FlowStage;
  /** Sweep-to-sweep motion since the last seek, and the log's pose at each of those sweeps. */
  private trail: {steps: (Pose | null)[]; recorded: Pose[]} = {steps: [], recorded: []};
  private readonly presenter: Presenter;
  private readonly scene: SceneView;
  private readonly onState: (state: DemoState) => void;
  private readonly frames = new Map<number, Promise<FrameInputs>>();

  private state: DemoState;
  private options: DemoOptions;
  private current?: FrameInputs;
  private results: FrameResults | null = null;
  private busy = false;
  private requested: number | null = null;
  private lastAdvance = 0;
  private animation = 0;
  private destroyed = false;

  static async create(
    sceneCanvas: HTMLCanvasElement,
    cameraCanvases: HTMLCanvasElement[],
    options: DemoOptions,
    onState: (state: DemoState) => void
  ): Promise<Demo> {
    onState({...INITIAL_STATE, message: 'Opening the Argoverse 2 log…'});
    const logId = new URLSearchParams(location.search).get('log') ?? DEFAULT_LOG_ID;
    const log = await ArgoverseLog.open(`${import.meta.env.BASE_URL}data/av2/${logId}`);
    const rig = makeRig(log);

    const device = await luma.createDevice({
      type: 'webgpu',
      adapters: [webgpuAdapter],
      createCanvasContext: {canvas: sceneCanvas}
    });
    if (!(device instanceof WebGPUDevice)) {
      device.destroy();
      throw new Error('This demo needs a browser with WebGPU.');
    }
    try {
      const map = await log.loadMap();
      const drivableOutlines = getDrivableOutlines(map, log.localOrigin);
      onState({...INITIAL_STATE, message: 'Loading MoGe-2 and PromptDA weights…'});
      const [moge, prompt] = await Promise.all([
        loadMoGeWeights().catch((error: unknown) => {
          console.warn('MoGe-2 weights unavailable; the learned sources are off', error);
          return null;
        }),
        loadPromptDepthWeights().catch((error: unknown) => {
          console.warn('PromptDA weights unavailable; Learned + LiDAR scales MoGe-2 instead', error);
          return null;
        })
      ]);
      const weights = moge ? {moge, prompt} : null;
      const demo = new Demo(
        device,
        log,
        rig,
        weights,
        sceneCanvas,
        cameraCanvases,
        drivableOutlines,
        options,
        onState
      );
      demo.scene.setLanes(getMapLines(map, log.localOrigin));
      demo.scene.setDrivableOutlines(drivableOutlines);
      demo.start();
      demo.loadReference();
      return demo;
    } catch (error) {
      device.destroy();
      throw error;
    }
  }

  private constructor(
    device: WebGPUDevice,
    log: ArgoverseLog,
    rig: RigCamera[],
    weights: LearnedWeights | null,
    sceneCanvas: HTMLCanvasElement,
    cameraCanvases: HTMLCanvasElement[],
    drivableOutlines: readonly MapLine[],
    options: DemoOptions,
    onState: (state: DemoState) => void
  ) {
    this.device = device;
    this.log = log;
    this.rig = rig;
    this.options = options;
    this.onState = onState;
    this.pipeline = new PerceptionPipeline(device, rig);
    const {columns} = this.pipeline;
    this.fusion = new FusionStage(device, {rig, ...columns, placement: columns});
    this.learned = weights ? this.buildLearned(weights) : null;
    const maps = DEPTH_SOURCES.map(id => ({id, map: this.getMap(id)}));
    this.drivable = new DrivableStage(device, columns.frameTable, drivableOutlines, maps);
    this.occupiedObjects = new OccupiedObjectsStage(device, this.drivable.drivable, maps);
    // Argoverse annotates objects near the drivable area, so detections are scored there.
    this.objects = new ObjectStage(device, columns, {regionOfInterest: this.drivable.drivable});
    this.pointLabels = new PointLabelStage(device, {
      pointCount: columns.pointCount,
      groundMask: this.objects.groundMask,
      pointDetections: this.objects.pointDetections,
      boxTrackIds: this.objects.boxTrackIds
    });
    this.routes = {
      lidar: new RouteStage(device, this.pipeline.lidarMap),
      camera: new RouteStage(device, this.pipeline.cameraMap),
      fused: new RouteStage(device, this.fusion.map),
      learned: new RouteStage(device, this.getMap('learned')),
      'learned-lidar': new RouteStage(device, this.getMap('learned-lidar'))
    };
    const cloudInputs = {
      rig,
      intrinsics: columns.intrinsics,
      cameraToRig: columns.cameraToRig,
      frameTable: columns.frameTable,
      rgb: columns.rgb
    };
    this.cameraCloud = new DepthCloudStage(device, 'camera', {
      ...cloudInputs,
      depth: columns.cameraDepth,
      validity: columns.cameraDepthValidity
    });
    this.fusedCloud = new DepthCloudStage(device, 'fused', {
      ...cloudInputs,
      depth: this.fusion.depth,
      validity: this.fusion.validity
    });
    this.odometry = new OdometryStage(device, columns);
    this.flow = new FlowStage(device, columns, rig);
    this.presenter = new Presenter(device, this.pipeline, cameraCanvases);
    this.scene = new SceneView(device, sceneCanvas, this.pipeline, this.presenter.mapTexture);
    this.scene.setFollow(options.follow);
    this.state = {
      ...INITIAL_STATE,
      message: 'Loading the first frame…',
      attribution: `${log.manifest.attribution} · ${log.manifest.license}`,
      cameras: rig.map(camera => ({
        name: camera.name,
        label: camera.label,
        portrait: camera.height > camera.width
      })),
      frameCount: log.sweepCount,
      learnedAvailable: this.learned !== null
    };
  }

  private buildLearned(weights: LearnedWeights) {
    const {columns} = this.pipeline;
    const search = new URLSearchParams(location.search);
    const tokens = Number(search.get('tokens')) || LEARNED_TOKEN_BUDGET;
    const groups = LEARNED_GROUPS[Number(search.get('groups'))] ?? LEARNED_GROUPS[DEFAULT_LEARNED_GROUP_COUNT];
    const depth = new LearnedDepthStage(
      this.device,
      'learned',
      {rig: this.rig, rgb: columns.rgb, placement: {cameraTable: columns.cameraTable, frameTable: columns.frameTable}},
      weights.moge,
      {tokenBudget: tokens, cameraGroups: groups}
    );
    // PromptDA reads the fusion stage's fit half of the LiDAR as its prompt; the other half scores.
    const prompt = weights.prompt
      ? new PromptDepthStage(
          this.device,
          'prompt-lidar',
          {
            rig: this.rig,
            rgb: columns.rgb,
            promptDepth: columns.lidarDepth,
            promptValidity: this.fusion.fitValidity,
            placement: {cameraTable: columns.cameraTable, frameTable: columns.frameTable}
          },
          weights.prompt,
          // PromptDA gives every pixel a depth; the filter drops sky and canopy the prompt does not
          // reach. Its camera groups follow MoGe-2's, and carried cameras are corrected by the
          // current prompt.
          {surfaceFilter: true, cameraGroups: groups}
        )
      : null;
    const inputs = {
      rig: this.rig,
      learnedDepth: depth.depth,
      learnedValidity: depth.validity,
      cameraDepth: columns.cameraDepth,
      cameraDepthValidity: columns.cameraDepthValidity,
      lidarDepth: columns.lidarDepth,
      lidarValidity: columns.lidarValidity,
      cameraTable: columns.cameraTable,
      placement: columns
    };
    const makeVariant = (kind: LearnedKind, source: LearnedSourceStage) => ({
      source,
      cloud: new DepthCloudStage(this.device, kind, {
        rig: this.rig,
        intrinsics: columns.intrinsics,
        cameraToRig: columns.cameraToRig,
        frameTable: columns.frameTable,
        rgb: columns.rgb,
        depth: source.depth,
        validity: source.validity
      })
    });
    return {
      depth,
      prompt,
      variants: {
        learned: makeVariant('learned', new LearnedSourceStage(this.device, inputs, undefined, 'learned')),
        // The fusion stage's split: one half of the returns fits, the other scores.
        'learned-lidar': makeVariant(
          'learned-lidar',
          new LearnedSourceStage(
            this.device,
            {
              ...inputs,
              // PromptDA is metric from its prompt already; the scale stage then only trims
              // what is left and adds the cross-camera votes.
              ...(prompt ? {learnedDepth: prompt.depth, learnedValidity: prompt.validity} : {}),
              anchor: {depth: columns.lidarDepth, validity: this.fusion.fitValidity},
              scoreValidity: this.fusion.heldOutValidity
            },
            undefined,
            'learned-lidar'
          )
        )
      }
    };
  }

  /**
   * Runs MoGe-2 and both learned variants on it. Following frames estimate one camera group each
   * and carry the rest forward; any other frame estimates every camera, since there is nothing
   * recent to carry.
   */
  private runLearnedStages(passes: number, frameIndex: number, kind: LearnedKind): void {
    const learned = this.learned!;
    // Only the model behind the source on display runs: each costs a few hundred milliseconds.
    if (kind === 'learned-lidar' && learned.prompt) {
      if (this.promptFrame === frameIndex - 1) {
        this.promptGroup = (this.promptGroup + 1) % learned.prompt.groupCount;
        learned.prompt.run(this.promptGroup);
      } else if (this.promptFrame !== frameIndex) {
        learned.prompt.runAll();
      }
      this.promptFrame = frameIndex;
      for (let pass = 0; pass < passes; pass++) learned.variants[kind].source.run();
      learned.variants[kind].cloud.run();
      return;
    }
    if (this.learnedFrame === frameIndex - 1) {
      this.learnedGroup = (this.learnedGroup + 1) % learned.depth.groupCount;
      learned.depth.run(this.learnedGroup);
    } else if (this.learnedFrame !== frameIndex) {
      learned.depth.runAll();
    }
    this.learnedFrame = frameIndex;
    const kinds = learned.prompt ? (['learned'] as const) : LEARNED_KINDS;
    for (const each of kinds) {
      for (let pass = 0; pass < passes; pass++) learned.variants[each].source.run();
      learned.variants[each].cloud.run();
    }
  }

  private async readLearned(): Promise<Record<LearnedKind, LearnedReadout>> {
    const learned = this.learned!;
    const entries = await Promise.all(
      LEARNED_KINDS.map(async kind => {
        const {source, cloud} = learned.variants[kind];
        const [cameras, summary] = await Promise.all([source.readSummary(), cloud.readSummary()]);
        return [kind, {cameras, coverage: summary.pointCount / cloud.pointCapacity, points: summary.pointCount}] as const;
      })
    );
    return Object.fromEntries(entries) as Record<LearnedKind, LearnedReadout & {points: number}>;
  }

  private start(): void {
    this.emit({});
    this.request(0);
    const tick = (now: number) => {
      if (this.destroyed) return;
      if (this.state.playing && !this.busy && now - this.lastAdvance >= FRAME_MILLISECONDS) {
        this.lastAdvance = now;
        this.request((this.state.frameIndex + 1) % this.log.sweepCount);
      }
      this.animation = requestAnimationFrame(tick);
    };
    this.animation = requestAnimationFrame(tick);
  }

  /** The reference map comes from the network, so the demo runs without it and adds it on arrival. */
  private loadReference(): void {
    loadReferenceCloud(this.log).then(
      cloud => {
        if (this.destroyed) return;
        this.scene.setReferenceCloud(cloud);
        this.emit({reference: {status: 'ready', pointCount: cloud.pointCount, detail: cloud.source}});
        if (!this.busy) this.present();
      },
      (error: unknown) => {
        if (this.destroyed) return;
        console.warn('Reference tiles unavailable', error);
        this.emit({
          reference: {
            status: 'unavailable',
            pointCount: 0,
            detail: error instanceof Error ? error.message : String(error)
          }
        });
      }
    );
  }

  play(): void {
    this.emit({playing: true});
  }

  pause(): void {
    this.emit({playing: false});
  }

  seek(frameIndex: number): void {
    const clamped = Math.max(0, Math.min(this.log.sweepCount - 1, Math.round(frameIndex)));
    this.request(clamped);
  }

  setOptions(options: DemoOptions): void {
    const sourceChanged = options.source !== this.options.source;
    this.options = options;
    this.scene.setFollow(options.follow);
    if (this.busy) return;
    this.present();
    // The learned source runs only while shown, so switching to it computes the frame on display.
    if (sourceChanged && isLearned(options.source) && this.learned && this.current) {
      this.busy = true;
      void this.runLearned()
        .catch((error: unknown) => console.error(error))
        .finally(() => {
          this.busy = false;
          const next = this.requested;
          this.requested = null;
          if (next !== null && !this.destroyed) this.request(next);
        });
      return;
    }
    // The other sources' depth and maps are computed every frame; only the route over the new map
    // and the readouts are missing.
    if (sourceChanged && this.current && this.results) {
      this.busy = true;
      void this.showSource(options.source)
        .catch((error: unknown) => console.error(error))
        .finally(() => {
          this.busy = false;
          const next = this.requested;
          this.requested = null;
          if (next !== null && !this.destroyed) this.request(next);
        });
    }
  }

  /** Runs the learned stages on the frame the pipeline holds now, then shows them. */
  private async runLearned(): Promise<void> {
    const results = this.results;
    if (!this.learned || !results) return;
    const kind = this.options.source as LearnedKind;
    const model = this.options.source === 'learned-lidar' && this.learned.prompt ? 'PromptDA' : 'MoGe-2';
    this.emit({message: `Running ${model} on seven cameras…`});
    // The cross-camera votes meet halfway each pass; during playback successive frames converge
    // them, so on a single frame a few passes do the same.
    this.runLearnedStages(4, this.state.frameIndex, this.options.source as LearnedKind);
    this.planRoute(kind, results.driven[results.driven.length - 1]);
    const [readouts, selected] = await Promise.all([this.readLearned(), this.readSource(kind, results.driven)]);
    if (this.destroyed) return;
    this.learnedResults = readouts;
    this.results = {
      ...results,
      learned: readouts,
      pointCounts: {
        ...results.pointCounts,
        learned: (readouts.learned as LearnedReadout & {points: number}).points,
        'learned-lidar': (readouts['learned-lidar'] as LearnedReadout & {points: number}).points
      },
      sources: {...results.sources, [kind]: selected}
    };
    this.present();
    this.emit({message: '', ...this.describe(this.results)});
  }

  private getMap(source: DepthSource): MapColumns {
    if (source === 'fused') return this.fusion.map;
    // Without weights the learned source cannot be selected; its consumers read the camera map.
    if (isLearned(source)) return this.learned?.variants[source].source.map ?? this.pipeline.cameraMap;
    return source === 'lidar' ? this.pipeline.lidarMap : this.pipeline.cameraMap;
  }

  destroy(): void {
    this.destroyed = true;
    cancelAnimationFrame(this.animation);
    for (const frame of this.frames.values()) void frame.then(closeFrame, () => undefined);
    this.frames.clear();
    this.scene.destroy();
    this.presenter.destroy();
    this.flow.destroy();
    this.odometry.destroy();
    this.fusedCloud.destroy();
    this.cameraCloud.destroy();
    for (const variant of Object.values(this.learned?.variants ?? {})) {
      variant.cloud.destroy();
      variant.source.destroy();
    }
    this.learned?.depth.destroy();
    this.learned?.prompt?.destroy();
    this.pointLabels.destroy();
    this.objects.destroy();
    this.fusion.destroy();
    for (const route of Object.values(this.routes)) route.destroy();
    this.occupiedObjects.destroy();
    this.drivable.destroy();
    this.pipeline.destroy();
    this.device.destroy();
  }

  private emit(change: Partial<DemoState>): void {
    this.state = {...this.state, ...change};
    this.onState(this.state);
  }

  /** Shows a frame, keeping only the latest request while one is in flight. */
  private request(frameIndex: number): void {
    if (this.busy) {
      this.requested = frameIndex;
      return;
    }
    this.busy = true;
    void this.step(frameIndex)
      .catch((error: unknown) => {
        if (this.destroyed) return;
        console.error(error);
        this.emit({
          phase: 'failed',
          playing: false,
          message: error instanceof Error ? error.message : String(error)
        });
      })
      .finally(() => {
        this.busy = false;
        const next = this.requested;
        this.requested = null;
        if (next !== null && !this.destroyed && this.state.phase !== 'failed') this.request(next);
      });
  }

  private async step(frameIndex: number): Promise<void> {
    const frame = await this.loadFrame(frameIndex);
    if (this.destroyed) return;
    // History kept on the GPU (bird's-eye stamps, the cameras' earlier frames) assumes consecutive
    // frames, so any step that is not the next frame clears it.
    const restarted = frameIndex !== this.state.frameIndex + 1 || this.trail.recorded.length === 0;
    if (restarted) {
      this.pipeline.reset();
      this.odometry.reset();
      this.flow.reset();
      this.fusion.reset();
      this.objects.reset();
      for (const variant of Object.values(this.learned?.variants ?? {})) variant.source.reset();
      this.learned?.depth.reset();
      this.learned?.prompt?.reset();
      this.learnedFrame = Number.NaN;
      this.promptFrame = Number.NaN;
      this.learnedResults = {learned: null, 'learned-lidar': null};
      this.identitySwitches = 0;
      this.trail = {steps: [], recorded: []};
    }
    const annotations = this.log.getAnnotations(frameIndex);
    const driven = this.getDrivenPath(frame.timestampNanoseconds);
    const goal = driven[driven.length - 1];
    const frameStart = performance.now();
    const stageTimes: DemoState['stageTimes'] = [];
    const submit = async (stage: string, work: () => void) => {
      const start = performance.now();
      work();
      if (!this.profile) return;
      await this.device.handle.queue.onSubmittedWorkDone();
      stageTimes.push({stage, milliseconds: performance.now() - start});
    };
    await submit('Rectify, LiDAR depth, camera depth, maps', () => {
      this.pipeline.upload(frame);
      this.pipeline.run();
    });
    await submit('Depth fusion and fused map', () => this.fusion.run());
    // MoGe-2 costs a few hundred milliseconds per camera, so it runs only while it is on display.
    const learnedRuns = isLearned(this.options.source) && this.learned !== null;
    if (learnedRuns) {
      await submit('Learned depth, scale, map and cloud', () =>
        this.runLearnedStages(1, frameIndex, this.options.source as LearnedKind)
      );
    }
    await submit('LiDAR odometry', () => this.odometry.run());
    // Image flow serves only its overlay and its row, so it runs only while the overlay is on. It
    // compares with the previous frame, so a gap in its run restarts it.
    const flowRuns = this.options.overlay === 'flow';
    if (flowRuns) {
      if (this.flowFrame !== frameIndex - 1) this.flow.reset();
      await submit('Image flow', () => this.flow.run());
      this.flowFrame = frameIndex;
    }
    await submit('Depth clouds', () => {
      this.cameraCloud.run();
      this.fusedCloud.run();
    });
    await submit('Drivable area and obstacles', () => {
      this.drivable.run();
      this.occupiedObjects.setAnnotations(annotations);
      this.occupiedObjects.run();
    });
    await submit('Objects and tracks', () => {
      this.objects.setAnnotations(annotations);
      this.objects.run();
      this.pointLabels.run();
    });
    // Only the route over the map on display is planned; a switch plans the other on demand.
    const {source} = this.options;
    await submit('Route', () => this.planRoute(source, goal));
    if (this.destroyed) return;
    this.prefetch(frameIndex);
    const readStart = performance.now();

    // Results are read before the frame is shown, so the scene and its numbers describe one frame.
    const [depth, cloud, selected, learnedReadouts, odometryStep, flow, fusion, objectFrame] =
      await Promise.all([
        this.pipeline.readDepthMetrics(),
        this.cameraCloud.readSummary(),
        this.readSource(source, driven),
        learnedRuns ? this.readLearned() : null,
        this.odometry.readStep(),
        flowRuns ? this.flow.readSummary() : null,
        this.fusion.readSummary(),
        // One staging copy for the summary and every box column.
        this.objects.readFrame()
      ]);
    if (this.destroyed) return;
    const {summary: objects, boxes: detections} = objectFrame;
    if (this.profile) {
      stageTimes.push({stage: 'Results read back', milliseconds: performance.now() - readStart});
    }
    // A registration that was not accepted leaves a gap: the trail holds its place and the step
    // stays out of the error statistics.
    if (!restarted) {
      this.trail.steps.push(odometryStep?.accepted ? odometryStep.currentToPrevious : null);
    }
    this.trail.recorded.push(frame.egoToLocal);
    this.identitySwitches += objects.identitySwitches;
    this.current = frame;
    if (learnedReadouts) this.learnedResults = learnedReadouts;
    const learnedPoints = (kind: LearnedKind) =>
      (learnedReadouts?.[kind] as (LearnedReadout & {points: number}) | undefined)?.points ?? 0;
    this.results = {
      driven,
      depth,
      pointCounts: {
        lidar: frame.sweep.pointCount,
        camera: cloud.pointCount,
        fused: fusion.fusedCount,
        learned: learnedPoints('learned'),
        'learned-lidar': learnedPoints('learned-lidar')
      },
      sources: {[source]: selected},
      fusion,
      learned: {...this.learnedResults},
      objects,
      detections,
      identitySwitches: this.identitySwitches,
      odometryStep,
      trajectory: scoreTrajectory(this.trail.steps, this.trail.recorded),
      recordedTrail: [...this.trail.recorded],
      flow
    };
    this.present();
    this.emit({
      phase: 'running',
      message: '',
      frameIndex,
      seconds: this.log.getSeconds(frame.timestampNanoseconds),
      objectCount: annotations.length,
      frameMilliseconds: performance.now() - frameStart,
      stageTimes,
      ...this.describe(this.results)
    });
  }

  private planRoute(source: DepthSource, goal: readonly number[]): void {
    const route = this.routes[source];
    route.setGoal(goal[0], goal[1]);
    route.run();
  }

  /** Plans and reads a source shown on a frame computed while another one was on display. */
  private async showSource(source: DepthSource): Promise<void> {
    const results = this.results;
    if (!results || results.sources[source]) return;
    this.planRoute(source, results.driven[results.driven.length - 1]);
    const selected = await this.readSource(source, results.driven);
    if (this.destroyed || this.results !== results) return;
    this.results = {...results, sources: {...results.sources, [source]: selected}};
    this.present();
    this.emit(this.describe(this.results));
  }

  private async readSource(source: DepthSource, driven: [number, number][]): Promise<SourceResults> {
    const [status, drivable, objects, route] = await Promise.all([
      this.pipeline.readMapStatus(this.getMap(source)),
      this.drivable.readSummary(source),
      this.occupiedObjects.readSummary(source),
      this.routes[source].readRoute()
    ]);
    return {status, drivable, objects, route, score: scoreRoute(route.path, driven)};
  }

  /** The readouts of a frame for the depth source on display. */
  private describe(results: FrameResults): Partial<DemoState> {
    const {source} = this.options;
    const selected = results.sources[source];
    // A source just switched to has no readouts yet; showSource emits them when they arrive.
    if (!selected) return {source, pointCount: results.pointCounts[source]};
    return {
      source,
      pointCount: results.pointCounts[source],
      mapComplete: selected.status.complete,
      comparisons: [
        getDepthComparison(results.depth),
        getFusionComparison(results.fusion),
        getLearnedComparison(results.learned.learned, 'stereo'),
        getLearnedComparison(results.learned['learned-lidar'], 'lidar', this.learned?.prompt ? 'PromptDA' : 'MoGe-2'),
        getOccupancyComparison(selected.drivable),
        getObstacleComparison(selected.objects),
        getObjectComparison(results.objects, results.identitySwitches),
        getRouteComparison(selected.route, selected.score),
        getOdometryComparison(results.odometryStep, results.trajectory),
        getFlowComparison(results.flow)
      ]
    };
  }

  /**
   * Where the car drove after a sweep, as ground positions in that sweep's ego frame: one per
   * pose step, up to the horizon or the edge of the map.
   */
  private getDrivenPath(timestampNanoseconds: bigint): [number, number][] {
    const cityToEgo = invertPoseRecord(this.log.getEgoToCity(timestampNanoseconds));
    const path: [number, number][] = [[0, 0]];
    for (let step = 1; step <= ROUTE_HORIZON_STEPS; step++) {
      const later = this.log.getEgoToCity(timestampNanoseconds + BigInt(step) * 100_000_000n);
      const [x, y] = transformPosePoint(cityToEgo, [later[3], later[7], later[11]]);
      if (Math.max(Math.abs(x), Math.abs(y)) > ROUTE_GOAL_REACH) break;
      path.push([x, y]);
    }
    return path;
  }

  private present(): void {
    const frame = this.current;
    const results = this.results;
    if (!frame || !results) return;
    const {columns} = this.pipeline;
    const {source, overlay, layers, labelColors} = this.options;
    const depths: Record<DepthSource, CameraOverlay> = {
      lidar: {kind: 'depth', values: columns.lidarDepth, validity: columns.lidarValidity},
      camera: {kind: 'depth', values: columns.cameraDepth, validity: columns.cameraDepthValidity},
      fused: {kind: 'depth', values: this.fusion.depth, validity: this.fusion.validity},
      ...(Object.fromEntries(
        LEARNED_KINDS.map(kind => {
          const variant = this.learned?.variants[kind];
          return [
            kind,
            variant
              ? {kind: 'depth', values: variant.source.depth, validity: variant.source.validity}
              : {kind: 'depth', values: columns.cameraDepth, validity: columns.cameraDepthValidity}
          ];
        })
      ) as Record<LearnedKind, CameraOverlay>)
    };
    const overlays: Record<OverlayKind, CameraOverlay | null> = {
      none: null,
      depth: depths[source],
      flow: {
        kind: 'residual',
        values: this.flow.columns.residual,
        validity: this.flow.columns.validity
      }
    };
    const getDepthCloud = (stage: DepthCloudStage): SceneCloud => ({
      positions: stage.positions,
      colors: stage.colors,
      length: stage.pointCapacity
    });
    const clouds: Record<DepthSource, SceneCloud> = {
      lidar: {
        positions: columns.cloudPositions,
        colors: labelColors ? this.pointLabels.colors : columns.cloudColors,
        length: columns.cloudColors.length
      },
      camera: getDepthCloud(this.cameraCloud),
      fused: getDepthCloud(this.fusedCloud),
      learned: getDepthCloud(this.learned?.variants.learned.cloud ?? this.cameraCloud),
      'learned-lidar': getDepthCloud(this.learned?.variants['learned-lidar'].cloud ?? this.cameraCloud)
    };
    const getPosition = (pose: Pose): [number, number, number] => [pose[3], pose[7], pose[11]];
    const paths: ScenePaths = {
      planned: results.sources[source]?.route.path ?? [],
      driven: results.driven,
      estimatedTrail: results.trajectory.estimated.map(getPosition),
      recordedTrail: results.recordedTrail.map(getPosition)
    };
    this.presenter.draw(overlays[overlay], this.getMap(source));
    this.scene.setCloud(clouds[source]);
    this.scene.show({
      egoToLocal: frame.egoToLocal,
      annotations: this.log.getAnnotations(frame.frameIndex),
      detections: results.detections,
      paths,
      layers
    });
  }

  private loadFrame(frameIndex: number): Promise<FrameInputs> {
    let frame = this.frames.get(frameIndex);
    if (!frame) {
      frame = this.decodeFrame(frameIndex);
      this.frames.set(frameIndex, frame);
      // A failed load must not stay cached, or a retry would replay the failure.
      frame.catch(() => this.frames.delete(frameIndex));
    }
    return frame;
  }

  private async decodeFrame(frameIndex: number): Promise<FrameInputs> {
    const {log, rig} = this;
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

  /** Decodes the frames ahead of the play head and releases the ones behind it. */
  private prefetch(frameIndex: number): void {
    const count = this.log.sweepCount;
    const wanted = new Set<number>([frameIndex]);
    for (let ahead = 1; ahead <= PREFETCH_FRAMES; ahead++) wanted.add((frameIndex + ahead) % count);
    for (const index of wanted) void this.loadFrame(index).catch(() => undefined);
    for (const [index, frame] of this.frames) {
      if (wanted.has(index)) continue;
      this.frames.delete(index);
      void frame.then(closeFrame, () => undefined);
    }
  }
}

function closeFrame(frame: FrameInputs): void {
  for (const image of frame.images) image.close();
}
