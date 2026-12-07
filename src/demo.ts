// Frame loop: loads synchronized sensor frames, runs the resident pipeline and presents it.

import {luma} from '@luma.gl/core';
import {invertPoseRecord, transformPosePoint} from '@luma-contributors/analysis/analysis-core';
import {webgpuAdapter, WebGPUDevice} from '@luma.gl/core/webgpu';
import {ArgoverseLog, type Pose} from './argoverse/log';
import {getDrivableOutlines, getMapLines, type MapLine} from './argoverse/hd-map';
import {loadReferenceCloud} from './argoverse/reference-tiles';
import {
  getDepthComparison,
  getDynamicOccupancyComparison,
  getInferenceScheduleComparison,
  getSceneFlowComparison,
  type DynamicOccupancyReport,
  type SceneFlowReadout,
  getFlowComparison,
  getFusionComparison,
  getLearnedComparison,
  getObjectComparison,
  getObstacleComparison,
  getOccupancyComparison,
  getOnlineMapComparison,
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
import {makeRig, WORK_PIXELS, type RigCamera} from './perception/rig';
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
import {composePoses, getStep, identityPose, scoreTrajectory, type TrajectoryScore} from './stages/odometry-trajectory';
import {GPUResources, readColumn} from './gpu/resources';
import {FeatureResource, FrameWork} from './frame-work';
import {featureSettingsChanged, type FeatureOptions, type PoseSource} from './feature-options';
import type {DepthRaster} from './stages/depth-carry';
import {InferenceSignalStage} from './stages/inference-schedule';
import {LearnedSchedule, type RefreshReason} from './stages/learned-schedule';
import {DynamicOccupancyLidar} from './stages/dynamic-occupancy-lidar';
import {
  DynamicOccupancyStage, type DynamicOccupancyObservation, type DynamicOccupancySnapshot
} from './stages/dynamic-occupancy';
import {ArgoverseOccupancyReference, DynamicOccupancyMetrics} from './stages/dynamic-occupancy-reference';
import {CameraSceneFlowStage, type SceneFlowDepth, type SceneFlowDepthPoses, type SceneFlowEstimate} from './stages/scene-flow-camera';
import {getSweepSeconds, SceneFlowEgoMotion} from './stages/scene-flow-ego-motion';
import {SceneFlowEvaluationStage} from './stages/scene-flow-evaluation';
import {FusedSceneFlowStage} from './stages/scene-flow-fused';
import {LidarSceneFlowStage} from './stages/scene-flow-lidar';
import {CameraSceneFlowProjectionStage} from './stages/scene-flow-projection';
import {SceneFlowReferenceStage, type SceneFlowReferenceFrame} from './stages/scene-flow-reference';
import {gridForTrajectory, ONLINE_MAP_RANGE, OnlineMapStage, type OnlineMapSnapshot, type OnlineMapSummary} from './stages/online-map';
import {packOnlineMapReference} from './stages/online-map-reference';
import {SceneFlowColours, SceneView, type SceneCloud, type SceneLayers, type ScenePaths} from './view/scene-view';

export const DEFAULT_LOG_ID = '02678d04-cc9f-3148-9f95-1ba66347dff9';
/** Sweeps arrive at 10 Hz. */
const FRAME_MILLISECONDS = 100;
/** How far ahead the route's goal is taken from the recorded trajectory, in 100 ms pose steps. */
const ROUTE_HORIZON_STEPS = 50;
/** The goal stays this far inside the bird's-eye grid, whose half width is 48 m. */
const ROUTE_GOAL_REACH = 42;
/** Frames decoded ahead of the play head. */
const PREFETCH_FRAMES = 4;
const ONLINE_MAP_EXTRACTION_INTERVAL = 20;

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
type LearnedReadout = {cameras: LearnedCameraSummary[]; coverage: number; points: number};
type LearnedModel = 'MoGe-2' | 'PromptDA';
type AdaptiveSchedule = LearnedSchedule<DepthSource, LearnedModel>;
type LearnedSnapshot = ReturnType<AdaptiveSchedule['snapshot']>;
type SceneFlowKey = DepthSource | 'lidar-flow' | 'fused-flow';
type SceneFlowScore = {key: SceneFlowKey; variant: string; stage: SceneFlowEvaluationStage};
type SceneFlowReadouts = Partial<Record<SceneFlowKey, SceneFlowReadout>>;
type OnlineMapResults = {frameIndex: number; snapshot: OnlineMapSnapshot; summary: OnlineMapSummary};

type OccupancyResults = {
  snapshot: DynamicOccupancySnapshot;
  report: DynamicOccupancyReport;
  poseSource: PoseSource;
};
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
  /** Learned readouts for variants produced on this frame. */
  learned: Record<LearnedKind, LearnedReadout | null>;
  objects: ObjectSummary;
  detections: DetectedBox[];
  /** Track identity switches since the last seek. */
  identitySwitches: number;
  odometryStep: OdometryStep | null;
  /** Chained odometry since the last seek, scored against the log's poses. */
  trajectory: TrajectoryScore;
  recordedTrail: Pose[];
  /** Image motion summary, read only while the flow overlay is on. */
  flow: FlowSummary | null;
  occupancy: OccupancyResults | null;
  sceneFlow: SceneFlowReadouts | null;
};

/** What is drawn over the camera strip. */
export type OverlayKind = 'none' | 'depth' | 'flow';
export const OVERLAY_KINDS: readonly OverlayKind[] = ['none', 'depth', 'flow'];

export type DemoOptions = {
  source: DepthSource;
  features: FeatureOptions;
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
  /** The live cloud can show LiDAR scene flow while another source supplies depth and routing. */
  pointSource: DepthSource;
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
  pointSource: 'lidar',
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
  private readonly mapArchive: unknown;
  private readonly rig: RigCamera[];
  private readonly pipeline: PerceptionPipeline;
  private readonly drivable: DrivableStage;
  private occupiedObjects: OccupiedObjectsStage;
  private readonly routes: Record<DepthSource, RouteStage>;
  private readonly fusion: FusionStage;
  private readonly objects: ObjectStage;
  private readonly pointLabels: PointLabelStage;
  private readonly cameraCloud: DepthCloudStage;
  private readonly fusedCloud: DepthCloudStage;
  private readonly weights: LearnedWeights | null;
  private readonly learned: ReturnType<Demo['buildLearnedOutputs']> | null;
  private readonly models: FeatureResource<FeatureOptions['schedule'], ReturnType<Demo['buildLearnedModels']>>;
  private readonly groups: number[][];
  private readonly tokens: number;
  private learnedFrame = Number.NaN;
  private promptFrame = Number.NaN;
  private promptGroup = 0;
  private flowFrame = Number.NaN;
  private learnedGroup = 0;
  private identitySwitches = 0;
  private readonly profile: boolean;
  private schedule: AdaptiveSchedule | null = null;
  private readonly occupancyResource: FeatureResource<true, ReturnType<Demo['buildOccupancy']>>;
  private readonly sceneFlowResource: FeatureResource<PoseSource, ReturnType<Demo['buildSceneFlow']>>;
  private readonly colourResource: FeatureResource<'lidar' | 'fused', SceneFlowColours>;
  private readonly onlineMapResource: FeatureResource<true, ReturnType<Demo['buildOnlineMap']>>;
  private readonly odometry: OdometryStage;
  private readonly flow: FlowStage;
  /** Sweep-to-sweep motion since the last seek, and the log's pose at each of those sweeps. */
  private trail: {steps: (Pose | null)[]; recorded: Pose[]} = {steps: [], recorded: []};
  private readonly presenter: Presenter;
  private readonly scene: SceneView;
  private readonly onState: (state: DemoState) => void;
  private readonly frames = new Map<number, Promise<FrameInputs>>();

  private state: DemoState;
  private readonly work: FrameWork<DemoOptions>;
  private current?: FrameInputs;
  private results: FrameResults | null = null;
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
    let demo: Demo | undefined;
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
      demo = new Demo(
        device,
        log,
        rig,
        weights,
        sceneCanvas,
        cameraCanvases,
        map,
        drivableOutlines,
        options,
        onState
      );
      // Deck still needs the device's canvas context while its animation loop starts.
      await demo.scene.ready;
      demo.scene.setLanes(getMapLines(map, log.localOrigin));
      demo.scene.setDrivableOutlines(drivableOutlines);
      demo.start();
      demo.loadReference();
      return demo;
    } catch (error) {
      if (demo) demo.destroy();
      else device.destroy();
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
    mapArchive: unknown,
    drivableOutlines: readonly MapLine[],
    options: DemoOptions,
    onState: (state: DemoState) => void
  ) {
    this.device = device;
    this.log = log;
    this.mapArchive = mapArchive;
    this.rig = rig;
    this.weights = weights;
    this.onState = onState;
    const search = new URLSearchParams(location.search);
    this.profile = search.has('profile');
    this.tokens = Number(search.get('tokens')) || LEARNED_TOKEN_BUDGET;
    this.groups = LEARNED_GROUPS[Number(search.get('groups'))] ?? LEARNED_GROUPS[DEFAULT_LEARNED_GROUP_COUNT];

    this.pipeline = new PerceptionPipeline(device, rig);
    const {columns} = this.pipeline;
    this.fusion = new FusionStage(device, {rig, ...columns, placement: columns});
    this.learned = weights ? this.buildLearnedOutputs(weights) : null;
    const maps = this.sourceMaps();
    this.drivable = new DrivableStage(device, columns.frameTable, drivableOutlines, maps);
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
    this.models = new FeatureResource(mode => this.buildLearnedModels(mode), models => {
      for (const signal of Object.values(models.signals)) signal.destroy();
      models.prompt?.destroy();
      models.depth.destroy();
    });
    this.occupancyResource = new FeatureResource(() => this.buildOccupancy(), occupancy => {
      this.presenter.releaseMap(occupancy.stage);
      occupancy.stage.destroy();
      occupancy.lidar.destroy();
    });
    this.sceneFlowResource = new FeatureResource(pose => this.buildSceneFlow(pose), flow => {
      for (const stage of flow.stages.slice().reverse()) stage.destroy();
    });
    this.colourResource = new FeatureResource(view => {
      const flow = this.sceneFlow!;
      return new SceneFlowColours(device, view === 'lidar' ? flow.lidar.columns : flow.fused.columns,
        columns.pointCount, flow.reference.columns.seconds);
    }, colours => colours.destroy());
    this.onlineMapResource = new FeatureResource(() => this.buildOnlineMap(), map => {
      map.stage.destroy();
      this.pipeline.disableLidarReflectance();
    });
    this.configureFeatures(options.features);
    this.occupiedObjects = this.buildOccupiedObjects();

    this.presenter = new Presenter(device, this.pipeline, cameraCanvases);
    try {
      this.scene = new SceneView(device, sceneCanvas, this.pipeline, this.presenter.mapTexture);
    } catch (error) {
      this.presenter.destroy();
      throw error;
    }
    this.scene.setFollow(options.follow);

    this.work = new FrameWork(options, {
      displayedFrame: () => this.current?.frameIndex,
      playing: () => this.state.playing,
      stopped: () => this.destroyed || this.state.phase === 'failed',
      settingsChanged: (previous, next) => featureSettingsChanged(previous.features, next.features),
      keepSettings: (previous, next) => ({...next, features: previous.features}),
      configure: (previous, next) => {
        this.scene.setFollow(next.follow);
        this.configureFeatures(next.features, previous.features);
      },
      showOptions: (previous, next) => this.showOptions(previous, next),
      step: ({frameIndex, seek}, next, invalidated) => this.step(frameIndex, seek, next, invalidated),
      settled: () => this.state.playing ? undefined : this.extractOnlineMap(),
      fail: error => this.handleWorkError(error)
    });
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

  private get options(): DemoOptions {
    return this.work.options;
  }

  private get occupancy() {
    return this.occupancyResource.value;
  }

  private get sceneFlow() {
    return this.sceneFlowResource.value;
  }

  private get onlineMap() {
    return this.onlineMapResource.value;
  }

  private sourceMaps() {
    return DEPTH_SOURCES.map(id => ({id, map: this.getMap(id)}));
  }

  private buildOccupiedObjects(): OccupiedObjectsStage {
    return new OccupiedObjectsStage(this.device, this.drivable.drivable, [
      ...this.sourceMaps(),
      ...(this.occupancy ? [{id: 'persistent', map: this.occupancy.stage}] : [])
    ]);
  }

  private configureFeatures(next: FeatureOptions, previous?: FeatureOptions): void {
    // The two model implementations bind the same externally owned depth rasters.
    if (this.learned && (!previous || previous.schedule !== next.schedule || previous.k !== next.k)) {
      this.schedule = null;
      if (previous?.schedule !== next.schedule) {
        this.learnedGroup = 0;
        this.promptGroup = 0;
      }
      this.models.set(next.schedule);
      const models = this.models.value!;
      if (next.schedule === 'adaptive') {
        this.schedule = new LearnedSchedule(next.k, this.rig.length,
          source => isLearned(source) ? this.learnedModel(source) : null, () => this.destroyed);
        this.schedule.addModel('MoGe-2', models.depth, models.signals['MoGe-2']!);
        if (models.prompt) this.schedule.addModel('PromptDA', models.prompt, models.signals.PromptDA!);
      }
    }

    // The persistent grid is independent of the pose provider. Rebind its obstacle scorer
    // only when adding or removing its map, and dispose of that consumer first.
    const occupancyEnabled = next.occupancy !== 'off';
    if (!previous || occupancyEnabled !== (previous.occupancy !== 'off')) {
      if (previous) this.occupiedObjects.destroy();
      this.occupancyResource.set(occupancyEnabled ? true : null);
      if (previous) this.occupiedObjects = this.buildOccupiedObjects();
    }

    // Compensating poses are bound at scene-flow construction. The colour pass is the only
    // view-specific graph, and is removed before freeing its producers.
    if (!previous || previous.sceneFlow !== next.sceneFlow || previous.sceneFlowView !== next.sceneFlowView) {
      if (previous) this.scene.clearSceneFlowCloud();
      if (previous?.sceneFlow !== next.sceneFlow) this.colourResource.set(null);
      this.sceneFlowResource.set(next.sceneFlow === 'off' ? null : next.sceneFlow);
      this.colourResource.set(next.sceneFlow === 'off' || next.sceneFlowView === 'camera' ? null : next.sceneFlowView);
    }
    // Both pose modes bind the same stage. Pose changes restart its accumulation.
    if (previous?.onlineMap !== next.onlineMap) {
      this.onlineMapResource.set(next.onlineMap === 'off' ? null : true);
    }
  }

  private buildLearnedModels(mode: FeatureOptions['schedule']) {
    const {columns} = this.pipeline;
    const {moge, prompt: promptWeights} = this.weights!;
    const {mogeOutput, promptOutput} = this.learned!;
    const scheduling = mode === 'adaptive'
      ? {cameraScheduling: 'dynamic' as const}
      : {cameraGroups: this.groups};
    const placement = {cameraTable: columns.cameraTable, frameTable: columns.frameTable};
    const depth = new LearnedDepthStage(this.device, 'learned',
      {rig: this.rig, rgb: columns.rgb, placement, output: mogeOutput}, moge,
      {tokenBudget: this.tokens, ...scheduling});
    const signals: Partial<Record<LearnedModel, InferenceSignalStage>> = {};
    let prompt: PromptDepthStage | null = null;
    try {
      if (promptWeights && promptOutput) {
        prompt = new PromptDepthStage(this.device, 'prompt-lidar', {
          rig: this.rig, rgb: columns.rgb, placement, output: promptOutput,
          promptDepth: columns.lidarDepth, promptValidity: this.fusion.fitValidity
        }, promptWeights, {surfaceFilter: true, ...scheduling});
      }
      if (mode === 'adaptive') {
        const inputs = {cameraCount: this.rig.length, luminance: columns.luminance};
        signals['MoGe-2'] = new InferenceSignalStage(this.device, 'moge-schedule', {
          ...inputs, carried: depth,
          evidence: {depth: columns.cameraDepth, validity: columns.cameraDepthValidity}
        });
        if (prompt) {
          signals.PromptDA = new InferenceSignalStage(this.device, 'prompt-schedule', {
            ...inputs, carried: prompt.schedulePreview!, keySource: prompt,
            evidence: {depth: columns.lidarDepth, validity: this.fusion.fitValidity}
          });
        }
      }
      return {depth, prompt, signals};
    } catch (error) {
      for (const signal of Object.values(signals)) signal.destroy();
      prompt?.destroy();
      depth.destroy();
      throw error;
    }
  }

  private buildLearnedOutputs(weights: LearnedWeights) {
    const {columns} = this.pipeline;
    const resources = new GPUResources(this.device);
    const raster = (id: string): DepthRaster => ({
      depth: resources.column(`${id}-depth`, 'float32', this.rig.length * WORK_PIXELS),
      validity: resources.column(`${id}-validity`, 'uint32', this.rig.length * WORK_PIXELS)
    });
    const mogeOutput = raster('moge-output');
    const promptOutput = weights.prompt ? raster('prompt-output') : null;
    const inputs = {
      rig: this.rig,
      learnedDepth: mogeOutput.depth,
      learnedValidity: mogeOutput.validity,
      cameraDepth: columns.cameraDepth,
      cameraDepthValidity: columns.cameraDepthValidity,
      lidarDepth: columns.lidarDepth,
      lidarValidity: columns.lidarValidity,
      cameraTable: columns.cameraTable,
      placement: columns
    };
    const makeVariant = (kind: LearnedKind, source: LearnedSourceStage) => ({
      source,
      lastFrame: Number.NaN,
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
      resources,
      mogeOutput,
      promptOutput,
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
              ...(promptOutput ? {learnedDepth: promptOutput.depth, learnedValidity: promptOutput.validity} : {}),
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

  private learnedModel(kind: LearnedKind): LearnedModel {
    return kind === 'learned-lidar' && this.weights?.prompt ? 'PromptDA' : 'MoGe-2';
  }

  private async runLearnedStages(
    kind: LearnedKind, frameIndex: number, passes: number, refresh: RefreshReason | null,
    snapshot: LearnedSnapshot | undefined
  ): Promise<readonly LearnedKind[]> {
    const models = this.models.value;
    if (!models || !this.learned) return [];
    const {prompt, depth} = models;
    const promptRuns = kind === 'learned-lidar' && prompt !== null;
    if (this.schedule && snapshot) {
      const advanced = await this.schedule.advance(snapshot, frameIndex, refresh);
      if (this.destroyed || !advanced) return [];
    } else if (promptRuns) {
      if (this.promptFrame === frameIndex - 1) {
        this.promptGroup = (this.promptGroup + 1) % prompt.groupCount;
        prompt.run(this.promptGroup);
      } else if (this.promptFrame !== frameIndex) {
        prompt.runAll();
      }
      this.promptFrame = frameIndex;
    } else {
      if (this.learnedFrame === frameIndex - 1) {
        this.learnedGroup = (this.learnedGroup + 1) % depth.groupCount;
        depth.run(this.learnedGroup);
      } else if (this.learnedFrame !== frameIndex) {
        depth.runAll();
      }
      this.learnedFrame = frameIndex;
    }
    const kinds = prompt ? [kind] : LEARNED_KINDS;
    for (const each of kinds) {
      const variant = this.learned.variants[each];
      if (variant.lastFrame === frameIndex) continue;
      if (Number.isFinite(variant.lastFrame) && variant.lastFrame !== frameIndex - 1) variant.source.reset();
      for (let pass = 0; pass < passes; pass++) variant.source.run();
      variant.cloud.run();
      variant.lastFrame = frameIndex;
    }
    return kinds;
  }

  private async readLearned(kinds: readonly LearnedKind[]): Promise<Partial<Record<LearnedKind, LearnedReadout>>> {
    const entries = await Promise.all(kinds.map(async kind => {
      const {source, cloud} = this.learned!.variants[kind];
      const [cameras, summary] = await Promise.all([source.readSummary(), cloud.readSummary()]);
      return [kind, {cameras, coverage: summary.pointCount / cloud.pointCapacity, points: summary.pointCount}] as const;
    }));
    return Object.fromEntries(entries);
  }

  private start(): void {
    this.emit({});
    void this.work.request(0);
    const tick = (now: number) => {
      if (this.destroyed) return;
      if (this.state.playing && !this.work.busy && now - this.lastAdvance >= FRAME_MILLISECONDS) {
        this.lastAdvance = now;
        void this.work.request((this.state.frameIndex + 1) % this.log.sweepCount);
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
        if (!this.work.busy) this.present();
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
    void this.work.flush();
  }

  seek(frameIndex: number): void {
    const clamped = Math.max(0, Math.min(this.log.sweepCount - 1, Math.round(frameIndex)));
    void this.work.request(clamped, true);
  }

  setOptions(options: DemoOptions): void {
    if (!this.destroyed) void this.work.setOptions(options);
  }

  private async showOptions(previous: DemoOptions, next: DemoOptions): Promise<void> {
    const {source} = next;
    if (previous.follow !== next.follow) this.scene.setFollow(next.follow);
    if (!this.current || !this.results) return;
    const overlayChanged = previous.overlay !== next.overlay;
    if (overlayChanged) {
      let flow: FlowSummary | null = null;
      if (next.overlay === 'flow') {
        this.runImageFlow(this.current.frameIndex);
        flow = await this.flow.readSummary();
        if (this.destroyed) return;
      }
      this.results = {...this.results, flow};
    }
    if (previous.source !== source) {
      if (isLearned(source) && this.learned && !this.results.learned[source]) {
        await this.activateLearned(source);
      } else {
        await this.showSource(source);
      }
    } else if (overlayChanged || previous.layers !== next.layers ||
        previous.follow !== next.follow || previous.labelColors !== next.labelColors) {
      this.present(source);
      if (overlayChanged) this.emit(this.describe(this.results, source));
    }
  }

  private runImageFlow(frameIndex: number): void {
    if (this.flowFrame === frameIndex) return;
    if (this.flowFrame !== frameIndex - 1) this.flow.reset();
    this.flow.run();
    this.flowFrame = frameIndex;
  }

  /** Produce the newly selected learned map and its scores on the resident frame. */
  private async activateLearned(kind: LearnedKind): Promise<void> {
    const frame = this.current!;
    const results = this.results!;
    const snapshot = this.schedule?.snapshot(kind);
    this.emit({message: `Running ${this.learnedModel(kind)} on seven cameras…`});
    // Four scale passes let the cross-camera votes settle on a paused sweep.
    const kinds = await this.runLearnedStages(kind, frame.frameIndex, 4, 'source activation', snapshot);
    if (this.destroyed) return;
    this.drivable.run();
    this.occupiedObjects.run();
    const flowScores = this.sceneFlow ? this.runSceneFlowCameras(frame, kinds, this.sceneFlow.hasPair) : [];
    for (const {stage} of flowScores) stage.run();
    this.planRoute(kind, results.driven[results.driven.length - 1]);
    const [learned, selected, sceneFlow] = await Promise.all([
      this.readLearned(kinds), this.readSource(kind, results.driven),
      flowScores.length ? this.readSceneFlow(flowScores) : null
    ]);
    if (this.destroyed) return;
    this.results = {
      ...results,
      learned: {...results.learned, ...learned},
      pointCounts: {
        ...results.pointCounts,
        learned: learned.learned?.points ?? results.pointCounts.learned,
        'learned-lidar': learned['learned-lidar']?.points ?? results.pointCounts['learned-lidar']
      },
      sceneFlow: sceneFlow ? {...results.sceneFlow, ...sceneFlow} : results.sceneFlow,
      sources: {...results.sources, [kind]: selected}
    };
    this.present(kind);
    this.emit({message: '', ...this.describe(this.results, kind)});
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
    this.colourResource.set(null);
    this.sceneFlowResource.set(null);
    for (const route of Object.values(this.routes)) route.destroy();
    this.occupiedObjects.destroy();
    this.occupancyResource.set(null);
    this.onlineMapResource.set(null);
    this.pointLabels.destroy();
    this.objects.destroy();
    this.drivable.destroy();
    this.flow.destroy();
    this.odometry.destroy();
    this.fusedCloud.destroy();
    this.cameraCloud.destroy();
    for (const variant of Object.values(this.learned?.variants ?? {})) {
      variant.cloud.destroy();
      variant.source.destroy();
    }
    this.schedule = null;
    this.models.set(null);
    this.learned?.resources.destroy();
    this.fusion.destroy();
    this.pipeline.destroy();
    this.device.destroy();
  }

  private emit(change: Partial<DemoState>): void {
    this.state = {...this.state, ...change};
    this.onState(this.state);
  }

  private handleWorkError(error: unknown): void {
    if (this.destroyed) return;
    console.error(error);
    this.emit({
      phase: 'failed',
      playing: false,
      message: error instanceof Error ? error.message : String(error)
    });
  }

  private buildSceneFlow(poseSource: PoseSource) {
    const {device, pipeline, objects, rig} = this;
    const columns = pipeline.columns;
    const stages: {reset(): void; destroy(): void}[] = [];
    const own = <T extends {reset(): void; destroy(): void}>(stage: T): T => {
      stages.push(stage);
      return stage;
    };
    try {
      const motion = own(new SceneFlowEgoMotion(device, {
        transform: poseSource === 'odometry' ? this.odometry.columns.transform : undefined
      }));
      const reference = own(new SceneFlowReferenceStage(device, {...columns, groundMask: objects.groundMask}));
      const evaluate = (prediction: SceneFlowEstimate) =>
        own(new SceneFlowEvaluationStage(device, {reference: reference.columns, prediction}));
      const lidar = own(new LidarSceneFlowStage(device, {
        ...columns, egoMotion: motion, groundMask: objects.groundMask,
        pointDetections: objects.pointDetections, boxCenters: objects.boxCenters, boxSizes: objects.boxSizes
      }));
      const depths: [DepthSource, SceneFlowDepth][] = [
        ['lidar', {depth: columns.lidarDepth, validity: columns.lidarValidity}],
        ['camera', {depth: columns.cameraDepth, validity: columns.cameraDepthValidity}],
        ['fused', this.fusion]
      ];
      if (this.learned) {
        for (const kind of LEARNED_KINDS) depths.push([kind, this.learned.variants[kind].source]);
      }
      const cameras = depths.map(([source, depth]) => {
        const prompt = source === 'learned-lidar' && this.weights?.prompt;
        const raster = own(new CameraSceneFlowStage(device, {
          ...columns, depth, rig, depthPoses: source === 'lidar' ? 'none' : 'recorded',
          depthTiming: source === 'lidar' || source === 'fused' || prompt ? 'sweep' : 'capture',
          opticalFlow: this.flow.columns, egoMotion: motion
        }));
        const projection = own(new CameraSceneFlowProjectionStage(device, {...columns, camera: raster.columns}));
        return {source, raster, projection, score: evaluate(projection.columns), lastFrame: -Infinity};
      });
      const fused = own(new FusedSceneFlowStage(device, {
        camera: cameras.find(camera => camera.source === 'fused')!.projection.columns, lidar: lidar.columns,
        pointDetections: objects.pointDetections, detectionCapacity: objects.boxCenters.length
      }));
      const lidarScore = evaluate(lidar.columns);
      const fusedScore = evaluate(fused.columns);
      return {
        motion, reference, lidar, cameras, fused, lidarScore, fusedScore, stages,
        previous: null as SceneFlowReferenceFrame | null, hasPair: false
      };
    } catch (error) {
      for (const stage of stages.reverse()) stage.destroy();
      throw error;
    }
  }

  private runSceneFlow(
    frame: FrameInputs, annotations: SceneFlowReferenceFrame['annotations'], learned: readonly LearnedKind[]
  ): SceneFlowScore[] {
    const sceneFlow = this.sceneFlow!;
    const previous = sceneFlow.previous;
    const current = {egoToLocal: frame.egoToLocal, timestampNanoseconds: frame.timestampNanoseconds, annotations};
    if (sceneFlow.motion.poseSource === 'recorded') {
      sceneFlow.motion.setRecorded(previous?.egoToLocal ?? current.egoToLocal, current.egoToLocal);
    } else {
      sceneFlow.motion.run();
    }
    sceneFlow.reference.setFrames(previous, current);
    sceneFlow.reference.run();
    sceneFlow.lidar.run();
    const cameraSources = [...DEPTH_SOURCES.filter(source => !isLearned(source)), ...learned];
    const cameraScores = this.runSceneFlowCameras(frame, cameraSources, previous !== null);
    sceneFlow.fused.run();
    sceneFlow.previous = current;
    sceneFlow.hasPair = previous !== null;
    if (!previous) return [];
    this.colourResource.value?.run();
    const scores: SceneFlowScore[] = [
      {key: 'lidar-flow', variant: 'LiDAR ICP', stage: sceneFlow.lidarScore},
      ...cameraScores,
      {key: 'fused-flow', variant: 'Fused', stage: sceneFlow.fusedScore}
    ];
    for (const {stage} of scores) stage.run();
    return scores;
  }

  private runSceneFlowCameras(
    frame: FrameInputs, sources: readonly DepthSource[], hasPair: boolean
  ): SceneFlowScore[] {
    const scores: SceneFlowScore[] = [];
    const captureTimes = (index: number) => this.rig.map(view => this.log.getCameraTimestamp(view.name, index));
    const pair = hasPair ? {
      previous: captureTimes(frame.frameIndex - 1),
      current: captureTimes(frame.frameIndex),
      seconds: getSweepSeconds(this.log.sweepTimestamps[frame.frameIndex - 1], frame.timestampNanoseconds)
    } : null;
    for (const camera of this.sceneFlow!.cameras) {
      if (!sources.includes(camera.source) || camera.lastFrame === frame.frameIndex) continue;
      const consecutive = pair && camera.lastFrame === frame.frameIndex - 1;
      if (consecutive) {
        camera.raster.setCaptureTimes(pair.previous, pair.current, pair.seconds);
      } else {
        camera.raster.reset();
      }
      camera.raster.run();
      camera.projection.run();
      if (consecutive) {
        scores.push({key: camera.source, variant: this.sceneFlowVariant(camera.source), stage: camera.score});
      }
      camera.lastFrame = frame.frameIndex;
    }
    return scores;
  }

  private cameraDepthPoses(source: SceneFlowKey, depthPoses: SceneFlowDepthPoses): SceneFlowDepthPoses {
    // This provenance is used only by the readout. The same lift supports either learned
    // scheduling mode and always uses the capture-to-sweep calibration from the log.
    return source === 'learned-lidar' && this.options.features.schedule === 'fixed' && this.groups.length === 1
      ? 'none'
      : depthPoses;
  }

  private async readSceneFlow(scores: readonly SceneFlowScore[]): Promise<SceneFlowReadouts> {
    const pairs = await Promise.all(scores.map(async ({key, variant, stage}) => {
      const summary = await stage.readSummary();
      return [key, {variant, ...summary, depthPoses: this.cameraDepthPoses(key, summary.depthPoses)}] as const;
    }));
    return Object.fromEntries(pairs);
  }

  private sceneFlowKey(source: DepthSource): SceneFlowKey {
    const {sceneFlowView} = this.options.features;
    if (sceneFlowView === 'camera') return source;
    return sceneFlowView === 'lidar' ? 'lidar-flow' : 'fused-flow';
  }

  private sceneFlowVariant(key: SceneFlowKey): string {
    if (key === 'lidar-flow') return 'LiDAR ICP';
    if (key === 'fused-flow') return 'Fused';
    const labels: Record<DepthSource, string> = {
      lidar: 'LiDAR', camera: 'camera', fused: 'fused', learned: 'learned', 'learned-lidar': 'learned + LiDAR'
    };
    return `Camera / ${labels[key]} depth`;
  }

  private buildOccupancy() {
    const {device, pipeline, log, objects} = this;
    const lidar = new DynamicOccupancyLidar(device, {...pipeline.columns, groundMask: objects.groundMask}, {
      origin: log.getLidarOrigin()
    });
    try {
      const observations: DynamicOccupancyObservation[] = [
        {id: 'lidar-rays', kind: 'lidar', directRayCast: true, map: lidar.map},
        {id: 'camera-depth', kind: 'camera', map: pipeline.cameraMap}
      ];
      if (this.learned) {
        for (const [id, {source}] of Object.entries(this.learned.variants)) {
          observations.push({id, kind: 'learned', map: source.map});
        }
      }
      // Scene-flow velocity evidence needs a BEV reduction with velocity moments.
      const stage = new DynamicOccupancyStage(device, {observations});
      const reference = new ArgoverseOccupancyReference(log);
      const metrics = new DynamicOccupancyMetrics(stage.horizons, [0.2]);
      return {lidar, stage, reference, metrics, previousPose: null as Pose | null};
    } catch (error) {
      lidar.destroy();
      throw error;
    }
  }

  private updateOccupancy(frame: FrameInputs, poseSource: PoseSource, odometryStep: OdometryStep | null): void {
    const occupancy = this.occupancy!;
    let pose: Pose | null = null;
    let step = identityPose();
    if (poseSource === 'odometry') {
      if (odometryStep?.accepted) step = odometryStep.currentToPrevious;
    } else {
      pose = this.log.getEgoToCity(frame.timestampNanoseconds);
      if (occupancy.previousPose) step = getStep(occupancy.previousPose, pose);
    }
    occupancy.stage.update({
      seconds: this.log.getSeconds(frame.timestampNanoseconds),
      currentToPrevious: step,
      weights: {'camera-depth': 0.25, learned: 0, 'learned-lidar': 0}
    });
    occupancy.previousPose = pose;
  }

  private async readOccupancy(frameIndex: number, poseSource: PoseSource): Promise<OccupancyResults> {
    const {stage, lidar, metrics, reference} = this.occupancy!;
    const [snapshot, drivable, logOdds] = await Promise.all([
      stage.readSnapshot(),
      readColumn(this.drivable.drivable),
      readColumn(lidar.map.logOdds)
    ]);
    const drivableMask = new Uint32Array(drivable.buffer, drivable.byteOffset, drivable.byteLength / 4);
    const lidarOdds = new Int32Array(logOdds.buffer, logOdds.byteOffset, logOdds.byteLength / 4);
    metrics.addFrame(snapshot, drivableMask, reference.getFrame(frameIndex, metrics.referenceHorizons), lidarOdds);
    return {snapshot, report: metrics.summarize(), poseSource};
  }

  private buildOnlineMap() {
    const {device, log, pipeline, objects} = this;
    const grid = gridForTrajectory(log.sweepTimestamps.map(timestamp => log.getEgoToLocal(timestamp)), ONLINE_MAP_RANGE + 2);
    const reference = packOnlineMapReference(this.mapArchive, log.localOrigin);
    const lidarReflectance = pipeline.enableLidarReflectance();
    try {
      const stage = new OnlineMapStage(device, {...pipeline.columns, lidarReflectance, groundMask: objects.groundMask},
        grid, {reference});
      return {stage, sweeps: 0, frameIndex: -1, chainedPose: null as Pose | null, latest: null as OnlineMapResults | null};
    } catch (error) {
      pipeline.disableLidarReflectance();
      throw error;
    }
  }

  private resetOnlineMap(): void {
    const map = this.onlineMap!;
    map.stage.reset();
    map.sweeps = 0;
    map.frameIndex = -1;
    map.chainedPose = null;
    map.latest = null;
  }

  private accumulateOnlineMap(frame: FrameInputs, poseSource: PoseSource, step: OdometryStep | null): void {
    const map = this.onlineMap!;
    if (map.frameIndex === frame.frameIndex) return;
    if (poseSource === 'recorded' || !map.chainedPose) {
      map.chainedPose = frame.egoToLocal;
    } else if (step?.accepted) {
      map.chainedPose = composePoses(step.currentToPrevious, map.chainedPose);
    }
    map.stage.run(frame.sweep, map.chainedPose);
    map.frameIndex = frame.frameIndex;
    map.sweeps++;
  }

  // The frame has already been shown. FrameWork keeps uploads, resets and Off behind this
  // extraction until the snapshot and its scores can be published together.
  private extractOnlineMap(): Promise<void> | undefined {
    const map = this.onlineMap;
    if (!map || map.frameIndex < 0 || map.latest?.frameIndex === map.frameIndex) return;
    return this.publishOnlineMapSnapshot(map);
  }

  private async publishOnlineMapSnapshot(map: ReturnType<Demo['buildOnlineMap']>): Promise<void> {
    await map.stage.extract();
    if (this.destroyed) return;
    const snapshot = await map.stage.readMap();
    if (this.destroyed) return;
    const summary = map.stage.summariseMap(snapshot);
    map.latest = {frameIndex: map.frameIndex, snapshot, summary};
    this.scene.setOnlineMap(map.stage.grid, snapshot);
    this.scene.redrawScene(true);
    if (this.results) this.emit(this.describe(this.results));
  }

  private async step(frameIndex: number, seek: boolean, options: DemoOptions, invalidated: boolean): Promise<void> {
    const snapshot = this.schedule?.snapshot(options.source);
    const previousFrame = this.current?.frameIndex;
    if (frameIndex === previousFrame && !invalidated) return;
    const frame = await this.loadFrame(frameIndex);
    if (this.destroyed) return;
    // GPU histories assume consecutive sweeps. Live configuration explicitly invalidates even
    // a repeat of the resident frame.
    const seekRestart =
      seek && (this.schedule !== null || this.occupancy !== null || this.sceneFlow !== null || this.onlineMap !== null);
    const restarted = invalidated || seekRestart || previousFrame === undefined || frameIndex !== previousFrame + 1;
    const transition = invalidated ? 'options change'
      : previousFrame === undefined ? 'initial frame'
      : restarted ? (seek ? 'seek' : 'playback gap') : null;
    // Deck also draws on its own animation and interaction callbacks. Keep its last
    // image on screen while the buffers behind the visible layers are being replaced.
    this.scene.holdFrameDraws();
    let published = false;
    try {
      await this.processFrame(frame, options, restarted, transition, snapshot);
      published = !this.destroyed;
    } finally {
      if (!this.destroyed) this.scene.finishFrameDraws(published);
    }
    if (!published || this.destroyed) return;

    const map = this.onlineMap;
    if (map && (map.sweeps === 1 || map.sweeps % ONLINE_MAP_EXTRACTION_INTERVAL === 0 ||
        frameIndex === this.log.sweepCount - 1 || !this.state.playing)) {
      await this.extractOnlineMap();
    }
  }

  private async processFrame(
    frame: FrameInputs, options: DemoOptions, restarted: boolean, transition: RefreshReason | null,
    snapshot: LearnedSnapshot | undefined
  ): Promise<void> {
    const {frameIndex} = frame;
    const {source, features} = options;
    if (restarted) {
      this.pipeline.reset();
      this.odometry.reset();
      this.flow.reset();
      this.flowFrame = Number.NaN;
      this.fusion.reset();
      this.objects.reset();
      for (const variant of Object.values(this.learned?.variants ?? {})) {
        variant.source.reset();
        variant.lastFrame = Number.NaN;
      }
      this.models.value?.depth.reset();
      this.models.value?.prompt?.reset();
      this.schedule?.reset();
      this.learnedFrame = Number.NaN;
      this.promptFrame = Number.NaN;
      this.identitySwitches = 0;
      this.trail = {steps: [], recorded: []};

      if (this.onlineMap) this.resetOnlineMap();
      if (this.sceneFlow) {
        for (const stage of this.sceneFlow.stages) stage.reset();
        this.sceneFlow.previous = null;
        this.sceneFlow.hasPair = false;
        for (const camera of this.sceneFlow.cameras) camera.lastFrame = -Infinity;
      }
      if (this.occupancy) {
        const {stage} = this.occupancy;
        stage.reset();
        this.occupancy.previousPose = null;
        this.occupancy.metrics = new DynamicOccupancyMetrics(stage.horizons, [0.2]);
      }
    }
    const annotations = this.log.getAnnotations(frameIndex);
    const driven = this.getDrivenPath(frame.timestampNanoseconds);
    const goal = driven[driven.length - 1];
    const frameStart = performance.now();
    const stageTimes: DemoState['stageTimes'] = [];
    const submit = async (stage: string, work: () => void | Promise<void>) => {
      const start = performance.now();
      await work();
      if (this.destroyed || !this.profile) return;
      await this.device.handle.queue.onSubmittedWorkDone();
      stageTimes.push({stage, milliseconds: performance.now() - start});
    };

    await submit('Rectify, LiDAR depth, camera depth, maps', () => {
      this.pipeline.upload(frame);
      this.pipeline.run();
    });
    if (this.destroyed) return;
    await submit('Depth fusion and fused map', () => this.fusion.run());
    if (this.destroyed) return;

    let learnedKinds: readonly LearnedKind[] = [];
    if (isLearned(source) && this.learned) {
      await submit('Learned depth, scale, map and cloud', async () => {
        learnedKinds = await this.runLearnedStages(source, frameIndex, 1, transition, snapshot);
      });
      if (this.destroyed) return;
    }

    await submit('LiDAR odometry', () => this.odometry.run());
    if (this.destroyed) return;
    // Image flow needs the preceding sweep, whether used by the overlay or by scene flow.
    const showImageFlow = options.overlay === 'flow';
    if (showImageFlow || this.sceneFlow) {
      await submit('Image flow', () => this.runImageFlow(frameIndex));
      if (this.destroyed) return;
    }
    await submit('Depth clouds', () => {
      this.cameraCloud.run();
      this.fusedCloud.run();
    });
    if (this.destroyed) return;
    await submit('Drivable area', () => this.drivable.run());
    if (this.destroyed) return;
    await submit('Objects and tracks', () => {
      this.objects.setAnnotations(annotations);
      this.objects.run();
      this.pointLabels.run();
    });
    if (this.destroyed) return;

    let flowScores: SceneFlowScore[] = [];
    if (this.sceneFlow) {
      await submit('3D scene flow', () => {
        flowScores = this.runSceneFlow(frame, annotations, learnedKinds);
      });
      if (this.destroyed) return;
    }

    const {occupancy: occupancyPose, onlineMap: onlineMapPose} = features;
    if (this.occupancy) {
      await submit('Occupancy LiDAR rays', () => this.occupancy!.lidar.run());
      if (this.destroyed) return;
    }
    // Both maps share one CPU step when either of them uses odometry.
    let mapOdometry: OdometryStep | null | undefined;
    if (occupancyPose === 'odometry' || onlineMapPose === 'odometry') {
      await submit('Odometry step readback', async () => { mapOdometry = await this.odometry.readStep(); });
      if (this.destroyed) return;
    }
    if (occupancyPose !== 'off') {
      await submit('Persistent occupancy and flow', () => this.updateOccupancy(frame, occupancyPose, mapOdometry ?? null));
      if (this.destroyed) return;
    }
    if (onlineMapPose !== 'off') {
      await submit('Online HD map accumulation', () => this.accumulateOnlineMap(frame, onlineMapPose, mapOdometry ?? null));
      if (this.destroyed) return;
    }

    await submit('Obstacles', () => {
      this.occupiedObjects.setAnnotations(annotations);
      this.occupiedObjects.run();
    });
    if (this.destroyed) return;
    // Only the route over the map on display is planned; a switch plans the other on demand.
    await submit('Route', () => this.planRoute(source, goal));
    if (this.destroyed) return;
    this.prefetch(frameIndex);
    const readStart = performance.now();

    // Results are read before the frame is shown, so the scene and its numbers describe one frame.
    const [depth, cloud, selected, learnedReadouts, odometryStep, flow, fusion, objectFrame, sceneFlow, occupancy] =
      await Promise.all([
        this.pipeline.readDepthMetrics(),
        this.cameraCloud.readSummary(),
        this.readSource(source, driven),
        learnedKinds.length ? this.readLearned(learnedKinds) : null,
        mapOdometry === undefined ? this.odometry.readStep() : mapOdometry,
        showImageFlow ? this.flow.readSummary() : null,
        this.fusion.readSummary(),
        // One staging copy for the summary and every box column.
        this.objects.readFrame(),
        this.sceneFlow ? this.readSceneFlow(flowScores) : null,
        occupancyPose !== 'off' ? this.readOccupancy(frameIndex, occupancyPose) : null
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
    const learnedPoints = (kind: LearnedKind) => learnedReadouts?.[kind]?.points ?? 0;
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
      learned: {learned: null, 'learned-lidar': null, ...learnedReadouts},
      objects,
      detections,
      identitySwitches: this.identitySwitches,
      odometryStep,
      trajectory: scoreTrajectory(this.trail.steps, this.trail.recorded),
      recordedTrail: [...this.trail.recorded],
      flow,
      sceneFlow,
      occupancy
    };
    this.present(source);
    this.emit({
      phase: 'running',
      message: '',
      frameIndex,
      seconds: this.log.getSeconds(frame.timestampNanoseconds),
      objectCount: annotations.length,
      frameMilliseconds: performance.now() - frameStart,
      stageTimes,
      ...this.describe(this.results, source)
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
    if (!results) return;
    if (results.sources[source]) {
      this.present(source);
      this.emit(this.describe(results, source));
      return;
    }
    this.planRoute(source, results.driven[results.driven.length - 1]);
    const selected = await this.readSource(source, results.driven);
    if (this.destroyed || this.results !== results) return;
    this.results = {...results, sources: {...results.sources, [source]: selected}};
    this.present(source);
    this.emit(this.describe(this.results, source));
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
  private describe(results: FrameResults, source = this.options.source): Partial<DemoState> {
    const selected = results.sources[source];
    const pointSource = this.sceneFlowColoursFor(results, source) ? 'lidar' : source;
    const pointCount = results.pointCounts[pointSource];
    // A source just switched to has no readouts yet; showSource emits them when they arrive.
    if (!selected) return {source, pointSource, pointCount};
    const comparisons = [
      getDepthComparison(results.depth),
      getFusionComparison(results.fusion),
      getLearnedComparison(results.learned.learned, 'stereo'),
      getLearnedComparison(results.learned['learned-lidar'], 'lidar', this.learnedModel('learned-lidar')),
      getOccupancyComparison(selected.drivable),
      getObstacleComparison(selected.objects),
      getObjectComparison(results.objects, results.identitySwitches),
      getRouteComparison(selected.route, selected.score),
      getOdometryComparison(results.odometryStep, results.trajectory),
      getFlowComparison(results.flow)
    ];

    // Optional rows, in display order.
    const decision = this.schedule?.decisionFor(source, this.current?.frameIndex ?? -1);
    if (isLearned(source) && decision) {
      comparisons.push(getInferenceScheduleComparison(decision, this.state.cameras.map(camera => camera.label)));
    }
    if (results.occupancy) {
      const {report, poseSource} = results.occupancy;
      comparisons.push(getDynamicOccupancyComparison(report, poseSource));
    }
    if (this.sceneFlow) {
      const key = this.sceneFlowKey(source);
      const estimate = key === 'lidar-flow' ? this.sceneFlow.lidarScore
        : key === 'fused-flow' ? this.sceneFlow.fusedScore
        : this.sceneFlow.cameras.find(camera => camera.source === source)?.score;
      comparisons.push(getSceneFlowComparison(results.sceneFlow?.[key], {
        variant: this.sceneFlowVariant(key),
        depthPoses: estimate && this.cameraDepthPoses(key, estimate.depthPoses),
        compensationPoses: this.sceneFlow.motion.poseSource
      }));
    }

    const map = this.onlineMap;
    const mapPose = this.options.features.onlineMap;
    if (map && mapPose !== 'off') {
      const {grid} = map.stage;
      comparisons.push(getOnlineMapComparison(map.latest?.summary ?? null, mapPose, map.latest?.frameIndex, grid.width * grid.height));
    }

    return {source, pointSource, pointCount, mapComplete: selected.status.complete, comparisons};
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

  private sceneFlowColoursFor(results: FrameResults, source: DepthSource) {
    return results.sceneFlow?.[this.sceneFlowKey(source)] ? this.colourResource.value?.colors : undefined;
  }

  private present(source = this.options.source): void {
    if (this.destroyed || this.state.phase === 'failed') return;
    const frame = this.current;
    const results = this.results;
    if (!frame || !results) return;
    const {columns} = this.pipeline;
    const {overlay, layers, labelColors} = this.options;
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
    this.presenter.draw(overlays[overlay], this.occupancy?.stage ?? this.getMap(source), this.occupancy !== null);
    this.scene.setCloud(clouds[source]);

    // Optional LiDAR speed colours. Object colours take precedence on the same cloud.
    const speedColours = this.sceneFlowColoursFor(results, source);
    this.scene.setSceneFlowCloud(speedColours ? {
      ...clouds.lidar,
      colors: labelColors ? this.pointLabels.colors : speedColours,
      length: Math.min(columns.cloudPositions.length, frame.sweep.pointCount)
    } : null);
    const map = this.onlineMap;
    const mapChanged = this.scene.setOnlineMap(map?.stage.grid ?? null, map?.latest?.snapshot ?? null);
    this.scene.show({
      egoToLocal: frame.egoToLocal,
      annotations: this.log.getAnnotations(frame.frameIndex),
      detections: results.detections,
      paths,
      layers,
      dynamicOccupancy: results.occupancy?.snapshot,
      occupancyHorizons: this.occupancy?.stage.horizons
    }, mapChanged);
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
