// The 3D scene: deck.gl 10 on the pipeline's WebGPU device, in the log's local metric frame.
// The cloud and the map image are drawn straight from GPU-resident pipeline outputs.

import {Deck, OrbitView, type Layer, type OrbitViewState} from '@deck.gl/core';
import {BitmapLayer, LineLayer, PathLayer, PointCloudLayer} from '@deck.gl/layers';
import {Buffer, type Device, type Texture} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {transformPosePoint} from '@luma-contributors/analysis/analysis-core';
import type {ObjectAnnotation, Pose} from '../argoverse/log';
import type {DetectedBox} from '../stages/objects';
import type {MapLine} from '../argoverse/hd-map';
import type {ReferenceCloud} from '../argoverse/reference-tiles';
import {addKernel, GPUResources, StageGraph, type Column} from '../gpu/resources';
import {mapCell, type OnlineMapGrid} from '../stages/online-map-grid';
import type {OnlineMapSnapshot} from '../stages/online-map';
import {ONLINE_MAP_LINE_KIND} from '../stages/online-map-vectorise';
import {DEFAULT_SCENE_CAMERA, SCENE_ZOOM_RANGE, type SceneCamera} from '../view-url';
import type {DynamicOccupancySnapshot} from '../stages/dynamic-occupancy';
import type {SceneFlowEstimate} from '../stages/scene-flow-camera';
import {SCENE_FLOW_FINITE_WGSL} from '../stages/scene-flow-ego-motion';
import {SCENE_FLOW_DYNAMIC_SPEED, SCENE_FLOW_PACKED_SPEED_WGSL} from '../stages/scene-flow-metrics';
import {MAP, MAP_CELLS, POINT_CAPACITY, type PerceptionPipeline} from '../perception/pipeline';

type Position = [number, number, number];
type Color = [number, number, number, number];
type Segment = {source: Position; target: Position; color: Color};

/** Ego-frame height of the road surface under the car: the rear axle is about 0.35 m up. */
const GROUND_HEIGHT = -0.35;
/** The toolkit's route, and the trajectory the log recorded. */
const PLANNED_COLOR: Color = [120, 235, 215, 255];
const DRIVEN_COLOR: Color = [255, 255, 255, 220];
/** Chained LiDAR odometry, and the poses the log recorded. */
const ESTIMATED_TRAIL_COLOR: Color = [255, 170, 60, 255];
const RECORDED_TRAIL_COLOR: Color = [150, 190, 255, 230];
/** Footprint of the Argoverse 2 test vehicle, as ego-frame x and y extents. */
const EGO_FOOTPRINT = {front: 3.9, rear: -1.0, halfWidth: 1.0, height: 1.6};

/** Object colours follow the palette the poopdeck AV cockpit uses for the same classes. */
const CATEGORY_COLORS: Record<string, Color> = {
  REGULAR_VEHICLE: [255, 158, 0, 255],
  LARGE_VEHICLE: [255, 99, 71, 255],
  TRUCK: [255, 99, 71, 255],
  BOX_TRUCK: [255, 99, 71, 255],
  TRUCK_CAB: [255, 99, 71, 255],
  BUS: [255, 69, 0, 255],
  SCHOOL_BUS: [255, 69, 0, 255],
  ARTICULATED_BUS: [255, 69, 0, 255],
  PEDESTRIAN: [70, 140, 255, 255],
  WHEELCHAIR: [70, 140, 255, 255],
  STROLLER: [70, 140, 255, 255],
  BICYCLE: [235, 60, 95, 255],
  BICYCLIST: [235, 60, 95, 255],
  MOTORCYCLE: [255, 61, 99, 255],
  MOTORCYCLIST: [255, 61, 99, 255]
};
const OTHER_COLOR: Color = [150, 160, 175, 255];
/** Toolkit detections: confirmed tracks, tracks still on probation, and velocity ticks. */
const DETECTION_COLOR: Color = [240, 110, 255, 255];
const TENTATIVE_DETECTION_COLOR: Color = [240, 110, 255, 90];
const VELOCITY_COLOR: Color = [255, 255, 255, 255];
/** Slower tracks get no velocity tick: single-frame velocity noise is about this large. */
const MOVING_SPEED = 1.5;
/** Faster than anything on a city street: a track that swapped clusters, not a velocity. */
const IMPLAUSIBLE_SPEED = 30;
const EGO_COLOR: Color = [120, 235, 215, 255];

const BOX_EDGES: readonly (readonly [number, number])[] = [
  [0, 1], [1, 3], [3, 2], [2, 0],
  [4, 5], [5, 7], [7, 6], [6, 4],
  [0, 4], [1, 5], [2, 6], [3, 7]
];

function compose(first: Pose, second: Pose, point: Position): Position {
  return [...transformPosePoint(second, transformPosePoint(first, point))] as Position;
}

function getBoxSegments(
  toEgo: Pose | null,
  egoToLocal: Pose,
  minimum: Position,
  maximum: Position,
  color: Color
): Segment[] {
  const corners = Array.from({length: 8}, (_, corner): Position => {
    const point: Position = [
      corner & 1 ? maximum[0] : minimum[0],
      corner & 2 ? maximum[1] : minimum[1],
      corner & 4 ? maximum[2] : minimum[2]
    ];
    return toEgo ? compose(toEgo, egoToLocal, point) : ([...transformPosePoint(egoToLocal, point)] as Position);
  });
  return BOX_EDGES.map(([first, second]) => ({
    source: corners[first],
    target: corners[second],
    color
  }));
}

export type SceneLayers = {
  cloud: boolean;
  map: boolean;
  boxes: boolean;
  /** Boxes the toolkit fitted to LiDAR clusters, with their track velocities. */
  detections: boolean;
  lanes: boolean;
  /** Outlines of the map's drivable areas. */
  drivable: boolean;
  /** The hosted whole-log LiDAR map. */
  reference: boolean;
  /** The planned route and the path the car drove. */
  route: boolean;
  /** Where LiDAR odometry and the log's poses say the car has been. */
  trajectory: boolean;
  flowField: boolean;
  occupancyForecast: boolean;
  onlineMapLines: boolean;
  onlineMapElevation: boolean;
};

/** Ego-frame ground polylines: the toolkit's route and the trajectory the log recorded. */
export type ScenePaths = {
  planned: readonly (readonly [number, number])[];
  driven: readonly (readonly [number, number])[];
  /** Local-frame ego positions so far: chained LiDAR odometry, and the log's own poses. */
  estimatedTrail: readonly (readonly [number, number, number])[];
  recordedTrail: readonly (readonly [number, number, number])[];
};

export type SceneCloud = {
  positions: Column<'float32x3'>;
  colors: Column<'uint32'>;
  length: number;
};

export type SceneFrame = {
  egoToLocal: Pose;
  annotations: readonly ObjectAnnotation[];
  detections: readonly DetectedBox[];
  paths: ScenePaths | null;
  layers: SceneLayers;
  dynamicOccupancy?: DynamicOccupancySnapshot;
  occupancyHorizons?: readonly number[];
};

export class SceneFlowColours {
  readonly colors: Column<'uint32'>;
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;

  constructor(device: Device, estimate: SceneFlowEstimate, pointCount: Column<'uint32'>, seconds: Column<'float32'>) {
    this.resources = new GPUResources(device);
    try {
      this.colors = this.resources.column('scene-flow-colours', 'uint32', estimate.flow.length, undefined, Buffer.VERTEX);
      const graph = new StageGraph(device, {id: 'scene-flow-colours'});
      addKernel(graph, {
        id: 'colour-scene-flow-speed',
        invocationCount: estimate.flow.length,
        bindings: [
          ['flow', estimate.flow], ['validity', estimate.validity], ['pointCount', pointCount],
          ['seconds', seconds], ['colors', this.colors, 'write']
        ],
        declarations: SCENE_FLOW_FINITE_WGSL + SCENE_FLOW_PACKED_SPEED_WGSL,
        body: /* wgsl */ `
colors[index] = 0u;
if (index >= pointCount[0]) { return; }
var rgb = vec3f(0.26, 0.27, 0.30);
let row = 3u * index;
let flowVector = vec3f(flow[row], flow[row+1u], flow[row+2u]);
if (validity[index] != 0u && seconds[0] > 0.0 && finiteVector(flowVector)) {
  rgb = vec3f(0.36, 0.49, 0.63);
  if (isDynamicPackedSceneFlow(flowVector, seconds[0])) {
    let speed = length(flowVector) / seconds[0];
    let amount = clamp((speed - ${SCENE_FLOW_DYNAMIC_SPEED}) / (8.0 - ${SCENE_FLOW_DYNAMIC_SPEED}), 0.0, 1.0);
    rgb = mix(vec3f(0.20, 0.83, 0.89), vec3f(1.0, 0.43, 0.10), amount);
  }
}
colors[index] = pack4x8unorm(vec4f(rgb, 1.0));
`
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  run(): void {
    this.resources.submit(this.graph, 'scene-flow-colours');
  }

  destroy(): void {
    this.resources.destroy();
  }
}

class SceneDeck extends Deck<OrbitView> {
  drawsHeld = false;

  override redraw(reason?: string): void {
    if (!this.drawsHeld) super.redraw(reason);
  }

  /** Reconcile and finalize retired layers before their caller-owned buffers are released. */
  reconcileLayers(): void {
    this.layerManager?.updateLayers();
  }
}

export class SceneView {
  readonly ready: Promise<void>;
  private readonly deck: SceneDeck;
  private readonly mapImage: Texture;
  private viewState: OrbitViewState;
  private follow = true;
  /** The point the follow camera tracks, 6 m ahead of the car, in log-local metres. */
  private followAnchor: Position | null = null;
  /** The user's pan away from the follow anchor, in log-local metres; it moves with the car. */
  private followOffset: [number, number, number] = [0, 0, 0];
  /** Called after the user moves the camera, with whether it still follows the car. */
  onCameraChange: ((camera: SceneCamera, follow: boolean) => void) | null = null;
  private laneLines: readonly MapLine[] = [];
  private drivableOutlines: readonly MapLine[] = [];
  private referenceCloud: ReferenceCloud | null = null;
  private cloud: SceneCloud;
  private sceneFlowCloud: SceneCloud | null = null;
  private lastFrame: SceneFrame | null = null;
  private onlineMap: {grid: OnlineMapGrid; snapshot: OnlineMapSnapshot; paths: MapLine[]; raster?: ElevationRaster | null} | null = null;

  constructor(device: Device, canvas: HTMLCanvasElement, pipeline: PerceptionPipeline, mapImage: Texture) {
    this.cloud = {
      positions: pipeline.columns.cloudPositions,
      colors: pipeline.columns.cloudColors,
      length: POINT_CAPACITY
    };
    this.mapImage = mapImage;
    this.viewState = {
      target: [0, 0, 0],
      zoom: DEFAULT_SCENE_CAMERA.zoom,
      minZoom: SCENE_ZOOM_RANGE[0],
      maxZoom: SCENE_ZOOM_RANGE[1],
      rotationX: DEFAULT_SCENE_CAMERA.pitch,
      rotationOrbit: DEFAULT_SCENE_CAMERA.orbit
    };
    let onLoad!: () => void;
    let rejectStartup!: (error: Error) => void;
    this.ready = new Promise<void>((resolve, reject) => {
      onLoad = resolve;
      rejectStartup = reject;
    });
    this.deck = new SceneDeck({
      device,
      onLoad,
      onError: error => {
        rejectStartup(error);
        Deck.defaultProps.onError?.(error);
      },
      canvas,
      width: '100%',
      height: '100%',
      views: new OrbitView({id: 'scene', controller: true, orbitAxis: 'Z'}),
      viewState: this.viewState,
      onViewStateChange: ({viewState}) => {
        // While following, every interaction is relative to the car: keep where the target
        // now sits as an offset from the follow anchor, so the camera keeps tracking the car.
        this.viewState = viewState as OrbitViewState;
        const target = this.viewState.target as Position | undefined;
        if (this.follow && this.followAnchor && target) {
          const anchor = this.followAnchor;
          this.followOffset = [target[0] - anchor[0], target[1] - anchor[1], (target[2] ?? 0) - (anchor[2] ?? 0)];
        }
        this.deck.setProps({viewState: this.viewState});
        this.onCameraChange?.(this.camera, this.follow);
      }
    });
  }

  get camera(): SceneCamera {
    const {rotationOrbit = 0, rotationX = 0, zoom, target} = this.viewState;
    return {
      orbit: rotationOrbit,
      pitch: rotationX,
      zoom: typeof zoom === 'number' ? zoom : DEFAULT_SCENE_CAMERA.zoom,
      target: this.follow ? null : [...(target as Position)]
    };
  }

  /** Point the camera; a target only takes while the camera is not following the car. */
  setCamera(camera: SceneCamera): void {
    this.viewState = {
      ...this.viewState,
      rotationOrbit: camera.orbit,
      rotationX: camera.pitch,
      zoom: camera.zoom,
      ...(camera.target && !this.follow ? {target: camera.target} : {})
    };
    this.deck.setProps({viewState: this.viewState});
  }

  setLanes(lines: readonly MapLine[]): void {
    this.laneLines = lines;
  }

  setDrivableOutlines(lines: readonly MapLine[]): void {
    this.drivableOutlines = lines;
  }

  /** The whole-log reference map. Its arrays are uploaded once and must not change afterwards. */
  setReferenceCloud(cloud: ReferenceCloud | null): void {
    this.referenceCloud = cloud;
  }

  /** Chooses the live cloud: GPU-resident positions and packed colours, drawn in place. */
  setCloud(cloud: SceneCloud): void {
    this.cloud = cloud;
  }

  setSceneFlowCloud(cloud: SceneCloud | null): void {
    this.sceneFlowCloud = cloud;
  }

  /** Unbind and finalize the point layer before the colour stage can release its buffer. */
  clearSceneFlowCloud(): void {
    const hadCloud = this.sceneFlowCloud !== null;
    this.sceneFlowCloud = null;
    if (hadCloud && this.lastFrame) this.show(this.lastFrame, true);
    else this.deck.reconcileLayers();
  }

  setOnlineMap(grid: OnlineMapGrid | null, snapshot: OnlineMapSnapshot | null): boolean {
    if ((this.onlineMap?.snapshot ?? null) === snapshot) return false;
    this.onlineMap = grid && snapshot ? {grid, snapshot, paths: getOnlineMapPaths(grid, snapshot)} : null;
    return true;
  }

  redrawScene(reconcile = false): void {
    if (this.lastFrame) this.show(this.lastFrame, reconcile);
  }

  /** Turning follow on recentres on the car; turning it off leaves the camera where it is. */
  setFollow(follow: boolean): void {
    if (follow && !this.follow) this.followOffset = [0, 0, 0];
    this.follow = follow;
  }

  holdFrameDraws(): void {
    this.deck.drawsHeld = true;
  }

  finishFrameDraws(published: boolean): void {
    try {
      if (!published) {
        // A failed upload may have changed buffers used by the last visible layers.
        this.lastFrame = null;
        this.deck.setProps({layers: []});
      }
      this.deck.reconcileLayers();
    } finally {
      this.deck.drawsHeld = false;
    }
    if (published) this.deck.redraw('perception-frame');
  }

  show(frame: SceneFrame, reconcile = false): void {
    this.lastFrame = frame;
    const {egoToLocal, annotations, detections, paths, layers} = frame;
    const anchor = [...transformPosePoint(egoToLocal, [6, 0, 0])] as Position;
    this.followAnchor = anchor;
    if (this.follow) {
      const [dx, dy, dz] = this.followOffset;
      const target: Position = [anchor[0] + dx, anchor[1] + dy, (anchor[2] ?? 0) + dz];
      this.viewState = {...this.viewState, target};
    }

    const segments: Segment[] = getBoxSegments(
      null,
      egoToLocal,
      [EGO_FOOTPRINT.rear, -EGO_FOOTPRINT.halfWidth, GROUND_HEIGHT],
      [EGO_FOOTPRINT.front, EGO_FOOTPRINT.halfWidth, GROUND_HEIGHT + EGO_FOOTPRINT.height],
      EGO_COLOR
    );
    if (layers.boxes) {
      for (const annotation of annotations) {
        const [length, width, height] = annotation.size;
        segments.push(
          ...getBoxSegments(
            annotation.boxToEgo,
            egoToLocal,
            [-length / 2, -width / 2, -height / 2],
            [length / 2, width / 2, height / 2],
            CATEGORY_COLORS[annotation.category] ?? OTHER_COLOR
          )
        );
      }
    }

    if (layers.detections) {
      for (const box of detections) {
        const [x, y, z] = box.center;
        const [length, width, height] = box.size;
        const cosine = Math.cos(box.heading);
        const sine = Math.sin(box.heading);
        const boxToEgo: Pose = Float64Array.of(cosine, -sine, 0, x, sine, cosine, 0, y, 0, 0, 1, z);
        const color = box.confirmed ? DETECTION_COLOR : TENTATIVE_DETECTION_COLOR;
        segments.push(
          ...getBoxSegments(
            boxToEgo,
            egoToLocal,
            [-length / 2, -width / 2, -height / 2],
            [length / 2, width / 2, height / 2],
            color
          )
        );
        // Where a confirmed, moving track will be in a second.
        const speed = box.velocity ? Math.hypot(box.velocity[0], box.velocity[1]) : 0;
        if (box.confirmed && box.velocity && speed > MOVING_SPEED && speed < IMPLAUSIBLE_SPEED) {
          const top = z + height / 2;
          segments.push({
            source: [...transformPosePoint(egoToLocal, [x, y, top])] as Position,
            target: [
              ...transformPosePoint(egoToLocal, [x + box.velocity[0], y + box.velocity[1], top])
            ] as Position,
            color: VELOCITY_COLOR
          });
        }
      }
    }

    const edge = MAP.minimum + MAP.width * MAP.cellSize;
    const corner = (x: number, y: number) =>
      [...transformPosePoint(egoToLocal, [x, y, GROUND_HEIGHT])] as Position;
    const cloud = this.sceneFlowCloud ?? this.cloud;
    const toGround = (line: ScenePaths['planned'], lift: number) =>
      line.map(([x, y]) => [...transformPosePoint(egoToLocal, [x, y, GROUND_HEIGHT + lift])] as Position);
    const pathLines: MapLine[] = [];
    if (paths && layers.trajectory) {
      // Trails are drawn at the road under each pose, the recorded one first so that odometry
      // shows where it leaves it.
      const toRoad = (trail: ScenePaths['estimatedTrail'], lift: number) =>
        trail.map(([x, y, z]): Position => [x, y, z + GROUND_HEIGHT + lift]);
      pathLines.push(
        {path: toRoad(paths.recordedTrail, 0.06), color: RECORDED_TRAIL_COLOR},
        {path: toRoad(paths.estimatedTrail, 0.08), color: ESTIMATED_TRAIL_COLOR}
      );
    }
    if (paths && layers.route) {
      pathLines.push(
        {path: toGround(paths.driven, 0.1), color: DRIVEN_COLOR},
        {path: toGround(paths.planned, 0.14), color: PLANNED_COLOR}
      );
    }
    const sceneLayers: (Layer | false)[] = [
      layers.map &&
        new BitmapLayer({
          id: 'birds-eye-map',
          image: this.mapImage,
          coordinateSystem: 'cartesian',
          // Image rows run along ego y from the right of the car to its left.
          bounds: [
            corner(MAP.minimum, edge),
            corner(MAP.minimum, MAP.minimum),
            corner(edge, MAP.minimum),
            corner(edge, edge)
          ],
          textureParameters: {minFilter: 'nearest', magFilter: 'nearest'},
          parameters: {depthWriteEnabled: false}
        }),
      layers.reference &&
        this.referenceCloud !== null &&
        new PointCloudLayer({
          id: 'reference-cloud',
          data: {
            length: this.referenceCloud.pointCount,
            attributes: {
              instancePositions: {value: this.referenceCloud.positions, size: 3},
              instanceColors: {value: this.referenceCloud.colors, size: 4, normalized: true}
            }
          },
          coordinateSystem: 'cartesian',
          colorFormat: 'RGBA',
          material: false,
          opacity: 0.55,
          pointSize: 1.5
        }),
      layers.drivable &&
        new PathLayer<MapLine>({
          id: 'drivable-areas',
          data: this.drivableOutlines as MapLine[],
          coordinateSystem: 'cartesian',
          getPath: line => line.path,
          getColor: line => line.color,
          getWidth: 2,
          widthUnits: 'pixels',
          parameters: {depthWriteEnabled: false}
        }),
      layers.lanes &&
        new PathLayer<MapLine>({
          id: 'lane-boundaries',
          data: this.laneLines as MapLine[],
          coordinateSystem: 'cartesian',
          getPath: line => line.path,
          getColor: line => line.color,
          getWidth: 1.5,
          widthUnits: 'pixels',
          parameters: {depthWriteEnabled: false}
        }),
      layers.cloud &&
        new PointCloudLayer({
          // One layer per source buffer: deck.gl keys attribute state by layer id.
          id: `live-cloud-${cloud.positions.buffer.id}-${cloud.colors.buffer.id}`,
          data: {
            length: cloud.length,
            attributes: {
              instancePositions: {buffer: cloud.positions.buffer, size: 3, type: 'float32', stride: 12},
              instanceColors: {buffer: cloud.colors.buffer, size: 4, type: 'unorm8', stride: 4}
            }
          },
          coordinateSystem: 'cartesian',
          colorFormat: 'RGBA',
          material: false,
          pointSize: 2
        }),
      pathLines.length > 0 &&
        new PathLayer<MapLine>({
          id: 'routes',
          data: pathLines,
          coordinateSystem: 'cartesian',
          getPath: line => line.path,
          getColor: line => line.color,
          getWidth: 4,
          widthUnits: 'pixels',
          capRounded: true,
          jointRounded: true,
          parameters: {depthWriteEnabled: false}
        }),
      new LineLayer<Segment>({
        id: 'boxes',
        data: segments,
        coordinateSystem: 'cartesian',
        getSourcePosition: segment => segment.source,
        getTargetPosition: segment => segment.target,
        getColor: segment => segment.color,
        getWidth: 1.5,
        widthUnits: 'pixels'
      })
    ];
    // Optional scene layers.
    if (frame.dynamicOccupancy) sceneLayers.push(...getOccupancyLayers(frame, frame.dynamicOccupancy));

    if (this.onlineMap) sceneLayers.push(...this.getOnlineMapLayers(layers));

    this.deck.setProps({viewState: this.viewState, layers: sceneLayers});
    if (this.deck.drawsHeld) return;
    if (reconcile) this.deck.reconcileLayers();
    this.deck.redraw('perception-frame');
  }

  private getOnlineMapLayers(layers: SceneLayers): (Layer | false)[] {
    const map = this.onlineMap!;
    const {grid} = map;
    if (layers.onlineMapElevation && map.raster === undefined) map.raster = getElevationRaster(grid, map.snapshot);
    const raster = map.raster;
    const [x, y] = grid.origin;
    const right = x + grid.width * grid.cellSize;
    const top = y + grid.height * grid.cellSize;
    return [
      layers.onlineMapElevation && !!raster && new BitmapLayer({
        id: 'online-map-elevation',
        image: raster.image,
        bounds: [[x, top, raster.z], [x, y, raster.z], [right, y, raster.z], [right, top, raster.z]],
        coordinateSystem: 'cartesian',
        textureParameters: {minFilter: 'nearest', magFilter: 'nearest'},
        parameters: {depthWriteEnabled: false}
      }),
      layers.onlineMapLines && new PathLayer<MapLine>({
        id: 'online-map-markings-and-curbs',
        data: map.paths,
        coordinateSystem: 'cartesian',
        getPath: line => line.path,
        getColor: line => line.color,
        getWidth: 2.5,
        widthUnits: 'pixels',
        parameters: {depthWriteEnabled: false}
      })
    ];
  }

  destroy(): void {
    try {
      this.deck.finalize();
    } finally {
      this.deck.drawsHeld = false;
    }
  }
}

const OCCUPANCY_VELOCITY_COLOR: Color = [105, 235, 240, 255];
const FORECAST_COLORS: Readonly<Record<number, Color>> = {
  1: [255, 224, 104, 255],
  2: [255, 130, 218, 245]
};

function getOccupancyLayers(frame: SceneFrame, snapshot: DynamicOccupancySnapshot): Layer[] {
  const layers: Layer[] = [];
  const ground = (x: number, y: number, lift: number): Position =>
    [...transformPosePoint(frame.egoToLocal, [x, y, GROUND_HEIGHT + lift])];
  const makeLayer = (id: string, data: Segment[]) => new LineLayer<Segment>({
    id,
    data,
    coordinateSystem: 'cartesian',
    getSourcePosition: segment => segment.source,
    getTargetPosition: segment => segment.target,
    getColor: segment => segment.color,
    getWidth: 2,
    widthUnits: 'pixels',
    parameters: {depthWriteEnabled: false}
  });

  if (frame.layers.flowField) {
    const arrows: Segment[] = [];
    for (let row = 0; row < MAP.height; row += 4) {
      for (let column = 0; column < MAP.width; column += 4) {
        const cell = row * MAP.width + column;
        if (snapshot.state[cell] !== 3) continue;
        const x = MAP.minimum + (column + 0.5) * MAP.cellSize;
        const y = MAP.minimum + (row + 0.5) * MAP.cellSize;
        const dx = 0.4 * snapshot.velocity[cell * 2];
        const dy = 0.4 * snapshot.velocity[cell * 2 + 1];
        const length = Math.hypot(dx, dy);
        if (!(length > 0) || !Number.isFinite(length)) continue;
        const head = Math.min(0.35, length * 0.4) / length;
        const tip = ground(x + dx, y + dy, 0.05);
        const color = OCCUPANCY_VELOCITY_COLOR;
        arrows.push({source: ground(x, y, 0.05), target: tip, color});
        for (const side of [-1, 1]) {
          const tailX = x + dx - head * (dx + side * dy * 0.5);
          const tailY = y + dy - head * (dy - side * dx * 0.5);
          arrows.push({source: tip, target: ground(tailX, tailY, 0.05), color});
        }
      }
    }
    layers.push(makeLayer('occupancy-velocity', arrows));
  }

  if (frame.layers.occupancyForecast) {
    for (const [index, horizon] of (frame.occupancyHorizons ?? []).entries()) {
      const color = FORECAST_COLORS[horizon];
      if (!color) continue;
      const forecast = snapshot.forecast.subarray(index * MAP_CELLS, (index + 1) * MAP_CELLS);
      const segments: Segment[] = [];
      for (let row = 0; row < MAP.height; row++) {
        for (let column = 0; column < MAP.width; column++) {
          const cell = row * MAP.width + column;
          if (!(forecast[cell] > 0.5)) continue;
          const x = MAP.minimum + column * MAP.cellSize;
          const y = MAP.minimum + row * MAP.cellSize;
          const right = x + MAP.cellSize;
          const top = y + MAP.cellSize;
          const edge = (x0: number, y0: number, x1: number, y1: number) =>
            segments.push({source: ground(x0, y0, 0.08), target: ground(x1, y1, 0.08), color});
          if (column === 0 || forecast[cell - 1] <= 0.5) edge(x, y, x, top);
          if (column === MAP.width - 1 || forecast[cell + 1] <= 0.5) edge(right, y, right, top);
          if (row === 0 || forecast[cell - MAP.width] <= 0.5) edge(x, y, right, y);
          if (row === MAP.height - 1 || forecast[cell + MAP.width] <= 0.5) edge(x, top, right, top);
        }
      }
      layers.push(makeLayer(`occupancy-forecast-${horizon}s`, segments));
    }
  }
  return layers;
}

type ElevationRaster = {image: ImageData; z: number};

function getOnlineMapPaths(grid: OnlineMapGrid, snapshot: OnlineMapSnapshot): MapLine[] {
  const paths: MapLine[] = [];
  for (const line of snapshot.lines) {
    const color: Color = line.kind === ONLINE_MAP_LINE_KIND.marking ? [255, 218, 116, 255] : [84, 226, 235, 255];
    let path: Position[] = [];
    for (const [x, y] of line.path) {
      const cell = mapCell(grid, x, y);
      const z = snapshot.elevation[cell];
      if (snapshot.observed[cell] && Number.isFinite(z)) {
        path.push([x, y, z + 0.04]);
      } else {
        if (path.length > 1) paths.push({path, color});
        path = [];
      }
    }
    if (path.length > 1) paths.push({path, color});
  }
  return paths;
}

function getElevationRaster(grid: OnlineMapGrid, snapshot: OnlineMapSnapshot): ElevationRaster | null {
  const {observed, elevation} = snapshot;
  let lowest = Infinity;
  let highest = -Infinity;
  for (let cell = 0; cell < observed.length; cell++) {
    if (!observed[cell] || !Number.isFinite(elevation[cell])) continue;
    lowest = Math.min(lowest, elevation[cell]);
    highest = Math.max(highest, elevation[cell]);
  }
  if (!Number.isFinite(lowest)) return null;

  const image = new ImageData(grid.width, grid.height);
  const scale = Math.max(highest - lowest, 0.01);
  for (let cell = 0; cell < observed.length; cell++) {
    if (!observed[cell] || !Number.isFinite(elevation[cell])) continue;
    const amount = (elevation[cell] - lowest) / scale;
    const pixel = 4 * cell;
    image.data[pixel] = 38 + 183 * amount;
    image.data[pixel + 1] = 95 + 88 * amount;
    image.data[pixel + 2] = 166 - 86 * amount;
    image.data[pixel + 3] = 148;
  }
  return {image, z: lowest - 0.05};
}
