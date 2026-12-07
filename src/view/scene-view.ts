// The 3D scene: deck.gl 10 on the pipeline's WebGPU device, in the log's local metric frame.
// The cloud and the map image are drawn straight from GPU-resident pipeline outputs.

import {Deck, OrbitView, type Layer, type OrbitViewState} from '@deck.gl/core';
import {BitmapLayer, LineLayer, PathLayer, PointCloudLayer} from '@deck.gl/layers';
import type {Device, Texture} from '@luma.gl/core';
import {transformPosePoint} from '@luma-contributors/analysis/analysis-core';
import type {ObjectAnnotation, Pose} from '../argoverse/log';
import type {DetectedBox} from '../stages/objects';
import type {MapLine} from '../argoverse/hd-map';
import type {ReferenceCloud} from '../argoverse/reference-tiles';
import type {Column} from '../gpu/resources';
import {MAP, POINT_CAPACITY, type PerceptionPipeline} from '../perception/pipeline';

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
};

export class SceneView {
  private readonly deck: Deck<OrbitView>;
  private readonly mapImage: Texture;
  private viewState: OrbitViewState;
  private follow = true;
  private laneLines: readonly MapLine[] = [];
  private drivableOutlines: readonly MapLine[] = [];
  private referenceCloud: ReferenceCloud | null = null;
  private cloud: SceneCloud;

  constructor(device: Device, canvas: HTMLCanvasElement, pipeline: PerceptionPipeline, mapImage: Texture) {
    this.cloud = {
      positions: pipeline.columns.cloudPositions,
      colors: pipeline.columns.cloudColors,
      length: POINT_CAPACITY
    };
    this.mapImage = mapImage;
    this.viewState = {
      target: [0, 0, 0],
      zoom: 3.4,
      minZoom: 0.5,
      maxZoom: 8,
      rotationX: 38,
      rotationOrbit: -120
    };
    this.deck = new Deck<OrbitView>({
      device,
      canvas,
      width: '100%',
      height: '100%',
      views: new OrbitView({id: 'scene', controller: true, orbitAxis: 'Z'}),
      viewState: this.viewState,
      onViewStateChange: ({viewState, interactionState}) => {
        // Panning releases the follow camera; rotating and zooming keep it.
        if (interactionState.isPanning) this.follow = false;
        this.viewState = viewState as OrbitViewState;
        this.deck.setProps({viewState: this.viewState});
      }
    });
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

  setFollow(follow: boolean): void {
    this.follow = follow;
  }

  show(frame: SceneFrame): void {
    const {egoToLocal, annotations, detections, paths, layers} = frame;
    if (this.follow) {
      const target = [...transformPosePoint(egoToLocal, [6, 0, 0])] as Position;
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
    const cloud = this.cloud;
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
    this.deck.setProps({viewState: this.viewState, layers: sceneLayers});
    this.deck.redraw('perception-frame');
  }

  destroy(): void {
    this.deck.finalize();
  }
}
