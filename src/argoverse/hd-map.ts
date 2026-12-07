// Lane boundaries and crosswalks from the Argoverse 2 vector map that ships with each log,
// moved into the log's local frame.

export type MapLine = {
  path: [number, number, number][];
  color: [number, number, number, number];
};

type MapPoint = {x: number; y: number; z: number};
type LaneSegment = {
  left_lane_boundary: MapPoint[];
  right_lane_boundary: MapPoint[];
  left_lane_mark_type: string;
  right_lane_mark_type: string;
};
type MapArchive = {
  lane_segments?: Record<string, LaneSegment>;
  pedestrian_crossings?: Record<string, {edge1: MapPoint[]; edge2: MapPoint[]}>;
  drivable_areas?: Record<string, {area_boundary: MapPoint[]}>;
};

// Colours follow the lane-mark palette of the poopdeck AV cockpit.
const WHITE_MARK: MapLine['color'] = [255, 255, 255, 150];
const YELLOW_MARK: MapLine['color'] = [250, 210, 1, 170];
const UNMARKED: MapLine['color'] = [150, 165, 185, 90];
const CROSSWALK: MapLine['color'] = [190, 120, 235, 170];
const DRIVABLE: MapLine['color'] = [120, 235, 215, 200];

function getMarkColor(markType: string): MapLine['color'] {
  if (markType.includes('YELLOW')) return YELLOW_MARK;
  if (markType.includes('WHITE')) return WHITE_MARK;
  return UNMARKED;
}

export function getMapLines(
  archive: unknown,
  localOrigin: readonly [number, number, number]
): MapLine[] {
  const map = (archive ?? {}) as MapArchive;
  const toLocal = (points: MapPoint[]) =>
    points.map(
      (point): [number, number, number] => [
        point.x - localOrigin[0],
        point.y - localOrigin[1],
        point.z - localOrigin[2] + 0.03
      ]
    );
  const lines: MapLine[] = [];
  for (const lane of Object.values(map.lane_segments ?? {})) {
    lines.push(
      {path: toLocal(lane.left_lane_boundary), color: getMarkColor(lane.left_lane_mark_type)},
      {path: toLocal(lane.right_lane_boundary), color: getMarkColor(lane.right_lane_mark_type)}
    );
  }
  for (const crossing of Object.values(map.pedestrian_crossings ?? {})) {
    lines.push(
      {path: toLocal(crossing.edge1), color: CROSSWALK},
      {path: toLocal(crossing.edge2), color: CROSSWALK}
    );
  }
  return lines;
}

/** Closed outlines of the map's drivable areas in the local frame. */
export function getDrivableOutlines(
  archive: unknown,
  localOrigin: readonly [number, number, number]
): MapLine[] {
  const map = (archive ?? {}) as MapArchive;
  return Object.values(map.drivable_areas ?? {}).map(area => {
    const path = area.area_boundary.map(
      (point): [number, number, number] => [
        point.x - localOrigin[0],
        point.y - localOrigin[1],
        point.z - localOrigin[2] + 0.05
      ]
    );
    if (path.length > 0) path.push(path[0]);
    return {path, color: DRIVABLE};
  });
}
