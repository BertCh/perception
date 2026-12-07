// Normalise traced geometry before publication. Compare continuous intervals so different
// tessellations of a shared stripe contribute only one copy of its arclength.

import type {MapXY} from './online-map-grid';

/** A small registration tolerance for nearly coincident traces. The two bars of a double
 * marking are about 0.2–0.3 m apart and must remain distinct. */
const COINCIDENT_DISTANCE = 0.025;
const COINCIDENT_DIRECTION = 0.995;
const EPSILON = 1e-6;

type Segment = {
  start: MapXY;
  end: MapXY;
  x: number;
  y: number;
  length: number;
};

function lineSegment(start: MapXY, end: MapXY): Segment {
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  const length = Math.hypot(dx, dy);
  return {start, end, x: dx / length, y: dy / length, length};
}

function pointAlong(segment: Segment, metres: number): MapXY {
  if (metres <= EPSILON) return segment.start;
  if (metres >= segment.length - EPSILON) return segment.end;
  return [segment.start[0] + segment.x * metres, segment.start[1] + segment.y * metres];
}

function project(segment: Segment, [x, y]: MapXY): number {
  return (x - segment.start[0]) * segment.x + (y - segment.start[1]) * segment.y;
}

function lateralDistance(segment: Segment, [x, y]: MapXY): number {
  return Math.abs((x - segment.start[0]) * segment.y - (y - segment.start[1]) * segment.x);
}

function sharedInterval(segment: Segment, existing: Segment): [number, number] | null {
  const alignment = segment.x * existing.x + segment.y * existing.y;
  if (Math.abs(alignment) < COINCIDENT_DIRECTION) return null;
  // Find where the later segment's projection enters and leaves the retained segment.
  // A nearly coincident endpoint that projects onto the retained end thus shares it.
  const offset = project(existing, segment.start);
  const a = -offset / alignment;
  const b = (existing.length - offset) / alignment;
  const start = Math.max(0, Math.min(a, b));
  const end = Math.min(segment.length, Math.max(a, b));
  if (end - start <= EPSILON) return null;
  if (lateralDistance(existing, pointAlong(segment, start)) > COINCIDENT_DISTANCE ||
      lateralDistance(existing, pointAlong(segment, end)) > COINCIDENT_DISTANCE) return null;
  return [start, end];
}

/** Give earlier paths precedence and keep only novel portions of later segments. The caller
 * orders stripe proposals by support and applies this separately to paint and curbs. */
export function trimRepeatedSegments(paths: readonly (readonly MapXY[])[]): MapXY[][] {
  const kept: Segment[] = [];
  const result: MapXY[][] = [];
  for (const path of paths) {
    let current: MapXY[] | undefined;
    let attachment: MapXY | undefined;
    for (let i = 1; i < path.length; i++) {
      const segment = lineSegment(path[i - 1], path[i]);
      if (segment.length <= EPSILON) continue;
      const shared: {from: number; to: number; retained: Segment}[] = [];
      for (const existing of kept) {
        const interval = sharedInterval(segment, existing);
        if (interval) shared.push({from: interval[0], to: interval[1], retained: existing});
      }
      shared.sort((a, b) => a.from - b.from);
      let cursor = 0;
      const add = (end: number, endAttachment?: MapXY) => {
        if (end - cursor <= EPSILON) return;
        const a = attachment ?? pointAlong(segment, cursor);
        const b = endAttachment ?? pointAlong(segment, end);
        const piece = lineSegment(a, b);
        if (piece.length <= EPSILON) return;
        if (!current) {
          current = [a];
          result.push(current);
        }
        current.push(b);
        kept.push(piece);
      };
      for (const {from, to, retained} of shared) {
        if (to <= cursor + EPSILON) continue;
        const enter = pointAlong(retained, project(retained, pointAlong(segment, from)));
        if (current && from <= EPSILON) {
          // The preceding piece ends here, possibly on a different source segment.
          const last = current.length - 1;
          const adjusted = lineSegment(current[last - 1], enter);
          if (adjusted.length > EPSILON) {
            current[last] = enter;
            kept[kept.length - 1] = adjusted;
          } else {
            current.pop();
            kept.pop();
            if (current.length === 1) result.pop();
          }
        } else {
          add(from, enter);
        }
        cursor = to;
        // If overlap continues to this segment's end, the next extension starts here.
        attachment = pointAlong(retained, project(retained, pointAlong(segment, to)));
        current = undefined;
      }
      if (segment.length - cursor > EPSILON) {
        add(segment.length);
        attachment = undefined;
      }
    }
  }
  return result;
}

export function topologyKey(point: MapXY): string {
  return `${Math.round(point[0] / EPSILON)},${Math.round(point[1] / EPSILON)}`;
}

/** An endpoint on another path becomes a node on both paths. Shared interior vertices and
 * nonconsecutive revisits are also junctions. Crossings without shared vertices keep separate edges. */
export function splitAtJunctions(paths: readonly (readonly MapXY[])[]): MapXY[][] {
  const incidence = new Map<string, {point: MapXY; first: number; shared: boolean; endpoint: boolean}>();
  for (const [line, path] of paths.entries()) {
    let previous: string | undefined;
    for (const [i, point] of path.entries()) {
      const key = topologyKey(point);
      const endpoint = i === 0 || i === path.length - 1;
      const entry = incidence.get(key);
      if (entry) {
        entry.shared ||= line !== entry.first || key !== previous;
        entry.endpoint ||= endpoint;
      } else {
        incidence.set(key, {point, first: line, shared: false, endpoint});
      }
      previous = key;
    }
  }
  const endpoints = [...incidence.values()].filter(entry => entry.endpoint);
  const pieces: MapXY[][] = [];
  for (const [line, path] of paths.entries()) {
    if (path.length < 2) continue;
    let piece: MapXY[] = [path[0]];
    function finish(point: MapXY): void {
      piece.push(point);
      pieces.push(piece);
      piece = [point];
    }
    for (let i = 1; i < path.length; i++) {
      const point = path[i];
      const segment = lineSegment(path[i - 1], point);
      if (segment.length <= EPSILON) continue;
      const cuts = endpoints.flatMap(entry => {
        if (!entry.shared && entry.first === line) return [];
        const t = project(segment, entry.point);
        if (t <= EPSILON || t >= segment.length - EPSILON || lateralDistance(segment, entry.point) > EPSILON) return [];
        return [{t, point: entry.point}];
      }).sort((a, b) => a.t - b.t);
      for (const cut of cuts) finish(cut.point);
      if (i < path.length - 1 && incidence.get(topologyKey(point))?.shared) finish(point);
      else piece.push(point);
    }
    if (piece.length > 1) pieces.push(piece);
  }
  return pieces;
}
