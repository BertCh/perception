// Argoverse 2 occupancy, velocity and forecasting references. All geometry and statistics
// are evaluated on the CPU in float64, independent of the GPU state update.

import type {ArgoverseLog, ObjectAnnotation, Pose} from '../argoverse/log';
import {MAP, MAP_CELLS} from '../perception/birds-eye-map';
import type {DynamicOccupancySnapshot} from './dynamic-occupancy';
import {MINIMUM_INTERIOR_POINTS} from './occupied-objects';
import {composePoses, invertPose} from './odometry-trajectory';

const FOOTPRINT_MARGIN = MAP.cellSize * Math.SQRT2 / 2;
const MOVING_SPEED = 1;
const STATIC_EXCLUSION_MARGIN = 0.75;
const FORECAST_REGION_MARGIN = 2;
const FUTURE_TOLERANCE_SECONDS = 0.055;
type XY = readonly [number, number];

export type OccupancyReferenceBox = {
  trackId: string;
  boxToEgo: Pose;
  size: ObjectAnnotation['size'];
  eligible: boolean;
  /** Null if neither adjacent sweep contains this track. */
  velocity: XY | null;
  moving: boolean;
};
export type OccupancyForecastBox = Pick<OccupancyReferenceBox, 'trackId' | 'boxToEgo' | 'size'>;
export type OccupancyFrameReference = {
  boxes: readonly OccupancyReferenceBox[];
  /** One entry per horizon. Empty if no eligible future timestamp or moving track is available. */
  future: readonly (readonly OccupancyForecastBox[])[];
};

type ReferenceLog = Pick<ArgoverseLog, 'sweepTimestamps' | 'getAnnotations' | 'getEgoToCity'>;
type TimedBoxes = {seconds: number; egoToCity: Pose; boxes: ReadonlyMap<string, ObjectAnnotation>};

export class ArgoverseOccupancyReference {
  private readonly sweeps: readonly TimedBoxes[];

  constructor(log: ReferenceLog) {
    const first = log.sweepTimestamps[0];
    this.sweeps = log.sweepTimestamps.map((timestamp, index) => ({
      seconds: Number(timestamp - first) / 1e9,
      egoToCity: log.getEgoToCity(timestamp),
      boxes: new Map(log.getAnnotations(index).map(box => [box.trackId, box]))
    }));
  }

  getFrame(index: number, horizons: readonly number[]): OccupancyFrameReference {
    const current = this.sweeps[index];
    const cityToEgo = invertPose(current.egoToCity);
    const boxes = [...current.boxes.values()].map(box => {
      const {trackId, boxToEgo, size, interiorPointCount} = box;
      const velocity = this.boxVelocity(index, trackId, cityToEgo);
      const maximumX = MAP.minimum + MAP.width * MAP.cellSize;
      const maximumY = MAP.minimum + MAP.height * MAP.cellSize;
      const eligible = interiorPointCount >= MINIMUM_INTERIOR_POINTS &&
        boxToEgo[3] > MAP.minimum && boxToEgo[3] < maximumX &&
        boxToEgo[7] > MAP.minimum && boxToEgo[7] < maximumY;
      return {
        trackId, boxToEgo, size, eligible, velocity,
        moving: velocity !== null && Math.hypot(...velocity) > MOVING_SPEED
      };
    });
    const future = horizons.map(horizon => {
      const target = current.seconds + horizon;
      let nearest: TimedBoxes | undefined;
      for (let i = index + 1; i < this.sweeps.length; i++) {
        const sweep = this.sweeps[i];
        if (Math.abs(sweep.seconds - target) > FUTURE_TOLERANCE_SECONDS) {
          if (sweep.seconds > target) break;
          continue;
        }
        if (!nearest || Math.abs(sweep.seconds - target) < Math.abs(nearest.seconds - target)) nearest = sweep;
      }
      if (!nearest) return [];
      const futureToCurrent = composePoses(nearest.egoToCity, cityToEgo);
      const footprints: OccupancyForecastBox[] = [];
      for (const box of boxes) {
        if (!box.moving) continue;
        const futureBox = nearest.boxes.get(box.trackId);
        if (!futureBox) continue;
        footprints.push({
          trackId: box.trackId, size: futureBox.size,
          boxToEgo: composePoses(futureBox.boxToEgo, futureToCurrent)
        });
      }
      return footprints;
    });
    return {boxes, future};
  }

  private boxVelocity(index: number, track: string, cityToEgo: Pose): XY | null {
    const current = this.sweeps[index];
    const previous = this.sweeps[index - 1];
    const next = this.sweeps[index + 1];
    const start = previous?.boxes.has(track) ? previous : current;
    const end = next?.boxes.has(track) ? next : current;
    if (start === end || end.seconds <= start.seconds) return null;
    const a = composePoses(start.boxes.get(track)!.boxToEgo, start.egoToCity);
    const b = composePoses(end.boxes.get(track)!.boxToEgo, end.egoToCity);
    const dt = end.seconds - start.seconds;
    const dx = (b[3] - a[3]) / dt;
    const dy = (b[7] - a[7]) / dt;
    const dz = (b[11] - a[11]) / dt;
    return [
      cityToEgo[0] * dx + cityToEgo[1] * dy + cityToEgo[2] * dz,
      cityToEgo[4] * dx + cityToEgo[5] * dy + cityToEgo[6] * dz
    ];
  }
}

/** Visits cell centres in the same padded, level footprint used by OccupiedObjectsStage. */
export function forEachOccupancyFootprintCell(
  box: Pick<OccupancyForecastBox, 'boxToEgo' | 'size'>,
  visit: (cell: number) => void,
  extraMargin = 0
): void {
  const {boxToEgo: pose, size} = box;
  const norm = Math.hypot(pose[0], pose[4]) || 1;
  const c = pose[0] / norm;
  const s = pose[4] / norm;
  const x = pose[3];
  const y = pose[7];
  const along = size[0] / 2 + FOOTPRINT_MARGIN + extraMargin;
  const across = size[1] / 2 + FOOTPRINT_MARGIN + extraMargin;
  const columnOf = (p: number) => (p - MAP.minimum) / MAP.cellSize - 0.5;
  const rx = Math.abs(c) * along + Math.abs(s) * across;
  const ry = Math.abs(s) * along + Math.abs(c) * across;
  const left = Math.max(0, Math.ceil(columnOf(x - rx)));
  const right = Math.min(MAP.width - 1, Math.floor(columnOf(x + rx)));
  const bottom = Math.max(0, Math.ceil(columnOf(y - ry)));
  const top = Math.min(MAP.height - 1, Math.floor(columnOf(y + ry)));
  for (let row = bottom; row <= top; row++) {
    const dy = MAP.minimum + (row + 0.5) * MAP.cellSize - y;
    for (let column = left; column <= right; column++) {
      const dx = MAP.minimum + (column + 0.5) * MAP.cellSize - x;
      if (Math.abs(dx * c + dy * s) <= along && Math.abs(dy * c - dx * s) <= across) {
        visit(row * MAP.width + column);
      }
    }
  }
}

type ForecastCounts = {truth: number; intersection: number; union: number; baselineIntersection: number; baselineUnion: number};
type FrameState = Pick<DynamicOccupancySnapshot, 'state' | 'velocity' | 'forecast' | 'logOdds'>;
type LandingCounts = {intersection: number; landedCells: number};
type TrackForecast = {
  futureFootprintCells: number;
  eligibleTrackSweeps: number;
  scoredTrackSweeps: number;
  donorCells: number;
  dynamicDonorCells: number;
  estimated: LandingCounts;
  stationary: LandingCounts;
  annotated: LandingCounts;
};
const newLandingCounts = (): LandingCounts => ({intersection: 0, landedCells: 0});
const newTrackForecast = (): TrackForecast => ({
  futureFootprintCells: 0, eligibleTrackSweeps: 0, scoredTrackSweeps: 0, donorCells: 0, dynamicDonorCells: 0,
  estimated: newLandingCounts(), stationary: newLandingCounts(), annotated: newLandingCounts()
});

const ratio = (n: number, d: number) => d ? n / d : null;
function median(values: readonly number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return (sorted[middle] + sorted[Math.floor((sorted.length - 1) / 2)]) / 2;
}

function errors(values: readonly number[]) {
  return {
    count: values.length,
    mean: ratio(values.reduce((sum, value) => sum + value, 0), values.length),
    median: median(values)
  };
}

function preferOwner(candidate: OccupancyReferenceBox, prior: OccupancyReferenceBox | undefined, cell: number): boolean {
  if (!prior) return true;
  if (candidate.moving !== prior.moving) return candidate.moving;
  if ((candidate.velocity === null) !== (prior.velocity === null)) return candidate.velocity !== null;
  const x = MAP.minimum + (cell % MAP.width + 0.5) * MAP.cellSize;
  const y = MAP.minimum + (Math.floor(cell / MAP.width) + 0.5) * MAP.cellSize;
  const distance = (box: OccupancyReferenceBox) => (x - box.boxToEgo[3]) ** 2 + (y - box.boxToEgo[7]) ** 2;
  const a = distance(candidate);
  const b = distance(prior);
  return a < b || (a === b && candidate.trackId < prior.trackId);
}

function forecastCounts(): ForecastCounts {
  return {truth: 0, intersection: 0, union: 0, baselineIntersection: 0, baselineUnion: 0};
}

function scoreForecast(
  counts: ForecastCounts, snapshot: FrameState, horizon: number,
  boxes: readonly OccupancyForecastBox[], currentBoxes: ReadonlyMap<string, OccupancyReferenceBox>
): void {
  if (!boxes.length) return;
  const truth = new Uint8Array(MAP_CELLS);
  const region = new Uint8Array(MAP_CELLS);
  let hasTruth = false;
  const markTruth = (cell: number) => { truth[cell] = 1; hasTruth = true; };
  const markRegion = (cell: number) => { region[cell] = 1; };
  for (const box of boxes) {
    forEachOccupancyFootprintCell(box, markTruth);
    forEachOccupancyFootprintCell(box, markRegion, FORECAST_REGION_MARGIN);
    const current = currentBoxes.get(box.trackId);
    if (current) forEachOccupancyFootprintCell(current, markRegion, FORECAST_REGION_MARGIN);
  }
  if (!hasTruth) return;
  for (let cell = 0; cell < MAP_CELLS; cell++) {
    if (!region[cell]) continue;
    const target = truth[cell] !== 0;
    const prediction = snapshot.forecast[horizon * MAP_CELLS + cell] > 0.5;
    const baseline = snapshot.state[cell] >= 2;
    counts.truth += Number(target);
    counts.intersection += Number(target && prediction);
    counts.union += Number(target || prediction);
    counts.baselineIntersection += Number(target && baseline);
    counts.baselineUnion += Number(target || baseline);
  }
}

function summarizeForecast({truth, intersection, union, baselineIntersection, baselineUnion}: ForecastCounts) {
  return {
    futureFootprintCells: truth, intersection, union, baselineIntersection, baselineUnion,
    recall: ratio(intersection, truth), iou: ratio(intersection, union),
    baselineRecall: ratio(baselineIntersection, truth), baselineIoU: ratio(baselineIntersection, baselineUnion)
  };
}

function probability(logOdds: number): number {
  return 1 / (1 + Math.exp(-logOdds / 1024));
}

/** Replays the forecast blend for one track. Coverage and blending use float64 here. */
function scoreLandings(
  counts: LandingCounts, snapshot: FrameState, truth: ReadonlySet<number>,
  donors: readonly number[], displacement: (cell: number) => XY
): void {
  const splats = new Map<number, {coverage: number; occupied: number}>();
  for (const source of donors) {
    const [dx, dy] = displacement(source);
    const x = source % MAP.width + dx / MAP.cellSize;
    const y = Math.floor(source / MAP.width) + dy / MAP.cellSize;
    if (!(x > -1 && x < MAP.width && y > -1 && y < MAP.height)) continue;
    const p = probability(snapshot.logOdds[source]);
    const left = Math.floor(x);
    const bottom = Math.floor(y);
    for (let row = bottom; row <= bottom + 1; row++) {
      for (let column = left; column <= left + 1; column++) {
        if (column < 0 || column >= MAP.width || row < 0 || row >= MAP.height) continue;
        const weight = (1 - Math.abs(x - column)) * (1 - Math.abs(y - row));
        if (weight <= 0) continue;
        const cell = row * MAP.width + column;
        const tally = splats.get(cell) ?? {coverage: 0, occupied: 0};
        tally.coverage += weight;
        tally.occupied += weight * p;
        splats.set(cell, tally);
      }
    }
  }
  for (const [cell, {coverage, occupied}] of splats) {
    const prior = snapshot.state[cell] === 1 ? probability(snapshot.logOdds[cell]) : 0.5;
    const filled = Math.min(1, coverage);
    if (prior * (1 - filled) + (occupied / coverage) * filled > 0.5) {
      counts.landedCells++;
      if (truth.has(cell)) counts.intersection++;
    }
  }
}

function scoreTrackForecast(
  counts: TrackForecast, snapshot: FrameState, seconds: number,
  futureBoxes: readonly OccupancyForecastBox[], currentBoxes: ReadonlyMap<string, OccupancyReferenceBox>,
  occupiedByTrack: ReadonlyMap<string, readonly number[]>
): void {
  for (const future of futureBoxes) {
    const current = currentBoxes.get(future.trackId);
    if (!current) continue;
    const truth = new Set<number>();
    forEachOccupancyFootprintCell(future, cell => truth.add(cell));
    if (!truth.size) continue;
    counts.eligibleTrackSweeps++;
    const donors = occupiedByTrack.get(future.trackId);
    if (!donors?.length) continue;
    counts.scoredTrackSweeps++;
    counts.futureFootprintCells += truth.size;
    counts.donorCells += donors.length;
    counts.dynamicDonorCells += donors.filter(cell => snapshot.state[cell] === 3).length;
    const displacement: XY = [
      future.boxToEgo[3] - current.boxToEgo[3], future.boxToEgo[7] - current.boxToEgo[7]
    ];
    const stationary: XY = [0, 0];
    scoreLandings(counts.estimated, snapshot, truth, donors,
      cell => [seconds * snapshot.velocity[2 * cell], seconds * snapshot.velocity[2 * cell + 1]]);
    scoreLandings(counts.stationary, snapshot, truth, donors, () => stationary);
    scoreLandings(counts.annotated, snapshot, truth, donors, () => displacement);
  }
}

function summarizeTrackForecast(stats: TrackForecast) {
  const {futureFootprintCells} = stats;
  const summarize = ({intersection, landedCells}: LandingCounts) => {
    const union = futureFootprintCells + landedCells - intersection;
    return {
      intersection, landedCells, union,
      recall: ratio(intersection, futureFootprintCells), iou: ratio(intersection, union)
    };
  };
  return {
    ...stats, estimated: summarize(stats.estimated), stationary: summarize(stats.stationary),
    annotated: summarize(stats.annotated)
  };
}

/** Accumulates cell / object counts over sweeps, keeping only samples needed for medians. */
export class DynamicOccupancyMetrics {
  private frames = 0;
  private eligible = 0;
  private found = 0;
  private occupiedRoad = 0;
  private occupiedRoadInBoxes = 0;
  private drivable = [0, 0, 0, 0];
  private observed = 0;
  private movingCellErrors: number[] = [];
  private movingObjectErrors: number[] = [];
  private movingFootprintCells = 0;
  private movingDynamicCells = 0;
  private movingLidar?: {positiveCells: number; occupiedAfterPositive: number; dynamicAfterPositive: number};
  private eligibleMovingObjectSweeps = 0;
  private readonly eligibleMovingTracks = new Set<string>();
  private readonly scoredMovingTracks = new Set<string>();
  private staticCellErrors: number[] = [];
  private outsideMoving = 0;
  private outsideMovingSpeed = 0;
  private falseDynamic = 0;
  private falseDynamicSpeed = 0;
  private readonly horizons: readonly number[];
  private readonly forecast: ForecastCounts[];
  private readonly forecastSupported: ForecastCounts[];
  private readonly trackForecast: TrackForecast[];
  /** Pass these horizons to getFrame. Extra horizons only score source-conditioned landings. */
  readonly referenceHorizons: readonly number[];

  constructor(horizons: readonly number[], diagnosticHorizons: readonly number[] = []) {
    this.horizons = [...horizons];
    this.referenceHorizons = Object.freeze([...horizons, ...diagnosticHorizons]);
    this.forecast = horizons.map(forecastCounts);
    this.forecastSupported = horizons.map(forecastCounts);
    this.trackForecast = this.referenceHorizons.map(newTrackForecast);
  }

  addFrame(snapshot: FrameState, drivable: ArrayLike<number>, reference: OccupancyFrameReference,
    directLidarOdds?: ArrayLike<number>): void {
    if (snapshot.state.length !== MAP_CELLS || drivable.length !== MAP_CELLS ||
        snapshot.logOdds.length !== MAP_CELLS || snapshot.velocity.length !== 2 * MAP_CELLS ||
        snapshot.forecast.length !== this.horizons.length * MAP_CELLS ||
        reference.future.length !== this.referenceHorizons.length ||
        (directLidarOdds && directLidarOdds.length !== MAP_CELLS)) {
      throw new Error('Occupancy metrics need MAP layout and matching forecast horizons');
    }
    const {state, velocity} = snapshot;
    const owner = new Int32Array(MAP_CELLS).fill(-1);
    const nearMoving = new Uint8Array(MAP_CELLS);
    this.frames++;
    const occupiedByTrack = new Map<string, number[]>();
    const lidar = directLidarOdds
      ? (this.movingLidar ??= {positiveCells: 0, occupiedAfterPositive: 0, dynamicAfterPositive: 0})
      : undefined;
    for (const [index, box] of reference.boxes.entries()) {
      let inGrid = false;
      let found = false;
      const x: number[] = [];
      const y: number[] = [];
      const donors: number[] = [];
      forEachOccupancyFootprintCell(box, cell => {
        inGrid = true;
        if (state[cell] >= 2) {
          found = true;
          if (box.moving) {
            donors.push(cell);
            x.push(velocity[2 * cell]);
            y.push(velocity[2 * cell + 1]);
          }
        }
        if (preferOwner(box, reference.boxes[owner[cell]], cell)) owner[cell] = index;
      });
      if (box.eligible) {
        this.eligible++;
        if (found) this.found++;
      }
      if (donors.length) occupiedByTrack.set(box.trackId, donors);
      if (!box.moving) continue;
      forEachOccupancyFootprintCell(box, cell => { nearMoving[cell] = 1; }, STATIC_EXCLUSION_MARGIN);
      if (inGrid) {
        this.eligibleMovingObjectSweeps++;
        this.eligibleMovingTracks.add(box.trackId);
      }
      if (x.length && box.velocity) {
        this.scoredMovingTracks.add(box.trackId);
        this.movingObjectErrors.push(Math.hypot(median(x)! - box.velocity[0], median(y)! - box.velocity[1]));
      }
    }

    for (let cell = 0; cell < MAP_CELLS; cell++) {
      const classification = state[cell];
      if (classification > 0) this.observed++;
      const box = reference.boxes[owner[cell]];
      if (drivable[cell]) {
        this.drivable[classification]++;
        if (classification >= 2) {
          this.occupiedRoad++;
          if (box) this.occupiedRoadInBoxes++;
        }
      }
      if (box?.moving) {
        this.movingFootprintCells++;
        if (classification === 3) this.movingDynamicCells++;
        if (lidar && directLidarOdds![cell] > 0) {
          lidar.positiveCells++;
          lidar.occupiedAfterPositive += Number(classification >= 2);
          lidar.dynamicAfterPositive += Number(classification === 3);
        }
      }
      if (classification < 2) continue;
      const x = velocity[2 * cell];
      const y = velocity[2 * cell + 1];
      if (box?.velocity) {
        const epe = Math.hypot(x - box.velocity[0], y - box.velocity[1]);
        if (box.moving) {
          this.movingCellErrors.push(epe);
        } else {
          this.staticCellErrors.push(epe);
        }
      }
      if (!nearMoving[cell]) {
        const speed = Math.hypot(x, y);
        this.outsideMoving++;
        this.outsideMovingSpeed += speed;
        if (classification === 3) {
          this.falseDynamic++;
          this.falseDynamicSpeed += speed;
        }
      }
    }
    const boxesByTrack = new Map(reference.boxes.map(box => [box.trackId, box]));
    for (const [horizon, boxes] of reference.future.entries()) {
      if (horizon < this.horizons.length) {
        scoreForecast(this.forecast[horizon], snapshot, horizon, boxes, boxesByTrack);
        const withOccupancy = boxes.filter(box => occupiedByTrack.has(box.trackId));
        scoreForecast(this.forecastSupported[horizon], snapshot, horizon, withOccupancy, boxesByTrack);
      }
      scoreTrackForecast(this.trackForecast[horizon], snapshot, this.referenceHorizons[horizon],
        boxes, boxesByTrack, occupiedByTrack);
    }
  }

  summarize() {
    const road = this.drivable.reduce((sum, count) => sum + count, 0);
    return {
      frames: this.frames,
      occupancy: {
        eligibleObjects: this.eligible, foundObjects: this.found,
        objectRecall: ratio(this.found, this.eligible),
        occupiedRoadCells: this.occupiedRoad,
        occupiedRoadShareInBoxes: ratio(this.occupiedRoadInBoxes, this.occupiedRoad),
        drivableCells: road,
        drivableFree: ratio(this.drivable[1], road),
        drivableUnknown: ratio(this.drivable[0], road),
        drivableOccupied: ratio(this.drivable[2] + this.drivable[3], road),
        observedGridShare: ratio(this.observed, this.frames * MAP_CELLS)
      },
      velocity: {
        movingCells: errors(this.movingCellErrors), movingObjects: errors(this.movingObjectErrors),
        movingCoverage: {
          footprintCells: this.movingFootprintCells, occupiedCells: this.movingCellErrors.length,
          dynamicCells: this.movingDynamicCells, directLidar: this.movingLidar ? {...this.movingLidar} : null,
          occupiedFootprintShare: ratio(this.movingCellErrors.length, this.movingFootprintCells),
          eligibleObjectSweeps: this.eligibleMovingObjectSweeps, scoredObjectSweeps: this.movingObjectErrors.length,
          scoredObjectShare: ratio(this.movingObjectErrors.length, this.eligibleMovingObjectSweeps),
          eligibleTracks: this.eligibleMovingTracks.size, scoredTracks: this.scoredMovingTracks.size
        },
        staticBoxCells: errors(this.staticCellErrors),
        outsideMovingCells: this.outsideMoving,
        falseDynamicCells: this.falseDynamic,
        staticFalseMotion: ratio(this.falseDynamic, this.outsideMoving),
        staticMeanSpeed: ratio(this.outsideMovingSpeed, this.outsideMoving),
        falseDynamicMeanSpeed: ratio(this.falseDynamicSpeed, this.falseDynamic)
      },
      forecast: this.forecast.map((counts, index) => ({
        horizon: this.horizons[index], ...summarizeForecast(counts),
        withCurrentOccupancy: summarizeForecast(this.forecastSupported[index])
      })),
      sourceConditionedForecast: this.trackForecast.map((stats, index) => ({
        horizon: this.referenceHorizons[index], ...summarizeTrackForecast(stats)
      }))
    };
  }
}
