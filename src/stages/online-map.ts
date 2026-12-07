// Reconstruct a world-fixed HD map from successive ego-frame LiDAR sweeps and the object
// stage's per-return SMRF ground mask. The HD map is used only for scoring.
//
//   accumulate  sweep range histograms, bright-return votes and fixed-point terrain bins (WGSL)
//   derive      toolkit Horn derivatives and a rank-median height band, then CPU road reachability
//               and oriented curb, paint continuity and zebra tests (WGSL)
//   vectorise   toolkit Zhang–Suen skeletons, CPU trace linking, toolkit GPU Douglas–Peucker
//   compare     toolkit crosswalk mask IoU, CPU clipping, sampling and nearest-neighbour scores

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUTerrainDerivatives, getGPUTerrainDerivativesParameterValues} from '@luma-contributors/analysis/gpu-terrain';
import {GPUPerceptionMetrics, GPURasterRankFilter, GPURasterSkeleton} from '@luma-contributors/analysis/raster-analysis';
import {GPUResources, StageGraph, addKernel, rasterBand, readColumn, type Column} from '../gpu/resources';
import {ONLINE_MAP_RANGE, type OnlineMapGrid, type MapXY} from './online-map-grid';
import {packOnlineMapReflectance, type OnlineMapReflectance} from './online-map-lidar';
import {
  TERRAIN_STRIDE, EVIDENCE_STRIDE, ONLINE_MAP_MINIMUM_RETURNS,
  addOnlineMapAccumulation, addOnlineMapCrossingMeans, addOnlineMapCurbEvidence, addOnlineMapMarkings, addOnlineMapMeans,
  addOnlineMapVoteContrast, allocateIntensityBackground,
  type OnlineMapInputs
} from './online-map-kernels';
import {dissolveDrivableBoundaries, rasteriseMapPolygons, type OnlineMapReference} from './online-map-reference';
import {maskSamples, sampleObservedLines, scoreCurbs, scoreElevation, scoreMarkings, scoreMaskIoU} from './online-map-metrics';
import {buildCurbBarriers, findRoadSurface, paintInterior} from './online-map-road';
import {ONLINE_MAP_LINE_KIND, vectoriseOnlineMap, type OnlineMapPolyline} from './online-map-vectorise';

export {ONLINE_MAP_CELL_SIZE, ONLINE_MAP_RANGE, gridForTrajectory, type OnlineMapGrid} from './online-map-grid';
export type {OnlineMapInputs} from './online-map-kernels';

const THINNING_ITERATIONS = 24;
const POSE_WORDS = 12;
const WORD_BASE = 0x100000000;

export type OnlineMapOptions = {
  maximumRange?: number;
  minimumGroundReturns?: number;
  reference?: OnlineMapReference;
};

/** Raster bands in row-major order, increasing x along columns and y along rows. */
export type OnlineMapColumns = {
  observed: Column<'uint32'>;
  /** Mean height relative to log.localOrigin.z, in metres. NaN without support. */
  elevation: Column<'float32'>;
  /** Horn slope in degrees. A pixel and all its stencil neighbours must be observed. */
  slope: Column<'float32'>;
  slopeValidity: Column<'uint32'>;
  roadSurface: Column<'uint32'>;
  /** Mean background-subtracted intensity for returns within 10 m, in intensity codes. */
  normalisedIntensity: Column<'float32'>;
  /** Fraction of supported LiDAR ground returns voting bright for this cell. */
  paintEvidence: Column<'float32'>;
  curbMask: Column<'uint32'>;
  /** All retroreflective paint candidates, including crossings. */
  paintMask: Column<'uint32'>;
  /** Paint in elongated stripe components outside detected zebra footprints. */
  markingMask: Column<'uint32'>;
  crosswalkMask: Column<'uint32'>;
};

export type OnlineMapSnapshot = {
  sweepCount: number;
  observed: Uint32Array;
  elevation: Float32Array;
  slope: Float32Array;
  slopeValidity: Uint32Array;
  roadSurface: Uint32Array;
  normalisedIntensity: Float32Array;
  paintEvidence: Float32Array;
  curbMask: Uint32Array;
  paintMask: Uint32Array;
  markingMask: Uint32Array;
  crosswalkMask: Uint32Array;
  markingSkeleton: Uint32Array;
  tracedVertices: Uint32Array;
  tracedMarkings: readonly (readonly MapXY[])[];
  linkedMarkings: readonly (readonly MapXY[])[];
  tracing: {isolatedCells: number; linkedSingletons: number};
  lines: readonly OnlineMapPolyline[];
  convergence: {curbThinning: boolean; markingThinning: boolean; simplification: boolean};
  /** Toolkit IoU, with an empty union scored as 1 when the observed mask is nonempty. */
  crosswalkIoU: number | null;
};

export type OnlineMapSummary = {
  sweepCount: number;
  observedCells: number;
  roadCells: number;
  curbCells: number;
  markingCells: number;
  crosswalkCells: number;
  curbLines: number;
  markingLines: number;
  convergence: OnlineMapSnapshot['convergence'];
  tracing: OnlineMapSnapshot['tracing'];
  agreement: {
    markings: ReturnType<typeof scoreMarkings>;
    markingStages: Record<'paintCells' | 'skeletonCells' | 'tracedVertices' | 'tracedLines' | 'linkedLines' | 'acceptedCells' | 'finalLines', ReturnType<typeof scoreMarkings>>;
    crosswalks: ReturnType<typeof scoreMaskIoU> & {referenceGridCells: number; falsePositiveAreaSquareMetres: number};
    curbs: ReturnType<typeof scoreCurbs> & {insideDrivable: number; outsideDrivable: number};
    elevation: ReturnType<typeof scoreElevation>;
  } | null;
};

type Extraction = {
  vector: Awaited<ReturnType<typeof vectoriseOnlineMap>>;
  sweepCount: number;
  convergence: OnlineMapSnapshot['convergence'];
  ground: Pick<OnlineMapSnapshot, 'observed' | 'elevation' | 'slope' | 'slopeValidity' | 'roadSurface'>;
  markingSkeleton: Uint32Array;
};

export class OnlineMapStage {
  readonly grid: OnlineMapGrid;
  readonly columns: OnlineMapColumns;
  private readonly resources: GPUResources;
  private readonly accumulation: CompiledGPUCommandGraph<undefined>;
  private readonly surface: CompiledGPUCommandGraph<undefined>;
  private readonly derivation: CompiledGPUCommandGraph<undefined>;
  private readonly clear: CompiledGPUCommandGraph<undefined>;
  private readonly terrain: Column<'uint32'>;
  private readonly lidarEvidence: Column<'uint32'>;
  private readonly reflectance: Column<'uint32'>;
  private readonly pose: Column<'float32'>;
  private readonly pointCapacity: number;
  private readonly reflectanceWords: Uint32Array;
  private readonly poseData = new Float32Array(POSE_WORDS + 2);
  private readonly markingSkeleton: Column<'uint32'>;
  private readonly paintCentroid: Column<'float32x2'>;
  private readonly paintInterior: Column<'uint32'>;
  private readonly curbNormals: Column<'uint32'>;
  private readonly curbSkeleton: Column<'uint32'>;
  private readonly markingThinning: Column<'uint32'>;
  private readonly curbThinning: Column<'uint32'>;
  private readonly crosswalkIoU: Column<'float32'> | null = null;
  private readonly reference?: OnlineMapReference;
  private readonly referenceCrosswalks?: Uint32Array;
  private readonly referenceDrivable?: Uint32Array;
  private readonly referenceRoadEdges?: MapXY[][];
  private readonly referenceCrosswalkGridCells: number = 0;
  private readonly trajectory: MapXY[] = [];
  private sweepCount = 0;
  private extracting = false;
  private destroyed = false;
  private extracted: Extraction | null = null;

  constructor(device: Device, inputs: OnlineMapInputs, grid: OnlineMapGrid, options: OnlineMapOptions = {}) {
    const cells = grid.width * grid.height;
    const range = options.maximumRange ?? ONLINE_MAP_RANGE;
    const minimumReturns = options.minimumGroundReturns ?? ONLINE_MAP_MINIMUM_RETURNS;
    if (!Number.isInteger(grid.width) || !Number.isInteger(grid.height) || grid.width < 1 || grid.height < 1 ||
        !grid.origin.every(Number.isFinite) || !Number.isFinite(grid.cellSize) || grid.cellSize <= 0 ||
        !Number.isFinite(range) || range <= 0 || !Number.isInteger(minimumReturns) ||
        minimumReturns < 1 || minimumReturns >= WORD_BASE || cells >= WORD_BASE / EVIDENCE_STRIDE) {
      throw new Error('Invalid online map grid, range or ground support threshold');
    }
    if (inputs.points.length < 1 || inputs.points.length > 2 ** 24 || inputs.pointCount.length < 1 ||
        inputs.groundMask.length < inputs.points.length) {
      throw new Error('Online map needs one ground flag per point slot and a point count column');
    }
    this.grid = {...grid, origin: [grid.origin[0], grid.origin[1]]};
    this.reference = options.reference;
    this.pointCapacity = inputs.points.length;
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      this.terrain = column('online-map-terrain-accumulation', 'uint32', cells * TERRAIN_STRIDE);
      this.lidarEvidence = column('online-map-lidar-intensity-accumulation', 'uint32', cells * EVIDENCE_STRIDE);
      this.reflectanceWords = new Uint32Array(Math.ceil(inputs.points.length / 2));
      this.reflectance = column('online-map-sweep-reflectance', 'uint32', this.reflectanceWords.length);
      this.pose = column('online-map-sweep-ego-to-local', 'float32', this.poseData.length);
      this.columns = {
        observed: column('online-map-observed', 'uint32', cells),
        elevation: column('online-map-elevation', 'float32', cells),
        slope: column('online-map-slope', 'float32', cells),
        slopeValidity: column('online-map-slope-validity', 'uint32', cells),
        roadSurface: column('online-map-road-surface', 'uint32', cells),
        normalisedIntensity: column('online-map-normalised-intensity', 'float32', cells),
        paintEvidence: column('online-map-paint-evidence', 'float32', cells),
        curbMask: column('online-map-curbs', 'uint32', cells),
        paintMask: column('online-map-paint', 'uint32', cells),
        markingMask: column('online-map-markings', 'uint32', cells),
        crosswalkMask: column('online-map-crosswalks', 'uint32', cells)
      };
      this.markingSkeleton = column('online-map-marking-skeleton', 'uint32', cells);
      this.paintCentroid = column('online-map-bright-return-centroid', 'float32x2', cells);
      this.paintInterior = column('online-map-paint-interior', 'uint32', cells);
      this.curbNormals = column('online-map-curb-normals', 'uint32', cells);
      this.curbSkeleton = column('online-map-curb-skeleton', 'uint32', cells);
      this.markingThinning = column('online-map-marking-thinning-converged', 'uint32', 1);
      this.curbThinning = column('online-map-curb-thinning-converged', 'uint32', 1);

      const accumulation = new StageGraph(device, {id: 'online-map-accumulation'});
      const {histogram, background} = allocateIntensityBackground(this.resources, range);
      addOnlineMapAccumulation(accumulation, this.grid, range, inputs, this.pose, this.reflectance,
        this.terrain, this.lidarEvidence, histogram, background);
      this.accumulation = this.resources.compile(accumulation);

      const clear = new StageGraph(device, {id: 'online-map-clear'});
      addKernel(clear, {
        id: 'clear-online-map-accumulation', invocationCount: Math.max(this.lidarEvidence.length, histogram.length),
        bindings: [['terrain', this.terrain, 'write'], ['evidence', this.lidarEvidence, 'write'], ['histogram', histogram, 'write']],
        body: /* wgsl */ `
          if (index < ${this.terrain.length}u) { terrain[index] = 0u; }
          if (index < ${this.lidarEvidence.length}u) { evidence[index] = 0u; }
          if (index < ${histogram.length}u) { histogram[index] = 0u; }
        `
      });
      this.clear = this.resources.compile(clear);

      const surface = new StageGraph(device, {id: 'online-map-surface'});
      const metadata: GPURasterMetadata = {
        width: grid.width, height: grid.height, pixelInterpretation: 'area',
        affine: [grid.cellSize, 0, grid.origin[0], 0, grid.cellSize, grid.origin[1]]
      };
      const {observed, elevation, slope, slopeValidity, roadSurface, normalisedIntensity, paintEvidence,
        curbMask, markingMask, paintMask, crosswalkMask} = this.columns;
      const bright = column('online-map-bright-candidates', 'uint32', cells);
      const crossingIntensity = column('online-map-crossing-intensity', 'float32', cells);
      const crossingVotes = column('online-map-crossing-votes', 'uint32', cells);
      const robustElevation = column('online-map-median-elevation', 'float32', cells);
      const robustValidity = column('online-map-median-elevation-validity', 'uint32', cells);
      addOnlineMapMeans(surface, this.grid, minimumReturns, this.terrain, this.lidarEvidence, elevation,
        observed, normalisedIntensity, paintEvidence, bright, this.paintCentroid);
      addOnlineMapCrossingMeans(surface, cells, this.lidarEvidence, observed, crossingIntensity, crossingVotes);
      const terrainSettings = getGPUTerrainDerivativesParameterValues({}, metadata);
      const parameters = column('online-map-terrain-settings', 'float32', terrainSettings.length, terrainSettings);
      surface.add(new GPUTerrainDerivatives({
        grid: metadata, borderMode: 'nodata', parameters: surface.view(parameters),
        elevation: rasterBand('online-map-elevation', surface.view(elevation), surface.view(observed)),
        output: {slope: surface.view(slope), validity: surface.view(slopeValidity)}
      }));
      surface.add(new GPURasterRankFilter({
        grid: metadata, radius: 1, borderMode: 'nodata', noDataPolicy: 'ignore',
        input: rasterBand('online-map-elevation', surface.view(elevation), surface.view(observed)),
        output: {values: surface.view(robustElevation), validity: surface.view(robustValidity)}
      }));
      addOnlineMapCurbEvidence(surface, this.grid, observed, elevation, robustElevation, this.curbNormals);
      this.surface = this.resources.compile(surface);
      const graph = new StageGraph(device, {id: 'online-map-derive'});
      const voteBackground = column('online-map-local-vote-background', 'float32', cells);
      const voteValidity = column('online-map-local-vote-validity', 'uint32', cells);
      const intensityBackground = column('online-map-local-normalised-background', 'float32', cells);
      const intensityValidity = column('online-map-local-normalised-validity', 'uint32', cells);
      const paintCandidates = column('online-map-contrasting-paint-votes', 'uint32', cells);
      graph.add(new GPURasterRankFilter({
        id: 'online-map-vote-median', grid: metadata, radius: 3, borderMode: 'nodata', noDataPolicy: 'ignore',
        input: rasterBand('online-map-paint-evidence', graph.view(paintEvidence), graph.view(roadSurface)),
        output: {values: graph.view(voteBackground), validity: graph.view(voteValidity)}
      }));
      graph.add(new GPURasterRankFilter({
        id: 'online-map-normalised-intensity-median', grid: metadata, radius: 3,
        borderMode: 'nodata', noDataPolicy: 'ignore',
        input: rasterBand('online-map-normalised-intensity', graph.view(normalisedIntensity), graph.view(roadSurface)),
        output: {values: graph.view(intensityBackground), validity: graph.view(intensityValidity)}
      }));
      addOnlineMapVoteContrast(graph, cells, bright, paintEvidence, voteBackground, voteValidity,
        normalisedIntensity, intensityBackground, paintCandidates);
      const zebraBackground = column('online-map-crossing-background', 'float32', cells);
      const zebraValidity = column('online-map-crossing-validity', 'uint32', cells);
      const zebraPaint = column('online-map-zebra-candidates', 'uint32', cells);
      graph.add(new GPURasterRankFilter({
        id: 'online-map-crossing-background-quantile', grid: metadata, radius: 4, quantile: 0.25,
        borderMode: 'nodata', noDataPolicy: 'ignore',
        input: rasterBand('online-map-crossing-intensity', graph.view(crossingIntensity), graph.view(roadSurface)),
        output: {values: graph.view(zebraBackground), validity: graph.view(zebraValidity)}
      }));
      addKernel(graph, {
        id: 'select-online-map-zebra-paint', invocationCount: cells,
        bindings: [
          ['contrast', crossingIntensity], ['background', zebraBackground], ['valid', zebraValidity],
          ['votes', crossingVotes], ['paint', zebraPaint, 'write']
        ],
        body: /* wgsl */ `
          paint[index] = u32(valid[index] != 0u && votes[index] != 0u && contrast[index] - background[index] >= 16.0);
        `
      });
      const crossingCore = column('online-map-crosswalk-core', 'uint32', cells);
      addOnlineMapMarkings(graph, this.grid, observed, this.paintInterior, roadSurface, paintCandidates,
        zebraPaint, crossingIntensity, paintMask, crossingCore, crosswalkMask, markingMask);
      graph.add(new GPURasterSkeleton({
        id: 'thin-online-map-curbs', grid: metadata, input: graph.view(curbMask), maximumIterations: THINNING_ITERATIONS,
        output: {skeleton: graph.view(this.curbSkeleton), status: {converged: graph.view(this.curbThinning)}}
      }));
      graph.add(new GPURasterSkeleton({
        id: 'thin-online-map-markings', grid: metadata, input: graph.view(markingMask), maximumIterations: THINNING_ITERATIONS,
        output: {skeleton: graph.view(this.markingSkeleton), status: {converged: graph.view(this.markingThinning)}}
      }));
      if (this.reference) {
        this.referenceCrosswalks = rasteriseMapPolygons(this.grid, this.reference.crosswalks);
        this.referenceCrosswalkGridCells = countCells(this.referenceCrosswalks);
        this.referenceDrivable = rasteriseMapPolygons(this.grid, this.reference.drivableBoundaries);
        this.referenceRoadEdges = dissolveDrivableBoundaries(this.reference.drivableBoundaries);
        const crosswalkReference = column('online-map-reference-crosswalks', 'uint32', cells, this.referenceCrosswalks);
        this.crosswalkIoU = column('online-map-crosswalk-iou', 'float32', 1);
        graph.add(new GPUPerceptionMetrics({
          id: 'online-map-crosswalk-agreement', metric: 'masks', cellCount: cells,
          mask: graph.view(observed), prediction: graph.view(crosswalkMask), reference: graph.view(crosswalkReference),
          output: {iou: graph.view(this.crosswalkIoU)}
        }));
      }
      this.derivation = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Live until the next extraction or reset. Null before the first completed extraction. */
  get polylines() { return this.extracted?.vector.columns ?? null; }

  /** Accumulate the current point and SMRF columns. The caller supplies a row-major 3 × 4 pose. */
  run(sweep: OnlineMapReflectance, egoToLocal: ArrayLike<number>): void {
    this.checkLive();
    if (egoToLocal.length !== POSE_WORDS) throw new Error('Online map expects a row-major 3 × 4 pose');
    this.poseData.set(egoToLocal);
    if (!this.poseData.subarray(0, POSE_WORDS).every(Number.isFinite)) throw new Error('Non-finite online map pose');
    const count = Math.min(sweep.intensities.length, this.pointCapacity);
    packOnlineMapReflectance(this.reflectanceWords, sweep, count);
    if (count) this.reflectance.buffer.write(this.reflectanceWords.subarray(0, Math.ceil(count / 2)));
    this.poseData[POSE_WORDS] = count;
    this.poseData[POSE_WORDS + 1] = Number(sweep.laserNumbers !== undefined);
    this.pose.buffer.write(this.poseData);
    this.resources.submit(this.accumulation, 'online-map-accumulation');
    this.trajectory.push([egoToLocal[3], egoToLocal[7]]);
    this.sweepCount++;
  }

  /** Clears the accumulation and invalidates the published snapshot, for a restart or rebuild. */
  reset(): void {
    this.checkLive();
    if (this.extracting) throw new Error('Cannot reset an online map during extraction');
    this.resources.submit(this.clear, 'online-map-clear');
    this.sweepCount = 0;
    this.trajectory.length = 0;
    this.extracted?.vector.resources.destroy();
    this.extracted = null;
  }

  /** Publish one completed map snapshot. Sweeps submitted during readback go into the next one. */
  async extract(): Promise<void> {
    this.checkLive();
    if (this.extracting) throw new Error('Online map extraction is already running');
    this.extracting = true;
    const sweepCount = this.sweepCount;
    const trajectory = this.trajectory.slice();
    this.extracted?.vector.resources.destroy();
    this.extracted = null;
    try {
      const c = this.columns;
      this.resources.submit(this.surface, 'online-map-surface');
      const [observed, elevation, slope, slopeValidity, curbNormals] = await Promise.all([
        readColumn(c.observed).then(words), readColumn(c.elevation).then(floats),
        readColumn(c.slope).then(floats), readColumn(c.slopeValidity).then(words),
        readColumn(this.curbNormals).then(words)
      ]);
      this.checkLive();
      const barriers = buildCurbBarriers(this.grid, curbNormals);
      const roadSurface = findRoadSurface(this.grid, trajectory, observed, elevation, slope, slopeValidity, barriers);
      const curbMask = Uint32Array.from(curbNormals, (normal, i) => Number(normal !== 0 && roadSurface[i] !== 0));
      const interior = paintInterior(this.grid, roadSurface, curbNormals);
      c.roadSurface.buffer.write(roadSurface);
      c.curbMask.buffer.write(curbMask);
      this.paintInterior.buffer.write(Uint32Array.from(interior, (within, i) => Number(within !== 0 && roadSurface[i] !== 0)));
      this.resources.submit(this.derivation, 'online-map-derive');
      const [marking, curb, crossings, markingCandidates, markingStatus, curbStatus, centroids] = await Promise.all([
        readColumn(this.markingSkeleton).then(words), readColumn(this.curbSkeleton).then(words),
        readColumn(c.crosswalkMask).then(words), readColumn(c.markingMask).then(words),
        readColumn(this.markingThinning), readColumn(this.curbThinning), readColumn(this.paintCentroid).then(floats)
      ]);
      this.checkLive();
      const laneCorridor = Uint32Array.from(interior, (within, i) => Number(within !== 0 && crossings[i] === 0));
      const vector = await vectoriseOnlineMap(this.resources.device, this.grid, marking, curb, laneCorridor, roadSurface, markingCandidates, centroids);
      if (this.destroyed) {
        vector.resources.destroy();
        this.checkLive();
      }
      c.markingMask.buffer.write(vector.markingMask);
      this.extracted = {vector, sweepCount, markingSkeleton: marking, ground: {observed, elevation, slope, slopeValidity, roadSurface}, convergence: {
        markingThinning: markingStatus.getUint32(0, true) !== 0,
        curbThinning: curbStatus.getUint32(0, true) !== 0,
        simplification: vector.converged
      }};
    } finally {
      this.extracting = false;
    }
  }

  /** Exact integer sums at log scale, for diagnostics and CPU-oracle comparisons. */
  async readAccumulation() {
    this.checkLive();
    const [terrain, evidence] = await Promise.all([readColumn(this.terrain), readColumn(this.lidarEvidence)]);
    const cells = this.grid.width * this.grid.height;
    const groundCount = new Uint32Array(cells);
    const heightMillimetres = new Float64Array(cells);
    const lidarCount = new Uint32Array(cells);
    const brightVotes = new Uint32Array(cells);
    const contrastSum = new Float64Array(cells);
    for (let cell = 0; cell < cells; cell++) {
      const t = 4 * TERRAIN_STRIDE * cell;
      const e = 4 * EVIDENCE_STRIDE * cell;
      groundCount[cell] = terrain.getUint32(t, true);
      heightMillimetres[cell] = terrain.getInt32(t + 8, true) * WORD_BASE + terrain.getUint32(t + 4, true);
      lidarCount[cell] = evidence.getUint32(e, true);
      brightVotes[cell] = evidence.getUint32(e + 4, true);
      contrastSum[cell] = evidence.getInt32(e + 12, true) * WORD_BASE + evidence.getUint32(e + 8, true);
    }
    return {groundCount, heightMillimetres, lidarCount, brightVotes, contrastSum};
  }

  async readMap(): Promise<OnlineMapSnapshot> {
    this.checkLive();
    const snapshot = this.extracted;
    if (!snapshot) throw new Error('Complete OnlineMapStage.extract() before reading a map');
    const c = this.columns;
    const [normalisedIntensity, paintEvidence, curbMask, paintMask, markingMask, crosswalkMask, crosswalkIoU] = await Promise.all([
      readColumn(c.normalisedIntensity).then(floats), readColumn(c.paintEvidence).then(floats),
      readColumn(c.curbMask).then(words), readColumn(c.paintMask).then(words),
      readColumn(c.markingMask).then(words), readColumn(c.crosswalkMask).then(words),
      this.crosswalkIoU ? readColumn(this.crosswalkIoU).then(value => value.getFloat32(0, true)) : null
    ]);
    return {
      sweepCount: snapshot.sweepCount, ...snapshot.ground, normalisedIntensity, paintEvidence, curbMask, paintMask, markingMask,
      crosswalkMask, markingSkeleton: snapshot.markingSkeleton, tracedVertices: snapshot.vector.tracedVertices,
      tracedMarkings: snapshot.vector.tracedMarkings, linkedMarkings: snapshot.vector.linkedMarkings,
      tracing: {isolatedCells: snapshot.vector.isolatedCells, linkedSingletons: snapshot.vector.linkedSingletons},
      lines: snapshot.vector.lines, convergence: snapshot.convergence, crosswalkIoU
    };
  }

  async readSummary(): Promise<OnlineMapSummary> {
    return this.summariseMap(await this.readMap());
  }

  /** Compare a published map over its observations or a narrower mask, such as shared coverage. */
  summariseMap(map: OnlineMapSnapshot, region = map.observed): OnlineMapSummary {
    if (region.length !== map.observed.length) throw new Error('Online map scoring mask must match the grid');
    const observed = region === map.observed ? region : Uint32Array.from(region, (cell, i) => Number(cell !== 0 && map.observed[i] !== 0));
    const markingLines = map.lines.filter(line => line.kind === ONLINE_MAP_LINE_KIND.marking);
    const reference = this.reference;
    let agreement: OnlineMapSummary['agreement'] = null;
    if (reference && this.referenceCrosswalks && this.referenceDrivable && this.referenceRoadEdges) {
      let insideDrivable = 0;
      let outsideDrivable = 0;
      for (let cell = 0; cell < map.curbMask.length; cell++) {
        if (!observed[cell] || !map.curbMask[cell]) continue;
        if (this.referenceDrivable[cell]) insideDrivable++;
        else outsideDrivable++;
      }
      const sample = (paths: readonly (readonly MapXY[])[]) => sampleObservedLines(paths, this.grid, observed);
      const painted = sample(reference.paintedBoundaries.map(line => line.path));
      const markingStages = {
        paintCells: scoreMarkings(maskSamples(this.grid, map.paintMask, observed), painted),
        skeletonCells: scoreMarkings(maskSamples(this.grid, map.markingSkeleton, observed), painted),
        tracedVertices: scoreMarkings(maskSamples(this.grid, map.tracedVertices, observed), painted),
        tracedLines: scoreMarkings(sample(map.tracedMarkings), painted),
        linkedLines: scoreMarkings(sample(map.linkedMarkings), painted),
        acceptedCells: scoreMarkings(maskSamples(this.grid, map.markingMask, observed), painted),
        finalLines: scoreMarkings(sample(markingLines.map(line => line.path)), painted)
      };
      const crosswalkCounts = scoreMaskIoU(map.crosswalkMask, this.referenceCrosswalks, observed);
      agreement = {
        markings: markingStages.finalLines, markingStages,
        crosswalks: {
          ...crosswalkCounts,
          iou: observed === map.observed && crosswalkCounts.union ? map.crosswalkIoU ?? crosswalkCounts.iou : crosswalkCounts.iou,
          referenceGridCells: this.referenceCrosswalkGridCells,
          falsePositiveAreaSquareMetres: (crosswalkCounts.predictedCells - crosswalkCounts.intersection) * this.grid.cellSize ** 2
        },
        curbs: {
          ...scoreCurbs(maskSamples(this.grid, map.curbMask, observed), sample(this.referenceRoadEdges)),
          insideDrivable, outsideDrivable
        },
        elevation: scoreElevation(reference.elevationVertices, map.elevation, observed, this.grid)
      };
    }
    return {
      sweepCount: map.sweepCount, observedCells: countCells(observed), roadCells: countCells(map.roadSurface, observed),
      curbCells: countCells(map.curbMask, observed), markingCells: countCells(map.markingMask, observed),
      crosswalkCells: countCells(map.crosswalkMask, observed), markingLines: markingLines.length,
      curbLines: map.lines.length - markingLines.length, convergence: map.convergence, tracing: map.tracing, agreement
    };
  }

  destroy(): void {
    this.destroyed = true;
    this.extracted?.vector.resources.destroy();
    this.extracted = null;
    this.resources.destroy();
  }

  private checkLive(): void {
    if (this.destroyed) throw new Error('Online map has been destroyed');
  }
}

function countCells(mask: Uint32Array, region = mask): number {
  return mask.reduce((sum, cell, i) => sum + Number(cell !== 0 && region[i] !== 0), 0);
}

function words(view: DataView): Uint32Array {
  return new Uint32Array(view.buffer, view.byteOffset, view.byteLength / 4);
}

function floats(view: DataView): Float32Array {
  return new Float32Array(view.buffer, view.byteOffset, view.byteLength / 4);
}
