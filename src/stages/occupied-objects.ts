// Obstacle cells of the fused bird's-eye map, checked against Argoverse 2's annotated 3D boxes:
// which annotated objects the map marks occupied, and how much of what it marks occupied on the
// road is an annotated object.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {ObjectAnnotation} from '../argoverse/log';
import {GPUResources, StageGraph, addKernel, readColumn, type Column} from '../gpu/resources';
import {MAP, MAP_CELLS, type MapColumns} from '../perception/pipeline';

export const BOX_CAPACITY = 256;
/** Words per box: centre x, centre y, heading cosine, heading sine, half length, half width. */
const BOX_STRIDE = 6;
/**
 * A cell counts for a box when its centre lies within the footprint grown by this margin: half a
 * cell diagonal, so that a return on the box's edge still falls in a counted cell.
 */
const FOOTPRINT_MARGIN = (MAP.cellSize * Math.SQRT2) / 2;
/** Annotations with fewer LiDAR returns than this are too sparse to expect in the map. */
export const MINIMUM_INTERIOR_POINTS = 10;
const COUNT_WORDS = 4;

export type OccupiedObjectsSource = {id: string; map: Pick<MapColumns, 'logOdds' | 'validity'>};

export type OccupiedObjectsSummary = {
  /** Annotated objects inside the grid with at least {@link MINIMUM_INTERIOR_POINTS} returns. */
  eligibleObjects: number;
  /** Eligible objects with at least one occupied cell in their footprint. */
  foundObjects: number;
  occupiedCells: number;
  /** Occupied cells inside some annotated footprint. */
  occupiedCellsInBoxes: number;
  /** Occupied cells inside the map's drivable area. */
  occupiedRoadCells: number;
  occupiedRoadCellsInBoxes: number;
};

type SourceColumns = {hits: Column<'uint32'>; counts: Column<'uint32'>};

export class OccupiedObjectsStage {
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly boxes: Column<'float32'>;
  private readonly boxCount: Column<'uint32'>;
  private readonly sources = new Map<string, SourceColumns>();
  private eligible: boolean[] = [];

  /** `drivable` is the per-cell drivable mask of the drivable-area stage. */
  constructor(
    device: Device,
    drivable: Column<'uint32'>,
    sources: readonly OccupiedObjectsSource[]
  ) {
    this.resources = new GPUResources(device);
    try {
      this.boxes = this.resources.column('annotated-footprints', 'float32', BOX_CAPACITY * BOX_STRIDE);
      this.boxCount = this.resources.column('annotated-footprint-count', 'uint32', 1);
      const graph = new StageGraph(device, {id: 'occupied-objects'});
      for (const source of sources) {
        const columns: SourceColumns = {
          hits: this.resources.column(`${source.id}-box-hits`, 'uint32', BOX_CAPACITY),
          counts: this.resources.column(`${source.id}-occupied-counts`, 'uint32', COUNT_WORDS)
        };
        this.sources.set(source.id, columns);
        addKernel(graph, {
          id: `${source.id}-clear-box-hits`,
          invocationCount: BOX_CAPACITY,
          bindings: [['hits', columns.hits, 'write']],
          body: 'hits[index] = 0u;'
        });
        addKernel(graph, {
          id: `${source.id}-clear-occupied-counts`,
          invocationCount: COUNT_WORDS,
          bindings: [['counts', columns.counts, 'write']],
          body: 'counts[index] = 0u;'
        });
        addKernel(graph, {
          id: `${source.id}-match-occupied-cells`,
          invocationCount: MAP_CELLS,
          bindings: [
            ['logOdds', source.map.logOdds],
            ['validity', source.map.validity],
            ['drivable', drivable],
            ['boxes', this.boxes],
            ['boxCount', this.boxCount],
            ['hits', columns.hits, 'atomic'],
            ['counts', columns.counts, 'atomic']
          ],
          body: /* wgsl */ `
            if (validity[index] == 0u || logOdds[index] <= 0) { return; }
            let cell = vec2f(f32(index % ${MAP.width}u), f32(index / ${MAP.width}u));
            let position = vec2f(${MAP.minimum}.0) + (cell + 0.5) * ${MAP.cellSize};
            var inBox = false;
            for (var box = 0u; box < min(boxCount[0], ${BOX_CAPACITY}u); box++) {
              let base = box * ${BOX_STRIDE}u;
              let offset = position - vec2f(boxes[base], boxes[base + 1u]);
              let heading = vec2f(boxes[base + 2u], boxes[base + 3u]);
              // The offset in the box frame: along its heading, and across it.
              let along = abs(dot(offset, heading));
              let across = abs(heading.x * offset.y - heading.y * offset.x);
              if (along <= boxes[base + 4u] + ${FOOTPRINT_MARGIN} &&
                  across <= boxes[base + 5u] + ${FOOTPRINT_MARGIN}) {
                atomicAdd(&hits[box], 1u);
                inBox = true;
              }
            }
            let onRoad = drivable[index] != 0u;
            atomicAdd(&counts[0], 1u);
            if (inBox) { atomicAdd(&counts[1], 1u); }
            if (onRoad) { atomicAdd(&counts[2], 1u); }
            if (onRoad && inBox) { atomicAdd(&counts[3], 1u); }
          `
        });
      }
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Uploads the frame's annotated boxes. Boxes past {@link BOX_CAPACITY} are left out. */
  setAnnotations(annotations: readonly ObjectAnnotation[]): void {
    const count = Math.min(annotations.length, BOX_CAPACITY);
    const records = new Float32Array(BOX_CAPACITY * BOX_STRIDE);
    const edge = MAP.minimum + MAP.width * MAP.cellSize;
    this.eligible = [];
    for (let index = 0; index < count; index++) {
      const {boxToEgo, size, interiorPointCount} = annotations[index];
      const [x, y] = [boxToEgo[3], boxToEgo[7]];
      // The first rotation column is the box's heading in the ego frame. Annotations are close
      // to level, so its horizontal part is renormalised rather than assumed to be unit length.
      const norm = Math.hypot(boxToEgo[0], boxToEgo[4]) || 1;
      records.set(
        [x, y, boxToEgo[0] / norm, boxToEgo[4] / norm, size[0] / 2, size[1] / 2],
        index * BOX_STRIDE
      );
      this.eligible.push(
        interiorPointCount >= MINIMUM_INTERIOR_POINTS &&
          x > MAP.minimum &&
          x < edge &&
          y > MAP.minimum &&
          y < edge
      );
    }
    this.boxes.buffer.write(records);
    this.boxCount.buffer.write(Uint32Array.of(count));
  }

  /** Scores the maps of the frame the pipeline has just run against the uploaded annotations. */
  run(): void {
    this.resources.submit(this.graph, 'occupied-objects');
  }

  async readSummary(sourceId: string): Promise<OccupiedObjectsSummary> {
    const columns = this.sources.get(sourceId);
    if (!columns) throw new Error(`Unknown occupied-objects source ${sourceId}`);
    // Eligibility belongs to the annotations of the submitted frame, so it is captured before
    // the readback yields to a later upload.
    const eligible = this.eligible;
    const [hits, counts] = await Promise.all([readColumn(columns.hits), readColumn(columns.counts)]);
    let eligibleObjects = 0;
    let foundObjects = 0;
    eligible.forEach((isEligible, index) => {
      if (!isEligible) return;
      eligibleObjects++;
      if (hits.getUint32(index * 4, true) > 0) foundObjects++;
    });
    return {
      eligibleObjects,
      foundObjects,
      occupiedCells: counts.getUint32(0, true),
      occupiedCellsInBoxes: counts.getUint32(4, true),
      occupiedRoadCells: counts.getUint32(8, true),
      occupiedRoadCellsInBoxes: counts.getUint32(12, true)
    };
  }

  destroy(): void {
    this.resources.destroy();
  }
}
