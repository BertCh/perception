// Free space the sensors observe, scored against the drivable area of the Argoverse 2 vector map.
// The map polygons are rasterised into the ego-centred bird's-eye grid each frame, and the
// toolkit's mask IoU compares them with the fused occupancy on the cells the sensors covered.
//
// The two are not the same thing: free space includes pavements and lawns the map does not call
// drivable, and drivable area includes road hidden behind vehicles. The counts are published
// beside the IoU so the comparison can be read either way.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPerceptionMetrics} from '@luma-contributors/analysis/raster-analysis';
import type {MapLine} from '../argoverse/hd-map';
import {GPUResources, StageGraph, addKernel, readColumn, type Column} from '../gpu/resources';
import {MAP, MAP_CELLS, type MapColumns} from '../perception/pipeline';

/** Words per polygon edge: start x, start y, end x, end y, polygon ordinal. */
const EDGE_STRIDE = 5;
/** Ego-frame height of the road under the car, where grid cells are placed in the local frame. */
const GROUND_HEIGHT = -0.35;
const COUNT_WORDS = 4;

export type DrivableSource = {id: string; map: Pick<MapColumns, 'logOdds' | 'validity'>};

export type DrivableSummary = {
  /** IoU of observed free space and drivable area over the cells the source covered. */
  intersectionOverUnion: number;
  observedCells: number;
  freeCells: number;
  /** Covered cells inside the map's drivable area. */
  observedDrivableCells: number;
  /** Covered drivable cells the source found free. */
  freeDrivableCells: number;
};

type SourceColumns = {
  free: Column<'uint32'>;
  observed: Column<'uint32'>;
  counts: Column<'uint32'>;
  intersectionOverUnion: Column<'float32'>;
};

export class DrivableStage {
  /** One word per grid cell: nonzero where the cell centre lies inside a drivable polygon. */
  readonly drivable: Column<'uint32'>;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly sources = new Map<string, SourceColumns>();

  constructor(
    device: Device,
    frameTable: Column<'float32'>,
    outlines: readonly MapLine[],
    sources: readonly DrivableSource[]
  ) {
    this.resources = new GPUResources(device);
    try {
      const edges = packEdges(outlines);
      const edgeCount = edges.length / EDGE_STRIDE;
      const edgeColumn = this.resources.column('drivable-edges', 'float32', edges.length, edges);
      this.drivable = this.resources.column('drivable-cells', 'uint32', MAP_CELLS);

      const graph = new StageGraph(device, {id: 'drivable-agreement'});
      addKernel(graph, {
        id: 'rasterise-drivable-area',
        invocationCount: MAP_CELLS,
        bindings: [
          ['edges', edgeColumn],
          ['egoToLocal', frameTable],
          ['drivable', this.drivable, 'write']
        ],
        // Even-odd crossing test per polygon, with polygons combined by union so that two
        // areas sharing a border or overlapping never cancel each other.
        body: /* wgsl */ `
          let cell = vec2f(f32(index % ${MAP.width}u), f32(index / ${MAP.width}u));
          let ego = vec2f(${MAP.minimum}.0) + (cell + 0.5) * ${MAP.cellSize};
          let x = egoToLocal[0] * ego.x + egoToLocal[1] * ego.y +
            egoToLocal[2] * ${GROUND_HEIGHT} + egoToLocal[3];
          let y = egoToLocal[4] * ego.x + egoToLocal[5] * ego.y +
            egoToLocal[6] * ${GROUND_HEIGHT} + egoToLocal[7];
          var insideAny = false;
          var inside = false;
          var polygon = -1.0;
          for (var edge = 0u; edge < ${edgeCount}u; edge++) {
            let base = edge * ${EDGE_STRIDE}u;
            if (edges[base + 4u] != polygon) {
              insideAny = insideAny || inside;
              inside = false;
              polygon = edges[base + 4u];
            }
            let start = vec2f(edges[base], edges[base + 1u]);
            let end = vec2f(edges[base + 2u], edges[base + 3u]);
            if ((start.y > y) != (end.y > y)) {
              let crossing = start.x + (y - start.y) / (end.y - start.y) * (end.x - start.x);
              if (x < crossing) { inside = !inside; }
            }
          }
          drivable[index] = u32(insideAny || inside);
        `
      });

      for (const source of sources) {
        const columns: SourceColumns = {
          free: this.resources.column(`${source.id}-free-cells`, 'uint32', MAP_CELLS),
          observed: this.resources.column(`${source.id}-observed-cells`, 'uint32', MAP_CELLS),
          counts: this.resources.column(`${source.id}-drivable-counts`, 'uint32', COUNT_WORDS),
          intersectionOverUnion: this.resources.column(`${source.id}-drivable-iou`, 'float32', 1)
        };
        this.sources.set(source.id, columns);
        addKernel(graph, {
          id: `${source.id}-classify-cells`,
          invocationCount: MAP_CELLS,
          bindings: [
            ['logOdds', source.map.logOdds],
            ['validity', source.map.validity],
            ['free', columns.free, 'write'],
            ['observed', columns.observed, 'write']
          ],
          body: /* wgsl */ `
            let seen = validity[index] != 0u;
            observed[index] = u32(seen);
            free[index] = u32(seen && logOdds[index] < 0);
          `
        });
        addKernel(graph, {
          id: `${source.id}-clear-counts`,
          invocationCount: COUNT_WORDS,
          bindings: [['counts', columns.counts, 'write']],
          body: 'counts[index] = 0u;'
        });
        addKernel(graph, {
          id: `${source.id}-count-cells`,
          invocationCount: MAP_CELLS,
          bindings: [
            ['free', columns.free],
            ['observed', columns.observed],
            ['drivable', this.drivable],
            ['counts', columns.counts, 'atomic']
          ],
          body: /* wgsl */ `
            if (observed[index] != 0u) {
              let isFree = free[index] != 0u;
              let isDrivable = drivable[index] != 0u;
              atomicAdd(&counts[0], 1u);
              if (isFree) { atomicAdd(&counts[1], 1u); }
              if (isDrivable) { atomicAdd(&counts[2], 1u); }
              if (isFree && isDrivable) { atomicAdd(&counts[3], 1u); }
            }
          `
        });
        graph.add(
          new GPUPerceptionMetrics({
            id: `${source.id}-free-space-iou`,
            metric: 'masks',
            cellCount: MAP_CELLS,
            mask: graph.view(columns.observed),
            prediction: graph.view(columns.free),
            reference: graph.view(this.drivable),
            output: {iou: graph.view(columns.intersectionOverUnion)}
          })
        );
      }
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Scores the maps of the frame the pipeline has just run. */
  run(): void {
    this.resources.submit(this.graph, 'drivable-agreement');
  }

  async readSummary(sourceId: string): Promise<DrivableSummary> {
    const columns = this.sources.get(sourceId);
    if (!columns) throw new Error(`Unknown drivable-area source ${sourceId}`);
    const [counts, intersectionOverUnion] = await Promise.all([
      readColumn(columns.counts),
      readColumn(columns.intersectionOverUnion)
    ]);
    return {
      intersectionOverUnion: intersectionOverUnion.getFloat32(0, true),
      observedCells: counts.getUint32(0, true),
      freeCells: counts.getUint32(4, true),
      observedDrivableCells: counts.getUint32(8, true),
      freeDrivableCells: counts.getUint32(12, true)
    };
  }

  destroy(): void {
    this.resources.destroy();
  }
}

/** Packs closed outlines as edge records. A map without drivable areas packs one empty edge. */
function packEdges(outlines: readonly MapLine[]): Float32Array {
  const edges: number[] = [];
  outlines.forEach((outline, polygon) => {
    const {path} = outline;
    for (let vertex = 0; vertex + 1 < path.length; vertex++) {
      edges.push(path[vertex][0], path[vertex][1], path[vertex + 1][0], path[vertex + 1][1], polygon);
    }
  });
  // A degenerate edge crosses no scan line, so an empty map rasterises as "nothing drivable".
  if (edges.length === 0) edges.push(0, 0, 0, 0, 0);
  return Float32Array.from(edges);
}
