// Direct LiDAR inverse-sensor evidence on the BEV grid. GPUVolumeOccupancyFusion walks
// each ray through a three-voxel slab, then a kernel reduces each column to one observation.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUVolumeOccupancyFusion,
  getGPUVolumeOccupancyFusionParameterValues,
  getGPUVolumeVoxelizationParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {addKernel, GPUResources, StageGraph, type Column} from '../gpu/resources';
import {MAP, MAP_CELLS, type MapColumns} from '../perception/birds-eye-map';

const LAYERS = 3;
// At one integer tick per hit or traversal, a batch fits the toolkit's ±32 nat clamp.
export const DYNAMIC_OCCUPANCY_LIDAR_BATCH_RAYS = 32 * 1024;
const VOXELS = MAP_CELLS * LAYERS;

export type DynamicOccupancyLidarSettings = {
  /** Sensor translation in the sweep's ego frame, in metres. */
  origin: readonly [number, number, number];
  freeLogOdds: number;
  occupiedLogOdds: number;
  /** Symmetric cap after projecting the slab to BEV, in nats. */
  maximumLogOdds: number;
};

export class DynamicOccupancyLidar {
  readonly map: Pick<MapColumns, 'logOdds' | 'validity'> & {
    /** In-band hit endpoints summed across the height slices before weighting or clipping. */
    returnCount: Column<'uint32'>;
  };
  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;

  constructor(
    device: Device,
    inputs: {
      points: Column<'float32x3'>;
      pointCount: Column<'uint32'>;
      /**
       * Per-return ground classification, normally ObjectStage.groundMask. Nonzero rows cast
       * free-only rays. Without the mask, uphill road can deposit hits inside the ego-z slab.
       * Disable the direct-hit prior rule in DynamicOccupancyStage for that configuration.
       */
      groundMask?: Column<'uint32'>;
    },
    settings: Pick<DynamicOccupancyLidarSettings, 'origin'> & Partial<DynamicOccupancyLidarSettings>
  ) {
    const {origin, freeLogOdds = -0.0625, occupiedLogOdds = 0.875, maximumLogOdds = 4} = settings;
    if (origin.length !== 3 || !origin.every(value => Number.isFinite(Math.fround(value)))) {
      throw new Error('LiDAR origin must contain three finite ego coordinates');
    }
    if (!Number.isFinite(maximumLogOdds) || maximumLogOdds < 1 / 1024 || maximumLogOdds > 32) {
      throw new Error('LiDAR maximumLogOdds must be between 1/1024 and 32');
    }
    const {points, pointCount, groundMask} = inputs;
    if (points.length < 1 || pointCount.length < 1 || points.length > Math.floor(0x7fffffff / 1024)) {
      throw new Error('LiDAR point capacity must fit signed inverse-sensor accumulation');
    }
    if (groundMask && groundMask.length !== points.length) {
      throw new Error('LiDAR ground mask must have one row per point');
    }

    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const graph = new StageGraph(device, {id: 'dynamic-occupancy-lidar'});
      this.map = {
        logOdds: column('lidar-bev-log-odds', 'sint32', MAP_CELLS),
        validity: column('lidar-bev-validity', 'uint32', MAP_CELLS),
        returnCount: column('lidar-bev-return-count', 'uint32', MAP_CELLS)
      };
      const origins = new Float32Array(3 * points.length);
      for (let row = 0; row < points.length; row++) origins.set(origin, 3 * row);
      const rayOrigins = column('lidar-ray-origins', 'float32x3', points.length, origins);
      const mask = column('lidar-ray-mask', 'uint32', points.length);
      const rayHits = groundMask && column('lidar-ray-hits', 'uint32', points.length);
      const placement = getGPUVolumeVoxelizationParameterValues({
        origin: [MAP.minimum, MAP.minimum, 0], voxelSize: MAP.cellSize
      });
      const grid = {
        dimensions: [MAP.width, MAP.height, LAYERS] as const,
        parameters: graph.view(column('lidar-voxel-placement', 'float32', placement.length, placement))
      };
      const [freeTicks, occupiedTicks, cap] = getGPUVolumeOccupancyFusionParameterValues({
        freeLogOdds, occupiedLogOdds, maximumLogOdds
      });
      // Read H − F exactly from the traversal operator. A separate endpoint tally gives H,
      // so the final reduction can recover F and apply the requested weights to the full sweep.
      const values = getGPUVolumeOccupancyFusionParameterValues({
        freeLogOdds: -1 / 1024, occupiedLogOdds: 1 / 1024, maximumLogOdds: 32
      });
      const parameters = graph.view(column('lidar-unit-votes', 'uint32', values.length, values));
      const volumeOdds = column('lidar-volume-net-votes', 'sint32', VOXELS);
      const volumeValidity = column('lidar-volume-validity', 'uint32', VOXELS);
      const hits = column('lidar-sweep-hits', 'uint32', VOXELS);
      const net = column('lidar-sweep-net-votes', 'sint32', VOXELS);
      addKernel(graph, {
        id: 'clear-lidar-votes',
        invocationCount: VOXELS,
        bindings: [['net', net, 'write'], ['hits', hits, 'write']],
        body: 'net[index] = 0; hits[index] = 0u;'
      });
      addKernel(graph, {
        id: 'mask-and-bin-lidar-endpoints',
        invocationCount: points.length,
        bindings: [
          ['count', pointCount], ['points', points], ['origins', rayOrigins],
          ['mask', mask, 'write'], ['hits', hits, 'atomic'],
          ...(groundMask && rayHits ? [['ground', groundMask], ['rayHits', rayHits, 'write']] as const : [])
        ],
        body: /* wgsl */ `
          mask[index] = 0u;
          if (index >= count[0]) { return; }
          let i = 3u * index;
          let endpoint = vec3f(points[i], points[i + 1u], points[i + 2u]);
          let origin = vec3f(origins[i], origins[i + 1u], origins[i + 2u]);
          let exponent = bitcast<vec3u>(endpoint) & vec3u(0x7f800000u);
          if (any(exponent == vec3u(0x7f800000u)) || all(endpoint == origin)) { return; }
          mask[index] = 1u;
          ${rayHits ? /* wgsl */ `
            // Keep the ray in traversal, and exclude its endpoint from both hit tallies.
            let canHit = ground[index] == 0u;
            rayHits[index] = u32(canHit);
            if (!canHit) { return; }
          ` : ''}
          if (any(endpoint < vec3f(${MAP.minimum}.0, ${MAP.minimum}.0, 0.0)) ||
              any(endpoint >= vec3f(${MAP.minimum + MAP.width * MAP.cellSize}.0,
                ${MAP.minimum + MAP.height * MAP.cellSize}.0, ${LAYERS * MAP.cellSize}))) { return; }
          // Scale and floor before adding the integer origin bias. This preserves a return just
          // below a face when adding the XY origin in float32 would round it onto that face.
          let voxel = vec3i(floor(endpoint * ${1 / MAP.cellSize}.0)) -
            vec3i(${MAP.minimum / MAP.cellSize}, ${MAP.minimum / MAP.cellSize}, 0);
          let row = u32(voxel.x) + ${MAP.width}u * u32(voxel.y) + ${MAP_CELLS}u * u32(voxel.z);
          atomicAdd(&hits[row], 1u);
        `
      });
      for (let first = 0; first < points.length; first += DYNAMIC_OCCUPANCY_LIDAR_BATCH_RAYS) {
        const length = Math.min(DYNAMIC_OCCUPANCY_LIDAR_BATCH_RAYS, points.length - first);
        const status = (name: string) => graph.view(column(`lidar-rays-${first}-${name}`, 'uint32', 1));
        graph.add(new GPUVolumeOccupancyFusion({
          id: `lidar-rays-${first}`,
          grid,
          spatialContext: {coordinateSpace: 'planar', metric: 'native'},
          origins: graph.view(rayOrigins, length, first),
          endpoints: graph.view(points, length, first),
          mask: graph.view(mask, length, first),
          hits: rayHits && graph.view(rayHits, length, first),
          parameters,
          reset: true,
          output: {
            logOdds: graph.view(volumeOdds),
            validity: graph.view(volumeValidity),
            status: {
              invalidCount: status('invalid-count'),
              invalidParameters: status('invalid-parameters'),
              complete: status('complete')
            }
          }
        }));
        addKernel(graph, {
          id: `sum-lidar-batch-votes-${first}`,
          invocationCount: VOXELS,
          bindings: [['batch', volumeOdds], ['net', net, 'write']],
          body: 'net[index] += batch[index];'
        });
      }
      addKernel(graph, {
        id: 'collapse-lidar-slab-to-bev',
        invocationCount: MAP_CELLS,
        bindings: [
          ['net', net], ['hits', hits],
          ['odds', this.map.logOdds, 'write'], ['valid', this.map.validity, 'write'],
          ['returnCount', this.map.returnCount, 'write']
        ],
        body: /* wgsl */ `
          var occupied = 0;
          var free = 0;
          var observed = 0u;
          var totalHits = 0u;
          for (var layer = 0u; layer < ${LAYERS}u; layer++) {
            let row = layer * ${MAP_CELLS}u + index;
            let hitCount = hits[row];
            totalHits += hitCount;
            let freeCount = i32(hitCount) - net[row];
            if (hitCount == 0u && freeCount == 0) { continue; }
            let voxelOdds = i32(hitCount) * ${occupiedTicks} - freeCount * ${freeTicks};
            occupied = max(occupied, voxelOdds);
            free = min(free, voxelOdds);
            observed = 1u;
          }
          // A height slice with a net hit takes precedence over free space above or below it.
          odds[index] = clamp(select(free, occupied, occupied > 0), -${cap}, ${cap});
          valid[index] = observed;
          returnCount[index] = totalHits;
        `
      });
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  run(): void {
    this.resources.submit(this.graph, 'dynamic-occupancy-lidar');
  }

  destroy(): void {
    this.resources.destroy();
  }
}
