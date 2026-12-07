// Sensor fusion in the image plane. Camera depth is dense where there is texture but its scale
// wanders; LiDAR depth is metric but sparse. Per camera, the toolkit's depth scale consistency
// fits one scale that brings the camera depth onto the LiDAR returns it overlaps and filters that
// scale over time. The fused depth is the LiDAR return where there is one and the corrected camera
// depth elsewhere, and it feeds the same bird's-eye-view fusion as the other two depth sources.
//
// So that the correction can be scored honestly, the LiDAR returns are split in two: one half fits
// the scale, and the other half, which the fit never saw, scores the depth before and after.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  DEPTH_SCALE_PARAMETER_COUNT,
  DEPTH_SCALE_STATE_LENGTH,
  GPUDepthScaleConsistency,
  GPUPerceptionMetrics,
  getGPUDepthScaleConsistencyParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {
  GPUResources,
  StageGraph,
  addKernel,
  rasterBand,
  readColumn,
  type Column
} from '../gpu/resources';
import {addBirdsEyeMap, type MapColumns, type MapPlacement} from '../perception/birds-eye-map';
import {WORK_PIXELS, type RigCamera} from '../perception/rig';

/** Inputs in the pipeline's packing: one working image per camera, camera-major. */
export type FusionInputs = {
  rig: readonly Pick<RigCamera, 'index' | 'name' | 'width' | 'height'>[];
  /** Axial depth in metres from the cameras alone, and its validity. */
  cameraDepth: Column<'float32'>;
  cameraDepthValidity: Column<'uint32'>;
  /** Axial depth in metres of the LiDAR returns seen through each camera, and its validity. */
  lidarDepth: Column<'float32'>;
  lidarValidity: Column<'uint32'>;
  placement: MapPlacement;
};

export type FusionSettings = {
  /** Camera pixels that must agree with LiDAR, after scaling, for a frame to update the scale. */
  minimumInlierCount: number;
  /** Largest ratio between scaled camera depth and LiDAR depth that counts as agreement. */
  inlierRatio: number;
};

export const DEFAULT_FUSION_SETTINGS: FusionSettings = {minimumInlierCount: 24, inlierRatio: 1.1};

/** Depth error against the held-out LiDAR returns of one camera. */
export type HeldOutScore = {
  absoluteRelative: number;
  deltaBelow125: number;
  validCount: number;
  valid: boolean;
};

export type CameraFusionSummary = {
  camera: string;
  /** Filtered factor applied to camera depth, or NaN before the first supported fit. */
  scale: number;
  /** Variance of the natural log of the scale. */
  variance: number;
  /** Whether a corrected depth was published this frame. */
  corrected: boolean;
  /** Whether this frame's own LiDAR overlap supported the scale, rather than a prediction. */
  fresh: boolean;
  inlierCount: number;
  /** Camera depth as estimated, and after the scale, against LiDAR returns the fit did not use. */
  before: HeldOutScore;
  after: HeldOutScore;
};

export type FusionSummary = {
  cameras: CameraFusionSummary[];
  /** Pixels with depth in the fused rasters, and how many of those came from LiDAR. */
  fusedCount: number;
  lidarCount: number;
};

/**
 * Whether a working pixel's LiDAR return is held out of the scale fit. A multiplicative hash of
 * the pixel index, so the two halves interleave along every scan line.
 */
export function isHeldOut(pixelIndex: number): boolean {
  return ((Math.imul(pixelIndex, 0x9e3779b1) >>> 16) & 1) === 1;
}

export class FusionStage {
  /** Fused axial depth per working pixel of every camera, camera-major, and its validity. */
  readonly depth: Column<'float32'>;
  readonly validity: Column<'uint32'>;
  /** Camera depth after the scale correction alone. */
  readonly correctedDepth: Column<'float32'>;
  readonly correctedValidity: Column<'uint32'>;
  /** Occupancy from the fused depth, on the pipeline's grid. */
  readonly map: MapColumns;
  /** The LiDAR split: returns that fit scales, and returns held out to score them. */
  readonly fitValidity: Column<'uint32'>;
  readonly heldOutValidity: Column<'uint32'>;

  private readonly resources: GPUResources;
  private readonly rig: FusionInputs['rig'];
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly evaluation: CompiledGPUCommandGraph<undefined>;
  private readonly state: Column<'float32'>;
  private readonly scale: Column<'float32'>;
  private readonly variance: Column<'float32'>;
  private readonly scaleValidity: Column<'uint32'>;
  private readonly inlierCount: Column<'uint32'>;
  private readonly complete: Column<'uint32'>;
  private readonly counts: Column<'uint32'>;
  private readonly metrics: Column<'float32x4'>;
  private readonly metricCount: Column<'uint32'>;
  private readonly metricValidity: Column<'uint32'>;

  constructor(device: Device, inputs: FusionInputs, settings: FusionSettings = DEFAULT_FUSION_SETTINGS) {
    this.resources = new GPUResources(device);
    this.rig = inputs.rig;
    try {
      const column = this.resources.column.bind(this.resources);
      const cameraCount = inputs.rig.length;
      const allPixels = cameraCount * WORK_PIXELS;
      this.depth = column('fused-depth', 'float32', allPixels);
      this.validity = column('fused-depth-validity', 'uint32', allPixels);
      this.correctedDepth = column('fusion-corrected-depth', 'float32', allPixels);
      this.correctedValidity = column('fusion-corrected-validity', 'uint32', allPixels);
      this.state = column('fusion-scale-state', 'float32', cameraCount * DEPTH_SCALE_STATE_LENGTH);
      this.scale = column('fusion-scale', 'float32', cameraCount);
      this.variance = column('fusion-scale-variance', 'float32', cameraCount);
      this.scaleValidity = column('fusion-scale-validity', 'uint32', cameraCount);
      this.inlierCount = column('fusion-inlier-count', 'uint32', cameraCount);
      this.complete = column('fusion-scale-complete', 'uint32', cameraCount);
      this.counts = column('fusion-counts', 'uint32', 2);
      // Two scores per camera: camera depth as estimated, then after the correction.
      this.metrics = column('fusion-metrics', 'float32x4', 2 * cameraCount);
      this.metricCount = column('fusion-metric-count', 'uint32', 2 * cameraCount);
      this.metricValidity = column('fusion-metric-validity', 'uint32', 2 * cameraCount);
      const fitValidity = column('fusion-fit-validity', 'uint32', allPixels);
      const heldOutValidity = column('fusion-held-out-validity', 'uint32', allPixels);
      this.fitValidity = fitValidity;
      this.heldOutValidity = heldOutValidity;
      const parameters = column(
        'fusion-scale-parameters',
        'float32',
        DEPTH_SCALE_PARAMETER_COUNT,
        getGPUDepthScaleConsistencyParameterValues({
          minimumInlierCount: settings.minimumInlierCount,
          inlierLogThreshold: Math.log(settings.inlierRatio)
        })
      );
      const status = (name: string) => column(`fusion-scale-${name}`, 'uint32', cameraCount);
      const invalidCount = status('invalid-count');
      const inputIncomplete = status('input-incomplete');
      const approximation = status('approximation');

      const graph = new StageGraph(device, {id: 'fusion'});
      addKernel(graph, {
        id: 'fusion-split-lidar',
        invocationCount: allPixels,
        bindings: [
          ['lidar', inputs.lidarValidity],
          ['fit', fitValidity, 'write'],
          ['heldOut', heldOutValidity, 'write']
        ],
        body: /* wgsl */ `
          let held = (((index % ${WORK_PIXELS}u) * 0x9e3779b1u) >> 16u) & 1u;
          let present = u32(lidar[index] != 0u);
          fit[index] = present * (1u - held);
          heldOut[index] = present * held;
        `
      });
      for (const camera of inputs.rig) {
        const first = camera.index * WORK_PIXELS;
        const band = (id: string, values: Column<'float32'>, validity: Column<'uint32'>) =>
          rasterBand(
            `fusion-${camera.name}-${id}`,
            graph.view(values, WORK_PIXELS, first),
            graph.view(validity, WORK_PIXELS, first)
          );
        const word = <Kind extends 'float32' | 'uint32'>(values: Column<Kind>) =>
          graph.view(values, 1, camera.index);
        graph.add(
          new GPUDepthScaleConsistency({
            id: `fusion-${camera.name}-scale`,
            grid: {width: camera.width, height: camera.height},
            depth: band('camera-depth', inputs.cameraDepth, inputs.cameraDepthValidity),
            reference: {layout: 'raster', depth: band('lidar-depth', inputs.lidarDepth, fitValidity)},
            parameters: graph.view(parameters),
            state: graph.view(
              this.state,
              DEPTH_SCALE_STATE_LENGTH,
              camera.index * DEPTH_SCALE_STATE_LENGTH
            ),
            output: {
              depth: {
                ...band('corrected-depth', this.correctedDepth, this.correctedValidity),
                validity: graph.view(this.correctedValidity, WORK_PIXELS, first)
              },
              scale: word(this.scale),
              variance: word(this.variance),
              validity: word(this.scaleValidity),
              inlierCount: word(this.inlierCount),
              status: {
                complete: word(this.complete),
                invalidCount: word(invalidCount),
                inputIncomplete: word(inputIncomplete),
                approximation: word(approximation)
              }
            }
          })
        );
      }
      addKernel(graph, {
        id: 'fusion-clear-counts',
        invocationCount: 2,
        bindings: [['counts', this.counts, 'atomic']],
        body: /* wgsl */ `atomicStore(&counts[index], 0u);`
      });
      addKernel(graph, {
        id: 'fusion-merge-depth',
        invocationCount: allPixels,
        bindings: [
          ['lidar', inputs.lidarDepth],
          ['lidarValid', inputs.lidarValidity],
          ['corrected', this.correctedDepth],
          ['correctedValid', this.correctedValidity],
          ['fused', this.depth, 'write'],
          ['fusedValid', this.validity, 'write'],
          ['counts', this.counts, 'atomic']
        ],
        // A LiDAR return is a measurement, so it always wins over the camera's estimate.
        body: /* wgsl */ `
          var value = 0.0;
          var valid = 0u;
          if (lidarValid[index] != 0u) {
            value = lidar[index];
            valid = 1u;
            atomicAdd(&counts[1], 1u);
          } else if (correctedValid[index] != 0u) {
            value = corrected[index];
            valid = 1u;
          }
          if (valid != 0u) {
            atomicAdd(&counts[0], 1u);
          }
          fused[index] = value;
          fusedValid[index] = valid;
        `
      });
      this.map = addBirdsEyeMap(graph, this.resources, {
        source: 'fused',
        rig: inputs.rig,
        placement: inputs.placement,
        depth: this.depth,
        depthValidity: this.validity
      });
      this.graph = this.resources.compile(graph);

      const evaluation = new StageGraph(device, {id: 'fusion-evaluate'});
      for (const camera of inputs.rig) {
        const first = camera.index * WORK_PIXELS;
        const band = (id: string, values: Column<'float32'>, validity: Column<'uint32'>) =>
          rasterBand(
            `fusion-${camera.name}-${id}`,
            evaluation.view(values, WORK_PIXELS, first),
            evaluation.view(validity, WORK_PIXELS, first)
          );
        const predictions = [
          band('scored-camera-depth', inputs.cameraDepth, inputs.cameraDepthValidity),
          band('scored-corrected-depth', this.correctedDepth, this.correctedValidity)
        ];
        for (const [order, prediction] of predictions.entries()) {
          const row = 2 * camera.index + order;
          evaluation.add(
            new GPUPerceptionMetrics({
              id: `fusion-metrics-${camera.name}-${order}`,
              metric: 'depth',
              alignment: 'none',
              prediction,
              reference: band(`held-out-${order}`, inputs.lidarDepth, heldOutValidity),
              output: {
                metrics: evaluation.view(this.metrics, 1, row),
                validCount: evaluation.view(this.metricCount, 1, row),
                validity: evaluation.view(this.metricValidity, 1, row)
              }
            })
          );
        }
      }
      this.evaluation = this.resources.compile(evaluation);
      this.reset();
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Fuses the depth of the frame the pipeline has just run. */
  run(): void {
    this.resources.submit(this.graph, 'fusion');
  }

  /** Forgets the filtered scales: the next frame with LiDAR overlap seeds them again. */
  reset(): void {
    this.state.buffer.write(new Float32Array(this.state.length));
  }

  async readSummary(): Promise<FusionSummary> {
    this.resources.submit(this.evaluation, 'fusion-evaluate');
    const [scale, variance, scaleValidity, inliers, complete, counts, metrics, metricCount, metricValidity] =
      await Promise.all(
        [
          this.scale,
          this.variance,
          this.scaleValidity,
          this.inlierCount,
          this.complete,
          this.counts,
          this.metrics,
          this.metricCount,
          this.metricValidity
        ].map(readColumn)
      );
    const score = (row: number): HeldOutScore => ({
      absoluteRelative: metrics.getFloat32(16 * row, true),
      deltaBelow125: metrics.getFloat32(16 * row + 8, true),
      validCount: metricCount.getUint32(4 * row, true),
      valid: metricValidity.getUint32(4 * row, true) !== 0
    });
    return {
      cameras: this.rig.map(camera => ({
        camera: camera.name,
        scale: scale.getFloat32(4 * camera.index, true),
        variance: variance.getFloat32(4 * camera.index, true),
        corrected: scaleValidity.getUint32(4 * camera.index, true) !== 0,
        fresh: complete.getUint32(4 * camera.index, true) === 1,
        inlierCount: inliers.getUint32(4 * camera.index, true),
        before: score(2 * camera.index),
        after: score(2 * camera.index + 1)
      })),
      fusedCount: counts.getUint32(0, true),
      lidarCount: counts.getUint32(4, true)
    };
  }

  destroy(): void {
    this.resources.destroy();
  }
}
