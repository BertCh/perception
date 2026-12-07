// LiDAR odometry: each sweep is registered to the previous one with the toolkit's GPUPointCloudICP,
// and the relative transforms are chained on the CPU into a trajectory that is scored against the
// dataset's own ego poses (see odometry-trajectory.ts).
//
// Per frame, on the GPU:
//   1. crop: drop stale rows, returns off the ego vehicle's own body and returns beyond the region
//      of interest (custom kernel);
//   2. select the first measured return per voxel, then GPUCompaction squeezes the
//      dense voxel grid into a fixed-capacity point list padded with an out-of-grid sentinel;
//   3. normals of that list with GPUPointCloudNeighborhoods + GPUPointCloudFeatures. They are not
//      used this frame: next frame this cloud is the ICP target and needs target normals;
//   4. two point-to-plane GPUPointCloudICP passes of the current list (source) against the
//      previous list (target), both Tukey-weighted so returns on moving vehicles fall out of the
//      fit. The coarse pass has a window wide enough for its seed; the fine pass starts where the
//      coarse one stopped and uses a tight window, because a wide window that tolerates a
//      metre of seed error also admits mismatched pairs that bias the answer by centimetres;
//   5. constant-velocity seed: the accepted transform is copied into the coarse parameter view as
//      the next frame's initial pose, without a CPU round trip (custom kernels move poses
//      between parameter views);
//   6. the current list and its normals become the previous ones (custom kernel).

import type {CommandEncoder, Device} from '@luma.gl/core';
import {Kernel} from '@luma.gl/graph';
import {
  getViewBinding,
  GPUCompaction,
  type CompiledGPUCommandGraph,
  type GPUCommandGraphComputeNode,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {GPUPointCloudVoxelDownsample} from '@luma.gl/graph/gpu-pointcloud';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPointCloudFeatures,
  GPUPointCloudICP,
  GPUPointCloudNeighborhoods,
  getGPUPointCloudICPParameterValues
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {Pose} from '../argoverse/log';
import {addKernel, GPUResources, readColumn, StageGraph, type Column} from '../gpu/resources';
import {POINT_CAPACITY} from '../perception/pipeline';
import {identityPose, poseFromColumnMajor, poseToColumnMajor} from './odometry-trajectory';

/** The pipeline columns odometry reads: LiDAR returns in the ego frame and their count. */
export type OdometryInputs = {
  points: Column<'float32x3'>;
  pointCount: Column<'uint32'>;
};

export type OdometrySeed = 'constant-velocity' | 'identity';

/** Correspondence cutoff and Tukey scale of one ICP pass, in metres. */
export type ICPWindow = {
  maximumDistance: number;
  /** Residuals at or above this get zero weight. */
  robustScale: number;
};

export type OdometrySettings = {
  /**
   * Initial pose for each registration. `'constant-velocity'` reuses the previous accepted step,
   * `'identity'` starts every registration at zero motion. The first step after a reset always
   * starts at identity.
   */
  seed: OdometrySeed;
  /** Edge of the downsampling voxel, in metres. */
  voxelSize: number;
  /** Radius of the neighbourhood that estimates each target normal, in metres. */
  normalRadius: number;
  /** Coarse pass from an identity seed: must cover a whole step of motion (about 1 m at 10 m/s). */
  acquisition: ICPWindow;
  /** Coarse pass from the previous step: must cover a change of velocity between sweeps. */
  tracking: ICPWindow;
  /** Fine pass, from the coarse result. */
  refinement: ICPWindow;
};

/** ICP work and precision settings. Registration windows still apply to both presets. */
export type OdometryBudget = {
  coarseIterations: number;
  fineIterations: number;
  coarseTranslationTolerance: number;
  fineTranslationTolerance: number;
  rotationTolerance: number;
  denseVoxelOutput: boolean;
  packedStep?: boolean;
  /** Reuse the previous sweep's voxel grid and gate correspondence work on convergence. */
  voxelSearch?: boolean;
};

export const DEFAULT_ODOMETRY_SETTINGS: OdometrySettings = {
  seed: 'constant-velocity',
  voxelSize: 0.5,
  normalRadius: 1.2,
  acquisition: {maximumDistance: 2.5, robustScale: 2},
  tracking: {maximumDistance: 1, robustScale: 0.5},
  refinement: {maximumDistance: 0.4, robustScale: 0.2}
};

/** Compile-time ICP budget per pass. Unrolled into graph passes. */
export const ODOMETRY_COARSE_ITERATIONS = 16;
export const ODOMETRY_FINE_ITERATIONS = 12;
export const DEFAULT_ODOMETRY_BUDGET: OdometryBudget = {
  coarseIterations: ODOMETRY_COARSE_ITERATIONS,
  fineIterations: ODOMETRY_FINE_ITERATIONS,
  coarseTranslationTolerance: 0.001,
  fineTranslationTolerance: 0.0001,
  rotationTolerance: 0.00005,
  denseVoxelOutput: false,
  packedStep: true,
  voxelSearch: true
};
/** Downsampled points kept per sweep. A 0.5 m grid holds about 14,000 on the Argoverse log. */
export const ODOMETRY_SOURCE_CAPACITY = 65536;

/**
 * Region of interest in the ego frame, in metres. Beyond 50 m the rings are too sparse for
 * normals and contribute little but outliers. The ego box covers the car body around the
 * rear-axle origin so returns from the roof or mirrors cannot pin the estimate to zero motion.
 */
const REGION = {halfExtent: 50, minimumZ: -5, maximumZ: 7} as const;
const EGO_BOX = {minimumX: -2, maximumX: 5, halfWidth: 1.5} as const;
/** Position of padding rows: outside every search grid, so they never match or index. */
const SENTINEL = 1e5;
/** ICP and neighbourhood search-grid cell, in metres. */
const SEARCH_CELL = 1.2;
const NORMAL_CAPACITY = 16;
/** Scalar words before the column-major initial pose in the ICP parameter view. */
const PARAMETER_SCALARS = 6;
const PARAMETER_WORDS = 22;
const MATCH_WORKGROUP_SIZE = 128;

function getVoxelGridWGSL(grid: readonly [number, number, number], voxelSize: number): string {
  return /* wgsl */ `
    const VOXEL_ORIGIN = vec3f(-${REGION.halfExtent}, -${REGION.halfExtent}, ${REGION.minimumZ});
    const VOXEL_SIZE = ${Math.fround(voxelSize)};
    const VOXEL_DIMS = vec3i(${grid.join(', ')});

    fn getVoxelCell(point: vec3f) -> vec3i {
      return vec3i(floor((point - VOXEL_ORIGIN) / VOXEL_SIZE));
    }

    fn getVoxelRow(cell: vec3i) -> u32 {
      return u32((cell.z * VOXEL_DIMS.y + cell.y) * VOXEL_DIMS.x + cell.x);
    }
  `;
}

/** ICP outcome codes from the toolkit (`GPU_POINT_CLOUD_ICP_STATUS_*`). */
export const ICP_STATUS_NAMES = [
  'converged',
  'iteration-limit',
  'insufficient-matches',
  'degenerate',
  'eigensolve-exhausted',
  'invalid-covariance'
] as const;
export type ICPStatusName = (typeof ICP_STATUS_NAMES)[number];

export type OdometryStep = {
  /**
   * Current ego frame to previous ego frame (the pose of the car now, seen from where it was a
   * sweep ago), row-major 3 × 4 in float64. Chain with `chainSteps` from odometry-trajectory.ts.
   */
  currentToPrevious: Pose;
  /** True when the fine pass converged or ran its budget out; false for any failure code. */
  accepted: boolean;
  status: ICPStatusName;
  coarseStatus: ICPStatusName;
  /** Iterations that changed the pose, per pass. */
  coarseIterations: number;
  iterations: number;
  /** Fine-pass point-to-plane RMS residual over weighted pairs before its last update, in metres. */
  residual: number;
  /** Fine-pass weighted pairs before its last update. */
  inlierCount: number;
  /** Downsampled current points (the ICP source). */
  sourceCount: number;
  /** Voxels that did not fit in the source capacity. Zero unless the region is too dense. */
  droppedVoxels: number;
  /** Which initial pose this registration started from. */
  seed: 'identity' | 'previous-step';
};

type ICPOutputs = {
  transform: Column<'float32'>;
  history: Column<'float32x3'>;
  inlierMask: Column<'uint32'>;
  status: Column<'uint32'>;
  parameters: Column<'float32'>;
};

export type OdometryColumns = {
  /** Downsampled current sweep, ego frame, padded with sentinel rows past `sourceCount`. */
  source: Column<'float32x3'>;
  /** Fine-pass correspondence flags of `source` rows at the final pose; zero where Tukey rejected. */
  inlierMask: Column<'uint32'>;
  /** Column-major 4 × 4 current-to-previous transform of the fine pass. */
  transform: Column<'float32'>;
  /** [voxel count, kept count]. */
  counts: Column<'uint32'>;
};

export class OdometryStage {
  readonly settings: OdometrySettings;
  readonly columns: OdometryColumns;

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly coarse: ICPOutputs;
  private readonly fine: ICPOutputs;
  private readonly step: Column<'uint32'> | null;
  private readonly previous: Column<'float32x3'>;
  private readonly budget: OdometryBudget;
  /** Sweeps registered since the last reset. Below two there is no previous sweep yet. */
  private framesSinceReset = 0;
  private lastSeed: OdometryStep['seed'] = 'identity';

  constructor(
    device: Device,
    inputs: OdometryInputs,
    settings: Partial<OdometrySettings> = {},
    budget: OdometryBudget = DEFAULT_ODOMETRY_BUDGET
  ) {
    this.settings = {...DEFAULT_ODOMETRY_SETTINGS, ...settings};
    this.budget = budget;
    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const {voxelSize, normalRadius} = this.settings;
      const voxelGrid = [
        Math.ceil((2 * REGION.halfExtent) / voxelSize),
        Math.ceil((2 * REGION.halfExtent) / voxelSize),
        Math.ceil((REGION.maximumZ - REGION.minimumZ) / voxelSize)
      ] as const;
      const voxelCount = voxelGrid[0] * voxelGrid[1] * voxelGrid[2];
      const searchGrid = {
        origin: [-REGION.halfExtent - 1, -REGION.halfExtent - 1, REGION.minimumZ - 1] as const,
        cellSize: SEARCH_CELL,
        dimensions: [
          Math.ceil((2 * REGION.halfExtent + 2) / SEARCH_CELL),
          Math.ceil((2 * REGION.halfExtent + 2) / SEARCH_CELL),
          Math.ceil((REGION.maximumZ - REGION.minimumZ + 2) / SEARCH_CELL)
        ] as const
      };
      const sentinel = new Float32Array(3 * ODOMETRY_SOURCE_CAPACITY).fill(SENTINEL);

      const representatives = column('odometry-voxel-rows', 'uint32', voxelCount);
      const compactRows = column('odometry-compact-rows', 'uint32', voxelCount);
      const compactCount = column('odometry-compact-count', 'uint32', 1);
      const source = column('odometry-source', 'float32x3', ODOMETRY_SOURCE_CAPACITY, sentinel);
      const sourceNormals = column('odometry-source-normals', 'float32x3', ODOMETRY_SOURCE_CAPACITY);
      this.previous = column('odometry-target', 'float32x3', ODOMETRY_SOURCE_CAPACITY, sentinel);
      const previousNormals = column('odometry-target-normals', 'float32x3', ODOMETRY_SOURCE_CAPACITY);
      const targetVoxels = budget.voxelSearch ? column('odometry-target-voxels', 'uint32', voxelCount) : null;
      const voxelGridWGSL = getVoxelGridWGSL(voxelGrid, voxelSize);
      const makeICPOutputs = (name: string, iterations: number): ICPOutputs => ({
        transform: column(`odometry-${name}-transform`, 'float32', 16),
        history: column(`odometry-${name}-history`, 'float32x3', iterations),
        inlierMask: column(`odometry-${name}-inliers`, 'uint32', ODOMETRY_SOURCE_CAPACITY),
        status: column(`odometry-${name}-status`, 'uint32', 1),
        parameters: column(`odometry-${name}-parameters`, 'float32', PARAMETER_WORDS)
      });
      this.coarse = makeICPOutputs('coarse', budget.coarseIterations);
      this.fine = makeICPOutputs('fine', budget.fineIterations);
      this.columns = {
        source,
        inlierMask: this.fine.inlierMask,
        transform: this.fine.transform,
        counts: column('odometry-counts', 'uint32', 2)
      };
      this.writeParameters(true);

      const graph = new StageGraph(device, {id: 'odometry'});
      recordWGSLKernelNodes(graph);
      const crop = /* wgsl */ `
        let point = vec3f(points[3u * index], points[3u * index + 1u], points[3u * index + 2u]);
        let inRegion = all(abs(point.xy) < vec2f(${REGION.halfExtent})) &&
          point.z > ${REGION.minimumZ} && point.z < ${REGION.maximumZ};
        let onEgo = point.x > ${EGO_BOX.minimumX} && point.x < ${EGO_BOX.maximumX} &&
          abs(point.y) < ${EGO_BOX.halfWidth};
      `;
      let voxelFlags = representatives;
      if (budget.denseVoxelOutput) {
        const cropped = column('odometry-cropped', 'float32x3', POINT_CAPACITY);
        voxelFlags = column('odometry-voxel-counts', 'uint32', voxelCount);
        const voxelPositions = column('odometry-voxel-positions', 'float32x3', voxelCount);
        addKernel(graph, {
          id: 'odometry-crop',
          invocationCount: POINT_CAPACITY,
          bindings: [
            ['points', inputs.points],
            ['pointCount', inputs.pointCount],
            ['cropped', cropped, 'write']
          ],
          body: /* wgsl */ `
            var position = vec3f(${SENTINEL});
            if (index < pointCount[0]) {
              ${crop}
              if (inRegion && !onEgo) { position = point; }
            }
            cropped[3u * index] = position.x;
            cropped[3u * index + 1u] = position.y;
            cropped[3u * index + 2u] = position.z;
          `
        });
        graph.add(
          new GPUPointCloudVoxelDownsample({
            id: 'odometry-voxels',
            positions: graph.view(cropped),
            origin: [-REGION.halfExtent, -REGION.halfExtent, REGION.minimumZ],
            voxelSize,
            gridSize: voxelGrid,
            representatives: graph.view(representatives),
            counts: graph.view(voxelFlags),
            output: graph.view(voxelPositions)
          })
        );
      } else {
        addKernel(graph, {
          id: 'odometry-clear-voxels',
          invocationCount: voxelCount,
          bindings: [['representatives', representatives, 'write']],
          body: 'representatives[index] = 0u;'
        });
        addKernel(graph, {
          id: 'odometry-select-voxels',
          invocationCount: POINT_CAPACITY,
          bindings: [
            ['points', inputs.points],
            ['pointCount', inputs.pointCount],
            ['representatives', representatives, 'atomic']
          ],
          body: /* wgsl */ `
            if (index >= pointCount[0]) { return; }
            ${crop}
            if (!inRegion || onEgo) { return; }
            let coordinate = (point - vec3f(-${REGION.halfExtent}, -${REGION.halfExtent}, ${REGION.minimumZ})) /
              ${Math.fround(voxelSize)};
            if (!all(coordinate >= vec3f(0.0)) ||
                !all(coordinate < vec3f(${voxelGrid.join(', ')}))) { return; }
            let cell = vec3u(floor(coordinate));
            let voxel = (cell.z * ${voxelGrid[1]}u + cell.y) * ${voxelGrid[0]}u + cell.x;
            // Invert the row so atomicMax chooses the first return and 0 marks an empty voxel.
            atomicMax(&representatives[voxel], ${POINT_CAPACITY}u - index);
          `
        });
      }
      graph.add(
        new GPUCompaction({
          id: 'odometry-compact',
          input: graph.view(representatives),
          flags: graph.view(voxelFlags),
          output: graph.view(compactRows),
          count: graph.view(compactCount)
        })
      );
      addKernel(graph, {
        id: 'odometry-gather',
        invocationCount: ODOMETRY_SOURCE_CAPACITY,
        bindings: [
          ['compactRows', compactRows],
          ['compactCount', compactCount],
          ['points', inputs.points],
          ['source', source, 'write'],
          ['counts', this.columns.counts, 'write']
        ],
        body: /* wgsl */ `
        let kept = min(compactCount[0], ${ODOMETRY_SOURCE_CAPACITY}u);
        var position = vec3f(${SENTINEL});
        if (index < kept) {
          let row = ${budget.denseVoxelOutput ? 'compactRows[index]' : `${POINT_CAPACITY}u - compactRows[index]`};
          position = vec3f(points[3u * row], points[3u * row + 1u], points[3u * row + 2u]);
        }
        source[3u * index] = position.x;
        source[3u * index + 1u] = position.y;
        source[3u * index + 2u] = position.z;
        if (index == 0u) {
          counts[0] = compactCount[0];
          counts[1] = kept;
        }
      `
      });
      const neighbors = {
        indices: column('odometry-neighbor-rows', 'uint32', ODOMETRY_SOURCE_CAPACITY * NORMAL_CAPACITY),
        squaredDistances: column(
          'odometry-neighbor-distances',
          'float32',
          ODOMETRY_SOURCE_CAPACITY * NORMAL_CAPACITY
        ),
        counts: column('odometry-neighbor-counts', 'uint32', ODOMETRY_SOURCE_CAPACITY),
        status: column('odometry-neighbor-status', 'uint32', ODOMETRY_SOURCE_CAPACITY)
      };
      graph.add(
        new GPUPointCloudNeighborhoods({
          id: 'odometry-neighborhoods',
          positions: graph.view(source),
          radius: normalRadius,
          capacity: NORMAL_CAPACITY,
          grid: searchGrid,
          output: {
            indices: graph.view(neighbors.indices),
            squaredDistances: graph.view(neighbors.squaredDistances),
            counts: graph.view(neighbors.counts),
            status: graph.view(neighbors.status)
          }
        })
      );
      graph.add(
        new GPUPointCloudFeatures({
          id: 'odometry-normals',
          positions: graph.view(source),
          indices: graph.view(neighbors.indices),
          counts: graph.view(neighbors.counts),
          capacity: NORMAL_CAPACITY,
          output: {
            normals: graph.view(sourceNormals),
            eigenvalues: graph.view(column('odometry-eigenvalues', 'float32x3', ODOMETRY_SOURCE_CAPACITY)),
            shapes: graph.view(column('odometry-shapes', 'float32x3', ODOMETRY_SOURCE_CAPACITY)),
            status: graph.view(column('odometry-feature-status', 'uint32', ODOMETRY_SOURCE_CAPACITY))
          }
        })
      );
      const addICP = (name: string, outputs: ICPOutputs, iterations: number) => {
        const operation = new GPUPointCloudICP({
          id: `odometry-icp-${name}`,
          source: graph.view(source),
          target: graph.view(this.previous),
          targetNormals: graph.view(previousNormals),
          targetGrid: searchGrid,
          metric: 'point-to-plane',
          // Scale and cutoff here are placeholders: the parameter view supplies both per frame.
          robust: {method: 'tukey', scale: 1},
          maximumDistance: 1,
          maximumIterations: iterations,
          parameters: graph.view(outputs.parameters),
          output: {
            transform: graph.view(outputs.transform),
            history: graph.view(outputs.history),
            inlierMask: graph.view(outputs.inlierMask),
            status: graph.view(outputs.status)
          }
        });
        if (targetVoxels) {
          addVoxelICP(graph, operation, iterations, this.columns.counts, targetVoxels, voxelGridWGSL);
        } else {
          for (const node of operation.getCommandNodes(graph)) graph.add(markAcceptedPlaneUpdate(graph, node));
        }
      };
      // Copies a pose into a parameter view's initial-pose words: the `from` pose when its pass
      // was accepted, else the `fallback` parameter view's own initial pose (when given).
      const addPoseCopy = (id: string, from: ICPOutputs, to: Column<'float32'>, fallback?: Column<'float32'>) =>
        addKernel(graph, {
          id,
          invocationCount: 16,
          bindings: [
            ['status', from.status],
            ['transform', from.transform],
            ...(fallback ? [['fallback', fallback] as const] : []),
            ['parameters', to, 'write']
          ],
          body: /* wgsl */ `
          if (status[0] <= 1u) {
            parameters[${PARAMETER_SCALARS}u + index] = transform[index];
          } ${fallback ? `else { parameters[${PARAMETER_SCALARS}u + index] = fallback[${PARAMETER_SCALARS}u + index]; }` : ''}
        `
        });
      addICP('coarse', this.coarse, budget.coarseIterations);
      addPoseCopy('odometry-refine-seed', this.coarse, this.fine.parameters, this.coarse.parameters);
      addICP('fine', this.fine, budget.fineIterations);
      if (this.settings.seed === 'constant-velocity') {
        // A failed registration keeps the older seed rather than propagating a bad pose.
        addPoseCopy('odometry-next-seed', this.fine, this.coarse.parameters);
      }
      if (targetVoxels) {
        graph.add(createFillNode(graph, {
          id: 'odometry-clear-target-voxels',
          operation: 'odometry',
          view: graph.view(targetVoxels),
          type: 'u32',
          value: '0u'
        }));
      }
      addKernel(graph, {
        id: 'odometry-keep-target',
        invocationCount: ODOMETRY_SOURCE_CAPACITY,
        bindings: [
          ['source', source],
          ['sourceNormals', sourceNormals],
          ['previousCloud', this.previous, 'write'],
          ['previousNormals', previousNormals, 'write'],
          ...(targetVoxels ? [['targetVoxels', targetVoxels, 'write'] as const, ['counts', this.columns.counts] as const] : [])
        ],
        declarations: targetVoxels ? voxelGridWGSL : undefined,
        body: /* wgsl */ `
        for (var axis = 0u; axis < 3u; axis++) {
          previousCloud[3u * index + axis] = source[3u * index + axis];
          previousNormals[3u * index + axis] = sourceNormals[3u * index + axis];
        }
        ${targetVoxels ? `
          if (index < counts[1]) {
            let point = vec3f(source[3u * index], source[3u * index + 1u], source[3u * index + 2u]);
            targetVoxels[getVoxelRow(getVoxelCell(point))] = index + 1u;
          }
        ` : ''}
      `
      });
      this.step = budget.packedStep
        ? column('odometry-step', 'uint32', 24)
        : null;
      if (this.step) {
        addKernel(graph, {
          id: 'odometry-publish-step',
          invocationCount: 1,
          bindings: [
            ['transform', this.fine.transform],
            ['coarseHistory', this.coarse.history],
            ['fineHistory', this.fine.history],
            ['coarseStatus', this.coarse.status],
            ['fineStatus', this.fine.status],
            ['counts', this.columns.counts],
            ['step', this.step, 'write']
          ],
          body: /* wgsl */ `
            for (var word = 0u; word < 16u; word++) {
              step[word] = bitcast<u32>(transform[word]);
            }
            var coarseIterations = 0u;
            var fineIterations = 0u;
            for (var row = 0u; row < ${budget.coarseIterations}u; row++) {
              if (coarseHistory[3u * row + 2u] != 0.0) { coarseIterations = row + 1u; }
            }
            for (var row = 0u; row < ${budget.fineIterations}u; row++) {
              if (fineHistory[3u * row + 2u] != 0.0) { fineIterations = row + 1u; }
            }
            let last = 3u * (max(1u, fineIterations) - 1u);
            step[16] = coarseStatus[0];
            step[17] = fineStatus[0];
            step[18] = coarseIterations;
            step[19] = fineIterations;
            step[20] = bitcast<u32>(fineHistory[last]);
            step[21] = bitcast<u32>(fineHistory[last + 1u]);
            step[22] = counts[0];
            step[23] = counts[1];
          `
        });
      }
      this.graph = this.resources.compile(graph);
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  /** Registers the sweep the pipeline uploaded to the previous one. Call after `pipeline.run()`. */
  run(): void {
    const encoder = this.resources.device.createCommandEncoder({id: 'odometry'});
    try {
      this.encode(encoder);
      this.resources.device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }

  /** Records one sweep on a caller-owned encoder. Submit it before encoding the next sweep. */
  encode(encoder: CommandEncoder) {
    const seeded = this.settings.seed === 'constant-velocity' && this.framesSinceReset >= 2;
    // Scalars only when seeded: in constant-velocity mode the GPU owns the initial-pose words.
    this.writeParameters(!seeded);
    this.lastSeed = seeded ? 'previous-step' : 'identity';
    const encoding = this.graph.encode(encoder, {parameters: undefined});
    this.framesSinceReset++;
    return encoding;
  }

  /** Forgets the previous sweep and the motion seed. Call after a seek. */
  reset(): void {
    this.framesSinceReset = 0;
    this.previous.buffer.write(new Float32Array(3 * ODOMETRY_SOURCE_CAPACITY).fill(SENTINEL));
    this.writeParameters(true);
  }

  /**
   * Reads the registration of the latest `run()`. Null for the first sweep after a reset, which
   * has nothing to register against.
   */
  async readStep(): Promise<OdometryStep | null> {
    if (this.framesSinceReset < 2) return null;
    const seed = this.lastSeed;
    if (this.step) {
      const words = await readColumn(this.step);
      const fineCode = words.getUint32(68, true);
      const sourceCount = words.getUint32(92, true);
      return {
        currentToPrevious: readTransform(words),
        accepted: fineCode <= 1,
        status: getStatusName(fineCode),
        coarseStatus: getStatusName(words.getUint32(64, true)),
        coarseIterations: words.getUint32(72, true),
        iterations: words.getUint32(76, true),
        residual: words.getFloat32(84, true),
        inlierCount: words.getFloat32(80, true),
        sourceCount,
        droppedVoxels: words.getUint32(88, true) - sourceCount,
        seed
      };
    }
    const [transform, coarse, fine, counts] = await Promise.all([
      readColumn(this.fine.transform),
      readPass(this.coarse),
      readPass(this.fine),
      readColumn(this.columns.counts)
    ]);
    return {
      currentToPrevious: readTransform(transform),
      accepted: fine.code <= 1,
      status: fine.status,
      coarseStatus: coarse.status,
      coarseIterations: coarse.iterations,
      iterations: fine.iterations,
      residual: fine.residual,
      inlierCount: fine.inlierCount,
      sourceCount: counts.getUint32(4, true),
      droppedVoxels: counts.getUint32(0, true) - counts.getUint32(4, true),
      seed
    };
  }

  destroy(): void {
    this.resources.destroy();
  }

  /** Writes both passes' scalar words, and the coarse identity initial pose when `withPose` is set. */
  private writeParameters(withPose: boolean): void {
    const acquiring = this.settings.seed === 'identity' || this.framesSinceReset < 2;
    const pack = (window: ICPWindow, translationTolerance: number) =>
      getGPUPointCloudICPParameterValues({
        ...window,
        translationTolerance,
        rotationTolerance: this.budget.rotationTolerance,
        robustMethod: 'tukey',
        initialTransform: poseToColumnMajor(identityPose())
      });
    const coarse = pack(
      acquiring ? this.settings.acquisition : this.settings.tracking,
      this.budget.coarseTranslationTolerance
    );
    this.coarse.parameters.buffer.write(withPose ? coarse : coarse.subarray(0, PARAMETER_SCALARS));
    // The fine pass's initial pose always comes from the coarse pass on the GPU.
    this.fine.parameters.buffer.write(
      pack(this.settings.refinement, this.budget.fineTranslationTolerance).subarray(0, PARAMETER_SCALARS)
    );
  }
}

function getStatusName(code: number): ICPStatusName {
  return ICP_STATUS_NAMES[code] ?? 'invalid-covariance';
}

function readTransform(words: DataView): Pose {
  return poseFromColumnMajor(Array.from({length: 16}, (_, index) => words.getFloat32(4 * index, true)));
}

/** Keep the toolkit's fit, but store a successful solve flag in place of its translation norm. */
function markAcceptedPlaneUpdate(graph: StageGraph, node: GPUCommandNode<undefined>): GPUCommandNode<undefined> {
  if (node.type !== 'compute' || !/-solve-\d+-chunk-\d+$/.test(node.id)) return node;
  const record = getWGSLKernelNodeRecord(graph, node.id);
  const layout = node.kernel;
  const accepted = 'writeHistory(readDispatchParameter(0u),vec3f(count,residual,step));';
  const carry = 'for(var entry=0u;entry<17u;entry++){writeNext(entry,readState(entry));}';
  const active = 'if(readState(16u)!=1.0){return;}';
  if (!record?.source.includes(accepted) || !layout ||
      !record.source.includes(carry) || !record.source.includes(active)) {
    throw new Error(`OdometryStage: unrecognized point-to-plane solve ${node.id}`);
  }
  const source = record.source
    .replace(active, '')
    .replace(carry, `${carry}
      if (readState(16u) != 1.0) {
        writeHistory(readDispatchParameter(0u), vec3f(0.0));
        return;
      }`)
    .replace(accepted, 'writeHistory(readDispatchParameter(0u),vec3f(count,residual,1.0));');
  const [x, y, z] = record.workgroups;
  const marked: GPUCommandGraphComputeNode<undefined> = {
    ...node,
    kernel: {...layout, source},
    compile: ({device}) => {
      const kernel = new Kernel(device, {
        id: 'odometry-plane-solve',
        source,
        shaderLayout: {
          bindings: record.bindings.map(({name, access}, location) => ({
            name, location, group: 0,
            type: access === 'read' ? 'read-only-storage' : 'storage'
          }))
        }
      });
      return {
        encode: ({computePass, getBuffer}) => kernel.dispatch(computePass, {
          x, y, z,
          bindings: Object.fromEntries(record.bindings.map(({name, view}) => [name, getViewBinding(view, getBuffer)]))
        }),
        destroy: () => kernel.destroy()
      };
    },
    compileAsync: undefined
  };
  return marked;
}

/**
 * Retain the toolkit's reduction, rank-revealing solve and pose update. Replace only the
 * correspondence dispatches: an occupied downsampling voxel already names the sole target
 * point it contains, so this pipeline can omit the general-purpose target sort and cell ranges.
 */
function addVoxelICP(
  graph: StageGraph,
  operation: GPUPointCloudICP,
  iterations: number,
  counts: Column<'uint32'>,
  targetVoxels: Column<'uint32'>,
  voxelGridWGSL: string
): void {
  const nodes = operation.getCommandNodes(graph);
  const id = operation.id;
  const matchIds = Array.from({length: iterations + 1}, (_, round) => `${id}-match-${round}`);
  const matches = matchIds.map(matchId => getWGSLKernelNodeRecord(graph, matchId));
  const matchBindings = ['source', 'targetPositions', 'state', 'parameters', 'weights', 'matchIds'] as const;
  // The toolkit exposes the registered module alongside its bindings. Retain its exact
  // cutoff and tie predicates, including the dependency functions between these markers.
  const predicates = matches[0]?.declarations?.match(
    /fn pointCloudNormKeysSeparated\([\s\S]*?\nfn isPreferredPointCloudICPPair\([\s\S]*?\n\}/
  )?.[0];
  const momentsNode = nodes.find(node => node.id === `${id}-moments-0`);
  const momentsCount = momentsNode?.workload?.maximumInvocationCount;
  const momentsSize = momentsNode?.type === 'compute' ? momentsNode.kernel?.workgroupSize[0] : undefined;
  const targetIndex = `${id}-target-index`;
  // Records expose the toolkit views without copying its solver. Keep the complete toolkit
  // operation if an installed version uses a different node or binding layout.
  if (!predicates || !momentsCount || !momentsSize || !nodes.some(node => node.id.startsWith(targetIndex)) ||
      matches.some(match => !match || !matchBindings.every(name => match.bindings.some(binding => binding.name === name))) ||
      matchIds.some(matchId => !nodes.some(node => node.id === matchId)) ||
      Array.from({length: iterations}, (_, round) => `${id}-moments-${round}`)
        .some(momentId => !nodes.some(node => node.id === momentId && node.type === 'compute'))) {
    for (const node of nodes) graph.add(markAcceptedPlaneUpdate(graph, node));
    return;
  }
  const first = matches[0]!;
  const rows = first.invocationCount;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-active-dispatches`,
    operation: 'odometry',
    shapes: [[rows, MATCH_WORKGROUP_SIZE], [momentsCount, momentsSize]]
  });
  const weights = first.bindings.find(binding => binding.name === 'weights')!.view as GraphDataView<'float32'>;
  graph.add(createFillNode(graph, {
    id: `${id}-clear-weights`,
    operation: 'odometry',
    view: weights,
    type: 'f32',
    value: '0.0'
  }));
  const countsView = graph.view(counts);
  const targetView = graph.view(targetVoxels);
  for (const node of nodes) {
    if (node.id.startsWith(targetIndex)) continue;
    const round = matchIds.indexOf(node.id);
    if (round < 0) {
      if (node.type === 'compute' && node.id.startsWith(`${id}-moments-`)) {
        const {condition, extraResources} = gate.getGate(1);
        graph.add({...node, condition, resources: [...(node.resources ?? []), ...extraResources]});
      } else {
        graph.add(markAcceptedPlaneUpdate(graph, node));
      }
      continue;
    }
    const bindings = matches[round]!.bindings.filter(binding =>
      matchBindings.some(name => name === binding.name)
    );
    const state = bindings.find(binding => binding.name === 'state')!;
    graph.add(createWGSLKernelNode(graph, {
      id: `${node.id}-active-rows`,
      operation: 'odometry',
      invocationCount: 1,
      bindings: [state, {name: 'counts', view: countsView, type: 'u32', access: 'read'}, gate.binding],
      body: /* wgsl */ `
        ${gate.armWGSL}
        dispatch[dispatchOffset] = (counts[countsOffset + 1u] + ${MATCH_WORKGROUP_SIZE - 1}u) /
          ${MATCH_WORKGROUP_SIZE}u;
        ${round < iterations ? `
          if (state[stateOffset + 16u] != 1.0) {
            ${gate.disarmWGSL}
          }
        ` : ''}
      `
    }));
    graph.add(createWGSLKernelNode(graph, {
      id: `${node.id}-voxels`,
      operation: 'odometry',
      invocationCount: rows,
      workgroupSize: MATCH_WORKGROUP_SIZE,
      bindings: [
        ...bindings,
        {name: 'counts', view: countsView, type: 'u32', access: 'read'},
        {name: 'targetVoxels', view: targetView, type: 'u32', access: 'read'}
      ],
      ...gate.getGate(0),
      declarations: voxelGridWGSL + predicates,
      body: /* wgsl */ `
        if (index >= counts[countsOffset + 1u]) { return; }
        let sourceRow = sourceOffset + 3u * index;
        let point = vec3f(source[sourceRow], source[sourceRow + 1u], source[sourceRow + 2u]);
        let rotation = mat3x3f(
          vec3f(state[stateOffset], state[stateOffset + 1u], state[stateOffset + 2u]),
          vec3f(state[stateOffset + 4u], state[stateOffset + 5u], state[stateOffset + 6u]),
          vec3f(state[stateOffset + 8u], state[stateOffset + 9u], state[stateOffset + 10u])
        );
        let position = rotation * point + vec3f(state[stateOffset + 12u], state[stateOffset + 13u], state[stateOffset + 14u]);
        let maximumDistance = parameters[parametersOffset];
        let maximumDistanceSquared = parameters[parametersOffset + 1u];
        let robustRadiusSquared = parameters[parametersOffset + 3u];
        // Outside the Tukey radius a match has zero weight. Search a few ulps past that
        // boundary so a float32 rounding in the dot product cannot hide a weighted match.
        let radius = min(maximumDistance, sqrt(robustRadiusSquared) * (1.0 + 7.6293945e-6));
        let scaled = (position - VOXEL_ORIGIN) / VOXEL_SIZE;
        // Include cells at the radius boundary even when scaled coordinates round across an edge.
        let reach = radius / VOXEL_SIZE + 0.0001;
        let lower = vec3i(clamp(floor(scaled - reach), vec3f(0.0), vec3f(VOXEL_DIMS)));
        let upper = vec3i(clamp(floor(scaled + reach), vec3f(-1.0), vec3f(VOXEL_DIMS - vec3i(1))));
        var best = maximumDistanceSquared;
        var nearestPoint = vec3f(0.0);
        var nearest = 0xffffffffu;
        for (var z = lower.z; z <= upper.z; z++) {
          for (var y = lower.y; y <= upper.y; y++) {
            let first = getVoxelRow(vec3i(0, y, z));
            for (var x = lower.x; x <= upper.x; x++) {
              let entry = targetVoxels[targetVoxelsOffset + first + u32(x)];
              if (entry == 0u) { continue; }
              let row = entry - 1u;
              let start = targetPositionsOffset + 3u * row;
              let candidate = vec3f(targetPositions[start], targetPositions[start + 1u], targetPositions[start + 2u]);
              let delta = candidate - position;
              let distance = dot(delta, delta);
              if (isPointCloudICPPairWithinCutoff(candidate, position, distance, maximumDistance, maximumDistanceSquared) &&
                  isPreferredPointCloudICPPair(candidate, position, distance, row, nearestPoint, best, nearest)) {
                best = distance;
                nearest = row;
                nearestPoint = candidate;
              }
            }
          }
        }
        let tukey = max(0.0, 1.0 - best / robustRadiusSquared);
        weights[weightsOffset + index] = select(0.0, tukey * tukey, nearest != 0xffffffffu);
        matchIds[matchIdsOffset + index] = nearest;
      `
    }));
  }
}

async function readPass(pass: ICPOutputs) {
  const [history, status] = await Promise.all([readColumn(pass.history), readColumn(pass.status)]);
  const code = status.getUint32(0, true);
  const rows = history.byteLength / 12;
  let iterations = 0;
  for (let row = 0; row < rows; row++) {
    if (history.getFloat32(12 * row + 8, true) !== 0) iterations = row + 1;
  }
  const last = Math.max(0, iterations - 1);
  return {
    code,
    status: getStatusName(code),
    iterations,
    residual: history.getFloat32(12 * last + 4, true),
    inlierCount: history.getFloat32(12 * last, true)
  };
}
