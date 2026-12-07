// The learned depth as a fourth scene source. MoGe-2's metric scale is learned and drifts a few
// percent per camera and frame, so per camera the toolkit's depth scale consistency fits one scale
// that brings it onto the motion-stereo depth (camera-only: no LiDAR is used) and filters that scale
// over time. The aligned depth feeds the same bird's-eye-view fusion as the other sources, and is
// scored against LiDAR, which it never sees.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  DEPTH_SCALE_PARAMETER_COUNT,
  DEPTH_SCALE_STATE_LENGTH,
  GPUDepthScaleConsistency,
  GPUPerceptionMetrics,
  getGPUDepthScaleConsistencyParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {GPUResources, StageGraph, addKernel, rasterBand, readColumn, type Column} from '../gpu/resources';
import {addBirdsEyeMap, type MapColumns, type MapPlacement} from '../perception/birds-eye-map';
import {WORK_PIXELS, getCameraTableWGSL, type RigCamera} from '../perception/rig';
import {getCameraDepthWGSL, type CameraDepthSettings} from '../perception/camera-depth';

export type LearnedSourceInputs = {
  rig: readonly Pick<RigCamera, 'index' | 'name' | 'width' | 'height'>[];
  /** Learned metric depth and its validity. */
  learnedDepth: Column<'float32'>;
  learnedValidity: Column<'uint32'>;
  /** Per-camera pose and intrinsics of this frame (the pipeline's camera table). */
  cameraTable: Column<'float32'>;
  /** Motion-stereo depth: the metric anchor unless `anchor` names another. */
  cameraDepth: Column<'float32'>;
  cameraDepthValidity: Column<'uint32'>;
  /** Another metric anchor in place of motion stereo, such as the LiDAR returns of a fit half. */
  anchor?: {depth: Column<'float32'>; validity: Column<'uint32'>};
  /** LiDAR validity to score against, when part of the LiDAR is the anchor. Defaults to all. */
  scoreValidity?: Column<'uint32'>;
  /**
   * For the photometric field: the motion-stereo views the camera-depth stage packed this frame
   * (current frame, then earlier ones), their poses, the camera table and the settings that laid
   * them out.
   */
  photometric?: {
    cameraTable: Column<'float32'>;
    sweepImages: Column<'float32'>;
    sweepExtrinsics: Column<'float32'>;
    settings: CameraDepthSettings;
  };
  /** LiDAR depth, used only to score. */
  lidarDepth: Column<'float32'>;
  lidarValidity: Column<'uint32'>;
  placement: MapPlacement;
};

/**
 * The local scale field: MoGe-2's error is mostly a smooth distortion of each image's depth, not
 * just one scale, so after the per-camera scale a correction is fitted on a coarse grid of image
 * cells, each from the motion-stereo depth inside it. Every camera's stereo shares the metric ego
 * poses, so correcting each camera onto it makes neighbouring cameras agree where they overlap.
 */
export type ScaleFieldSettings = {
  /** Cell side in working pixels. */
  cellSize: number;
  /** Anchor pixels a cell needs to vote. */
  minimumAnchors: number;
  /** Anchors whose ratio to the scaled model depth is beyond this factor are ignored. */
  maximumRatio: number;
  /** Gaussian radius, in cells, of the smoothing that also fills cells without anchors. */
  smoothingCells: number;
  /** Weight of the previous frame's field, which is stable in image space. Zero turns it off. */
  temporalWeight: number;
  /**
   * What each cell is fitted to. 'stereo': the median ratio to the motion-stereo depth inside it.
   * 'photometric': a sweep of scale factors on the model's depth over the whole cell, each warped
   * into the earlier frames through the known ego motion; the factor with the lowest summed
   * photometric error wins. It uses every pixel, so it has no stereo match selection bias.
   */
  anchor: 'stereo' | 'photometric';
  /** Scale hypotheses of the photometric sweep, spread evenly in log scale over ±maximumRatio. */
  hypotheses: number;
  /**
   * Cross-camera votes: where a camera's point lands inside another ring camera's image, the other
   * camera's depth there votes for meeting halfway. Ring cameras overlap by about ten degrees, so
   * this ties neighbours together where they would otherwise draw one object twice.
   */
  crossCamera: boolean;
  /** Histogram votes per cross-camera pixel, against one per stereo pixel. */
  crossWeight: number;
};

export const DEFAULT_SCALE_FIELD: ScaleFieldSettings = {
  cellSize: 16,
  minimumAnchors: 8,
  maximumRatio: 1.4,
  smoothingCells: 1.5,
  temporalWeight: 0.6,
  anchor: 'stereo',
  hypotheses: 17,
  crossCamera: true,
  crossWeight: 2
};

export type LearnedCameraSummary = {
  camera: string;
  /** Filtered factor applied to the model's depth, or NaN before the first supported fit. */
  scale: number;
  fresh: boolean;
  inlierCount: number;
  /** Against LiDAR: the model's own scale, then after alignment to motion stereo. */
  raw: {absoluteRelative: number; deltaBelow125: number; validCount: number; valid: boolean};
  aligned: {absoluteRelative: number; deltaBelow125: number; validCount: number; valid: boolean};
};

export class LearnedSourceStage {
  readonly depth: Column<'float32'>;
  readonly validity: Column<'uint32'>;
  readonly map: MapColumns;

  private readonly resources: GPUResources;
  private readonly rig: LearnedSourceInputs['rig'];
  private readonly id: string;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly evaluation: CompiledGPUCommandGraph<undefined>;
  private readonly state: Column<'float32'>;
  private readonly scale: Column<'float32'>;
  private readonly inlierCount: Column<'uint32'>;
  private readonly complete: Column<'uint32'>;
  private readonly metrics: Column<'float32x4'>;
  private readonly metricCount: Column<'uint32'>;
  private readonly metricValidity: Column<'uint32'>;

  constructor(
    device: Device,
    inputs: LearnedSourceInputs,
    field: ScaleFieldSettings | null = DEFAULT_SCALE_FIELD,
    id = 'learned'
  ) {
    this.resources = new GPUResources(device);
    this.rig = inputs.rig;
    this.id = id;
    // Column ids, kernel ids and the map's id carry the source id, so two learned sources coexist.
    const anchorDepth = inputs.anchor?.depth ?? inputs.cameraDepth;
    const anchorValidity = inputs.anchor?.validity ?? inputs.cameraDepthValidity;
    inputs = {...inputs, cameraDepth: anchorDepth, cameraDepthValidity: anchorValidity};
    try {
      const column = this.resources.column.bind(this.resources);
      const cameraCount = inputs.rig.length;
      const allPixels = cameraCount * WORK_PIXELS;
      this.depth = column(`${id}-aligned-depth`, 'float32', allPixels);
      this.validity = column(`${id}-aligned-validity`, 'uint32', allPixels);
      // One scale per camera first; the local field, when on, refines it into this.depth.
      const globalDepth = field ? column(`${id}-global-depth`, 'float32', allPixels) : this.depth;
      const globalValidity = field ? column(`${id}-global-validity`, 'uint32', allPixels) : this.validity;
      this.state = column(`${id}-scale-state`, 'float32', cameraCount * DEPTH_SCALE_STATE_LENGTH);
      this.scale = column(`${id}-scale`, 'float32', cameraCount);
      this.inlierCount = column(`${id}-inlier-count`, 'uint32', cameraCount);
      this.complete = column(`${id}-scale-complete`, 'uint32', cameraCount);
      this.metrics = column(`${id}-metrics`, 'float32x4', 2 * cameraCount);
      this.metricCount = column(`${id}-metric-count`, 'uint32', 2 * cameraCount);
      this.metricValidity = column(`${id}-metric-validity`, 'uint32', 2 * cameraCount);
      // Motion stereo is noisier than LiDAR: a wider inlier band and a larger measurement variance.
      const parameters = column(
        `${id}-scale-parameters`,
        'float32',
        DEPTH_SCALE_PARAMETER_COUNT,
        getGPUDepthScaleConsistencyParameterValues({
          minimumInlierCount: 64,
          inlierLogThreshold: Math.log(1.15),
          measurementNoise: 0.02
        })
      );
      const status = (name: string) => column(`${id}-scale-${name}`, 'uint32', cameraCount);
      const [variance, scaleValidity] = [
        column(`${id}-scale-variance`, 'float32', cameraCount),
        status('validity')
      ];
      const [invalidCount, inputIncomplete, approximation] = ['invalid', 'incomplete', 'approximation'].map(status);

      const graph = new StageGraph(device, {id: `${id}-source`});
      for (const camera of inputs.rig) {
        const first = camera.index * WORK_PIXELS;
        const band = (name: string, values: Column<'float32'>, validity: Column<'uint32'>) =>
          rasterBand(`${id}-${camera.name}-${name}`, graph.view(values, WORK_PIXELS, first), graph.view(validity, WORK_PIXELS, first));
        const word = <Kind extends 'float32' | 'uint32'>(values: Column<Kind>) => graph.view(values, 1, camera.index);
        graph.add(
          new GPUDepthScaleConsistency({
            id: `${id}-${camera.name}-scale`,
            grid: {width: camera.width, height: camera.height},
            depth: band('model-depth', inputs.learnedDepth, inputs.learnedValidity),
            reference: {layout: 'raster', depth: band('stereo-depth', inputs.cameraDepth, inputs.cameraDepthValidity)},
            parameters: graph.view(parameters),
            state: graph.view(this.state, DEPTH_SCALE_STATE_LENGTH, camera.index * DEPTH_SCALE_STATE_LENGTH),
            output: {
              depth: {
                ...band('aligned-depth', globalDepth, globalValidity),
                validity: graph.view(globalValidity, WORK_PIXELS, first)
              },
              scale: word(this.scale),
              variance: word(variance),
              validity: word(scaleValidity),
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
      // Until the anchor has supported a scale (just after a seek, motion stereo needs two earlier
      // frames), fall back on the model's own metric scale rather than showing nothing.
      addKernel(graph, {
        id: `${id}-scale-fallback`,
        invocationCount: allPixels,
        bindings: [
          ['model', inputs.learnedDepth],
          ['modelValid', inputs.learnedValidity],
          ['aligned', globalDepth, 'write'],
          ['alignedValid', globalValidity, 'write']
        ],
        body: /* wgsl */ `
          if (alignedValid[index] == 0u && modelValid[index] != 0u) {
            aligned[index] = model[index];
            alignedValid[index] = 1u;
          }
        `
      });
      if (field) {
        this.fieldState = this.addScaleField(graph, inputs, field, globalDepth, globalValidity, id);
      }
      this.map = addBirdsEyeMap(graph, this.resources, {
        source: id,
        rig: inputs.rig,
        placement: inputs.placement,
        depth: this.depth,
        depthValidity: this.validity
      });
      this.graph = this.resources.compile(graph);

      const evaluation = new StageGraph(device, {id: `${id}-evaluate`});
      for (const camera of inputs.rig) {
        const first = camera.index * WORK_PIXELS;
        const band = (name: string, values: Column<'float32'>, validity: Column<'uint32'>) =>
          rasterBand(`${id}-${camera.name}-${name}`, evaluation.view(values, WORK_PIXELS, first), evaluation.view(validity, WORK_PIXELS, first));
        const predictions = [
          band('scored-raw', inputs.learnedDepth, inputs.learnedValidity),
          band('scored-aligned', this.depth, this.validity)
        ];
        for (const [order, prediction] of predictions.entries()) {
          const row = 2 * camera.index + order;
          evaluation.add(
            new GPUPerceptionMetrics({
              id: `${id}-metrics-${camera.name}-${order}`,
              metric: 'depth',
              alignment: 'none',
              prediction,
              reference: band(`lidar-${order}`, inputs.lidarDepth, inputs.scoreValidity ?? inputs.lidarValidity),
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

  run(): void {
    this.resources.submit(this.graph, `${this.id}-source`);
  }

  reset(): void {
    this.state.buffer.write(new Float32Array(this.state.length));
    this.fieldState?.buffer.write(new Float32Array(this.fieldState.length * 2));
  }

  /** Persistent smoothed field per cell: log scale and its weight. */
  private fieldState?: Column<'float32x2'>;

  private addScaleField(
    graph: StageGraph,
    inputs: LearnedSourceInputs,
    field: ScaleFieldSettings,
    globalDepth: Column<'float32'>,
    globalValidity: Column<'uint32'>,
    id: string
  ): Column<'float32x2'> {
    const column = this.resources.column.bind(this.resources);
    const cameraCount = inputs.rig.length;
    const {cellSize} = field;
    // Cells cover the long side by the short side; portrait cameras swap them in the kernels.
    const longCells = Math.ceil(256 / cellSize);
    const shortCells = Math.ceil(192 / cellSize);
    const cellsPerCamera = longCells * shortCells;
    const cellCount = cameraCount * cellsPerCamera;
    const measured = column(`${id}-field-measured`, 'float32x2', cellCount);
    const state = column(`${id}-field-state`, 'float32x2', cellCount);
    const widths = `array<u32, ${cameraCount}>(${inputs.rig.map(camera => `${camera.width}u`).join(', ')})`;
    const heights = `array<u32, ${cameraCount}>(${inputs.rig.map(camera => `${camera.height}u`).join(', ')})`;
    const declarations = /* wgsl */ `
      const WIDTHS = ${widths};
      const HEIGHTS = ${heights};
      const CELL = ${cellSize}u;
      const CELLS_PER_CAMERA = ${cellsPerCamera}u;
      const BINS = 64u;
      const LOG_RANGE = ${Math.log(field.maximumRatio)};
      fn cellColumns(camera: u32) -> u32 { return (WIDTHS[camera] + CELL - 1u) / CELL; }
      fn cellRows(camera: u32) -> u32 { return (HEIGHTS[camera] + CELL - 1u) / CELL; }
    `;
    if (field.anchor === 'photometric') {
      if (!inputs.photometric) throw new Error('The photometric scale field needs the motion-stereo views');
      this.addPhotometricMeasure(graph, inputs, field, declarations, cellCount, globalDepth, globalValidity, measured, id);
    } else {
    // 0. Cross-camera votes per pixel: half the log disagreement with whichever other camera sees
    //    the same point, a large sentinel where none does or the two plainly see different surfaces.
    const cross = column(`${id}-field-cross`, 'float32', cameraCount * WORK_PIXELS);
    addKernel(graph, {
      id: `${id}-field-cross`,
      invocationCount: cameraCount * WORK_PIXELS,
      bindings: [
        ['cameraTable', inputs.cameraTable],
        ['model', globalDepth],
        ['modelValid', globalValidity],
        ['cross', cross, 'write']
      ],
      declarations: getCameraTableWGSL(cameraCount),
      body: /* wgsl */ `
        // A vote far outside the histogram's range marks a pixel without one.
        var vote = 1e9;
        let camera = index / WORK_PIXELS;
        if (${field.crossCamera} && modelValid[index] != 0u && model[index] > 0.0) {
          let view = loadRigCamera(camera);
          let local = index % WORK_PIXELS;
          let pixel = vec2f(f32(local % view.size.x), f32(local / view.size.x));
          let point = vec3f((pixel - view.principal) / view.focal, 1.0) * model[index];
          // Camera to ego: the table holds ego to camera, so apply the inverse rotation.
          let ego = transpose(view.rotation) * (point - view.translation);
          var total = 0.0;
          var count = 0.0;
          for (var other = 0u; other < CAMERA_COUNT; other++) {
            if (other == camera) { continue; }
            let projection = projectToRigCamera(loadRigCamera(other), other, ego);
            if (projection.pixel < 0) { continue; }
            let at = u32(projection.pixel);
            if (modelValid[at] == 0u || !(model[at] > 0.0)) { continue; }
            let disagreement = log(projection.depth / model[at]);
            if (abs(disagreement) < log(1.5)) {
              total += -0.5 * disagreement;
              count += 1.0;
            }
          }
          if (count > 0.0) { vote = total / count; }
        }
        cross[index] = vote;
      `
    });
    // 1. Median log ratio of anchor to scaled model depth per cell, from a 64-bin histogram, with
    //    the cross-camera votes added in.
    addKernel(graph, {
      id: `${id}-field-measure`,
      invocationCount: cellCount,
      bindings: [
        ['model', globalDepth],
        ['modelValid', globalValidity],
        ['anchor', inputs.cameraDepth],
        ['anchorValid', inputs.cameraDepthValidity],
        ['cross', cross],
        ['measured', measured, 'write']
      ],
      declarations,
      body: /* wgsl */ `
        let camera = index / CELLS_PER_CAMERA;
        let cell = index % CELLS_PER_CAMERA;
        let columns = cellColumns(camera);
        var result = vec2f(0.0);
        if (cell < columns * cellRows(camera)) {
          let origin = vec2u(cell % columns, cell / columns) * CELL;
          var histogram: array<u32, BINS>;
          var count = 0u;
          for (var dy = 0u; dy < CELL; dy++) {
            for (var dx = 0u; dx < CELL; dx++) {
              let pixel = origin + vec2u(dx, dy);
              if (pixel.x >= WIDTHS[camera] || pixel.y >= HEIGHTS[camera]) { continue; }
              let at = camera * ${WORK_PIXELS}u + pixel.y * WIDTHS[camera] + pixel.x;
              if (modelValid[at] == 0u || !(model[at] > 0.0)) { continue; }
              let crossVote = cross[at];
              if (abs(crossVote) < LOG_RANGE) {
                let bin = min(u32((crossVote + LOG_RANGE) / (2.0 * LOG_RANGE) * f32(BINS)), BINS - 1u);
                histogram[bin] += ${field.crossWeight}u;
                count += ${field.crossWeight}u;
              }
              if (anchorValid[at] == 0u) { continue; }
              let value = log(anchor[at] / model[at]);
              if (abs(value) >= LOG_RANGE) { continue; }
              let bin = min(u32((value + LOG_RANGE) / (2.0 * LOG_RANGE) * f32(BINS)), BINS - 1u);
              histogram[bin]++;
              count++;
            }
          }
          if (count >= ${field.minimumAnchors}u) {
            var seen = 0u;
            var bin = 0u;
            loop {
              seen += histogram[bin];
              if (2u * seen >= count || bin + 1u >= BINS) { break; }
              bin++;
            }
            result = vec2f((f32(bin) + 0.5) / f32(BINS) * 2.0 * LOG_RANGE - LOG_RANGE, f32(count));
          }
        }
        measured[2u * index] = result.x;
        measured[2u * index + 1u] = result.y;
      `
    });
    }
    // 2. Gaussian smoothing over cells, weighted by anchor count, blended with the previous field.
    const reach = Math.ceil(2 * field.smoothingCells);
    addKernel(graph, {
      id: `${id}-field-smooth`,
      invocationCount: cellCount,
      bindings: [
        ['measured', measured],
        ['state', state, 'write']
      ],
      declarations,
      body: /* wgsl */ `
        let camera = index / CELLS_PER_CAMERA;
        let cell = index % CELLS_PER_CAMERA;
        let columns = i32(cellColumns(camera));
        let rows = i32(cellRows(camera));
        let at = vec2i(i32(cell) % columns, i32(cell) / columns);
        var total = 0.0;
        var weight = 0.0;
        if (i32(cell) < columns * rows) {
          for (var dy = -${reach}; dy <= ${reach}; dy++) {
            for (var dx = -${reach}; dx <= ${reach}; dx++) {
              let other = at + vec2i(dx, dy);
              if (any(other < vec2i(0)) || other.x >= columns || other.y >= rows) { continue; }
              let row = camera * CELLS_PER_CAMERA + u32(other.y * columns + other.x);
              let count = measured[2u * row + 1u];
              if (count <= 0.0) { continue; }
              let w = sqrt(count) * exp(-f32(dx * dx + dy * dy) / ${2 * field.smoothingCells ** 2});
              total += w * measured[2u * row];
              weight += w;
            }
          }
        }
        var value = select(0.0, total / weight, weight > 0.0);
        // Confidence saturates, so an empty neighbourhood fades towards the previous field.
        var confidence = min(weight / 20.0, 1.0);
        let previous = vec2f(state[2u * index], state[2u * index + 1u]);
        if (previous.y > 0.0) {
          let keep = ${field.temporalWeight} * previous.y / (previous.y + confidence + 1e-6);
          value = mix(value, previous.x, select(keep, 1.0, confidence == 0.0));
          confidence = max(confidence, previous.y * ${field.temporalWeight});
        }
        state[2u * index] = value;
        state[2u * index + 1u] = confidence;
      `
    });
    // 3. Each pixel takes the bilinear field at its position: zero log scale where nothing voted.
    addKernel(graph, {
      id: `${id}-field-apply`,
      invocationCount: cameraCount * WORK_PIXELS,
      bindings: [
        ['model', globalDepth],
        ['modelValid', globalValidity],
        ['state', state],
        ['depth', this.depth, 'write'],
        ['validity', this.validity, 'write']
      ],
      declarations,
      body: /* wgsl */ `
        let camera = index / ${WORK_PIXELS}u;
        let local = index % ${WORK_PIXELS}u;
        let width = WIDTHS[camera];
        let columns = i32(cellColumns(camera));
        let rows = i32(cellRows(camera));
        let position = vec2f(f32(local % width), f32(local / width)) / f32(CELL) - 0.5 + 1.0 / (2.0 * f32(CELL));
        let base = vec2i(floor(position));
        let fraction = position - floor(position);
        var logScale = 0.0;
        for (var corner = 0u; corner < 4u; corner++) {
          let offset = vec2i(i32(corner & 1u), i32(corner >> 1u));
          let at = clamp(base + offset, vec2i(0), vec2i(columns - 1, rows - 1));
          let row = camera * CELLS_PER_CAMERA + u32(at.y * columns + at.x);
          let w = select(1.0 - fraction.x, fraction.x, offset.x == 1) * select(1.0 - fraction.y, fraction.y, offset.y == 1);
          logScale += w * state[2u * row];
        }
        let valid = modelValid[index] != 0u;
        depth[index] = select(0.0, model[index] * exp(logScale), valid);
        validity[index] = u32(valid);
      `
    });
    return state;
  }

  /**
   * Per cell and scale hypothesis, the summed photometric cost of the cell's pixels at the model's
   * depth times that scale; then per cell the best hypothesis, refined by a parabola. A cell votes
   * with a weight from how sharply its cost curve bends, so flat, untextured cells barely count.
   */
  private addPhotometricMeasure(
    graph: StageGraph,
    inputs: LearnedSourceInputs,
    field: ScaleFieldSettings,
    declarations: string,
    cellCount: number,
    globalDepth: Column<'float32'>,
    globalValidity: Column<'uint32'>,
    measured: Column<'float32x2'>,
    id: string
  ): void {
    const photometric = inputs.photometric!;
    const costs = this.resources.column.bind(this.resources)(`${id}-field-costs`, 'float32x2', cellCount * field.hypotheses);
    // The stereo helpers declare the camera table and the photometric cost; nothing clashes.
    const stereo = getCameraDepthWGSL(photometric.settings, inputs.rig.length);
    const hypothesisWGSL = /* wgsl */ `
      ${declarations}
      const HYPOTHESES = ${field.hypotheses}u;
      fn hypothesisLogScale(hypothesis: u32) -> f32 {
        return (f32(hypothesis) / f32(HYPOTHESES - 1u) * 2.0 - 1.0) * LOG_RANGE;
      }
    `;
    addKernel(graph, {
      id: `${id}-field-photometric-costs`,
      invocationCount: cellCount * field.hypotheses,
      bindings: [
        ['cameraTable', photometric.cameraTable],
        ['sweepImages', photometric.sweepImages],
        ['sweepExtrinsics', photometric.sweepExtrinsics],
        ['model', globalDepth],
        ['modelValid', globalValidity],
        ['costs', costs, 'write']
      ],
      declarations: stereo + hypothesisWGSL,
      body: /* wgsl */ `
        let hypothesis = index % HYPOTHESES;
        let cellIndex = index / HYPOTHESES;
        let camera = cellIndex / CELLS_PER_CAMERA;
        let cell = cellIndex % CELLS_PER_CAMERA;
        let rig = loadRigCamera(camera);
        let columns = cellColumns(camera);
        let factor = exp(hypothesisLogScale(hypothesis));
        var total = 0.0;
        var count = 0.0;
        if (cell < columns * cellRows(camera)) {
          let origin = vec2u(cell % columns, cell / columns) * CELL;
          // Every other pixel: neighbouring 3 x 3 windows overlap, so this loses little.
          for (var dy = 0u; dy < CELL; dy += 2u) {
            for (var dx = 0u; dx < CELL; dx += 2u) {
              let pixel = origin + vec2u(dx, dy);
              if (pixel.x >= WIDTHS[camera] || pixel.y >= HEIGHTS[camera]) { continue; }
              let at = camera * WORK_PIXELS + pixel.y * WIDTHS[camera] + pixel.x;
              if (modelValid[at] == 0u || !(model[at] > 0.0)) { continue; }
              let score = getSoftScore(camera, rig, vec2i(pixel), model[at] * factor, FRONTO);
              if (score >= UNMATCHED) { continue; }
              // A cap keeps occlusions and moving objects from dominating a cell.
              total += min(score, 0.08);
              count += 1.0;
            }
          }
        }
        costs[2u * index] = select(0.0, total / count, count > 0.0);
        costs[2u * index + 1u] = count;
      `
    });
    addKernel(graph, {
      id: `${id}-field-photometric-pick`,
      invocationCount: cellCount,
      bindings: [
        ['costs', costs],
        ['measured', measured, 'write']
      ],
      declarations: hypothesisWGSL,
      body: /* wgsl */ `
        var best = 0u;
        var lowest = 1e9;
        var highest = 0.0;
        var usable = true;
        for (var hypothesis = 0u; hypothesis < HYPOTHESES; hypothesis++) {
          let row = index * HYPOTHESES + hypothesis;
          // Every hypothesis must see enough of the cell for their costs to compare.
          if (costs[2u * row + 1u] < ${field.minimumAnchors}.0) { usable = false; }
          let cost = costs[2u * row];
          if (cost < lowest) { lowest = cost; best = hypothesis; }
          highest = max(highest, cost);
        }
        var result = vec2f(0.0);
        // A minimum at either end means the right scale lies outside the sweep: no vote.
        if (usable && best > 0u && best + 1u < HYPOTHESES) {
          let previous = costs[2u * (index * HYPOTHESES + best - 1u)];
          let next = costs[2u * (index * HYPOTHESES + best + 1u)];
          let curvature = previous - 2.0 * lowest + next;
          if (curvature > 0.0) {
            let offset = clamp(0.5 * (previous - next) / curvature, -0.5, 0.5);
            let step = 2.0 * LOG_RANGE / f32(HYPOTHESES - 1u);
            // Contrast between the worst and best scale: how strongly the cell constrains it.
            let contrast = (highest - lowest) / max(lowest, 1e-3);
            result = vec2f(hypothesisLogScale(best) + offset * step, 40.0 * min(contrast, 2.0));
          }
        }
        measured[2u * index] = result.x;
        measured[2u * index + 1u] = result.y;
      `
    });
  }

  async readSummary(): Promise<LearnedCameraSummary[]> {
    this.resources.submit(this.evaluation, `${this.id}-evaluate`);
    const [scale, inliers, complete, metrics, metricCount, metricValidity] = await Promise.all(
      [this.scale, this.inlierCount, this.complete, this.metrics, this.metricCount, this.metricValidity].map(readColumn)
    );
    const score = (row: number) => ({
      absoluteRelative: metrics.getFloat32(16 * row, true),
      deltaBelow125: metrics.getFloat32(16 * row + 8, true),
      validCount: metricCount.getUint32(4 * row, true),
      valid: metricValidity.getUint32(4 * row, true) !== 0
    });
    return this.rig.map(camera => ({
      camera: camera.name,
      scale: scale.getFloat32(4 * camera.index, true),
      fresh: complete.getUint32(4 * camera.index, true) === 1,
      inlierCount: inliers.getUint32(4 * camera.index, true),
      raw: score(2 * camera.index),
      aligned: score(2 * camera.index + 1)
    }));
  }

  destroy(): void {
    this.resources.destroy();
  }
}
