import {GPUResources, StageGraph, addKernel, type Column} from '../../gpu/resources';
import {WORK_PIXELS, type RigCamera} from '../../perception/rig';
import type {DepthRaster} from '../../stages/depth-carry';
import {POSITIVE_DEPTH_WGSL} from './sparse-prompt';

type CameraGrid = Pick<RigCamera, 'index' | 'width' | 'height'>;

const CELL_SIZE = 4;
const MAX_DISTANCE_CELLS = 6;

/** A compact support map from the current sparse prompt, before any completion. */
export class PromptSurfaceSupport {
  private readonly rig: readonly CameraGrid[];
  private readonly cells: Column<'uint32'>;
  private readonly nearestInRow: Column<'uint32'>;
  private readonly distance: Column<'float32'>;
  private readonly top: Column<'uint32'>;
  private readonly cellsPerCamera = WORK_PIXELS / CELL_SIZE ** 2;
  private readonly stripStride: number;

  constructor(resources: GPUResources, id: string, rig: readonly CameraGrid[]) {
    this.rig = rig;
    const count = rig.length * this.cellsPerCamera;
    this.stripStride = Math.max(...rig.map(camera => camera.width)) / CELL_SIZE;
    this.cells = resources.column(`${id}-support-cells`, 'uint32', count);
    this.nearestInRow = resources.column(`${id}-support-row-nearest`, 'uint32', count);
    this.distance = resources.column(`${id}-support-distance`, 'float32', count);
    this.top = resources.column(`${id}-support-top`, 'uint32', rig.length * this.stripStride);
  }

  addEvidence(graph: StageGraph, id: string, prompt: DepthRaster): void {
    const geometry = /* wgsl */ `
      const CELL = ${CELL_SIZE}u;
      const CELLS = ${this.cellsPerCamera}u;
      const WIDTHS = array<u32, ${this.rig.length}>(${this.rig.map(camera => `${camera.width}u`).join(', ')});
      const WORK_PIXELS = ${WORK_PIXELS}u;
      const NO_SAMPLE = 0xffffffffu;
      const MAX_DISTANCE = ${MAX_DISTANCE_CELLS}i;
    `;
    addKernel(graph, {
      id: `${id}-prompt-support-cells`,
      invocationCount: this.cells.length,
      bindings: [['raw', prompt.depth], ['mask', prompt.validity], ['cells', this.cells, 'write']],
      declarations: geometry + POSITIVE_DEPTH_WGSL,
      body: /* wgsl */ `
        let camera = index / CELLS;
        let width = WIDTHS[camera];
        let local = index % CELLS;
        let x0 = (local % (width / CELL)) * CELL;
        let y0 = (local / (width / CELL)) * CELL;
        var top = NO_SAMPLE;
        for (var dy = 0u; dy < CELL && top == NO_SAMPLE; dy++) {
          for (var dx = 0u; dx < CELL; dx++) {
            let pixel = camera * WORK_PIXELS + (y0 + dy) * width + x0 + dx;
            if (mask[pixel] != 0u && positiveDepth(raw[pixel])) {
              top = y0 + dy;
              break;
            }
          }
        }
        cells[index] = top;
      `
    });
    addKernel(graph, {
      id: `${id}-prompt-support-row`,
      invocationCount: this.cells.length,
      bindings: [['cells', this.cells], ['nearest', this.nearestInRow, 'write']],
      declarations: geometry,
      body: /* wgsl */ `
        let columns = WIDTHS[index / CELLS] / CELL;
        let x = i32((index % CELLS) % columns);
        let row = index - u32(x);
        var distance = NO_SAMPLE;
        for (var dx = 0i; dx <= MAX_DISTANCE; dx++) {
          if ((x >= dx && cells[row + u32(x - dx)] != NO_SAMPLE) ||
              (x + dx < i32(columns) && cells[row + u32(x + dx)] != NO_SAMPLE)) {
            distance = u32(dx);
            break;
          }
        }
        nearest[index] = distance;
      `
    });
    addKernel(graph, {
      id: `${id}-prompt-support-distance`,
      invocationCount: this.cells.length,
      bindings: [['nearest', this.nearestInRow], ['distance', this.distance, 'write']],
      declarations: geometry,
      body: /* wgsl */ `
        let camera = index / CELLS;
        let columns = WIDTHS[camera] / CELL;
        let local = index % CELLS;
        let y = i32(local / columns);
        let rows = i32(CELLS / columns);
        var squared = 2u * u32(MAX_DISTANCE * MAX_DISTANCE) + 1u;
        for (var dy = max(-MAX_DISTANCE, -y); dy <= min(MAX_DISTANCE, rows - 1 - y); dy++) {
          let dx = nearest[u32(i32(index) + dy * i32(columns))];
          if (dx != NO_SAMPLE) { squared = min(squared, dx * dx + u32(dy * dy)); }
        }
        // Distance between cell centers is an approximation to pixel-to-return distance.
        distance[index] = f32(CELL) * sqrt(f32(squared));
      `
    });
    addKernel(graph, {
      id: `${id}-prompt-support-envelope`,
      invocationCount: this.top.length,
      bindings: [['cells', this.cells], ['envelope', this.top, 'write']],
      declarations: geometry + `const STRIPS = ${this.stripStride}u;`,
      body: /* wgsl */ `
        let camera = index / STRIPS;
        let x = index % STRIPS;
        let columns = WIDTHS[camera] / CELL;
        if (x >= columns) { return; }
        var top = NO_SAMPLE;
        // Widen by two strips so gaps between returns do not carve vertical slits. Penalize
        // lateral distance so a single higher return does not set the whole neighbourhood.
        for (var dx = max(-2i, -i32(x)); dx <= min(2i, i32(columns - 1u - x)); dx++) {
          let start = camera * CELLS + u32(i32(x) + dx);
          for (var row = 0u; row < CELLS / columns; row++) {
            let candidate = cells[start + row * columns];
            if (candidate != NO_SAMPLE) {
              top = min(top, candidate + 2u * u32(abs(dx)));
              break;
            }
          }
        }
        envelope[index] = top;
      `
    });
  }

  get bindings() {
    return [['supportDistance', this.distance], ['supportTop', this.top]] as const;
  }

  get declarations(): string {
    return /* wgsl */ `
      const CELL = ${CELL_SIZE}u;
      const CELLS = ${this.cellsPerCamera}u;
      const STRIPS = ${this.stripStride}u;
      const WIDTHS = array<u32, ${this.rig.length}>(${this.rig.map(camera => `${camera.width}u`).join(', ')});

      fn supported(camera: u32, local: u32, depth: f32) -> bool {
        let width = WIDTHS[camera];
        let x = (local % width) / CELL;
        let y = local / width;
        let cell = camera * CELLS + (y / CELL) * (width / CELL) + x;
        let top = supportTop[camera * STRIPS + x];
        // A larger pixel neighbourhood covers the same physical extent on a nearer surface.
        // Allow a little angular slack for sampling gaps and the 4 px support grid.
        let radius = clamp(6.0 + 150.0 / depth, 8.0, 22.0);
        let margin = clamp(4.0 + 65.0 / depth, 5.0, 12.0);
        return f32(y) + margin >= f32(top) && supportDistance[cell] <= radius;
      }
    `;
  }
}

const LOG_BIN_WIDTH = 0.02;
const LOG_RADIUS = 16;
const OUTLIERS = 2 * LOG_RADIUS + 1;
const HISTOGRAM_STRIDE = OUTLIERS + 1;

/** Robustly trims the scale of warped, already-metric depth against current prompt overlap. */
export class PromptCarryScale {
  private readonly histogram: Column<'uint32'>;
  readonly scale: Column<'float32'>;

  constructor(resources: GPUResources, id: string, cameraCount: number) {
    this.histogram = resources.column(`${id}-carry-histogram`, 'uint32', cameraCount * HISTOGRAM_STRIDE);
    this.scale = resources.column(`${id}-carry-scale`, 'float32', cameraCount);
  }

  add(graph: StageGraph, id: string, prompt: DepthRaster, warped: DepthRaster, membersWGSL: string): void {
    const declarations = membersWGSL + /* wgsl */ `
      const WORK_PIXELS = ${WORK_PIXELS}u;
      const STRIDE = ${HISTOGRAM_STRIDE}u;
      const OUTLIERS = ${OUTLIERS}u;
      const RADIUS = ${LOG_RADIUS}i;
      const BIN_WIDTH = ${LOG_BIN_WIDTH};
    `;
    addKernel(graph, {
      id: `${id}-clear-carry-histogram`,
      invocationCount: this.histogram.length,
      bindings: [['histogram', this.histogram, 'write']],
      body: 'histogram[index] = 0u;'
    });
    addKernel(graph, {
      id: `${id}-bin-carry-ratios`,
      invocationCount: warped.depth.length,
      bindings: [
        ['prompt', prompt.depth], ['promptValidity', prompt.validity],
        ['depth', warped.depth], ['validity', warped.validity], ['histogram', this.histogram, 'atomic']
      ],
      declarations: declarations + POSITIVE_DEPTH_WGSL,
      body: /* wgsl */ `
        let camera = index / WORK_PIXELS;
        if (MEMBERS[camera] || promptValidity[index] == 0u || validity[index] == 0u ||
            !positiveDepth(prompt[index])) { return; }
        let ratio = (log(prompt[index]) - log(depth[index])) / BIN_WIDTH;
        var bin = OUTLIERS;
        if (abs(ratio) <= f32(RADIUS) + 0.49) { bin = u32(i32(round(ratio)) + RADIUS); }
        atomicAdd(&histogram[camera * STRIDE + bin], 1u);
      `
    });
    addKernel(graph, {
      id: `${id}-resolve-carry-scale`,
      invocationCount: this.scale.length,
      bindings: [['histogram', this.histogram], ['scale', this.scale, 'write']],
      declarations,
      body: /* wgsl */ `
        scale[index] = 1.0;
        if (MEMBERS[index]) { return; }
        let start = index * STRIDE;
        var inliers = 0u;
        for (var i = 0u; i < OUTLIERS; i++) { inliers += histogram[start + i]; }
        // Sparse overlap and moving objects can make the fit ambiguous. Retain the original
        // metric scale unless there are enough returns and a majority fall within the log range.
        if (inliers < 64u || inliers <= histogram[start + OUTLIERS]) { return; }
        var sum = 0u;
        for (var i = 0u; i < OUTLIERS; i++) {
          sum += histogram[start + i];
          if (2u * sum > inliers) {
            scale[index] = clamp(exp(f32(i32(i) - RADIUS) * BIN_WIDTH), 0.90, 1.10);
            break;
          }
        }
      `
    });
  }
}
