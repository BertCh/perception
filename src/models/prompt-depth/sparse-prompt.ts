import {createTransientView, type GraphDataView} from '@luma.gl/graph/gpu-core';
import type {StageGraph} from '../../gpu/resources';
import type {PromptDepthModel} from './model';

const CELL_SIZE = 4;

export const POSITIVE_DEPTH_WGSL = /* wgsl */ `
fn positiveDepth(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits > 0u && bits < 0x7f800000u;
}
`;

export function prepareSparsePrompt(
  model: PromptDepthModel, graph: StageGraph, id: string, width: number, height: number,
  input: {raw: GraphDataView<'float32'>; mask: GraphDataView<'uint32'>; camera: GraphDataView<'uint32'>}
) {
  const pixels = width * height;
  const columns = Math.ceil(width / CELL_SIZE);
  const rows = Math.ceil(height / CELL_SIZE);
  const cells = columns * rows;
  const clean = model.image('clean-prompt', width, height);
  const pooled = model.image('prompt-cells', columns, rows);
  const limits = createTransientView(graph, `${id}-prompt-cell-ranges`, 'float32', 2 * cells);
  const range = createTransientView(graph, `${id}-prompt-range`, 'float32', 2);
  model.kernel('pool-valid-prompt', cells, input, {clean: clean.values, pooled: pooled.values, limits}, /* wgsl */ `
    let base = camera[cameraOffset] * ${pixels}u;
    let x0 = (index % ${columns}u) * ${CELL_SIZE}u;
    let y0 = (index / ${columns}u) * ${CELL_SIZE}u;
    var lower = bitcast<f32>(0x7f7fffffu);
    var upper = 0.0;
    var mean = 0.0;
    var count = 0u;
    for (var y = y0; y < min(y0 + ${CELL_SIZE}u, ${height}u); y++) {
      for (var x = x0; x < min(x0 + ${CELL_SIZE}u, ${width}u); x++) {
        let pixel = y * ${width}u + x;
        let value = raw[rawOffset + base + pixel];
        let present = mask[maskOffset + base + pixel] != 0u && positiveDepth(value);
        clean[cleanOffset + pixel] = select(0.0, value, present);
        if (present) {
          lower = min(lower, value);
          upper = max(upper, value);
          count++;
          mean += (value - mean) / f32(count);
        }
      }
    }
    pooled[pooledOffset + index] = mean;
    limits[limitsOffset + 2u * index] = lower;
    limits[limitsOffset + 2u * index + 1u] = upper;
  `, POSITIVE_DEPTH_WGSL);
  model.kernel('valid-prompt-range', 1, {limits}, {range}, /* wgsl */ `
    var lower = bitcast<f32>(0x7f7fffffu);
    var upper = 0.0;
    for (var cell = 0u; cell < ${cells}u; cell++) {
      lower = min(lower, limits[limitsOffset + 2u * cell]);
      upper = max(upper, limits[limitsOffset + 2u * cell + 1u]);
    }
    range[rangeOffset] = select(0.0, lower, upper > 0.0);
    range[rangeOffset + 1u] = upper;
  `);

  // Find the exact closest occupied cell in two passes. At each x, only the closest occupied
  // column in each row can win once vertical distance is included. An empty row uses a sentinel.
  const rowNearest = createTransientView(graph, `${id}-row-nearest`, 'uint32', cells);
  model.kernel('nearest-in-prompt-row', cells, {pooled: pooled.values}, {rowNearest}, /* wgsl */ `
    let x = i32(index % ${columns}u);
    let row = index / ${columns}u * ${columns}u;
    var distance = ${columns}i;
    var nearest = ${columns}u;
    for (var column = 0u; column < ${columns}u; column++) {
      let dx = abs(i32(column) - x);
      if (dx < distance && pooled[pooledOffset + row + column] > 0.0) {
        distance = dx;
        nearest = column;
      }
    }
    rowNearest[rowNearestOffset + index] = nearest;
  `);
  const filled = model.image('filled-prompt-cells', columns, rows);
  model.kernel('fill-prompt-cells', cells, {rowNearest, pooled: pooled.values}, {filled: filled.values}, /* wgsl */ `
    let x = index % ${columns}u;
    let y = i32(index / ${columns}u);
    var distance = ${columns ** 2 + rows ** 2}i;
    var depth = 0.0;
    for (var row = 0u; row < ${rows}u; row++) {
      let start = row * ${columns}u;
      let candidate = rowNearest[rowNearestOffset + start + x];
      let dx = i32(candidate) - i32(x);
      let dy = i32(row) - y;
      let squared = dx * dx + dy * dy;
      if (candidate < ${columns}u && squared < distance) {
        distance = squared;
        depth = pooled[pooledOffset + start + candidate];
      }
    }
    filled[filledOffset + index] = depth;
  `);

  const interpolated = model.resize('interpolate-prompt-cells', filled, width, height, false);
  const prompt = model.image('normalized-prompt', width, height);
  model.kernel('normalize-prompt', pixels, {
    clean: clean.values, filled: interpolated.values, range
  }, {prompt: prompt.values}, /* wgsl */ `
    let lower = range[rangeOffset];
    let span = range[rangeOffset + 1u] - lower;
    let sampleDepth = clean[cleanOffset + index];
    // Keep measured depths exactly. The completed surface supplies only the holes, before
    // bilinear interpolation at each decoder scale can mix samples with their neighbours.
    let depth = select(filled[filledOffset + index], sampleDepth, sampleDepth > 0.0);
    var normalized = 0.0;
    if (span > 0.0) { normalized = clamp((depth - lower) / span, 0.0, 1.0); }
    prompt[promptOffset + index] = normalized;
  `);
  return {prompt, range};
}
