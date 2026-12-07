// WGSL glue for deterministic terrain and range-normalised paint accumulation, followed by
// oriented curb and zebra detection. Toolkit raster derivatives, median and thinning follow.

import {addKernel, type Column, type StageGraph} from '../gpu/resources';
import type {OnlineMapGrid} from './online-map-grid';
import {
  INTENSITY_BUCKET_COUNT, INTENSITY_RANGE_BIN, LASER_BACKGROUND_SUPPORT,
  ONLINE_MAP_LASER_COUNT, RANGE_BACKGROUND_SUPPORT
} from './online-map-lidar';

export const ONLINE_MAP_MINIMUM_RETURNS = 3;
/** Quantisation contributes at most 0.5 mm per return. */
export const ELEVATION_UNITS_PER_METRE = 1000;
export const TERRAIN_STRIDE = 3;
/** Support, bright votes and signed contrast sum for near paint, then the same for crossings. */
const CROSSING_EVIDENCE_OFFSET = 4;
/** Unsigned two-word x and y sums for the fractional positions of near bright returns. */
const PAINT_POSITION_OFFSET = 8;
const PAINT_POSITION_UNITS = 256;
export const EVIDENCE_STRIDE = 12;
/** Shards reduce contention where many asphalt returns land in the same intensity bin. */
const HISTOGRAM_SHARDS = 8;
/** Only the 0–10 m transects resolved both yellow stripes in the mirror. */
const PAINT_EVIDENCE_RANGE = 10;
/** The recorded CPU replay retained more range-normalised stripe evidence at 5 codes / 35%. */
const PAINT_MINIMUM_CONTRAST = 5;
const PAINT_MINIMUM_VOTES = 2;
const PAINT_MINIMUM_SHARE = 0.20;
const DIRECTIONS = 12;

function f(value: number): string {
  return Number.isInteger(value) ? `${value}.0` : `${value}`;
}

export type OnlineMapInputs = {
  points: Column<'float32x3'>;
  pointCount: Column<'uint32'>;
  groundMask: Column<'uint32'>;
  lidarReflectance: Column<'uint32'>;
};

export function addOnlineMapAccumulation(
  graph: StageGraph, grid: OnlineMapGrid, range: number, inputs: OnlineMapInputs,
  pose: Column<'float32'>, terrain: Column<'uint32'>,
  evidence: Column<'uint32'>, histogram: Column<'uint32'>, background: Column<'uint32'>
): void {
  const sweepInputs = [
    ['points', inputs.points], ['pointCount', inputs.pointCount], ['ground', inputs.groundMask],
    ['reflectance', inputs.lidarReflectance], ['pose', pose]
  ] as const;
  const rings = Math.ceil(range / INTENSITY_RANGE_BIN);
  const binCount = INTENSITY_BUCKET_COUNT * HISTOGRAM_SHARDS;
  const admitted = /* wgsl */ `
    if (index >= pointCount[0] || index >= u32(pose[12]) || ground[index] == 0u) { return; }
    let p = vec3f(points[3u * index], points[3u * index + 1u], points[3u * index + 2u]);
    if (any((bitcast<vec3u>(p) & vec3u(0x7f800000u)) == vec3u(0x7f800000u))) { return; }
    let rangeSquared = dot(p.xy, p.xy);
    if (rangeSquared > ${f(range * range)}) { return; }
    let ring = min(u32(sqrt(rangeSquared) / ${f(INTENSITY_RANGE_BIN)}), ${rings - 1}u);
    let sample = (reflectance[index / 2u] >> (16u * (index % 2u))) & 65535u;
    let intensity = sample & 255u;
    let laser = sample >> 8u;
  `;
  addKernel(graph, {
    id: 'clear-online-map-sweep-intensity-histogram', invocationCount: rings * binCount,
    bindings: [['histogram', histogram, 'write']], body: 'histogram[index] = 0u;'
  });
  addKernel(graph, {
    id: 'bin-online-map-ground-intensities', invocationCount: inputs.points.length,
    bindings: [...sweepInputs, ['histogram', histogram, 'atomic']],
    body: /* wgsl */ `
      ${admitted}
      let shard = index % ${HISTOGRAM_SHARDS}u;
      let bucket = intensity / 4u * ${HISTOGRAM_SHARDS}u + shard;
      atomicAdd(&histogram[ring * ${binCount}u + bucket], 1u);
      if (laser < ${ONLINE_MAP_LASER_COUNT}u) {
        let key = (laser + 1u) * ${rings}u + ring;
        atomicAdd(&histogram[key * ${binCount}u + bucket], 1u);
      }
    `
  });
  addKernel(graph, {
    id: 'estimate-online-map-intensity-background', invocationCount: background.length,
    bindings: [['histogram', histogram], ['pose', pose], ['background', background, 'write']],
    declarations: /* wgsl */ `
      fn totalInBucket(row: u32, bin: u32) -> u32 {
        var count = 0u;
        for (var shard = 0u; shard < ${HISTOGRAM_SHARDS}u; shard++) {
          count += histogram[row * ${binCount}u + bin * ${HISTOGRAM_SHARDS}u + shard];
        }
        return count;
      }
      fn support(row: u32) -> u32 {
        var total = 0u;
        for (var bucket = 0u; bucket < ${INTENSITY_BUCKET_COUNT}u; bucket++) { total += totalInBucket(row, bucket); }
        return total;
      }
      fn median(row: u32, count: u32) -> u32 {
        var cumulative = 0u;
        for (var bucket = 0u; bucket < ${INTENSITY_BUCKET_COUNT}u; bucket++) {
          cumulative += totalInBucket(row, bucket);
          if (cumulative > count / 2u) { return bucket * 4u + 2u; }
        }
        return 256u;
      }
    `,
    body: /* wgsl */ `
      if (index >= ${rings}u) {
        if (pose[13] == 0.0) { return; }
        let count = support(index);
        background[index] = 256u;
        if (count >= ${LASER_BACKGROUND_SUPPORT}u) { background[index] = median(index, count); }
        return;
      }
      var bestDistance = ${rings + 1}u;
      var ring = index;
      var count = 0u;
      for (var candidate = 0u; candidate < ${rings}u; candidate++) {
        let distance = u32(abs(i32(candidate) - i32(index)));
        if (distance >= bestDistance) { continue; }
        let total = support(candidate);
        if (total >= ${RANGE_BACKGROUND_SUPPORT}u) {
          count = total;
          ring = candidate;
          bestDistance = distance;
        }
      }
      background[index] = 256u;
      if (count >= ${RANGE_BACKGROUND_SUPPORT}u) { background[index] = median(ring, count); }
    `
  });
  addKernel(graph, {
    id: 'accumulate-online-map-sweep', invocationCount: inputs.points.length,
    bindings: [...sweepInputs, ['background', background], ['terrain', terrain, 'atomic'], ['evidence', evidence, 'atomic']],
    declarations: /* wgsl */ `
      fn recordPosition(base: u32, value: u32) {
        let previous = atomicAdd(&evidence[base], value);
        if (previous + value < previous) { atomicAdd(&evidence[base + 1u], 1u); }
      }
      fn recordEvidence(base: u32, contrast: i32, threshold: i32) {
        atomicAdd(&evidence[base], 1u);
        if (contrast >= threshold) { atomicAdd(&evidence[base + 1u], 1u); }
        let contrastLow = bitcast<u32>(contrast);
        let oldContrast = atomicAdd(&evidence[base + 2u], contrastLow);
        let contrastHigh = select(0u, 0xffffffffu, contrast < 0);
        let carry = u32(oldContrast + contrastLow < oldContrast);
        if (contrastHigh + carry != 0u) { atomicAdd(&evidence[base + 3u], contrastHigh + carry); }
      }
    `,
    body: /* wgsl */ `
      ${admitted}
      let x = dot(vec3f(pose[0], pose[1], pose[2]), p) + pose[3];
      let y = dot(vec3f(pose[4], pose[5], pose[6]), p) + pose[7];
      let z = dot(vec3f(pose[8], pose[9], pose[10]), p) + pose[11];
      let xy = (vec2f(x, y) - vec2f(${f(grid.origin[0])}, ${f(grid.origin[1])})) / ${f(grid.cellSize)};
      if (any(xy < vec2f(0.0)) || any(xy >= vec2f(${f(grid.width)}, ${f(grid.height)})) || abs(z) > 100000.0) { return; }
      let bin = vec2u(xy);
      let cell = bin.y * ${grid.width}u + bin.x;
      let groundBase = cell * ${TERRAIN_STRIDE}u;
      let zFixed = i32(sign(z) * floor(abs(z) * ${f(ELEVATION_UNITS_PER_METRE)} + 0.5));
      let low = bitcast<u32>(zFixed);
      let oldHeight = atomicAdd(&terrain[groundBase + 1u], low);
      let high = select(0u, 0xffffffffu, zFixed < 0);
      let heightCarry = u32(oldHeight + low < oldHeight);
      if (high + heightCarry != 0u) { atomicAdd(&terrain[groundBase + 2u], high + heightCarry); }
      atomicAdd(&terrain[groundBase], 1u);

      var median = background[ring];
      if (laser < ${ONLINE_MAP_LASER_COUNT}u) {
        let beamMedian = background[(laser + 1u) * ${rings}u + ring];
        if (beamMedian != 256u) { median = beamMedian; }
      }
      if (median == 256u) { return; }
      let base = cell * ${EVIDENCE_STRIDE}u;
      let contrast = i32(intensity) - i32(median);
      let threshold = i32(max(${PAINT_MINIMUM_CONTRAST}u, (35u * median + 99u) / 100u));
      if (rangeSquared <= ${f(PAINT_EVIDENCE_RANGE ** 2)}) {
        recordEvidence(base, contrast, threshold);
        if (contrast >= threshold) {
          let fraction = min(vec2u(round(fract(xy) * ${f(PAINT_POSITION_UNITS)})), vec2u(${PAINT_POSITION_UNITS - 1}u));
          recordPosition(base + ${PAINT_POSITION_OFFSET}u, fraction.x);
          recordPosition(base + ${PAINT_POSITION_OFFSET + 2}u, fraction.y);
        }
      }
      recordEvidence(base + ${CROSSING_EVIDENCE_OFFSET}u, contrast, threshold);
    `
  });
}

export function allocateIntensityBackground(resources: import('../gpu/resources').GPUResources, range: number) {
  const rows = Math.ceil(range / INTENSITY_RANGE_BIN) * (1 + ONLINE_MAP_LASER_COUNT);
  return {
    histogram: resources.column('online-map-intensity-histogram', 'uint32', rows * INTENSITY_BUCKET_COUNT * HISTOGRAM_SHARDS),
    background: resources.column('online-map-intensity-range-background', 'uint32', rows)
  };
}

const SIGNED_SUM = /* wgsl */ `
  fn signedSum(low: u32, high: u32) -> f32 {
    if ((high & 0x80000000u) == 0u) { return f32(high) * 4294967296.0 + f32(low); }
    return -(f32(~high + u32(low == 0u)) * 4294967296.0 + f32(0u - low));
  }
`;

export function addOnlineMapMeans(
  graph: StageGraph, grid: OnlineMapGrid, minimumReturns: number,
  terrain: Column<'uint32'>, evidence: Column<'uint32'>, elevation: Column<'float32'>,
  observed: Column<'uint32'>, normalised: Column<'float32'>, voteShare: Column<'float32'>,
  bright: Column<'uint32'>, centroid: Column<'float32x2'>
): void {
  addKernel(graph, {
    id: 'publish-online-map-cell-means', invocationCount: grid.width * grid.height,
    bindings: [
      ['terrain', terrain], ['evidence', evidence], ['elevation', elevation, 'write'],
      ['observed', observed, 'write'], ['normalised', normalised, 'write'],
      ['voteShare', voteShare, 'write'], ['bright', bright, 'write'], ['centroid', centroid, 'write']
    ],
    declarations: SIGNED_SUM,
    body: /* wgsl */ `
      let base = ${TERRAIN_STRIDE}u * index;
      let seen = terrain[base] >= ${minimumReturns}u;
      observed[index] = u32(seen);
      var missingBits = 0x7fc00000u;
      let missing = bitcast<f32>(missingBits);
      elevation[index] = missing;
      normalised[index] = missing;
      voteShare[index] = missing;
      bright[index] = 0u;
      centroid[2u * index] = missing;
      centroid[2u * index + 1u] = missing;
      if (seen) {
        elevation[index] = signedSum(terrain[base + 1u], terrain[base + 2u]) /
          (f32(terrain[base]) * ${f(ELEVATION_UNITS_PER_METRE)});
        let e = ${EVIDENCE_STRIDE}u * index;
        if (evidence[e] > 0u) {
          let support = f32(evidence[e]);
          let share = f32(evidence[e + 1u]) / support;
          normalised[index] = signedSum(evidence[e + 2u], evidence[e + 3u]) / support;
          voteShare[index] = share;
          bright[index] = u32(evidence[e + 1u] >= ${PAINT_MINIMUM_VOTES}u && share >= ${PAINT_MINIMUM_SHARE});
          if (evidence[e + 1u] > 0u) {
            let position = e + ${PAINT_POSITION_OFFSET}u;
            let x = f32(evidence[position]) + 4294967296.0 * f32(evidence[position + 1u]);
            let y = f32(evidence[position + 2u]) + 4294967296.0 * f32(evidence[position + 3u]);
            let cell = vec2f(f32(index % ${grid.width}u), f32(index / ${grid.width}u));
            let frac = vec2f(x, y) / (${f(PAINT_POSITION_UNITS)} * f32(evidence[e + 1u]));
            let mean = vec2f(${f(grid.origin[0])}, ${f(grid.origin[1])}) + (cell + frac) * ${f(grid.cellSize)};
            centroid[2u * index] = mean.x;
            centroid[2u * index + 1u] = mean.y;
          }
        }
      }
    `
  });
}

/** Zebra bars can occupy most of a local window, and give stronger returns than narrow lines. */
export function addOnlineMapCrossingMeans(
  graph: StageGraph, cells: number, evidence: Column<'uint32'>, observed: Column<'uint32'>,
  contrast: Column<'float32'>, votes: Column<'uint32'>
): void {
  addKernel(graph, {
    id: 'publish-online-map-crossing-evidence', invocationCount: cells,
    bindings: [['evidence', evidence], ['observed', observed], ['contrast', contrast, 'write'], ['votes', votes, 'write']],
    declarations: SIGNED_SUM,
    body: /* wgsl */ `
      var missingBits = 0x7fc00000u;
      contrast[index] = bitcast<f32>(missingBits);
      votes[index] = 0u;
      let base = index * ${EVIDENCE_STRIDE}u + ${CROSSING_EVIDENCE_OFFSET}u;
      let count = evidence[base];
      if (observed[index] == 0u || count == 0u) { return; }
      contrast[index] = signedSum(evidence[base + 2u], evidence[base + 3u]) / f32(count);
      votes[index] = u32(evidence[base + 1u] >= 2u && f32(evidence[base + 1u]) / f32(count) >= 0.35);
    `
  });
}

function gridWGSL(grid: OnlineMapGrid): string {
  return /* wgsl */ `
    const WIDTH = ${grid.width}u;
    const HEIGHT = ${grid.height}u;
    const CELL_SIZE = ${f(grid.cellSize)};
    fn observedCell(p: vec2i) -> bool {
      if (any(p < vec2i(0)) || p.x >= i32(WIDTH) || p.y >= i32(HEIGHT)) { return false; }
      return observed[rowIndex(p)] != 0u;
    }
    fn rowIndex(p: vec2i) -> u32 { return u32(p.y) * WIDTH + u32(p.x); }
    fn metres(offset: vec2f) -> vec2i { return vec2i(round(offset / CELL_SIZE)); }
  `;
}

function directions(count: number, circle: number): string {
  return Array.from({length: count}, (_, i) => {
    const angle = i * circle / count;
    return `vec2f(${f(Math.cos(angle))}, ${f(Math.sin(angle))})`;
  }).join(', ');
}

/** A local rise in vote share rejects broad bright pavement that survives range normalisation. */
export function addOnlineMapVoteContrast(
  graph: StageGraph, cells: number, bright: Column<'uint32'>, voteShare: Column<'float32'>,
  background: Column<'float32'>, validity: Column<'uint32'>, normalised: Column<'float32'>,
  normBackground: Column<'float32'>, candidates: Column<'uint32'>
): void {
  addKernel(graph, {
    id: 'select-local-online-map-paint-votes', invocationCount: cells,
    bindings: [
      ['bright', bright], ['voteShare', voteShare], ['background', background],
      ['validity', validity], ['normalised', normalised], ['normBackground', normBackground],
      ['candidates', candidates, 'write']
    ],
    body: /* wgsl */ `
      let excess = voteShare[index] - background[index];
      let strength = normalised[index] - normBackground[index];
      // Keep weaker supported dots for the stripe linker. Length and width reject spatial noise.
      candidates[index] = u32(validity[index] != 0u && bright[index] != 0u &&
        excess >= max(0.08, 0.20 * background[index]) && strength >= 2.0);
    `
  });
}

export function addOnlineMapCurbEvidence(
  graph: StageGraph, grid: OnlineMapGrid, observed: Column<'uint32'>,
  elevation: Column<'float32'>, robustElevation: Column<'float32'>, normals: Column<'uint32'>
): void {
  addKernel(graph, {
    id: 'detect-online-map-oriented-curb-breaks', invocationCount: grid.width * grid.height,
    bindings: [['observed', observed], ['elevation', elevation], ['robust', robustElevation], ['curbNormals', normals, 'write']],
    declarations: /* wgsl */ `
      ${gridWGSL(grid)}
      const NORMALS = array<vec2f, 8>(${directions(8, 2 * Math.PI)});
      // Three physical taps per flank, spaced by one default cell. Accept two valid taps.
      fn flank(p: vec2i, n: vec2f, start: f32) -> vec3f {
        var low = 1e9;
        var high = -1e9;
        var total = 0.0;
        var count = 0u;
        var previous = p;
        for (var i = 0u; i < 3u; i++) {
          let q = p + metres(n * (start + 0.2 * f32(i)));
          // The rounded offsets advance monotonically along this normal. At 45° the
          // first two requested distances can land in the same cell.
          if (all(q == previous)) { continue; }
          previous = q;
          if (observedCell(q)) {
            let z = robust[rowIndex(q)];
            low = min(low, z);
            high = max(high, z);
            total += z;
            count++;
          }
        }
        if (count < 2u) { return vec3f(0.0); }
        let centre = select(total * 0.5, total - low - high, count == 3u);
        return vec3f(centre, high - low, 1.0);
      }
      fn isBreak(p: vec2i, n: vec2f) -> bool {
        if (!observedCell(p)) { return false; }
        let lower = flank(p, -n, 0.2);
        let upper = flank(p, n, 0.4);
        let rise = upper.x - lower.x;
        // The measured mean rise was about 8 cm over four decimetres.
        if (lower.z == 0.0 || upper.z == 0.0 || rise < 0.055 || rise > 0.38 ||
            rise - max(lower.y, upper.y) < 0.030) { return false; }
        let centre = elevation[rowIndex(p)];
        if (abs(centre - lower.x) > 0.032) { return false; }
        let step = vec2i(round(n));
        var near = p + metres(n * 0.2);
        var far = p + metres(n * 0.4);
        if (all(near == p)) { near = p + step; }
        // Pick the next lattice tap when quantisation aliases the two distances.
        if (all(far == near) || all(far == p)) { far = near + step; }
        // Anchor the response at the foot of a one- to three-cell ramp. The second tap
        // may back up the first, but the first must already rise above a road grade.
        if (!observedCell(far) || elevation[rowIndex(far)] - centre < 0.043) { return false; }
        if (!observedCell(near)) { return rise >= 0.065; }
        return elevation[rowIndex(near)] - centre >= 0.016;
      }
    `,
    body: /* wgsl */ `
      curbNormals[index] = 0u;
      if (observed[index] == 0u) { return; }
      let p = vec2i(i32(index % WIDTH), i32(index / WIDTH));
      for (var d = 0u; d < 8u; d++) {
        let n = NORMALS[d];
        if (!isBreak(p, n)) { continue; }
        let tangent = vec2f(-n.y, n.x);
        let along = metres(0.4 * tangent);
        let farAlong = metres(0.6 * tangent);
        if ((isBreak(p - along, n) && isBreak(p + along, n)) ||
            isBreak(p - farAlong, n) || isBreak(p + farAlong, n)) {
          curbNormals[index] |= 1u << d;
        }
      }
    `
  });
}

export function addOnlineMapMarkings(
  graph: StageGraph, grid: OnlineMapGrid, observed: Column<'uint32'>, laneInterior: Column<'uint32'>,
  road: Column<'uint32'>, bright: Column<'uint32'>, zebraPaint: Column<'uint32'>, crossingContrast: Column<'float32'>,
  paint: Column<'uint32'>, crossingCore: Column<'uint32'>,
  crossings: Column<'uint32'>, markings: Column<'uint32'>
): void {
  const cells = grid.width * grid.height;
  const radius = Math.max(2, Math.round(2.0 / grid.cellSize));
  addKernel(graph, {
    id: 'find-online-map-directional-paint', invocationCount: cells,
    bindings: [['observed', observed], ['road', laneInterior], ['bright', bright], ['paint', paint, 'write']],
    declarations: /* wgsl */ `
      ${gridWGSL(grid)}
      const DIRECTIONS = array<vec2f, ${DIRECTIONS}>(${directions(DIRECTIONS, Math.PI)});
      fn hasVote(p: vec2i) -> bool {
        if (!observedCell(p)) { return false; }
        let i = rowIndex(p);
        return road[i] != 0u && bright[i] != 0u;
      }
      fn extent(p: vec2i, tangent: vec2f) -> u32 {
        let n = vec2f(-tangent.y, tangent.x);
        var count = 0u;
        var previous = p;
        for (var step = 1u; step <= 3u; step++) {
          let offset = f32(step) * max(0.2, CELL_SIZE);
          let q = p + metres(offset * tangent);
          if (all(q == previous)) { continue; }
          previous = q;
          count += u32(hasVote(q) || (step == 3u &&
            (hasVote(p + metres(offset * tangent + CELL_SIZE * n)) || hasVote(p + metres(offset * tangent - CELL_SIZE * n)))));
        }
        return count;
      }
    `,
    body: /* wgsl */ `
      paint[index] = 0u;
      if (bright[index] == 0u || road[index] == 0u) { return; }
      let p = vec2i(i32(index % WIDTH), i32(index / WIDTH));
      for (var d = 0u; d < ${DIRECTIONS}u; d++) {
        let t = DIRECTIONS[d];
        let across = metres(0.4 * vec2f(-t.y, t.x));
        if (hasVote(p + across) && hasVote(p - across)) { continue; }
        if (extent(p, t) + extent(p, -t) >= 2u) { paint[index] = 1u; return; }
      }
    `
  });
  addKernel(graph, {
    id: 'detect-online-map-zebra-crosswalks', invocationCount: cells,
    bindings: [
      ['observed', observed], ['road', road], ['zebraPaint', zebraPaint], ['contrast', crossingContrast],
      ['crossingCore', crossingCore, 'write']
    ],
    declarations: /* wgsl */ `
      ${gridWGSL(grid)}
      const NORMALS = array<vec2f, ${DIRECTIONS}>(${directions(DIRECTIONS, Math.PI)});
      fn hasReflectance(p: vec2i) -> bool {
        if (!observedCell(p)) { return false; }
        let i = rowIndex(p);
        return road[i] != 0u && (bitcast<u32>(contrast[i]) & 0x7f800000u) != 0x7f800000u;
      }
      fn hasPaint(p: vec2i) -> bool {
        if (!hasReflectance(p)) { return false; }
        return zebraPaint[rowIndex(p)] != 0u;
      }
      fn isDark(p: vec2i) -> bool {
        if (!hasReflectance(p)) { return false; }
        return zebraPaint[rowIndex(p)] == 0u;
      }
      fn matches(p: vec2i, n: vec2f, run: f32) -> bool {
        for (var offset = -1; offset <= 1; offset++) {
          if (hasPaint(p + vec2i(round((run + f32(offset)) * n)))) { return true; }
        }
        return false;
      }
      fn aligned(centre: vec2i, n: vec2f, runs: vec3f) -> bool {
        let t = vec2f(-n.y, n.x);
        var count = 0u;
        var first = 3;
        var last = -3;
        for (var scan = -2; scan <= 2; scan++) {
          let p = centre + metres(f32(scan) * 0.4 * t);
          let gapA = p + vec2i(round((runs.x + runs.y) * 0.5 * n));
          let gapB = p + vec2i(round((runs.y + runs.z) * 0.5 * n));
          if (isDark(gapA) && isDark(gapB) &&
              matches(p, n, runs.x) && matches(p, n, runs.y) && matches(p, n, runs.z)) {
            count++;
            first = min(first, scan);
            last = max(last, scan);
          }
        }
        return count >= 3u && last - first >= 3;
      }
      fn isZebra(centre: vec2i, n: vec2f) -> bool {
        var runs = vec3f(0.0);
        var halfWidths = vec3f(0.0);
        var count = 0u;
        var start = -${radius};
        var length = 0;
        var observedGap = false;
        for (var step = -${radius}; step <= ${radius + 1}; step++) {
          let p = centre + vec2i(round(f32(step) * n));
          if (step <= ${radius} && hasPaint(p)) {
            if (length == 0) { start = step; }
            length++;
            continue;
          }
          if (length != 0) {
            if (f32(length) * CELL_SIZE <= 0.70) {
              if (!observedGap) { count = 0u; }
              runs = vec3f(runs.y, runs.z, 0.5 * f32(start + step - 1));
              halfWidths = vec3f(halfWidths.y, halfWidths.z, 0.5 * f32(length));
              count++;
              let gaps = vec2f(runs.y - runs.x, runs.z - runs.y) * CELL_SIZE;
              if (count >= 3u && min(gaps.x, gaps.y) >= 0.44 && max(gaps.x, gaps.y) <= 1.08 &&
                  abs(gaps.x - gaps.y) <= 0.24 && gaps.x + gaps.y >= 1.0 &&
                  runs.x <= halfWidths.x && runs.z >= -halfWidths.z && aligned(centre, n, runs)) { return true; }
            } else { count = 0u; }
            length = 0;
            observedGap = false;
          }
          observedGap = observedGap || (step <= ${radius} && isDark(p));
        }
        return false;
      }
    `,
    body: /* wgsl */ `
      crossingCore[index] = 0u;
      if (road[index] == 0u || observed[index] == 0u) { return; }
      let p = vec2i(i32(index % WIDTH), i32(index / WIDTH));
      for (var d = 0u; d < ${DIRECTIONS}u; d++) {
        if (isZebra(p, NORMALS[d])) { crossingCore[index] = 1u; return; }
      }
    `
  });
  addKernel(graph, {
    id: 'publish-online-map-marking-masks', invocationCount: cells,
    bindings: [
      ['observed', observed], ['paint', paint], ['zebraPaint', zebraPaint], ['crossingCore', crossingCore],
      ['crossings', crossings, 'write'], ['markings', markings, 'write']
    ],
    declarations: gridWGSL(grid),
    body: /* wgsl */ `
      crossings[index] = crossingCore[index];
      markings[index] = 0u;
      if (crossingCore[index] != 0u) { return; }
      // Keep stripe ends beside the certified footprint. A dark cell cannot expand it.
      if (zebraPaint[index] != 0u) {
        let p = vec2i(i32(index % WIDTH), i32(index / WIDTH));
        for (var y = -2; y <= 2; y++) {
          for (var x = -2; x <= 2; x++) {
            let q = p + vec2i(x, y);
            if (x * x + y * y <= 4 && observedCell(q) && crossingCore[rowIndex(q)] != 0u) {
              crossings[index] = 1u;
              return;
            }
          }
        }
      }
      markings[index] = paint[index];
    `
  });
}
