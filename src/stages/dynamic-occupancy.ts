// Persistent ego-centred occupancy and ground-relative velocity in MAP layout.
// GPURasterReprojection warps the previous observation. Bidirectional
// GPURasterDenseDisplacement estimates velocity from consecutive observations.
// Custom kernels transport the coupled state, fuse observations and forecast occupancy.

import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPURasterReprojectionParameterValues,
  GPURasterDenseDisplacement,
  GPURasterReprojection,
  GPU_RASTER_REPROJECTION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import type {Pose} from '../argoverse/log';
import {addKernel, GPUResources, rasterBand, StageGraph, type Column, type KernelBinding} from '../gpu/resources';
import {MAP, MAP_CELLS, MAP_GRID, type MapColumns} from '../perception/birds-eye-map';

export type DynamicOccupancyObservationKind = 'lidar' | 'camera' | 'learned';
export type DynamicOccupancyObservation = {
  id: string;
  kind: DynamicOccupancyObservationKind;
  /** Per-frame inverse-sensor evidence, in 1/1024 nat. */
  map: Pick<MapColumns, 'logOdds' | 'validity'> & {
    /** Raw in-band endpoints per cell, required for direct-hit count and adjacency gates. */
    returnCount?: Column<'uint32'>;
  };
  /** Opt in only for direct ray casts where positive evidence requires an in-band endpoint. */
  directRayCast?: boolean;
};
export type DynamicOccupancyVelocityEvidence = {
  /** Ground-relative (x, y) in current ego axes, in metres per second. */
  velocity: Column<'float32x2'>;
  /** Shared measurement variance for the two independent axes, in (m/s)². */
  variance: Column<'float32'>;
  validity: Column<'uint32'>;
};
export type DynamicOccupancySettings = {
  occupancyTau: number;
  evidenceTau: number;
  maximumLogOdds: number;
  unknownLogOdds: number;
  directHitEnabled: boolean;
  directHitMinimumLogOdds: number;
  directHitMinimumReturns: number;
  directHitMinimumAdjacentCells: number;
  directHitFreePriorLimit: number;
  minimumSpeed: number;
  motionGate: number;
  maximumSpeed: number;
  initialVariance: number;
  maximumVariance: number;
  accelerationNoise: number;
  velocityVarianceFloor: number;
  flowNoise: number;
  flowMinimumConfidence: number;
  flowConsistencyPixels: number;
  flowPersistenceTolerance: number;
  estimateVelocity: boolean;
  horizons: readonly number[];
};

export const DYNAMIC_OCCUPANCY_DEFAULTS: Readonly<DynamicOccupancySettings> = Object.freeze({
  occupancyTau: 1.5,
  evidenceTau: 1.5,
  maximumLogOdds: 6,
  unknownLogOdds: 0.15,
  directHitEnabled: true,
  directHitMinimumLogOdds: 0.5,
  directHitMinimumReturns: 1,
  directHitMinimumAdjacentCells: 0,
  directHitFreePriorLimit: 1,
  minimumSpeed: 1,
  motionGate: 5.99,
  maximumSpeed: 35,
  initialVariance: 36,
  maximumVariance: 225,
  accelerationNoise: 3,
  velocityVarianceFloor: 0.09,
  flowNoise: 0.001,
  flowMinimumConfidence: 0.0001,
  flowConsistencyPixels: 0.75,
  flowPersistenceTolerance: 1.25,
  estimateVelocity: true,
  horizons: Object.freeze([1, 2])
});

export type DynamicOccupancyFrame = {
  /** Monotonically increasing time in seconds. Use relative rather than epoch time if available. */
  seconds: number;
  /** Row-major 3 × 4 pose mapping current ego coordinates to the previous ego frame. */
  currentToPrevious: Pose;
  /** Nonnegative source weights, default 1. Zero disables the source for this frame. */
  weights?: Partial<Record<string, number>>;
  reset?: boolean;
};
export type DynamicOccupancySnapshot = {
  logOdds: Int32Array;
  validity: Uint32Array;
  velocity: Float32Array;
  velocityVariance: Float32Array;
  age: Float32Array;
  provenance: Uint32Array;
  evidence: Float32Array;
  state: Uint32Array;
  forecast: Float32Array;
};

const NEVER = 1e9;
const SOURCE_KIND = {lidar: 0, camera: 1, learned: 2} as const;
const MAX_WEIGHT = 32;
const MAX_EVIDENCE = 1024;
// Mass fits in i32 at full convergence. The moment sums retain 16 additional fractional bits.
const MASS_SCALE = 32768;
const ACCUMULATOR_WORDS = 12;
const MOMENT_FRACTION = 65536;
const FORECAST_WORDS = 2;
const CELL_WORDS = 10;
const FRAME_WORDS = 7;
const OBS_WORDS = 5;
const DIRECT_HIT_WORD = 4;
const FLOW_MINIMUM_SIGNAL = 0.04;

const GRID_WGSL = /* wgsl */ `
  const WIDTH = ${MAP.width}u;
  const HEIGHT = ${MAP.height}u;
  const CELLS = ${MAP_CELLS}u;
  const CELL_SIZE = ${MAP.cellSize};
  const MINIMUM = ${MAP.minimum}.0;
  fn pixel(i: u32) -> vec2f {
    return vec2f(f32(i % WIDTH), f32(i / WIDTH));
  }
  fn inGrid(p: vec2i) -> bool {
    return all(p >= vec2i(0)) && all(p < vec2i(i32(WIDTH), i32(HEIGHT)));
  }
  fn rowAt(p: vec2i) -> u32 {
    return u32(p.y) * WIDTH + u32(p.x);
  }
  fn tapOffset(tap: u32) -> vec2i {
    return vec2i(i32(tap % 2u), i32(tap / 2u));
  }
  fn tapWeight(offset: vec2i, fraction: vec2f) -> f32 {
    let w = mix(1.0 - fraction, fraction, vec2f(offset));
    return w.x * w.y;
  }
  fn intersectsGrid(p: vec2f) -> bool {
    return all(p > vec2f(-1.0)) && all(p < vec2f(f32(WIDTH), f32(HEIGHT)));
  }
`;

function floatLiteral(value: number): string {
  return value.toExponential();
}

export class DynamicOccupancyStage {
  readonly logOdds: Column<'sint32'>;
  readonly validity: Column<'uint32'>;
  readonly velocity: Column<'float32x2'>;
  readonly velocityVariance: Column<'float32x2'>;
  readonly age: Column<'float32'>;
  /** Bit per input index that observed the cell at its most recent observation. */
  readonly provenance: Column<'uint32'>;
  /** Accumulated absolute evidence (LiDAR, camera, learned, velocity), with exponential decay. */
  readonly evidence: Column<'float32x4'>;
  /** 0 unknown, 1 free, 2 static occupied, 3 dynamic occupied. */
  readonly state: Column<'uint32'>;
  /** Horizon-major occupancy probability in the current ego frame. */
  readonly forecast: Column<'float32'>;
  readonly horizons: readonly number[];

  private readonly resources: GPUResources;
  private readonly graph: CompiledGPUCommandGraph<undefined>;
  private readonly resetGraph: CompiledGPUCommandGraph<undefined>;
  private readonly parameters: Column<'float32'>;
  private readonly reprojectionParameters?: Column<'float32'>;
  private readonly sourceIds: readonly string[];
  private readonly settings: Readonly<DynamicOccupancySettings>;
  private lastSeconds: number | undefined;

  constructor(
    device: Device,
    inputs: {
      observations: readonly DynamicOccupancyObservation[];
      velocityEvidence?: DynamicOccupancyVelocityEvidence;
    },
    settings: Partial<DynamicOccupancySettings> = {}
  ) {
    this.settings = {...DYNAMIC_OCCUPANCY_DEFAULTS, ...settings};
    this.horizons = Object.freeze([...this.settings.horizons]);
    validateSettings(this.settings);
    const {observations, velocityEvidence} = inputs;
    this.sourceIds = observations.map(source => source.id);
    if (observations.length > 32 || new Set(this.sourceIds).size !== this.sourceIds.length) {
      throw new Error('Dynamic occupancy supports at most 32 distinctly named observation sources');
    }
    for (const {id, kind, map, directRayCast} of observations) {
      if (!id || !Object.hasOwn(SOURCE_KIND, kind) || (directRayCast && kind !== 'lidar') ||
          map.logOdds.length !== MAP_CELLS || map.validity.length !== MAP_CELLS ||
          (map.returnCount && map.returnCount.length !== MAP_CELLS)) {
        throw new Error('Dynamic occupancy observations must have a name, a known kind and MAP layout');
      }
      if (directRayCast && this.settings.directHitEnabled && !map.returnCount &&
          (this.settings.directHitMinimumReturns > 1 || this.settings.directHitMinimumAdjacentCells > 0)) {
        throw new Error(`Direct-hit support filters need a return-count column for source ${id}`);
      }
    }
    if (velocityEvidence &&
        [velocityEvidence.velocity, velocityEvidence.variance, velocityEvidence.validity].some(
          input => input.length !== MAP_CELLS
        )) {
      throw new Error('Dynamic occupancy velocity evidence must use MAP layout');
    }

    this.resources = new GPUResources(device);
    try {
      const column = this.resources.column.bind(this.resources);
      const graph = new StageGraph(device, {id: 'dynamic-occupancy'});
      const clear = new StageGraph(device, {id: 'dynamic-occupancy-reset'});
      this.parameters = column('occupancy-frame', 'float32', FRAME_WORDS + observations.length);
      this.logOdds = column('occupancy-log-odds', 'sint32', MAP_CELLS);
      this.validity = column('occupancy-validity', 'uint32', MAP_CELLS);
      this.velocity = column('occupancy-velocity', 'float32x2', MAP_CELLS);
      this.velocityVariance = column('occupancy-velocity-variance', 'float32x2', MAP_CELLS);
      this.age = column('occupancy-age', 'float32', MAP_CELLS);
      this.provenance = column('occupancy-provenance', 'uint32', MAP_CELLS);
      this.evidence = column('occupancy-evidence', 'float32x4', MAP_CELLS);
      this.state = column('occupancy-state', 'uint32', MAP_CELLS);
      this.forecast = column('occupancy-forecast', 'float32', this.horizons.length * MAP_CELLS);

      const history = column('occupancy-history', 'float32', CELL_WORDS * MAP_CELLS);
      const resampled = column('occupancy-resampled', 'float32', CELL_WORDS * MAP_CELLS);
      const resampledProvenance = column('occupancy-resampled-provenance', 'uint32', MAP_CELLS);
      const observed = column('occupancy-observations', 'float32', OBS_WORDS * MAP_CELLS);
      const observedMask = column('occupancy-observation-mask', 'uint32', MAP_CELLS);
      const moments = column('occupancy-advection-moments', 'uint32', ACCUMULATOR_WORDS * MAP_CELLS);
      const declarations = this.stateWGSL();
      addKernel(clear, {
        id: 'clear-occupancy-history',
        invocationCount: MAP_CELLS,
        bindings: [['history', history, 'write'], ['provenance', this.provenance, 'write']],
        declarations: declarations + cellAccess(undefined, 'history'),
        body: /* wgsl */ `
          writeCell(index, emptyCell());
          provenance[index] = 0u;
        `
      });
      this.addPublish(clear, history);
      addKernel(clear, {
        id: 'clear-occupancy-forecast',
        invocationCount: this.forecast.length,
        bindings: [['forecast', this.forecast, 'write']],
        body: 'forecast[index] = 0.5;'
      });

      this.addResample(graph, history, resampled, resampledProvenance);
      this.addObservations(graph, observations, observed, observedMask);
      this.addPrediction(graph, resampled, resampledProvenance, moments, observed, observedMask, history);
      if (this.settings.estimateVelocity) {
        this.reprojectionParameters = column('occupancy-reprojection-frame', 'float32',
          GPU_RASTER_REPROJECTION_PARAMETER_LENGTH);
        this.addVelocityMatching(graph, clear, history, observed, observedMask);
      }
      if (velocityEvidence) this.addExternalVelocity(graph, history, velocityEvidence);
      this.addPublish(graph, history);
      this.addForecast(graph, history);

      this.graph = this.resources.compile(graph);
      this.resetGraph = this.resources.compile(clear);
      this.reset();
    } catch (error) {
      this.resources.destroy();
      throw error;
    }
  }

  update({seconds, currentToPrevious, weights, reset}: DynamicOccupancyFrame): void {
    const first = reset || this.lastSeconds === undefined;
    const dt = first ? 0 : seconds - this.lastSeconds!;
    const flowScale = first ? 0 : MAP.cellSize / dt;
    if (!Number.isFinite(seconds) || !Number.isFinite(Math.fround(dt)) ||
        (!first && (Math.fround(dt) <= 0 || !Number.isFinite(Math.fround(flowScale))))) {
      throw new Error('Dynamic occupancy needs increasing finite frame times or a reset');
    }
    if (currentToPrevious.length !== 12 ||
        !currentToPrevious.every(value => Number.isFinite(Math.fround(value)))) {
      throw new Error('Dynamic occupancy needs a finite row-major 3 × 4 ego step');
    }
    const yaw = first ? 0 : Math.atan2(currentToPrevious[4], currentToPrevious[0]);
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const x = first ? 0 : currentToPrevious[3];
    const y = first ? 0 : currentToPrevious[7];
    const parameters = Float32Array.of(c, s, x, y, dt, Number(first), flowScale,
      ...this.sourceIds.map(id => {
        const weight = weights && Object.hasOwn(weights, id) ? weights[id] ?? 1 : 1;
        if (!Number.isFinite(weight) || weight < 0 || weight > MAX_WEIGHT) {
          throw new Error(`Dynamic occupancy weight for ${id} must be in [0, ${MAX_WEIGHT}]`);
        }
        return weight;
      }));
    if (this.reprojectionParameters) {
      const [a, b, ox, d, e, oy] = MAP_GRID.affine;
      const reprojection = getGPURasterReprojectionParameterValues({
        sourceGrid: MAP_GRID,
        destinationGrid: {...MAP_GRID, affine: [
          c * a - s * d, c * b - s * e, c * ox - s * oy + x,
          s * a + c * d, s * b + c * e, s * ox + c * oy + y
        ]}
      });
      this.reprojectionParameters.buffer.write(reprojection);
    }
    this.parameters.buffer.write(parameters);
    this.resources.submit(this.graph, 'dynamic-occupancy-update');
    this.lastSeconds = seconds;
  }

  reset(): void {
    this.resources.submit(this.resetGraph, 'dynamic-occupancy-reset');
    this.lastSeconds = undefined;
  }

  async readSnapshot(): Promise<DynamicOccupancySnapshot> {
    const read = async (column: Column) => {
      const bytes = await column.buffer.readAsync();
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    };
    const [odds, validity, velocity, variance, age, provenance, evidence, state, forecast] =
      await Promise.all([
        read(this.logOdds), read(this.validity), read(this.velocity), read(this.velocityVariance),
        read(this.age), read(this.provenance), read(this.evidence), read(this.state), read(this.forecast)
      ]);
    return {
      logOdds: new Int32Array(odds), validity: new Uint32Array(validity),
      velocity: new Float32Array(velocity), velocityVariance: new Float32Array(variance),
      age: new Float32Array(age), provenance: new Uint32Array(provenance),
      evidence: new Float32Array(evidence), state: new Uint32Array(state),
      forecast: new Float32Array(forecast)
    };
  }

  destroy(): void {
    this.resources.destroy();
  }

  private stateWGSL(): string {
    const f = floatLiteral;
    const settings = this.settings;
    return /* wgsl */ `
      ${GRID_WGSL}
      const NEVER = ${f(NEVER)};
      const MAX_ODDS = ${f(settings.maximumLogOdds)};
      const UNKNOWN_ODDS = ${f(settings.unknownLogOdds)};
      const MAX_SPEED = ${f(settings.maximumSpeed)};
      const INITIAL_VAR = ${f(settings.initialVariance)};
      const MAX_VAR = ${f(settings.maximumVariance)};
      const ROUND_OFF_VAR = 1e-5;
      const R_FLOOR = ${f(settings.velocityVarianceFloor)};
      const EVIDENCE_CAP = ${f(MAX_EVIDENCE)};
      const STATE_WORDS = ${CELL_WORDS}u;
      const OBS_WORDS = ${OBS_WORDS}u;
      struct Cell {
        odds: f32,
        velocity: vec2f,
        variance: vec2f,
        age: f32,
        evidence: vec4f
      }
      fn emptyCell() -> Cell {
        return Cell(0.0, vec2f(0.0), vec2f(INITIAL_VAR), NEVER, vec4f(0.0));
      }
      fn resetVelocity(cell: Cell) -> Cell {
        return Cell(cell.odds, vec2f(0.0), vec2f(INITIAL_VAR), cell.age, cell.evidence);
      }
      fn isDynamic(cell: Cell) -> bool {
        let speed = length(cell.velocity);
        let mahalanobis = dot(cell.velocity, cell.velocity / max(cell.variance, vec2f(ROUND_OFF_VAR)));
        return speed > ${f(settings.minimumSpeed)} && mahalanobis > ${f(settings.motionGate)};
      }
      fn limitSpeed(velocity: vec2f) -> vec2f {
        return velocity * min(1.0, MAX_SPEED / max(1e-6, length(velocity)));
      }
      fn secondMoment(cell: Cell) -> vec2f {
        return cell.variance + cell.velocity * cell.velocity;
      }
      fn correct(cell: Cell, measured: vec2f, noise: f32) -> Cell {
        let r = max(noise, R_FLOOR);
        let gain = cell.variance / (cell.variance + r);
        return Cell(cell.odds,
          limitSpeed(cell.velocity + gain * (measured - cell.velocity)),
          max(vec2f(ROUND_OFF_VAR), (1.0 - gain) * cell.variance),
          cell.age, min(vec4f(EVIDENCE_CAP), cell.evidence + vec4f(0.0, 0.0, 0.0, 1.0 / r)));
      }
    `;
  }

  private addResample(
    graph: StageGraph, history: Column<'float32'>, resampled: Column<'float32'>,
    resampledProvenance: Column<'uint32'>
  ): void {
    const {occupancyTau, evidenceTau, accelerationNoise} = this.settings;
    addKernel(graph, {
      id: 'resample-and-decay-occupancy',
      invocationCount: MAP_CELLS,
      bindings: [
        ['history', history], ['sourceProvenance', this.provenance], ['frame', this.parameters],
        ['resampled', resampled, 'write'], ['targetProvenance', resampledProvenance, 'write']
      ],
      declarations: this.stateWGSL() + cellAccess('history', 'resampled'),
      body: /* wgsl */ `
        var cell = emptyCell();
        var provenance = 0u;
        let c = frame[0];
        let s = frame[1];
        let dt = frame[4];
        let position = (pixel(index) + 0.5) * CELL_SIZE + MINIMUM;
        let previous = (vec2f(c * position.x - s * position.y, s * position.x + c * position.y)
          + vec2f(frame[2], frame[3]) - MINIMUM) / CELL_SIZE - 0.5;
        if (frame[5] == 0.0 && intersectsGrid(previous)) {
          let corner = vec2i(floor(previous));
          let fraction = fract(previous);
          var bestWeight = 0.0;
          var mass = 0.0;
          var momentum = vec2f(0.0);
          var second = vec2f(0.0);
          for (var tap = 0u; tap < 4u; tap++) {
            let offset = tapOffset(tap);
            let p = corner + offset;
            let w = tapWeight(offset, fraction);
            if (w <= 0.0 || !inGrid(p)) { continue; }
            let source = rowAt(p);
            let before = readCell(source);
            cell.odds += w * before.odds;
            cell.evidence += w * before.evidence;
            if (before.age < NEVER && w > bestWeight) {
              bestWeight = w;
              cell.age = before.age;
              provenance = sourceProvenance[source];
            }
            let occupied = w * max(before.odds, 0.0);
            let v = vec2f(c * before.velocity.x + s * before.velocity.y,
              -s * before.velocity.x + c * before.velocity.y);
            let variance = c * c * before.variance + s * s * before.variance.yx;
            mass += occupied;
            momentum += occupied * v;
            second += occupied * (variance + v * v);
          }
          if (mass > 0.0 && cell.odds > 0.0) {
            cell.velocity = limitSpeed(momentum / mass);
            let speedNoise = min(sqrt(MAX_VAR), dt * ${floatLiteral(accelerationNoise)});
            cell.variance = clamp(second / mass - cell.velocity * cell.velocity
              + speedNoise * speedNoise, vec2f(ROUND_OFF_VAR), vec2f(MAX_VAR));
          }
          cell.odds *= exp(-dt / ${floatLiteral(occupancyTau)});
          cell.evidence *= exp(-dt / ${floatLiteral(evidenceTau)});
          if (cell.age < NEVER) { cell.age = min(NEVER, cell.age + dt); }
          if (cell.age >= NEVER) { cell = emptyCell(); provenance = 0u; }
        }
        writeCell(index, cell);
        targetProvenance[index] = provenance;
      `
    });
  }

  private addObservations(
    graph: StageGraph, sources: readonly DynamicOccupancyObservation[], observed: Column<'float32'>,
    observedMask: Column<'uint32'>
  ): void {
    addKernel(graph, {
      id: 'clear-occupancy-observations',
      invocationCount: MAP_CELLS,
      bindings: [['observed', observed, 'write'], ['mask', observedMask, 'write']],
      body: /* wgsl */ `
        for (var word = 0u; word < ${OBS_WORDS}u; word++) { observed[index * ${OBS_WORDS}u + word] = 0.0; }
        mask[index] = 0u;
      `
    });
    const {directHitEnabled, directHitMinimumLogOdds, directHitMinimumReturns, directHitMinimumAdjacentCells}
      = this.settings;
    for (const [sourceIndex, {kind, map, directRayCast}] of sources.entries()) {
      const direct = directHitEnabled && directRayCast;
      const checkAdjacent = direct && directHitMinimumAdjacentCells > 0;
      const count = direct ? map.returnCount : undefined;
      const bindings: KernelBinding[] = [
        ['odds', map.logOdds], ['valid', map.validity], ['frame', this.parameters],
        ['observed', observed, 'write'], ['mask', observedMask, 'write']
      ];
      if (count) bindings.push(['returns', count]);
      addKernel(graph, {
        id: `add-occupancy-observation-${sourceIndex}`,
        invocationCount: MAP_CELLS,
        bindings,
        declarations: checkAdjacent ? GRID_WGSL + /* wgsl */ `
          fn hasAdjacentHits(index: u32) -> bool {
            let centre = vec2i(pixel(index));
            var supported = 0u;
            for (var dy = -1; dy <= 1; dy++) {
              for (var dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) { continue; }
                let p = centre + vec2i(dx, dy);
                if (inGrid(p)) {
                  let cell = rowAt(p);
                  supported += u32(returns[cell] > 0u && valid[cell] != 0u && odds[cell] > 0);
                }
              }
            }
            return supported >= ${directHitMinimumAdjacentCells}u;
          }
        ` : undefined,
        body: /* wgsl */ `
          let weight = frame[${FRAME_WORDS + sourceIndex}u];
          if (valid[index] == 0u || weight <= 0.0) { return; }
          let value = weight * f32(clamp(odds[index], -32768, 32768)) / 1024.0;
          let base = index * ${OBS_WORDS}u;
          observed[base] += value;
          observed[base + ${SOURCE_KIND[kind] + 1}u] += abs(value);
          mask[index] |= (1u << ${sourceIndex}u);
          ${direct ? /* wgsl */ `
            if (value >= ${floatLiteral(directHitMinimumLogOdds)}
                ${count ? `&& returns[index] >= ${directHitMinimumReturns}u` : ''}
                ${checkAdjacent ? '&& hasAdjacentHits(index)' : ''}) {
              observed[base + ${DIRECT_HIT_WORD}u] = max(observed[base + ${DIRECT_HIT_WORD}u], value);
            }
          ` : ''}
        `
      });
    }
  }

  private addPrediction(
    graph: StageGraph, resampled: Column<'float32'>, resampledProvenance: Column<'uint32'>,
    moments: Column<'uint32'>, observed: Column<'float32'>, observedMask: Column<'uint32'>,
    history: Column<'float32'>
  ): void {
    addKernel(graph, {
      id: 'clear-occupancy-advection',
      invocationCount: moments.length,
      bindings: [['moments', moments, 'write']],
      body: 'moments[index] = 0u;'
    });
    const packing = /* wgsl */ `
      const WORDS = ${ACCUMULATOR_WORDS}u;
      const SCALE = ${MASS_SCALE}.0;
      const SECOND_SCALE = MAX_VAR + MAX_SPEED * MAX_SPEED;
      const FRACTION = ${MOMENT_FRACTION}.0;
      const AGE_WORD = 11u;
    `;
    addKernel(graph, {
      id: 'advect-dynamic-occupancy',
      invocationCount: MAP_CELLS,
      bindings: [['resampled', resampled], ['frame', this.parameters], ['moments', moments, 'atomic']],
      declarations: this.stateWGSL() + cellAccess('resampled') + packing + /* wgsl */ `
        fn addFineMoment(word: u32, value: f32) {
          let magnitude = u32(round(abs(value) * FRACTION));
          if (magnitude == 0u) { return; }
          let negative = value < 0.0;
          let low = select(magnitude, 0u - magnitude, negative);
          let before = atomicAdd(&moments[word], low);
          let carry = u32(before + low < before);
          // The high word adds the sign extension and the carry from the low word.
          atomicAdd(&moments[word + 1u], select(0u, 0xffffffffu, negative) + carry);
        }
      `,
      body: /* wgsl */ `
        let source = readCell(index);
        if (source.odds <= 0.0 || !isDynamic(source)) { return; }
        let landing = pixel(index) + source.velocity * (frame[4] / CELL_SIZE);
        if (!intersectsGrid(landing)) { return; }
        let corner = vec2i(floor(landing));
        let fraction = fract(landing);
        let velocity = source.velocity / MAX_SPEED;
        let second = min(vec2f(1.0), secondMoment(source) / SECOND_SCALE);
        // Prefer the freshest contributor, in centiseconds. The low 16 bits identify the cell.
        let ageCode = 65535u - u32(min(65534.0, round(source.age * 100.0)));
        let metadata = (ageCode << 16u) | index;
        for (var tap = 0u; tap < 4u; tap++) {
          let offset = tapOffset(tap);
          let p = corner + offset;
          if (!inGrid(p)) { continue; }
          let weight = tapWeight(offset, fraction);
          if (weight <= 0.0) { continue; }
          let mass = round(weight * source.odds / MAX_ODDS * SCALE);
          let dst = rowAt(p) * WORDS;
          if (mass > 0.0) {
            atomicAdd(&moments[dst], u32(mass));
            addFineMoment(dst + 1u, mass * velocity.x);
            addFineMoment(dst + 3u, mass * velocity.y);
            addFineMoment(dst + 5u, mass * second.x);
            addFineMoment(dst + 7u, mass * second.y);
            atomicMax(&moments[dst + AGE_WORD], metadata);
          }
          // Velocity evidence moves in proportion to the tap's share of the source mass.
          addFineMoment(dst + 9u, weight * (source.evidence.w / EVIDENCE_CAP) * SCALE);
        }
      `
    });
    addKernel(graph, {
      id: 'assimilate-occupancy-observations',
      invocationCount: MAP_CELLS,
      bindings: [
        ['resampled', resampled], ['priorProvenance', resampledProvenance], ['moments', moments],
        ['observed', observed], ['mask', observedMask],
        ['history', history, 'write'], ['provenance', this.provenance, 'write']
      ],
      declarations: this.stateWGSL() + cellAccess('resampled', 'history') + packing + /* wgsl */ `
        fn fineMoment(word: u32) -> f32 {
          let low = moments[word];
          let high = moments[word + 1u];
          let negative = (high & 0x80000000u) != 0u;
          // Decode magnitude before the sign to avoid cancellation for small negative sums.
          let magnitudeLow = select(low, 0u - low, negative);
          let magnitudeHigh = select(high, 0u - high - u32(low != 0u), negative);
          let magnitude = f32(magnitudeHigh) * FRACTION + f32(magnitudeLow) / FRACTION;
          return select(magnitude, -magnitude, negative);
        }
      `,
      body: /* wgsl */ `
        var cell = readCell(index);
        let word = index * WORDS;
        let moved = f32(moments[word]);
        let stays = cell.odds <= 0.0 || !isDynamic(cell);
        let retainedOdds = select(0.0, cell.odds, stays);
        let retained = max(0.0, retainedOdds);
        let incoming = moved * (MAX_ODDS / SCALE);
        let total = retained + incoming;
        var sources = priorProvenance[index];
        cell.evidence.w = min(EVIDENCE_CAP, select(0.0, cell.evidence.w, stays) +
          fineMoment(word + 9u) * (EVIDENCE_CAP / SCALE));
        if (moved > 0.0) {
          let donor = moments[word + AGE_WORD] & 65535u;
          let transported = readCell(donor);
          if (transported.age < cell.age || !stays || cell.odds == 0.0) {
            cell.age = transported.age;
            sources = priorProvenance[donor];
          }
          let momentum = vec2f(fineMoment(word + 1u), fineMoment(word + 3u)) * (MAX_SPEED * MAX_ODDS / SCALE);
          let second = vec2f(fineMoment(word + 5u), fineMoment(word + 7u)) * (SECOND_SCALE * MAX_ODDS / SCALE);
          let velocity = limitSpeed((retained * cell.velocity + momentum) / total);
          cell.variance = clamp((retained * secondMoment(cell) + second) / total - velocity * velocity,
            vec2f(ROUND_OFF_VAR), vec2f(MAX_VAR));
          cell.velocity = velocity;
        } else if (retained <= 0.0) {
          cell = resetVelocity(cell);
        }
        let base = index * OBS_WORDS;
        // A strong direct endpoint can enter space swept free for many frames. Cap the
        // opposing history before adding this frame, including any current free ray votes.
        let directHit = observed[base + ${DIRECT_HIT_WORD}u] >= ${floatLiteral(this.settings.directHitMinimumLogOdds)};
        let prior = select(retainedOdds, max(retainedOdds, -${floatLiteral(this.settings.directHitFreePriorLimit)}),
          directHit);
        cell.odds = clamp(prior + incoming + observed[base], -MAX_ODDS, MAX_ODDS);
        if (cell.odds <= 0.0) { cell = resetVelocity(cell); }
        if (mask[index] != 0u) {
          cell.age = 0.0;
          sources = mask[index];
          cell.evidence = min(vec4f(EVIDENCE_CAP), cell.evidence +
            vec4f(observed[base + 1u], observed[base + 2u], observed[base + 3u], 0.0));
        }
        writeCell(index, cell);
        provenance[index] = sources;
      `
    });
  }

  private addVelocityMatching(
    graph: StageGraph, clear: StageGraph, history: Column<'float32'>, observed: Column<'float32'>,
    observedMask: Column<'uint32'>
  ): void {
    const column = this.resources.column.bind(this.resources);
    const current = column('occupancy-flow-current', 'float32', MAP_CELLS);
    const historyObserved = column('occupancy-flow-history', 'float32', MAP_CELLS);
    const historyValid = column('occupancy-flow-history-valid', 'uint32', MAP_CELLS);
    const previous = column('occupancy-flow-previous', 'float32', MAP_CELLS);
    const previousValid = column('occupancy-flow-previous-valid', 'uint32', MAP_CELLS);
    const measurement = column('occupancy-flow-measurement', 'float32x4', MAP_CELLS);
    addKernel(clear, {
      id: 'clear-occupancy-flow-history',
      invocationCount: MAP_CELLS,
      bindings: [['historyValid', historyValid, 'write']],
      body: 'historyValid[index] = 0u;'
    });
    addKernel(graph, {
      id: 'make-occupancy-flow-raster',
      invocationCount: MAP_CELLS,
      bindings: [['observed', observed], ['current', current, 'write']],
      body: `current[index] = clamp(observed[index * ${OBS_WORDS}u] / 2.0, 0.0, 1.0);`
    });
    graph.add(new GPURasterReprojection({
      id: 'warp-previous-occupancy-observation',
      sourceGrid: MAP_GRID,
      destinationGrid: MAP_GRID,
      parameters: graph.view(this.reprojectionParameters!),
      input: rasterBand('prior-occupancy-observation', graph.view(historyObserved), graph.view(historyValid)),
      method: 'bilinear',
      noDataPolicy: 'renormalize',
      output: {values: graph.view(previous), validity: graph.view(previousValid)}
    }));
    const priorBand = rasterBand('warped-prior-occupancy', graph.view(previous), graph.view(previousValid));
    const currentBand = rasterBand('current-occupancy', graph.view(current), graph.view(observedMask));
    const addFlow = (name: string, reference: typeof priorBand, moving: typeof priorBand) => {
      const displacement = column(`${name}-pixels`, 'float32x2', MAP_CELLS);
      const valid = column(`${name}-validity`, 'uint32', MAP_CELLS);
      const confidence = column(`${name}-confidence`, 'float32', MAP_CELLS);
      const status = (field: string) => graph.view(column(`${name}-${field}`, 'uint32', 1));
      graph.add(new GPURasterDenseDisplacement({
        id: name,
        grid: MAP_GRID,
        reference,
        moving,
        radius: 4,
        maximumIterations: 7,
        maximumPyramidLevels: 3,
        output: {
          pixelDisplacement: graph.view(displacement),
          worldDisplacement: graph.view(column(`${name}-world`, 'float32x2', MAP_CELLS)),
          confidence: graph.view(confidence),
          validity: graph.view(valid),
          status: {
            iterationCount: status('iterations'), iterationLimitReached: status('iteration-limit'),
            converged: status('converged')
          }
        }
      }));
      return {displacement, valid, confidence};
    };
    const backward = addFlow('occupancy-lk-backward', currentBand, priorBand);
    const forward = addFlow('occupancy-lk-forward', priorBand, currentBand);
    const {flowNoise, flowMinimumConfidence, flowConsistencyPixels} = this.settings;
    addKernel(graph, {
      id: 'measure-occupancy-lk-velocity',
      invocationCount: MAP_CELLS,
      bindings: [
        ['backward', backward.displacement], ['backwardValid', backward.valid], ['confidence', backward.confidence],
        ['forward', forward.displacement], ['forwardValid', forward.valid], ['previous', previous],
        ['frame', this.parameters], ['measurement', measurement, 'write']
      ],
      declarations: this.stateWGSL(),
      body: /* wgsl */ `
        let word = 4u * index;
        measurement[word + 3u] = 0.0;
        if (frame[5] != 0.0 || backwardValid[index] == 0u ||
            confidence[index] <= ${floatLiteral(flowMinimumConfidence)}) { return; }
        let back = vec2f(backward[2u * index + 1u], backward[2u * index]);
        let measured = -back * frame[6];
        if (!(length(measured) <= MAX_SPEED)) { return; }
        let landing = pixel(index) + back;
        if (any(landing < vec2f(0.0)) || any(landing > vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)))) { return; }
        let corner = vec2i(floor(landing));
        let fraction = fract(landing);
        var reverse = vec2f(0.0);
        var priorSignal = 0.0;
        for (var tap = 0u; tap < 4u; tap++) {
          let offset = tapOffset(tap);
          let w = tapWeight(offset, fraction);
          if (w <= 0.0) { continue; }
          let p = corner + offset;
          if (!inGrid(p)) { return; }
          let i = rowAt(p);
          if (forwardValid[i] == 0u) { return; }
          reverse += w * vec2f(forward[2u * i + 1u], forward[2u * i]);
          priorSignal += w * previous[i];
        }
        if (priorSignal < ${FLOW_MINIMUM_SIGNAL} ||
            !(length(back + reverse) <= ${floatLiteral(flowConsistencyPixels)} + 0.05 * length(back))) { return; }
        let noise = R_FLOOR + min(100.0 * MAX_VAR, ${floatLiteral(flowNoise)} * frame[6] * frame[6] /
          max(1e-9, confidence[index]));
        measurement[word] = measured.x;
        measurement[word + 1u] = measured.y;
        measurement[word + 2u] = noise;
        measurement[word + 3u] = 1.0;
      `
    });
    const confirmed = addOccupancyFlowPersistence(graph, clear, this.resources, {
      measurement, current, historyValid, frame: this.parameters,
      tolerance: this.settings.flowPersistenceTolerance
    });
    addKernel(graph, {
      id: 'correct-occupancy-lk-velocity',
      invocationCount: MAP_CELLS,
      bindings: [['measurement', measurement], ['confirmed', confirmed], ['history', history, 'write']],
      declarations: this.stateWGSL() + cellAccess('history', 'history'),
      body: /* wgsl */ `
        if (confirmed[index] == 0u) { return; }
        let cell = readCell(index);
        if (cell.odds < UNKNOWN_ODDS) { return; }
        let word = 4u * index;
        let measured = vec2f(measurement[word], measurement[word + 1u]);
        let corrected = select(vec2f(0.0), measured, length(measured) > ${floatLiteral(this.settings.minimumSpeed)});
        writeCell(index, correct(cell, corrected, measurement[word + 2u]));
      `
    });
    addKernel(graph, {
      id: 'retain-occupancy-flow-observation',
      invocationCount: MAP_CELLS,
      bindings: [
        ['current', current], ['observedMask', observedMask],
        ['historyObserved', historyObserved, 'write'], ['historyValid', historyValid, 'write']
      ],
      body: /* wgsl */ `
        historyObserved[index] = current[index];
        historyValid[index] = u32(observedMask[index] != 0u);
      `
    });
  }

  private addExternalVelocity(
    graph: StageGraph, history: Column<'float32'>, evidence: DynamicOccupancyVelocityEvidence
  ): void {
    addKernel(graph, {
      id: 'correct-occupancy-external-velocity',
      invocationCount: MAP_CELLS,
      bindings: [
        ['measurement', evidence.velocity], ['variance', evidence.variance], ['valid', evidence.validity],
        ['history', history, 'write']
      ],
      declarations: this.stateWGSL() + cellAccess('history', 'history'),
      body: /* wgsl */ `
        if (valid[index] == 0u) { return; }
        let cell = readCell(index);
        if (cell.odds < UNKNOWN_ODDS) { return; }
        let v = vec2f(measurement[2u * index], measurement[2u * index + 1u]);
        let r = variance[index];
        if (!(length(v) <= MAX_SPEED && r >= 0.0 && r <= 3.402823e38)) { return; }
        writeCell(index, correct(cell, v, r));
      `
    });
  }

  private addPublish(graph: StageGraph, history: Column<'float32'>): void {
    addKernel(graph, {
      id: 'publish-occupancy-map',
      invocationCount: MAP_CELLS,
      bindings: [
        ['history', history], ['odds', this.logOdds, 'write'],
        ['valid', this.validity, 'write'], ['state', this.state, 'write']
      ],
      declarations: this.stateWGSL() + cellAccess('history'),
      body: /* wgsl */ `
        let cell = readCell(index);
        let known = cell.age < NEVER && abs(cell.odds) >= UNKNOWN_ODDS;
        let occupied = select(2u, 3u, isDynamic(cell));
        odds[index] = i32(round(cell.odds * 1024.0));
        valid[index] = u32(known);
        state[index] = select(0u, select(1u, occupied, cell.odds > 0.0), known);
      `
    });
    addKernel(graph, {
      id: 'publish-occupancy-motion-and-confidence',
      invocationCount: MAP_CELLS,
      bindings: [
        ['history', history], ['velocity', this.velocity, 'write'], ['variance', this.velocityVariance, 'write'],
        ['age', this.age, 'write'], ['evidence', this.evidence, 'write']
      ],
      declarations: this.stateWGSL() + cellAccess('history'),
      body: /* wgsl */ `
        let cell = readCell(index);
        velocity[2u * index] = cell.velocity.x;
        velocity[2u * index + 1u] = cell.velocity.y;
        variance[2u * index] = cell.variance.x;
        variance[2u * index + 1u] = cell.variance.y;
        age[index] = cell.age;
        for (var j = 0u; j < 4u; j++) { evidence[4u * index + j] = cell.evidence[j]; }
      `
    });
  }

  private addForecast(graph: StageGraph, history: Column<'float32'>): void {
    const mass = this.resources.column('occupancy-forecast-mass', 'uint32', FORECAST_WORDS * this.forecast.length);
    const forecastWGSL = this.stateWGSL() + cellAccess('history') + /* wgsl */ `
      const SCALE = ${MASS_SCALE}.0;
      const WORDS = ${FORECAST_WORDS}u;
      fn probability(odds: f32) -> f32 { return 1.0 / (1.0 + exp(-odds)); }
    `;
    addKernel(graph, {
      id: 'clear-occupancy-forecast-mass',
      invocationCount: mass.length,
      bindings: [['mass', mass, 'write']],
      body: 'mass[index] = 0u;'
    });
    const bindings: KernelBinding[] = [['history', history], ['state', this.state]];
    addKernel(graph, {
      id: 'advect-occupancy-forecast',
      invocationCount: this.forecast.length,
      bindings: [...bindings, ['mass', mass, 'atomic']],
      declarations: forecastWGSL + `
        const HORIZONS = array<f32, ${this.horizons.length}>(${this.horizons.map(floatLiteral).join(', ')});
      `,
      body: /* wgsl */ `
        let source = index % CELLS;
        if (state[source] < 2u) { return; }
        let cell = readCell(source);
        let horizon = index / CELLS;
        let motion = select(vec2f(0.0), cell.velocity, state[source] == 3u);
        let landing = pixel(source) + motion * (HORIZONS[horizon] / CELL_SIZE);
        if (!intersectsGrid(landing)) { return; }
        let corner = vec2i(floor(landing));
        let fraction = fract(landing);
        let occupied = probability(cell.odds);
        for (var tap = 0u; tap < 4u; tap++) {
          let offset = tapOffset(tap);
          let p = corner + offset;
          if (inGrid(p)) {
            let coverage = round(tapWeight(offset, fraction) * SCALE);
            let word = WORDS * (horizon * CELLS + rowAt(p));
            atomicAdd(&mass[word], u32(coverage));
            atomicAdd(&mass[word + 1u], u32(round(coverage * occupied)));
          }
        }
      `
    });
    addKernel(graph, {
      id: 'publish-occupancy-forecast',
      invocationCount: this.forecast.length,
      bindings: [...bindings, ['mass', mass], ['forecast', this.forecast, 'write']],
      declarations: forecastWGSL,
      body: /* wgsl */ `
        let source = index % CELLS;
        let empty = select(0.5, probability(readCell(source).odds), state[source] == 1u);
        let coverage = f32(mass[WORDS * index]);
        let occupied = f32(mass[WORDS * index + 1u]) / max(1.0, coverage);
        forecast[index] = mix(empty, occupied, min(1.0, coverage / SCALE));
      `
    });
  }
}

/**
 * Qualifies candidate matches and confirms them against the previous sweep. Kept as a
 * graph builder so the persistence regression can supply deterministic LK candidates.
 * Each measurement is [vx, vy, noise, valid]. Qualification replaces valid with the
 * raw previous cell index plus one, or zero for an unsupported landing.
 * @internal
 */
export function addOccupancyFlowPersistence(
  graph: StageGraph,
  clear: StageGraph,
  resources: GPUResources,
  inputs: {
    measurement: Column<'float32x4'>;
    current: Column<'float32'>;
    historyValid: Column<'uint32'>;
    frame: Column<'float32'>;
    tolerance: number;
  }
): Column<'uint32'> {
  const {measurement, current, historyValid, frame, tolerance} = inputs;
  const prior = resources.column('occupancy-flow-prior-measurement', 'float32x4', MAP_CELLS);
  const confirmed = resources.column('occupancy-flow-confirmed', 'uint32', MAP_CELLS);
  addKernel(clear, {
    id: 'clear-occupancy-flow-persistence',
    invocationCount: MAP_CELLS,
    bindings: [['prior', prior, 'write'], ['confirmed', confirmed, 'write']],
    body: 'prior[4u * index + 3u] = 0.0; confirmed[index] = 0u;'
  });
  addKernel(graph, {
    id: 'qualify-occupancy-flow-landing',
    invocationCount: MAP_CELLS,
    bindings: [['measurement', measurement, 'write'], ['current', current], ['frame', frame], ['historyValid', historyValid]],
    declarations: GRID_WGSL,
    body: /* wgsl */ `
      let word = 4u * index;
      let valid = measurement[word + 3u] != 0.0;
      measurement[word + 3u] = 0.0;
      if (!valid || current[index] < ${FLOW_MINIMUM_SIGNAL}) { return; }
      let measured = vec2f(measurement[word], measurement[word + 1u]);
      let landing = (pixel(index) + 0.5) * CELL_SIZE + MINIMUM - measured * frame[4];
      let c = frame[0];
      let s = frame[1];
      let previous = vec2f(c * landing.x - s * landing.y, s * landing.x + c * landing.y)
        + vec2f(frame[2], frame[3]);
      let pixelBefore = (previous - MINIMUM) / CELL_SIZE - 0.5;
      let p = vec2i(floor(pixelBefore + 0.5));
      if (!inGrid(p)) { return; }
      // Renormalisation in the reprojection preserves partial ray coverage at edges.
      // Require at least half of the raw interpolation support for a candidate to persist.
      let corner = vec2i(floor(pixelBefore));
      let fraction = fract(pixelBefore);
      var support = 0.0;
      for (var tap = 0u; tap < 4u; tap++) {
        let offset = tapOffset(tap);
        let q = corner + offset;
        if (inGrid(q) && historyValid[rowAt(q)] != 0u) {
          support += tapWeight(offset, fraction);
        }
      }
      if (support >= 0.5) { measurement[word + 3u] = f32(rowAt(p) + 1u); }
    `
  });
  addKernel(graph, {
    id: 'confirm-occupancy-lk-velocity',
    invocationCount: MAP_CELLS,
    bindings: [['measurement', measurement], ['prior', prior], ['frame', frame], ['confirmed', confirmed, 'write']],
    body: /* wgsl */ `
      confirmed[index] = 0u;
      let word = 4u * index;
      let landing = u32(measurement[word + 3u]);
      if (landing == 0u) { return; }
      let old = 4u * (landing - 1u);
      if (prior[old + 3u] == 0.0) { return; }
      let c = frame[0];
      let s = frame[1];
      let v = vec2f(prior[old], prior[old + 1u]);
      let previous = vec2f(c * v.x + s * v.y, -s * v.x + c * v.y);
      let measured = vec2f(measurement[word], measurement[word + 1u]);
      confirmed[index] = u32(length(measured - previous) <= ${floatLiteral(tolerance)} + 0.15 * length(measured));
    `
  });
  addKernel(graph, {
    id: 'retain-qualified-occupancy-flow',
    invocationCount: MAP_CELLS,
    bindings: [['measurement', measurement], ['prior', prior, 'write']],
    body: /* wgsl */ `
      let word = 4u * index;
      prior[word] = measurement[word];
      prior[word + 1u] = measurement[word + 1u];
      prior[word + 3u] = measurement[word + 3u];
    `
  });
  return confirmed;
}

/** Packed fields share a binding. Generate accessors with static storage binding names for WGSL. */
function cellAccess(read?: string, write?: string): string {
  const loads = read ? /* wgsl */ `
    fn readCell(index: u32) -> Cell {
      let i = index * STATE_WORDS;
      return Cell(${read}[i], vec2f(${read}[i + 1u], ${read}[i + 2u]),
        vec2f(${read}[i + 3u], ${read}[i + 4u]), ${read}[i + 5u],
        vec4f(${read}[i + 6u], ${read}[i + 7u], ${read}[i + 8u], ${read}[i + 9u]));
    }
  ` : '';
  const stores = write ? /* wgsl */ `
    fn writeCell(index: u32, cell: Cell) {
      let i = index * STATE_WORDS;
      ${write}[i] = cell.odds;
      ${write}[i + 1u] = cell.velocity.x;
      ${write}[i + 2u] = cell.velocity.y;
      ${write}[i + 3u] = cell.variance.x;
      ${write}[i + 4u] = cell.variance.y;
      ${write}[i + 5u] = cell.age;
      for (var kind = 0u; kind < 4u; kind++) { ${write}[i + 6u + kind] = cell.evidence[kind]; }
    }
  ` : '';
  return loads + stores;
}

function validateSettings(settings: DynamicOccupancySettings): void {
  for (const [name, value] of Object.entries(settings)) {
    if (typeof value === 'number' && (!Number.isFinite(value) || value < 0 || value > 1e6)) {
      throw new Error(`Dynamic occupancy setting ${name} must be finite and in [0, 1e6]`);
    }
  }
  const {occupancyTau, evidenceTau, maximumLogOdds, unknownLogOdds, minimumSpeed, maximumSpeed,
    initialVariance, maximumVariance, velocityVarianceFloor, directHitMinimumLogOdds, directHitFreePriorLimit,
    directHitMinimumReturns, directHitMinimumAdjacentCells, horizons} = settings;
  if (occupancyTau < 1e-6 || evidenceTau < 1e-6 || maximumLogOdds > 32 ||
      unknownLogOdds < 1 / 1024 || unknownLogOdds > maximumLogOdds || minimumSpeed >= maximumSpeed ||
      directHitMinimumLogOdds < 1 / 1024 ||
      (settings.directHitEnabled && directHitFreePriorLimit > maximumLogOdds) ||
      !Number.isInteger(directHitMinimumReturns) || directHitMinimumReturns < 1 ||
      !Number.isInteger(directHitMinimumAdjacentCells) || directHitMinimumAdjacentCells > 8 ||
      velocityVarianceFloor < 1e-5 || initialVariance < velocityVarianceFloor ||
      maximumVariance < initialVariance || horizons.length < 1 || horizons.length > 16 ||
      horizons.some((h, i) => !Number.isFinite(h) || h <= 0 || h > 1e6 || (i > 0 && h <= horizons[i - 1]))) {
    throw new Error('Dynamic occupancy settings have incompatible bounds, time constants or horizons');
  }
}
