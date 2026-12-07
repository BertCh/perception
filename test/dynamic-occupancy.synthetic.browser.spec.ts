// The CPU oracle below uses float64 and direct bilinear accumulation, without GPU packing.
// Known velocity measurements isolate the state update. A separate test exercises toolkit LK.

import {describe, expect, it} from 'vitest';
import type {Pose} from '../src/argoverse/log';
import {GPUResources, StageGraph} from '../src/gpu/resources';
import {MAP, MAP_CELLS} from '../src/perception/birds-eye-map';
import {POINT_CAPACITY} from '../src/perception/pipeline';
import {
  addOccupancyFlowPersistence, DYNAMIC_OCCUPANCY_DEFAULTS, DynamicOccupancyStage,
  type DynamicOccupancySettings, type DynamicOccupancySnapshot
} from '../src/stages/dynamic-occupancy';
import {DYNAMIC_OCCUPANCY_LIDAR_BATCH_RAYS, DynamicOccupancyLidar} from '../src/stages/dynamic-occupancy-lidar';
import {getStep, identityPose, invertPose} from '../src/stages/odometry-trajectory';
import {collectGPUErrors, createTestDevice, readFloats, readSignedWords, readWords} from './support/gpu';

const SIZE = MAP.cellSize;
const NEVER = 1e9;
type XY = readonly [number, number];
type OracleCell = {
  odds: number; vx: number; vy: number; px: number; py: number;
  age: number; sources: number; evidence: number[];
};
type Sample = {odds: Int32Array; valid: Uint32Array; weight: number};

function pose(x: number, y: number, yaw: number): Pose {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return Float64Array.of(c, -s, 0, x, s, c, 0, y, 0, 0, 1, 0);
}

function at(x: number, y: number): number {
  return Math.floor((y - MAP.minimum) / SIZE) * MAP.width + Math.floor((x - MAP.minimum) / SIZE);
}

function position(index: number): XY {
  return [
    MAP.minimum + (index % MAP.width + 0.5) * SIZE,
    MAP.minimum + (Math.floor(index / MAP.width) + 0.5) * SIZE
  ];
}

function transform(point: XY, p: Pose): XY {
  return [p[0] * point[0] + p[1] * point[1] + p[3], p[4] * point[0] + p[5] * point[1] + p[7]];
}

function visitTaps(point: XY, visit: (index: number, weight: number) => void): void {
  const [x, y] = point.map(m => (m - MAP.minimum) / SIZE - 0.5);
  for (let row = Math.floor(y); row <= Math.floor(y) + 1; row++) {
    for (let column = Math.floor(x); column <= Math.floor(x) + 1; column++) {
      if (row < 0 || row >= MAP.height || column < 0 || column >= MAP.width) continue;
      const weight = (1 - Math.abs(row - y)) * (1 - Math.abs(column - x));
      if (weight > 0) visit(row * MAP.width + column, weight);
    }
  }
}

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));
const probability = (odds: number) => 1 / (1 + Math.exp(-odds));

class OccupancyOracle {
  cells: OracleCell[];
  state = new Uint32Array(MAP_CELLS);
  forecast: Float64Array;
  private settings: DynamicOccupancySettings;

  constructor(settings: DynamicOccupancySettings) {
    this.settings = settings;
    this.cells = Array.from({length: MAP_CELLS}, () => this.empty());
    this.forecast = new Float64Array(settings.horizons.length * MAP_CELLS).fill(0.5);
  }

  private empty(): OracleCell {
    return {odds: 0, vx: 0, vy: 0, px: this.settings.initialVariance, py: this.settings.initialVariance,
      age: NEVER, sources: 0, evidence: [0, 0, 0, 0]};
  }

  private dynamic(cell: OracleCell): boolean {
    const {vx, vy, px, py} = cell;
    return Math.hypot(vx, vy) > this.settings.minimumSpeed &&
      vx * vx / px + vy * vy / py > this.settings.motionGate;
  }

  update(dt: number, step: Pose, observations: Sample[], measurements: Map<number, XY>, variance: number): void {
    const k = this.settings;
    const c = step[0];
    const s = step[4];
    const fixed = this.cells.map((_, index) => {
      const result = this.empty();
      let bestWeight = 0;
      let weight = 0;
      let mx = 0;
      let my = 0;
      let ex2 = 0;
      let ey2 = 0;
      visitTaps(transform(position(index), step), (source, tap) => {
        const old = this.cells[source];
        result.odds += tap * old.odds;
        for (let i = 0; i < 4; i++) result.evidence[i] += tap * old.evidence[i];
        if (old.age < NEVER && tap > bestWeight) {
          bestWeight = tap;
          result.age = old.age + dt;
          result.sources = old.sources;
        }
        const mass = tap * Math.max(old.odds, 0);
        const vx = c * old.vx + s * old.vy;
        const vy = -s * old.vx + c * old.vy;
        weight += mass;
        mx += mass * vx;
        my += mass * vy;
        ex2 += mass * (vx * vx + c * c * old.px + s * s * old.py);
        ey2 += mass * (vy * vy + c * c * old.py + s * s * old.px);
      });
      if (weight > 0 && result.odds > 0) {
        result.vx = mx / weight;
        result.vy = my / weight;
        const process = (dt * k.accelerationNoise) ** 2;
        result.px = clamp(ex2 / weight - result.vx ** 2 + process, 1e-5, k.maximumVariance);
        result.py = clamp(ey2 / weight - result.vy ** 2 + process, 1e-5, k.maximumVariance);
      }
      result.odds *= Math.exp(-dt / k.occupancyTau);
      result.evidence = result.evidence.map(e => e * Math.exp(-dt / k.evidenceTau));
      return result;
    });

    const advection = new Map<number, {source: number; mass: number}[]>();
    const motionEvidence = new Float64Array(MAP_CELLS);
    const moves = fixed.map(cell => cell.odds > 0 && this.dynamic(cell));
    for (const [source, cell] of fixed.entries()) {
      if (!moves[source]) continue;
      const [x, y] = position(source);
      visitTaps([x + cell.vx * dt, y + cell.vy * dt], (destination, tap) => {
        const elements = advection.get(destination) ?? [];
        const mass = tap * cell.odds;
        motionEvidence[destination] += tap * cell.evidence[3];
        // Ignore taps the fixed-point transport cannot represent.
        if (mass < k.maximumLogOdds / (2 * 32768)) return;
        elements.push({source, mass});
        advection.set(destination, elements);
      });
    }

    this.cells = fixed.map((old, index) => {
      const result = {...old, evidence: [...old.evidence]};
      result.odds = moves[index] ? 0 : old.odds;
      result.evidence[3] = (moves[index] ? 0 : old.evidence[3]) + motionEvidence[index];
      const incoming = advection.get(index) ?? [];
      const occupied = [...incoming];
      if (result.odds > 0) occupied.push({source: index, mass: result.odds});
      let weight = 0, mx = 0, my = 0, xx = 0, yy = 0;
      for (const {source, mass} of occupied) {
        const cell = fixed[source];
        weight += mass;
        mx += mass * cell.vx;
        my += mass * cell.vy;
        xx += mass * (cell.vx ** 2 + cell.px);
        yy += mass * (cell.vy ** 2 + cell.py);
      }
      if (incoming.length) {
        const chosen = incoming.reduce((best, item) => {
          const age = (candidate: typeof item) => Math.min(65534, Math.round(fixed[candidate.source].age * 100));
          return age(item) < age(best) || (age(item) === age(best) && item.source > best.source) ? item : best;
        });
        const donor = fixed[chosen.source];
        if (donor.age < old.age || moves[index] || old.odds === 0) {
          result.age = donor.age;
          result.sources = donor.sources;
        }
        result.odds += incoming.reduce((sum, item) => sum + item.mass, 0);
      }
      let sourceMask = 0;
      for (const [source, observation] of observations.entries()) {
        if (!observation.valid[index] || !observation.weight) continue;
        const evidence = observation.odds[index] * observation.weight / 1024;
        result.odds += evidence;
        result.evidence[source] += Math.abs(evidence);
        sourceMask |= 1 << source;
      }
      if (sourceMask) {
        result.age = 0;
        result.sources = sourceMask;
      }
      result.odds = clamp(result.odds, -k.maximumLogOdds, k.maximumLogOdds);
      if (weight && result.odds > 0) {
        result.vx = mx / weight;
        result.vy = my / weight;
        result.px = clamp(xx / weight - result.vx ** 2, 1e-5, k.maximumVariance);
        result.py = clamp(yy / weight - result.vy ** 2, 1e-5, k.maximumVariance);
      } else {
        result.vx = result.vy = 0;
        result.px = result.py = k.initialVariance;
      }
      const measurement = measurements.get(index);
      if (measurement && result.odds >= k.unknownLogOdds) {
        const noise = Math.max(k.velocityVarianceFloor, variance);
        const gx = result.px / (result.px + noise);
        const gy = result.py / (result.py + noise);
        result.vx += gx * (measurement[0] - result.vx);
        result.vy += gy * (measurement[1] - result.vy);
        result.px *= 1 - gx;
        result.py *= 1 - gy;
        result.evidence[3] += 1 / noise;
      }
      return result;
    });

    for (const [index, cell] of this.cells.entries()) {
      this.state[index] = cell.age >= NEVER || Math.abs(cell.odds) < k.unknownLogOdds ? 0
        : cell.odds < 0 ? 1 : this.dynamic(cell) ? 3 : 2;
    }
    for (const [h, seconds] of k.horizons.entries()) {
      const start = h * MAP_CELLS;
      const coverage = new Float64Array(MAP_CELLS);
      const occupied = new Float64Array(MAP_CELLS);
      for (const [index, cell] of this.cells.entries()) {
        if (this.state[index] < 2) continue;
        const [x, y] = position(index);
        const dt = this.state[index] === 3 ? seconds : 0;
        visitTaps([x + dt * cell.vx, y + dt * cell.vy], (destination, tap) => {
          coverage[destination] += tap;
          occupied[destination] += tap * probability(cell.odds);
        });
      }
      for (const [index, cell] of this.cells.entries()) {
        const free = this.state[index] === 1 ? probability(cell.odds) : 0.5;
        const w = Math.min(1, coverage[index]);
        this.forecast[start + index] = w > 0
          ? (1 - w) * free + w * occupied[index] / coverage[index] : free;
      }
    }
  }
}

function compareWithOracle(gpu: DynamicOccupancySnapshot, oracle: OccupancyOracle): void {
  let maxOddsError = 0, maxVelocityError = 0, maxVarianceError = 0, maxForecastError = 0;
  let classificationDisagreements = 0, metadataDisagreements = 0, forecastDisagreements = 0;
  for (const [index, cell] of oracle.cells.entries()) {
    const oddsError = Math.abs(gpu.logOdds[index] / 1024 - cell.odds);
    maxOddsError = Math.max(maxOddsError, oddsError);
    if (gpu.state[index] !== oracle.state[index]) classificationDisagreements++;
    if (gpu.validity[index] !== Number(gpu.state[index] > 0)) classificationDisagreements++;
    // Near neutral odds, a change of one fixed-point unit can switch the velocity prior.
    if (cell.odds > 0.8) {
      maxVelocityError = Math.max(maxVelocityError,
        Math.hypot(gpu.velocity[2 * index] - cell.vx, gpu.velocity[2 * index + 1] - cell.vy));
      maxVarianceError = Math.max(maxVarianceError,
        Math.abs(gpu.velocityVariance[2 * index] - cell.px),
        Math.abs(gpu.velocityVariance[2 * index + 1] - cell.py));
    }
    // Directly observed cells have unambiguous ages and provenance. For transported cells,
    // centisecond ties and near-zero taps can select a different donor.
    if (cell.age === 0 && (gpu.age[index] !== 0 || gpu.provenance[index] !== cell.sources)) {
      metadataDisagreements++;
    }
    for (let source = 0; source < 4; source++) {
      if (Math.abs(gpu.evidence[4 * index + source] - cell.evidence[source]) > 0.12) {
        metadataDisagreements++;
      }
    }
  }
  for (const [index, p] of oracle.forecast.entries()) {
    const error = Math.abs(p - gpu.forecast[index]);
    maxForecastError = Math.max(maxForecastError, error);
    if (error > 0.02) forecastDisagreements++;
  }
  expect(maxOddsError).toBeLessThan(0.04);
  expect(maxVelocityError).toBeLessThan(0.06);
  expect(maxVarianceError).toBeLessThan(0.3);
  expect(maxForecastError).toBeLessThan(0.25);
  expect(forecastDisagreements).toBeLessThan(12);
  expect(classificationDisagreements).toBeLessThan(10);
  expect(metadataDisagreements).toBeLessThan(8);
}

function insideBox(x: number, y: number, time: number, velocity: XY = [2.5, 0]): boolean {
  return Math.abs(x - (4.25 + velocity[0] * time)) < 1.12 &&
    Math.abs(y - (-5.75 + velocity[1] * time)) < 1.12;
}
function insideWall(x: number, y: number): boolean {
  return x > -10.64 && x < -9.14 && y > 1.11 && y < 7.43;
}

describe('DynamicOccupancyStage', () => {
  it('matches float64 ego resampling, evidence fusion, prediction, decay and forecast', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let stage: DynamicOccupancyStage | undefined;
    try {
      const settings = {...DYNAMIC_OCCUPANCY_DEFAULTS, estimateVelocity: false,
        maximumSpeed: 12, initialVariance: 9, maximumVariance: 36};
      const oracle = new OccupancyOracle(settings);
      const snapshots: DynamicOccupancySnapshot[] = [];
      const expectedBoxVelocity: XY = [2.7, -0.6];
      const mapKinds = ['lidar', 'camera', 'learned'] as const;
      const errors = await collectGPUErrors(device, async () => {
        const observations = mapKinds.map(kind => ({
          id: kind, kind, map: {
            logOdds: resources.column(`${kind}-odds`, 'sint32', MAP_CELLS),
            validity: resources.column(`${kind}-validity`, 'uint32', MAP_CELLS)
          }
        }));
        const velocityEvidence = {
          velocity: resources.column('measured-velocity', 'float32x2', MAP_CELLS),
          variance: resources.column('measurement-variance', 'float32', MAP_CELLS),
          validity: resources.column('measurement-validity', 'uint32', MAP_CELLS)
        };
        const r = 0.2;
        velocityEvidence.variance.buffer.write(new Float32Array(MAP_CELLS).fill(r));
        stage = new DynamicOccupancyStage(device, {observations, velocityEvidence}, settings);
        let previous = identityPose();
        let last = 0;
        for (let frame = 0; frame < 10; frame++) {
          const seconds = frame === 9 ? 18 : frame * 0.2;
          const yaw = Math.min(frame, 8) * 0.013;
          const ego = pose(Math.min(frame, 8) * 0.17, Math.min(frame, 8) * -0.08, yaw);
          const step = getStep(previous, ego);
          const weights = [1, frame === 3 ? 0 : 0.4, 0.25];
          const samples = weights.map(weight => ({
            odds: new Int32Array(MAP_CELLS), valid: new Uint32Array(MAP_CELLS), weight
          }));
          const measured = new Float32Array(2 * MAP_CELLS);
          const measuredValid = new Uint32Array(MAP_CELLS);
          const readings = new Map<number, XY>();
          const v: XY = [
            Math.cos(yaw) * expectedBoxVelocity[0] + Math.sin(yaw) * expectedBoxVelocity[1],
            -Math.sin(yaw) * expectedBoxVelocity[0] + Math.cos(yaw) * expectedBoxVelocity[1]
          ];
          if (frame < 6) {
            for (let cell = 0; cell < MAP_CELLS; cell++) {
              const [x, y] = transform(position(cell), ego);
              const moving = insideBox(x, y, seconds, expectedBoxVelocity);
              if (moving || insideWall(x, y)) {
                samples[0].odds[cell] = 1536;
                samples[0].valid[cell] = 1;
                const measurement = moving ? v : [0, 0] as const;
                measured.set(measurement, 2 * cell);
                measuredValid[cell] = 1;
                readings.set(cell, measurement);
                samples[1].odds[cell] = moving ? 768 : 1024;
                samples[1].valid[cell] = 1;
              }
              if (x > 1.12 && x < 12.34 && y > -2.18 && y < 0.72) {
                samples[0].odds[cell] = -1024;
                samples[0].valid[cell] = 1;
                samples[2].odds[cell] = -512;
                samples[2].valid[cell] = 1;
              }
            }
          }
          for (const [index, observation] of observations.entries()) {
            observation.map.logOdds.buffer.write(samples[index].odds);
            observation.map.validity.buffer.write(samples[index].valid);
          }
          velocityEvidence.velocity.buffer.write(measured);
          velocityEvidence.validity.buffer.write(measuredValid);
          stage.update({seconds, currentToPrevious: step,
            weights: Object.fromEntries(mapKinds.map((kind, i) => [kind, weights[i]]))});
          oracle.update(seconds - last, step, samples, readings, r);
          const snapshot = await stage.readSnapshot();
          snapshots.push(snapshot);
          if (frame === 3) {
            // The old rounded moments pushed the transported prior below the 5.99 motion gate
            // here (5.905 versus 6.133), retaining about 0.25 nat in the wrong cell.
            const marginalDonor = 16428;
            expect(snapshot.logOdds[marginalDonor] / 1024).toBeCloseTo(oracle.cells[marginalDonor].odds, 2);
          }
          compareWithOracle(snapshot, oracle);
          if (frame === 5) {
            const datum = at(30, 30);
            expect(snapshot.validity[datum]).toBe(0);
            expect(snapshot.age[datum]).toBe(NEVER);
            const [bx, by] = position(at(6.25, -6.25));
            const boxCell = at(bx - ego[3], by - ego[7]);
            expect(snapshot.state[boxCell]).toBe(3);
            expect(snapshot.provenance[boxCell]).toBe(3);
            expect(snapshot.velocity[boxCell * 2]).toBeCloseTo(v[0], 1);
          }
          if (frame >= 6 && frame <= 8) {
            const wallCell = at(...transform([-9.9, 4.25], invertPose(ego)));
            expect(snapshot.state[wallCell]).toBe(2);
            expect(snapshot.age[wallCell]).toBeCloseTo(seconds - 1, 5);
            expect(snapshot.provenance[wallCell]).toBe(3);
          }
          previous = ego;
          last = seconds;
        }
        stage.update({seconds: -1, currentToPrevious: pose(1000, 1000, 0.3), reset: true});
        const restarted = await stage.readSnapshot();
        expect(restarted.age.every(value => value === NEVER)).toBe(true);
        stage.reset();
        const reset = await stage.readSnapshot();
        expect(reset.state.every(value => value === 0)).toBe(true);
        expect(reset.forecast.every(value => value === 0.5)).toBe(true);
        expect(reset.provenance.every(value => value === 0)).toBe(true);
        expect(reset.age.every(value => value === NEVER)).toBe(true);
      });
      expect(errors).toEqual([]);
      expect(snapshots.at(-1)?.state.every(value => value === 0)).toBe(true);
    } finally {
      stage?.destroy();
      resources.destroy();
      device.destroy();
    }
  });

  it('recovers a sparse moving LiDAR face entering saturated free space at 10 Hz', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let lidar: DynamicOccupancyLidar | undefined;
    let stage: DynamicOccupancyStage | undefined;
    const face = [3.25, 3.75, 4.25, 4.75];
    const cameraOnly = at(5.25, 0.25);
    const sequence: DynamicOccupancySnapshot[] = [];
    try {
      const errors = await collectGPUErrors(device, async () => {
        const points = resources.column('face-points', 'float32x3', 64);
        const pointCount = resources.column('face-point-count', 'uint32', 1);
        const camera = {
          logOdds: resources.column('face-camera-odds', 'sint32', MAP_CELLS),
          validity: resources.column('face-camera-valid', 'uint32', MAP_CELLS)
        };
        lidar = new DynamicOccupancyLidar(device, {points, pointCount}, {origin: [0.25, 0.25, 0.75]});
        stage = new DynamicOccupancyStage(device, {observations: [
          {id: 'direct', kind: 'lidar', directRayCast: true, map: lidar.map},
          {id: 'camera', kind: 'camera', map: camera}
        ]}, {estimateVelocity: false});
        const ground = new Float32Array(3 * points.length);
        for (let row = 0; row < points.length; row++) ground.set([12.25, 0.25, -0.25], 3 * row);
        points.buffer.write(ground);
        pointCount.buffer.write(Uint32Array.of(points.length));
        for (let sweep = 0; sweep < 6; sweep++) {
          lidar.run();
          stage.update({seconds: sweep * 0.1, currentToPrevious: identityPose()});
        }
        sequence.push(await stage.readSnapshot());
        const cameraOdds = new Int32Array(MAP_CELLS);
        const cameraValid = new Uint32Array(MAP_CELLS);
        cameraOdds[cameraOnly] = 4096;
        cameraValid[cameraOnly] = 1;
        camera.logOdds.buffer.write(cameraOdds);
        camera.validity.buffer.write(cameraValid);
        pointCount.buffer.write(Uint32Array.of(2));
        for (const [sweep, x] of face.entries()) {
          // Both sparse returns land in the same voxel and supply +1.75 nat before the prior.
          points.buffer.write(Float32Array.of(x, 0.25, 0.75, x, 0.375, 0.75));
          lidar.run();
          stage.update({seconds: (6 + sweep) * 0.1, currentToPrevious: identityPose()});
          sequence.push(await stage.readSnapshot());
          camera.validity.buffer.write(new Uint32Array(MAP_CELLS));
        }
      });
      expect(errors).toEqual([]);
      for (const [sweep, x] of face.entries()) {
        const cell = at(x, 0.25);
        expect(sequence[0].logOdds[cell]).toBe(-6144);
        expect(sequence[sweep + 1].logOdds[cell]).toBe(768);
        expect(sequence[sweep + 1].state[cell]).toBe(2);
      }
      expect(sequence[0].logOdds[cameraOnly]).toBe(-6144);
      expect(sequence[1].state[cameraOnly]).toBe(1);
    } finally {
      stage?.destroy();
      lidar?.destroy();
      resources.destroy();
      device.destroy();
    }
  });

  it('requires direct endpoints and adjacent hit evidence to relax the free prior', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let stage: DynamicOccupancyStage | undefined;
    try {
      const connected = at(2.25, 0.25);
      const isolated = at(5.25, 0.25);
      const single = at(8.25, 0.25);
      const contradicted = at(11.25, 0.25);
      // The next row starts far from the east edge. Its first cell cannot support the edge cell.
      const edge = at(47.75, 0.25);
      let snapshot: DynamicOccupancySnapshot | undefined;
      const errors = await collectGPUErrors(device, async () => {
        const map = {
          logOdds: resources.column('supported-hit-odds', 'sint32', MAP_CELLS),
          validity: resources.column('supported-hit-validity', 'uint32', MAP_CELLS),
          returnCount: resources.column('supported-hit-count', 'uint32', MAP_CELLS)
        };
        stage = new DynamicOccupancyStage(device, {observations: [
          {id: 'direct', kind: 'lidar', directRayCast: true, map}
        ]}, {estimateVelocity: false, directHitMinimumReturns: 2, directHitMinimumAdjacentCells: 1});
        const valid = new Uint32Array(MAP_CELLS).fill(1);
        const odds = new Int32Array(MAP_CELLS).fill(-6144);
        map.validity.buffer.write(valid);
        map.logOdds.buffer.write(odds);
        stage.update({seconds: 0, currentToPrevious: identityPose()});
        odds.fill(0);
        const count = new Uint32Array(MAP_CELLS);
        for (const cell of [connected, isolated, single, contradicted, edge]) {
          // Deliberately identical odds. Only the raw endpoint counts and neighbours differ.
          odds[cell] = 4096;
          count[cell] = cell === single ? 1 : 2;
        }
        for (const cell of [connected + 1, single + 1, contradicted + 1, edge + 1]) {
          odds[cell] = cell === contradicted + 1 ? -1024 : 896;
          count[cell] = 1;
        }
        map.logOdds.buffer.write(odds);
        map.returnCount.buffer.write(count);
        stage.update({seconds: 0.1, currentToPrevious: identityPose()});
        snapshot = await stage.readSnapshot();
      });
      expect(errors).toEqual([]);
      expect(snapshot!.logOdds[connected]).toBe(3072);
      expect(snapshot!.state[connected]).toBe(2);
      for (const cell of [isolated, single, contradicted, edge]) {
        expect(snapshot!.logOdds[cell]).toBeLessThan(0);
        expect(snapshot!.state[cell]).toBe(1);
      }
    } finally {
      stage?.destroy();
      resources.destroy();
      device.destroy();
    }
  });

  it('requires two qualified landings to confirm LK velocity', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    const actual: {qualified: boolean; confirmed: number}[] = [];
    try {
      const errors = await collectGPUErrors(device, async () => {
        const graph = new StageGraph(device, {id: 'fixture-flow-persistence'});
        const reset = new StageGraph(device, {id: 'fixture-flow-persistence-reset'});
        const measurement = resources.column('fixture-lk-matches', 'float32x4', MAP_CELLS);
        const current = resources.column('fixture-current-signal', 'float32', MAP_CELLS);
        const historyValid = resources.column('fixture-previous-validity', 'uint32', MAP_CELLS);
        const frame = resources.column('fixture-motion-step', 'float32', 7, Float32Array.of(1, 0, 0, 0, 0.1, 0, 5));
        const confirmed = addOccupancyFlowPersistence(graph, reset, resources,
          {measurement, current, historyValid, frame, tolerance: DYNAMIC_OCCUPANCY_DEFAULTS.flowPersistenceTolerance});
        const update = resources.compile(graph);
        resources.submit(resources.compile(reset), 'reset-flow-fixture');
        const firstCell = at(0.25, 0.25);
        current.buffer.write(new Float32Array(MAP_CELLS).fill(1));
        for (let sweep = 0; sweep < 3; sweep++) {
          const cell = firstCell + sweep;
          const valid = new Uint32Array(MAP_CELLS);
          valid[cell] = 1;
          // The match lands 0.75 cells back. Only 25% of the first landing is observed.
          if (sweep > 0) valid[cell - 1] = 1;
          historyValid.buffer.write(valid);
          const candidates = new Float32Array(4 * MAP_CELLS);
          candidates.set([3.75, 0, 0.1, 1], 4 * cell);
          measurement.buffer.write(candidates);
          resources.submit(update, 'update-flow-fixture');
          const [qualified, retained] = await Promise.all([
            readFloats(measurement.buffer), readWords(confirmed.buffer)
          ]);
          actual.push({qualified: qualified[4 * cell + 3] > 0, confirmed: retained[cell]});
        }
      });
      expect(errors).toEqual([]);
      expect(actual).toEqual([
        {qualified: false, confirmed: 0}, {qualified: true, confirmed: 0}, {qualified: true, confirmed: 1}
      ]);
    } finally {
      resources.destroy();
      device.destroy();
    }
  });

  it('keeps unfilled free forecast cells free and transports velocity confidence once', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let stage: DynamicOccupancyStage | undefined;
    try {
      const origin = at(4.25, -2.25);
      const footprint = [origin, origin + 1, origin + MAP.width, origin + MAP.width + 1];
      let initial: DynamicOccupancySnapshot | undefined;
      let advected: DynamicOccupancySnapshot | undefined;
      const errors = await collectGPUErrors(device, async () => {
        const logOdds = resources.column('fractional-odds', 'sint32', MAP_CELLS);
        const validity = resources.column('fractional-valid', 'uint32', MAP_CELLS);
        const velocity = resources.column('fractional-velocity', 'float32x2', MAP_CELLS);
        const variance = resources.column('fractional-variance', 'float32', MAP_CELLS);
        const velocityValid = resources.column('fractional-velocity-valid', 'uint32', MAP_CELLS);
        stage = new DynamicOccupancyStage(device, {
          observations: [{id: 'lidar', kind: 'lidar', map: {logOdds, validity}}],
          velocityEvidence: {velocity, variance, validity: velocityValid}
        }, {horizons: [0.25], estimateVelocity: false, accelerationNoise: 0});
        const odds = new Int32Array(MAP_CELLS);
        const valid = new Uint32Array(MAP_CELLS);
        for (const cell of footprint) {
          odds[cell] = cell === origin ? 4096 : -6144;
          valid[cell] = 1;
        }
        const measured = new Float32Array(2 * MAP_CELLS);
        measured.set([1.5, 0.4], 2 * origin);
        const velocityMask = new Uint32Array(MAP_CELLS);
        velocityMask[origin] = 1;
        logOdds.buffer.write(odds);
        validity.buffer.write(valid);
        velocity.buffer.write(measured);
        velocityValid.buffer.write(velocityMask);
        variance.buffer.write(new Float32Array(MAP_CELLS).fill(0.09));
        stage.update({seconds: 0, currentToPrevious: identityPose()});
        initial = await stage.readSnapshot();

        validity.buffer.write(new Uint32Array(MAP_CELLS));
        velocityValid.buffer.write(new Uint32Array(MAP_CELLS));
        stage.update({seconds: 0.25, currentToPrevious: identityPose()});
        advected = await stage.readSnapshot();
      });
      expect(errors).toEqual([]);
      expect(initial!.state[origin]).toBe(3);
      const wx = initial!.velocity[2 * origin] * 0.25 / SIZE;
      const wy = initial!.velocity[2 * origin + 1] * 0.25 / SIZE;
      const weights = [(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy];
      const decay = Math.exp(-0.25 / DYNAMIC_OCCUPANCY_DEFAULTS.evidenceTau);
      for (const [i, cell] of footprint.entries()) {
        const prior = i === 0 ? 0.5 : probability(-6);
        const p = prior * (1 - weights[i]) + weights[i] * probability(4);
        expect(initial!.forecast[cell]).toBeCloseTo(p, 4);
        expect(initial!.forecast[cell] > 0.5).toBe(i < 2);
        expect(advected!.evidence[4 * cell]).toBeCloseTo((i === 0 ? 4 : 6) * decay, 4);
        expect(advected!.evidence[4 * cell + 3]).toBeCloseTo(initial!.evidence[4 * origin + 3] * decay * weights[i], 4);
      }
      let total = 0;
      for (let cell = 0; cell < MAP_CELLS; cell++) total += advected!.evidence[4 * cell + 3];
      expect(total).toBeCloseTo(initial!.evidence[4 * origin + 3] * decay, 4);
    } finally {
      stage?.destroy();
      resources.destroy();
      device.destroy();
    }
  });

  it('keeps a stationary box static when visibility switches sides and returns', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let stage: DynamicOccupancyStage | undefined;
    const snapshots: DynamicOccupancySnapshot[] = [];
    try {
      const errors = await collectGPUErrors(device, async () => {
        const logOdds = resources.column('occlusion-odds', 'sint32', MAP_CELLS);
        const validity = resources.column('occlusion-valid', 'uint32', MAP_CELLS);
        stage = new DynamicOccupancyStage(device, {
          observations: [{id: 'lidar', kind: 'lidar', map: {logOdds, validity}}]
        });
        for (let frame = 0; frame < 6; frame++) {
          const odds = new Int32Array(MAP_CELLS);
          const valid = new Uint32Array(MAP_CELLS);
          for (let cell = 0; cell < MAP_CELLS; cell++) {
            const [x, y] = position(cell);
            if (Math.abs(x) > 5 || Math.abs(y) > 5) continue;
            if (frame === 2 && x >= 0) continue;
            if (frame === 3 && x < 0) continue;
            odds[cell] = Math.abs(x) < 1.5 && Math.abs(y) < 1.5 ? 3072 : -1024;
            valid[cell] = 1;
          }
          logOdds.buffer.write(odds);
          validity.buffer.write(valid);
          stage.update({seconds: frame * 0.2, currentToPrevious: identityPose()});
          snapshots.push(await stage.readSnapshot());
        }
      });
      expect(errors).toEqual([]);
      for (const snapshot of snapshots) expect(snapshot.state.includes(3)).toBe(false);
      const reappeared = at(0.75, 0.25);
      expect(snapshots[3].state[reappeared]).toBe(2);
      expect(snapshots[3].velocity[2 * reappeared]).toBe(0);
      expect(snapshots[3].evidence[4 * reappeared + 3]).toBe(0);
    } finally {
      stage?.destroy();
      resources.destroy();
      device.destroy();
    }
  });

  it('measures box velocity from occupancy alone and forecasts both horizons', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let stage: DynamicOccupancyStage | undefined;
    let snapshot: DynamicOccupancySnapshot | undefined;
    try {
      const frameCount = 8;
      const dt = 0.2;
      const egoAt = (index: number) => pose(index * 0.5, 0, 0);
      const errors = await collectGPUErrors(device, async () => {
        const logOdds = resources.column('lk-observation', 'sint32', MAP_CELLS);
        const validity = resources.column('lk-observed', 'uint32', MAP_CELLS);
        stage = new DynamicOccupancyStage(device, {
          observations: [{id: 'lidar', kind: 'lidar', map: {logOdds, validity}}]
        });
        for (let index = 0; index < frameCount; index++) {
          const odds = new Int32Array(MAP_CELLS);
          const valid = new Uint32Array(MAP_CELLS);
          const ego = egoAt(index);
          for (let cell = 0; cell < MAP_CELLS; cell++) {
            const [x, y] = transform(position(cell), ego);
            if (insideBox(x, y, index * dt) || insideWall(x, y)) {
              odds[cell] = 2200;
              valid[cell] = 1;
            } else if (x > 0 && x < 18 && y > -10 && y < -1) {
              odds[cell] = -650;
              valid[cell] = 1;
            }
          }
          logOdds.buffer.write(odds);
          validity.buffer.write(valid);
          stage.update({seconds: index * dt,
            currentToPrevious: getStep(egoAt(Math.max(0, index - 1)), ego)});
        }
        snapshot = await stage.readSnapshot();
      });
      expect(errors).toEqual([]);
      const output = snapshot!;
      const time = (frameCount - 1) * dt;
      const ego = egoAt(frameCount - 1);
      const epe: number[] = [];
      const wallSpeeds: number[] = [];
      let dynamic = 0;
      const recall = [0, 0];
      const baseline = [0, 0];
      const support = [0, 0];
      for (let cell = 0; cell < MAP_CELLS; cell++) {
        const [x, y] = transform(position(cell), ego);
        const vx = output.velocity[cell * 2];
        const vy = output.velocity[cell * 2 + 1];
        if (insideBox(x, y, time)) {
          epe.push(Math.hypot(vx - 2.5, vy));
          dynamic += Number(output.state[cell] === 3);
        }
        if (insideWall(x, y)) wallSpeeds.push(Math.hypot(vx, vy));
        for (let h = 0; h < 2; h++) {
          if (!insideBox(x, y, time + h + 1)) continue;
          recall[h] += Number(output.forecast[h * MAP_CELLS + cell] > 0.5);
          baseline[h] += Number(output.state[cell] >= 2);
          support[h]++;
        }
      }
      epe.sort((a, b) => a - b);
      expect(epe.length).toBeGreaterThan(15);
      expect(epe[epe.length >> 1]).toBeLessThan(0.65);
      expect(dynamic / epe.length).toBeGreaterThan(0.5);
      expect(Math.max(...wallSpeeds)).toBeLessThan(0.35);
      for (let h = 0; h < 2; h++) {
        expect(recall[h] / support[h]).toBeGreaterThan(0.55);
        expect(recall[h]).toBeGreaterThan(baseline[h]);
      }
    } finally {
      stage?.destroy();
      resources.destroy();
      device.destroy();
    }
  });
});

describe('DynamicOccupancyLidar', () => {
  it('casts in-slab ground returns as free-only rays', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let lidar: DynamicOccupancyLidar | undefined;
    try {
      const points = resources.column('ground-label-points', 'float32x3', 2,
        Float32Array.of(3.25, 0.25, 0.75, 0.25, 3.25, 0.75));
      const pointCount = resources.column('ground-label-count', 'uint32', 1, Uint32Array.of(2));
      const groundMask = resources.column('ground-label-mask', 'uint32', 2);
      const frames: [Int32Array, Uint32Array, Uint32Array][] = [];
      const errors = await collectGPUErrors(device, async () => {
        lidar = new DynamicOccupancyLidar(device, {points, pointCount, groundMask}, {origin: [0.25, 0.25, 0.75]});
        for (const labels of [Uint32Array.of(7, 0), Uint32Array.of(0, 1)]) {
          groundMask.buffer.write(labels);
          lidar.run();
          frames.push(await Promise.all([
            readSignedWords(lidar.map.logOdds.buffer), readWords(lidar.map.validity.buffer),
            readWords(lidar.map.returnCount.buffer)
          ]));
        }
      });
      expect(errors).toEqual([]);
      const endCells = [at(3.25, 0.25), at(0.25, 3.25)];
      for (const [frame, [odds, valid, returns]] of frames.entries()) {
        const ground = endCells[frame];
        const hit = endCells[1 - frame];
        expect(odds[ground]).toBe(-64);
        expect(odds[hit]).toBe(896);
        expect(valid[ground]).toBe(1);
        expect(valid[hit]).toBe(1);
        expect(returns[ground]).toBe(0);
        expect(returns[hit]).toBe(1);
        expect(odds[at(1.25, 0.25)]).toBe(-64);
        expect(odds[at(0.25, 1.25)]).toBe(-64);
      }
    } finally {
      lidar?.destroy();
      resources.destroy();
      device.destroy();
    }
  });

  it('walks free and hit cells, masks padding, and resets the slab every submission', async () => {
    const device = await createTestDevice();
    const resources = new GPUResources(device);
    let lidar: DynamicOccupancyLidar | undefined;
    try {
      const points = resources.column('tiny-lidar-points', 'float32x3', POINT_CAPACITY);
      const pointCount = resources.column('tiny-lidar-count', 'uint32', 1);
      let first: Int32Array | undefined;
      let valid: Uint32Array | undefined;
      let returns: Uint32Array | undefined;
      let after: Uint32Array | undefined;
      let returnsAfter: Uint32Array | undefined;
      let secondBatch: Int32Array | undefined;
      let conflictingBatches: Int32Array | undefined;
      let sameBatch: Int32Array | undefined;
      const errors = await collectGPUErrors(device, async () => {
        lidar = new DynamicOccupancyLidar(device, {points, pointCount}, {origin: [0.25, 0.25, 0.75]});
        points.buffer.write(Float32Array.of(3.25, 0.25, 0.75, 0.25, 4.25, -0.25, -5.25, 0.25, 0.75));
        pointCount.buffer.write(Uint32Array.of(2));
        lidar.run();
        [first, valid, returns] = await Promise.all([
          readSignedWords(lidar.map.logOdds.buffer), readWords(lidar.map.validity.buffer),
          readWords(lidar.map.returnCount.buffer)
        ]);
        // Identical-to-origin padding is rejected as zero-length. The last row is in batch two.
        const sweep = new Float32Array(3 * POINT_CAPACITY);
        for (let row = 0; row < POINT_CAPACITY - 1; row++) sweep.set([0.25, 0.25, 0.75], row * 3);
        sweep.set([-3.25, 0.25, 0.75], sweep.length - 3);
        points.buffer.write(sweep);
        pointCount.buffer.write(Uint32Array.of(POINT_CAPACITY));
        lidar.run();
        secondBatch = await readSignedWords(lidar.map.logOdds.buffer);
        const fillConflictingSweep = (firstTraversal: number) => {
          for (let row = 0; row < POINT_CAPACITY; row++) sweep.set([0.25, 0.25, 0.75], row * 3);
          for (let row = 0; row < 80; row++) sweep.set([3.25, 0.25, 0.75], row * 3);
          for (let row = 0; row < 600; row++) {
            sweep.set([5.25, 0.25, 0.75], (firstTraversal + row) * 3);
          }
          points.buffer.write(sweep);
          pointCount.buffer.write(Uint32Array.of(firstTraversal + 600));
          lidar!.run();
          return Promise.all([
            readSignedWords(lidar!.map.logOdds.buffer), readWords(lidar!.map.returnCount.buffer)
          ]);
        };
        const batchReadback = await fillConflictingSweep(DYNAMIC_OCCUPANCY_LIDAR_BATCH_RAYS);
        const singleReadback = await fillConflictingSweep(80);
        conflictingBatches = batchReadback[0];
        sameBatch = singleReadback[0];
        expect(batchReadback[1][at(3.25, 0.25)]).toBe(80);
        expect(batchReadback[1][at(5.25, 0.25)]).toBe(600);
        expect(batchReadback[1]).toEqual(singleReadback[1]);
        pointCount.buffer.write(Uint32Array.of(0));
        lidar.run();
        [after, returnsAfter] = await Promise.all([
          readWords(lidar.map.validity.buffer), readWords(lidar.map.returnCount.buffer)
        ]);
      });
      expect(errors).toEqual([]);
      expect(first![at(3.25, 0.25)]).toBe(896);
      expect(first![at(1.25, 0.25)]).toBe(-64);
      expect(first![at(0.25, 2.25)]).toBe(-64);
      expect(valid![at(0.25, 4.25)]).toBe(0);
      expect(valid![at(-5.25, 0.25)]).toBe(0);
      expect(returns![at(3.25, 0.25)]).toBe(1);
      expect(returns!.reduce((sum, count) => sum + count, 0)).toBe(1);
      expect(secondBatch![at(-3.25, 0.25)]).toBe(896);
      expect(secondBatch![at(3.25, 0.25)]).toBe(0);
      expect(conflictingBatches![at(3.25, 0.25)]).toBe(4096);
      expect(conflictingBatches).toEqual(sameBatch);
      expect(after!.every(value => value === 0)).toBe(true);
      expect(returnsAfter!.every(value => value === 0)).toBe(true);
    } finally {
      lidar?.destroy();
      resources.destroy();
      device.destroy();
    }
  });
});
