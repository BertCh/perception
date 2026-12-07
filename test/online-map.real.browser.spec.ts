// Both pose sources reconstruct the same 81 mirrored sweeps at four grid phases, then score
// against Argoverse's vector map. Every accumulator shares the uploaded returns and SMRF flags.

import {expect, it} from 'vitest';
import type {Pose} from '../src/argoverse/log';
import {GPUResources} from '../src/gpu/resources';
import {ObjectStage} from '../src/stages/objects';
import {OdometryStage} from '../src/stages/odometry';
import {composePoses, getRotationAngle, invertPose, scoreTrajectory} from '../src/stages/odometry-trajectory';
import {gridForTrajectory, ONLINE_MAP_CELL_SIZE, ONLINE_MAP_RANGE, OnlineMapStage, type OnlineMapSnapshot, type OnlineMapSummary} from '../src/stages/online-map';
import type {MapXY} from '../src/stages/online-map-grid';
import {packOnlineMapReflectance} from '../src/stages/online-map-lidar';
import {OnlineMapProfiles} from '../src/stages/online-map-profiles';
import {packOnlineMapReference} from '../src/stages/online-map-reference';
import {createObjectInputs, writeObjectFrame} from './objects.support';
import {writeOnlineMapImages} from './online-map.support';
import {collectGPUErrors, createTestDevice, openMirroredLog, readWords} from './support/gpu';

const log = await openMirroredLog();
if (!log) console.warn('online-map.real: skipped, no Argoverse mirror at public/data/av2/.');

const GRID_PHASES: readonly MapXY[] = [[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1]];
const RATES = ['precisionHalfMetre', 'recallHalfMetre', 'precisionOneMetre', 'recallOneMetre'] as const;
const DEGREES = 180 / Math.PI;
type PoseSource = 'recorded' | 'odometry';
type MarkingScores = NonNullable<OnlineMapSummary['agreement']>['markings'];
type MarkingLimits = Pick<MarkingScores, (typeof RATES)[number] | 'chamfer' | 'truncatedChamfer'>;
type AgreementLimits = {
  observed: number; road: number;
  paintPrecision: number; linkedRecallFraction: number;
  predictedSamples: number; referenceSamples: number;
  curbCells: number; curbBoundarySamples: number; curbDistance: number; curbRecallHalf: number; curbRecallOne: number;
  elevationVertices: number; elevationError: number; bias: number;
  markings: MarkingLimits;
};

// Round 5 Chromium extrema across the four grid phases, with about 7% headroom.
const PHASE_LIMITS = {
  recorded: {
    observed: 61_500, road: 34_500, paintPrecision: 0.176, linkedRecallFraction: 0.715,
    predictedSamples: 2_500, referenceSamples: 1_040,
    curbCells: 538, curbBoundarySamples: 2_440, curbDistance: 0.557, curbRecallHalf: 0.383, curbRecallOne: 0.506,
    elevationVertices: 74, elevationError: 0.0375, bias: 0.016,
    markings: {precisionHalfMetre: 0.176, recallHalfMetre: 0.365, precisionOneMetre: 0.176, recallOneMetre: 0.422, chamfer: 3.62, truncatedChamfer: 0.785}
  },
  odometry: {
    observed: 61_400, road: 32_950, paintPrecision: 0.178, linkedRecallFraction: 0.766,
    predictedSamples: 2_160, referenceSamples: 1_035,
    curbCells: 739, curbBoundarySamples: 2_440, curbDistance: 0.922, curbRecallHalf: 0.398, curbRecallOne: 0.526,
    elevationVertices: 75, elevationError: 0.0505, bias: 0.098,
    markings: {precisionHalfMetre: 0.142, recallHalfMetre: 0.269, precisionOneMetre: 0.142, recallOneMetre: 0.312, chamfer: 4.00, truncatedChamfer: 0.862}
  }
} satisfies Record<PoseSource, AgreementLimits>;

// The unshifted curb medians are 0.512 m and 0.800 m. Shifted odometry reaches 0.862 m.
const BASE_PHASE_CURB_DISTANCE = {recorded: 0.548, odometry: 0.856} as const;
// Only the odometry phase shifted on both axes produced crossing cells in Round 5.
const DIAGONAL_ODOMETRY_CROSSWALK_CELLS = 8;

const COMMON_LIMITS = {
  recorded: {
    observed: 58_000, road: 33_900, paintPrecision: 0.198, linkedRecallFraction: 0.886,
    predictedSamples: 2_830, referenceSamples: 1_028,
    curbCells: 571, curbBoundarySamples: 2_370, curbDistance: 0.551, curbRecallHalf: 0.389, curbRecallOne: 0.517,
    elevationVertices: 74, elevationError: 0.0375, bias: 0.0124,
    markings: {precisionHalfMetre: 0.210, recallHalfMetre: 0.468, precisionOneMetre: 0.211, recallOneMetre: 0.517, chamfer: 3.29, truncatedChamfer: 0.729}
  },
  odometry: {
    observed: 58_000, road: 33_500, paintPrecision: 0.179, linkedRecallFraction: 0.800,
    predictedSamples: 2_150, referenceSamples: 1_028,
    curbCells: 765, curbBoundarySamples: 2_370, curbDistance: 0.867, curbRecallHalf: 0.425, curbRecallOne: 0.580,
    elevationVertices: 74, elevationError: 0.0455, bias: 0.079,
    markings: {precisionHalfMetre: 0.159, recallHalfMetre: 0.306, precisionOneMetre: 0.159, recallOneMetre: 0.369, chamfer: 3.83, truncatedChamfer: 0.837}
  }
} satisfies Record<PoseSource, AgreementLimits>;

const PHASE_MEAN_LIMITS = {
  recorded: {precisionHalfMetre: 0.197, recallHalfMetre: 0.410, precisionOneMetre: 0.197, recallOneMetre: 0.462, chamfer: 3.47, truncatedChamfer: 0.762},
  odometry: {precisionHalfMetre: 0.155, recallHalfMetre: 0.306, precisionOneMetre: 0.155, recallOneMetre: 0.361, chamfer: 3.83, truncatedChamfer: 0.840}
} satisfies Record<PoseSource, MarkingLimits>;

// Maximum absolute mean-to-minimum loss for each rate across the Round 5 phases, rounded up.
const PHASE_MARGIN = {
  recorded: {precisionHalfMetre: 0.024, recallHalfMetre: 0.053, precisionOneMetre: 0.024, recallOneMetre: 0.047},
  odometry: {precisionHalfMetre: 0.015, recallHalfMetre: 0.043, precisionOneMetre: 0.016, recallOneMetre: 0.057}
} as const;

function timing(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  return {medianMs: sorted[sorted.length >> 1], p95Ms: sorted[Math.ceil(sorted.length * 0.95) - 1]};
}

function expectMarkings(scores: MarkingLimits, limits: MarkingLimits, label: string) {
  for (const rate of RATES) expect(scores[rate], `${label} ${rate}`).toBeGreaterThan(limits[rate]);
  expect(scores.chamfer, `${label} Chamfer`).toBeLessThan(limits.chamfer);
  expect(scores.truncatedChamfer, `${label} capped Chamfer`).toBeLessThan(limits.truncatedChamfer);
}

function expectAgreement(summary: OnlineMapSummary, limits: AgreementLimits, label: string, maxCrosswalkCells = 0) {
  expect(summary.sweepCount).toBe(81);
  expect(summary.observedCells, `${label} observed cells`).toBeGreaterThan(limits.observed);
  expect(summary.roadCells, `${label} road cells`).toBeGreaterThan(limits.road);
  expect(summary.convergence.curbThinning).toBe(true);
  expect(summary.convergence.markingThinning).toBe(true);
  expect(summary.convergence.simplification).toBe(true);
  const agreement = summary.agreement;
  if (!agreement) throw new Error('The mirrored log needs the Argoverse vector comparison');
  expectMarkings(agreement.markings, limits.markings, label);
  expect(agreement.markings.predictedSamples, `${label} predicted samples`).toBeGreaterThan(limits.predictedSamples);
  expect(agreement.markings.referenceSamples, `${label} reference samples`).toBeGreaterThan(limits.referenceSamples);
  expect(agreement.markingStages.paintCells.precisionHalfMetre, `${label} paint precision`).toBeGreaterThan(limits.paintPrecision);
  expect(agreement.markingStages.linkedLines.recallHalfMetre, `${label} linked recall`).toBeGreaterThanOrEqual(
    limits.linkedRecallFraction * agreement.markingStages.skeletonCells.recallHalfMetre
  );
  expect(summary.crosswalkCells, `${label} detected crossing cells`).toBeLessThanOrEqual(maxCrosswalkCells);
  expect(agreement.crosswalks.referenceGridCells).toBe(0);
  expect(agreement.crosswalks.referenceCells).toBe(0);
  expect(agreement.crosswalks.falsePositiveAreaSquareMetres).toBeLessThanOrEqual(maxCrosswalkCells * ONLINE_MAP_CELL_SIZE ** 2);
  expect(agreement.curbs.curbCells, `${label} curb cells`).toBeGreaterThan(limits.curbCells);
  expect(agreement.curbs.boundarySamples, `${label} curb boundary samples`).toBeGreaterThan(limits.curbBoundarySamples);
  expect(agreement.curbs.medianCurbToBoundary, `${label} median curb distance`).toBeLessThan(limits.curbDistance);
  expect(agreement.curbs.recallHalfMetre, `${label} curb recall at 0.5 m`).toBeGreaterThan(limits.curbRecallHalf);
  expect(agreement.curbs.recallOneMetre, `${label} curb recall at 1 m`).toBeGreaterThan(limits.curbRecallOne);
  expect(agreement.elevation.archiveVertices).toBe(1807);
  expect(agreement.elevation.inGrid).toBe(104);
  expect(agreement.elevation.vertices, `${label} observed elevation vertices`).toBeGreaterThanOrEqual(limits.elevationVertices);
  expect(agreement.elevation.medianAbsoluteError, `${label} median elevation error`).toBeLessThan(limits.elevationError);
  expect(Math.abs(agreement.elevation.bias), `${label} absolute elevation bias`).toBeLessThan(limits.bias);
}

function statistics(values: number[]) {
  return {mean: values.reduce((sum, value) => sum + value, 0) / values.length, min: Math.min(...values), max: Math.max(...values)};
}

function phaseStatistics(scores: MarkingScores[]) {
  return {
    precisionHalfMetre: statistics(scores.map(score => score.precisionHalfMetre)),
    recallHalfMetre: statistics(scores.map(score => score.recallHalfMetre)),
    precisionOneMetre: statistics(scores.map(score => score.precisionOneMetre)),
    recallOneMetre: statistics(scores.map(score => score.recallOneMetre)),
    chamfer: statistics(scores.map(score => score.chamfer)),
    truncatedChamfer: statistics(scores.map(score => score.truncatedChamfer))
  };
}

function expectPhaseAgreement(source: PoseSource, scores: ReturnType<typeof phaseStatistics>) {
  const limits = PHASE_MEAN_LIMITS[source];
  for (const rate of RATES) {
    const {mean, min} = scores[rate];
    expect(mean, `${source} mean ${rate}`).toBeGreaterThan(limits[rate]);
    expect(mean - min, `${source} mean-to-minimum loss for ${rate}`).toBeLessThan(PHASE_MARGIN[source][rate]);
  }
  expect(scores.chamfer.mean).toBeLessThan(limits.chamfer);
  expect(scores.truncatedChamfer.mean).toBeLessThan(limits.truncatedChamfer);
}

it.skipIf(!log)('reconstructs all mirrored sweeps with recorded poses and with LiDAR odometry', async () => {
  if (!log) return;
  const recordedPoses = log.sweepTimestamps.map(timestamp => log.getEgoToLocal(timestamp));
  const archive = await log.loadMap();
  if (!archive) throw new Error('The mirrored log is missing its map archive');
  const reference = packOnlineMapReference(archive, log.localOrigin);
  // Common fixed lattice for both reconstructions, with 2 m of extra margin for odometry drift.
  const grid = gridForTrajectory(recordedPoses, ONLINE_MAP_RANGE + 2);
  const profiles = new OnlineMapProfiles(grid, reference);
  const device = await createTestDevice();
  const resources = new GPUResources(device);
  try {
    const errors = await collectGPUErrors(device, async () => {
      const inputs = createObjectInputs(resources);
      const objects = new ObjectStage(device, inputs);
      const odometry = new OdometryStage(device, inputs);
      const reflectanceWords = new Uint32Array(Math.ceil(inputs.points.length / 2));
      const lidarReflectance = resources.column('online-map-test-reflectance', 'uint32', reflectanceWords.length);
      const mapInputs = {...inputs, lidarReflectance, groundMask: objects.groundMask};
      const chainedPoses: Pose[] = [];
      const poseRuns = [
        {name: 'recorded', poses: recordedPoses},
        {name: 'odometry', poses: chainedPoses}
      ] as const;
      type Run = (typeof poseRuns)[number] & {
        phase: number;
        offset: MapXY;
        stage: OnlineMapStage;
        times: number[];
      };
      const runs: Run[] = [];
      try {
        for (const [phase, offset] of GRID_PHASES.entries()) {
          const phaseGrid = {...grid, origin: [grid.origin[0] + offset[0], grid.origin[1] + offset[1]] as const};
          for (const source of poseRuns) {
            runs.push({...source, phase, offset, stage: new OnlineMapStage(device, mapInputs, phaseGrid, {reference}), times: []});
          }
        }
        let chainedPose = recordedPoses[0];
        let rejectedSteps = 0;
        const steps: (Pose | null)[] = [];
        const decodeTimes: number[] = [];
        const smrfAndObjectTimes: number[] = [];
        const odometryTimes: number[] = [];
        const profileTimes: number[] = [];
        const queue = device.handle.queue;
        const start = performance.now();
        for (let index = 0; index < log.sweepCount; index++) {
          const decodeStart = performance.now();
          const sweep = await log.loadSweep(index);
          decodeTimes.push(performance.now() - decodeStart);
          const {laserNumbers} = sweep;
          if (!laserNumbers) throw new Error('The real online map test needs the mirror’s laser_number column');
          const count = Math.min(sweep.pointCount, inputs.points.length);
          packOnlineMapReflectance(reflectanceWords, sweep, count);
          lidarReflectance.buffer.write(reflectanceWords.subarray(0, Math.ceil(count / 2)));
          writeObjectFrame(inputs, {
            frameIndex: index, timestampMicroseconds: sweep.timestampNanoseconds / 1000n,
            positions: sweep.positions, egoToLocal: recordedPoses[index]
          });
          await queue.onSubmittedWorkDone();
          const objectStart = performance.now();
          objects.run();
          await queue.onSubmittedWorkDone();
          smrfAndObjectTimes.push(performance.now() - objectStart);
          const profileStart = performance.now();
          const ground = await readWords(objects.groundMask.buffer);
          profiles.addSweep(sweep, recordedPoses[index], ground, laserNumbers);
          profileTimes.push(performance.now() - profileStart);
          const odometryStart = performance.now();
          odometry.run();
          const step = await odometry.readStep();
          await queue.onSubmittedWorkDone();
          odometryTimes.push(performance.now() - odometryStart);
          if (step?.accepted) chainedPose = composePoses(step.currentToPrevious, chainedPose);
          else if (index > 0) rejectedSteps++; // Identity fallback, as in scoreTrajectory.
          if (index > 0) steps.push(step?.accepted ? step.currentToPrevious : null);
          chainedPoses.push(chainedPose);

          for (const run of runs) {
            const accumulateStart = performance.now();
            run.stage.run(sweep, run.poses[index]);
            if (run.phase === 0) {
              await queue.onSubmittedWorkDone();
              run.times.push(performance.now() - accumulateStart);
            }
          }
          await queue.onSubmittedWorkDone(); // Do not replace the shared point and ground buffers mid-sweep.
        }
        const stepScore = scoreTrajectory(steps, recordedPoses);
        const poseTranslation = chainedPoses.slice(1).map((pose, i) => {
          const expected = recordedPoses[i + 1];
          return Math.hypot(pose[3] - expected[3], pose[7] - expected[7], pose[11] - expected[11]);
        });
        const poseRotation = chainedPoses.slice(1).map((pose, i) =>
          DEGREES * getRotationAngle(composePoses(pose, invertPose(recordedPoses[i + 1]))));
        const sweepPositionError = statistics(poseTranslation);
        const sweepRotationError = statistics(poseRotation);
        console.log('online-map real replay', {
          sweeps: log.sweepCount, grid, referencePaintedBoundaries: reference.paintedBoundaries.length,
          referenceCrosswalks: reference.crosswalks.length, groundHeightRasterMirrored: false,
          reflectanceCalibration: 'running per-laser and 5 m range medians, with sweep range fallback',
          decode: timing(decodeTimes), smrfAndObjects: timing(smrfAndObjectTimes), odometry: timing(odometryTimes),
          cpuProfilesIncludingMaskReadback: timing(profileTimes),
          replayMs: performance.now() - start, rejectedSteps,
          odometryStepTranslationMetres: {mean: stepScore.meanTranslationError, max: stepScore.maximumTranslationError},
          odometryStepRotationDegrees: {mean: stepScore.meanRotationError * DEGREES, max: stepScore.maximumRotationError * DEGREES},
          odometrySweepPositionMetres: sweepPositionError, odometrySweepRotationDegrees: sweepRotationError,
          odometryFinalPositionErrorMetres: stepScore.finalPositionError
        });
        const summaries: {run: Run; summary: OnlineMapSummary}[] = [];
        const maps: OnlineMapSnapshot[] = [];
        for (const run of runs) {
          const {name, phase, offset, stage, times, poses} = run;
          const extractStart = performance.now();
          await stage.extract();
          const extractMs = performance.now() - extractStart;
          const summaryStart = performance.now();
          const map = await stage.readMap();
          const summary = stage.summariseMap(map);
          const summaryMs = performance.now() - summaryStart;
          if (phase === 0) {
            console.log(`online-map real ${name}`, {accumulation: timing(times), extractMs, summaryMs, ...summary});
            if (name === 'recorded') {
              const sections = profiles.finish(map.observed, map.elevation);
              console.log('online-map paired range-only and per-laser cross-section (offset metres, 0.05 m bins)', JSON.stringify(sections.intensity));
              console.log('online-map elevation cross-section (road-side offsets negative)', JSON.stringify(sections.elevation));
            }
            if (import.meta.env.VITE_ONLINE_MAP_DEBUG) await writeOnlineMapImages(name, grid, map, reference, poses, recordedPoses[recordedPoses.length >> 1]);
            maps.push(map);
          }
          console.log(`online-map real ${name} grid phase`, {
            offset, extractMs, summaryMs, observedCells: summary.observedCells, roadCells: summary.roadCells,
            markingStages: summary.agreement?.markingStages, curbs: summary.agreement?.curbs,
            elevation: summary.agreement?.elevation, crosswalks: summary.agreement?.crosswalks, convergence: summary.convergence
          });
          summaries.push({run, summary});
        }
        const shared = Uint32Array.from(maps[0].observed, (cell, i) => Number(cell !== 0 && maps[1].observed[i] !== 0));
        const common = runs.slice(0, 2).map(({name, stage}, i) => ({source: name, ...stage.summariseMap(maps[i], shared)}));
        console.log('online-map real common observed region', common);
        const phaseComparison = poseRuns.map(({name}) => {
          const scores = summaries.flatMap(({run, summary}) => run.name === name && summary.agreement ? [summary.agreement.markings] : []);
          expect(scores).toHaveLength(GRID_PHASES.length);
          return {source: name, ...phaseStatistics(scores)};
        });
        console.log('online-map real four-phase pose comparison', phaseComparison);
        expect(rejectedSteps).toBe(0);
        expect(stepScore.meanTranslationError).toBeLessThan(0.0124);
        expect(stepScore.maximumTranslationError).toBeLessThan(0.0465);
        expect(stepScore.meanRotationError * DEGREES).toBeLessThan(0.0367);
        expect(stepScore.maximumRotationError * DEGREES).toBeLessThan(0.0955);
        expect(sweepPositionError.mean).toBeLessThan(0.152);
        expect(sweepPositionError.max).toBeLessThan(0.486);
        expect(sweepRotationError.mean).toBeLessThan(0.417);
        expect(sweepRotationError.max).toBeLessThan(0.851);
        expect(stepScore.finalPositionError).toBeLessThan(0.486);
        expect(common[0].observedCells).toBe(common[1].observedCells);
        expect(common[0].agreement?.elevation.vertices).toBe(common[1].agreement?.elevation.vertices);
        for (const {run, summary} of summaries) {
          const limits = PHASE_LIMITS[run.name];
          const maxCrosswalkCells = run.name === 'odometry' && run.offset.every(offset => offset !== 0)
            ? DIAGONAL_ODOMETRY_CROSSWALK_CELLS : 0;
          expectAgreement(summary, {
            ...limits, curbDistance: run.phase === 0 ? BASE_PHASE_CURB_DISTANCE[run.name] : limits.curbDistance
          }, `${run.name} phase [${run.offset}]`, maxCrosswalkCells);
        }
        for (const summary of common) expectAgreement(summary, COMMON_LIMITS[summary.source], `${summary.source} common region`);
        for (const scores of phaseComparison) expectPhaseAgreement(scores.source, scores);
      } finally {
        for (const run of runs) run.stage.destroy();
        odometry.destroy();
        objects.destroy();
      }
    });
    expect(errors).toEqual([]);
  } finally {
    resources.destroy();
    device.destroy();
  }
}, 240_000);
