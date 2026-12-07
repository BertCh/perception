// The ego-centred bird's-eye grid, and the toolkit fusion that fills it from per-camera depth.
// Every depth source (LiDAR through the cameras, camera motion stereo, the two fused) goes through
// the same operator on the same rig, so their maps differ only by the depth they were given.

import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUBirdsEyeViewFusion,
  getGPUBirdsEyeViewFusionRasterGrid
} from '@luma-contributors/analysis/raster-analysis';
import {rasterBand, type Column, type GPUResources, type StageGraph} from '../gpu/resources';
import {WORK_PIXELS, type RigCamera} from './rig';

/** Ego-centred bird's-eye grid: x forward and y left in the ego frame, in metres. */
export const MAP = {width: 192, height: 192, cellSize: 0.5, minimum: -48} as const;
export const MAP_CELLS = MAP.width * MAP.height;

/** The grid as the raster metadata the toolkit's fusion and cost-distance operators take. */
export const MAP_GRID = getGPUBirdsEyeViewFusionRasterGrid(MAP, {
  origin: [MAP.minimum, MAP.minimum],
  cellSize: MAP.cellSize
});
const SPATIAL_CONTEXT = {coordinateSpace: 'planar', metric: 'native'} as const;

export type MapColumns = {
  /** Occupancy evidence in units of 1/1024: positive is occupied, negative free. */
  logOdds: Column<'sint32'>;
  validity: Column<'uint32'>;
  maximumHeight: Column<'float32'>;
  coverageCount: Column<'uint32'>;
  complete: Column<'uint32'>;
  invalidCount: Column<'uint32'>;
};

/** Rig placement shared by every map of a frame, in the pipeline's packing. */
export type MapPlacement = {
  mapParameters: Column<'uint32'>;
  rigToWorld: Column<'float32'>;
  frameStamp: Column<'uint32'>;
  cameraToRig: Column<'float32'>;
  intrinsics: Column<'float32'>;
  cameraAvailability: Column<'uint32'>;
};

/** Adds one bird's-eye-view fusion over the rig for a per-camera depth source. */
export function addBirdsEyeMap(
  graph: StageGraph,
  resources: GPUResources,
  props: {
    source: string;
    rig: readonly Pick<RigCamera, 'index' | 'width' | 'height'>[];
    placement: MapPlacement;
    /** Axial depth per working pixel of every camera, camera-major, and its validity. */
    depth: Column<'float32'>;
    depthValidity: Column<'uint32'>;
  }
): MapColumns {
  const {source, rig, placement, depth, depthValidity} = props;
  const column = resources.column.bind(resources);
  const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
  const {wordCount: pinholeWords} = GPU_PINHOLE_RECORD_LAYOUT;
  const map: MapColumns = {
    logOdds: column(`${source}-log-odds`, 'sint32', MAP_CELLS),
    validity: column(`${source}-occupancy-validity`, 'uint32', MAP_CELLS),
    maximumHeight: column(`${source}-maximum-height`, 'float32', MAP_CELLS),
    coverageCount: column(`${source}-camera-coverage-count`, 'uint32', MAP_CELLS),
    complete: column(`${source}-map-complete`, 'uint32', 1),
    invalidCount: column(`${source}-map-invalid-count`, 'uint32', 1)
  };
  const scalar = (name: string) => graph.view(column(`${source}-${name}`, 'uint32', 1));
  graph.add(
    new GPUBirdsEyeViewFusion({
      id: `${source}-birds-eye-view`,
      grid: MAP_GRID,
      classCount: 0,
      spatialContext: SPATIAL_CONTEXT,
      parameters: graph.view(placement.mapParameters),
      rigToWorld: graph.view(placement.rigToWorld),
      frameStamp: graph.view(placement.frameStamp),
      cameras: rig.map(camera => ({
        imageGrid: {width: camera.width, height: camera.height},
        cameraToRig: graph.view(placement.cameraToRig, poseWords, camera.index * poseWords),
        intrinsics: graph.view(placement.intrinsics, pinholeWords, camera.index * pinholeWords),
        availability: graph.view(placement.cameraAvailability, 1, camera.index),
        depth: rasterBand(
          `${source}-depth`,
          graph.view(depth, WORK_PIXELS, camera.index * WORK_PIXELS),
          graph.view(depthValidity, WORK_PIXELS, camera.index * WORK_PIXELS)
        )
      })),
      output: {
        logOdds: graph.view(map.logOdds),
        validity: graph.view(map.validity),
        maximumHeight: graph.view(map.maximumHeight),
        coverageMask: graph.view(column(`${source}-coverage-mask`, 'uint32', MAP_CELLS)),
        coverageCount: graph.view(map.coverageCount),
        lastSeenFrameStamp: graph.view(
          column(`${source}-last-seen-stamp`, 'uint32', MAP_CELLS * GPU_FRAME_STAMP_LAYOUT.wordCount)
        ),
        lastSeenValidity: graph.view(column(`${source}-last-seen-validity`, 'uint32', MAP_CELLS)),
        friction: graph.view(column(`${source}-friction`, 'float32', MAP_CELLS)),
        status: {
          invalidCount: graph.view(map.invalidCount),
          invalidParameters: scalar('map-invalid-parameters'),
          inputIncomplete: scalar('map-input-incomplete'),
          complete: graph.view(map.complete),
          approximation: scalar('map-approximation')
        }
      }
    })
  );
  return map;
}
