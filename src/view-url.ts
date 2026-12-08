// The shareable view: every display choice, the frame and the orbit camera, read from and written
// to the page URL. Values equal to the defaults stay out of the URL, and parameters this module does
// not own (log, profile, groups, tokens) are left alone.

import type {DemoOptions} from './demo';
import {readFeatureOptions, writeFeatureOptions} from './feature-options';
import type {SceneLayers} from './view/scene-view';

/**
 * Which depth builds the scene: LiDAR returns, motion stereo on the ring cameras alone, the two
 * fused, or a learned model (MoGe-2) on each camera image, scaled by motion stereo.
 */
export type DepthSource = 'lidar' | 'camera' | 'fused' | LearnedKind;
export const DEPTH_SOURCES: readonly DepthSource[] = ['lidar', 'camera', 'fused', 'learned', 'learned-lidar'];
/**
 * The learned sources share one MoGe-2 run and differ in what fixes its scale: motion stereo
 * (camera-only), or half of the LiDAR returns, the other half scoring it.
 */
export type LearnedKind = 'learned' | 'learned-lidar';
export const LEARNED_KINDS: readonly LearnedKind[] = ['learned', 'learned-lidar'];

/** What is drawn over the camera strip. */
export type OverlayKind = 'none' | 'depth' | 'flow';
export const OVERLAY_KINDS: readonly OverlayKind[] = ['none', 'depth', 'flow'];

/** The orbit camera, in degrees and deck zoom; the target is in log-local metres, or null while following the car. */
export type SceneCamera = {orbit: number; pitch: number; zoom: number; target: [number, number, number] | null};
export const DEFAULT_SCENE_CAMERA: SceneCamera = {orbit: -120, pitch: 38, zoom: 3.4, target: null};
export const SCENE_ZOOM_RANGE = [0.5, 8] as const;

export const DEFAULT_OPTIONS: Omit<DemoOptions, 'features'> = {
  source: 'lidar',
  labelColors: false,
  overlay: 'depth',
  layers: {
    cloud: true,
    map: true,
    boxes: true,
    lanes: true,
    drivable: true,
    reference: false,
    detections: true,
    route: true,
    trajectory: true,
    flowField: false,
    occupancyForecast: false,
    onlineMapLines: false,
    onlineMapElevation: false
  },
  follow: true
};

/** URL parameter of each scene layer. A bare parameter turns a layer on, `=0` turns it off. */
const LAYER_PARAMETERS: Record<keyof SceneLayers, string> = {
  cloud: 'cloud',
  map: 'occupancyMap',
  boxes: 'boxes',
  detections: 'detections',
  lanes: 'lanes',
  drivable: 'drivable',
  reference: 'referenceMap',
  route: 'route',
  trajectory: 'trajectory',
  flowField: 'occupancyVelocity',
  occupancyForecast: 'occupancyForecast',
  onlineMapLines: 'onlineMapLines',
  onlineMapElevation: 'onlineMapElevation'
};

export type ViewUrl = {
  options: DemoOptions;
  /** Zero-based sweep index; the URL counts from one, as the transport does. */
  frame: number;
  camera: SceneCamera;
};

function readFlag(params: URLSearchParams, key: string, fallback: boolean): boolean {
  const value = params.get(key);
  if (value === null) return fallback;
  return !['0', 'false', 'off', 'no'].includes(value.toLowerCase());
}

function writeFlag(params: URLSearchParams, key: string, value: boolean, fallback: boolean): void {
  if (value === fallback) params.delete(key);
  else params.set(key, value ? '' : '0');
}

function writeValue(params: URLSearchParams, key: string, value: string | null): void {
  if (value === null) params.delete(key);
  else params.set(key, value);
}

const round = (value: number, places: number) => Number(value.toFixed(places));

export function readCamera(value: string | null): SceneCamera {
  const numbers = value?.split(',').map(Number) ?? [];
  if ((numbers.length !== 3 && numbers.length !== 6) || !numbers.every(Number.isFinite)) return DEFAULT_SCENE_CAMERA;
  const [orbit, pitch, zoom, x, y, z] = numbers;
  return {
    orbit,
    pitch: Math.max(-90, Math.min(90, pitch)),
    zoom: Math.max(SCENE_ZOOM_RANGE[0], Math.min(SCENE_ZOOM_RANGE[1], zoom)),
    target: numbers.length === 6 ? [x, y, z] : null
  };
}

/** `orbit,pitch,zoom`, then `,x,y,z` when the camera is parked away from the car; null at the default. */
export function formatCamera(camera: SceneCamera): string | null {
  const view = [round(camera.orbit, 1), round(camera.pitch, 1), round(camera.zoom, 2)];
  const target = camera.target?.map(value => round(value, 1)) ?? [];
  const fallback = DEFAULT_SCENE_CAMERA;
  if (!target.length && view[0] === fallback.orbit && view[1] === fallback.pitch && view[2] === fallback.zoom) return null;
  return [...view, ...target].join(',');
}

export function readViewUrl(params: URLSearchParams): ViewUrl {
  const source = params.get('source');
  const overlay = params.get('overlay');
  const layers = Object.fromEntries(
    Object.entries(LAYER_PARAMETERS).map(([layer, key]) =>
      [layer, readFlag(params, key, DEFAULT_OPTIONS.layers[layer as keyof SceneLayers])])
  ) as SceneLayers;
  const follow = readFlag(params, 'follow', DEFAULT_OPTIONS.follow);
  const camera = readCamera(params.get('camera'));
  const frame = Math.floor(Number(params.get('frame')));
  return {
    options: {
      source: DEPTH_SOURCES.includes(source as DepthSource) ? source as DepthSource : DEFAULT_OPTIONS.source,
      overlay: OVERLAY_KINDS.includes(overlay as OverlayKind) ? overlay as OverlayKind : DEFAULT_OPTIONS.overlay,
      labelColors: readFlag(params, 'labelColors', DEFAULT_OPTIONS.labelColors),
      layers,
      follow,
      features: readFeatureOptions(params)
    },
    frame: Number.isFinite(frame) && frame > 1 ? frame - 1 : 0,
    camera: follow ? {...camera, target: null} : camera
  };
}

export function writeViewUrl(params: URLSearchParams, {options, frame, camera}: ViewUrl): void {
  writeValue(params, 'source', options.source === DEFAULT_OPTIONS.source ? null : options.source);
  writeValue(params, 'overlay', options.overlay === DEFAULT_OPTIONS.overlay ? null : options.overlay);
  for (const group of ['schedule', 'occupancy', 'sceneFlow', 'onlineMap'] as const) {
    writeFeatureOptions(params, options.features, group);
  }
  for (const [layer, key] of Object.entries(LAYER_PARAMETERS) as [keyof SceneLayers, string][]) {
    writeFlag(params, key, options.layers[layer], DEFAULT_OPTIONS.layers[layer]);
  }
  writeFlag(params, 'labelColors', options.labelColors, DEFAULT_OPTIONS.labelColors);
  writeFlag(params, 'follow', options.follow, DEFAULT_OPTIONS.follow);
  writeValue(params, 'frame', frame > 0 ? String(frame + 1) : null);
  writeValue(params, 'camera', formatCamera(options.follow ? {...camera, target: null} : camera));
}

/** A query string people can read: commas left bare, and switches without a trailing `=`. */
export function formatSearch(params: URLSearchParams): string {
  const query = params.toString().replaceAll('%2C', ',').replace(/=(?=&|$)/g, '');
  return query ? `?${query}` : '';
}
