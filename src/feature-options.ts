export type PoseSource = 'recorded' | 'odometry';
export type SceneFlowView = 'fused' | 'lidar' | 'camera';

export type FeatureOptions = {
  schedule: 'fixed' | 'adaptive';
  k: 1 | 2 | 3;
  occupancy: 'off' | PoseSource;
  sceneFlow: 'off' | PoseSource;
  sceneFlowView: SceneFlowView;
  onlineMap: 'off' | PoseSource;
};

const poseSource = (value: string | null) => value === 'recorded' || value === 'odometry' ? value : 'off';

export function readFeatureOptions(params: URLSearchParams): FeatureOptions {
  const k = params.get('k');
  const view = params.get('sceneFlowView');
  return {
    schedule: params.get('schedule') === 'adaptive' ? 'adaptive' : 'fixed',
    k: k === '1' ? 1 : k === '3' ? 3 : 2,
    occupancy: poseSource(params.get('occupancy')),
    sceneFlow: poseSource(params.get('sceneFlow')),
    onlineMap: poseSource(params.get('onlineMap')),
    sceneFlowView: view === 'lidar' || view === 'camera' ? view : 'fused'
  };
}

export function writeFeatureOptions(
  params: URLSearchParams, options: FeatureOptions, group: 'schedule' | 'occupancy' | 'sceneFlow' | 'onlineMap'
): void {
  const {schedule, k, occupancy, sceneFlow, sceneFlowView} = options;
  const flag = (key: string, value: string | null) => {
    if (value === null) params.delete(key);
    else params.set(key, value);
  };
  if (group === 'schedule') {
    flag('schedule', schedule === 'adaptive' ? 'adaptive' : null);
    flag('k', schedule === 'adaptive' && k !== 2 ? String(k) : null);
  } else if (group === 'occupancy') {
    flag('occupancy', occupancy === 'off' ? null : occupancy);
  } else if (group === 'onlineMap') {
    flag('onlineMap', options.onlineMap === 'off' ? null : options.onlineMap);
  } else {
    flag('sceneFlow', sceneFlow === 'off' ? null : sceneFlow);
    flag('sceneFlowView', sceneFlow !== 'off' && sceneFlowView !== 'fused' ? sceneFlowView : null);
  }
}

export function featureSettingsChanged(current: FeatureOptions, next: FeatureOptions): boolean {
  return current.schedule !== next.schedule ||
    (next.schedule === 'adaptive' && current.k !== next.k) ||
    current.occupancy !== next.occupancy ||
    current.onlineMap !== next.onlineMap ||
    current.sceneFlow !== next.sceneFlow ||
    (next.sceneFlow !== 'off' && current.sceneFlowView !== next.sceneFlowView);
}

const LAYER_PARAMETERS = {
  flowField: 'occupancyVelocity',
  occupancyForecast: 'occupancyForecast',
  onlineMapLines: 'onlineMapLines',
  onlineMapElevation: 'onlineMapElevation'
} as const;

export type UrlLayer = keyof typeof LAYER_PARAMETERS;

export function isUrlLayer(key: string): key is UrlLayer {
  return Object.hasOwn(LAYER_PARAMETERS, key);
}

export function readUrlLayers(params: URLSearchParams): Record<UrlLayer, boolean> {
  return {
    flowField: params.has(LAYER_PARAMETERS.flowField),
    occupancyForecast: params.has(LAYER_PARAMETERS.occupancyForecast),
    onlineMapLines: params.has(LAYER_PARAMETERS.onlineMapLines),
    onlineMapElevation: params.has(LAYER_PARAMETERS.onlineMapElevation)
  };
}

export function writeUrlLayer(params: URLSearchParams, key: UrlLayer, enabled: boolean): void {
  if (enabled) params.set(LAYER_PARAMETERS[key], '');
  else params.delete(LAYER_PARAMETERS[key]);
}
