import {GPUResources, StageGraph, addKernel, type Column} from '../gpu/resources';
import {WORK_PIXELS, getCameraTableWGSL, type RigCamera} from '../perception/rig';

export type DepthRaster = {depth: Column<'float32'>; validity: Column<'uint32'>};
export type DepthCarryPlacement = {cameraTable: Column<'float32'>; frameTable: Column<'float32'>};
type CameraGrid = Pick<RigCamera, 'index' | 'width' | 'height'>;

/** Makes a camera-indexed membership column upload, checking before queueing any work. */
export function cameraMembershipFlags(cameraCount: number, cameras: readonly number[]): Uint32Array {
  const flags = new Uint32Array(cameraCount);
  for (const camera of cameras) {
    if (!Number.isInteger(camera) || camera < 0 || camera >= cameraCount || flags[camera]) {
      throw new RangeError(`Invalid or duplicate camera index: ${camera}`);
    }
    flags[camera] = 1;
  }
  return flags;
}

const FRAME_POSE_WGSL = /* wgsl */ `
  fn frameRotation() -> mat3x3f {
    return transpose(mat3x3f(
      vec3f(frameTable[0], frameTable[1], frameTable[2]),
      vec3f(frameTable[4], frameTable[5], frameTable[6]),
      vec3f(frameTable[8], frameTable[9], frameTable[10])
    ));
  }
  fn frameTranslation() -> vec3f {
    return vec3f(frameTable[3], frameTable[7], frameTable[11]);
  }
`;

/** Cameras keep the original depth and pose of their last inference. Warps never become keys. */
export class DepthCarry {
  private readonly id: string;
  private readonly rig: readonly CameraGrid[];
  private readonly placement?: DepthCarryPlacement;
  private readonly keyDepth: Column<'float32'>;
  private readonly keyPose?: Column<'float32'>;
  private readonly splatted?: Column<'uint32'>;
  private readonly emptyKeys: Float32Array;

  constructor(
    resources: GPUResources,
    id: string,
    rig: readonly CameraGrid[],
    placement?: DepthCarryPlacement
  ) {
    this.id = id;
    this.rig = rig;
    this.placement = placement;
    const pixels = rig.length * WORK_PIXELS;
    this.keyDepth = resources.column(`${id}-key-depth`, 'float32', pixels);
    this.emptyKeys = new Float32Array(pixels);
    if (placement) {
      this.keyPose = resources.column(`${id}-key-pose`, 'float32', 12 * rig.length);
      this.splatted = resources.column(`${id}-splatted`, 'uint32', pixels);
    }
  }

  reset(): void {
    this.keyDepth.buffer.write(this.emptyKeys);
  }

  /** Carries every key to the current pose without changing which frame supplied it. */
  addPreview(graph: StageGraph, output: DepthRaster, missing: 'zero' | 'nan' = 'zero'): void {
    this.addCarry(graph, [], undefined, output, missing, false);
  }

  /**
   * A membership column lets one compiled graph accept arbitrary subsets. After a preview at the
   * same pose, resolve only the new keys and retain the other rows of the preview raster.
   */
  add(
    graph: StageGraph,
    members: readonly number[] | Column<'uint32'>,
    estimate: DepthRaster,
    output: DepthRaster,
    missing: 'zero' | 'nan' = 'zero',
    reusePreview = false
  ): void {
    this.addCarry(graph, members, estimate, output, missing, reusePreview);
  }

  private addCarry(
    graph: StageGraph,
    members: readonly number[] | Column<'uint32'>,
    estimate: DepthRaster | undefined,
    output: DepthRaster,
    missing: 'zero' | 'nan',
    reusePreview: boolean
  ): void {
    const {id, rig, placement, keyPose, splatted, keyDepth} = this;
    const dynamic = 'buffer' in members;
    if (dynamic && members.length !== rig.length) throw new RangeError('Expected one membership flag per camera');
    const allPixels = rig.length * WORK_PIXELS;
    const warp = placement && keyPose && splatted ? {placement, keyPose, splatted} : undefined;
    const hasCarried = dynamic || rig.some(camera => !members.includes(camera.index));
    const splat = warp && hasCarried && !reusePreview;
    const membership = dynamic ? [['membership', members]] as const : [];
    const membersWGSL = /* wgsl */ `
      ${dynamic ? '' : `const MEMBERS = array<bool, ${rig.length}>(${rig.map(camera => members.includes(camera.index)).join(', ')});`}
      fn fresh(camera: u32) -> bool { return ${dynamic ? 'membership[camera] != 0u' : 'MEMBERS[camera]'}; }
      const EMPTY = 0xffffffffu;
    `;
    const missingDepth = missing === 'nan' ? 'bitcast<f32>(0x7fc00000u | index)' : '0.0';

    if (estimate) addKernel(graph, {
      id: `${id}-capture-key`,
      invocationCount: allPixels,
      bindings: [
        ['estimate', estimate.depth],
        ['estimateValidity', estimate.validity],
        ['keyDepth', keyDepth, 'write'],
        ...(warp ? [
          ['cameraTable', warp.placement.cameraTable],
          ['frameTable', warp.placement.frameTable],
          ['keyPose', warp.keyPose, 'write']
        ] as const : []),
        ...(splat ? [['splatted', warp.splatted, 'write']] as const : []),
        ...membership
      ],
      declarations: membersWGSL + (warp
        ? getCameraTableWGSL(rig.length) + FRAME_POSE_WGSL
        : `const WORK_PIXELS = ${WORK_PIXELS}u;`),
      body: /* wgsl */ `
        let camera = index / WORK_PIXELS;
        ${splat ? 'splatted[index] = EMPTY;' : ''}
        if (!fresh(camera)) { return; }
        let bits = bitcast<u32>(estimate[index]);
        // Key zero means empty. Exclude NaNs, infinities and nonpositive estimates.
        keyDepth[index] = select(0.0, estimate[index],
          estimateValidity[index] != 0u && bits > 0u && bits < 0x7f800000u);
        ${warp ? /* wgsl */ `
        if (index % WORK_PIXELS == 0u) {
          let view = loadRigCamera(camera);
          let rotation = frameRotation() * transpose(view.rotation);
          let translation = frameTranslation() - rotation * view.translation;
          for (var row = 0u; row < 3u; row++) {
            let first = 12u * camera + 4u * row;
            keyPose[first] = rotation[0][row];
            keyPose[first + 1u] = rotation[1][row];
            keyPose[first + 2u] = rotation[2][row];
            keyPose[first + 3u] = translation[row];
          }
        }` : ''}
      `
    });
    if (splat) {
      if (!estimate) addKernel(graph, {
        id: `${id}-clear-preview`,
        invocationCount: allPixels,
        bindings: [['splatted', warp.splatted, 'write']],
        body: 'splatted[index] = 0xffffffffu;'
      });
      addKernel(graph, {
        id: `${id}-splat-key`,
        invocationCount: allPixels,
        bindings: [
          ['keyDepth', keyDepth],
          ['splatted', warp.splatted, 'atomic'],
          ['cameraTable', warp.placement.cameraTable],
          ['frameTable', warp.placement.frameTable],
          ['keyPose', warp.keyPose],
          ...membership
        ],
        declarations: membersWGSL + getCameraTableWGSL(rig.length) + FRAME_POSE_WGSL,
        body: /* wgsl */ `
          let camera = index / WORK_PIXELS;
          let depth = keyDepth[index];
          if (fresh(camera) || depth == 0.0) { return; }
          let view = loadRigCamera(camera);
          let local = index % WORK_PIXELS;
          let pixel = vec2f(f32(local % view.size.x), f32(local / view.size.x));
          let point = vec3f((pixel - view.principal) / view.focal, 1.0) * depth;
          let base = 12u * camera;
          let world = vec3f(
            dot(vec3f(keyPose[base], keyPose[base + 1u], keyPose[base + 2u]), point) + keyPose[base + 3u],
            dot(vec3f(keyPose[base + 4u], keyPose[base + 5u], keyPose[base + 6u]), point) + keyPose[base + 7u],
            dot(vec3f(keyPose[base + 8u], keyPose[base + 9u], keyPose[base + 10u]), point) + keyPose[base + 11u]
          );
          let ego = transpose(frameRotation()) * (world - frameTranslation());
          let projection = projectToRigCamera(view, camera, ego);
          if (projection.pixel >= 0) {
            // The bits of positive floats sort by depth, so the nearest surface wins.
            atomicMin(&splatted[u32(projection.pixel)], bitcast<u32>(projection.depth));
          }
        `
      });
    }
    addKernel(graph, {
      id: `${id}-resolve`,
      invocationCount: allPixels,
      bindings: [
        ['keyDepth', keyDepth],
        ['depth', output.depth, 'write'],
        ['validity', output.validity, 'write'],
        ...(splat ? [['splatted', warp.splatted]] as const : []),
        ...(splat || reusePreview ? membership : [])
      ],
      declarations: `const WORK_PIXELS = ${WORK_PIXELS}u;` +
        (splat || reusePreview ? membersWGSL : '') +
        (splat ? holeFillWGSL(rig) : ''),
      body: /* wgsl */ `
        ${reusePreview ? 'if (!fresh(index / WORK_PIXELS)) { return; }' : ''}
        var value = keyDepth[index];
        ${splat ? /* wgsl */ `
        let camera = index / WORK_PIXELS;
        if (!fresh(camera)) {
          let bits = splatted[index];
          value = select(0.0, bitcast<f32>(bits), bits != EMPTY);
          if (bits == EMPTY) { value = fillHole(camera, index % WORK_PIXELS); }
        }` : ''}
        let valid = value > 0.0;
        depth[index] = select(${missingDepth}, value, valid);
        validity[index] = u32(valid);
      `
    });
  }
}

function holeFillWGSL(rig: readonly CameraGrid[]): string {
  return /* wgsl */ `
    const SIZES = array<vec2i, ${rig.length}>(${rig.map(camera => `vec2i(${camera.width}, ${camera.height})`).join(', ')});
    const AXES = array<vec2i, 4>(vec2i(1, 0), vec2i(0, 1), vec2i(1, 1), vec2i(1, -1));

    fn splattedDepth(camera: u32, size: vec2i, pixel: vec2i) -> f32 {
      if (any(pixel < vec2i(0)) || any(pixel >= size)) { return 0.0; }
      let bits = splatted[camera * WORK_PIXELS + u32(pixel.y * size.x + pixel.x)];
      return select(0.0, bitcast<f32>(bits), bits != EMPTY);
    }

    fn sameSurface(a: f32, b: f32) -> bool {
      return min(a, b) > 0.0 && abs(a - b) <= max(0.25, 0.12 * min(a, b));
    }

    fn fillHole(camera: u32, local: u32) -> f32 {
      let size = SIZES[camera];
      let pixel = vec2i(i32(local) % size.x, i32(local) / size.x);
      var depth = 0.0;
      var farther = 0.0;
      var secondFarther = 0.0;
      var farthestEvidence = 0.0;
      for (var axis = 0u; axis < 4u; axis++) {
        let delta = AXES[axis];
        var a = splattedDepth(camera, size, pixel - delta);
        var b = splattedDepth(camera, size, pixel + delta);
        if (axis < 2u) {
          secondFarther = max(secondFarther, min(farther, max(a, b)));
          secondFarther = max(secondFarther, min(a, b));
          farther = max(farther, max(a, b));
        }
        let da = select(1.0, 2.0, a == 0.0);
        let db = select(1.0, 2.0, b == 0.0);
        // A two-pixel search along rows/columns bridges larger cracks. Keep diagonal support
        // at one pixel because a longer diagonal spans more image and can cross thin objects.
        if (axis < 2u && a == 0.0) { a = splattedDepth(camera, size, pixel - 2 * delta); }
        if (axis < 2u && b == 0.0) { b = splattedDepth(camera, size, pixel + 2 * delta); }
        farthestEvidence = max(farthestEvidence, max(a, b));
        if (sameSurface(a, b)) {
          // Inverse depth is linear along the image of a plane. Prefer the farther supported
          // layer if two directions disagree at an occlusion boundary.
          depth = max(depth, (da + db) / (db / a + da / b));
        }
      }
      if (sameSurface(farther, secondFarther)) {
        // At the edge of a splatted region, allow two agreeing immediate neighbours to fill
        // from one side. Use the farther pair so an isolated foreground cannot grow.
        depth = max(depth, 2.0 / (1.0 / farther + 1.0 / secondFarther));
      }
      if (farthestEvidence > max(1.2 * depth, depth + 0.25)) {
        // Diagonal and two-pixel axial returns can also reveal an occlusion. Leave the
        // hole open when the agreeing neighbours only support the foreground.
        return 0.0;
      }
      return depth;
    }
  `;
}
