// Serialize uploads and options changes on the one frame resident on the GPU.

type FrameRequest = {frameIndex: number; seek: boolean};

type FrameWorkHooks<Options> = {
  displayedFrame(): number | undefined;
  playing(): boolean;
  stopped(): boolean;
  settingsChanged(current: Options, next: Options): boolean;
  keepSettings(current: Options, next: Options): Options;
  configure(previous: Options, next: Options): void;
  showOptions(previous: Options, next: Options): Promise<void>;
  step(request: FrameRequest, options: Options, invalidated: boolean): Promise<void>;
  /** Optional resident-frame work, run after pending options and uploads. */
  settled?(): Promise<void> | undefined;
  fail(error: unknown): void;
};

export class FrameWork<Options> {
  private readonly hooks: FrameWorkHooks<Options>;
  private applied: Options;
  private pending: {options: Options; displayApplied: boolean} | null = null;
  private frame: FrameRequest | null = null;
  private active = false;

  constructor(options: Options, hooks: FrameWorkHooks<Options>) {
    this.applied = options;
    this.hooks = hooks;
  }

  get options(): Options {
    return this.applied;
  }

  get busy(): boolean {
    return this.active;
  }

  setOptions(options: Options): Promise<void> {
    this.pending = {options, displayApplied: false};
    return this.flush();
  }

  request(frameIndex: number, seek = false): Promise<void> {
    this.frame = {frameIndex, seek};
    return this.flush();
  }

  async flush(): Promise<void> {
    const hooks = this.hooks;
    if (this.active || hooks.stopped()) return;
    this.active = true;
    try {
      while (!hooks.stopped()) {
        const pending = this.pending;
        if (pending) {
          const previous = this.applied;
          const restart = hooks.settingsChanged(previous, pending.options);
          const playing = hooks.playing();
          // GPU settings wait for the next upload during playback. Service any source switch
          // on the resident frame before taking that request.
          if (restart && playing && !pending.displayApplied) {
            pending.displayApplied = true;
            this.applied = hooks.keepSettings(previous, pending.options);
            await hooks.showOptions(previous, this.applied);
            continue;
          }
          if (!restart || !playing || this.frame) {
            this.pending = null;
            this.applied = pending.options;
            if (!restart) {
              await hooks.showOptions(previous, this.applied);
              continue;
            }

            hooks.configure(previous, this.applied);
            const displayed = hooks.displayedFrame();
            const request = playing || displayed === undefined
              ? this.takeFrame()
              : {frameIndex: displayed, seek: false};
            if (request) await hooks.step(request, this.applied, true);
            continue;
          }
        }

        const request = this.takeFrame();
        if (request) {
          await hooks.step(request, this.applied, false);
          continue;
        }
        const task = hooks.settled?.();
        if (!task) break;
        await task;
      }
    } catch (error) {
      hooks.fail(error);
    } finally {
      this.active = false;
    }
  }

  private takeFrame(): FrameRequest | null {
    const request = this.frame;
    this.frame = null;
    return request;
  }
}

/** One live allocation, disposed before a replacement can bind new GPU resources. */
export class FeatureResource<Key, Resource> {
  private entry: {key: Key; resource: Resource} | null = null;
  private readonly create: (key: Key) => Resource;
  private readonly release: (resource: Resource) => void;

  constructor(create: (key: Key) => Resource, release: (resource: Resource) => void) {
    this.create = create;
    this.release = release;
  }

  get value(): Resource | null {
    return this.entry?.resource ?? null;
  }

  set(key: Key | null): void {
    if (this.entry?.key === key) return;
    const previous = this.entry;
    this.entry = null;
    if (previous) this.release(previous.resource);
    if (key !== null) this.entry = {key, resource: this.create(key)};
  }
}
