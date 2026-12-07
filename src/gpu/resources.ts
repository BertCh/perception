// GPU-resident columns and command-graph helpers shared by every perception stage.
// Adapted from the luma-contributors camera-rig example (MIT, vis.gl contributors).

import {Buffer, type Device} from '@luma.gl/core';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GraphBufferHandle,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';

const FORMAT_WORDS = {float32: 1, float32x2: 2, float32x3: 3, float32x4: 4, uint32: 1, sint32: 1};
export type ColumnFormat = keyof typeof FORMAT_WORDS;

/** One packed storage buffer that stays on the GPU between analysis and presentation. */
export type Column<Kind extends ColumnFormat = ColumnFormat> = {
  buffer: Buffer;
  format: Kind;
  /** Row count. */
  length: number;
};

export class GPUResources {
  readonly device: Device;
  private readonly buffers: Buffer[] = [];
  private readonly compiled: CompiledGPUCommandGraph<undefined>[] = [];

  constructor(device: Device) {
    this.device = device;
  }

  /** Allocates a storage column. Pass `Buffer.VERTEX` as extra usage for columns deck.gl draws. */
  column<Kind extends ColumnFormat>(
    id: string,
    format: Kind,
    length: number,
    initial?: Float32Array | Uint32Array | Int32Array,
    extraUsage = 0
  ): Column<Kind> {
    const buffer = this.device.createBuffer({
      id,
      byteLength: 4 * FORMAT_WORDS[format] * length,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST | extraUsage
    });
    this.buffers.push(buffer);
    if (initial) buffer.write(initial);
    return {buffer, format, length};
  }

  compile(graph: StageGraph): CompiledGPUCommandGraph<undefined> {
    const compiled = graph.compile();
    this.compiled.push(compiled);
    return compiled;
  }

  submit(graph: CompiledGPUCommandGraph<undefined>, id: string): void {
    const encoder = this.device.createCommandEncoder({id});
    try {
      graph.encode(encoder, {parameters: undefined});
      this.device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }

  destroy(): void {
    for (const graph of this.compiled.splice(0).reverse()) graph.destroy();
    for (const buffer of this.buffers.splice(0).reverse()) buffer.destroy();
  }
}

/** A command graph that imports each column once and hands out typed views of it. */
export class StageGraph extends GPUCommandGraph<undefined> {
  private readonly handles = new Map<Buffer, GraphBufferHandle>();

  view<Kind extends ColumnFormat>(
    column: Column<Kind>,
    length = column.length,
    firstRow = 0
  ): GraphDataView<Kind> {
    let handle = this.handles.get(column.buffer);
    if (!handle) {
      const {buffer} = column;
      handle = this.importBuffer(
        {id: `column-${this.handles.size}`, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      this.handles.set(buffer, handle);
    }
    return this.createDataView(handle, {
      format: column.format,
      length,
      byteOffset: 4 * FORMAT_WORDS[column.format] * firstRow
    });
  }
}

export type KernelBinding = readonly [name: string, column: Column, access?: 'write' | 'atomic'];

/**
 * Adds one linear WGSL compute kernel over whole columns. The body sees `index` in
 * `[0, invocationCount)` and each binding as a flat array of its scalar type.
 */
export function addKernel(
  graph: StageGraph,
  props: {
    id: string;
    invocationCount: number;
    bindings: readonly KernelBinding[];
    declarations?: string;
    body: string;
  }
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id: props.id,
      operation: 'argoverse-perception',
      invocationCount: props.invocationCount,
      declarations: props.declarations,
      body: props.body,
      bindings: props.bindings.map(([name, column, access]) => ({
        name,
        view: graph.view(column),
        access: access ? 'read_write' : 'read',
        type:
          access === 'atomic'
            ? 'atomic<u32>'
            : column.format === 'uint32'
              ? 'u32'
              : column.format === 'sint32'
                ? 'i32'
                : 'f32'
      }))
    })
  );
}

/** Wraps value and validity views as the buffer-backed raster band the toolkit operators take. */
export function rasterBand<Kind extends 'float32' | 'uint32'>(
  id: string,
  values: GraphDataView<Kind>,
  validity?: GraphDataView<'uint32'>
) {
  return {id, format: values.format, storage: {kind: 'buffer' as const, values}, validity};
}

export async function readColumn(column: Column): Promise<DataView> {
  const bytes = await column.buffer.readAsync();
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}
