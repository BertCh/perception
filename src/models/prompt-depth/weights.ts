/** Converted PromptDA-S weights served from the local, gitignored model mirror. */
export const PROMPTDA_WEIGHTS_URL = `${import.meta.env.BASE_URL}data/models/promptda-vits/`;
const LAYOUT_FILE = 'promptda-vits-layout.json';

type Tensor = {buffer: number; offset: number; shape: number[]};

export type PromptDepthWeights = {
  layout: {
    model: 'prompt-depth-anything-vits';
    bufferLengths: number[];
    shardFiles: string[];
    sha256: string[];
    tensors: Record<string, Tensor>;
  };
  shards: Float32Array[];
};

/** Returns null if the model has not been converted, and rejects incomplete or corrupt shards. */
export async function loadPromptDepthWeights(base = PROMPTDA_WEIGHTS_URL): Promise<PromptDepthWeights | null> {
  const root = base.endsWith('/') ? base : `${base}/`;
  const response = await fetch(root + LAYOUT_FILE);
  if (!response.ok || !(response.headers.get('content-type') ?? '').includes('json')) return null;
  const layout: PromptDepthWeights['layout'] = await response.json();
  if (layout.model !== 'prompt-depth-anything-vits' || !layout.shardFiles.length ||
    layout.shardFiles.length !== layout.bufferLengths.length || layout.shardFiles.length !== layout.sha256.length) {
    throw new Error('Invalid PromptDA-S weight layout');
  }
  const shards = await Promise.all(layout.shardFiles.map(async (file, index) => {
    const shard = await fetch(root + file);
    if (!shard.ok) throw new Error(`Cannot fetch PromptDA-S shard ${file}: HTTP ${shard.status}`);
    const bytes = await shard.arrayBuffer();
    if (bytes.byteLength !== 4 * layout.bufferLengths[index]) {
      throw new Error(`PromptDA-S shard ${file} has the wrong size`);
    }
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    const hex = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
    if (hex !== layout.sha256[index]) throw new Error(`PromptDA-S shard ${file} fails its digest`);
    return new Float32Array(bytes);
  }));
  return {layout, shards};
}
