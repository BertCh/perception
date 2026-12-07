// Two test projects, as in the luma-contributors perception examples: "node" for pure CPU checks
// and "headless" for GPU pipelines in headless Chromium with WebGPU, checked against CPU oracles.
//
// Vitest runs its own Vite server, separate from `npm run dev`: the dev server's command lock only
// covers the Vite CLI. A separate cache directory keeps the two dependency optimizers apart.

import {playwright} from '@vitest/browser-playwright';
import {defineConfig} from 'vitest/config';

export default defineConfig({
  cacheDir: 'node_modules/.vitest',
  optimizeDeps: {
    include: [
      '@loaders.gl/tables/arrow',
      '@loaders.gl/tables/arrow/parser',
      '@luma-contributors/analysis/analysis-core',
      '@luma-contributors/analysis/gpu-spatial-analysis',
      '@luma-contributors/analysis/gpu-terrain',
      '@luma-contributors/analysis/raster-analysis',
      '@luma-contributors/analysis/pointcloud-analysis',
      '@luma.gl/graph/gpu-pointcloud'
    ]
  },
  test: {
    projects: [
      {
        extends: true,
        test: {name: 'node', include: ['test/**/*.node.spec.ts'], environment: 'node', allowOnly: false}
      },
      {
        extends: true,
        test: {
          name: 'headless',
          include: ['test/**/*.browser.spec.ts'],
          allowOnly: false,
          // One GPU device per file; files share the adapter, so run them one at a time.
          fileParallelism: false,
          testTimeout: 180_000,
          hookTimeout: 60_000,
          browser: {
            enabled: true,
            headless: true,
            provider: playwright({
              launchOptions: {
                // Full Chromium rather than the headless shell, which has no WebGPU adapter.
                channel: 'chromium',
                args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
              }
            }),
            instances: [{browser: 'chromium'}]
          }
        }
      }
    ]
  }
});
