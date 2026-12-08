import react, {reactCompilerPreset} from '@vitejs/plugin-react';
import babel from '@rolldown/plugin-babel';
import {defineConfig} from 'vite';

// https://vite.dev/config/
export default defineConfig({
  // GitHub Pages serves the build under /<repo>/; the deploy workflow sets PAGES_BASE.
  base: process.env.PAGES_BASE ?? '/',
  plugins: [react(), babel({presets: [reactCompilerPreset()]})],
  optimizeDeps: {
    // The toolkit entry points are large barrels. Naming them lets Vite bundle each once up front
    // instead of discovering them, and re-optimizing, on the first page load.
    include: [
      'apache-arrow',
      '@luma-contributors/analysis/analysis-core',
      '@luma-contributors/analysis/raster-analysis',
      '@luma-contributors/analysis/pointcloud-analysis',
      '@luma.gl/graph/gpu-pointcloud'
    ]
  },
  build: {target: 'esnext'}
});
