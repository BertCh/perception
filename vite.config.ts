import react, {reactCompilerPreset} from '@vitejs/plugin-react';
import babel from '@rolldown/plugin-babel';
import {defineConfig} from 'vite';

// https://vite.dev/config/
export default defineConfig({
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
