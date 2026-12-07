import {createRoot} from 'react-dom/client';
import './index.css';
import App from './App.tsx';

// No StrictMode: its development-only double mount would create two WebGPU devices on one canvas,
// and tearing down the first unconfigures the canvas the second is drawing to.
createRoot(document.getElementById('root')!).render(<App />);
