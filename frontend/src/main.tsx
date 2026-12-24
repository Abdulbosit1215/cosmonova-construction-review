/// <reference types="vite/client" />
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
const entry = import.meta.env.MODE === 'public-demo' ? import('./PublicMap') : import('./App');
entry.then(({ default: View }) => {
  createRoot(document.getElementById('root')!).render(<StrictMode><View /></StrictMode>);
});
