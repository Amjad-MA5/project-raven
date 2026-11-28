import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // Raven's local processing server (abhay_core).
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
  test: {
    environment: 'node',
  },
});
