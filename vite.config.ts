import fs from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'copy-field-data-logs',
      closeBundle() {
        const dstDir = path.resolve(__dirname, 'dist/data');
        for (const fname of ['haramain_drive.txt', 'real_osm_roads.json']) {
          const src = path.resolve(__dirname, 'data', fname);
          if (fs.existsSync(src)) {
            fs.mkdirSync(dstDir, { recursive: true });
            fs.copyFileSync(src, path.join(dstDir, fname));
          }
        }
      },
    },
  ],
  server: {
    watch: {
      ignored: ['**/data/**'],
    },
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    reporters: ['default'],
  },
});
