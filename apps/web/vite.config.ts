import path from 'node:path'
import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    proxy: {
      '/api/fastapi': {
        target: process.env.VITE_FASTAPI_URL || 'http://localhost:8000',
        changeOrigin: true,
        rewrite: p => p.replace(/^\/api\/fastapi/, ''),
      },
      '/api/express': {
        target: process.env.VITE_EXPRESS_URL || 'http://localhost:3000',
        changeOrigin: true,
        rewrite: p => p.replace(/^\/api\/express/, ''),
      },
    },
  },
})
