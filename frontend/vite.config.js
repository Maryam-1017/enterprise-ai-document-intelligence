import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Backend origin for the dev proxy. Override when the API runs elsewhere:
//   VITE_API_TARGET=http://127.0.0.1:8010 npm run dev
const target = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Bind IPv4 explicitly. Vite otherwise resolves "localhost" to ::1 only on
    // some Windows setups, which breaks tools that connect over 127.0.0.1.
    host: '127.0.0.1',
    // Same-origin API in dev: the browser never deals with CORS, and the
    // production build uses the same relative /api/v1 URLs unchanged.
    proxy: {
      '/api': { target, changeOrigin: true },
    },
  },
})
