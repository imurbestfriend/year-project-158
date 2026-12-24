import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'
const proxy = {
  '^/api/(lab/|forward$)': {
    target: process.env.API_URL || 'http://127.0.0.1:8000',
    rewrite: (p: string) => p.slice(4),
  },
}
export default defineConfig({
  plugins: [react(), tailwind()],
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'render', test: /node_modules\/zrender/ },
            { name: 'charts', test: /node_modules\/echarts/ },
          ],
        },
      },
    },
  },
  server: { proxy },
  preview: { proxy },
})
