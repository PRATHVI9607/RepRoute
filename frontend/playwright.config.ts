import { defineConfig, devices } from '@playwright/test'
import { fileURLToPath } from 'node:url'

const API_PORT = 8765
const WEB_PORT = 4179
const web = `http://127.0.0.1:${WEB_PORT}`
const fixtures = fileURLToPath(new URL('./tests/fixtures/work', import.meta.url))
// Fixture data only; override E2E_BACKEND_CMD where FastAPI is installed in the active environment.
const backendCmd = process.env.E2E_BACKEND_CMD ?? `uv run --no-sync --offline --with fastapi --with uvicorn python -m uvicorn app.main:app --port ${API_PORT}`

export default defineConfig({
  testDir: './e2e',
  outputDir: './e2e/.results',
  timeout: 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: { baseURL: web, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', testIgnore: /mobile/, use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', testMatch: /mobile/, use: { ...devices['Pixel 5'] } },
  ],
  webServer: [
    { command: backendCmd, cwd: '../backend', url: `http://127.0.0.1:${API_PORT}/api/health`, reuseExistingServer: false, timeout: 120_000,
      env: { PYTHONPATH: '.', KAI_WORK: fixtures, REPROUTE_CORS_ORIGINS: web } },
    { command: `VITE_API_BASE_URL=http://127.0.0.1:${API_PORT}/api npx vite build --outDir dist-e2e && npx vite preview --outDir dist-e2e --host 127.0.0.1 --port ${WEB_PORT} --strictPort`,
      url: web, reuseExistingServer: false, timeout: 600_000 },
  ],
})
