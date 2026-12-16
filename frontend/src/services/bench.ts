import type {
  BenchConfig,
  BenchRunInput,
  BenchRunStatus,
} from '../types/bench'

const SERVICE = (import.meta.env.VITE_BENCH_SERVICE_URL ?? 'http://127.0.0.1:8766').replace(/\/$/, '')

async function request<T>(path: string, token: string, body?: BenchRunInput): Promise<T> {
  const response = await fetch(`${SERVICE}${path}`, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json', 'X-Replay-Token': token },
    ...(body ? { body: JSON.stringify(body) } : {}),
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(
      typeof data.detail === 'string' ? data.detail : 'Local replay service rejected the request',
    )
  }
  return response.json() as Promise<T>
}

export const benchApi = {
  config: (token: string) => request<BenchConfig>('/config', token),
  start: (token: string, body: BenchRunInput) =>
    request<BenchRunStatus>('/runs', token, body),
  current: (token: string) => request<BenchRunStatus>('/runs/current', token),
}
