const SERVICE = 'http://127.0.0.1:8765'

export interface ReplayRow {
  sequence: number
  rep?: number
  flag?: string
  bytes?: number
  latency_ms?: number
  decision?: number
}
export interface ReplayStatus {
  state: 'idle' | 'queued' | 'running' | 'completed' | 'failed'
  error?: string
  summary?: { n_windows?: number; delivered_windows?: number }
  rows?: ReplayRow[]
}
export interface ReplayInput {
  windows: string
  bundle: string
  output: string
  participant_index: number
  count: number
  period_ms: number
}
async function request(path: string, token: string, body?: ReplayInput): Promise<ReplayStatus> {
  const response = await fetch(`${SERVICE}${path}`, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json', 'X-Replay-Token': token },
    ...(body ? { body: JSON.stringify(body) } : {}),
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Replay service rejected the request')
  }
  return response.json() as Promise<ReplayStatus>
}
export const replayApi = {
  start: (token: string, body: ReplayInput) => request('/runs', token, body),
  current: (token: string) => request('/runs/current', token),
}
