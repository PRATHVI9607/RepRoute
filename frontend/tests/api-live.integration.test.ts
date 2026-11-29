import { describe, expect, it } from 'vitest'
import { api } from '../src/services/api'

const liveTest = import.meta.env.VITE_LIVE_API === '1' ? it : it.skip

describe('live RepRoute API (requires backend at VITE_API_BASE_URL)', () => {
  liveTest('frontend service reads real dashboard contracts and comparison results', async () => {
    const [health, overview, representations, certification, selection, network, hypotheses, experiments] = await Promise.all([
      api.health(),
      api.overview(),
      api.section<{ items: Array<{ id: string }> }>('/representations'),
      api.section<{ safe_set_results_status: string; safe_set_results: unknown[] }>('/certification?experiment=e2'),
      api.section<{ policies: unknown[] }>('/selection-cost?experiment=e3'),
      api.section<{ rows: unknown[]; framing_overhead_bytes: number }>('/network-runtime?experiment=e7'),
      api.section<{ items: Array<{ id: string; status: string }> }>('/hypotheses'),
      api.section<{ items: Array<Record<string, unknown>> }>('/experiments?limit=2'),
    ])
    expect(health.status).toBe('ok')
    expect(overview.datasets.length).toBeGreaterThan(0)
    expect(representations.items.length).toBeGreaterThan(0)
    expect(certification.safe_set_results_status).toBe('available')
    expect(certification.safe_set_results.length).toBeGreaterThan(0)
    expect(selection.policies.length).toBeGreaterThan(0)
    expect(network.rows.length).toBeGreaterThan(0)
    expect(network.framing_overhead_bytes).toBe(28)
    expect(hypotheses.items).toHaveLength(8)
    expect(experiments.items.length).toBe(2)

    const runIds = experiments.items.map(row => String(row.run_id))
    const comparison = await api.section<{ status: string; reason: string | null }>(
      '/experiments/compare?' + runIds.map(id => 'run_ids=' + encodeURIComponent(id)).join('&'),
    )
    expect(['compatible', 'compatible_with_caveats', 'incompatible', 'cannot_establish']).toContain(comparison.status)
    if (comparison.status !== 'compatible') expect(comparison.reason).toBeTruthy()
  })
})
