import '@testing-library/jest-dom/vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { LiveEdge } from '../src/pages/LiveEdge'
import { api } from '../src/services/api'
import type { LiveData } from '../src/types/live'

vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
afterEach(() => { cleanup(); vi.restoreAllMocks() })

const data: LiveData = {
  window_s: 300, status: 'streaming', last_seen_s: 2, peers: { 'pi:1': 3 },
  stats: { n: 3, n_windows: 3, windows_per_min: 42.5, wire_bytes_per_s: 120, rep_share: { r2b_wavelet: 2 / 3, edge_decision: 1 / 3 }, cloud_ms_median: 6.5, cloud_ms_p95: 9 },
  recent: [1, 2, 3].map(i => ({ window_id: i, rep_id: i === 3 ? 'edge_decision' : 'r2b_wavelet', payload_bytes: i === 3 ? 0 : 240, cloud_ms: 5 + i, t_unix: 1700000000 + i, peer: 'pi:1' })),
  health: { latest: { temp_c: 61.2, throttled: 0, mem_avail_mb: 700, edge_rss_mb: 40, load1: 0.5 }, series: [{ t_unix: 1, temp_c: 60 }, { t_unix: 2, temp_c: 61 }] },
}

function show(value: LiveData) {
  vi.spyOn(api, 'live').mockResolvedValue(value)
  render(<QueryClientProvider client={new QueryClient()}><LiveEdge /></QueryClientProvider>)
}

describe('LiveEdge', () => {
  it('shows status, KPIs, shares, health and the disclaimer', async () => {
    show(data)
    expect(await screen.findByText('Streaming')).toBeInTheDocument()
    expect(screen.getByText(/not a certified result/)).toBeInTheDocument()
    expect(screen.getByText('42.5')).toBeInTheDocument()
    expect(screen.getByText('67 %')).toBeInTheDocument()
    expect(screen.getByTestId('live-health-now')).toHaveTextContent('Temperature 61.2 C')
    expect(screen.getAllByRole('row')).toHaveLength(4)
  })
  it('says so when there is no data and no health feed', async () => {
    show({ ...data, status: 'no_data', last_seen_s: null, peers: {}, stats: null, recent: [], health: null })
    expect(await screen.findByText('No data')).toBeInTheDocument()
    expect(screen.getByText('No device health feed.')).toBeInTheDocument()
  })
})
