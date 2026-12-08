import '@testing-library/jest-dom/vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { BandwidthWhatIf, WhatIfView, speed } from '../src/components/demo/BandwidthWhatIf'
import type { WhatIf, WhatIfRow } from '../src/types/demo'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const row = (bw: number, cost: number, top: string): WhatIfRow => ({
  bandwidth_bps: bw,
  kai: { cost, bytes: 1716, slo_violation: bw < 1e5 ? 0.75 : 0, rate_certified: 1, shares: { r2a_wavelet: 0.4, [top]: 0.5, r0_raw: 0 }, top_rep: top },
  b14: { cost: 29, bytes: 29, slo_violation: 0 },
  cost_ratio: cost / 29,
})
const data: WhatIf = {
  dataset: 'sleepedf', experiment: 'e3', alpha: 0.05, deadline_ms: 250, grid: { link: 'static', n_sensors: 1, load: 0 },
  policies: { kai: 'kai_s1_v0', baseline: 'b14_edge_inference' }, options: { alphas: [0.05], deadlines_ms: [250, 1000] },
  source: 'transfer/sleepedf/experiments/e3/results.parquet', n_folds: 5,
  bandwidths: [row(64000, 46000, 'r6_bottleneck'), row(256000, 1716, 'r2b_wavelet'), row(1e6, 1716, 'r2b_wavelet')],
}

describe('bandwidth what-if', () => {
  it('formats link speeds', () => {
    expect(speed(64000)).toBe('64 kbit/s')
    expect(speed(5e6)).toBe('5 Mbit/s')
  })
  it('moves with the slider and compares Kai with b14', () => {
    render(<WhatIfView data={data} />)
    expect(screen.getByTestId('whatif-speed')).toHaveTextContent('1 Mbit/s')
    expect(screen.getByTestId('whatif-ratio')).toHaveTextContent('59.2×')
    fireEvent.change(screen.getByLabelText('Link speed'), { target: { value: '0' } })
    expect(screen.getByTestId('whatif-speed')).toHaveTextContent('64 kbit/s')
    expect(screen.getByTestId('whatif-rep')).toHaveTextContent('bottleneck')
    expect(screen.getByTestId('whatif-kai-cost')).toHaveTextContent('46000')
    expect(screen.getByText(/nothing interpolated or re-run/)).toBeInTheDocument()
  })
  it('fetches the stored grid and reports an unavailable one', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => data })
      .mockResolvedValueOnce({ ok: false, status: 404, json: async () => ({}) })
    vi.stubGlobal('fetch', fetchMock)
    render(<QueryClientProvider client={new QueryClient()}><BandwidthWhatIf /></QueryClientProvider>)
    await waitFor(() => expect(screen.getByTestId('whatif-speed')).toBeInTheDocument())
    expect(String(fetchMock.mock.calls[0][0])).toContain('/bandwidth-whatif?dataset=sleepedf&experiment=e3&deadline_ms=250')
    fireEvent.change(screen.getByLabelText('Dataset'), { target: { value: 'har' } })
    await waitFor(() => expect(screen.getByText(/Stored grid unavailable/)).toBeInTheDocument())
  })
})
