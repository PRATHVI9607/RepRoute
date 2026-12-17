import '@testing-library/jest-dom/vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Bench } from '../src/pages/Bench'
import { LiveSlice } from '../src/components/bench/LiveSlice'
import { api } from '../src/services/api'
import type { BenchConfig, BenchEvidence, BenchRunStatus } from '../src/types/bench'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const evidence: BenchEvidence = {
  status: 'available',
  notice: 'Recorded evidence only; nothing is re-run by this endpoint.',
  sections: [
    {
      id: 'shhs',
      title: 'Sleep staging — SHHS',
      status: 'confirmatory',
      summary: 'Certified selection reduced total cost and met the risk and escalation checks.',
      metrics: [
        {
          label: 'Lower total cost vs best single family',
          value: '31.3%',
          detail: '95% CI 30.1–33.9% · E5 over 5 folds',
        },
      ],
      hypotheses: [
        { hypothesis: 'S-H2a', verdict: 'supported', p: '0.0068', holm_p: '0.0136' },
        { hypothesis: 'S-H3′', verdict: 'not supported', p: '1', holm_p: '1' },
      ],
      caveats: ['Confirmatory only for the pre-registered SHHS family; S-H3′ was not supported.'],
      sources: ['docs/research/results-shhs.md'],
    },
    {
      id: 'device',
      title: 'Device, link and load — Raspberry Pi 4',
      status: 'exploratory',
      summary: 'Exploratory product-readiness runs on one Raspberry Pi and one home network.',
      metrics: [{ label: 'Soak delivery', value: '500/500', detail: '0.71 h' }],
      hypotheses: [],
      caveats: ['Power saving mattered: the longer default soak saw Wi-Fi disconnects.'],
      sources: ['experiments/pi/2026-12-10/fault-report.md'],
    },
  ],
  unavailable: [],
}

const config: BenchConfig = {
  dataset_id: 'pu-v1',
  bundle_id: '801b7bb6c1a9',
  units: [0, 1],
  alphas: [0.02, 0.05, 0.1],
  link_rates_bps: [64000, 256000, 1000000],
  unit_windows: [40, 25],
  max_count: 2000,
  period_ms: 20,
  selector: 's1_greedy_safe',
  notice: 'Accelerated localhost replay of real processed windows; functional slice only.',
}

const completed: BenchRunStatus = {
  state: 'completed',
  summary: {
    dataset: 'pu-v1',
    bundle_id: '801b7bb6c1a9',
    unit_index: 1, bytes_saved_n_delivered: 20,
    alpha: 0.02,
    link_bps: 256000,
    n_windows: 20,
    delivered_windows: 20,
    total_wire_bytes: 5155,
    raw_wire_bytes_total: 164400,
    raw_wire_bytes_per_window: 8220,
    bytes_saved_pct: 96.86,
    decision_count: 20,
    disagreement_count: 0,
    decision_agreement_pct: 100,
    late_windows: 0,
    representations: { r6_bottleneck: 19, r2a_wavelet: 1 },
    independent_evaluation: false,
    notice: 'Accelerated functional replay of recorded windows; not a certified statistical result.',
  },
  rows: [
    {
      sequence: 0,
      rep: 'r6_bottleneck',
      flag: 'certified',
      bytes: 44,
      latency_ms: 2.5,
      decision: 2,
      late: false,
      safe: ['r0_raw', 'r2a_wavelet', 'r6_bottleneck'],
      raw_decision: 2,
    },
    {
      sequence: 1,
      rep: 'r2a_wavelet',
      flag: 'certified',
      bytes: 4319,
      latency_ms: 137.8,
      decision: 1,
      late: false,
      safe: ['r0_raw', 'r2a_wavelet', 'r6_bottleneck'],
      raw_decision: 1,
    },
  ],
}

function response(body: unknown, ok = true, status = 200) {
  return { ok, status, json: async () => body }
}

function renderBench(data: BenchEvidence = evidence) {
  vi.spyOn(api, 'benchEvidence').mockResolvedValue(data)
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <Bench />
    </QueryClientProvider>,
  )
}

describe('Bench recorded evidence', () => {
  it('puts the live replay first, then explains the page in plain language', async () => {
    renderBench()
    expect(
      screen.getByRole('heading', { name: /test the trade-off yourself/i }),
    ).toBeInTheDocument()
    const live = screen.getByRole('heading', { name: /run the live replay/i })
    const recorded = screen.getByRole('heading', { name: /what the committed experiments show/i })
    expect(live.compareDocumentPosition(recorded) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(await screen.findByText('31.3%')).toBeInTheDocument()
    expect(screen.queryByText(/SDG|evaluator/i)).not.toBeInTheDocument()
    expect(screen.getByText(/Recorded evidence/i)).toBeInTheDocument()
  })

  it('keeps cards scannable and reveals hypotheses and limitations on demand', async () => {
    renderBench()
    await screen.findByText('31.3%')
    expect(screen.queryByText('What to keep in mind')).not.toBeInTheDocument()
    expect(screen.queryByText('Where this comes from')).not.toBeInTheDocument()
    expect(screen.queryByText('docs/research/results-shhs.md')).not.toBeInTheDocument()
    expect(screen.queryByText('S-H3′')).not.toBeInTheDocument()
    const toggle = screen.getByRole('button', { name: /show details for sleep staging — shhs/i })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(toggle)
    expect(screen.getByText('S-H3′')).toBeInTheDocument()
    expect(screen.getByText('not supported')).toBeInTheDocument()
    expect(screen.getByText(/pre-registered SHHS family/i)).toBeInTheDocument()
    expect(screen.getByText('Limitations')).toBeInTheDocument()
    expect(screen.queryByText('Where this comes from')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /hide details for sleep staging — shhs/i }))
    expect(screen.queryByText('S-H3′')).not.toBeInTheDocument()
  })

  it('filters by scope and expands all visible details', async () => {
    renderBench()
    await screen.findByText('31.3%')
    expect(screen.getByTestId('bench-section-shhs')).toBeInTheDocument()
    expect(screen.getByTestId('bench-section-device')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /^exploratory/i }))
    expect(screen.queryByTestId('bench-section-shhs')).not.toBeInTheDocument()
    expect(screen.getByTestId('bench-section-device')).toBeInTheDocument()
    expect(screen.getByText('500/500')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /show all details/i }))
    expect(screen.getByText(/Power saving mattered/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /hide all details/i })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /^confirmatory/i }))
    expect(screen.getByTestId('bench-section-shhs')).toBeInTheDocument()
    expect(screen.queryByTestId('bench-section-device')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /^all/i }))
    expect(screen.getByTestId('bench-section-device')).toBeInTheDocument()
  })

  it('reports unavailable committed evidence without inventing sections', async () => {
    renderBench({
      status: 'unavailable',
      notice: 'Recorded evidence only; nothing is re-run by this endpoint.',
      sections: [],
      unavailable: [{ id: 'shhs', reason: 'Committed SHHS files are not available.' }],
    })
    expect(await screen.findByText(/Committed SHHS files are not available/)).toBeInTheDocument()
    expect(screen.queryByText('31.3%')).not.toBeInTheDocument()
  })

  it('shows an error when the read-only evidence endpoint fails', async () => {
    vi.spyOn(api, 'benchEvidence').mockRejectedValue(new Error('API request failed (500)'))
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Bench />
      </QueryClientProvider>,
    )
    expect(await screen.findByText(/Recorded evidence unavailable/i)).toBeInTheDocument()
  })
})

describe('Bench live slice', () => {
  it('connects, sends the token only in a header, polls and renders real-run fields', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(response(config))
      .mockResolvedValueOnce(response({ state: 'queued' }))
      .mockResolvedValueOnce(response(completed))
    vi.stubGlobal('fetch', fetchMock)
    render(<LiveSlice />)
    expect(screen.getByText(/Accelerated localhost replay/i)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText(/service token/i), { target: { value: 'test-secret' } })
    fireEvent.click(screen.getByRole('button', { name: /connect local service/i }))
    expect(await screen.findByLabelText(/test unit/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/risk budget/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/link speed/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /run real replay/i }))
    expect(await screen.findByText('5,155 B')).toBeInTheDocument()
    expect(screen.getByText('164,400 B')).toBeInTheDocument()
    expect(screen.getByText('96.9%')).toBeInTheDocument()
    expect(screen.getByText('20/20')).toBeInTheDocument()
    expect(screen.getByText('100%')).toBeInTheDocument()
    expect(screen.getAllByText(/bottleneck features/i).length).toBeGreaterThan(0)
    expect(screen.getByText(/not a certified statistical result/i)).toBeInTheDocument()
    expect(fetchMock.mock.calls[0][0]).toBe('http://127.0.0.1:8766/config')
    expect(fetchMock.mock.calls[1][1].headers['X-Replay-Token']).toBe('test-secret')
    for (const [url, options] of fetchMock.mock.calls) {
      expect(String(url)).not.toContain('test-secret')
      expect(options.headers['X-Replay-Token']).toBe('test-secret')
    }
  })

  it('defaults to the first held-out test unit, alpha 5 %, fastest link and up to 300 windows', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(response({ ...config, test_units: [1] })))
    render(<LiveSlice />)
    fireEvent.change(screen.getByLabelText(/service token/i), { target: { value: 'test-secret' } })
    fireEvent.click(screen.getByRole('button', { name: /connect local service/i }))
    const unit = (await screen.findByLabelText(/test unit/i)) as HTMLSelectElement
    expect(unit.value).toBe('1')
    expect(unit.selectedOptions[0].textContent).toMatch(/test, never seen/)
    expect(screen.getByRole('option', { name: /Unit 1 \(seen in training\)/ })).toBeInTheDocument()
    expect((screen.getByLabelText(/risk budget/i) as HTMLSelectElement).value).toBe('0.05')
    expect((screen.getByLabelText(/link speed/i) as HTMLSelectElement).value).toBe('1000000')
    expect((screen.getByLabelText(/^windows/i) as HTMLInputElement).value).toBe('25')
  })

  it('shows a returned service error once', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(response(config))
      .mockResolvedValueOnce(response({ detail: 'A replay is already running' }, false, 409))
    vi.stubGlobal('fetch', fetchMock)
    render(<LiveSlice />)
    fireEvent.change(screen.getByLabelText(/service token/i), { target: { value: 'test-secret' } })
    fireEvent.click(screen.getByRole('button', { name: /connect local service/i }))
    expect(await screen.findByLabelText(/test unit/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /run real replay/i }))
    expect(await screen.findByText('A replay is already running')).toBeInTheDocument()
    expect(screen.getAllByText(/A replay is already running/)).toHaveLength(1)
  })

  it('falls back neutrally when the local service is unavailable', async () => {
    const fetchMock = vi.fn().mockRejectedValueOnce(new Error('Failed to fetch'))
    vi.stubGlobal('fetch', fetchMock)
    render(<LiveSlice />)
    fireEvent.change(screen.getByLabelText(/service token/i), { target: { value: 'test-secret' } })
    fireEvent.click(screen.getByRole('button', { name: /connect local service/i }))
    const fallback = await screen.findByTestId('bench-live-fallback')
    expect(fallback).toHaveTextContent(/Local replay service is not connected/i)
    expect(screen.queryByRole('button', { name: /run real replay/i })).not.toBeInTheDocument()
    expect(screen.queryByTestId('bench-live-result')).not.toBeInTheDocument()
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1))
  })
})
