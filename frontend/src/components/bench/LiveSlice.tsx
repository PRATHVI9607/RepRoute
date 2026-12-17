import { useEffect, useRef, useState } from 'react'
import { benchApi } from '../../services/bench'
import type { BenchConfig, BenchRunStatus } from '../../types/bench'

const REP_LABELS: Record<string, string> = {
  r0_raw: 'raw full windows',
  r1_lossless: 'lossless frames',
  r2a_wavelet: 'wavelet features',
  r2b_wavelet: 'two-sided wavelet features',
  r3_spectral: 'spectral features',
  r4_summary: 'summary statistics',
  r5_ae: 'autoencoder features',
  r6_bottleneck: 'bottleneck features',
  r7_vq: 'vector-quantized features',
  deferred: 'deferred (not sent)',
  dropped: 'dropped (buffer full)',
}

function repLabel(rep: string): string {
  return REP_LABELS[rep] ?? rep
}

function formatInt(value: number | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US') : '—'
}

function formatLink(bps: number): string {
  return bps >= 1_000_000 ? `${bps / 1_000_000} Mbit/s` : `${Math.round(bps / 1000)} kbit/s`
}

function formatPercent(alpha: number): string {
  return `${Math.round(alpha * 1000) / 10}%`
}

function runErrorMessage(error: unknown): string {
  if (error instanceof Error && error.message && !(error instanceof TypeError)) return error.message
  return 'Local replay could not complete. Check that the local service is running and that the local inputs exist.'
}

// make demo-all passes the token it started the service with, so the page fills it in and connects
const PRESET_TOKEN = import.meta.env.VITE_BENCH_TOKEN ?? ''

export function LiveSlice() {
  const [token, setToken] = useState(PRESET_TOKEN)
  const [config, setConfig] = useState<BenchConfig | null>(null)
  const [serviceError, setServiceError] = useState('')
  const [connecting, setConnecting] = useState(false)
  const [unit, setUnit] = useState<number | null>(null)
  const [alpha, setAlpha] = useState(0.05)
  const [shapeBps, setShapeBps] = useState(1000000)
  const [count, setCount] = useState(20)
  const [status, setStatus] = useState<BenchRunStatus>({ state: 'idle' })
  const [runError, setRunError] = useState('')
  const [running, setRunning] = useState(false)
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])

  const maxCount = config ? Math.min(config.max_count, config.unit_windows[unit ?? 0] ?? config.max_count) : 1
  useEffect(() => {
    if (PRESET_TOKEN) void connect()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const runningState = running || status.state === 'queued' || status.state === 'running'

  const connect = async () => {
    const value = token.trim()
    if (!value || connecting) return
    setConnecting(true)
    setServiceError('')
    try {
      const next = await benchApi.config(value)
      if (!alive.current) return
      setConfig(next)
      // defaults: first held-out test unit, α 5 %, fastest link, 300 windows
      const firstUnit = next.test_units?.[0] ?? next.units[0] ?? null
      setUnit(firstUnit)
      setAlpha(next.alphas.includes(0.05) ? 0.05 : next.alphas[0] ?? 0.05)
      setShapeBps(Math.max(...next.link_rates_bps, 0) || 1000000)
      setCount(Math.min(300, next.unit_windows[firstUnit ?? 0] ?? 300))
      setStatus({ state: 'idle' })
      setRunError('')
    } catch {
      if (!alive.current) return
      setConfig(null)
      setServiceError('Local replay service is not connected. Recorded evidence remains available.')
    } finally {
      if (alive.current) setConnecting(false)
    }
  }

  const run = async () => {
    if (!config || runningState) return
    const value = token.trim()
    setRunning(true)
    setRunError('')
    setStatus({ state: 'queued' })
    try {
      let next = await benchApi.start(value, { unit: unit ?? 0, alpha, shape_bps: shapeBps, count })
      if (!alive.current) return
      setStatus(next)
      for (let attempt = 0; attempt < 240 && (next.state === 'queued' || next.state === 'running'); attempt += 1) {
        if (attempt > 0) {
          await new Promise(resolve => window.setTimeout(resolve, 500))
          if (!alive.current) return
        }
        next = await benchApi.current(value)
        if (!alive.current) return
        setStatus(next)
      }
      if (next.state === 'queued' || next.state === 'running') {
        setStatus({ state: 'failed' })
        setRunError('Replay is still running after 120 seconds. Check the local service logs before trying again.')
      }
    } catch (error) {
      if (!alive.current) return
      setStatus({ state: 'failed' })
      setRunError(runErrorMessage(error))
    } finally {
      if (alive.current) setRunning(false)
    }
  }

  const summary = status.state === 'completed' ? status.summary : undefined
  const rows = status.state === 'completed' ? status.rows ?? [] : []

  return <section className="bench-live" aria-labelledby="bench-live-title">
    <div className="bench-live-head">
      <h2 id="bench-live-title">Run the live replay yourself</h2>
      <p>The main event: replay a short slice of real processed windows through the edge–cloud runtime on this machine. The service is separate, opt-in and only listens on localhost. If it is not running, the committed results below still work.</p>
    </div>
    <div className="bench-live-notice">
      <strong>Accelerated localhost replay.</strong> This is a functional slice only — not a certified deployment or a statistical result.
    </div>
    <div className="bench-connect-row">
      <label>Service token
        <input type="password" autoComplete="off" value={token} onChange={event => setToken(event.target.value)} placeholder="Token configured by the local service" />
      </label>
      <button type="button" className="bench-button bench-button-secondary" disabled={!token.trim() || connecting} onClick={() => void connect()}>
        {connecting ? 'Connecting…' : 'Connect local service'}
      </button>
    </div>
    <p className="bench-hint">The token stays in this page's memory and is sent only in a request header, never in a URL. No run starts until you press the button.</p>

    {serviceError && !config && <div className="bench-fallback" data-testid="bench-live-fallback">
      <strong>Local replay service is not connected.</strong>
      <span>Committed results remain available below. To enable the live slice, start the optional service as described in <code>docs/bench.md</code>.</span>
    </div>}

    {config && <div className="bench-live-body">
      <div className="bench-live-meta">
        <span><b>Dataset</b> {config.dataset_id}</span>
        <span><b>Bundle</b> {config.bundle_id}</span>
        <span><b>Selector</b> {config.selector}</span>
        <span><b>Accelerated period</b> {config.period_ms} ms</span>
      </div>
      <p className="bench-live-note">{config.notice}</p>
      <div className="bench-controls">
        <label>Test unit
          <select value={unit ?? ''} onChange={event => { const next = Number(event.target.value); setUnit(next); setCount(c => Math.min(c, config.unit_windows[next] ?? c)) }}>
            {config.units.map(value => <option key={value} value={value}>Unit {value + 1}{config.test_units?.length ? (config.test_units.includes(value) ? ' (test, never seen)' : ' (seen in training)') : ''}</option>)}
          </select>
        </label>
        <label>Risk budget α
          <select value={alpha} onChange={event => setAlpha(Number(event.target.value))}>
            {config.alphas.map(value => <option key={value} value={value}>{formatPercent(value)}</option>)}
          </select>
        </label>
        <label>Link speed
          <select value={shapeBps} onChange={event => setShapeBps(Number(event.target.value))}>
            {config.link_rates_bps.map(value => <option key={value} value={value}>{formatLink(value)}</option>)}
          </select>
        </label>
        <label>Windows
          <input type="number" min={1} max={maxCount} step={1} value={count}
            onChange={event => setCount(Math.max(1, Math.min(maxCount, Math.floor(Number(event.target.value) || 1))))} />
          <small>1 to {maxCount.toLocaleString('en-US')} for this unit</small>
        </label>
      </div>
      <p className="bench-controls-help">Risk budget α: the target for the expected rate of certified decisions that differ from the raw model (over many units, not per window). Link speed is the simulated connection capacity; slower links make timing tighter. Window count sets how many real windows from the chosen unit are replayed.</p>
      <button type="button" className="bench-button" disabled={runningState || unit === null} onClick={() => void run()}>
        {runningState ? 'Replay running…' : 'Run real replay'}
      </button>
      {status.state === 'failed' && <p className="bench-run-error">{status.error ?? runError ?? 'Local replay failed.'}</p>}
    </div>}

    {summary && <div className="bench-live-result" data-testid="bench-live-result">
      <h3>Result from this local replay</h3>
      <div className="bench-result-metrics">
        <div className="bench-result-metric"><span>Bytes sent</span><strong>{formatInt(summary.total_wire_bytes)} B</strong></div>
        <div className="bench-result-metric"><span>Sending every window would take</span><strong>{formatInt(summary.raw_wire_bytes_total)} B</strong></div>
        <div className="bench-result-metric"><span>Fewer bytes sent (of {summary.bytes_saved_n_delivered ?? '—'} delivered windows)</span><strong>{summary.bytes_saved_pct != null ? `${summary.bytes_saved_pct.toFixed(1)}%` : '—'}</strong></div>
        <div className="bench-result-metric"><span>Windows delivered</span><strong>{summary.delivered_windows ?? '—'}/{summary.n_windows ?? '—'}</strong></div>
        <div className="bench-result-metric"><span>Same decision as raw head (of {summary.decision_count ?? '—'} compared)</span><strong>{summary.decision_agreement_pct != null ? `${Math.round(summary.decision_agreement_pct)}%` : '—'}</strong></div>
        <div className="bench-result-metric"><span>Late windows</span><strong>{summary.late_windows ?? '—'}</strong></div>
      </div>
      <div className="bench-result-explain">
        <p>Unit <b>{(summary.unit_index ?? unit ?? 0) + 1}</b> with risk budget <b>α = {formatPercent(summary.alpha ?? alpha)}</b> over <b>{formatLink(summary.link_bps ?? shapeBps)}</b>: the runtime chose the representation the link and risk budget allowed for each window, and every selected frame was compared with sending the full raw window.</p>
        {summary.representations && <p className="bench-reps">Representations chosen: {Object.entries(summary.representations).map(([rep, n]) => `${repLabel(rep)} × ${n}`).join(' · ')}</p>}
        <p className="bench-result-caveat">{summary.notice ?? 'Accelerated functional replay of recorded windows; not a certified statistical result.'} Outcomes vary by slice, unit and run, and this short replay does not replace the committed evidence above.</p>
      </div>
      {rows.length > 0 && <div className="bench-table-wrap">
        <table className="bench-table">
          <caption>Window-by-window replay (first {rows.length} rows)</caption>
          <thead>
            <tr><th scope="col">#</th><th scope="col">Sent</th><th scope="col">Bytes</th><th scope="col">Latency</th><th scope="col">Outcome</th><th scope="col">Safe choices</th></tr>
          </thead>
          <tbody>
            {rows.map(row => <tr key={row.sequence}>
              <td>{row.sequence}</td>
              <td>{repLabel(row.rep)}</td>
              <td>{row.bytes != null ? formatInt(row.bytes) : '—'}</td>
              <td>{row.latency_ms != null ? `${row.latency_ms.toFixed(1)} ms` : '—'}</td>
              <td>{row.decision != null ? `decision ${row.decision}${row.late ? ' (late)' : ''}` : (row.flag ?? 'deferred')}</td>
              <td>{row.safe ? row.safe.length : '—'}</td>
            </tr>)}
          </tbody>
        </table>
      </div>}
    </div>}
  </section>
}
