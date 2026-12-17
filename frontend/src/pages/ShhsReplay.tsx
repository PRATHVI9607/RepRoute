import { useEffect, useState } from 'react'
import { replayApi } from '../services/replay'
import type { ReplayInput, ReplayStatus } from '../services/replay'
import './ShhsReplay.css'

const env = import.meta.env
// a new output directory every run: the service refuses to reuse one
const freshOutput = () => `run-${new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '-')}`
// make demo-all passes these (paths relative to the service roots, a held-out participant index)
const initial = (): ReplayInput => ({
  windows: env.VITE_REPLAY_WINDOWS ?? '',
  bundle: env.VITE_REPLAY_BUNDLE ?? '',
  output: freshOutput(),
  participant_index: Number(env.VITE_REPLAY_PARTICIPANT ?? 0) || 0,
  count: env.VITE_REPLAY_WINDOWS ? 300 : 10,
  period_ms: 20,
})

export function ShhsReplay() {
  const [token, setToken] = useState(env.VITE_REPLAY_TOKEN ?? '')
  const [form, setForm] = useState(initial)
  const [status, setStatus] = useState<ReplayStatus>({ state: 'idle' })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const running = busy || status.state === 'queued' || status.state === 'running'
  const valid = token.trim() && form.windows.trim() && form.bundle.trim() && form.output.trim()
    && Number.isInteger(form.participant_index) && form.participant_index >= 0
    && Number.isInteger(form.count) && form.count > 0 && form.count <= 1000
    && Number.isFinite(form.period_ms) && form.period_ms > 0 && form.period_ms <= 60000
  useEffect(() => {
    if (!token || (status.state !== 'queued' && status.state !== 'running')) return
    let cancelled = false
    const refresh = async () => {
      try {
        const next = await replayApi.current(token)
        if (cancelled) return
        setStatus(next)
        if (next.state === 'completed' || next.state === 'failed') setForm(previous => ({ ...previous, output: freshOutput() }))
      } catch {
        if (!cancelled) { setError('Replay service unavailable. Check that it is running locally.'); setStatus({ state: 'idle' }) }
      }
    }
    void refresh()
    const timer = window.setInterval(() => void refresh(), 2000)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [status.state, token])
  const start = async () => {
    if (!valid || running) return
    setError(''); setBusy(true)
    try { setStatus(await replayApi.start(token, form)) }
    catch (err) { setError(err instanceof Error ? err.message : 'Replay service unavailable') }
    finally { setBusy(false) }
  }
  const update = (key: keyof ReplayInput, value: string | number) => setForm(previous => ({ ...previous, [key]: value }))
  return <div className="shhs-page">
    <div className="eyebrow">PROTOTYPE / SINGLE DEVICE</div><h1>SHHS replay</h1>
    <p className="subtitle">Run local sleep EEG windows through the edge–cloud selection pipeline.</p>
    <div className="shhs-notice"><strong>Functional replay only.</strong> Participant independence and deployment guarantees are not established.</div>
    <section className="shhs-card"><h2>1 &nbsp; Configure a run</h2>
      <p>Paths are relative to the input and output roots configured on your local replay service.</p>
      <div className="shhs-grid">
        <label>Service token<input type="password" autoComplete="off" value={token} onChange={e => setToken(e.target.value)} /></label>
        <label className="shhs-wide">Processed windows<input value={form.windows} onChange={e => update('windows', e.target.value)} placeholder="data/shhs.npz" /></label>
        <label className="shhs-wide">Bundle directory<input value={form.bundle} onChange={e => update('bundle', e.target.value)} placeholder="bundles/example" /></label>
        <label>Participant index<input type="number" min="0" value={form.participant_index} onChange={e => update('participant_index', Number(e.target.value))} /></label>
        <label className="shhs-wide">New output directory<input value={form.output} onChange={e => update('output', e.target.value)} placeholder="run-001" /></label>
        <label>Windows (max 1000)<input type="number" min="1" max="1000" value={form.count} onChange={e => update('count', Number(e.target.value))} /></label>
        <label>Replay interval (ms)<input type="number" min="0.01" max="60000" value={form.period_ms} onChange={e => update('period_ms', Number(e.target.value))} /></label>
      </div>
      <p className="shhs-hint">The interval controls accelerated replay, not real-time EEG. The token remains in memory for this page session.</p>
      <button className="shhs-start" type="button" disabled={!valid || running} onClick={() => void start()}>{running ? 'Replay running…' : 'Start replay'}</button>
      {error && <p className="shhs-error" role="alert">{error}</p>}
    </section>
    <section className="shhs-card" aria-live="polite"><h2>2 &nbsp; Run status</h2><p>Status: <strong>{status.state}</strong></p>
      {status.error && <p className="shhs-error">{status.error}</p>}
      {status.summary && <div className="shhs-metrics"><div><span>Processed</span><strong>{status.summary.n_windows ?? '—'}</strong></div><div><span>Delivered</span><strong>{status.summary.delivered_windows ?? '—'}</strong></div></div>}
      {(status.state === 'queued' || status.state === 'running') && <p>Replay in progress. Per-window progress is not available.</p>}
    </section>
    <section className="shhs-card"><h2>3 &nbsp; Window outcomes</h2><p>Only completed runs are shown; dropped or deferred windows are not cloud decisions.</p>
      {status.rows?.length ? <div className="shhs-table"><table><thead><tr><th>Sequence</th><th>Representation</th><th>Outcome</th><th>Wire bytes</th><th>Latency (ms)</th><th>Decision</th></tr></thead><tbody>{status.rows.map(row => <tr key={row.sequence}><td>{row.sequence + 1}</td><td>{row.rep ?? '—'}</td><td>{row.flag ?? '—'}</td><td>{row.bytes ?? '—'}</td><td>{row.latency_ms?.toFixed(1) ?? '—'}</td><td>{row.decision ?? '—'}</td></tr>)}</tbody></table></div> : <p>No completed results yet.</p>}
    </section>
  </div>
}
