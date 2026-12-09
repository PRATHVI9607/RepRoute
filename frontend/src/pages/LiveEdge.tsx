import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'
import { ErrorState, Loading } from '../components/State'
import type { LiveData } from '../types/live'
import './LiveEdge.css'

const PALETTE = ['#0f766e', '#b45309', '#4338ca', '#be185d', '#475569', '#15803d']
const STATUS = { streaming: 'Streaming', idle: 'Idle', no_data: 'No data' } as const
const f = (v: number | null | undefined, d = 1) => (v == null ? '-' : v.toFixed(d))
const clock = (t: number | null) => (t == null ? '-' : new Date(t * 1000).toLocaleTimeString())

export function LiveEdge() {
  const q = useQuery({ queryKey: ['live'], queryFn: () => api.live(300), refetchInterval: 1000, staleTime: 0, retry: 0 })
  return <div className="live-page">
    <div className="eyebrow">KAI <span className="slash">/</span> LIVE EDGE <span className="badge exploratory">live telemetry, not a certified result</span></div>
    <h1>Live edge</h1>
    <p className="subtitle">Windows decided by the cloud server for a connected edge device, refreshed every second. Descriptive only: no certificate or guarantee applies to this feed.</p>
    {q.isLoading ? <Loading label="Reading live telemetry" /> : q.error || !q.data ? <ErrorState message="Live telemetry is unavailable. Check that the backend is running." /> : <LiveBody d={q.data} />}
  </div>
}

function LiveBody({ d }: { d: LiveData }) {
  const reps = Object.keys(d.stats?.rep_share ?? {}).sort()
  const colour = (rep: string) => PALETTE[reps.indexOf(rep) % PALETTE.length]
  const chart = d.recent.slice(-60).map((r, i) => ({ i, id: r.window_id, bytes: r.payload_bytes ?? 0, rep: r.rep_id, [r.rep_id]: r.payload_bytes ?? 0 }))
  const peers = Object.entries(d.peers)
  const latest = d.health?.latest
  const throttled = latest?.throttled
  return <>
    <div className="live-status" role="status" aria-live="polite" data-testid="live-status">
      <span className={`live-badge live-badge--${d.status}`}>{STATUS[d.status]}</span>
      <span>{d.status === 'no_data' ? 'No telemetry file or no valid records yet.' : `Last window ${f(d.last_seen_s, 0)} s ago.`}</span>
    </div>
    <div className="live-kpis">
      <Tile label="Windows per minute" value={f(d.stats?.windows_per_min)} />
      <Tile label="Wire bytes per second" value={f(d.stats?.wire_bytes_per_s, 0)} note="payload + 28 B frame overhead" />
      <Tile label="Median cloud time (ms)" value={f(d.stats?.cloud_ms_median)} note={`p95 ${f(d.stats?.cloud_ms_p95)} ms`} />
      <Tile label="Peers" value={String(peers.length)} note={peers.map(([p, n]) => `${p}: ${n}`).join('; ') || 'none'} />
    </div>
    <section className="panel" aria-labelledby="live-bytes">
      <h2 id="live-bytes">Payload bytes per frame (last {chart.length})</h2>
      {chart.length ? <>
        <div className="live-chart" role="img" aria-label={`Bar chart of payload bytes for the last ${chart.length} frames, coloured by representation`}>
          <ResponsiveContainer width="100%" height="100%"><BarChart data={chart} margin={{ left: 0, right: 8, top: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="id" tick={{ fontSize: 11 }} /><YAxis width={44} tick={{ fontSize: 11 }} /><Tooltip />
            {reps.map(rep => <Bar key={rep} dataKey={rep} name={rep} stackId="a" fill={colour(rep)} isAnimationActive={false} />)}
          </BarChart></ResponsiveContainer>
        </div>
        <ul className="live-legend">{reps.map(rep => <li key={rep}><i style={{ background: colour(rep) }} aria-hidden="true" />{rep}</li>)}</ul>
      </> : <p>No windows yet.</p>}
    </section>
    <section className="panel" aria-labelledby="live-share">
      <h2 id="live-share">Share of frames by representation (last {d.window_s} s, audit frames included)</h2>
      {reps.length ? <ul className="live-share">{reps.map(rep => { const p = (d.stats?.rep_share[rep] ?? 0) * 100
        return <li key={rep}><span>{rep}</span><div className="live-bar" aria-hidden="true"><div style={{ width: `${p}%`, background: colour(rep) }} /></div><b>{p.toFixed(0)} %</b></li> })}</ul> : <p>No windows in this period.</p>}
    </section>
    <section className="panel" aria-labelledby="live-health">
      <h2 id="live-health">Device health</h2>
      {!d.health || !latest ? <p>No device health feed.</p> : <>
        <p data-testid="live-health-now">Temperature {f(latest.temp_c)} C. Throttling {throttled ? `flagged (code ${throttled})` : 'not flagged'}. Free memory {f(latest.mem_avail_mb, 0)} MB, edge process {f(latest.edge_rss_mb, 0)} MB, load {f(latest.load1, 2)}.</p>
        {d.health.series.length > 1 && <div className="live-chart live-chart--short" role="img" aria-label="Line chart of device temperature in degrees Celsius">
          <ResponsiveContainer width="100%" height="100%"><LineChart data={d.health.series}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="t_unix" tickFormatter={clock} tick={{ fontSize: 11 }} minTickGap={40} /><YAxis width={36} domain={['auto', 'auto']} tick={{ fontSize: 11 }} /><Tooltip labelFormatter={clock} /><Line dataKey="temp_c" name="temp (C)" stroke="#b45309" dot={false} isAnimationActive={false} /></LineChart></ResponsiveContainer>
        </div>}
      </>}
    </section>
    <section className="panel" aria-labelledby="live-last">
      <h2 id="live-last">Last 20 windows</h2>
      {d.recent.length ? <div className="live-table"><table><thead><tr><th>Window</th><th>Representation</th><th>Bytes</th><th>Cloud ms</th><th>Time</th><th>Peer</th></tr></thead>
        <tbody>{d.recent.slice(-20).reverse().map(r => <tr key={`${r.window_id}-${r.t_unix}`}><td>{r.window_id}</td><td>{r.rep_id}</td><td>{f(r.payload_bytes, 0)}</td><td>{f(r.cloud_ms)}</td><td>{clock(r.t_unix)}</td><td>{r.peer}</td></tr>)}</tbody></table></div> : <p>No windows yet.</p>}
    </section>
  </>
}

function Tile({ label, value, note }: { label: string; value: string; note?: string }) {
  return <div className="panel live-tile"><span>{label}</span><strong>{value}</strong>{note && <small>{note}</small>}</div>
}
