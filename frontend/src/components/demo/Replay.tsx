import { useEffect, useMemo, useState } from 'react'
import { Pause, Play } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { POLICIES, STAGES, clock, cumulativeBytes, heldChanges, pct, runningDisagreement, stage } from '../../lib/demo'
import type { DemoSummary, DemoWindow } from '../../types/demo'

const COLOR = { b14: '#5b6b7c', b14_delta: '#2869a6', kai_cdc: '#0b766e', label: '#172638', edge: '#0b766e', cloud: '#6c5b98' } as const
const SPEEDS = [1, 4, 16]
const WINDOWS_PER_SECOND = 10
const hypnogramAxis = { type: 'number' as const, domain: [0, 4] as [number, number], ticks: [0, 1, 2, 3, 4], reversed: true, tickFormatter: (v: number) => STAGES[v], width: 36, tick: { fontSize: 11 } }

function StepRow({ title, data, dataKey, color, hours, now, testId, extra }: { title: string; data: Array<Record<string, number | null>>; dataKey: string; color: string; hours: number; now: number; testId?: string; extra?: Record<string, string | number> }) {
  return <div className="replay-row" data-testid={testId} {...extra}>
    <h3>{title}</h3>
    <div className="replay-chart replay-chart--step" role="img" aria-label={`${title} over the night`}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 4, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--plot-grid)" vertical={false} />
          <XAxis dataKey="h" type="number" domain={[0, hours]} hide />
          <YAxis {...hypnogramAxis} />
          <ReferenceLine x={now} stroke="var(--text)" strokeDasharray="3 3" />
          <Line type="stepAfter" dataKey={dataKey} stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  </div>
}

export function Replay({ summary, streams }: { summary: DemoSummary; streams: Record<string, DemoWindow[]> }) {
  const [policy, setPolicy] = useState<string>('kai_cdc')
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(4)
  const windows = streams[policy] ?? streams.b14
  const n = windows.length
  const last = n - 1
  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => setIndex(i => Math.min(last, i + Math.max(1, Math.round(speed * WINDOWS_PER_SECOND / 10)))), 100)
    return () => window.clearInterval(timer)
  }, [playing, speed, last])
  useEffect(() => { if (index >= last) setPlaying(false) }, [index, last])
  const hours = (windows[last]?.t_s ?? 0) / 3600
  const now = windows[index]
  const rows = useMemo(() => windows.map((w, i) => ({ h: w.t_s / 3600, label: w.label, f_raw: i <= index ? w.f_raw : null, held: i <= index ? w.held : null })), [windows, index])
  const lines = useMemo(() => {
    const cum = Object.fromEntries(POLICIES.map(p => [p.id, cumulativeBytes(streams[p.id])]))
    const dis = Object.fromEntries(POLICIES.map(p => [p.id, runningDisagreement(streams[p.id])]))
    return Array.from({ length: n }, (_, i) => {
      const row: Record<string, number | null> = { h: streams.b14[i].t_s / 3600 }
      for (const p of POLICIES) { row[`bytes_${p.id}`] = i <= index ? cum[p.id][i] : null; row[`dis_${p.id}`] = i <= index ? dis[p.id][i] * 100 : null }
      return row
    })
  }, [streams, index, n])
  const sentSoFar = windows.slice(0, index + 1).filter(w => w.sent).length
  const disagreementNow = runningDisagreement(windows)[index]
  const alphaPct = summary.alpha * 100
  return <section className="panel replay" aria-labelledby="replay-title">
    <div className="panel-heading"><div><div className="eyebrow">LIVE REPLAY</div><h2 id="replay-title">One night, window by window</h2></div>
      <p className="replay-note">Participant {summary.unit_index} of {summary.dataset.toUpperCase()}, {n} windows of {summary.period_ms / 1000} s, link {(summary.rate_bps / 1e6).toFixed(1)} Mbit/s. One recording, so it illustrates the method and does not certify it.</p></div>
    <div className="replay-controls">
      <button type="button" className="button primary" onClick={() => { if (!playing && index >= last) setIndex(0); setPlaying(p => !p) }} aria-label={playing ? 'Pause replay' : 'Play replay'}>{playing ? <Pause size={16} /> : <Play size={16} />}{playing ? 'Pause' : 'Play'}</button>
      <div role="group" aria-label="Replay speed" className="segmented">{SPEEDS.map(s => <button key={s} type="button" aria-pressed={speed === s} onClick={() => setSpeed(s)}>{s}×</button>)}</div>
      <label className="scrub"><span className="sr-only">Scrub through the night</span><input type="range" min={0} max={last} value={index} aria-label="Scrub through the night" onChange={e => { setPlaying(false); setIndex(Number(e.target.value)) }} /></label>
      <output className="replay-clock" data-testid="replay-position" data-index={index}>window {index + 1} / {n} · {clock(now.t_s)}</output>
    </div>
    <fieldset className="policy-picker"><legend>Policy shown in the cloud row</legend>{POLICIES.map(p => <label key={p.id}><input type="radio" name="policy" checked={policy === p.id} onChange={() => setPolicy(p.id)} /><span>{p.label}</span></label>)}</fieldset>
    <dl className="replay-readout" aria-live="off">
      <div><dt>True label</dt><dd>{stage(now.label)}</dd></div>
      <div><dt>f_raw on the edge</dt><dd>{stage(now.f_raw)}</dd></div>
      <div><dt>Held in the cloud</dt><dd data-testid="held-now">{stage(now.held)}</dd></div>
      <div><dt>This window</dt><dd>{now.sent ? `sent, ${now.wire_bytes} B` : 'silent, 0 B'}</dd></div>
    </dl>
    <div className="replay-grid">
      <div>
        <StepRow title="True sleep stage" data={rows} dataKey="label" color={COLOR.label} hours={hours} now={now.t_s / 3600} />
        <StepRow title="f_raw decision on the edge" data={rows} dataKey="f_raw" color={COLOR.edge} hours={hours} now={now.t_s / 3600} />
        <StepRow title={`Label held in the cloud (${policy})`} data={rows} dataKey="held" color={COLOR.cloud} hours={hours} now={now.t_s / 3600} testId="held-line" extra={{ 'data-policy': policy, 'data-held-changes': heldChanges(windows, index + 1) }} />
        <div className="replay-row"><h3>Sent versus silent windows</h3>
          <svg className="sent-strip" data-testid="sent-strip" viewBox={`0 0 ${n} 1`} preserveAspectRatio="none" role="img" aria-label={`${sentSoFar} of ${index + 1} windows sent so far`}>
            {windows.map((w, i) => <rect key={w.window_id} x={i} width={1.02} height={1} fill={i > index ? '#e3e9ed' : w.sent ? COLOR[policy as keyof typeof COLOR] : '#cfd8de'} />)}
          </svg>
          <p className="strip-legend"><span className="swatch" style={{ background: COLOR[policy as keyof typeof COLOR] }} /> sent <span className="swatch swatch--silent" /> silent · <b data-testid="sent-count">{sentSoFar}</b> of {index + 1} sent so far</p></div>
      </div>
      <div>
        <div className="replay-row"><h3>Cumulative bytes on the wire</h3>
          <div className="replay-chart replay-chart--tall" role="img" aria-label="Cumulative wire bytes for the three policies"><ResponsiveContainer width="100%" height="100%"><LineChart data={lines} margin={{ top: 4, right: 12, bottom: 0, left: 0 }}><CartesianGrid stroke="var(--plot-grid)" vertical={false} /><XAxis dataKey="h" type="number" domain={[0, hours]} tickFormatter={v => `${+Number(v).toFixed(1)} h`} tick={{ fontSize: 11 }} /><YAxis width={48} tick={{ fontSize: 11 }} unit=" B" /><Tooltip formatter={(v: number) => `${v} B`} labelFormatter={v => `${Number(v).toFixed(2)} h`} /><Legend />
            {POLICIES.map(p => <Line key={p.id} name={p.id} type="monotone" dataKey={`bytes_${p.id}`} stroke={COLOR[p.id]} strokeWidth={p.id === policy ? 2.5 : 1.5} dot={false} isAnimationActive={false} />)}
          </LineChart></ResponsiveContainer></div></div>
        <div className="replay-row"><h3>Running disagreement with f_raw, against α</h3>
          <div className="replay-chart replay-chart--tall" role="img" aria-label="Running disagreement with f_raw for the three policies"><ResponsiveContainer width="100%" height="100%"><LineChart data={lines} margin={{ top: 4, right: 12, bottom: 0, left: 0 }}><CartesianGrid stroke="var(--plot-grid)" vertical={false} /><XAxis dataKey="h" type="number" domain={[0, hours]} tickFormatter={v => `${+Number(v).toFixed(1)} h`} tick={{ fontSize: 11 }} /><YAxis width={48} tick={{ fontSize: 11 }} unit=" %" domain={[0, (max: number) => Math.max(10, Math.ceil(max))]} /><Tooltip formatter={(v: number) => `${v.toFixed(1)} %`} labelFormatter={v => `${Number(v).toFixed(2)} h`} /><Legend />
            <ReferenceLine y={alphaPct} stroke="#a33f43" strokeDasharray="5 4" label={{ value: `α = ${alphaPct}%`, position: 'insideTopRight', fontSize: 11, fill: '#a33f43' }} />
            {POLICIES.map(p => <Line key={p.id} name={p.id} type="monotone" dataKey={`dis_${p.id}`} stroke={COLOR[p.id]} strokeWidth={p.id === policy ? 2.5 : 1.5} dot={false} isAnimationActive={false} />)}
          </LineChart></ResponsiveContainer></div>
          <p className="strip-legend">Now: <b data-testid="disagreement-now">{pct(disagreementNow)}</b> for {policy}. α bounds the expectation over new participants, not this one night.</p></div>
      </div>
    </div>
  </section>
}
