import { num, pct } from '../../lib/demo'
import type { NightData } from '../../types/demo'

const COLOR = { label: '#172638', f_raw: '#0b766e', two_sided: '#2869a6', causal: '#6c5b98', bytes: '#5b6b7c' } as const

/** Step path of a hypnogram: window i spans x in [i, i + 1], stage v sits at y = v + 0.5 (W on top). */
export function stepPath(values: number[]): string {
  return values.map((v, i) => `${i === 0 ? 'M' : 'L'}${i},${v + 0.5} L${i + 1},${v + 0.5}`).join(' ')
}

function Row({ title, values, color, stages, testId }: { title: string; values: number[]; color: string; stages: string[]; testId: string }) {
  return <div className="replay-row">
    <h3>{title}</h3>
    <svg className="night-step" data-testid={testId} viewBox={`0 0 ${values.length} ${stages.length}`} preserveAspectRatio="none" role="img" aria-label={`${title} over the night`}>
      {stages.map((s, i) => <line key={s} x1={0} x2={values.length} y1={i + 0.5} y2={i + 0.5} stroke="var(--plot-grid)" vectorEffect="non-scaling-stroke" />)}
      <path d={stepPath(values)} fill="none" stroke={color} strokeWidth={1.6} vectorEffect="non-scaling-stroke" />
    </svg>
  </div>
}

export function NightReplay({ night }: { night: NightData }) {
  const rows = [
    { id: 'label', title: 'Expert hypnogram', values: night.label, color: COLOR.label, f1: null },
    { id: 'f_raw', title: 'f_raw, one window at a time', values: night.f_raw, color: COLOR.f_raw, f1: night.night_macro_f1.f_raw },
    { id: 'two_sided', title: `Neighbour-window head, two-sided (K = ${night.k.two_sided}, offline)`, values: night.two_sided, color: COLOR.two_sided, f1: night.night_macro_f1.two_sided },
    { id: 'causal', title: `Neighbour-window head, causal (K = ${night.k.causal}, live)`, values: night.causal, color: COLOR.causal, f1: night.night_macro_f1.causal },
  ] as const
  const wire = night.wire_bytes
  const peak = wire ? Math.max(1, ...wire) : 1
  const hours = (night.n_windows * night.period_s) / 3600
  return <section className="panel night" aria-labelledby="night-title">
    <div className="panel-heading"><div><div className="eyebrow">NIGHT REPLAY <span className="badge exploratory">exploratory</span></div><h2 id="night-title">The expert, f_raw and the neighbour-window head</h2></div>
      <p className="replay-note">{night.participant} of {night.dataset}, held out (fold {night.fold}), {night.n_windows} windows of {night.period_s} s, {num(hours, 1)} h. {night.note}</p></div>
    {rows.map(r => <Row key={r.id} title={r.title} values={[...r.values]} color={r.color} stages={night.stages} testId={`night-${r.id}`} />)}
    <p className="strip-legend">Stages top to bottom: {night.stages.join(', ')}.</p>
    <table className="night-f1"><caption>Macro-F1 against the expert, this night and the fold mean over its test participants</caption>
      <thead><tr><th scope="col">series</th><th scope="col">this night</th><th scope="col">fold {night.fold}</th></tr></thead>
      <tbody>{rows.slice(1).map(r => <tr key={r.id}><th scope="row">{r.title.split(' (')[0]}</th><td>{pct(r.f1, 1)}</td><td>{pct(night.fold_macro_f1[r.id as 'f_raw'], 1)}</td></tr>)}</tbody></table>
    <div className="replay-row"><h3>Bytes sent per window</h3>
      {wire ? <>
        <svg className="night-bytes" data-testid="night-bytes" viewBox={`0 0 ${wire.length} 1`} preserveAspectRatio="none" role="img" aria-label={`Bytes on the wire per window, ${night.bytes_policy}`}>
          {wire.map((b, i) => b > 0 && <rect key={i} x={i} y={1 - b / peak} width={1.02} height={b / peak} fill={COLOR.bytes} />)}
        </svg>
        <p className="strip-legend">{night.bytes_policy}: <b data-testid="night-bytes-total">{night.wire_bytes_total}</b> B over the night, {wire.filter(b => b > 0).length} of {wire.length} windows sent, peak {peak} B. Stored live-runtime trace of this night.</p>
      </> : <p className="strip-legend" data-testid="night-bytes-missing">{night.bytes_note ?? 'Bytes per window are not available for this night.'}</p>}
    </div>
  </section>
}
