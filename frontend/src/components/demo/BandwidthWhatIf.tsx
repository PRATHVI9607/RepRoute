import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../../services/api'
import { ErrorState, Loading } from '../State'
import { num, pct } from '../../lib/demo'
import type { WhatIf } from '../../types/demo'

const DATASETS = ['sleepedf', 'har', 'icentia', 'ptbxl', 'uored', 'hust']
const EDGES = [{ id: 'e3', label: 'edge as measured' }, { id: 'e3_slow10', label: 'edge 10× slower' }]
export const speed = (bps: number) => (bps >= 1e6 ? `${bps / 1e6} Mbit/s` : `${bps / 1e3} kbit/s`)
const rep = (id: string) => id.replace(/^r\d+[a-z]?_/, '')

export function WhatIfView({ data }: { data: WhatIf }) {
  const [index, setIndex] = useState(Math.min(2, data.bandwidths.length - 1))
  const row = data.bandwidths[index]
  if (!row) return <p className="strip-legend">No stored link speeds for this grid cell.</p>
  const mix = Object.entries(row.kai.shares).filter(([, s]) => s > 0).sort((a, b) => b[1] - a[1]).slice(0, 4)
  return <>
    <label className="whatif-slider">Link speed <b data-testid="whatif-speed">{speed(row.bandwidth_bps)}</b>
      <input type="range" min={0} max={data.bandwidths.length - 1} step={1} value={index} aria-label="Link speed" onChange={e => setIndex(Number(e.target.value))} />
    </label>
    <dl className="replay-readout">
      <div><dt>Kai picks most often</dt><dd data-testid="whatif-rep">{rep(row.kai.top_rep)}</dd></div>
      <div><dt>Kai cost</dt><dd data-testid="whatif-kai-cost">{num(row.kai.cost, 0)}</dd></div>
      <div><dt>b14 cost</dt><dd>{num(row.b14.cost, 0)}</dd></div>
      <div><dt>Kai cost ÷ b14 cost</dt><dd data-testid="whatif-ratio">{row.cost_ratio == null ? '—' : `${num(row.cost_ratio, 1)}×`}</dd></div>
      <div><dt>Kai bytes / b14 bytes</dt><dd>{num(row.kai.bytes, 0)} / {num(row.b14.bytes, 0)}</dd></div>
      <div><dt>Kai deadline misses</dt><dd>{pct(row.kai.slo_violation)}</dd></div>
    </dl>
    <p className="strip-legend">Selection mix at this speed: {mix.map(([id, s]) => `${rep(id)} ${pct(s, 0)}`).join(', ') || '—'}. Shares do not sum to 100 % when some windows are not certified.</p>
    <DataTableLite data={data} active={index} />
    <p className="strip-legend">{data.dataset}, {data.experiment}, {data.grid.link} link, {data.grid.n_sensors} sensor, load {data.grid.load}, α = {data.alpha}, deadline {data.deadline_ms} ms, mean over {data.n_folds} folds. Policies {data.policies.kai} and {data.policies.baseline}. Stored simulation cells at {data.bandwidths.length} link speeds, nothing interpolated or re-run. Source {data.source}.</p>
  </>
}

function DataTableLite({ data, active }: { data: WhatIf; active: number }) {
  return <div className="table-wrap"><table><caption className="sr-only">Kai against b14 at every stored link speed</caption>
    <thead><tr><th scope="col">link speed</th><th scope="col">Kai picks</th><th scope="col">Kai cost</th><th scope="col">b14 cost</th><th scope="col">Kai ÷ b14</th></tr></thead>
    <tbody>{data.bandwidths.map((r, i) => <tr key={r.bandwidth_bps} aria-current={i === active || undefined}><td>{speed(r.bandwidth_bps)}</td><td>{rep(r.kai.top_rep)}</td><td>{num(r.kai.cost, 0)}</td><td>{num(r.b14.cost, 0)}</td><td>{r.cost_ratio == null ? '—' : `${num(r.cost_ratio, 1)}×`}</td></tr>)}</tbody></table></div>
}

export function BandwidthWhatIf() {
  const [dataset, setDataset] = useState('sleepedf')
  const [edge, setEdge] = useState('e3')
  const [deadline, setDeadline] = useState(250)
  const q = useQuery({ queryKey: ['whatif', dataset, edge, deadline], queryFn: () => api.bandwidthWhatIf(dataset, edge, deadline), retry: 0 })
  const deadlines = q.data?.options.deadlines_ms ?? [deadline]
  return <section className="panel" aria-labelledby="whatif-title">
    <div className="panel-heading"><div><div className="eyebrow">WHAT IF <span className="badge exploratory">stored simulation</span></div><h2 id="whatif-title">Drag the link speed</h2></div>
      <p className="replay-note">Reads the stored E3 grid. The slider moves between the stored link speeds; nothing runs live.</p></div>
    <div className="replay-controls">
      <label>Dataset <select value={dataset} onChange={e => setDataset(e.target.value)}>{DATASETS.map(d => <option key={d}>{d}</option>)}</select></label>
      <label>Edge <select value={edge} onChange={e => setEdge(e.target.value)}>{EDGES.map(x => <option key={x.id} value={x.id}>{x.label}</option>)}</select></label>
      <label>Deadline <select value={deadline} onChange={e => setDeadline(Number(e.target.value))}>{deadlines.map(d => <option key={d} value={d}>{d} ms</option>)}</select></label>
    </div>
    {q.isLoading && <Loading label="Loading stored grid" />}
    {q.isError && <ErrorState message={`Stored grid unavailable: ${(q.error as Error).message}`} />}
    {q.data && <WhatIfView key={`${q.data.dataset}/${q.data.experiment}/${q.data.deadline_ms}`} data={q.data} />}
  </section>
}
