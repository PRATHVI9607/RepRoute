import { DataTable, type TableColumn } from '../DataTable'
import type { Candidate, ContextDataset, ContextResults } from '../../types/demo'

const f3 = (v: number) => v.toFixed(3)
const signed = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(3)}`
const word = (v: number) => (v > 0 ? 'gain' : v < 0 ? 'loss' : 'no change')

export function BeforeAfter({ data }: { data: ContextResults }) {
  const summary: TableColumn<ContextDataset>[] = [
    { key: 'dataset', label: 'dataset' },
    { key: 'f_raw', label: 'original f_raw', align: 'right', render: d => f3(d.f_raw.mean) },
    { key: 'best', label: 'best exploratory method', render: d => d.best?.name ?? '—' },
    { key: 'after', label: 'macro-F1', align: 'right', render: d => (d.best ? f3(d.best.mean) : '—') },
    { key: 'delta', label: 'change', align: 'right', render: d => (d.best ? `${signed(d.best.delta_mean)} (${word(d.best.delta_mean)})` : '—') },
    { key: 'folds', label: 'folds up', align: 'right', render: d => (d.best ? `${d.best.folds_up}/${d.folds}` : '—') },
  ]
  const every: TableColumn<{ dataset: string; c: Candidate }>[] = [
    { key: 'dataset', label: 'dataset' },
    { key: 'name', label: 'method', render: r => `${r.c.name} (${r.c.kind})` },
    { key: 'mean', label: 'macro-F1, fold mean (min–max)', align: 'right', render: r => `${f3(r.c.mean)} (${f3(r.c.min)}–${f3(r.c.max)})` },
    { key: 'delta', label: 'change vs f_raw', align: 'right', render: r => `${signed(r.c.delta_mean)} (${word(r.c.delta_mean)})` },
    { key: 'up', label: 'folds up', align: 'right', render: r => String(r.c.folds_up) },
  ]
  const rows = data.datasets.flatMap(d => d.candidates.map(c => ({ dataset: d.dataset, c })))
  const w2v = data.speech_w2v
  return <>
    <section className="panel" aria-labelledby="ba-title">
      <div className="panel-heading"><div><div className="eyebrow">BEFORE / AFTER <span className="badge exploratory">exploratory</span></div><h2 id="ba-title">Label macro-F1: original f_raw against the best exploratory method</h2></div>
        <p className="replay-note">{data.note} The best method is chosen after seeing the test results, so its score is optimistic and carries no certificate.</p></div>
      <DataTable columns={summary} rows={data.datasets} rowKey={d => d.dataset} />
      {w2v && <p className="strip-legend" data-testid="speech-w2v">Speech Commands (speaker-wise test): original f_raw {f3(w2v.f_raw)}, w2v f_raw {f3(w2v.macro_f1)} ({signed(w2v.delta)}). From {w2v.source.join(' and ')}.</p>}
    </section>
    <section className="panel" aria-labelledby="ba-all-title">
      <div className="panel-heading"><div><h2 id="ba-all-title">Every candidate, losses included</h2></div></div>
      <DataTable columns={every} rows={rows} rowKey={r => `${r.dataset}/${r.c.name}`} />
    </section>
  </>
}
