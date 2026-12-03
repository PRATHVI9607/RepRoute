import { atAlpha, costCut, pct, riskAt } from '../../lib/demo'
import type { Confirmatory, DeltaResults } from '../../types/demo'

const ci = (s: DeltaResults['datasets'][number]['summary'], p: string) => { const c = costCut(s, p); return c.lo != null && c.hi != null ? `${pct(c.value)} [${pct(c.lo)}, ${pct(c.hi)}]` : pct(c.value) }

export function Reviewer({ results, confirmatory, alpha }: { results: DeltaResults; confirmatory?: Confirmatory; alpha: number }) {
  return <section className="panel" aria-labelledby="rev-title">
    <div className="panel-heading"><div><div className="eyebrow">FOR REVIEWERS</div><h2 id="rev-title">Evidence <span className="badge neutral exploratory">Exploratory</span></h2></div></div>
    <p className="muted">E3Δ per dataset: cost reduction against b14, mean over folds, with the 95 % interval across folds where recorded. {results.note}</p>
    <div className="table-wrap"><table className="data" data-testid="delta-table"><caption className="sr-only">E3Δ results per dataset</caption>
      <thead><tr><th scope="col">Dataset</th><th scope="col">Folds</th><th scope="col">b14Δ cost cut</th><th scope="col">kai_cdc cost cut</th><th scope="col">Frames saved vs b14Δ</th><th scope="col">Silent (kai_cdc)</th><th scope="col">{`Risk at α = ${alpha}`}</th></tr></thead>
      <tbody>{results.datasets.map(({ dataset, summary }) => <tr key={dataset}><th scope="row">{dataset}</th><td>{summary.n_folds}</td><td>{ci(summary, 'b14_delta')}</td><td>{ci(summary, 'kai_cdc')}</td><td>{pct(atAlpha(summary, alpha)?.frames_saved_vs_b14_delta)}</td><td>{pct(atAlpha(summary, alpha)?.rate_silent)}</td><td>{pct(riskAt(summary, alpha).value)}</td></tr>)}</tbody></table></div>
    {confirmatory && <><h3 className="sub">{confirmatory.heading.replace(/\s*\(confirmatory\)/, '')}</h3>
      <p className="muted">Pre-registered, one-sided t over folds, Holm within this dataset. Verdicts are quoted as written in {confirmatory.source}.</p>
      <div className="table-wrap"><table className="data" data-testid="verdict-table"><caption className="sr-only">Confirmatory verdicts</caption><thead><tr><th scope="col">Hypothesis</th><th scope="col">Threshold</th><th scope="col">p</th><th scope="col">Holm p</th><th scope="col">Verdict</th></tr></thead>
        <tbody>{confirmatory.rows.map(r => <tr key={r.hypothesis}><th scope="row">{r.hypothesis}</th><td>{r.threshold}</td><td>{r.p}</td><td>{r.holm_p}</td><td><span className={`badge ${r.verdict === 'supported' ? 'good' : 'bad'}`}>{r.verdict}</span></td></tr>)}</tbody></table></div></>}
  </section>
}
