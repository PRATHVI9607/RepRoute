import { atAlpha, costCut, fmtCi, pct, riskAt } from '../../lib/demo'
import type { DeltaSummary, DemoSummary } from '../../types/demo'

function Stat({ label, value, note, id }: { label: string; value: string; note: string; id: string }) {
  return <article className="stat" data-testid={`kpi-${id}`}><h3>{label}</h3><p className="stat-value">{value}</p><p className="stat-note">{note}</p></article>
}

/** Headline numbers: every value is read from the API response, none is typed in. */
export function Kpis({ shhs, summary }: { shhs: DeltaSummary; summary: DemoSummary }) {
  const cdc = costCut(shhs, 'kai_cdc')
  const delta = costCut(shhs, 'b14_delta')
  const risk = riskAt(shhs, summary.alpha)
  const row = atAlpha(shhs, summary.alpha)
  const deltaRow = shhs.mean.b14_delta?.rate_silent
  return <section aria-label="Headline results" className="stat-grid">
    <Stat id="cost" label="Cost cut vs b14" value={pct(cdc.value)} note={`${fmtCi(cdc)}. SHHS, ${shhs.n_folds} folds. Send-on-change alone: ${pct(delta.value)} (${fmtCi(delta)}).`} />
    <Stat id="frames" label={`Frames not sent at α = ${summary.alpha}`} value={pct(row?.rate_silent)} note={`Share of windows kai_cdc keeps silent. ${pct(deltaRow)} for send-on-change; ${pct(row?.frames_saved_vs_b14_delta)} fewer frames than send-on-change.`} />
    <Stat id="risk" label={`Disagreement with f_raw at α = ${summary.alpha}`} value={pct(risk.value)} note={`${risk.n != null ? `Mean over ${risk.n} test participants, ${risk.ci ? fmtCi(risk.ci) : ''}` : 'Mean over the simulated test blocks'}. The guarantee is on the expectation over new participants, not per fold or per night.`} />
  </section>
}
