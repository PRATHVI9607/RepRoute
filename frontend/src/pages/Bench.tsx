import { useQuery } from '@tanstack/react-query'
import { api } from '../services/api'
import { EvidenceCards } from '../components/bench/EvidenceCards'
import { LiveSlice } from '../components/bench/LiveSlice'
import './bench.css'

export function Bench() {
  const evidence = useQuery({ queryKey: ['bench-evidence'], queryFn: api.benchEvidence, retry: 0 })
  return <div className="bench-page">
    <div className="page-title-row">
      <div>
        <div className="eyebrow">KAI <span className="slash">/</span> EVALUATOR BENCH</div>
        <h1>Test the trade-off yourself</h1>
        <p className="subtitle">Start with a real short replay on this machine, then check the committed experimental results behind it. Plain language for SDG 9 evaluators; nothing here is a certified deployment or a statistical result.</p>
      </div>
    </div>

    <LiveSlice />

    <section className="bench-recorded" aria-labelledby="bench-recorded-title">
      <div className="bench-section-head">
        <h2 id="bench-recorded-title">What the committed experiments show</h2>
        <p>Committed results are loaded read-only from the repository. Filter by scope or open a card for its hypotheses, limitations and sources.</p>
      </div>
      <EvidenceCards
        evidence={evidence.data}
        loading={evidence.isLoading}
        error={evidence.isError ? (evidence.error as Error).message : undefined}
      />
    </section>

    <section className="bench-meaning" aria-labelledby="bench-meaning-title">
      <div className="bench-section-head">
        <h2 id="bench-meaning-title">Why this matters for industry</h2>
        <p>Edge sensors often send a full window every time. Deciding what actually needs to be sent can reduce network cost and widen what a constrained uplink can support.</p>
      </div>
      <div className="bench-meaning-grid">
        <div className="bench-meaning-card">
          <span className="bench-meaning-tag">SDG 9 · Industry</span>
          <h3>Useful decisions over weaker links</h3>
          <p>The runtime chooses only from the certified-safe set for each window, so an industrial sensor can keep operating on links that would otherwise be too slow or too expensive.</p>
        </div>
        <div className="bench-meaning-card">
          <span className="bench-meaning-tag">Efficiency</span>
          <h3>More windows per unit of bandwidth</h3>
          <p>Sending a compact representation instead of the raw frame uses far fewer bytes while preserving the decision on the tested windows. The benefit depends on the link, risk budget and data slice.</p>
        </div>
        <div className="bench-meaning-card">
          <span className="bench-meaning-tag">Lower cost</span>
          <h3>Less metered traffic to pay for</h3>
          <p>On the pre-registered SHHS evaluation, certified selection reduced total cost versus the best single representation family. The live slice shows the byte-saving mechanism on real bearing windows; the pre-registered Paderborn cost hypothesis (H3) was not supported.</p>
        </div>
      </div>
      <p className="bench-claim-note">Claims are scoped to the evidence shown: SHHS is confirmatory only for its pre-registered family, while Sleep-EDF, device and live slices are exploratory. Failed or unsupported checks remain visible above.</p>
    </section>
  </div>
}
