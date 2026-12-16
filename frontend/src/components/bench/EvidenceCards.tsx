import { ErrorState, Loading } from '../State'
import type { BenchEvidence } from '../../types/bench'

interface Props {
  evidence?: BenchEvidence
  loading: boolean
  error?: string
}

function badgeLabel(status: string): string {
  if (status === 'confirmatory') return 'Confirmatory'
  if (status === 'exploratory') return 'Exploratory'
  return status
}

export function EvidenceCards({ evidence, loading, error }: Props) {
  if (loading) return <Loading label="Loading committed results" />
  if (error) return <ErrorState message={`Recorded evidence unavailable: ${error}`} />
  if (!evidence) return null
  return <div className="bench-evidence">
    <p className="bench-source-note">{evidence.notice}</p>
    {evidence.status === 'unavailable' && <p className="bench-unavailable-intro">No committed evidence files were found for this workspace.</p>}
    {evidence.status === 'partial' && <p className="bench-unavailable-intro">Some committed evidence files are missing from this workspace. Only the results that exist are shown.</p>}
    <div className="bench-cards">
      {evidence.sections.map(section => <article className="bench-card" key={section.id} data-testid={`bench-section-${section.id}`}>
        <header className="bench-card-head">
          <h3>{section.title}</h3>
          <span className={`bench-badge bench-badge-${section.status}`}>{badgeLabel(section.status)}</span>
        </header>
        <p className="bench-card-summary">{section.summary}</p>
        {section.metrics.length > 0 && <div className="bench-metrics">
          {section.metrics.map(metric => <div className="bench-metric" key={metric.label}>
            <span className="bench-metric-label">{metric.label}</span>
            <strong className="bench-metric-value">{metric.value}</strong>
            <span className="bench-metric-detail">{metric.detail}</span>
          </div>)}
        </div>}
        {section.hypotheses.length > 0 && <div className="bench-table-wrap">
          <table className="bench-table">
            <caption>Pre-registered hypotheses</caption>
            <thead>
              <tr><th scope="col">Hypothesis</th><th scope="col">Verdict</th><th scope="col">p</th><th scope="col">Holm p</th></tr>
            </thead>
            <tbody>
              {section.hypotheses.map(row => <tr key={row.hypothesis}>
                <td>{row.hypothesis}</td>
                <td className={row.verdict === 'supported' ? 'bench-supported' : 'bench-not-supported'}>{row.verdict}</td>
                <td>{row.p}</td>
                <td>{row.holm_p}</td>
              </tr>)}
            </tbody>
          </table>
        </div>}
        {section.caveats.length > 0 && <div className="bench-caveats">
          <h4>What to keep in mind</h4>
          <ul>{section.caveats.map(caveat => <li key={caveat}>{caveat}</li>)}</ul>
        </div>}
        {section.sources.length > 0 && <div className="bench-sources">
          <h4>Where this comes from</h4>
          <ul>{section.sources.map(source => <li key={source}><code>{source}</code></li>)}</ul>
        </div>}
      </article>)}
    </div>
    {evidence.unavailable.length > 0 && <div className="bench-unavailable" data-testid="bench-unavailable">
      <h3>Not available in this workspace</h3>
      <ul>{evidence.unavailable.map(item => <li key={item.id}><strong>{item.id}</strong>: {item.reason}</li>)}</ul>
    </div>}
  </div>
}
