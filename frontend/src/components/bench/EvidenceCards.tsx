import { useState } from 'react'
import { ErrorState, Loading } from '../State'
import type { BenchEvidence } from '../../types/bench'

interface Props {
  evidence?: BenchEvidence
  loading: boolean
  error?: string
}

type Scope = 'all' | 'confirmatory' | 'exploratory'

function badgeLabel(status: string): string {
  if (status === 'confirmatory') return 'Confirmatory'
  if (status === 'exploratory') return 'Exploratory'
  return status
}

export function EvidenceCards({ evidence, loading, error }: Props) {
  const [scope, setScope] = useState<Scope>('all')
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const [filterNotice, setFilterNotice] = useState('')

  if (loading) return <Loading label="Loading committed results" />
  if (error) return <ErrorState message={`Recorded evidence unavailable: ${error}`} />
  if (!evidence) return null

  const sections = evidence.sections
  const visible = sections.filter(section => scope === 'all' || section.status === scope)
  const counts: Record<Scope, number> = {
    all: sections.length,
    confirmatory: sections.filter(section => section.status === 'confirmatory').length,
    exploratory: sections.filter(section => section.status === 'exploratory').length,
  }
  const visibleExpanded = visible.filter(section => expanded[section.id])
  const allVisibleExpanded = visible.length > 0 && visibleExpanded.length === visible.length

  const toggle = (id: string) => setExpanded(prev => ({ ...prev, [id]: !prev[id] }))
  const setAll = (open: boolean) => {
    setExpanded(prev => {
      const next = { ...prev }
      for (const section of visible) next[section.id] = open
      return next
    })
  }
  const updateScope = (value: Scope) => {
    setScope(value)
    const selected = value === 'all' ? sections.length : counts[value]
    setFilterNotice(selected === 0 ? `No ${value} evidence sections are available in this workspace.` : '')
  }

  return <div className="bench-evidence">
    <div className="bench-evidence-toolbar">
      <div className="bench-filter" role="group" aria-label="Filter evidence by scope">
        {(['all', 'confirmatory', 'exploratory'] as const).map(value => <button
          key={value}
          type="button"
          className={`bench-filter-button${scope === value ? ' bench-filter-active' : ''}`}
          aria-pressed={scope === value}
          onClick={() => updateScope(value)}
        >
          {value === 'all' ? 'All' : value[0].toUpperCase() + value.slice(1)} ({counts[value]})
        </button>)}
      </div>
      <button
        type="button"
        className="bench-button bench-button-secondary"
        disabled={visible.length === 0}
        onClick={() => setAll(!allVisibleExpanded)}
      >
        {allVisibleExpanded ? 'Hide all details' : 'Show all details'}
      </button>
    </div>
    <p className="bench-source-note">{evidence.notice}</p>
    {evidence.status === 'unavailable' && <p className="bench-unavailable-intro">No committed evidence files were found for this workspace.</p>}
    {evidence.status === 'partial' && <p className="bench-unavailable-intro">Some committed evidence files are missing from this workspace. Only the results that exist are shown.</p>}
    {filterNotice && <p className="bench-unavailable-intro">{filterNotice}</p>}
    <div className="bench-cards">
      {visible.map(section => {
        const isOpen = Boolean(expanded[section.id])
        const detailsId = `bench-details-${section.id}`
        return <article className="bench-card" key={section.id} data-testid={`bench-section-${section.id}`}>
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
          <button
            type="button"
            className="bench-details-toggle"
            aria-expanded={isOpen}
            aria-controls={detailsId}
            aria-label={`${isOpen ? 'Hide' : 'Show'} details for ${section.title}`}
            onClick={() => toggle(section.id)}
          >
            {isOpen ? 'Hide details' : `Show details${section.hypotheses.length > 0 ? ` · ${section.hypotheses.length} hypotheses` : section.caveats.length > 0 ? ` · ${section.caveats.length} notes` : ''}`}
          </button>
          {isOpen && <div className="bench-card-details" id={detailsId}>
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
              <h4>Limitations</h4>
              <ul>{section.caveats.map(caveat => <li key={caveat}>{caveat}</li>)}</ul>
            </div>}
            {section.sources.length > 0 && <div className="bench-sources">
              <h4>Sources</h4>
              <ul>{section.sources.map(source => <li key={source}><code>{source}</code></li>)}</ul>
            </div>}
          </div>}
        </article>
      })}
    </div>
    {evidence.unavailable.length > 0 && <div className="bench-unavailable" data-testid="bench-unavailable">
      <h3>Not available in this workspace</h3>
      <ul>{evidence.unavailable.map(item => <li key={item.id}><strong>{item.id}</strong>: {item.reason}</li>)}</ul>
    </div>}
  </div>
}
