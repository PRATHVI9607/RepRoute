import { useState, type ReactNode } from 'react'
import { Info } from 'lucide-react'
import { Empty, ErrorState, Loading } from './State'

export interface GraphSeries {
  key: string
  label: string
  unit?: string
}

export interface GraphExplanation {
  what: string
  xAxis: string
  yAxis: string
  series: GraphSeries[]
  why: string
  limitations: string
  context?: string
  data: ReadonlyArray<Record<string, unknown>>
}

function rangeFor(data: GraphExplanation['data'], series: GraphSeries) {
  const values = data.map(row => row[series.key]).filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
  if (!values.length) return `${series.label}: no recorded numeric observations`
  const min = Math.min(...values)
  const max = Math.max(...values)
  const format = (value: number) => value.toLocaleString(undefined, { maximumFractionDigits: 4 })
  return `${series.label}: ${format(min)}${series.unit ?? ''} to ${format(max)}${series.unit ?? ''} across ${values.length} observations`
}

/** Shared chart container and deterministic explanation sourced from the displayed response rows. */
export function ChartFrame({ title, loading, error, hasData, children, explanation }: {
  title: string
  loading?: boolean
  error?: string
  hasData: boolean
  children?: ReactNode
  explanation?: GraphExplanation
}) {
  const [isExplained, setIsExplained] = useState(false)
  return <section className="panel chart-frame">
    <div className="panel-heading chart-heading">
      <h2>{title}</h2>
      {explanation && <button type="button" className="explain-button" aria-expanded={isExplained} onClick={() => setIsExplained(open => !open)}>
        <Info size={15}/>{isExplained ? 'Hide explanation' : 'Explain this graph'}
      </button>}
    </div>
    {isExplained && explanation && <div className="graph-explanation" aria-label={`Explanation for ${title}`}>
      <p>{explanation.what}</p>
      <dl><div><dt>X-axis</dt><dd>{explanation.xAxis}</dd></div><div><dt>Y-axis</dt><dd>{explanation.yAxis}</dd></div><div><dt>Series</dt><dd>{explanation.series.map(item => `${item.label}${item.unit ? ` (${item.unit})` : ''}`).join('; ') || 'No series recorded'}</dd></div></dl>
      <p><strong>Observed values</strong> · {explanation.data.length} displayed rows{explanation.series.length ? ` · ${explanation.series.map(item => rangeFor(explanation.data, item)).join(' · ')}` : ''}</p>
      <p><strong>Why it matters</strong> · {explanation.why}</p>
      {explanation.context && <p><strong>Context</strong> · {explanation.context}</p>}
      <p><strong>Limitations</strong> · {explanation.limitations}</p>
    </div>}
    {loading ? <Loading/> : error ? <ErrorState message={error}/> : hasData ? <div className="chart-frame-plot">{children}</div> : <Empty title="No compatible observations" detail="The selected artifact does not contain chartable observations."/>}
  </section>
}
