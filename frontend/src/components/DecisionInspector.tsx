import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import { DataTable } from './DataTable'
import { Empty, ErrorState, Loading } from './State'
import { api } from '../services/api'
import type { DecisionTracePage, DecisionTraceRuns, DecisionTraceSummary } from '../types/api'

const stages = [
  { id: 'input', label: 'Input window', lane: '' }, { id: 'candidates', label: 'Candidates', lane: 'edge' },
  { id: 'certification', label: 'Certification', lane: 'edge' }, { id: 'cost_evaluation', label: 'Cost evaluation', lane: 'edge' },
  { id: 'selection', label: 'Selection', lane: 'edge' }, { id: 'encoding', label: 'Encoding', lane: 'edge' },
  { id: 'transmission', label: 'Network', lane: 'network' }, { id: 'cloud', label: 'Cloud inference', lane: 'cloud' },
]
const asRecord = (value: unknown): Record<string, unknown> => value && typeof value === 'object' ? value as Record<string, unknown> : {}
const display = (value: unknown) => value === null || value === undefined || value === '' ? 'Not recorded' : typeof value === 'object' ? JSON.stringify(value) : String(value)
const number = (value: unknown, unit = '') => typeof value === 'number' && Number.isFinite(value) ? `${value.toLocaleString(undefined, { maximumFractionDigits: 3 })}${unit}` : 'Not recorded'

export function DecisionInspector() {
  const [params, setParams] = useSearchParams()
  const [windowSearch, setWindowSearch] = useState(params.get('window_search') ?? '')
  const dataset = params.get('dataset') ?? ''
  const experiment = params.get('trace_experiment') ?? ''
  const runId = params.get('trace_run') ?? ''
  const selectedWindowId = params.get('window_id') ?? ''
  const offset = Number(params.get('trace_offset') ?? '0') || 0
  const set = (key: string, value: string) => { const next = new URLSearchParams(params); if (value) next.set(key, value); else next.delete(key); setParams(next) }
  const update = (changes: Record<string, string>) => { const next = new URLSearchParams(params); Object.entries(changes).forEach(([key,value]) => value ? next.set(key,value) : next.delete(key)); setParams(next) }
  const reset = () => { setParams({}) ; setWindowSearch('') }
  const overview = useQuery({ queryKey: ['overview'], queryFn: api.overview })
  const runsPath = `/decision-traces/runs?${new URLSearchParams({ ...(dataset ? { dataset } : {}), ...(experiment ? { experiment } : {}) })}`
  const runs = useQuery({ queryKey: ['decision-trace-runs', runsPath], queryFn: () => api.section<DecisionTraceRuns>(runsPath) })
  const selectedRun = runs.data?.items.find(item => item.run_id === runId)
  const summary = useQuery({ queryKey: ['decision-trace-summary', runId], queryFn: () => api.section<DecisionTraceSummary>(`/decision-traces/runs/${encodeURIComponent(runId)}/summary`), enabled: !!runId && !!selectedRun?.trace_available })
  const pagePath = `/decision-traces/runs/${encodeURIComponent(runId)}/windows?${new URLSearchParams({ offset: String(offset), limit: '50', ...(windowSearch ? { search: windowSearch } : {}) })}`
  const page = useQuery({ queryKey: ['decision-trace-windows', pagePath], queryFn: () => api.section<DecisionTracePage>(pagePath), enabled: !!runId && !!selectedRun?.trace_available })
  const windows = page.data?.items ?? []
  const effectiveWindowId = selectedWindowId || String(windows[0]?.window_id ?? '')
  const detail = useQuery({ queryKey: ['decision-trace-window', runId, effectiveWindowId], queryFn: () => api.section<{ item: Record<string, unknown> }>(`/decision-traces/runs/${encodeURIComponent(runId)}/windows/${encodeURIComponent(effectiveWindowId)}`), enabled: !!runId && !!selectedRun?.trace_available && !!effectiveWindowId })
  const row = detail.data?.item
  const provenance = asRecord(summary.data?.provenance)
  const candidateRows = Array.isArray(row?.candidates) ? row.candidates.map(item => asRecord(item)) : []
  const representationOptions = useMemo(() => (overview.data?.datasets ?? []).map(item => [item.id, item.title] as [string, string]), [overview.data])

  useEffect(() => {
    if (!selectedWindowId && windows[0]?.window_id !== undefined) set('window_id', String(windows[0].window_id))
  }, [selectedWindowId, windows, setParams])

  if (overview.isLoading || runs.isLoading) return <><div className="page-title-row"><div><div className="eyebrow">EDGE → NETWORK → CLOUD</div><h1>Decision Inspector</h1><p className="subtitle">Trace one recorded window through selection, transmission and cloud inference.</p></div></div><Loading/></>
  if (overview.isError) return <ErrorState message={(overview.error as Error).message}/>
  if (runs.isError) return <ErrorState message={(runs.error as Error).message}/>
  return <>
    <div className="page-title-row"><div><div className="eyebrow">EDGE → NETWORK → CLOUD</div><h1>Decision Inspector</h1><p className="subtitle">Inspect only window-level facts recorded by the edge and cloud runtime.</p></div><span className="source-tag">Versioned trace schema · v1</span></div>
    <section className="panel decision-filters"><div className="filters">
      <label className="filter-control">Dataset<select value={dataset} onChange={event => update({ dataset: event.target.value, trace_run: '', window_id: '', trace_offset: '0' })}><option value="">All datasets</option>{representationOptions.map(([id,title]) => <option key={id} value={id}>{title}</option>)}</select></label>
      <label className="filter-control">Experiment<select value={experiment} onChange={event => update({ trace_experiment: event.target.value, trace_run: '', window_id: '', trace_offset: '0' })}><option value="">All experiments</option>{[...new Set((runs.data?.items ?? []).map(item => item.experiment).filter((item): item is string => !!item))].sort().map(item => <option key={item} value={item}>{item}</option>)}</select></label>
      <label className="filter-control">Recorded run<select value={runId} onChange={event => update({ trace_run: event.target.value, window_id: '', trace_offset: '0' })}><option value="">Choose a run</option>{(runs.data?.items ?? []).map(item => <option key={item.run_id} value={item.run_id}>{item.run_id} · {item.experiment ?? 'experiment unavailable'} · {item.trace_status}</option>)}</select></label>
      <button type="button" className="button secondary" onClick={reset}>Reset filters</button>
    </div><small>{runs.data?.available_count ?? 0} runs with traces · {runs.data?.unavailable_count ?? 0} historical runs without recorded traces</small></section>
    {!runId && <Empty title="Select a run to inspect" detail={runs.data?.reason ?? 'Choose a run that has an explicit versioned trace. Historical runs without one stay unavailable.'}/>}
    {runId && selectedRun && !selectedRun.trace_available && <div className="panel trace-unavailable"><div className="edge-cloud-mark">E ↔ C</div><div><h2>Per-window decisions were not recorded for this historical run</h2><p>This run has registry/artifact summaries, but no versioned per-window trace linked to its run ID. The inspector will not reconstruct decisions from aggregate metrics or unassociated telemetry files.</p></div></div>}
    {runId && !selectedRun && !runs.isLoading && <Empty title="Run not found in the current filters" detail="Reset or adjust the dataset and experiment filters."/>}
    {selectedRun?.trace_available && <>
      {summary.isLoading && <Loading/>}{summary.isError && <ErrorState message={(summary.error as Error).message}/>}
      {summary.data?.status === 'corrupt' && <ErrorState message={summary.data.reason ?? 'The trace artifact is corrupt or uses an unsupported schema.'}/>}
      {summary.data?.status === 'incomplete' && <p className="notice trace-incomplete">Partial trace: {summary.data.reason}</p>}
      {(summary.data?.status === 'available' || summary.data?.status === 'incomplete') && <div className="trace-summary"><div><small>Recorded windows</small><strong>{summary.data.window_count ?? '—'}</strong></div><div><small>Run</small><strong>{summary.data.run_id}</strong></div><div><small>Outcomes</small><strong>{Object.entries(summary.data.outcomes).map(([key,value]) => `${key} ${value}`).join(' · ') || '—'}</strong></div></div>}
      <section className="panel"><div className="panel-heading"><div><div className="eyebrow">WINDOW TRACE</div><h2>Execution path</h2></div><span className="badge neutral">Run {runId}</span></div>
        <div className="window-controls"><label className="filter-control">Find window ID<input value={windowSearch} placeholder="Enter a window ID" onChange={event => setWindowSearch(event.target.value)} onKeyDown={event => event.key === 'Enter' && set('window_search', windowSearch)} onBlur={() => set('window_search', windowSearch)}/></label><label className="filter-control">Window<select aria-label="Select window" value={effectiveWindowId} onChange={event => set('window_id', event.target.value)}><option value="">Choose recorded window</option>{windows.map(item => <option key={String(item.window_id)} value={String(item.window_id)}>Window {String(item.window_id)} · {String(asRecord(item.transmission).status ?? 'status unavailable')}</option>)}</select></label><button type="button" className="button secondary" disabled={offset <= 0} onClick={() => set('trace_offset', String(Math.max(0, offset - 50)))}>Previous page</button><button type="button" className="button secondary" disabled={page.data?.total === null || page.data?.total === undefined || offset + 50 >= page.data.total} onClick={() => set('trace_offset', String(offset + 50))}>Next page</button></div>
        {page.isLoading && <Loading/>}{page.isError && <ErrorState message={(page.error as Error).message}/>}{page.data?.status === 'corrupt' && <ErrorState message={page.data.reason ?? 'The trace rows could not be read.'}/ >}{!windows.length && page.data?.status === 'available' && <Empty title="No matching window" detail="No recorded window ID matches the current search."/>}
        <div className="decision-timeline">{stages.map(stage => <div className={`decision-stage ${stage.lane}`} key={stage.id}><b>{stage.label}</b><small>{row ? stage.id === 'input' ? `#${display(row.window_id)}` : stage.id === 'candidates' ? `${candidateRows.length} candidates` : stage.id === 'selection' ? display(asRecord(row.selection).selected_representation_id) : stage.id === 'transmission' ? display(asRecord(row.transmission).status) : stage.id === 'cloud' ? display(asRecord(row.cloud).decode_status) : display(asRecord(row[stage.id]).status ?? 'Recorded') : 'Select a recorded window'}</small></div>)}</div>
      </section>
      {detail.isLoading && <Loading/>}{detail.isError && <ErrorState message={(detail.error as Error).message}/>}
      {row && <>
        <section className="panel"><div className="panel-heading"><div><div className="eyebrow">EDGE CANDIDATES</div><h2>Representation eligibility and predictor scores</h2></div><span className="source-tag">Predictor scores may be absent for cascade windows that skip probing</span></div><DataTable rows={candidateRows} rowKey={item => String(item.representation_id)} columns={[{key:'representation_id',label:'Representation'},{key:'eligible',label:'Safe-set eligible',render:item => item.eligible ? 'Yes' : 'No'},{key:'predictor_score',label:'Predictor score',render:item => number(item.predictor_score)}]}/><p>Reference prediction is {display(row.reference_prediction)}; the runtime does not record it for this trace.</p></section>
        <div className="trace-detail-grid"><section className="panel"><div className="eyebrow">CERTIFICATION</div><h2>Safe-set decision</h2><dl className="detail-list">{Object.entries(asRecord(row.certification)).map(([key,value]) => <div key={key}><dt>{key.replace(/_/g,' ')}</dt><dd>{display(value)}</dd></div>)}</dl></section><section className="panel"><div className="eyebrow">SELECTION</div><h2>Edge policy result</h2><dl className="detail-list">{Object.entries(asRecord(row.selection)).map(([key,value]) => <div key={key}><dt>{key.replace(/_/g,' ')}</dt><dd>{display(value)}</dd></div>)}</dl></section><section className="panel"><div className="eyebrow">COST & ENCODING</div><h2>Recorded cost components</h2><dl className="detail-list">{Object.entries({...asRecord(row.cost_evaluation), ...asRecord(row.encoding)}).map(([key,value]) => <div key={key}><dt>{key.replace(/_/g,' ')}</dt><dd>{display(value)}</dd></div>)}</dl></section><section className="panel"><div className="eyebrow">NETWORK & CLOUD</div><h2>Delivery and inference</h2><dl className="detail-list">{Object.entries({...asRecord(row.transmission), ...asRecord(row.cloud)}).map(([key,value]) => <div key={key}><dt>{key.replace(/_/g,' ')}</dt><dd>{display(value)}</dd></div>)}</dl></section></div>
        <section className="panel"><div className="eyebrow">RUN PROVENANCE</div><h2>Trace context</h2><dl className="detail-list">{Object.entries(provenance).map(([key,value]) => <div key={key}><dt>{key.replace(/_/g,' ')}</dt><dd>{display(value)}</dd></div>)}</dl><p>Source {summary.data?.source ?? 'Not recorded'} · schema version 1 · generated trace time is not a hardware or sensor acquisition timestamp.</p></section>
      </>}
    </>}
  </>
}
