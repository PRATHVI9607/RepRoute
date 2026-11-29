import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame, type GraphExplanation } from './ChartFrame'
import { BAR_CATEGORY_GAP, CHART_MARGIN, CHART_TICK_STYLE, categoryBarSize } from './chartConfig'
import { DataTable } from './DataTable'
import { Empty, ErrorState, Loading } from './State'
import type { ComparisonResponse } from '../types/api'

const fmt = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 4 }) : '—'

export function RunComparison({ selectedCount, clear, dimension, onDimensionChange, loading, error, data }: {
  selectedCount: number; clear: () => void; dimension: string; onDimensionChange: (value: string) => void;
  loading: boolean; error?: Error; data?: ComparisonResponse
}) {
  const [selectedMetric, setSelectedMetric] = useState('')
  const metrics = data?.metrics ?? []
  const metricNames = useMemo(() => metrics.map(row => String(row.metric)), [metrics])
  const metric = metricNames.includes(selectedMetric) ? selectedMetric : metricNames[0] ?? ''
  const selected = metrics.find(row => String(row.metric) === metric)
  const chartData = data?.run_ids.map(runId => ({ run_id: runId, value: selected?.[runId] }))
    .filter(row => typeof row.value === 'number' && Number.isFinite(row.value)) ?? []
  const metricExplanation: GraphExplanation = {
    what: `Shows the recorded ${metric || 'selected metric'} value for each run in this comparison.`,
    xAxis: 'Selected run ID', yAxis: 'Recorded metric value (registry unit not specified)',
    series: metric ? [{ key: 'value', label: metric }] : [],
    why: 'Run-level values are useful only after the compatibility status and provenance above have been reviewed.',
    limitations: 'The API withholds incompatible or insufficiently documented numeric comparisons. Registry metric units may not be encoded in the metric key; this chart is descriptive and does not establish causal effects.',
    context: `Comparison status: ${data?.status ?? 'not available'}; ${data?.reason ?? 'no comparison selected'}.`, data: chartData,
  }
  const comparable = data?.status === 'compatible' || data?.status === 'compatible_with_caveats'
  return <section className="panel comparison-panel">
    <div className="panel-heading"><div><div className="eyebrow">RUN-LEVEL ANALYSIS</div><h2>Experiment comparison</h2></div><div className="comparison-status"><span>{selectedCount} selected · maximum 10</span><button type="button" className="button secondary" onClick={clear} disabled={!selectedCount}>Clear selection</button></div></div>
    <label className="filter-control comparison-dimension">Comparison dimension<select aria-label="Comparison dimension" value={dimension} onChange={event => onDimensionChange(event.target.value)}><option value="auto">Automatic compatibility</option><option value="policy">Policy comparison</option><option value="network_condition">Network condition</option><option value="representation">Representation comparison</option><option value="dataset_transfer">Dataset transfer</option></select></label>
    {selectedCount < 2 && <Empty title={selectedCount ? 'Select at least one more run' : 'Choose runs from the registry'} detail="Select two or more runs to review their dataset, evaluation protocol, shared metrics, and provenance."/>}
    {loading && <Loading/>}{error && <ErrorState message={error.message}/>}
    {data && <>
      <div className={`comparison-explanation ${data.category}`}><div className="comparison-status"><span className={`badge ${data.status === 'compatible' ? 'good' : data.status === 'incompatible' ? 'bad' : 'neutral'}`}>{data.category.replace(/_/g, ' ')}</span><strong>{data.reason}</strong></div><p>{data.metric_comparison}</p>{data.compatibility.differing_fields.length > 0 && <p>Conditions that differ: {data.compatibility.differing_fields.join(', ')}.</p>}{data.compatibility.missing_required_fields.length > 0 && <p>Missing provenance: {data.compatibility.missing_required_fields.join(', ')}.</p>}</div>
      <DataTable rows={data.items} rowKey={row => String(row.run_id)} columns={[{key:'run_id',label:'Run ID'},{key:'experiment',label:'Experiment'},{key:'dataset_label',label:'Dataset',render:row => String(row.dataset_label ?? 'Not recorded')},{key:'registry_workspace',label:'Workspace'},{key:'registry_source',label:'Registry provenance'},{key:'config_hash',label:'Run configuration hash'},{key:'seed',label:'Seed'},{key:'git_sha',label:'Git SHA',render:row => String(row.git_sha ?? 'Not recorded').slice(0,12)}]}/>
      {comparable && metricNames.length > 0 && <>
        <label className="filter-control comparison-metric">Metric<select aria-label="Comparison metric" value={metric} onChange={event => setSelectedMetric(event.target.value)}>{metricNames.map(name => <option key={name} value={name}>{name}</option>)}</select></label>
        <ChartFrame title={`Recorded ${metric}`} hasData={chartData.length > 0} explanation={metricExplanation}><div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={CHART_MARGIN} barCategoryGap={BAR_CATEGORY_GAP}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="run_id" tick={CHART_TICK_STYLE} height={52} label={{value:'Selected run ID',position:'insideBottom',offset:-28}}/><YAxis domain={([minimum,maximum])=>[Math.min(0,Number(minimum)||0),Math.max(0,Number(maximum)||0)]} tick={CHART_TICK_STYLE} width={76} label={{value:'Recorded metric value (unit as reported)',angle:-90,position:'insideLeft'}}/><Tooltip formatter={value => fmt(value)}/><Bar dataKey="value" name={metric} fill="#2869a6" barSize={categoryBarSize(chartData.length)} maxBarSize={20}/></BarChart></ResponsiveContainer></div></ChartFrame>
        <DataTable rows={metrics} rowKey={row => String(row.metric)} columns={[{key:'metric',label:'Shared metric'},...data.run_ids.map(runId=>({key:runId,label:runId,render:(row:Record<string,unknown>)=>fmt(row[runId])})),{key:'delta_vs_first',label:'Delta vs first selected run',render:row=>JSON.stringify(row.delta_vs_first)}]}/>
      </>}
      {comparable && metricNames.length === 0 && <Empty title="No shared metric fields" detail="The selected registry rows do not contain a metric key present in every run; no comparison values are calculated."/>}
      {!comparable && <Empty title={data.status === 'incompatible' ? 'These runs cannot be compared under this protocol' : 'Compatibility cannot be established'} detail="Review the missing or differing provenance above. Numeric comparison is withheld until the required conditions are documented."/>}
      <details className="comparison-provenance"><summary>Compatibility provenance by run</summary><pre>{JSON.stringify(data.compatibility.runs, null, 2)}</pre></details>
    </>}
  </section>
}
