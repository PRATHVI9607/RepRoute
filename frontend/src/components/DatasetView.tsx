import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame, type GraphExplanation } from './ChartFrame'
import { BAR_CATEGORY_GAP, CHART_MARGIN, CHART_TICK_STYLE, categoryBarSize } from './chartConfig'
import { DataTable } from './DataTable'
import { Empty } from './State'
import type { Dataset } from '../types/api'

const fmt = (x: unknown, digits = 2) => typeof x === 'number' && Number.isFinite(x) ? x.toLocaleString(undefined, { maximumFractionDigits: digits }) : 'Not recorded'

export function DatasetView({ datasets }: { datasets: Dataset[] }) {
  const classes = datasets.flatMap(dataset => Object.entries(dataset.class_distribution ?? {}).map(([label, count]) => ({ dataset: dataset.title, label, category: `${dataset.title} · ${label}`, count })))
  const classExplanation: GraphExplanation = {
    what: 'Counts the recorded labels in the readable processed WindowSets returned for the selected dataset filter.',
    xAxis: 'Windows (count)', yAxis: 'Dataset and class label', series: [{ key: 'count', label: 'Windows', unit: ' windows' }],
    why: 'The observed class mix provides context for interpreting dataset coverage and downstream task results.',
    limitations: 'Only labels present in readable processed artifacts appear. Counts are not inferred from dataset names or descriptions.',
    context: `${datasets.map(dataset => dataset.id).join(', ') || 'No dataset selected'}; source is the datasets API response.`, data: classes,
  }
  return <>
    <div className="dataset-status-summary"><span>Configured: {datasets.length}</span><span>Processed: {datasets.filter(d => d.processed_status === 'processed').length}</span><span>Evaluated registry workspaces: {datasets.filter(d => d.evaluated_status === 'evaluated').length}</span><p>Configuration, processed WindowSet availability, and evaluation artifacts are independent statuses. A YAML file alone is not evidence of processing.</p></div>
    <section className="panel"><h2>Dataset configuration and evidence</h2><DataTable rows={datasets as unknown as Array<Record<string, unknown>>} rowKey={r => String(r.id)} columns={[{key:'title',label:'Dataset'},{key:'id',label:'Dataset ID'},{key:'designation',label:'Role'},{key:'modality',label:'Modality'},{key:'sample_rate_hz',label:'Sample rate (Hz)',render:r=>fmt(r.sample_rate_hz,1)},{key:'window_variants',label:'Window samples',render:r=>{const variants=r.window_variants as Array<Record<string,unknown>>;return variants.map(item=>`${item.variant}: ${item.window_samples??'Not recorded'}`).join('; ')||'Not recorded'}},{key:'window_count',label:'Windows',render:r=>fmt(r.window_count,0)},{key:'physical_unit',label:'Physical unit'},{key:'reference_model',label:'Reference model',render:r=>String(r.reference_model??'Not recorded')},{key:'bottleneck',label:'Bottleneck',render:r=>String(r.bottleneck??'Not recorded')},{key:'split_manifests',label:'Folds',render:r=>{const splits=r.split_manifests as Array<Record<string,unknown>>;return splits.length?splits.map(item=>`${item.level??'level'}: ${item.fold_count??'—'}`).join('; '):'Not recorded'}},{key:'processed_status',label:'Processed'},{key:'evaluated_status',label:'Evaluated'},{key:'compatible_experiment_runs',label:'Workspace runs',render:r=>fmt(r.compatible_experiment_runs,0)}]}/></section>
    <p className="metric-note">Sample rates and processing defaults are read from the dataset loader. Window counts and class distributions are shown only when a readable processed WindowSet artifact is available. PU 16k is a Paderborn window-size study configuration, not a separate dataset.</p>
    {classes.length > 0 ? <ChartFrame title="Processed WindowSet class distribution" hasData explanation={classExplanation}><div className="chart-scroll-region"><div className="chart" style={{ height: `${Math.max(352, classes.length * 26)}px` }}><ResponsiveContainer width="100%" height="100%"><BarChart data={classes} layout="vertical" margin={CHART_MARGIN} barCategoryGap={BAR_CATEGORY_GAP}><CartesianGrid strokeDasharray="3 3" horizontal={false}/><XAxis type="number" allowDecimals={false} domain={[0, 'auto']} tick={CHART_TICK_STYLE} height={52} label={{value:'Windows per label (count)',position:'insideBottom',offset:-28}}/><YAxis type="category" dataKey="category" width={176} tick={CHART_TICK_STYLE} label={{value:'Dataset · class label',angle:-90,position:'insideLeft'}}/><Tooltip formatter={value=>`${fmt(value,0)} windows`} labelFormatter={value=>`Dataset · class: ${value}`}/><Bar dataKey="count" name="Windows" fill="#2869a6" barSize={categoryBarSize(classes.length,1,Math.max(264,classes.length*26-88))} maxBarSize={20}/></BarChart></ResponsiveContainer></div></div></ChartFrame> : <Empty title="Class distribution unavailable" detail="Not available in the current experiment artifacts. No readable processed WindowSet labels were found."/>}
  </>
}
