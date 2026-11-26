import { Legend, Line, LineChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame, type GraphExplanation } from './ChartFrame'
import { MetricCard } from './KpiCard'
import { CHART_MARGIN, CHART_TICK_STYLE } from './chartConfig'
import { DataTable } from './DataTable'
import type { NetworkResponse } from '../types/api'

const fmt = (x: unknown, digits = 3) => typeof x === 'number' && Number.isFinite(x) ? x.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—'

export function NetworkView({ data }: { data: NetworkResponse }) {
  const explanation: GraphExplanation = {
    what: 'Plots the recorded median and 95th-percentile latency against each configured bandwidth setting.',
    xAxis: 'Configured bandwidth (bits per second)', yAxis: 'Latency (milliseconds)',
    series: [
      { key: 'p50_real_ms', label: 'Measured p50', unit: ' ms' }, { key: 'p50_sim_ms', label: 'DES simulated p50', unit: ' ms' },
      { key: 'p95_real_ms', label: 'Measured p95', unit: ' ms' }, { key: 'p95_sim_ms', label: 'DES simulated p95', unit: ' ms' },
    ],
    why: 'It shows how the recorded network condition relates to communication latency for the selected experiment.',
    limitations: `${data.measurement_classification ?? 'Measurement classification is unavailable'}. Measured and DES simulated series are separate; these are not physical Raspberry Pi measurements. The chart is descriptive and does not establish causation.`,
    context: `${data.experiment}; ${data.dataset ?? 'dataset not recorded'}; ${data.backend ?? 'backend not recorded'}; ${data.test_environment ?? 'environment not recorded'}.`, data: data.rows,
  }
  return <>
    <div className="notice"><div><b>{data.experiment} · {data.measurement_classification ?? 'source classification unavailable'}</b><span>Environment: {data.test_environment ?? 'Not recorded'}. These are socket/Docker-on-laptop runs plus DES simulation, not physical Raspberry Pi measurements. The observation count comes from the recorded experiment environment description.</span></div></div>
    <div className="metrics-grid network-metrics">
      <MetricCard label="Backend" value={data.backend ?? 'Not recorded'} variant="text"/>
      <MetricCard label="Observations per rate" value={fmt(data.observations_per_setting, 0)} variant={typeof data.observations_per_setting==='number'?'number':'unavailable'} unit={typeof data.observations_per_setting==='number'?'observations':undefined}/>
      <MetricCard label="Framing overhead" value={data.framing_overhead_bytes === null ? 'Unavailable' : fmt(data.framing_overhead_bytes, 0)} variant={data.framing_overhead_bytes === null?'unavailable':'number'} unit={data.framing_overhead_bytes === null?undefined:'bytes'}/>
    </div>
    <ChartFrame title="Latency across configured bandwidth settings" hasData={data.rows.length > 0} explanation={explanation}><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={data.rows} margin={CHART_MARGIN}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis type="number" dataKey="bandwidth_bps" name="Bandwidth" unit=" bps" tickFormatter={value => fmt(value, 0)} tick={CHART_TICK_STYLE} height={52} label={{value:'Configured bandwidth (bps)',position:'insideBottom',offset:-27}}/><YAxis name="Latency" unit=" ms" domain={[0, 'auto']} tickFormatter={value => fmt(value, 0)} tick={CHART_TICK_STYLE} width={68} label={{value:'Latency (ms)',angle:-90,position:'insideLeft'}}/><Tooltip formatter={value => `${fmt(value, 3)} ms`} labelFormatter={value => `Bandwidth: ${fmt(value, 0)} bps`}/><Legend verticalAlign="top" height={36}/><Line type="linear" dataKey="p50_real_ms" name="Measured p50" stroke="#0b766e" strokeWidth={2} dot={{r:3}} activeDot={{r:5}}/><Line type="linear" dataKey="p50_sim_ms" name="DES simulated p50" stroke="#0b766e" strokeWidth={2} strokeDasharray="5 4" dot={{r:3}} activeDot={{r:5}}/><Line type="linear" dataKey="p95_real_ms" name="Measured p95" stroke="#2869a6" strokeWidth={2} dot={{r:3}} activeDot={{r:5}}/><Line type="linear" dataKey="p95_sim_ms" name="DES simulated p95" stroke="#2869a6" strokeWidth={2} strokeDasharray="5 4" dot={{r:3}} activeDot={{r:5}}/></LineChart></ResponsiveContainer></div></ChartFrame>
    <section className="panel"><h2>Network observations</h2><DataTable rows={data.rows} rowKey={(row, index) => `${row.experiment}-${row.bandwidth_bps}-${index}`} columns={[{key:'experiment',label:'Experiment'},{key:'backend',label:'Backend',render:()=>data.backend??'Not recorded'},{key:'bandwidth_bps',label:'Bandwidth (bps)',render:r=>fmt(r.bandwidth_bps,0)},{key:'observations',label:'Observations',render:r=>fmt(r.observations,0)},{key:'measurement_classification',label:'Measurement class',render:()=>data.measurement_classification??'Not recorded'},{key:'p50_real_ms',label:'Measured p50 (ms)',render:r=>fmt(r.p50_real_ms)},{key:'p95_real_ms',label:'Measured p95 (ms)',render:r=>fmt(r.p95_real_ms)},{key:'p50_sim_ms',label:'Simulated p50 (ms)',render:r=>fmt(r.p50_sim_ms)},{key:'p95_sim_ms',label:'Simulated p95 (ms)',render:r=>fmt(r.p95_sim_ms)},{key:'delivery_rate',label:'Measured delivery rate',render:r=>fmt(r.delivery_rate)},{key:'test_environment',label:'Test environment',render:()=>data.test_environment??'Not recorded'}]}/></section>
  </>
}
