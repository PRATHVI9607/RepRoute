import { useEffect, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame, type GraphExplanation } from '../components/ChartFrame'
import { Empty, ErrorState, Loading } from '../components/State'
import { MetricCard } from '../components/KpiCard'
import { CHART_MARGIN, CHART_TICK_STYLE } from '../components/chartConfig'
import { api } from '../services/api'
import type { CertificationResponse, NetworkResponse, RepresentationResponse, SelectionResponse } from '../types/api'
import './WindowAnalysis.css'

type StageStatus = 'Available' | 'Aggregate only' | 'Implemented' | 'Data unavailable'
interface WindowSelectionResponse extends SelectionResponse { bytes_definition?: string; energy_source?: string; cost_unit?: string }
const fmt = (value: unknown, digits = 3) => {
  const number = typeof value === 'number' ? value : typeof value === 'string' && value.trim() !== '' ? Number(value) : NaN
  return Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—'
}
const text = (value: unknown) => typeof value === 'string' || typeof value === 'number' ? String(value) : '—'
const query = (values: Record<string, string | undefined>) => {
  const params = new URLSearchParams()
  Object.entries(values).forEach(([key, value]) => { if (value) params.set(key, value) })
  return params.toString()
}
function useApi<T>(key: string, path: string, enabled: boolean) {
  return useQuery({ queryKey: ['window-explorer', key, path], queryFn: () => api.section<T>(path), enabled })
}
function StageTag({ status }: { status: StageStatus }) {
  return <span className={`wa-status wa-status-${status.toLowerCase().replace(/ /g, '-')}`}>{status}</span>
}
function StageNav({ active, onSelect }: { active: string; onSelect: (id: string) => void }) {
  const stages: Array<[string, string, StageStatus]> = [
    ['signal', 'Signal & segmentation', 'Data unavailable'], ['window', 'Selected window', 'Data unavailable'],
    ['representations', 'Representations', 'Aggregate only'], ['evaluation', 'Model evaluation', 'Aggregate only'],
    ['certification', 'Certification', 'Aggregate only'], ['edge', 'Edge selection', 'Implemented'],
    ['network', 'Network', 'Aggregate only'], ['cloud', 'Cloud processing', 'Implemented'],
  ]
  return <nav className="wa-stage-nav" aria-label="Window journey stages">{stages.map(([id, label, status]) => <button type="button" key={id} className={active === id ? 'active' : ''} onClick={() => onSelect(id)}><span>{label}</span><StageTag status={status}/></button>)}</nav>
}
function DataTable({ headers, rows, empty }: { headers: string[]; rows: ReactNode; empty: boolean }) {
  return <div className="wa-table-wrap"><table><thead><tr>{headers.map(header => <th key={header}>{header}</th>)}</tr></thead><tbody>{rows}</tbody>{empty && <caption>Not available in the current experiment artifacts.</caption>}</table></div>
}
function Unavailable({ title, detail }: { title: string; detail: string }) {
  return <div className="wa-unavailable"><b>{title}</b><p>{detail}</p></div>
}

export function WindowAnalysis() {
  const [params, setParams] = useSearchParams()
  const selectedId = params.get('dataset') ?? ''
  const activeStage = params.get('stage') ?? 'signal'
  const overview = useQuery({ queryKey: ['window-analysis-overview'], queryFn: api.overview })
  const datasets = overview.data?.datasets ?? []
  const dataset = datasets.find(item => item.id === selectedId) ?? datasets.find(item => item.id === 'pu-v1') ?? datasets[0]
  const variants = (dataset?.window_variants ?? []).filter(item => typeof item.window_samples === 'number')
  const requestedSamples = Number(params.get('window_samples'))
  const variant = variants.find(item => item.window_samples === requestedSamples) ?? variants[0]
  const windowSamples = typeof variant?.window_samples === 'number' ? variant.window_samples : dataset?.configured_window_samples
  const profileMatchesWindow = Boolean(dataset && windowSamples != null && (dataset.id === 'pu-v1' ? variant?.variant !== 'pu16k' : windowSamples === dataset.configured_window_samples))
  const profilePath = `/representations?${query({ dataset: dataset?.id })}`
  const certPath = `/certification?${query({ experiment: 'e2', dataset: dataset?.id })}`
  const selectionPath = `/selection-cost?${query({ experiment: 'e3', dataset: dataset?.id })}`
  const networkPath = `/network-runtime?${query({ experiment: 'e7', dataset: dataset?.id })}`
  const profile = useApi<RepresentationResponse>('profile', profilePath, Boolean(dataset))
  const certification = useApi<CertificationResponse>('certification', certPath, Boolean(dataset))
  const selection = useApi<WindowSelectionResponse>('selection', selectionPath, Boolean(dataset))
  const network = useApi<NetworkResponse>('network', networkPath, Boolean(dataset))
  const durationMs = dataset?.sample_rate_hz && windowSamples ? windowSamples / dataset.sample_rate_hz * 1000 : null
  const rawBytes = windowSamples ? windowSamples * 2 : null
  const samplesUnavailable = !dataset?.available
  const representations = profile.data?.items ?? []
  const availableProfiles = representations.filter(item => item.profile_available)
  const profileRows = availableProfiles.filter(row => row.payload_mean_bytes != null).map(row => ({ representation: row.id, payload: row.payload_mean_bytes }))
  const profileExplanation: GraphExplanation = {
    what: 'Recorded mean encoded payload sizes from the E1 profile artifact. These are aggregate experiment measurements, not outputs encoded from the selected window.',
    xAxis: 'Representation ID', yAxis: 'Mean payload (bytes/window)', series: [{ key: 'payload', label: 'Aggregate mean payload', unit: ' bytes' }],
    why: 'Shows the communication-size trade-off represented in the existing profile artifact.',
    limitations: 'Aggregate only. Payload excludes framing. It does not describe a current window; absent profiles remain unavailable.',
    context: profile.data?.profile_source ?? undefined, data: profileRows,
  }
  const certificationRows = certification.data?.records ?? []
  const alphaOptions = [...new Set(certificationRows.map(row => row.alpha).filter((value): value is number => typeof value === 'number'))].sort((a, b) => a - b)
  const requestedAlpha = Number(params.get('cert_alpha'))
  const focusAlpha = alphaOptions.includes(requestedAlpha) ? requestedAlpha : alphaOptions.includes(0.02) ? 0.02 : alphaOptions[0]
  const foldVariantOptions = [...new Set((certification.data?.safe_set_results ?? []).filter(row => row.alpha === focusAlpha).map(row => row.variant).filter((value): value is string => typeof value === 'string'))].sort()
  const requestedVariant = params.get('cert_variant') ?? ''
  const foldVariant = foldVariantOptions.includes(requestedVariant) ? requestedVariant : foldVariantOptions.includes('v0') ? 'v0' : foldVariantOptions[0]
  const focusedCertification = certificationRows.filter(row => row.alpha === focusAlpha)
  const focusedFoldRows = (certification.data?.safe_set_results ?? []).filter(row => row.alpha === focusAlpha && row.variant === foldVariant)
  const policyRows = selection.data?.policies ?? []
  const netRows = network.data?.rows ?? []
  const set = (key: string, value: string) => { const next = new URLSearchParams(params); if (value) next.set(key, value); else next.delete(key); setParams(next) }
  const reset = () => setParams({})
  const selectStage = (id: string) => {
    set('stage', id)
    window.requestAnimationFrame(() => document.getElementById(`wa-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }
  useEffect(() => {
    if (params.get('stage')) document.getElementById(`wa-${activeStage}`)?.scrollIntoView({ block: 'start' })
  }, [activeStage, params])

  return <div className="wa-page">
    <div className="page-title-row"><div><div className="eyebrow">WINDOW-LEVEL RESEARCH</div><h1>{durationMs === 64 ? '64 ms Window Analysis' : 'Window Analysis'}</h1><p className="subtitle">Explore the selected dataset’s {durationMs == null ? 'configured' : `${fmt(durationMs)} ms`} window and follow the data path through edge selection, network framing and cloud inference.</p></div><span className="source-tag">Source-linked view</span></div>
    {overview.isLoading && <Loading/>}{overview.isError && <ErrorState message={(overview.error as Error).message}/>}
    {overview.data && <>
      <div className="filters wa-filters"><label className="filter-control">Dataset<select aria-label="Select dataset" value={dataset?.id ?? ''} onChange={event => { const next = new URLSearchParams(params); next.set('dataset', event.target.value); next.delete('window_samples'); setParams(next) }}>{datasets.map(item => <option key={item.id} value={item.id}>{item.title} · {item.id}</option>)}</select></label>
        {variants.length > 1 && <label className="filter-control">Window configuration<select aria-label="Select window configuration" value={String(windowSamples ?? '')} onChange={event => set('window_samples', event.target.value)}>{variants.map(item => <option key={String(item.variant)} value={String(item.window_samples)}>{String(item.variant)} · {Number(item.window_samples).toLocaleString()} samples</option>)}</select></label>}
        <button className="button secondary" onClick={reset}>Reset selection</button><span className="muted">Dataset and configuration are preserved in the URL.</span></div>
      {!dataset ? <Empty title="No configured dataset" detail="Dataset metadata is unavailable from the current API."/> : <>
        <section className="metrics-grid wa-metrics">
          <MetricCard label="Window duration" value={fmt(durationMs)} unit="ms" variant={durationMs === null ? 'unavailable' : 'number'} note="Configured samples ÷ sampling rate"/>
          <MetricCard label="Samples per window" value={fmt(windowSamples, 0)} variant={windowSamples == null ? 'unavailable' : 'number'} note={typeof variant?.source === 'string' ? variant.source : 'Dataset loader default or documented configuration'}/>
          <MetricCard label="Sampling rate" value={fmt(dataset.sample_rate_hz, 1)} unit="Hz" variant={dataset.sample_rate_hz === null ? 'unavailable' : 'number'} note={dataset.modality ?? 'Modality not documented'}/>
          <MetricCard label="Raw int16 size" value={fmt(rawBytes, 0)} unit="bytes" variant={rawBytes === null ? 'unavailable' : 'number'} note="Derived from samples × int16 width; excludes frame overhead"/>
        </section>
        <StageNav active={activeStage} onSelect={selectStage}/>

        <section id="wa-signal" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">01 · ACQUISITION & SEGMENTATION</div><h2>Continuous signal</h2></div><StageTag status="Data unavailable"/></div>
          <div className="wa-split"><div><p>{dataset.title} · {dataset.modality ?? 'modality not documented'} · {fmt(dataset.sample_rate_hz, 2)} Hz.</p><p>The PU loader quantises source recordings to <code>int16</code>, then segments them into non-overlapping windows; incomplete tail samples are dropped. Other datasets use their own loaders and window rules.</p><p className="wa-source">Source: <code>src/kai/data/{dataset.id === 'pu-v1' ? 'pu.py' : `${dataset.id.replace('-v1', '')}.py`}</code></p></div>
            {samplesUnavailable ? <Unavailable title="Not available in the current experiment artifacts." detail="The configured processed WindowSet file is absent. No continuous samples are exposed by the API, so a signal plot, source identifier, channel count, stride and overlap cannot be populated."/> : <Unavailable title="Signal preview API not available" detail="Dataset metadata is available, but the current API does not expose a bounded raw signal segment. No synthetic signal is substituted."/>}</div>
          <p className="wa-metadata"><b>Configured window</b> {fmt(windowSamples, 0)} samples · {fmt(durationMs)} ms · {dataset.window_count == null ? 'total window count unavailable' : `${dataset.window_count.toLocaleString()} windows`}. {dataset.id === 'pu-v1' ? `PU uses non-overlapping windows with stride ${fmt(windowSamples, 0)} samples; the remaining tail is dropped.` : 'Stride and overlap are not exposed by the dataset API for this selection.'}</p>
        </section>

        <section id="wa-window" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">02 · WINDOW INSPECTOR</div><h2>Individual window</h2></div><StageTag status="Data unavailable"/></div>
          <div className="wa-window-control"><label>Window index<input aria-label="Window index" type="number" min="0" disabled placeholder="Unavailable"/></label><span className="badge neutral">No WindowSet rows loaded</span></div>
          <Unavailable title="Window-level values are unavailable" detail="The repository has split manifests but no configured data/processed/*.npz WindowSet arrays. The API has no window-preview endpoint. Window IDs, timestamps, sample ranges, labels, per-window statistics and sample values therefore cannot be read or selected."/>
          <p className="wa-footnote">If data is restored, a future bounded endpoint should return a validated index, shape, dtype and a capped sample slice. This view does not calculate or invent an individual measurement.</p>
        </section>

        <section id="wa-representations" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">03 · ENCODING MENU</div><h2>Representation explorer</h2></div><StageTag status="Aggregate only"/></div>
          {profile.isLoading && <Loading/>}{profile.isError && <ErrorState message={(profile.error as Error).message}/>}
          {profile.data && !profileMatchesWindow && <Unavailable title="No matching profile for this window configuration" detail={`The selected configuration has ${fmt(windowSamples, 0)} samples. Existing E1 results use the dataset default and are hidden here to prevent a mismatched comparison.`}/>}
          {profile.data && profileMatchesWindow && <>
            <p>{profile.data.items.length} representation entries returned by the profile endpoint · {profile.data.experiment} · {profile.data.fold_count ?? 'fold count unavailable'} folds. Entries without a recorded profile remain visible as unavailable.</p>
            <p className="wa-integrity-note"><b>Aggregate experiment data:</b> these profile payloads and timings are not measurements generated from the selected window. The registry implementations are in <code>src/kai/reps/registry.py</code>; individual encodings need the missing WindowSet sample.</p>
            <ChartFrame title="Aggregate mean representation payload" hasData={profileRows.length > 0} explanation={profileExplanation}><div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={profileRows} margin={CHART_MARGIN}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="representation" tick={CHART_TICK_STYLE} height={50} label={{ value: 'Representation ID', position: 'insideBottom', offset: -25 }}/><YAxis tick={CHART_TICK_STYLE} width={74} label={{ value: 'Payload (bytes/window)', angle: -90, position: 'insideLeft' }}/><Tooltip formatter={value => `${fmt(value)} bytes`}/><Bar dataKey="payload" name="Aggregate mean payload" fill="#2869a6" maxBarSize={34}/></BarChart></ResponsiveContainer></div></ChartFrame>
            <DataTable headers={['Representation', 'Profile', 'Payload mean (B)', 'Wire mean (B)', 'Compression ratio', 'Encode (ms)', 'Disagreement', 'Macro F1']} empty={representations.length === 0} rows={representations.map(row => <tr key={row.id}><th scope="row">{row.id}</th><td>{row.profile_available ? 'Aggregate profile' : 'Not profiled'}</td><td>{fmt(row.payload_mean_bytes)}</td><td>{fmt(row.wire_mean_bytes)}</td><td>{fmt(row.compression_ratio)}</td><td>{fmt(row.encode_ms, 5)}</td><td>{fmt(row.disagreement_vs_reference)}</td><td>{fmt(row.macro_f1_vs_labels)}</td></tr>)}/>
            <p className="wa-footnote">Payload excludes framing; wire mean includes the frame overhead where reported. Disagreement compares decisions with the raw reference, not classification error. Registry values describe implementation support, not proof that each model artifact is installed for this dataset.</p>
          </>}
        </section>

        <section id="wa-evaluation" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">04 · TASK EVALUATION</div><h2>Model evaluation</h2></div><StageTag status="Aggregate only"/></div>
          {profile.data && profileMatchesWindow ? <><p>Aggregate E1 profile metrics, grouped by representation. Macro F1 is task classification performance against labels; disagreement is the rate at which a representation's task prediction differs from the raw reference prediction.</p><DataTable headers={['Representation', 'Macro F1 vs labels', 'Disagreement vs raw reference', 'Evidence level']} empty={!availableProfiles.length} rows={availableProfiles.map(row => <tr key={row.id}><th scope="row">{row.id}</th><td>{fmt(row.macro_f1_vs_labels)}</td><td>{fmt(row.disagreement_vs_reference)}</td><td>Aggregate E1 profile</td></tr>)}/></> : <Unavailable title="No compatible aggregate evaluation" detail="The E1 profile query is loading, unavailable, or incompatible with the selected window variant."/>}
          <Unavailable title="Selected-window prediction unavailable" detail="No per-window prediction, confidence, or task-specific error is recorded. Certification risks are shown separately below and are not classification metrics."/>
        </section>

        <section id="wa-certification" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">05 · SAFETY EVIDENCE</div><h2>Certification explorer</h2></div><StageTag status="Aggregate only"/></div>
          {certification.isLoading && <Loading/>}{certification.isError && <ErrorState message={(certification.error as Error).message}/>}
          {certification.data?.status === 'available' ? <><p>What certification means here: a calibration procedure provides statistical evidence about disagreement risk under its assumptions. It does not guarantee every fold or individual window meets the target.</p><p>Experiment <b>{certification.data.experiment}</b> · calibration units: {fmt(certification.data.calibration_units, 0)} · folds: {fmt(certification.data.fold_count, 0)} · source: <code>{certification.data.source ?? 'not recorded'}</code></p><div className="filters wa-cert-filters"><label className="filter-control">Target α<select aria-label="Certification target alpha" value={String(focusAlpha ?? '')} onChange={event => set('cert_alpha', event.target.value)}>{alphaOptions.map(value => <option key={value} value={value}>{value}</option>)}</select></label>{foldVariantOptions.length > 0 && <label className="filter-control">Fold evidence method<select aria-label="Fold evidence method" value={foldVariant ?? ''} onChange={event => set('cert_variant', event.target.value)}>{foldVariantOptions.map(value => <option key={value} value={value}>{value}</option>)}</select></label>}</div><DataTable headers={['Method', 'Target α', 'Expected disagreement risk', 'Risk interval', 'Folds within α', 'Evidence']} empty={!focusedCertification.length} rows={focusedCertification.map((row, index) => <tr key={`${text(row.method)}-${index}`}><th scope="row">{text(row.method)}</th><td>{fmt(row.alpha)}</td><td>{fmt(row.expected_disagreement_risk)}</td><td>{fmt(row.ci_lower)} – {fmt(row.ci_upper)}</td><td>{fmt(row.folds_within_alpha)}</td><td>Aggregate E2</td></tr>)}/>
            {certification.data.safe_set_results_status === 'available' && focusedFoldRows.length > 0 ? <><h3>Fold-level safe-set evidence · {foldVariant}</h3><p>Worst-policy risk is a separate fold-level safe-set quantity, not the expected disagreement risk above. Membership identities are not provided.</p><DataTable headers={['Fold', 'Method', 'α', 'Safe-set size', 'Worst-policy risk', 'Calibration units', 'Test units']} empty={false} rows={focusedFoldRows.map((row, index) => <tr key={`${text(row.fold)}-${index}`}><th scope="row">{text(row.fold)}</th><td>{text(row.variant)}</td><td>{fmt(row.alpha)}</td><td>{fmt(row.safe_set_size, 0)}</td><td>{fmt(row.risk_worst_policy)}</td><td>{fmt(row.n_calib, 0)}</td><td>{fmt(row.n_test, 0)}</td></tr>)}/></> : <Unavailable title="Fold-level safe-set table unavailable" detail={certification.data.safe_set_results_reason ?? 'No readable fold result rows match the selected alpha and method.'}/>}
            <p className="wa-footnote">Conditional certified risk is not recorded. Safe-set membership per representation is unavailable; high macro F1 is not certification evidence.</p></> : <Unavailable title="Certification evidence unavailable" detail={certification.data?.reason ?? 'E2 summary is unavailable for this dataset.'}/>}
        </section>

        <section id="wa-edge" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">06 · EDGE DECISION</div><h2>Cost-aware selection</h2></div><StageTag status="Implemented"/></div>
          <div className="wa-split"><div><p>Implemented selectors include fixed S0, greedy safe S1, cascade S1 and S2 MPC. Greedy safe selection minimizes the configured cost over the certified safe set intersected with feasible representations. Cascade starts from its free safe set and probes only when its value-of-information gate says probing may reduce cost. S2 plans across a finite horizon.</p><p>These are descriptions of source code in <code>src/kai/select/policies.py</code> and <code>src/kai/select/cost.py</code>, not a claim about this selected window.</p><p>Cost logic uses payload size plus framing, encoding and runtime cost, link/queue state, cloud decode/head latency, deadline penalties and configured energy estimates.</p></div><Unavailable title="No per-window selection trace" detail="The selected representation and its reason for this window are not recorded. Aggregate E3 policy outcomes below are separate experiment results."/></div>
          {selection.isLoading && <Loading/>}{selection.isError && <ErrorState message={(selection.error as Error).message}/>}
          {selection.data?.status === 'available' ? <><p className="wa-integrity-note"><b>Aggregate E3 experiment data:</b> policy rows are not decisions for the selected window. {selection.data.bytes_definition}. Cost uses {selection.data.cost_unit}; energy is {selection.data.energy_source}.</p><DataTable headers={['Policy', 'Wire B/window', 'Payload B/window', 'Cost (configured units)', 'p95 latency (ms)', 'SLO violation (fraction)', 'Energy (J) · modelled']} empty={!policyRows.length} rows={policyRows.map((row, index) => <tr key={`${text(row.policy)}-${index}`}><th scope="row">{text(row.policy)}</th><td>{fmt(row.bytes)}</td><td>{fmt(row.payload_bytes)}</td><td>{fmt(row.cost)}</td><td>{fmt(row.latency_p95_ms)}</td><td>{fmt(row.slo_violation)}</td><td>{fmt(row.energy_j)}</td></tr>)}/></> : <Unavailable title="Aggregate selection results unavailable" detail={selection.data?.reason ?? 'No E3 policy summary is available for the selected dataset.'}/>}
          <p className="wa-footnote">Payload is encoded representation bytes. Wire size includes framing; do not add the 28-byte overhead again. Reported energy values are modelled estimates, not physical measurements.</p>
        </section>

        <section id="wa-network" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">07 · COMMUNICATION</div><h2>Network journey</h2></div><StageTag status="Aggregate only"/></div>
          <p>The 28-byte frame overhead is implemented in <code>src/kai/contracts/frame.py</code> (24-byte header plus 4-byte CRC). Transmission status for the selected window is not available.</p>
          {network.isLoading && <Loading/>}{network.isError && <ErrorState message={(network.error as Error).message}/>}
          {network.data?.status === 'available' ? <><p><b>{network.data.measurement_classification ?? 'Measurement class not recorded'}</b> · {network.data.test_environment ?? network.data.backend ?? 'environment unavailable'} · overhead: {fmt(network.data.framing_overhead_bytes, 0)} bytes · {fmt(network.data.observations_per_setting, 0)} windows per setting.</p><DataTable headers={['Bandwidth (bps)', 'Measured p50 (ms)', 'Simulated p50 (ms)', 'Measured p95 (ms)', 'Simulated p95 (ms)', 'Delivery rate']} empty={!netRows.length} rows={netRows.map((row, index) => <tr key={`${text(row.bandwidth_bps)}-${index}`}><th scope="row">{fmt(row.bandwidth_bps, 0)}</th><td>{fmt(row.p50_real_ms)}</td><td>{fmt(row.p50_sim_ms)}</td><td>{fmt(row.p95_real_ms)}</td><td>{fmt(row.p95_sim_ms)}</td><td>{fmt(row.delivered_real)}</td></tr>)}/><p className="wa-footnote">Recorded runtime observations and DES simulated values are separate columns. This is a set of experiment observations, not a transmission of the selected window.</p></> : <Unavailable title="Network artifact unavailable" detail={network.data?.reason ?? 'No matching E7 runtime observations are available.'}/>}
        </section>

        <section id="wa-cloud" className="panel wa-stage"><div className="wa-stage-head"><div><div className="eyebrow">08 · CLOUD PROCESSING</div><h2>Frame validation, decoding & task inference</h2></div><StageTag status="Implemented"/></div>
          <div className="wa-journey-flow"><span>Receive frame</span><i>→</i><span>Validate header + CRC</span><i>→</i><span>Decode representation</span><i>→</i><span>Cloud head inference</span><i>→</i><span>Reply</span></div>
          <p>The cloud validates framing and representation contract identity, decodes the payload for the selected head, and runs task inference. The edge chooses/encodes a representation; cloud-side diagnosis remains in the cloud.</p>
          <p>Implementation: <code>src/kai/contracts/frame.py</code>, <code>src/kai/link/framing.py</code>, and <code>src/kai/cloud/server.py</code>. The cloud returns an OK decision, NEEDS_BUNDLE, BAD_PAYLOAD, or PONG response according to the received frame.</p>
          <Unavailable title="No cloud outcome for the selected window" detail="No corresponding window frame, reply, decoded value, or prediction artifact is available in this checkout. The described path is implemented behavior, not a live event or a physical-device result."/>
        </section>

        <section className="panel wa-completeness"><div className="eyebrow">EVIDENCE SUMMARY</div><h2>What this journey can show today</h2><div className="wa-evidence-grid"><div><StageTag status="Available"/><b>Configuration metadata</b><span>Dataset rate and configured window size</span></div><div><StageTag status="Aggregate only"/><b>Experiment evidence</b><span>E1 profiles, E2 certification summary, E3 selection aggregates, E7 network results</span></div><div><StageTag status="Implemented"/><b>Source behavior</b><span>Representation, selector, framing and cloud processing implementations</span></div><div><StageTag status="Data unavailable"/><b>Selected-window journey</b><span>Raw samples, individual encodings, prediction, certificate decision, selector trace and network/cloud event</span></div></div></section>
      </>}
    </>}
  </div>
}
