import { useQueries, useQuery } from '@tanstack/react-query'
import { api } from '../services/api'
import { ErrorState, Loading } from '../components/State'
import { Kpis } from '../components/demo/Kpis'
import { Replay } from '../components/demo/Replay'
import { HowItWorks } from '../components/demo/HowItWorks'
import { NightReplay } from '../components/demo/NightReplay'
import { BandwidthWhatIf } from '../components/demo/BandwidthWhatIf'
import { Reviewer } from '../components/demo/Reviewer'
import { POLICIES } from '../lib/demo'
import type { DemoWindow } from '../types/demo'
import './demo.css'

export function Demo() {
  const summary = useQuery({ queryKey: ['demo-summary'], queryFn: api.demoSummary })
  const delta = useQuery({ queryKey: ['delta-results'], queryFn: api.deltaResults })
  const confirmatory = useQuery({ queryKey: ['confirmatory', 'shhs'], queryFn: () => api.confirmatory('shhs'), retry: 0 })
  const streams = useQueries({ queries: POLICIES.map(p => ({ queryKey: ['demo-stream', p.id], queryFn: () => api.demoStream(p.id) })) })
  const night = useQuery({ queryKey: ['demo-night'], queryFn: api.demoNight, retry: 0 })
  const shhs = delta.data?.datasets.find(d => d.dataset === 'shhs') ?? delta.data?.datasets[0]
  const byPolicy: Record<string, DemoWindow[]> = {}
  streams.forEach((q, i) => { if (q.data) byPolicy[POLICIES[i].id] = q.data.windows })
  const streamsReady = POLICIES.every(p => byPolicy[p.id]?.length)
  const failure = [summary, delta, ...streams].find(q => q.isError)
  return <>
    <div className="page-title-row"><div><div className="eyebrow">KAI <span className="slash">/</span> LIVE DEMO</div><h1>Send less, keep the decision</h1>
      <p className="subtitle">Edge sensors usually pay for a frame in every window. Kai sends a decision only when it changes, and a calibrated test decides which changes may stay silent.</p></div></div>
    {failure && <ErrorState message={`Demo data unavailable: ${(failure.error as Error).message}`} />}
    {!failure && (!summary.data || !shhs || !streamsReady) && <Loading label="Loading demo data" />}
    {summary.data && shhs && <Kpis shhs={shhs.summary} summary={summary.data} />}
    {summary.data && streamsReady && <Replay summary={summary.data} streams={byPolicy} />}
    {night.data && <NightReplay night={night.data} />}
    <BandwidthWhatIf />
    <HowItWorks />
    {delta.data && summary.data && <Reviewer results={delta.data} confirmatory={confirmatory.data} alpha={summary.data.alpha} />}
  </>
}
