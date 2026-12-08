import { useQuery } from '@tanstack/react-query'
import { api } from '../services/api'
import { ErrorState, Loading } from '../components/State'
import { BeforeAfter } from '../components/demo/BeforeAfter'
import './demo.css'

export function Results() {
  const q = useQuery({ queryKey: ['context-results'], queryFn: api.contextResults, retry: 0 })
  return <>
    <div className="page-title-row"><div><div className="eyebrow">KAI <span className="slash">/</span> BEFORE AND AFTER</div><h1>What neighbouring windows and pretrained encoders add</h1>
      <p className="subtitle">Label macro-F1 of the original f_raw next to the best exploratory method per dataset. Gains and losses are both listed.</p></div></div>
    {q.isLoading && <Loading label="Loading results" />}
    {q.isError && <ErrorState message={`Results unavailable: ${(q.error as Error).message}`} />}
    {q.data && <BeforeAfter data={q.data} />}
  </>
}
