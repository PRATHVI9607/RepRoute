export interface BenchMetric {
  label: string
  value: string
  detail: string
}

export interface BenchHypothesis {
  hypothesis: string
  verdict: string
  p: string
  holm_p: string
}

export interface BenchSection {
  id: string
  title: string
  status: string
  summary: string
  metrics: BenchMetric[]
  hypotheses: BenchHypothesis[]
  caveats: string[]
  sources: string[]
}

export interface BenchUnavailable {
  id: string
  reason: string
}

export interface BenchEvidence {
  status: string
  notice: string
  sections: BenchSection[]
  unavailable: BenchUnavailable[]
}

export interface BenchConfig {
  dataset_id: string
  bundle_id: string
  units: number[]
  alphas: number[]
  link_rates_bps: number[]
  unit_windows: number[]
  test_units?: number[]
  max_count: number
  period_ms: number
  selector: string
  notice: string
}

export interface BenchRunInput {
  unit: number
  alpha: number
  shape_bps: number
  count: number
}

export interface BenchRow {
  sequence: number
  rep: string
  flag?: string
  bytes?: number
  latency_ms?: number | null
  decision?: number | null
  late?: boolean
  safe?: string[]
  raw_decision?: number | null
}

export interface BenchRunSummary {
  dataset?: string
  bundle_id?: string
  unit_index?: number
  bytes_saved_n_delivered?: number
  alpha?: number
  link_bps?: number
  period_ms?: number
  selector?: string
  n_windows?: number
  delivered_windows?: number
  frames?: number
  total_wire_bytes?: number
  raw_wire_bytes_per_window?: number
  raw_wire_bytes_total?: number
  bytes_saved_pct?: number | null
  decision_count?: number
  disagreement_count?: number
  decision_agreement_pct?: number | null
  late_windows?: number
  representations?: Record<string, number>
  independent_evaluation?: boolean
  notice?: string
}

export interface BenchRunStatus {
  state: 'idle' | 'queued' | 'running' | 'completed' | 'failed'
  error?: string
  summary?: BenchRunSummary
  rows?: BenchRow[]
}
