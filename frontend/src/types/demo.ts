export interface DemoWindow { window_id: number; t_s: number; label: number; f_raw: number; held: number | null; sent: boolean; wire_bytes: number; latency_ms: number | null; late: boolean }
export interface DemoPolicySummary { wire_bytes_total: number; frames: number; rate_silent: number; disagreement: number; macro_f1_vs_label: number | null; late_rate: number; bytes_vs_b14: number }
export interface DemoSummary { dataset: string; unit_index: number; alpha: number; rate_bps: number; period_ms: number; n_windows: number; generated_utc: string; git_sha: string; policies: Record<string, DemoPolicySummary> }
export interface DemoStream { policy: string; n_windows: number; windows: DemoWindow[] }
export interface PolicyMean { cost: number | null; bytes: number | null; risk_all: number | null; slo_violation: number | null; rate_silent: number | null }
export interface DeltaSummary {
  n_folds: number
  mean: Record<string, PolicyMean>
  reduction_vs_b14: Record<string, number | null>
  per_alpha?: Record<string, { rate_silent: number | null; risk_all: number | null; frames_saved_vs_b14_delta?: number | null }>
  /** whole-stream disagreement of every test participant per α (what the certificate bounds) */
  unit_risk?: Record<string, { n_units?: number; mean?: number | null; ci_lo?: number | null; ci_hi?: number | null } | Record<string, unknown>>
  [key: string]: unknown
}
export interface DeltaResults { status: string; note: string; datasets: Array<{ dataset: string; summary: DeltaSummary }> }
export interface Confirmatory { dataset: string; heading: string; source: string; rows: Array<{ hypothesis: string; threshold: string; p: string; holm_p: string; nb_p: string; verdict: string }> }

/** scripts/demo_night.py: one held-out Sleep-EDF night, participant id anonymised. */
export interface NightData {
  dataset: string
  participant: string
  fold: string
  n_windows: number
  period_s: number
  stages: string[]
  label: number[]
  f_raw: number[]
  causal: number[]
  two_sided: number[]
  k: { causal: number; two_sided: number }
  night_macro_f1: { f_raw: number; causal: number; two_sided: number }
  fold_macro_f1: { f_raw: number; causal: number; two_sided: number }
  bytes_policy: string | null
  wire_bytes: number[] | null
  wire_bytes_total: number | null
  bytes_note: string | null
  note: string
}

/** docs/research/context-head.json (scripts/context_report.py --json). */
export interface Spread { mean: number; min: number; max: number }
export interface Candidate extends Spread { name: string; kind: string; delta_mean: number; folds_up: number }
export type ContextDataset = { dataset: string; folds: number; f_raw: Spread; candidates: Candidate[]; best: Candidate | null }
export interface ContextResults {
  status: string
  note: string
  datasets: ContextDataset[]
  speech_w2v: { dataset: string; f_raw: number; macro_f1: number; delta: number; source: string[] } | null
}

/** /api/bandwidth-whatif: fold means of a stored E3 grid, one row per stored link speed. */
export interface WhatIfRow {
  bandwidth_bps: number
  kai: { cost: number; bytes: number; slo_violation: number; rate_certified: number; shares: Record<string, number>; top_rep: string }
  b14: { cost: number; bytes: number; slo_violation: number }
  cost_ratio: number | null
}
export interface WhatIf {
  dataset: string
  experiment: string
  alpha: number
  deadline_ms: number
  grid: { link: string; n_sensors: number; load: number }
  policies: { kai: string; baseline: string }
  options: { alphas: number[]; deadlines_ms: number[] }
  source: string
  n_folds: number
  bandwidths: WhatIfRow[]
}
