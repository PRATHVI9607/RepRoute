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
