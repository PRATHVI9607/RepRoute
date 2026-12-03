import type { DeltaSummary, DemoWindow } from '../types/demo'

export const STAGES = ['W', 'N1', 'N2', 'N3', 'REM'] as const
export const POLICIES = [
  { id: 'b14', label: 'b14: send every window' },
  { id: 'b14_delta', label: 'b14Δ: send on change' },
  { id: 'kai_cdc', label: 'kai_cdc: certified delta coding' },
] as const
export const stage = (value: number | null | undefined) => (value == null ? '—' : STAGES[value] ?? String(value))
export const pct = (value: number | null | undefined, digits = 1) => (typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(digits)} %` : '—')
export const num = (value: number | null | undefined, digits = 1) => (typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—')
export const clock = (seconds: number) => `${Math.floor(seconds / 3600)}h ${String(Math.floor((seconds % 3600) / 60)).padStart(2, '0')}m`

/** Number of held-label changes among the first `upTo` windows. */
export function heldChanges(windows: DemoWindow[], upTo: number): number {
  let count = 0
  for (let i = 1; i < Math.min(upTo, windows.length); i += 1) if (windows[i].held !== windows[i - 1].held) count += 1
  return count
}
export function cumulativeBytes(windows: DemoWindow[]): number[] {
  let total = 0
  return windows.map(w => (total += w.wire_bytes))
}
export function runningDisagreement(windows: DemoWindow[]): number[] {
  let miss = 0
  return windows.map((w, i) => { if (w.held !== w.f_raw) miss += 1; return miss / (i + 1) })
}

export interface Ci { value: number | null; lo: number | null; hi: number | null }
export function costCut(summary: DeltaSummary, policy: string): Ci {
  const get = (suffix: string) => { const v = summary[`${policy}/cost_reduction_vs_b14${suffix}`]; return typeof v === 'number' ? v : null }
  return { value: get('') ?? summary.reduction_vs_b14?.[policy] ?? null, lo: get('_ci_lo'), hi: get('_ci_hi') }
}
export const fmtCi = (ci: Ci) => (ci.lo != null && ci.hi != null ? `95 % CI ${pct(ci.lo)} to ${pct(ci.hi)}` : '95 % CI not available')
const alphaKey = (table: Record<string, unknown>, alpha: number) =>
  Object.keys(table).find(k => Math.abs(Number(k) - alpha) < 1e-9)
export function atAlpha(summary: DeltaSummary, alpha: number) {
  const table = summary.per_alpha ?? {}
  const key = alphaKey(table, alpha)
  return key ? table[key] : null
}
/** Whole-stream disagreement over every test participant (unit_risk); the DES-block value
 *  (per_alpha.risk_all, a few participants per fold) is only a fallback. */
export function riskAt(summary: DeltaSummary, alpha: number): { value: number | null; n: number | null; ci: Ci | null } {
  const table = (summary.unit_risk ?? {}) as Record<string, { n_units?: number; mean?: number | null; ci_lo?: number | null; ci_hi?: number | null }>
  const key = alphaKey(table, alpha)
  const u = key ? table[key] : null
  if (u && typeof u.mean === 'number') return { value: u.mean, n: u.n_units ?? null, ci: { value: u.mean, lo: u.ci_lo ?? null, hi: u.ci_hi ?? null } }
  return { value: atAlpha(summary, alpha)?.risk_all ?? null, n: null, ci: null }
}
