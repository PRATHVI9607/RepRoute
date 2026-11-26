import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'

export type MetricCardVariant = 'number' | 'text' | 'status' | 'unavailable'

export function MetricCard({ label, value, variant, unit, note }: {
  label: string
  value: ReactNode
  variant: MetricCardVariant
  unit?: string
  note?: string
}) {
  return <article className={`metric-card panel metric-card--${variant}`}>
    <b className="metric-card__label">{label}</b>
    <div className="metric-card__value">{value}{unit && <span className="metric-card__unit"> {unit}</span>}</div>
    {note && <small className="metric-card__note">{note}</small>}
  </article>
}

export function KpiCard({ label, value, note, icon: Icon }: { label: string; value: string; note: string; icon: LucideIcon }) {
  return <div className="metric panel">
    <div className="metric-top"><span>{label}</span><Icon size={17}/></div>
    <strong>{value}</strong>
    <small>{note}</small>
  </div>
}
