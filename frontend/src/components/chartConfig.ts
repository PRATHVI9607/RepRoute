export const CHART_MARGIN = { top: 12, right: 20, bottom: 48, left: 12 } as const
export const CHART_TICK_STYLE = { fontSize: 12 } as const
export const BAR_GAP = 4
export const BAR_CATEGORY_GAP = '28%'

/** Calculates shared bar thickness from category density and series count. */
export function categoryBarSize(categoryCount: number, seriesCount = 1, plotHeight = 280) {
  const categories = Math.max(1, categoryCount)
  const series = Math.max(1, seriesCount)
  const slot = Math.max(1, plotHeight) / categories
  const categoryBand = slot * 0.72
  const interSeriesGaps = Math.max(0, series - 1) * BAR_GAP
  return Math.max(4, Math.min(20, Math.floor((categoryBand - interSeriesGaps) / series)))
}
