import '@testing-library/jest-dom/vitest'
import { cloneElement, type ReactElement, type ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Kpis } from '../src/components/demo/Kpis'
import { Replay } from '../src/components/demo/Replay'
import { Reviewer } from '../src/components/demo/Reviewer'
import { atAlpha, costCut, cumulativeBytes, heldChanges, pct, riskAt, runningDisagreement } from '../src/lib/demo'
import type { DemoSummary, DemoWindow } from '../src/types/demo'
import shhs from './fixtures/work/transfer/shhs/experiments/e3_delta/summary.json'
import har from './fixtures/work/transfer/har/experiments/e3_delta/summary.json'
import summaryFixture from './fixtures/work/experiments/demo/summary.json'
import b14Raw from './fixtures/work/experiments/demo/b14.jsonl?raw'
import deltaRaw from './fixtures/work/experiments/demo/b14_delta.jsonl?raw'
import cdcRaw from './fixtures/work/experiments/demo/kai_cdc.jsonl?raw'

vi.mock('recharts', async importOriginal => {
  const actual = await importOriginal<typeof import('recharts')>()
  return { ...actual, ResponsiveContainer: ({ children }: { children: ReactNode }) => cloneElement(children as ReactElement, { width: 600, height: 200 }) }
})
afterEach(cleanup)

const parse = (raw: string) => raw.trim().split('\n').map(l => JSON.parse(l) as DemoWindow)
const streams = { b14: parse(b14Raw), b14_delta: parse(deltaRaw), kai_cdc: parse(cdcRaw) }
const summary = summaryFixture as unknown as DemoSummary
const delta = shhs as never

describe('demo helpers', () => {
  it('accumulates bytes and disagreement', () => {
    expect(cumulativeBytes(streams.b14)[239]).toBe(summary.policies.b14.wire_bytes_total)
    expect(runningDisagreement(streams.kai_cdc)[239]).toBeCloseTo(summary.policies.kai_cdc.disagreement, 3)
    expect(runningDisagreement(streams.b14)[239]).toBe(0)
  })
  it('kai_cdc holds fewer label changes than b14', () => {
    expect(heldChanges(streams.kai_cdc, 240)).toBeLessThan(heldChanges(streams.b14, 240))
  })
  it('reads CI and risk from the summary and tolerates missing values', () => {
    const c = costCut(delta, 'kai_cdc')
    expect(c.lo).toBeLessThan(c.value!)
    expect(c.hi).toBeGreaterThan(c.value!)
    // whole-stream mean over every test participant, not the DES-block value (0.0425)
    expect(riskAt(delta, 0.05).value).toBeCloseTo(0.03924, 4)
    expect(riskAt(delta, 0.05).n).toBe(997)
    expect(riskAt({ n_folds: 1, mean: {}, per_alpha: { '0.05': { rate_silent: 0.5, risk_all: 0.01 } } } as never, 0.05).value).toBe(0.01)
    expect(atAlpha(delta, 0.05)?.frames_saved_vs_b14_delta).toBeCloseTo(0.1715, 4)
    expect(costCut({ n_folds: 1, mean: {} } as never, 'kai_cdc').lo).toBeNull()
    expect(pct(null)).toBe('—')
  })
})

describe('KPI cards', () => {
  it('render API-derived numbers', () => {
    render(<Kpis shhs={delta} summary={summary} />)
    expect(screen.getByTestId('kpi-cost')).toHaveTextContent(pct(costCut(delta, 'kai_cdc').value))
    expect(screen.getByTestId('kpi-risk')).toHaveTextContent(pct(riskAt(delta, 0.05).value))
  })
})

describe('Replay', () => {
  it('scrubs, switches policy and shows the held-label change count', () => {
    render(<Replay summary={summary} streams={streams} />)
    fireEvent.change(screen.getByLabelText('Scrub through the night'), { target: { value: '239' } })
    expect(screen.getByTestId('replay-position')).toHaveAttribute('data-index', '239')
    const held = screen.getByTestId('held-line')
    const cdc = Number(held.getAttribute('data-held-changes'))
    fireEvent.click(screen.getByRole('radio', { name: /b14: send every/ }))
    expect(held).toHaveAttribute('data-policy', 'b14')
    expect(Number(held.getAttribute('data-held-changes'))).toBeGreaterThan(cdc)
  })
  it('play advances with fake timers', () => {
    vi.useFakeTimers()
    render(<Replay summary={summary} streams={streams} />)
    fireEvent.click(screen.getByRole('button', { name: 'Play replay' }))
    act(() => { vi.advanceTimersByTime(500) })
    expect(Number(screen.getByTestId('replay-position').getAttribute('data-index'))).toBeGreaterThan(5)
    vi.useRealTimers()
  })
})

describe('Reviewer panel', () => {
  it('lists datasets, marks E3Δ exploratory and quotes verdicts as written', () => {
    render(<Reviewer alpha={0.05} results={{ status: 'exploratory', note: 'n', datasets: [{ dataset: 'shhs', summary: delta }, { dataset: 'har', summary: har as never }] }}
      confirmatory={{ dataset: 'shhs', heading: 'Confirmatory family — SHHS (confirmatory)', source: 'docs/x.md', rows: [{ hypothesis: 'S-H3′', threshold: 'not met', p: '1', holm_p: '1', nb_p: '1', verdict: 'not supported' }] }} />)
    expect(screen.getByText('Exploratory')).toBeInTheDocument()
    expect(screen.getByText('not supported')).toBeInTheDocument()
    expect(screen.getByText('har')).toBeInTheDocument()
  })
})
