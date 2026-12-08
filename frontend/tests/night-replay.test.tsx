import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { NightReplay, stepPath } from '../src/components/demo/NightReplay'
import type { NightData } from '../src/types/demo'
import generated from './fixtures/work/experiments/demo/night-sleepedf.json'

afterEach(cleanup)

const night: NightData = {
  dataset: 'Sleep-EDF', participant: 'participant A', fold: 's0_r0f0', n_windows: 4, period_s: 30,
  stages: ['W', 'N1', 'N2', 'N3', 'REM'], label: [0, 0, 2, 2], f_raw: [0, 1, 2, 2], causal: [0, 0, 2, 2], two_sided: [0, 0, 2, 3],
  k: { causal: 8, two_sided: 16 },
  night_macro_f1: { f_raw: 0.5, causal: 0.6, two_sided: 0.7 }, fold_macro_f1: { f_raw: 0.67, causal: 0.72, two_sided: 0.73 },
  bytes_policy: 'kai_cdc', wire_bytes: [29, 0, 0, 29], wire_bytes_total: 58, bytes_note: null, note: 'Exploratory.',
}

describe('NightReplay', () => {
  it('draws step paths and builds them from the values', () => {
    expect(stepPath([0, 2])).toBe('M0,0.5 L1,0.5 L1,2.5 L2,2.5')
    render(<NightReplay night={night} />)
    expect(screen.getByText(/participant A of Sleep-EDF/)).toBeInTheDocument()
    expect(screen.getByTestId('night-label')).toBeInTheDocument()
    expect(screen.getByTestId('night-two_sided')).toBeInTheDocument()
    expect(screen.getByTestId('night-causal')).toBeInTheDocument()
    expect(screen.getByText('70.0 %')).toBeInTheDocument()
  })
  it('shows the bytes strip with totals from the data', () => {
    render(<NightReplay night={night} />)
    expect(screen.getByTestId('night-bytes-total')).toHaveTextContent('58')
    expect(screen.getByTestId('night-bytes').querySelectorAll('rect')).toHaveLength(2)
  })
  it('omits the strip and says why when no trace exists', () => {
    render(<NightReplay night={{ ...night, wire_bytes: null, wire_bytes_total: null, bytes_policy: null, bytes_note: 'No stored decision trace for this night: bytes per window omitted.' }} />)
    expect(screen.queryByTestId('night-bytes')).toBeNull()
    expect(screen.getByTestId('night-bytes-missing')).toHaveTextContent(/No stored decision trace/)
  })
  it('renders the generated night file and keeps the participant anonymous', () => {
    const real = generated as unknown as NightData
    const { container } = render(<NightReplay night={real} />)
    expect(real.participant).toBe('participant A')
    expect(screen.getByTestId('night-bytes-total')).toHaveTextContent(String(real.wire_bytes_total))
    expect(container.textContent).not.toMatch(/SC4|SHHS/i)
  })
})
