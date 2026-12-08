import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { BeforeAfter } from '../src/components/demo/BeforeAfter'
import type { ContextResults } from '../src/types/demo'
import fixture from './fixtures/work/docs/research/context-head.json'

afterEach(cleanup)
const data = fixture as unknown as ContextResults

describe('BeforeAfter', () => {
  it('lists every dataset with f_raw, the best method and the sign of the change', () => {
    render(<BeforeAfter data={data} />)
    const sleep = data.datasets.find(d => d.dataset === 'sleepedf')!
    const row = screen.getAllByText('sleepedf')[0].closest('tr')!
    expect(row).toHaveTextContent(sleep.f_raw.mean.toFixed(3))
    expect(row).toHaveTextContent(sleep.best!.name)
    expect(row).toHaveTextContent('gain')
    expect(screen.getAllByText('exploratory').length).toBeGreaterThan(0)
  })
  it('shows losses and the speech w2v row', () => {
    render(<BeforeAfter data={data} />)
    expect(screen.getAllByText(/loss/).length).toBeGreaterThan(0)
    expect(screen.getByTestId('speech-w2v')).toHaveTextContent(`w2v f_raw ${data.speech_w2v!.macro_f1.toFixed(3)}`)
  })
  it('includes the ECGFounder rows', () => {
    render(<BeforeAfter data={data} />)
    expect(screen.getAllByText(/ECGFounder.*pretrained encoder/).length).toBeGreaterThan(0)
  })
})
