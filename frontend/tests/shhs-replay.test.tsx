import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { ShhsReplay } from '../src/pages/ShhsReplay'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

test('requires paths and a session token before starting', () => {
  render(<ShhsReplay />)
  expect(screen.getByRole('button', { name: /start replay/i })).toBeDisabled()
  expect(screen.getByText(/functional replay only/i)).toBeInTheDocument()
})

test('starts a real request with the token in a header and displays result', async () => {
  const fetchMock = vi.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ state: 'queued' }) })
    .mockResolvedValueOnce({ ok: true, json: async () => ({
      state: 'completed', summary: { n_windows: 1, delivered_windows: 1 },
      rows: [{ sequence: 0, flag: 'certified', bytes: 42, decision: 2 }],
    }) })
  vi.stubGlobal('fetch', fetchMock)
  render(<ShhsReplay />)
  fireEvent.change(screen.getByLabelText(/service token/i), { target: { value: 'test-secret' } })
  fireEvent.change(screen.getByLabelText(/processed windows/i), { target: { value: 'data.npz' } })
  fireEvent.change(screen.getByLabelText(/bundle directory/i), { target: { value: 'bundle' } })
  fireEvent.change(screen.getByLabelText(/output directory/i), { target: { value: 'run-1' } })
  fireEvent.click(screen.getByRole('button', { name: /start replay/i }))
  await waitFor(() => expect(screen.getByText(/^completed$/i)).toBeInTheDocument())
  expect(fetchMock.mock.calls[0][1].headers['X-Replay-Token']).toBe('test-secret')
  expect(fetchMock.mock.calls[0][0]).not.toContain('test-secret')
  expect(screen.getByText('42')).toBeInTheDocument()
})
