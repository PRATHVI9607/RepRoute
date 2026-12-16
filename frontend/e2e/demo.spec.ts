import { expect, test } from '@playwright/test'
import { pct, watchErrors } from './helpers'

const API = 'http://127.0.0.1:8765/api'

test('demo page shows KPI numbers that come from the API', async ({ page, request }) => {
  const errors = watchErrors(page)
  await page.goto('/demo')
  await expect(page.getByRole('heading', { name: 'Send less, keep the decision' })).toBeVisible()
  const delta = await (await request.get(`${API}/delta-results`)).json()
  const shhs = delta.datasets.find((d: { dataset: string }) => d.dataset === 'shhs').summary
  await expect(page.getByTestId('kpi-cost')).toContainText(pct(shhs['kai_cdc/cost_reduction_vs_b14']))
  await expect(page.getByTestId('kpi-cost')).toContainText(`${pct(shhs['kai_cdc/cost_reduction_vs_b14_ci_lo'])} to ${pct(shhs['kai_cdc/cost_reduction_vs_b14_ci_hi'])}`)
  await expect(page.getByTestId('kpi-frames')).toContainText(pct(shhs.per_alpha['0.05'].rate_silent))
  await expect(page.getByTestId('kpi-risk')).toContainText(pct(shhs.unit_risk['0.05'].mean)) // every test participant, not the DES block
  await expect(page.getByTestId('delta-table').getByRole('row')).toHaveCount(3) // header + har + shhs
  await expect(page.getByTestId('verdict-table')).toContainText('S-H3′')
  await expect(page.getByTestId('verdict-table').getByText('not supported')).toBeVisible()
  await expect(page.getByText('Exploratory').first()).toBeVisible()
  await page.screenshot({ path: 'e2e/screenshots/demo-desktop.png', fullPage: true })
  errors.expectClean()
})

test('play advances the replay and pause stops it', async ({ page }) => {
  await page.goto('/demo')
  const position = page.getByTestId('replay-position')
  await expect(position).toHaveAttribute('data-index', '0')
  await page.getByRole('button', { name: 'Play replay' }).click()
  await expect.poll(async () => Number(await position.getAttribute('data-index'))).toBeGreaterThan(5)
  await page.getByRole('button', { name: 'Pause replay' }).click()
  const frozen = await position.getAttribute('data-index')
  await page.waitForTimeout(400)
  await expect(position).toHaveAttribute('data-index', frozen!)
  await page.screenshot({ path: 'e2e/screenshots/demo-replay.png', fullPage: false })
})

test('switching policy changes the held-label line', async ({ page }) => {
  await page.goto('/demo')
  await page.getByLabel('Scrub through the night').fill('239')
  const held = page.getByTestId('held-line')
  const changes = async (label: RegExp) => {
    await page.getByRole('radio', { name: label }).check()
    return Number(await held.getAttribute('data-held-changes'))
  }
  const every = await changes(/b14: send every/)
  await expect(held).toHaveAttribute('data-policy', 'b14')
  const cdc = await changes(/kai_cdc/)
  await expect(held).toHaveAttribute('data-policy', 'kai_cdc')
  expect(cdc).toBeLessThan(every)
  await expect(page.getByTestId('sent-count')).toHaveText(/^\d+$/)
})
