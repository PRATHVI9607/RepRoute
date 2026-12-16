import { expect, test } from '@playwright/test'
import { watchErrors } from './helpers'

test('live page has no horizontal overflow on a phone', async ({ page }) => {
  await page.goto('/live')
  await expect(page.locator('h1').first()).toBeVisible()
  await page.waitForLoadState('networkidle')
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1)
})

test('demo is usable on a phone viewport', async ({ page }) => {
  const errors = watchErrors(page)
  await page.goto('/demo')
  await expect(page.getByTestId('kpi-cost')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Play replay' })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  await page.getByRole('button', { name: 'Open navigation' }).click()
  await expect(page.getByRole('link', { name: 'Live Demo' })).toBeVisible()
  await page.screenshot({ path: 'e2e/screenshots/demo-mobile-nav.png' })
  await page.getByRole('button', { name: 'Close navigation' }).click({ position: { x: 380, y: 400 } }) // right of the sidebar
  await expect(page.getByTestId('kpi-cost')).toBeVisible()
  await page.screenshot({ path: 'e2e/screenshots/demo-mobile.png', fullPage: true })
  errors.expectClean()
})
