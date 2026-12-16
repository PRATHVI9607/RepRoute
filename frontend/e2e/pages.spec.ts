import { expect, test } from '@playwright/test'
import { watchErrors } from './helpers'

const pages = ['/', '/live', '/demo', '/bench', '/shhs-replay', '/certification', '/results', '/selection', '/network', '/experiments', '/datasets', '/windows', '/representations', '/decision', '/artifacts']

for (const path of pages) {
  test(`page ${path} renders without console errors`, async ({ page }) => {
    const errors = watchErrors(page)
    await page.goto(path)
    await expect(page.locator('h1').first()).toBeVisible()
    await expect(page.locator('main')).not.toContainText('Something went wrong')
    await page.waitForLoadState('networkidle')
    errors.expectClean()
  })
}

test('nav reaches every page from the sidebar', async ({ page }) => {
  await page.goto('/')
  const links = page.getByRole('navigation').getByRole('link')
  await expect(links.first()).toBeVisible()
  expect(await links.count()).toBe(pages.length)
  await links.nth(1).click()
  await expect(page).toHaveURL(/\/live$/)
  await page.goto('/overview')
  await expect(page).toHaveURL(/\/$/)
})
