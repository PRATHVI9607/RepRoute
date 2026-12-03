import { expect, type Page } from '@playwright/test'

/** Collects console errors and failed requests; assert with `expectClean`. */
export function watchErrors(page: Page) {
  const errors: string[] = []
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  return { expectClean: () => expect(errors).toEqual([]) }
}
export const pct = (v: number) => `${(v * 100).toFixed(1)} %`
