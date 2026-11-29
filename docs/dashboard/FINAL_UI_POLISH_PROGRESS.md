# RepRoute Final UI Polish Progress

## Scope and audit

Completed the final presentation pass on the existing nine-route research application. The audit found that chart wrappers, axis conventions, typography, and table alignment differed between pages; graph context was not consistently exposed; and dark-theme styling and compact legacy text rules remained in the stylesheet. The existing research API and page structure were retained.

## Design direction and unslop

`unslop` was not present in the available skill catalog. Per the request, its upstream project guidance was installed locally at `.agents/skills/unslop` and read before editing. The visual direction follows its restrained, readable interface guidance. Attribution is recorded in the stylesheet; upstream material is CC BY 4.0.

- Product: RepRoute helps researchers assess representation-aware edge-to-cloud offloading.
- Character: exact, calm, instrument-like.
- World: lab measurement and network instrumentation.
- Moments: readable trade-off charts and a clear Edge → Network → Cloud pipeline.
- Signature: teal Edge signal, blue Network, violet Cloud.

## Changes made

- Standardized chart panels through `ChartFrame`, with a deterministic “Explain this graph” disclosure on data visualizations. It names the axes/series, describes the chart’s purpose and limits, reports row counts and numeric ranges from the same displayed API rows, and includes available context. It does not call an AI service or compute scientific metrics.
- Standardized bar widths, chart heights, axis titles/units, nonnegative baselines, and legends. Used horizontal bars for long policy and class labels. The run-comparison scale accommodates negative deltas. Grouped analysis charts into responsive grids.
- Kept payload bytes distinct from framed wire bytes, disagreement distinct from accuracy, risk metrics distinct, and measured network traces visually distinct from DES-simulated traces.
- Reworked the light-only design tokens, typography, spacing, panels, KPI grids, data tables, and hover/focus treatment in `styles.css`; added responsive breakpoints and reduced-motion handling.
- Removed the theme toggle/bootstrap while retaining route navigation, search, API health display, and the persistent collapsible sidebar.
- Aligned numeric table columns to the right with tabular numerals and scoped table headers.
- Added tests for graph explanations, real-row ranges, light-only styling, sidebar persistence, and responsive CSS rules.

## Files

- `.agents/skills/unslop/` — locally installed style guidance.
- `frontend/src/components/ChartFrame.tsx` — reusable chart frame and graph explanation.
- `frontend/src/components/DataTable.tsx` — consistent numeric alignment and table semantics.
- `frontend/src/components/DatasetView.tsx`, `CertificationView.tsx`, `SelectionView.tsx`, `NetworkView.tsx`, `RunComparison.tsx`, and `frontend/src/pages/Section.tsx` — chart-specific labeling, units, scales, and explanations.
- `frontend/src/layouts/AppShell.tsx`, `frontend/index.html`, `frontend/src/styles.css` — light-only theme, shared layout, and responsive styling.
- `frontend/tests/research-dashboards.test.tsx` — added coverage and updated chart-title assertion.

## API and data provenance

The existing frontend service remains the integration point: `/health`, `/overview`, `/artifacts`, `/project`, `/search`, and the existing section endpoints for datasets, representations, certification, selection/cost, network, experiments, hypotheses, and decision traces. No backend endpoint or research algorithm was changed for this polish pass. A live integration test against `http://127.0.0.1:8001/api` passed.

Displayed values remain derived from the backend responses. Missing measurements retain explicit unavailable states. The overview preserves registry provenance and warns that artifact presence or filesystem timestamps are not scientific validation. The network chart distinguishes measured p50/p95 from DES-simulated p50/p95 and retains the disclosure that this is not physical Raspberry Pi measurement. Modelled energy remains identified as modelled where shown.

## Browser and responsive verification

- All nine routes loaded against the live API at a 1440 px viewport with their expected page headings and without page-level horizontal overflow.
- The network dashboard was checked at 1440, 1280, 1024, 768, and 390 px; its document width stayed within the viewport at each size.
- The representation dashboard was checked at 390 px; all four chart panels fit the viewport and used a single chart column.
- The live pages contained 13 chart panels across datasets, representations, certification, selection, and network; all expose the graph explanation control.
- Browser automation could locate the explanation button, but native click dispatch and screenshot capture timed out in the in-app browser. The equivalent open-panel behavior and displayed-data ranges pass the frontend component test. Screenshot capture was therefore not available for this report.

## Validation

- `npm run build` — passed (TypeScript project build and Vite production build; 2,057 modules transformed).
- `npm test -- --run --maxWorkers=1` — passed: 19 tests; 1 opt-in live integration test skipped in this unit-test invocation.
- `VITE_API_BASE_URL=http://127.0.0.1:8001/api VITE_LIVE_API=1 npm run test:integration -- --maxWorkers=1` — passed: 1 live API integration test.
- `backend/.venv/Scripts/python.exe -m pytest -q` — passed: 24 tests; one existing Starlette/httpx deprecation warning.
- `git diff --check` — passed.

The first attempt ran the frontend build and tests simultaneously and exhausted the constrained Node process memory. Both passed when rerun serially with one Vitest worker.

## Remaining work

- Capture screenshots with a browser session that supports reliable screenshot capture and native input dispatch.
- Phase 3 can add broader end-to-end interaction automation (filters and comparison flows across all routes and viewport widths) and resolve the existing Starlette/httpx deprecation warning.
