# RepRoute Final Visual Refinement Report

## Screenshot issues and root causes

The supplied attachment directory contained the text brief only; the three referenced screenshot image files were not present. The described problems were reproducible from the frontend source:

- Certification experiment names and unavailable states inherited the same broad `28px` direct-`strong` rule as numeric values. Labels were 12px, and metric cards used a common minimum height without reserving aligned label/value rows.
- The Network & System backend description was rendered as a direct `strong` child inside the metric grid, so a long descriptive string received KPI typography.
- Bar sizes were chosen independently across charts (including 7px, 10px, 18px, 20px and 30px settings), and chart axes used varied margins and `insideBottom` offsets as small as `-10`/`-12`. Several charts lacked visible axis titles, and the shared 320px plot did not leave dependable space for legends and bottom labels.

## Components changed

- `frontend/src/components/KpiCard.tsx` — added the reusable `MetricCard` variants: `number`, `text`, `status`, and `unavailable`.
- `frontend/src/components/chartConfig.ts` — centralized chart margins, tick styles, category spacing, series gaps, and density-aware bar sizing.
- `frontend/src/components/ChartFrame.tsx` — standardized the chart plot wrapper while preserving the data-backed explanation panel and empty/error/loading states.
- `frontend/src/components/CertificationView.tsx` — converted the four KPI cards to explicit variants; added complete axis titles, units, tooltip units, shared margins, and data-density-aware bar size.
- `frontend/src/components/NetworkView.tsx` — renders backend details as normal descriptive text and numeric observations/framing as values; standardized margins, ticks, labels, tooltip units, and legend space.
- `frontend/src/components/SelectionView.tsx` — standardizes grouped bar gaps and category spacing, calculates a shared thickness from category count, series count, and plot height, and expands chart height when policy categories require it.
- `frontend/src/components/DatasetView.tsx`, `frontend/src/components/RunComparison.tsx`, and `frontend/src/pages/Section.tsx` — applied shared bar sizing, chart margins, named axes, and unit-aware tooltips across dataset, experiment-comparison, and representation charts.
- `frontend/src/styles.css` — introduced shared typography tokens, equal-height/aligned metric rows, responsive single-column chart layout below 900px, and consistent chart/title/control/table typography.
- `frontend/tests/research-dashboards.test.tsx` — added coverage for certification variants, long backend metadata, grouped-bar sizing, and chart axis space.

## KPI typography and alignment

- Certification card labels use 14px. Numeric fold/calibration values use 28px; the experiment name uses normal 15px text; unavailable values use 15px muted text. The four cards use a shared two-row label/value structure and equal grid heights.
- The Network & System backend description uses the `text` variant at 15px with normal line height and natural wrapping. Observations and framing overhead use the 28px numerical variant. Cards stretch to equal row height.
- Overview numeric KPIs remain numerical cards; representation registry counts and framing overhead now use the same reusable variant component.

## Bar charts, axes, and explanations

- Grouped policy charts remain grouped for side-by-side comparison; series within a chart share one calculated `barSize`, `barGap`, and `barCategoryGap`. The baseline remains zero for nonnegative cost, bytes, risk, rate, latency, and count charts. Experiment comparison retains a domain spanning zero and the observed metric range.
- Chart margins are shared (`top: 12`, `right: 20`, `bottom: 48`, `left: 12`). The standard plot is 352px; policy charts grow with category count instead of compressing bars. Tick and legend type use shared 12px styling.
- Analytical charts have meaningful axis titles and units, legends where multiple series are present, and exact-unit tooltips. Existing measurements and series are preserved; no research values or calculations were changed.
- “Explain this graph” remains deterministic and uses the chart’s displayed rows, including ranges/counts, definitions, provenance context, and limitations. No AI call or fabricated interpretation was added.

## Visual and responsive verification

- Used the locally installed `.agents/skills/unslop` guidance, verified its `SKILL.md`, and retained its CC BY 4.0 attribution in the stylesheet.
- Reviewed live 1440px browser screenshots of Certification Analysis and Network & System against the requested visual descriptions. The certification image showed 14px labels, a normal-size experiment name, 28px numeric fold count, and muted unavailable values; the network image showed the long backend description as normal body text and an unclipped bandwidth title at the bottom of the chart.
- The CUA browser-control namespace became unavailable before the complete nine-route sweep at 1440/1280/1024/768/390px could be completed. Those full visual/responsive checks remain unverified in this pass. The supplied reference screenshots were unavailable for direct comparison.

## Testing

- `npm run build` — passed (TypeScript build and Vite production build; 2,058 modules transformed).
- `npm test -- --run --maxWorkers=1` — passed: 23 tests; 1 opt-in integration test skipped in the unit run.
- `VITE_API_BASE_URL=http://127.0.0.1:8001/api VITE_LIVE_API=1 npm run test:integration -- --maxWorkers=1` — passed: 1 live API integration test.
- Backend source and research artifacts were not changed, so backend tests were not rerun in this pass. The previously completed backend suite had 24 passing tests.
- `git diff --check` — passed.

## Remaining limitations

- Rerun the visual review across all nine routes at 1440, 1280, 1024, 768, and 390px when browser control is available.
- Attach the three referenced screenshots if direct visual comparison is still required.
- Confirm long-axis-label and multi-row-legend rendering on narrow screens in a browser screenshot session. Current axis margins and chart stacking are implemented, but that full visual check could not be completed here.
