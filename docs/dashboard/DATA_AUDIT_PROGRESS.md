# RepRoute Data Audit, Search Fixes & Readability — Progress

## Audit outcome

This pass reconciled displayed dashboard metadata with the current repository and experiment artifacts. It did not modify research algorithms or source experiment artifacts.

## Findings and changes

- Global search is API-backed and supports keyboard activation, grouped results, loading/error/empty states, and navigation. Query-string destinations now resolve into page state: dataset filters, representation details, experiment/run details, policy selection, hypothesis filtering, and artifact filtering.
- Dataset records distinguish configured, processed, and evaluated status. Dataset identity is grouped across configuration variants; PU 16k is a window-size variant of `pu-v1`, not an additional dataset. Processed NPZ availability is checked only inside the matching dataset workspace.
- Dataset metadata and counts are sourced from configuration, loader/split metadata, and registry files. In this checkout the API reports 9 configured dataset groups, 0 matching processed WindowSet NPZs, and 8 groups with evaluation registry entries. Class distributions and window counts remain unavailable without processed data.
- Registry counts are scoped explicitly: 164 root Paderborn rows + 191 transfer-workspace rows = 355 readable registry rows. The generated `docs/research/results.md` header reports a 164-row Paderborn snapshot. Registry params are empty in this snapshot; run policies therefore remain “Not recorded” instead of being inferred from aggregate policy results.
- Representation documentation and dashboard labels distinguish payload bytes from wire bytes and disagreement from classification accuracy. Current E1 profile artifacts have 9 rows for 13 registered representations, 15 folds, and no recorded generation timestamp; freshness remains unknown.
- Certification selectors use the E2 artifact and filter its recorded alpha/method values. Expected disagreement risk, safe-set worst-policy risk, conditional certified risk, and certified coverage are described separately. Conditional certified risk and coverage remain unavailable in the artifacts.
- Network results state their recorded measurement/simulation classification and environment. The dashboard avoids representing laptop/loopback or Docker measurements as Raspberry Pi measurements and does not present modelled energy as physical measurement.
- Typography, table density, contrast, and narrow viewport CSS were improved. Research routes retain the existing visual system.
- README stale metric badges and unsupported dataset/hypothesis summaries were replaced with artifact-backed information and current caveats. Metric definitions and source mappings are in `PHASE_2_METRICS.md`.

## Endpoints used or extended

The frontend uses `/api/overview`, `/api/datasets`, `/api/representations`, `/api/certification`, `/api/selection-cost`, `/api/network-runtime`, `/api/experiments`, `/api/experiments/compare`, `/api/runs/{run_id}`, `/api/hypotheses`, `/api/decisions`, `/api/artifacts`, `/api/artifacts/preview`, and `/api/search`. Backend changes enrich existing responses with provenance and status fields and add `/api/search`; the current indexed-artifact preview remains restricted to the backend's indexed safe formats.

## Interactive behavior

- Ctrl+K / ⌘K opens global search; results navigate to URL-backed dataset, representation, experiment, run, policy, hypothesis, or artifact context.
- Dataset, certification experiment/alpha/method, selection scenario/policy group/policy set, experiment search, run comparison, and artifact search selections are represented in route query parameters where applicable.
- Run comparisons are requested for selected run IDs and display backend compatibility status before exposing numeric comparisons.
- Reset controls clear route filters. Unavailable analyses stay explicit instead of rendering fabricated values.

## Data that remains unavailable

- Processed WindowSet counts and class distributions for this checkout (no matching configured NPZs were found).
- E1 profile metrics for 4 of 13 registered representations, and E1 generation time/freshness provenance.
- E2 safe-set membership identities, conditional certified risk, and certified coverage.
- Per-window decision traces and selected-representation distribution.
- Detailed per-window edge/cloud compute, queue/backlog, per-scenario cost breakdown, and physically measured energy where absent from the artifacts.
- Run-level policy values where registry params contain no policy and aggregate tables have no common run key.

## Validation performed

- Backend: `python -m pytest -c pytest.ini tests -q` — **20 passed**, one Starlette/httpx deprecation warning.
- Frontend: `npm test -- --reporter=dot` — **17 passed, 1 skipped**. The skipped test is the opt-in live integration test, run separately below.
- Frontend production build: `npm run build` — passed (TypeScript project build and Vite production build).
- Live API integration: `VITE_API_BASE_URL=http://127.0.0.1:8000/api`, `VITE_LIVE_API=1`, `npm run test:integration -- --reporter=dot` — **1 passed** against the already-running local FastAPI service.
- `git diff --check` — passed.
- Responsive layout was checked by stylesheet breakpoint assertions. A visual browser viewport review was not performed in this pass.

## Remaining work

- Phase 3 should add browser-based visual QA at desktop and tablet widths, including all nine routes and keyboard search navigation.
- Validate missing-data behavior against an isolated checkout without external `KAI_WORK` artifacts.
- Add richer artifact-level decision logs and scientifically reviewed certification membership/coverage outputs only when authoritative source artifacts are produced.
- Resolve the installed Starlette/httpx deprecation through dependency maintenance when compatible project pins are updated.
