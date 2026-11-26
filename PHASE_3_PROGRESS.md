# RepRoute Phase 3 Progress

## Scope completed

Phase 3 integrated the Phase 2 dashboards with the existing read-only API, made experiment comparison explicit about compatibility, exposed recorded fold-level safe-set outcomes, and added automated UI/API checks. Existing research artifacts and algorithms were not modified.

## Dashboard and integration work

- Added multi-run selection and comparison to Experiments & Results. The UI presents compatibility, provenance, available metric values, and deltas from the first selected run. Individual runs can be opened with `?run=`.
- Comparison is conservative: a required provenance field that is absent makes a pair incompatible. The current registry includes runs with no recorded dataset provenance and differing configuration hashes, so these are not silently combined.
- Certification now exposes the recorded per-fold safe-set size and risk fields from E2 `results.parquet`, with a scatter view and exact rows. This is safe-set size, not safe-set membership; the composition by representation remains unavailable.
- Routes are lazy-loaded and the chart and React vendor bundles are split. The completed production build has no chunk-size warning.
- README documents local setup, routes, API usage, data sources, and known interpretation limits. `PHASE_2_METRICS.md` maps the added certification fields to their source and meaning.

## Data and research integrity findings

- Live data is served by the existing API. No frontend production chart uses invented numerical data; the fixed values in UI tests are marked test fixtures.
- `/api/representations` reads the real E1 profile table. Payload bytes exclude framing; the frame implementation supplies the 28-byte overhead for wire estimates. Disagreement remains distinct from classification F1.
- `/api/certification?experiment=e2` contains 30 summary records and 450 fold-level safe-set result rows. The API returns recorded rows and does not derive membership identities.
- `/api/selection-cost?experiment=e3` returns 32 policy aggregate rows. Its `bytes` metric is mean wire bytes per window, including frame overhead.
- `/api/network-runtime?experiment=e7` returns three runtime rows and records 28-byte framing. Runtime values retain their source labels; modeled energy is not labeled as measured energy.
- `/api/hypotheses` preserves all eight negative outcomes and reported Holm-adjusted values. No hypothesis is marked supported on metric movement alone.
- Artifact inspection found no per-window decision trace in the checked experiment and transfer artifact trees. Decision Inspector therefore keeps the explicit unavailable state.
- Detailed safe-set membership composition, per-window selected-representation counts, queue/backlog traces, edge/cloud computation traces, compatible cross-run registry comparison for current provenance, and physical energy measurements are unavailable in current artifacts.
- Existing stored artifacts are not treated as scientifically valid merely because they exist. Artifact listing exposes file metadata and indexed provenance; it does not certify result validity.

## Endpoints exercised

Existing endpoints used; no new endpoint was necessary:

| Endpoint | Verification |
|---|---|
| `/api/health`, `/api/project`, `/api/overview` | Live HTTP 200 |
| `/api/datasets`, `/api/representations` | Live HTTP 200; profile data checked |
| `/api/certification?experiment=e2` | Live HTTP 200; safe-set rows checked against Parquet |
| `/api/selection-cost?experiment=e3` | Live HTTP 200; policy aggregates checked |
| `/api/network-runtime?experiment=e7` | Live HTTP 200; framing/source fields checked |
| `/api/hypotheses`, `/api/hypotheses/source` | Live HTTP 200; documented negative results checked |
| `/api/experiments?limit=2`, `/api/experiments/catalog?prefix=e3` | Live HTTP 200; registry and scenario catalog checked |
| `/api/results/summary?experiment=e2` | Live HTTP 200 |
| `/api/decisions?experiment=e3` | Live HTTP 200; unavailable state confirmed |
| `/api/artifacts?limit=2` | Live HTTP 200 |
| `/api/runs/{run_id}` | Live HTTP 200 for registry run |
| `/api/experiments/compare` | Backend tests cover compatible and incompatible pairs |

## Validation performed

- Backend: `backend/.venv/Scripts/python.exe -m pytest -c pytest.ini tests -q` — **14 passed**. One Starlette deprecation warning recommends `httpx2` for `TestClient`.
- Frontend: `npm test -- --reporter=dot` — **11 passed, 1 skipped**. The skipped test is the opt-in live API integration case when `VITE_LIVE_API` is not set.
- Frontend live API integration: `VITE_API_BASE_URL=http://127.0.0.1:8000/api`, `VITE_LIVE_API=1`, `npm run test:integration` — **1 passed** against the running FastAPI service.
- Frontend: `npm run build` — TypeScript project build and Vite production build passed. Largest output chunk is the chart vendor chunk at 419.34 kB.
- Live endpoint smoke checks returned HTTP 200 for the endpoint set above. CORS was verified for the Vite origin.
- `git diff --check` passed.
- Python 3.13.9 was available through the local Anaconda installation. Backend dependencies were installed in the ignored `backend/.venv`; initial package installation required network approval.

## Validation not performed and limitations

- Browser-driven visual inspection, screenshots, and desktop/tablet responsive checks were not completed. The available Computer Use helper stopped because it could not confidently determine the browser URL on Windows. Automated route rendering and chart rendering tests passed, but they do not replace visual review.
- Current registry provenance is insufficient to compare many runs scientifically; the UI reports incompatibility instead of pooling them.
- No individual decision traces or safe-set membership identities are present in the inspected artifacts.
- A full dependency advisory audit was not completed because registry access for the audit endpoint was unavailable. `npm install` reported dependency vulnerability counts; review and resolve these separately when the npm advisory service is reachable.

## Phase 3 files changed

The integration updates are in the existing `backend/` and `frontend/` projects. `README.md` and `PHASE_2_METRICS.md` describe usage and metric provenance. Backend and frontend test coverage is in `backend/tests/test_api.py` and `frontend/tests/`.

## Recommended Phase 4 work

1. Record dataset, workload, fold, seed, configuration hash, and source revision in every run registry row so scientifically compatible comparisons can be selected.
2. Emit a versioned per-window decision artifact containing candidate IDs, certification outcome, policy decision, payload/wire bytes, timing, and cloud outcome with clear measured/simulated labels.
3. Persist safe-set membership identifiers alongside fold-level safe-set results when the certification implementation can provide them.
4. Add queue and edge/cloud compute traces only when the experiment harness records them, and keep modeled estimates separate from measurements.
5. Perform browser-based desktop and narrow viewport visual review and capture representative dashboard screenshots.
6. Update the Starlette TestClient dependency path and run a dependency advisory audit when registry access is available.
