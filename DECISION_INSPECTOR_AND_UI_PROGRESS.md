# Decision Inspector and UI Integration Progress

## Delivered

- Added opt-in, versioned JSONL decision traces for new edge runs. Trace manifests link records to nullable run, dataset, experiment, fold, repeat, seed, Git SHA, configuration hash, and bundle provenance. Files are created exclusively and closed with a completion marker; interrupted runs remain visibly incomplete.
- Added trace discovery, summary, paginated/searchable window listing, window detail, and stage-detail APIs. Historic runs without linked trace files return an explicit unavailable response. Trace capture only records observed runtime fields; unavailable values remain null with an explanation.
- Added a Decision Inspector route with experiment/run selection, trace search and window navigation, candidate and safe-set detail, observed selection/cost/network/cloud timeline, and provenance display. Historical experiments remain inspectable as trace-unavailable rather than receiving fabricated traces.
- Improved experiment comparison to resolve dataset identity from registry workspace metadata, inspect experiment sidecar split metadata, distinguish strict compatibility, caveated comparison, incompatibility, and insufficient provenance, and compare only metric keys shared by all selected runs. Added explicit policy, network-condition, representation, and dataset-transfer dimensions where corresponding metadata exists. Dataset transfer remains side-by-side without deltas.
- Added persisted system/light/dark theme selection, persisted desktop sidebar collapse, and a responsive mobile navigation drawer.
- Refined the architecture view to distinguish edge representation selection and encoding from cloud inference/diagnosis, with explicit Offline Lab Plane → Edge → Network → Cloud stages.
- Added coverage for trace APIs, historical unavailable states, comparison classifications, UI navigation, theme/sidebar persistence, and live frontend API contracts.

## Trace API

- `GET /api/decision-traces/runs`
- `GET /api/decision-traces/runs/{run_id}/summary`
- `GET /api/decision-traces/runs/{run_id}/windows?offset=&limit=&search=`
- `GET /api/decision-traces/runs/{run_id}/windows/{window_id}`
- `GET /api/decision-traces/runs/{run_id}/windows/{window_id}/stages/{stage}`

Trace records use schema `reproute.decision-trace.v1`. The trace writer is opt-in through the edge CLI. Files are stored under the configured work directory's `decision-traces` directory and are addressed by validated run ID through the API; arbitrary filesystem paths are not accepted.

## Comparison API

`GET /api/experiments/compare?run_ids=...&dimension=auto|policy|network_condition|representation|dataset_transfer`

The default comparison requires sufficient family and split provenance. A missing split sidecar yields `cannot_establish`, not a guessed compatibility result. Different datasets/tasks, split protocols, or experiment families are marked incompatible when known. Configuration differences within an otherwise shared protocol are caveated. Registry config hashes and experiment sidecar config hashes are retained as separate provenance fields.

## Data limitations retained in the UI/API

- Existing registry runs do not have versioned, run-linked per-window traces. Decision inspection is available only for newly recorded traces.
- The current trace source does not provide the edge selector's internal reason, a per-candidate cost vector, a reference prediction, or a validated probe-rate statistic. These are reported unavailable rather than reconstructed.
- Runtime trace timestamps indicate processing time, not sensor acquisition time.
- Some aggregate registry runs have empty parameter dictionaries and missing experiment sidecars. Policy or split compatibility cannot be established for those records.
- Comparison is not a statistical test and does not establish causal effects. Transfer comparisons are side-by-side only where shared aggregate metrics exist.
- The Decision Inspector was opened in Chrome at the current 675 px viewport. Navigation, filters, and the truthful `0 runs with traces · 355 historical runs without recorded traces` state rendered; a screenshot was captured in the task session. A systematic desktop/tablet/mobile viewport audit was not completed, and no screenshot file was added to the repository.

## Validation performed

- Backend: `python -m pytest -c pytest.ini tests -q` — **24 passed**. One upstream Starlette/httpx deprecation warning was emitted.
- Frontend unit tests: `npm test -- --run` — **18 passed, 1 skipped** (the skipped test is the opt-in live API test).
- Frontend production build: `npm run build` — passed, including `tsc -b` and Vite production bundling.
- Live API integration: started a fresh backend on port 8001 and ran `VITE_API_BASE_URL=http://127.0.0.1:8001/api VITE_LIVE_API=1 npm run test:integration` — **1 passed**. The real sample comparison correctly returned `cannot_establish` because one experiment lacked split provenance.
- `git diff --check` — passed.
- Browser spot check: Chrome on the Decision Inspector route at the current 675 px viewport; no browser console audit or multi-viewport sweep was performed.

## Phase 3 follow-up

- Capture decision traces from representative new edge runs and review trace completeness against real operator workflows.
- Add trace export/download only if an explicit safe backend contract is defined.
- Provide authoritative selector reason and per-candidate cost telemetry from runtime internals if that instrumentation is approved by the research implementation.
- Improve run-level metadata linkage for older registry entries, especially split, task, policy, and representation identity; do not infer missing values from experiment names.
- Perform browser-based visual checks at desktop, tablet, and mobile widths and retain screenshots.
- Review comparison dimensions and metric semantics with the research owner before using the dashboard for scientific conclusions.
