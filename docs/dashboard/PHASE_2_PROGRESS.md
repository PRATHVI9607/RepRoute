# RepRoute Phase 2 Progress

## Completed

- Audited the Phase 1 API, nine-route frontend, source schemas and available research artifacts before extending the UI.
- Expanded the read-only FastAPI dashboard responses for datasets, representation profiles, certification summaries, selection costs, network runtime, hypotheses, experiments, decisions and artifacts.
- Added representation profile mapping from the implementation registry and E1 profile CSV, including separate payload and wire-byte fields. Frame overhead is read from `kai.contracts.frame.OVERHEAD_BYTES`.
- Added safe JSON handling for non-standard NaN/Infinity constants, numeric CSV parsing, artifact index-limited preview, safe relative paths, transfer registry discovery and paginated experiment/artifact listing.
- Added dataset metadata from YAML, split-manifest fold/unit counts and processed WindowSet label summaries when NPZ data and NumPy are available.
- Added a structured hypothesis response that combines documented hypotheses, summary pass flags and the reported Holm table. The API does not infer support from metric movement alone.
- Added a compatibility-checked experiment comparison endpoint; comparison requires matching dataset and configuration hash.
- Implemented dashboard views within the existing nine routes: research overview (Phase 1), datasets, representation laboratory, certification, selection/cost, network/system, experiments and hypotheses, decision inspector unavailable state, and artifact browser/preview.
- Added shared URL-backed dataset/policy/scenario/experiment/search/preview selections, React Query caching, typed records, reusable chart frames and data tables.
- Added visualizations for payload, compression, disagreement/payload, encoding/payload, certification risk, policy payload/latency/deadline violation, and measured-versus-simulated runtime latency.
- Added explicit cautions for risk definitions, oracle status, cascade probing gate, energy estimates, runtime provenance, artifact validity and unavailable decision/safe-set data.
- Added [PHASE_2_METRICS.md](PHASE_2_METRICS.md) with metric definitions, units, sources and dashboard locations.

## API endpoints used or added

Used: `/api/health`, `/api/project`, `/api/overview`, `/api/datasets`, `/api/representations`, `/api/certification`, `/api/selection-cost`, `/api/network-runtime`, `/api/hypotheses`, `/api/experiments`, `/api/runs/{run_id}`, `/api/results/summary`, `/api/decisions`, `/api/artifacts`, `/api/artifacts/preview`, `/api/hypotheses/source`.

Added in Phase 2: `/api/experiments/catalog` and `/api/experiments/compare`.

## Data gaps and limitations

- No validated per-window decision projection was found. Decision Inspector displays the flow and an unavailable message; it does not fabricate a trace.
- Current data does not supply safe-set membership composition, selected-representation distributions, complete cost decomposition, queue/backlog traces, edge/cloud compute split, or physical energy measurement.
- Representation profile data is from the existing E1 CSV and may cover fewer IDs than the source registry menu. Missing rows remain unavailable.
- Dataset split counts describe units from manifests, not windows. Processed data summaries are conditional on the data files being present and readable.
- Artifact modification time is only filesystem metadata. Artifact presence is explicitly not considered a scientific validity verdict.
- Experiment comparison endpoint exists, but the current UI does not yet provide a multi-select comparison workflow.
- Some API outputs are aggregated summaries; users cannot drill into folds unless corresponding artifacts become available.

## Validation

- Frontend TypeScript and production bundle: final `npm run build` passed. Vite reports that the minified JS chunk exceeds 500 kB; code splitting is deferred to Phase 3.
- Python backend/API validation: not run. Python, `py`, and `uv` are unavailable in this environment, so no backend test pass or live API integration is claimed.
- Browser screenshots, responsive-browser inspection, endpoint runtime checks, and live data rendering are not verified. Backend was not startable in this environment.
- No experiment artifacts or research algorithms were changed.

## Phase 3 recommendations

1. Run backend tests and endpoint integration checks in an environment with Python and installed backend requirements.
2. Complete multi-run selection/comparison UX and test compatibility rejection against actual registry rows.
3. Render and inspect all nine routes at desktop and tablet widths against a running API.
4. Add validated, paginated decision-log and safe-set projections only if authoritative source artifacts exist.
5. Reconcile transfer-experiment provenance/configuration fields and publish a richer experiment comparison contract when those fields are populated consistently.
