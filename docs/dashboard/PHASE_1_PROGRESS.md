# RepRoute Frontend Phase 1 Progress

## Repository findings

- The active repository is `RepRoute/` in the parent workspace. It contains the established `kai` research packages, Hydra configs, dataset configs, Parquet run registries, generated summaries/results and research documentation. No API server or frontend existed.
- The root registry is `experiments/registry.parquet`; transfer studies maintain registries under `transfer/<dataset>/experiments/registry.parquet`. The schema is written by `kai.bench.registry.record`: run ID, experiment, UTC timestamp, Git SHA/dirty state, lock/config hashes, seed, params and metrics. Params and metrics are JSON-encoded columns.
- Experiment directories contain a mixture of summaries, metadata, policy tables, Parquet results and figures. Presence or mtime alone does not establish validity. Research docs explicitly identify stale/invald reruns, exploratory work and failed hypotheses; preserve these source records.
- Dataset configurations point to processed windows that may be absent in a checkout. Availability therefore reports file presence, not dataset download rights or scientific validation.
- Energy in research results is modelled (not measured); synthetic trace quantities are not measured network traces; CRC bounds expected disagreement with the reference for certified decisions per offered window, not classification accuracy or a universal per-fold guarantee.
- No pre-existing backend/API was found. The UI/API is additive and does not alter `kai` algorithms or experimental outputs.

## Implemented

- `backend/app`: read-only FastAPI service, Pydantic response schemas, centralized repository/artifact access, configurable `REPROUTE_REPO_ROOT` and `KAI_WORK`, CORS, health endpoint and Swagger docs.
- `frontend/`: React + TypeScript + Vite, Tailwind foundation, React Router, TanStack Query, Lucide icons and responsive research workspace shell. Recharts is installed for Phase 2 chart work; Phase 1 includes no synthetic chart series. Shared KPI, table, chart-frame, loading/error/empty-state and error-boundary components are in place.
- Overview consumes the API for registry counts/latest run, configured dataset availability, freshness, provenance and artifact count. Research pipeline is architectural documentation, with edge/cloud roles distinguished.
- All nine requested navigation routes exist. Dataset, representation, experiment and artifact routes display backend data; detailed research analyses remain honest empty/foundation states.

## API contracts

| Endpoint | Source | Missing-data behavior |
|---|---|---|
| `GET /api/health` | Service | Service status |
| `GET /api/project` | Repository paths and root Parquet registry | Registry availability and reason |
| `GET /api/overview` | Registry, dataset YAML + processed-window files | Nullable counts and unavailable registry status |
| `GET /api/datasets` | `configs/dataset/*.yaml`, configured file presence, registry params | Missing windows reported unavailable |
| `GET /api/representations` | `kai.reps.registry.MENU_ORDER`, optional `artifacts/profiles/local.json` | Empty/unavailable profile; no metric guesses |
| `GET /api/experiments?dataset=&limit=` | `experiments/registry.parquet` | Explicit unavailable status |
| `GET /api/runs/{run_id}` | Parquet registry | 503 unreadable registry; 404 unknown run |
| `GET /api/results/summary?experiment=&dataset=` | `summary.json` under root/transfer experiment | Explicit unavailable status |
| `GET /api/certification?experiment=&dataset=` | Experiment summary artifact | Explicit unavailable status |
| `GET /api/selection-cost?experiment=&dataset=` | Summary and optional `by_policy.csv` | Summary/table availability separately exposed |
| `GET /api/network-runtime?experiment=&dataset=` | Runtime experiment summary | Explicit unavailable status |
| `GET /api/hypotheses` | `docs/research/hypotheses.md` | Explicit unavailable document status |
| `GET /api/artifacts` | Root registry, summaries and figures | Lists present files; explicitly warns presence is not validation |

## UI pages

- Research Overview with repository-backed status, dataset availability, latest registry run, artifact count and architecture pipeline.
- Datasets & Models, Representation Laboratory, Experiments & Results, Research Artifacts render API payloads.
- Certification Analysis, Selection & Cost, Network & System Evaluation and Decision Inspector have routed Phase 1 shells pending detailed Phase 2/3 data contracts and visualizations.

## Pending / known limits

- Frontend dependencies were installed and `npm run build` passed after the final shared-component additions (TypeScript check + Vite production build).
- Browser review passed on a fresh local page load: all nine navigation links rendered, the 390 px narrow layout kept the shell usable and scrolled the long lab pipeline within its panel, and an unavailable API/artifact produced an explicit error while retaining the architecture and route content. No fresh-load browser console errors were observed. The API was offline, so live data rendering and endpoint behavior remain unverified.
- Backend API tests and HTTP/browser integration checks remain unrun because this environment does not expose `python`, `py`, or `uv` on PATH. Run the backend tests once Python is available (`pip install -r requirements-dev.txt` from `backend/`).
- Validate dataset-to-registry mapping against actual Parquet rows; the experiment API can read transfer registries when addressed by transfer dataset slug. The overview totals and latest record describe the root registry only.
- Phase 2 should define metric-specific response schemas and context filters for certification, cost, network, hypotheses and run comparisons before adding charts. Keep fold/run/config compatibility explicit.

## Local development

Backend (Python 3.12):

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:REPROUTE_REPO_ROOT = (Resolve-Path ..).Path
uvicorn app.main:app --reload --port 8000
```

Frontend (Node.js):

```powershell
cd frontend
npm install
npm run dev
```

Backend tests (from the repository root, after installing the backend dev requirements):

```powershell
cd backend
pip install -r requirements-dev.txt
python -m pytest tests
```

Swagger UI: `http://localhost:8000/docs`; frontend: `http://localhost:5173`.
