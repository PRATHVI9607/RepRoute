# Evaluator Lab Bench Implementation Plan

**Goal:** Add an additive, plain-language evaluator bench (`/bench`) that combines committed real evidence with an optional, separate localhost replay of real Paderborn bearing windows.

**Architecture:** The existing read-only backend gets one new GET endpoint, `/api/bench/evidence`, that summarizes committed SHHS/Sleep-EDF/Pi/load artifacts with explicit status and provenance. A new opt-in localhost service (`scripts/bench_service.py`) uses a real runtime worker (`scripts/bench_replay.py`) and exposes only bounded controls (unit, α, link rate, window count). The frontend bench page renders recorded evidence even when the local service is not running, and renders live results only from the real service.

**Tech Stack:** Python 3.12, FastAPI, Pydantic, NumPy, existing `kai` runtime, React/TypeScript/Vite, Vitest, Playwright.

---

## Task 1 — Real local replay worker and guarded localhost service

**Files:**
- Create: `scripts/bench_replay.py`
- Create: `scripts/bench_service.py`
- Create: `tests/test_bench_service.py`

**Interfaces:**
- `scripts.bench_replay.load_inputs(windows_path, bundle_path, unit, count, alpha, shape_bps) -> tuple[WindowSet, Bundle]`
  - Validate count `1..30`, finite alpha supported by the bundle's `v0` lambda entries, `shape_bps` in `(64000.0, 256000.0, 1000000.0)`.
  - Load `WindowSet` and bundle with `load_bundle`; require `ws.dataset_id == manifest.dataset_id`, `ws.window_n == manifest.window_n`, matching sample rate (within `1e-8`), and a unit present in `ws.bearing_id`; select first `count` windows for that unit.
- `scripts.bench_replay.replay(ws, bundle, alpha, shape_bps, period_ms=20.0) -> tuple[list[dict], dict]`
  - Start `HeadZoo(bundle.path)` + `CloudServer` on `127.0.0.1` ephemeral port; run `run_edge` with `EdgeConfig(alpha=alpha, selector="s1_greedy_safe", mission=bundle.mission, period_ms=period_ms, shape_bps=shape_bps)`.
  - Build a compact summary: dataset, bundle_id, n_windows, delivered_windows, frames, total_wire_bytes, raw_wire_bytes_per_window (`2*window_n + OVERHEAD_BYTES`), raw_wire_bytes_total, bytes_saved_pct, decision_count, disagreement_count, decision_agreement_pct, late_windows, `representations` map of rep id → count, alpha, link_bps, period_ms, unit, selector, independent_evaluation=false, notice.
  - Rows contain only `sequence, rep` (rep id or `"deferred"`), `flag`, `bytes`, `latency_ms`, `decision`, `late`, `safe` (list of safe rep ids), `raw_decision`. Compare each delivered decision with `HeadZoo.head("r0_raw", ...)` for the same input window.
  - CLI supports `--windows --bundle --out --unit --alpha --shape-bps --count --period-ms`; refuses existing output or output overlapping input; writes `summary.json` and `windows.jsonl`.
- `scripts.bench_service.create_app(dataset, bundle, output_root, token, origin, worker=_worker)`
  - Validate existing dataset file, bundle dir, output root dir; ensure output root does not overlap inputs; require non-empty token/origin.
  - Guard every request: Host hostname `127.0.0.1`, exact `Origin`, `X-Replay-Token` equal to token via `hmac.compare_digest`; disable docs/openapi; CORS only configured origin with GET/POST and headers.
  - `GET /config` returns `dataset_id, bundle_id, units, alphas, link_rates_bps, counts (10/20/30), period_ms, selector, notice`.
  - `POST /runs` accepts `unit`, `alpha`, `shape_bps`, `count` bounded/validated against service config; generates a unique output directory under output_root; allows only one active run (409); returns 202.
  - Worker runs subprocess `scripts.bench_replay` with timeout (120 s) and safe argument list. Sanitize projection into state; generic redacted failure message; `GET /runs/current` returns idle/queued/running/completed/failed plus summary/rows.
  - CLI: `python -m scripts.bench_service --dataset --bundle --output-root --origin --port` default port 8766; token from `REPROUTE_BENCH_TOKEN`.

**Tests (`tests/test_bench_service.py`):**
- Service unit tests with fake worker: rejects missing token/wrong origin/wrong host/path/method; `/config` shape; validates invalid unit/alpha/link/count; single active run returns 409; completed response whitelists only allowed fields and redacts worker errors/paths/token; no docs routes.
- Real worker test using existing synthetic `ws`/`bundle_dir` fixtures or an opt-in real Paderborn run when artifacts exist; assert ≥1 row, summary wire math, no absolute paths/window ids in output, output overlap refusal, CLI writes labelled `independent_evaluation: false`.

---

## Task 2 — Read-only evidence endpoint for committed results

**Files:**
- Modify: `backend/app/main.py` (refactor confirmatory table helper; add `GET /api/bench/evidence`)
- Create fixture copies under `frontend/tests/fixtures/work/` for new committed evidence files:
  - `transfer/shhs/experiments/e5/summary.json`
  - `experiments/pi/2026-12-10/soak-both-ps-off/soak.json`
  - `experiments/pi/2026-12-10/fault-report.md`
  - `experiments/pi/2026-12-10/tls-overhead.md`
  - `experiments/pi/2026-12-10/e7-both-ps-off/e7-pi.json`
  - `experiments/load/2026-12-10/load.json`
- Modify: `backend/tests/test_api.py`

**Endpoint contract:**
`GET /api/bench/evidence` returns:
```json
{
  "status": "available | partial | unavailable",
  "notice": "Recorded evidence only; nothing is re-run by this endpoint.",
  "sections": [
    {
      "id": "shhs",
      "title": "Sleep staging — SHHS",
      "status": "confirmatory",
      "summary": "...",
      "metrics": [{"label": "...", "value": "...", "detail": "..."}],
      "hypotheses": [{"hypothesis": "...", "verdict": "...", "p": "...", "holm_p": "..."}],
      "caveats": [],
      "sources": ["docs/research/results-shhs.md", "transfer/shhs/experiments/e5/summary.json"]
    }
  ],
  "unavailable": [{"id": "...", "reason": "..."}]
}
```
Sections:
- `shhs` (confirmatory): reuse confirmatory parsing; include S-H2a/S-H5/S-H6 supported and S-H3′ not supported; E5 H5 reduction/CI (`31.3%`, CI `30.1–33.9%`); S-H6 detail from row; source paths.
- `sleepedf` (exploratory): one night macro-F1 raw vs two-sided, wire bytes `15,283` vs `54,027` (71.7% less), one-night caveat.
- `device` (exploratory): from Pi/load artifacts: soak 500/500 in 0.71 h, p50 17.0 ms, p95 23.5 ms, 2 late; faults 4/4 pass and resume range 19.1–51.0 s; TLS p50 ranges plain 74.1–80.0 vs TLS 74.7–79.3 ms; E7 max p50 gap 0.323 vs 0.10 threshold not met; load K=32 1593.2 windows/s, 100% delivered, 15.4% cloud CPU; caveats for Wi-Fi power-saving long-soak drops and exploratory status.
- Missing/corrupt files: omit section and add an `unavailable` entry with a safe reason; never fabricate values; return `unavailable` status if none.

**Tests:**
- `test_bench_evidence_exposes_committed_real_results(work)`: assert 3 sections, SHHS hypothesis verdicts/values, Sleep-EDF bytes, Pi soak/faults/load/E7 values, safe relative sources, notice labels.
- `test_bench_evidence_reports_missing_artifacts` with `tmp_path`: status `unavailable`, empty sections, listed reasons; partial case returns remaining section plus `partial`.

---

## Task 3 — Evaluator bench frontend (recorded evidence + optional live slice)

**Files:**
- Modify: `frontend/src/types/demo.ts` (or new `types/bench.ts`) with `BenchEvidence`, `BenchSection`, `BenchMetric`, `BenchEvidenceHypothesis`, `BenchConfig`, `BenchRunInput`, `BenchRunStatus`, `BenchRow`.
- Create: `frontend/src/services/bench.ts` — service URL `import.meta.env.VITE_BENCH_SERVICE_URL ?? 'http://127.0.0.1:8766'`; config/start/current send `X-Replay-Token` header (never token in URL), throw sanitized error messages.
- Modify: `frontend/src/services/api.ts` — add `benchEvidence: () => get<BenchEvidence>('/bench/evidence')`.
- Create: `frontend/src/pages/Bench.tsx`, `frontend/src/pages/Bench.css`.
- Create: `frontend/src/components/bench/LiveSlice.tsx` (optional live panel) and `frontend/src/components/bench/EvidenceCards.tsx` (recorded evidence display).
- Modify: `frontend/src/main.tsx` — lazy `Bench`, route `path="bench"` before fallback.
- Modify: `frontend/src/layouts/AppShell.tsx` — nav item `{ to: '/bench', label: 'Evaluator Bench', icon: Microscope }` (import lucide icon).
- Modify: `frontend/e2e/pages.spec.ts` — add `/bench` route to list.
- Create: `frontend/tests/bench.test.tsx`.

**UI behavior:**
- Header: plain-language title "Test the trade-off yourself", subtitle explains bench is for evaluators and promotes SDG 9 industry/efficiency/cost without overclaiming.
- Recorded evidence section always rendered from `/api/bench/evidence`: loading/error/unavailable states; each section card with status badge (Confirmatory/Exploratory), summary, metric tiles, SHHS hypotheses table, caveats list, sources in monospace. Show missing artifact reasons if partial/unavailable.
- Interpretation strip: "Why this matters for industry" with three plain-language cards (industry, efficiency, cost) linked to evidence labels.
- Optional local live slice panel:
  - Always visible notice "Accelerated localhost replay; functional slice only, not a certified deployment or statistical result."
  - Token password input (in memory only), "Connect" button; on connect fetch `/config` and show unit/α/link/window count controls populated from config, with plain labels (`Risk budget α`, `Link speed`, `Windows`, `Test unit`).
  - Run button calls start then polls current every 500 ms while queued/running. No token in URL/logs.
  - If service is unavailable: show neutral fallback message ("Local replay service is not connected. Recorded evidence remains available.") and docs hint, no fabricated live result, no page crash/console error. Do not auto-connect on load.
  - Results: bytes sent vs raw-sent bytes, percent less data, delivered count, decision agreement vs raw head, late windows, representation counts, and a table of window rows (chosen representation, bytes, latency, outcome, safe-set size). Text explains α/link/unit effect in plain language and caveats that outputs vary by slice and run.
- Responsive: CSS uses existing tokens, unique `.bench-*` classes, no horizontal overflow on mobile.

**Tests (`frontend/tests/bench.test.tsx`):**
- mocks `api.benchEvidence` and renders recorded sections/hypotheses/caveats (including S-H3′ not supported) and no page errors.
- fake service fetch test: connect reads config, start sends token in header only, polling shows completed summary/rows and renders derived numbers; asserts token absent from fetch URL.
- service failure test: connect error shows neutral fallback and evidence remains visible; no invented live numbers.
- EvidenceCards handles unavailable/partial section state.
- Run `npm test -- bench`, then full frontend tests, `npm run build`, targeted backend tests.

---

## Task 4 — Docs, Make target, and full verification

**Files:**
- Modify: `Makefile` — add optional `bench-service` target reading `REPROUTE_BENCH_TOKEN` from environment, creating `BENCH_OUT`, running `scripts.bench_service` on port 8766 with configured dataset/bundle/origin. Fail with clear message if token unset.
- Create: `docs/evaluator-bench.md` — evaluator-oriented walkthrough, offline vs optional live slice, exact commands, security/limitations (localhost, token, no independent security review, functional only, Paderborn local artifacts are not committed), data provenance, and caveats about SHHS confirmatory family vs exploratory Pi/load.
- Optionally add link in `README.md` only if it fits existing docs list; avoid unrelated edits.

**Verification:**
- `uv run --locked --no-sync pytest tests/test_bench_service.py -q -o addopts=''`
- `cd backend && uv run --locked --no-sync pytest tests/test_api.py -q -o addopts=''` (or repo env as existing used)
- `cd frontend && npm test -- bench` and full `npm test` + `npm run build`
- Manual real Paderborn service smoke run with local artifacts if present, via localhost curl/TestClient against `data/processed/pu.npz` + `artifacts/bundles/801b7bb6c1a9`, verifying short replay seconds and sanitized output.
- `git status` ensure no unintended lockfile/data/bundle changes.

---

## Guardrails
- Do not move/overwrite/commit datasets, bundles, or teammate outputs; `pu.npz`/bundle remain local and gitignored.
- Never print/store tokens; never put tokens in URLs; do not commit `.superpowers/` or `docs/superpowers/` plan/progress files.
- Keep backend GET-only and separate from opt-in service.
- Preserve existing SHHS confirmatory caveats: exploratory Pi/load work does not change any pre-registered verdict.
