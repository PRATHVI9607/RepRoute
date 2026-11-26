# Window Analysis Phase 2 Progress

## Scope and outcome

Expanded only the existing `/windows` page and its route-local stylesheet. The overview, other dashboards, navigation, shared API contracts, and backend behavior were not modified in this phase.

The page now presents a linked, in-page journey from signal acquisition through windowing, representation profiles, model evaluation, certification, edge selection, network framing, and cloud inference. The stage bar updates the `stage` query parameter and scrolls to the selected section. Dataset and window-configuration query parameters are preserved while navigating between stages.

## Features implemented

- Kept the existing dataset and window configuration selectors, metadata cards, and configuration compatibility guard for E1 profiles.
- Added explicit acquisition/segmentation and individual-window sections. Since no processed arrays are present, the waveform and window index control are unavailable and explain the exact missing source data; no signal is synthesized.
- Expanded representation comparison across all entries returned by the existing representation API, marking rows with no recorded profile. E1 profile table/chart are explicitly identified as aggregate data and never described as per-window encodings.
- Added aggregate E1 task metric comparison for macro F1 versus labels and disagreement versus the raw reference, with the two meanings separated.
- Added aggregate E2 certification summary by method and alpha, plus fold-level safe-set risk and size when returned. Expected disagreement risk and worst-policy safe-set risk are separately labeled; conditional certified risk and per-representation membership stay unavailable.
- Added source-based descriptions of static, greedy-safe, cascade, and MPC selection behavior. E3 policy metrics are displayed only as aggregate experiment results, with payload and wire bytes separated. Energy remains labeled modelled.
- Added URL-persistent filters for certification target α and fold-evidence method; the fold-level table is narrowed to the selected pair instead of rendering every alpha/method combination.
- Added E7 network runtime table with measured and DES-simulated latency columns, bandwidth and delivery rate. The environment classification is retained from the API. The 28-byte framing overhead is explained from source.
- Added a cloud journey explanation grounded in the frame, link, and cloud server implementation, without inventing a selected-window reply or physical edge event.
- Added a summary separating configured metadata, aggregate experiment data, implemented source behavior, and unavailable per-window evidence.
- Added responsive styles scoped to `WindowAnalysis.css`; shared styles and components were not changed.

## Source and artifact audit

Inspected source in `src/kai/data/`, `src/kai/contracts/`, `src/kai/reps/`, `src/kai/bench/`, `src/kai/certify/`, `src/kai/select/`, `src/kai/edge/`, `src/kai/link/`, and `src/kai/cloud/`; dataset configs; the existing frontend page/API types; backend routes/schemas; and E1, E2, E3, E7/E7d artifacts.

Verified details include:

- PU’s loader uses 64,000 Hz, int16 input and non-overlapping windows with hop equal to window length; the default 4,096 samples correspond to 64 ms. The PU 16,384-sample configuration is a distinct window-length study and is not paired with the default E1 profile.
- Other datasets use their own rates, modalities, and windowing. The view derives duration from selected API metadata instead of treating all datasets as 64 ms.
- The wire frame overhead is 28 bytes (24-byte header plus 4-byte CRC), per `src/kai/contracts/frame.py`.
- `data/processed/` contains no WindowSet NPZ files in this checkout. There are no individual-window traces exposed by the existing API.
- Aggregate evidence comes from E1 profile rows, E2 certification summary/fold results, E3 policy aggregate rows, and E7 runtime summary rows. These remain separate from the selected-window story.

## API endpoints reused

- `GET /api/overview` — dataset configuration metadata and processed-data availability.
- `GET /api/representations?dataset=...` — E1 aggregate profile values and provenance.
- `GET /api/certification?experiment=e2&dataset=...` — E2 expected-risk summaries and fold-level safe-set results where present.
- `GET /api/selection-cost?experiment=e3&dataset=...` — E3 aggregate policy outcomes.
- `GET /api/network-runtime?experiment=e7&dataset=...` — E7 runtime and simulation measurements.

No new endpoints or response schema changes were added.

## Files changed for this phase

- `frontend/src/pages/WindowAnalysis.tsx`
- `frontend/src/pages/WindowAnalysis.css`
- `WINDOW_ANALYSIS_PHASE_2_PROGRESS.md`

## Validation

- `npm run build`: passed after the page changes, including strict TypeScript compilation and Vite production build.
- `npm test -- --reporter=dot`: 23 passed, 1 skipped.
- Live frontend integration test passed with `VITE_LIVE_API=1` while the API was available.
- Live checks returned data for `/api/overview`, `/api/representations?dataset=pu-v1` (13 entries), `/api/certification?experiment=e2&dataset=pu-v1` (450 summary/fold rows before page filtering), `/api/selection-cost?experiment=e3&dataset=pu-v1` (32 policy rows), and `/api/network-runtime?experiment=e7&dataset=pu-v1` (3 network settings). Overview confirmed processed PU data is absent.
- Browser inspection showed the rendered PU aggregate tables/charts and certification section. Selecting PU 16k updated the URL to `window_samples=16384`, recomputed the displayed 256 ms / 32,768 byte metadata, and hid incompatible E1 profiles. Navigating to certification preserved that configuration and added `stage=certification`. Selecting HAR updated dataset and duration to the source-configured 256 samples / 50 Hz (5,120 ms), cleared the PU window variant, and preserved the stage selection.
- The browser viewport was approximately 579 CSS pixels wide; page structure and scrollable tables rendered at that width. Exact checks at 1440, 1280, 1024, 768, and 390 px were not performed. No screenshot is included in this progress file.
- The API stopped responding during the later browser check; its current browser status became offline. Python is unavailable, so backend tests were not run. The successful live API checks and integration test occurred before the service became unavailable.
- `git diff --check`: passed.

## Remaining work and data requirements

To activate individual window inspection, provide the configured processed WindowSet NPZ under `data/processed/` and add a narrow, validated API endpoint for bounded window indices and capped sample slices. It should report the actual dataset/window provenance, dtype, dimensions, window ID, label, and source sample bounds. Continuous source waveforms additionally require raw source data and a safe bounded read path.

Per-window representation results require actual encoded outputs or recomputation from those source windows with the registered codecs; per-window predictions, certificate eligibility, and selected representation require saved decision evidence or a validated runtime trace. A cloud outcome requires a linked frame/reply record. Aggregate artifacts cannot fill these gaps. No new experiment campaign was run.
