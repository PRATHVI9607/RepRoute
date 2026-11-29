# 64 ms Window Analysis Module

## Implemented

- Added a dedicated `/windows` page and navigation entry.
- Added an API-backed dataset selector whose choice is stored in the URL query string.
- Added a URL-backed window-configuration selector for datasets that expose multiple window sizes (including the PU default and documented 16,384-sample study variant).
- Shows sampling rate, configured samples/window, derived duration, and raw int16 sample bytes when the dataset API supplies the required source metadata. The byte count excludes frame overhead.
- Shows configured dataset variants, reference model, processed WindowSet status/count, and the existing E1 representation profile data (payload, wire size, compression, encoding, disagreement, and macro F1) through `/api/representations?dataset=...`.
- Suppresses default-window profile comparisons when a different window variant is selected, including the PU 16,384-sample study configuration.
- Uses the shared chart explanation and responsive chart components.
- Displays an explicit unavailable state for a raw waveform when the selected processed signal is absent or not exposed by the API.

## Verified source details

- `src/kai/data/pu.py` defines a 64,000 Hz sample rate and a 4,096 sample default window, giving 64 ms and 8,192 bytes for int16 input.
- `src/kai/contracts/windows.py` requires `x` to be an `int16` two-dimensional array.
- Dataset API metadata derives rates and loader window defaults from source code; the page does not infer stats from dataset names.
- The current checkout contains split manifests but no `data/processed/*.npz` WindowSet arrays. Therefore no authentic waveform, selected-window label, or individual-window representation result can be previewed.
- The existing profile endpoint exposes aggregate experiment E1 profile rows; those measurements are not represented as measurements from the currently missing raw window.
- Configured datasets vary in modality, sampling rate, and window duration. The page keeps these selectable and labels the values as configured metadata rather than claiming every dataset has 64 ms windows.

## API sources

- `/api/overview` for configured dataset source metadata and availability.
- `/api/representations?dataset=<dataset-id>` for existing profile artifacts and profile provenance.

No backend endpoint or research computation was added. No experiment campaign was run.

## Validation and remaining work

- `npm run build` passed (TypeScript project build and Vite production build).
- `npm test -- --reporter=dot` passed: 23 tests passed, 1 skipped across 2 files.
- Live API check to `http://localhost:8000/api/health` timed out; backend endpoints could not be exercised in this environment.
- Python and pytest are unavailable (`python` is not recognized), so backend tests were not run.
- No browser screenshot or live chart rendering against backend data was captured.
- Phase 3 should add a bounded, safe raw-window preview endpoint only after processed WindowSet arrays are present and their access/provenance contract is defined. A decision trace should remain unavailable unless actual per-window decision logs exist.
