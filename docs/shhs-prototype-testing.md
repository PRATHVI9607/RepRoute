# SHHS single-device replay: teammate test

This is a research prototype for testing functionality, not a clinical tool or a validation
of deployment guarantees. It runs a single participant's processed windows through the existing
safe-set selector, representation encoder, edge runtime and cloud head over localhost.

## Dashboard option

The dashboard uses a separate, opt-in service; the existing research API remains read-only.
First create two **existing, non-overlapping** directories: an input root containing your processed
NPZ and bundle, and an output root for new run directories. The paths typed into the dashboard
are relative to those roots. Use directories writable only by trusted local users; the path checks
are not a sandbox against another local process changing symlinks during a run.

In fish, set a **new, long random replay-service secret** locally. This is not your NSRR token.
Never paste it in chat or reuse a dataset credential:

```fish
read --silent --prompt-str 'New replay service secret: ' REPROUTE_REPLAY_TOKEN
set -x REPROUTE_REPLAY_TOKEN $REPROUTE_REPLAY_TOKEN
uv run --locked --no-sync --with fastapi --with uvicorn \
  python -m scripts.replay_service \
  --input-root /path/to/input-root --output-root /path/to/output-root
```

In another terminal start the existing frontend from `frontend/` with `npm run dev`, then open
`http://localhost:5173/shhs-replay`. Enter the replay-service secret, relative paths, participant
index and run settings. The service accepts one run at a time. The default browser origin must be
exactly `http://localhost:5173`; do not expose the frontend or service to an untrusted network.
Use Ctrl+C to stop the service; in fish, `set -e REPROUTE_REPLAY_TOKEN` removes the variable.
If a run fails, the UI deliberately hides local exception details: use the terminal-only command
below to diagnose locally, taking care not to share private paths.

The service keeps its current status in memory and does not restore past runs after restart.
The UI does not display live per-window progress. Real SHHS replay remains unverified until a
teammate tests it with a matching dataset and bundle.

## Prerequisites

- Python 3.12 and `uv`; from the repository root run:

  ```bash
  uv sync --locked --extra lab --extra cpu
  ```

- A processed SHHS `WindowSet` NPZ (typically `transfer/shhs/data/processed/shhs.npz`) and a
  compatible **built bundle directory** containing `manifest.json`, menu, heads and calibration
  files. A trained fold alone is not a bundle. If needed, use the existing `kai bundle` workflow
  with the matching SHHS workspace and profiles; it writes artifacts, so choose the workspace
  deliberately and avoid overwriting research outputs.
- The bundle must describe `shhs-v1` with the same window length and sample rate as the NPZ.
  Bundle hashes and representation contracts are checked when loading; this does not establish
  that the chosen participant is independent of training or calibration.

## Run

From the repository root, substitute local paths and a **new** output directory:

```bash
uv run --locked --no-sync python -m scripts.shhs_replay \
  --windows /path/to/shhs.npz \
  --bundle /path/to/bundle-directory \
  --out /path/to/new-replay-output \
  --participant-index 0 --count 10 --period-ms 20
```

The participant index selects a participant in sorted ID order and is not written to outputs.
Choose a held-out participant using your own fold records if you intend to assess performance;
the tool does not check fold membership. The count is a maximum. `--period-ms 20` accelerates
replay; SHHS windows represent 30 seconds each, so these timings are not real-time EEG deployment
measurements. Runtime pacing, local CPU contention and localhost affect observed timing.

The output directory contains `windows.jsonl` (sequence, representation index, status, wire
bytes, and where available cloud decision and latency) and `summary.json` (counts, bundle ID and
settings). Outcomes marked dropped or deferred are not successful cloud decisions. A run is not
evidence of a calibrated risk bound for the participant or operating conditions.

Do not send tokens, raw EEG, local paths or individual-level logs to others. Check applicable
dataset and institutional rules before sharing even aggregated metrics: the summary includes a
bundle identifier. If sharing is permitted, communicate aggregate counts, error messages after
redacting sensitive paths, software versions and the steps to reproduce. Real SHHS validation
remains outstanding until a teammate runs and reviews it.
