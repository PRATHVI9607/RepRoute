# Replay Bench

`/bench` is an interactive, plain-language bench for trying the edge-cloud trade-off yourself. It has two clearly separate layers:

1. **Committed evidence (always available when the files exist).** The read-only research API serves recorded results from committed SHHS, Sleep-EDF, Raspberry Pi and load artifacts at `GET /api/bench/evidence`. Nothing is re-run or invented by that endpoint.
2. **Optional live local slice.** A separate, opt-in localhost service runs a short real replay of processed windows through the real edge–cloud runtime and returns bounded, sanitized output to the page. If the service is not running, the page says so neutrally and keeps the recorded evidence visible.

The page explains the practical link to industry, lower cost and improved efficiency in plain language, and keeps confirmatory, exploratory and unsupported results visibly distinct.

## Recorded evidence

| Section | Scope label | Artifacts read |
| --- | --- | --- |
| Sleep staging — SHHS | Confirmatory (pre-registered family) | `docs/research/results-shhs.md`, `transfer/shhs/experiments/e5/summary.json` |
| Sleep staging — one Sleep-EDF night | Exploratory | `experiments/demo/night-sleepedf.json`, `experiments/demo/summary.json` |
| Device, link and load — Raspberry Pi 4 | Exploratory | `experiments/pi/2026-12-10/soak-both-ps-off/soak.json`, `fault-report.md`, `tls-overhead.md`, `e7-both-ps-off/e7-pi.json`, `experiments/load/2026-12-10/load.json` |

Notable caveats that stay on the page:

- SHHS is confirmatory only for its pre-registered hypothesis family. `S-H2a` is a `+1 pp` non-inferiority check, not evidence that expected risk is ≤ α. `S-H6` uses a 50% margin and α = 0.02 was chosen after seeing other datasets, so passing it does not show expected risk ≤ α. `S-H3′` (cost on a 10× slower edge) was not supported.
- Sleep-EDF is a single held-out night. Its two-sided macro-F1 head and stored `kai_cdc` byte trace are separate recorded artifacts; the byte comparison is against `b14` sending one decision frame per window, not against full raw waveform uploads. It does not change the SHHS confirmatory verdicts.
- The Pi/device/load work is exploratory. The 0.71 h soak with Wi-Fi power saving off delivered 500/500 windows, while the longer 2.13 h soak with defaults saw Wi-Fi disconnects and deadline misses; this is not proof that drops are solved.
- The exploratory simulator-vs-Pi latency rule failed in all three runs while selection agreement was high.
- If a listed file is missing or malformed, its section is omitted and listed under "Not available in this workspace"; no values are fabricated.

### Offline / recorded-only mode

```bash
make demo
```

Open `http://localhost:5173/bench`. The backend on `:8000` serves `/api/bench/evidence`; the live slice panel does not auto-connect and does not need to be used.

## Optional live local slice

The live slice requires local, uncommitted inputs:

- a processed `WindowSet` `.npz` and
- a compatible calibration bundle containing `r0_raw` and `v0` alpha entries.

For this repository's Paderborn workspace, the local artifacts used during development are `data/processed/pu.npz` (`pu-v1`) and a Paderborn bundle under `artifacts/bundles/` (list them with `ls -t artifacts/bundles`; any bundle whose manifest says `pu-v1` works). They are local/gitignored and must not be committed. Any other compatible processed dataset/bundle can be configured through the service CLI.

### Start the service

Choose a secret locally and keep it out of shell history, chat and commits where possible. For example:

```bash
export REPROUTE_BENCH_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
mkdir -p /tmp/reproute-bench-out
make bench-service \
  BENCH_WINDOWS=data/processed/pu.npz \
  BENCH_BUNDLE=artifacts/bundles/<bundle-id> \
  BENCH_OUT=/tmp/reproute-bench-out \
  BENCH_ORIGIN=http://localhost:5173
```

Or run the module directly:

```bash
REPROUTE_BENCH_TOKEN=... uv run --locked --no-sync --with fastapi --with uvicorn \
  python -m scripts.bench_service \
  --dataset data/processed/pu.npz \
  --bundle artifacts/bundles/<bundle-id> \
  --output-root /tmp/reproute-bench-out \
  --origin http://localhost:5173 \
  --port 8766
```

The bench service defaults to port `8766` so it does not collide with the existing SHHS replay service on `8765`. If the frontend is served from another origin or the service is moved, set `VITE_BENCH_SERVICE_URL` for the frontend and pass the matching `--origin` to the service.

Then, on `/bench`:

1. Paste the token into **Service token** (kept in page memory only).
2. Press **Connect local service** to read the supported controls from `GET /config`.
3. Choose a test unit, risk budget α, link speed and window count (any number from 1 to the unit's window count, at most 2,000).
4. Press **Run real replay** and wait for the single active run to complete.

The service picks the output directory under its configured output root; the browser never sends filesystem paths. Controls are limited to values actually present in the dataset/bundle:

- **Test unit:** units present in the processed windows.
- **Risk budget α:** `v0` calibrations present in the bundle's `lambda.json` (for the Paderborn bundle above: `0.02`, `0.05`, `0.10`).
- **Link speed:** fixed allowlist `64`, `256` or `1000` kbit/s (`64000`, `256000`, `1000000` bit/s).
- **Windows:** 1 to the chosen unit's window count, capped at 2,000 (`MAX_COUNT`). Replay paces one window per 20 ms, so 1,000 windows take about 20 s.

The replay is fixed to selector `s1_greedy_safe`, variant `v0`, the bundle mission and an accelerated 20 ms period. Output includes per-window sequence, representation, flag, bytes, latency, decision, late flag, safe set and raw-head decision, plus a compact summary with raw-wire comparison and decision agreement.

### Interpreting the result

Each result is labelled as an accelerated functional replay of recorded windows, with `independent_evaluation: false`. It demonstrates the mechanism on a short real slice; it is not a certified deployment, not a timing guarantee and not a statistical replacement for the committed experiments. Results vary by unit, α, link speed, window count and run. Compare bytes sent with the raw full-window equivalent (saving is computed over delivered windows, `bytes_saved_n_delivered`), check delivered windows/late counts and decision agreement, and read the representations chosen in plain-language labels.

## Security and limitations

The service is an opt-in local tool, not production infrastructure:

- Listens on `127.0.0.1` only.
- Every `GET`/`POST` request requires loopback `Host` (`127.0.0.1`), the exact configured `Origin` and a matching `X-Replay-Token` header (constant-time byte comparison). CORS preflight `OPTIONS` requests are answered by the restricted CORS middleware for the exact configured origin before the token guard; they return no data.
- API docs, OpenAPI and redoc routes are disabled; CORS is restricted to the configured origin and GET/POST plus the token header.
- Only one replay may be active; concurrent run requests return `409`.
- The browser supplies only allowlisted controls within the configured ranges; paths are configured on the CLI.
- The worker runs as a subprocess with a timeout; the service whitelists summary/row fields, caps rows, and returns generic redacted failure messages without paths or tokens.
- Output directories must be new and must not overlap the dataset or bundle; the service checks overlap before creating the output root, and existing/overlapping output is refused.
- The token is sent in the `X-Replay-Token` header, never in a URL, and the page does not auto-connect or log the token.

The service has not had an independent security audit. Use a fresh local secret, keep the port on loopback, do not commit generated outputs or local artifacts, and stop the service when finished.

## Verification

```bash
uv run --locked --no-sync --with fastapi --with uvicorn pytest tests/test_bench_service.py -q -o addopts=''
(cd backend && PYTHONPATH=. uv run --locked --no-sync --with fastapi --with uvicorn --with pandas --with pyarrow --with pyyaml pytest tests/test_api.py -q -o addopts='')
(cd frontend && npm test && npm run build)
```

A manual local smoke run against the local Paderborn artifacts can be made with:

```bash
rm -rf /tmp/opencode/bench-smoke
uv run --locked --no-sync python -m scripts.bench_replay \
  --windows data/processed/pu.npz --bundle artifacts/bundles/<bundle-id> \
  --out /tmp/opencode/bench-smoke --unit-index 0 --alpha 0.02 \
  --shape-bps 256000 --count 20 --period-ms 20
```
