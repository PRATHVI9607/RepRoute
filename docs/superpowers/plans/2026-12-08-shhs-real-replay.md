# SHHS Real Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Give teammates a safe single-device SHHS replay CLI using their existing processed data and calibrated bundle.

**Architecture:** Add a standalone wrapper around `WindowSet.load`, `load_bundle`, `HeadZoo`, `CloudServer` and `run_edge`, without changing the research core. Accept an explicit participant index and label the selection as unevaluated for independence unless a matching fold table is supplied and validated. Run cloud over an ephemeral localhost port, retain runtime outcomes, and write them only to a new output directory.

**Tech Stack:** Python 3.12, uv, numpy, asyncio, existing Kai edge/cloud runtime, pytest.

**Spec:** Approved in chat: read-only existing SHHS data and bundle; real selection, encoding and localhost cloud runtime; separate per-window and summary output; input checks; teammate instructions; synthetic tests; no guarantee claims.

## Global Constraints

- Do not modify core runtime or teammate datasets, bundles or registered outputs.
- Require `shhs-v1`, matching manifest dataset ID, window length and sample rate.
- No automatic recalibration, training, token handling or claim of SHHS validity.
- Use a new user-selected output directory; do not overwrite existing data.
- Do not include participant IDs, labels, raw EEG or absolute input paths in output.
- Mark results as functional replay, not independently validated, unless a validated test split is explicitly established.

## Review Focus

- Missing or altered bundle: fail before starting replay.
- Dataset/bundle mismatches: fail before writing outputs.
- No windows or invalid participant/count: fail clearly without output.
- Existing output directory and overlapping input/output paths: refuse without changes.
- Cloud or edge failure: close listener and report failure, not a successful summary.

### Task 1: Validated inputs and runtime wrapper

**Files:**
- Create: `scripts/shhs_replay.py`
- Test: `tests/e2e/test_shhs_replay.py`

**Interfaces:**
- Produce: `load_inputs(windows_path: Path, bundle_path: Path, participant_index: int, count: int) -> tuple[WindowSet, Bundle]`.
- Produce: `async def replay(ws: WindowSet, bundle: Bundle, period_ms: float) -> list[dict]`.

- [ ] Write tests using existing synthetic `ws`/`bundle_dir` fixtures for missing inputs, corrupt bundle, mismatched dataset ID, sample rate and length, nonpositive count, absent participant and real localhost replay; verify each against the actual expected failure, with no SHHS data.
- [ ] Run `uv run --locked --no-sync python -m pytest -o addopts='' tests/e2e/test_shhs_replay.py -q`; expect failure because the wrapper does not exist.
- [ ] Implement the input checks and actual edge/cloud replay using `s1_greedy_safe`, alpha `0.05`, bundle prices/energy/mission, and explicit period; enforce cleanup on errors.
- [ ] Run the same command; expect all tests to pass.

### Task 2: CLI, outputs and teammate instructions

**Files:**
- Modify: `scripts/shhs_replay.py`
- Create: `docs/shhs-prototype-testing.md`
- Test: `tests/e2e/test_shhs_replay.py`

**Interfaces:**
- Consume Task 1's `load_inputs` and `replay`.
- Produce CLI `python -m scripts.shhs_replay --windows PATH --bundle PATH --out NEW_DIR --participant-index N --count N --period-ms FLOAT`.
- Produce `windows.jsonl` with runtime outcome fields and a `summary.json` with count, timing, configuration, bundle ID and explicit unvalidated/uncertified deployment caveat; omit participant identifiers, raw data, labels and absolute input paths.

- [ ] Add failing CLI tests for successful synthetic real-runtime replay, missing input, invalid period, output collisions, input/output overlap, write failure and cloud failure; verify no existing files are changed and no success summary is written on failure.
- [ ] Implement the CLI, defensive output handling and minimised serialization; do not silently hide dropped or failed windows.
- [ ] Document installation with `uv sync --locked --extra lab --extra cpu`, expected processed WindowSet and bundle layout, command, accelerated replay vs recording time, limitations, and safe sharing of aggregate results after teammates check dataset terms.
- [ ] Run the targeted tests and `uv run --locked --no-sync ruff check scripts/shhs_replay.py tests/e2e/test_shhs_replay.py`; expect both to pass.
- [ ] Run the full suite and report its result, including the known golden policy-count failure if still present.
