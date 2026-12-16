# SHHS Replay Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a real, local-only dashboard for the existing SHHS replay while preserving the terminal interface and read-only research API.

**Architecture:** A separate opt-in localhost replay service wraps `scripts.shhs_replay` in a single background worker; it confines resolved input/output paths to operator-configured roots and requires an operator-provided secret header on every request. A new React dashboard page talks to this service, not the existing read-only API, and renders real state and results without raw EEG or participant identifiers.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, asyncio, React, TypeScript, Vite, pytest, Vitest.

**Spec:** Approved in chat and mockup: spacious page in existing theme; local-only service, restricted roots, single run, input validation, status/results; CLI remains available.

## Global Constraints

- Never change existing research runtime, datasets, bundle files or read-only API behavior.
- Bind service only to `127.0.0.1` and require a nonempty secret configured outside URLs and logs.
- Require exact browser origin and secret header; reject untrusted origins, requests without the secret, and traversal or symlink escapes.
- Keep only one active run per service; reject concurrent launches; do not silently overwrite output.
- Do not expose raw windows, participant identifiers, input paths, tokens or exception traces through results.
- Mark outputs as functional replay, not independent validation or continuous guarantees.
- Report honest job states: queued, running, completed, failed; never fabricate progress.
- No real SHHS data in automated tests or version control.

## Review Focus

- DNS-rebinding, untrusted origin and missing or invalid secret: fail closed before accessing files.
- Absolute paths, `..` and symlink escapes: fail before reading or writing outside configured roots.
- Repeated/concurrent starts: one active job and no overwrite, including process startup failures.
- Runtime failures and missing records: report failure or actual outcome without pretending success.
- UI/API disconnection or stale state: show actionable error without exposing sensitive local details.

### Task 1: Restricted local replay service

**Files:** Create `scripts/replay_service.py`, `tests/test_replay_service.py`; modify `scripts/shhs_replay.py` only to extract reusable output serialization without changing CLI behavior if necessary.

**Interfaces:** `POST /runs` accepts relative windows, bundle and new output paths plus participant index, count and period; `GET /runs/current` returns a bounded status, sanitized errors and completed summary/rows. Require `X-Replay-Token` and exact allowed origin. Paths resolve under explicitly configured input and output roots. Run via an explicit localhost-only CLI with required roots, secret environment variable and origin.

- [ ] Write failing tests for valid submission with a stub worker, path/symlink escapes, forbidden host/origin/token, invalid values, output collisions, concurrent starts, worker failure and sensitive-field redaction.
- [ ] Run `uv run --locked --no-sync python -m pytest -o addopts='' tests/test_replay_service.py -q`; expect missing-module failure.
- [ ] Implement the service using fixed Python functions, never shell interpolation; create no output on rejected requests. Limit counts and result rows and close runtime resources on failure.
- [ ] Rerun the tests; expect all to pass.

### Task 2: Dashboard integration

**Files:** Create `frontend/src/pages/ShhsReplay.tsx`, `frontend/src/pages/ShhsReplay.css`, `frontend/src/services/replay.ts`, `frontend/tests/shhs-replay.test.tsx`; modify `frontend/src/main.tsx` and `frontend/src/layouts/AppShell.tsx`.

**Interfaces:** Use Task 1 endpoints. Token is entered per session and kept in memory only; inputs are relative to configured roots. Show validation, submission, queued/running/completed/failed, summary and window rows; show no fake progress. Show backend-unavailable state and an explicit functional-replay disclaimer.

- [ ] Write failing component/API tests for form validation, token handling, successful start/status/result, failure, no fabricated progress, and ensuring the terminal path remains unchanged.
- [ ] Implement the full-page UI in the existing theme and responsive shell.
- [ ] Run `npm test` and `npm run build` from `frontend`; expect success (live integration may be skipped unless explicitly enabled).

### Task 3: End-to-end checks and teammate documentation

**Files:** Modify `docs/shhs-prototype-testing.md`; add integration test(s) as needed.

- [ ] Test actual API-to-real-runtime replay with the repository synthetic bundle fixture, including output containment and cleanup; no real EEG.
- [ ] Document separate service setup, root restrictions, secret entry, origin, local-only use, starting/stopping the frontend, and teammate-safe result sharing; include terminal-only alternative.
- [ ] Run targeted service and replay tests, backend suite, frontend tests/build, and full project suite; report known policy-count failure and dependency audit findings if unresolved.
- [ ] Review the diff and security boundaries before any commit. Do not include data, secrets, `.superpowers/` scratch files or unrelated user changes.
