# SHHS prototype handoff

## Purpose and status

This branch adds a **single-device research prototype**, not a finished or production-ready tool.
It replays processed SHHS windows through Kai's existing edge selector, encoder and cloud head on
one machine. It has been exercised with a synthetic dataset and synthetic trained bundle, **not
yet with real SHHS artifacts**. Please validate with the artifacts already on your machine.

The replay is a functional check. It does not verify that a chosen participant was excluded from
training or calibration, establish clinical performance, or establish a deployment risk bound.
Select genuinely held-out participants using your own fold records before interpreting results.

## What is included

- `scripts/shhs_replay.py`: terminal entry point for a processed `WindowSet` NPZ and an existing
  bundle. It verifies bundle hashes and representation contracts, checks SHHS dataset ID, window
  length and sample rate, runs the real selector and localhost edge/cloud runtime, and writes
  per-window and summary files to a new output directory.
- `scripts/prepare_shhs_prototype.py`: isolated SHHS preparation entry point. It uses the existing
  loader and participant-disjoint split implementation, with prototype outputs separate from the
  original study workspace. An eight-night sample is only a plumbing smoke test, not sufficient
  evidence of a useful certificate.
- `scripts/synthetic_replay.py`: standalone mock-decision transport smoke test. It does **not**
  run the real selector or model.
- `scripts/replay_service.py`: opt-in loopback-only dashboard service with a secret header,
  configured input/output roots, one active run and sanitized status responses. The existing
  research API remains read-only. This service has **not had an independent security review**;
  its path checks are not a sandbox against untrusted local processes modifying symlinks.
- `frontend/src/pages/ShhsReplay.tsx`: dashboard page for configuring the run, status and
  per-window outcomes. It retains the existing terminal interface.
- `pyproject.toml` and `uv.lock`: select torchaudio wheels from the matching PyTorch CPU/GPU
  indexes. The CPU combination has been tested; the GPU combination has not.

See [SHHS prototype testing](shhs-prototype-testing.md) for setup, command-line and dashboard
instructions, artifact requirements and privacy notes. Use a separate replay-service secret:
**never use an NSRR token as the service secret**, include credentials in logs, or commit data.

## Teammate validation checklist

1. Use an authorized local SHHS processed NPZ and a **built bundle directory**, not only a
   trained fold. Check its `manifest.json` matches the dataset and desired fold.
2. Follow the terminal instructions first, keeping inputs read-only and output outside the
   registered study outputs. Check that every offered window has a sensible outcome, byte count
   and, where delivered, a cloud decision and latency. Do not treat deferred/dropped as delivered.
3. Start the optional local service and frontend as documented, then repeat using a different,
   new output directory. Confirm the UI values match the saved summary and per-window JSONL.
4. Use fold records to choose a held-out participant when evaluating anything beyond plumbing.
   The interface does not establish holdout membership.
5. Report software versions and sanitized aggregate results or errors **only if dataset and
   institutional rules permit**. Do not send raw EEG, participant IDs, tokens, absolute private
   paths or individual-level traces without explicit authorization.

## Verification and known issues

- Synthetic replay/service integration: targeted test run passed 21 tests. Frontend build passed;
  frontend tests passed 32 with one live-API test skipped. Existing backend API tests passed 34.
- Full Python suite: 509 passed, one pre-existing golden test failed because
  `tests/golden/test_mini_paper.py::test_e3_compares_every_policy_and_orders_them_sanely`
  expects 20 policies but the experiment produces 35. Verify the intended policy set and other
  assumptions before changing that assertion; do not silently update research expectations.
- `npm audit` reported five findings, including Vitest/Tinypool and React Router advisories.
  Suggested fixes include major upgrades and require a separate compatibility/security review.
- Real SHHS inputs, GPU dependency combination, live frontend-to-service operation on a teammate's
  machine, and security hardening have not been independently validated.
- `uv sync` with the lab/CPU extras may remove packages outside those groups from the selected
  environment. The existing backend has its own requirements/environment.

## Next steps

1. Have a teammate perform the real SHHS terminal and dashboard validation above.
2. Resolve the golden-test expectation and review frontend dependency advisories with appropriate
   regression testing. Independently review local-service authentication, origin and filesystem
   boundaries before broader use.
3. Improve diagnostics and input/holdout validation based on the teammate's results.
4. Extend the single-device prototype to independent concurrent device agents and monitoring only
   after the single-device path is validated. Monitoring does not imply a continuous guarantee;
   any recalibration or adaptation must be separately designed and validated.
