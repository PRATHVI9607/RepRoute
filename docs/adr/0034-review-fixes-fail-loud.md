# ADR 0034 — Review fixes: fail-loud input checks and the `sent` mask

Date: 2026-12-03. Status: accepted. No pre-registered policy, threshold, verdict or published
number changes: each fix was re-verified against the stored summaries before it was applied.

## Context

A full read-only review of `src/kai`, `backend` and `scripts` raised about 40 findings. Each was
re-checked with a minimal reproduction or a traced caller. Most were wrong or unreachable with
the configured datasets. The rest are latent: an input no current config produces, or an error
that is raised but names nothing. None changes a number in `docs/` or the paper.

## Decision

1. **Contracts.** `kai.contracts.frame.pack` rejects a `ts_ns` outside `[0, 2**64)` with
   `FrameError`, like the other header fields, instead of a raw `struct.error`.
2. **Metric denominator.** In `kai.bench.evaluate.metrics`, `sent` means "a frame went on the
   link". A silent window (send-on-change, ADR 0033) decides but sends nothing, so it is no longer
   counted as sent. This changes `risk_sent`, `risk_certified`, `risk_certified_joint` and
   `rate_certified_on_time` only for `b14_delta` and `kai_cdc`, and only in their per-run rows.
   No report or paper number reads these keys for those policies. `risk_all` is unchanged (inv 1).
3. **Fail loud** (REVIEW.md inv 8). Bad input now raises a clear `ValueError` or `FrameError` where it
   enters:
   - a malformed cloud reply;
   - a non-finite or negative byte count in `LinkTrace.finish_time`;
   - a multi-unit stream given to `Edge.run_b14`, where neither the delta gate nor the cloud's
     held decision resets;
   - a split-manifest glob that does not match exactly one file;
   - a window shorter than 2 samples;
   - a lossless payload of the wrong length;
   - a log-mel grid larger than the window;
   - an unknown representation id;
   - a latent encoder window that is not a multiple of its downsampling factor;
   - a dataset loader that finds no windows;
   - a fold whose oracle cost is 0, where H1 would divide by zero.
4. **No silent policy loss.** The delta/CDC set-up in `delta_state` and the bundle no longer catch
   every exception. Only the expected missing-input errors are handled; any other error stops the
   run.
5. **Runtime.**
   - Both send paths await `writer.drain()` (backpressure on real networks).
   - Deferred windows reach the decision trace even when a run fails.
6. **Process.** These are executable checks for the shapes reviews keep finding:
   - Hypothesis property tests for the invariants;
   - ruff `BLE` (blind `except`);
   - project semgrep rules (`.semgrep.yml`);
   - a warnings-as-errors session;
   - nightly mutation testing (mutmut) over `certify`, `select`, `link` and `edge`.

## Consequences

The `warnings` session lets one warning through: the MLP predictor's `ConvergenceWarning` on toy
fixtures. Raising `max_iter` would change every stored predictor (`FIT_VERSION`).

E3Δ was not re-run: the only metric change (point 2) is in keys no published number uses, and
stored rows keep the old `sent` definition until the next run. A deliberate broad `except` now
needs `# noqa: BLE001` with its reason, and a deliberate semgrep exception needs `# nosemgrep`.
