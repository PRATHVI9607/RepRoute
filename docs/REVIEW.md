# Review contract

Read this before reviewing any diff in `src/kai`. Review against these invariants, not style
(ruff and mypy already gate style and types in CI). Read-only: report, do not edit.

## Invariants

1. **Metric denominators.** Every rate names its denominator: all windows `n`, sent windows,
   or certified-and-sent windows. An empty denominator gives NaN, never 0.0 (a 0 reads as
   perfect). `risk_all` counts undelivered windows as non-disagreeing *on purpose*; the
   undelivered share is reported by `rate_{flag}`. A new metric with an unstated denominator is a
   finding.
2. **Sim/real parity.** A change to deferral, audits, `edge_ms`, or byte accounting in
   `kai.link.des` needs the matching change in `kai.edge.runtime`, or a comment saying why the
   path is simulator-only (example: `GreedySafe.defer_rep`, used only by `kai_s1_v0_lldefer`).
3. **Deployment parity.** The decisions that are certified are the decisions the cloud runs.
   ONNX exports keep their parity check (`export_w2v_onnx`, `test_onnx_parity.py`). Exception on
   record: w2v `raw_decision` runs torch on GPU; argmax flips are recorded, not gated
   (`tasks/pipeline.py`).
4. **Statistics.** Follow the "Statistics and claims" rules in `.claude/CLAUDE.md`. Any change in
   `certify/` or `analysis/stats.py` also goes to `theory-reviewer`.
5. **Boundaries.** `kai.contracts` and `kai.edge` import no torch/sklearn/pandas/scipy/lightgbm
   (`lint-imports` checks this).
6. **Determinism.** Randomness comes from an explicit `np.random.Generator`. Representations are
   deterministic. Training goes through `_deterministic()` (exception: `train_w2v`).
7. **Frame overhead.** Every frame costs `fr.OVERHEAD_BYTES` (28), in the simulator, the runtime,
   and the cost model.
8. **Fail loud.** Bad input raises a clear `ValueError` where it enters (splits, loaders, rep
   constructors). A guard that silently pads, clamps, or skips data is a finding.
9. **Units.** Names carry units (`_ms`, `_bytes`, `_bps`, `_J`). Timing uses `perf_counter_ns`,
   warm-up, median + MAD.

## Finding format

`path:line` · invariant number · how it biases a result or breaks a run (a concrete input) ·
the smallest fix. Mark each finding *verified* (you traced the caller or the input) or
*suspected*. Drop a finding if a guard upstream already handles it, and name that guard.

## Prompt

```
Review `git diff main...HEAD` against docs/REVIEW.md. For each violation give
path:line, invariant, why it biases results or breaks a run, minimal fix.
Read-only. Flag any new metric whose denominator is ambiguous.
```
