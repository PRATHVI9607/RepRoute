# ADR 0029 — Opt-in edge decision trace

Date: 2026-11-29. Status: accepted. Tooling only. It changes no policy, metric, threshold,
experiment or verdict.

## Context

The `frontend` branch (merged 2026-11-29) adds research dashboards and a window explorer. They
need a per-window record of what the real edge runtime saw and decided: the predictor scores,
the safe set, the chosen representation, the bytes, the latency and the cloud's reply. The
runtime already keeps these values in `Edge.records`, but only in memory and the msgpack
telemetry. There was no versioned schema for them.

## Decision

- **New contract `kai.contracts.decision_trace`.** `TraceProvenance` (run id, dataset, fold,
  repeat, seed, git sha, config hash, bundle id), `DecisionTraceRecord` (schema version 1, one
  per window, `extra="forbid"`) and `DecisionTraceWriter`.
- **Output format.** The writer appends JSONL: one manifest line, one line per window, and a
  footer with the window count and a `complete` flag. It opens with mode `"x"`, so it never
  overwrites a trace. A NaN in a window row is written as null (pydantic's JSON dump), and the
  raw JSON write refuses NaN.
- **Opt-in.** `kai edge --record-decision-trace --trace-run-id <id>` writes
  `decision-traces/<id>.jsonl` under the work directory. Without the flag the runtime behaves
  as before.
- **Runtime records.** The runtime adds `rtt_ms`, `load`, `deadline_ms`, `predictor_scores`
  (`None` when a cascade serves the window from its free set), `timestamp_utc`, `payload_bytes`
  and `live_wire_bytes` to each record. These are set outside the timed span (`decide_s` ends
  before them, `t_send` starts after), so `edge_ms`, bytes and pacing do not change.
- **Missing values stay null.** A value the runtime does not observe is written as null with
  its reason, never estimated. Examples: the per-candidate cost vector, which the selector does
  not expose, and the reference prediction.

## Consequences

- Trace rows are diagnostics, not results. No number in `docs/` may come from a trace. Results
  still come from generated reports and `summary.json`.
- The trace records the decisions; it is not a certificate. The certificate still covers
  `certified` decisions only, under the CRC/LTT assumptions.
- `kai.edge` now imports `kai.contracts.decision_trace`, which uses pydantic and the standard
  library only, so the `edge/contracts must stay light` import contract still holds.
- The telemetry msgpack grows by the new per-window fields.
- Tests: `tests/unit/test_decision_trace.py` (writer, schema, guards), and the existing
  loopback tests run with tracing off.
