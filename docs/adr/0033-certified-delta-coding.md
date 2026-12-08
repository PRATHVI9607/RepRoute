# ADR 0033 — Send-on-change (b14Δ) and certified delta coding (CDC) (exploratory)

Date: 2026-12-02. Status: accepted (2026-12-05, after theory review). **Exploratory**: decided after the SHHS confirmatory results
were seen, in particular that b14 (f_raw on the edge, one decision byte per window) is the cheapest
policy and already pays the one-frame-per-window minimum on every non-outage link. No
pre-registered policy, threshold or verdict changes. Research notes:
`reports/Kai breakthrough method search.md` (local, not committed); prior art:
`docs/research/novelty-log.md`, entry of 2026-12-02.

## Context

Every policy in the E3 zoo sends at least one frame (28 bytes of framing plus payload) per window.
b14 sends one byte of payload, so on links without outages its cost is the framing floor. The only
way below that floor is to send fewer frames. f_raw's decision is persistent in time on most
datasets (sleep stages, machine states): within a unit, consecutive windows often get the same
decision. A receiver that keeps the last decision it was sent needs a frame only when the decision
changes.

## Decision

Two exploratory policies, both with f_raw on the edge (b14's cost model) and a receiver that holds
the last decision it received.

1. `b14_delta`: send f_raw's decision when it differs from the held one, and as a heartbeat when
   needed so that a frame goes out at least every H = 20 windows (fixed before any run; at most
   19 silent windows in a row); the heartbeat carries f_raw's current decision. Frames carry a sequence number and the receiver ignores older ones (the
   simulated link is an in-order FIFO, so this never triggers there). The held decision then equals
   f_raw's on every window whose frames were delivered: disagreement with f_raw is 0 by
   construction, so no certificate is needed. This is a stronger baseline, not a Kai contribution: send-on-change is
   prior art (send-on-delta, change-triggered sampling, difference detectors).
2. `kai_cdc` (certified delta coding): also suppress a change when p_t ≤ τ, where p_t =
   P(the new decision d_t persists to window t + 1 | held decision, causal features), i.e. when the
   new decision is predicted to be a one-window flicker; the heartbeat still sends f_raw's current
   decision. p_t is a logistic model fitted on `ptrain` only, on causal features (held decision × new decision, run
   length and recent count of the new decision). τ is calibrated per α on `calib` units:
   - Unit loss: replay the unit's whole stream (every window of the unit in the protocol, in
     window order, first window always sent) with threshold τ; L_u(τ) = share of the unit's
     windows whose held decision differs from f_raw's. The loss depends on the path (earlier
     suppressions change the held decision), so it need not be monotone in τ.
   - Monotonise per unit on a finite grid τ_0 < τ_1 < … fixed before calibration (τ_0 = −1, below
     every score, suppresses nothing, L_u(τ_0) = 0):
     L̃_u(τ_j) = max_{i ≤ j} L_u(τ_i). L̃_u is non-decreasing, bounded by B = 1 and L̃_u ≥ L_u.
   - τ̂ = the largest τ_j with (n · mean_u L̃_u(τ_j) + 1)/(n + 1) ≤ α over the n calibration units;
     if no τ_j qualifies (n < 1/α − 1), τ̂ = τ_0 (= `b14_delta`, loss 0).
   - Claim (CRC, Angelopoulos et al., ICLR 2024 (arXiv 2022), Thm 1, applied to the monotonised
     unit losses): if units are exchangeable and the score model and grid are fixed before
     calibration, from `ptrain` only, then for a new unit E[L_{n+1}(τ̂)] ≤ E[L̃_{n+1}(τ̂)] ≤ α.
     Monotonising is a fixed per-unit map, so the n + 1 monotonised losses stay exchangeable. It
     bounds the expected share of a new unit's windows whose held decision differs from f_raw's
     (expected, not high-probability; one sample per unit, as ADR 0020), under the sampling protocol used in calibration (on SHHS: 300 sorted epochs
     per night), with every frame delivered. Lost or late frames are SLO events, reported
     separately. Not per fold, not per unit; agreement with f_raw, not label accuracy.

E3 evaluation (`e3_delta`, a separate experiment; the pre-registered E3 zoo is unchanged): b14,
`b14_delta` and `kai_cdc` all run on the same contiguous blocks of test windows in stream order
(the evenly spread E3 sample would usually miss the frame that set a silent window's held
decision). The silent mask and held decision come from the whole-stream replay; the first window
of a block always sends. A silent window sends no frame and pays no framing or I/O, but still pays
f_raw's edge compute; p_t (one dot product over ≈ 27 features) is not charged, which is below the
profiler's resolution. A silent window counts as on time once the frame it relies on has landed;
on the measured 4G traces most of the cost difference is this lateness term, so the bytes
reduction and the lateness share of cost are reported next to the cost reduction. Disagreement in
the DES block (about 4 test units per fold) is descriptive; the whole-stream disagreement of every
test unit, with a unit-resampling interval, and τ̂ with the monotonisation gap per fold are in the
summary. The kill criterion for `kai_cdc` is read at α = 0.05. On the in-order link the receiver's held decision is right at window
i iff the frame of the last sending window j before i has landed, so i's latency is
max(0, completion of j − arrival of i), and i is not delivered if j never is. Silent windows'
deadline misses are reported separately from sent windows' and not pooled with b14's.
`kai_cdc`'s disagreement is held ≠ f_raw. The monotonisation gap mean(L̃ − L) at τ̂ on calib is
reported.

## Consequences

- Cost falls roughly in proportion to the share of windows that send; datasets with one window per
  unit (PTB-XL) or independent clips (Speech) gain nothing or gain only from stream order.
- `kai_cdc` trades agreement for frames; its smoothing can lower label macro-F1. Label macro-F1
  under CDC is not reported.
- The monotonisation step is the one new piece of theory. Theory review (2026-12-05): valid. Each
  monotonised per-unit loss is a fixed non-decreasing map of that unit's own stream in [0, 1], 0 at
  τ = −1, so the CRC oracle argument gives E[L̃(τ̂)] ≤ α and L ≤ L̃ pointwise. It is conservative,
  never anti-conservative; the cost is the reported monotonisation gap. A raw loss that falls
  along the grid exists (test `test_monotonisation_matters`).
- Kill criteria, stated before the full runs: `b14_delta` below 20 % cost reduction against b14 on
  the SHHS grid, or `kai_cdc` below 10 % fewer frames than `b14_delta` at α = 0.05.

## Addendum (runtime), 2026-12-02

b14, `b14_delta` and `kai_cdc` also run in the real edge/cloud runtime (exploratory, no number here
is a verdict). `contracts/` is unchanged.

- **Edge.** `EdgeConfig(selector="b14", delta="off" | "exact" | "cdc", heartbeat_windows=20,
  tau=None)`. `delta != "off"` requires `selector="b14"`. The edge runs `f_raw.onnx`
  (onnxruntime) on every window and `kai.edge.delta.DeltaGate` decides, online and in numpy, what
  `kai.certify.delta.replay` decides offline (a test compares them): the first window is sent;
  later a window is sent on a change, on a cdc change only if the persistence score > τ, or after
  `heartbeat_windows` silent windows (the heartbeat carries f_raw's current decision). `tau=None`
  takes τ̂ for `alpha` from the bundle. A frame has rep_code 254 (`DECISION_CODE`), a zero contract
  hash and one payload byte; its `window_id` is the sequence number. Records add `f_raw`, `sent`,
  `held` (what the cloud holds after the window, from its reply) and `eff_latency_ms` (a silent
  window: completion of the last sending window's frame minus its own arrival, at least 0; `None`
  if that frame never arrived; `late` = `None` or above the deadline). No decision trace for b14.
- **Cloud.** It holds the last decision and sequence number per connection (`Hold`) and answers a
  frame older than the held sequence number `STALE` without changing the hold. It runs no head and
  trusts the edge's f_raw (the edge/cloud agreement assumption of ADR 0031).
- **Bundle.** `delta.json` (in the manifest, hence hashed): logistic weights W [k·k + 2], b, k, H,
  and τ̂ per α. `certify.delta.persistence_weights` fits the same model as `persistence_table` on
  `ptrain` and `table_from_weights` turns weights into the score table; τ̂ is `cdc_calibrate` on
  `calib` with `CDC_GRID`. Bundles built before this addendum have no `delta.json` and cannot run
  `cdc`. The existing functions of `certify/delta.py`, `link/des.py` and `bench/evaluate.py` are
  unchanged.
- **Claim.** The CRC statement above holds for the score model and grid it was calibrated with, on
  the stream protocol of the calibration (all windows of a unit, in order, every frame delivered).
  A demo run on one night is one sample, not evidence for it.
- Tests: `tests/e2e/test_delta_runtime.py`. Demo: `make demo-replay` (`scripts/demo.py`; renamed from `make demo` on 2026-12-09).
