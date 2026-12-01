# ADR 0030 — Escalation to raw on the cloud head's confidence (exploratory)

Date: 2026-11-29. Status: proposed. **Exploratory**: decided after the results of all eight
datasets were seen (`docs/research/improvement-plan.md`, M1). It becomes confirmatory only as arm
A2 of the HMC pre-registration, frozen before HMC is downloaded. No pre-registered policy,
threshold or verdict changes.

## Context

Kai's per-window predictor ĝ sees only cheap probe features φ. Its scores are weak, so safe sets
are small and Kai costs more than the uncertified best single representation B4 on most datasets
(H3). The cloud head that decodes a cheap representation r already computes a class distribution
for the window. Its margin (top-1 minus top-2 probability) is expected to be a more direct signal of whether
r's decision will match f_raw's (a hypothesis; no number backs it yet), and it costs nothing
extra to compute.

## Decision

- **Policy `esc` / `esc_group` (E2 variants) and `kai_esc` (E3).** `kai_esc` is plain `esc`: it has V0's status and no guarantee on leave-units-out folds; E3 has no group variant. The edge sends one cheap representation r*. The cloud runs r*'s head.
  If the score s = 1 − margin exceeds a calibrated λ̂, the cloud asks for the window again and the
  edge re-sends it **as raw**, and f_raw decides it. Otherwise r*'s decision stands.
- **Raw only.** Escalation goes to raw, never to another representation. With raw, d = 0 and the
  loss L_i(λ) = 1{d_{i,r*} = 1 ∧ s_i ≤ λ} is non-decreasing in λ. Escalating to a second cheap
  representation would break that monotonicity.
- **r\* is fixed on ptrain.** For each candidate k ≠ raw, ptrain calibrates its own λ_k and
  estimates the escalation rate. r* minimises cost_k + rate_k · (extra cost of a raw re-send).
  calib and test take no part, so there is no selection over representations on calib and no
  multiple-testing correction is needed (`policies.choose_r_star`).
- **Calibration.** λ̂ comes from the existing V0 machinery on the two-column menu {raw, r*}
  (`crc.escalation_threshold`: `first_loss_threshold` then `crc_threshold`). The group-CRC variant
  (ADR 0020), E2 only, is feasible where calib has at least ⌈1/α⌉ − 1 units; with fewer, λ̂ = RAW_ONLY and every
  window escalates (the E2 row is still written, so fold means cover every fold).
- **Guarantee.** `esc_group`, under exchangeable units: E[mean over a new unit's windows of
  d_{r*} · 1{s ≤ λ̂}] ≤ α, the quantity E2 reports as `risk_unit_mean`. Plain `esc` is valid only
  for exchangeable windows (for example the halving control on one split); on leave-units-out
  folds it has the same status as V0. Both are expected over calibration draws: not per fold,
  not PAC. A per-regime choice of r* would keep the bound only with λ̂ calibrated separately for
  each (regime, r*) and regimes that depend on the exogenous link state alone; it is not
  implemented.
- **Deadline misses.** An escalated window whose raw copy arrives after the deadline, or never,
  is an uncertified decision and an SLO event. The certificate covers certified decisions only.
- **Loss column.** The loss uses d_esc = 1{argmax of r*'s head ≠ f_raw}, from the same head
  outputs as the margin. `escalation_margins` asserts it equals the stored `table.yhat`.
- **Cost of an escalated window.** r*'s bytes, raw's bytes, two frame overheads, one extra RTT
  and raw's transmission time. The edge keeps each in-flight window's raw copy until its
  r* decision is acknowledged.
- **Not done.** Learn-then-Test over a grid of (r, τ) pairs would change the guarantee to PAC with
  iid units (Bonferroni over r, fixed sequence over τ). It is not part of this ADR.

## Consequences

- Margins come from a backfill over the stored fold artifacts (`evaluate.escalation_margins`,
  `scripts/backfill_margins.py`). No fold is retrained.
- E2 gains `esc` and `esc_group` rows (risk, unit-mean risk, escalation rate,
  `uplink_frame_bytes_vs_raw`) under summary keys prefixed `exploratory/`. E3 needs an escalation hook in
  `kai.link.des` (later; the default keeps every existing result bit-identical) and then the edge
  runtime and cloud server (one extra round trip).
- On datasets whose f_raw runs on a GPU (w2v), waveform representations get no margin on the CPU
  and are not r* candidates.
- Needs a theory-reviewer pass before any result is quoted. Every number is exploratory.

## Addendum 2026-12-01 — `kai_esc_group` in E3

- E3 gains `kai_esc_group` (`evaluate.ESC_GROUP_POLICY`). Per fold it replays the same r* as
  `kai_esc` (chosen on ptrain) and the group-CRC λ̂ of E2 `esc_group`
  (`escalation_pick(..., group=True)`, units = calib subjects or bearings).
- Where calib has fewer than ⌈1/α⌉ − 1 units, λ̂ = RAW_ONLY: every window escalates and the
  policy keeps that all-escalate cost. The fold is not dropped.
- It exists for arm A2 of the HMC pre-registration (S-H6). On the datasets already run it is
  exploratory, like `kai_esc`. Its guarantee is the `esc_group` statement above. E3 reports cost;
  the certificate endpoint uses E2 `risk_unit_mean`, not E3's window-level risk.
- Existing policies, `kai_esc` included, are unchanged (`tests/unit/test_kai_esc_policy.py`).
