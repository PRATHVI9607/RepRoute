# ADR 0032 — SHHS pre-registration amendment: epochs per night, split seed, S-H6 at α = 0.02

Date: 2026-12-01. Status: accepted before any SHHS signal or annotation file was downloaded.
Text of record: `docs/research/hypotheses.md`, SHHS section, "Amendment of 2026-12-01".

## Context

NSRR access arrived on 2026-12-01. The SHHS pre-registration of 2026-11-10 asks for 1000 full nights,
does not state the split seed, cites the wrong file for the split fractions, and has no
escalation hypothesis. Arm A2 (`kai_esc_group`, ADR 0030 addendum) was settled for the HMC draft at
α = 0.05.

## Why escalation can only win at a tight α (heuristic argument)

Let the menu's representations have per-window costs c_1 < … < c_K and marginal disagreement rates
p_k with f_raw, and let c_raw be the cost of raw. B4 at level α is, roughly, the cheapest k with
p_k ≤ α, at cost c_B4(α). Escalation with base r sends r and, on the share e_r(α) of windows whose
cloud margin is below 1 − λ̂, also raw: cost ≈ c_r + e_r(α) · c_raw.

- If the base r* that `ptrain` picks is B4's choice and its calib risk passes the CRC bound without
  escalation, escalation costs what B4 costs (ratio 1). If r* differs, the ratio can exceed 1
  (Sleep-EDF, α = 0.10). This is a heuristic argument, not a theorem.
- Escalation is cheaper only when every representation cheaper than B4's choice disagrees more than
  α, and the margin ranks the disagreements well enough that c_r + e_r(α) · c_raw < c_B4(α). That
  happens at a tight α, where B4 has to jump to an expensive representation for every window.

Group CRC over n calibration units, with unit losses in [0, 1], accepts λ when
(n · R̂_n(λ) + 1)/(n + 1) ≤ α, so the empirical budget is R̂_n ≤ (α(n + 1) − 1)/n. At α = 0.02 that is
0.0037 for n = 60 and 0.0151 for n = 200. The budget depends on the number of units, not windows.
This is why the amendment keeps 1000 participants and caps windows per night instead of cutting
participants.

Seen on other datasets (exploratory, mean of the E3 `cost` over cells and folds per α, from
`transfer/<d>/experiments/e3/results.parquet`, computed with
`r.groupby(["alpha", "policy"]).cost.mean()`), cost of `kai_esc` / B4:

| α | Sleep-EDF | PTB-XL | Icentia11k |
|---|---|---|---|
| 0.02 | 0.596 | 0.175 | 0.644 (`kai_esc_group`: 0.693) |
| 0.05 | 1.000 | 1.000 | 1.000 |
| 0.10 | 1.168 | 1.000 | 1.000 |

These numbers motivated the choice of α; they are post-hoc on those datasets and are not evidence
for SHHS.

## Decision

1. At most 300 epochs per night, drawn per participant with `default_rng([0, nsrrid])`; 1000
   participants as pre-registered.
2. Split seed 20261012, 5 folds, 1 repeat, `f_calib` = `f_ptrain` = 0.25.
3. S-H3′ unchanged: full grid of `e3_slow10`.
4. S-H6 (arm A2) added at α = 0.02 with thresholds (a) ≥ 0.20 versus B4 and (b) unit-mean risk
   ≤ α + 0.01 = 0.03; Holm family of four.

## Consequences

- S-H6 is the first hypothesis whose α was chosen from a derivation checked against other datasets;
  this is stated in the amendment. A pass on SHHS supports it; a fail stays a fail.
- A fourth hypothesis lowers the Holm power of S-H3′, S-H2a and S-H5.
- Unit means rest on at most 300 windows per participant, so per-unit noise is larger than with full
  nights; the guarantee is unaffected: each night's draw depends only on its `nsrrid`, not on the split, so
  participants stay exchangeable and E[`risk_unit_mean`] equals the expected whole-night unit mean
  (after the stated exclusions).
- `scripts/report.py` computes S-H3′ from `e3_slow10` and S-H6 at α = 0.02 for SHHS before any SHHS
  run.
