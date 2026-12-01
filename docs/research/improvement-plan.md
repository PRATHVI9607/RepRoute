# Improvement plan — from the 8-dataset results to a confirmatory paper

Drafted 2026-11-29. Status: **plan, exploratory**. Every method below was chosen *after* seeing the
results of `docs/research/results*.md`, so on the existing datasets it is exploratory. It becomes
confirmatory only through the HMC pre-registration (`hmc-prereg-draft.md`), frozen before HMC is
downloaded. Pre-registered verdicts of record do not change.

## 1. What the results say (diagnosis)

Numbers are from each dataset's `experiments/e2/summary.json` (V0 = CRC) and the generated
reports. Paderborn, Icentia11k and Sleep-EDF reports carry stale banners for some experiments.

| Dataset | V0 mean risk at α = 0.05 | fold-CI upper | H3 (Kai vs B4 total cost) |
|---|---|---|---|
| Paderborn | 0.0429 | 0.0617 | −336.1 % |
| HAR | 0.0499 | 0.0622 | +24.4 % |
| Icentia11k | 0.0469 | 0.0527 | −145.3 % |
| PTB-XL | 0.0489 | 0.0532 | −61.4 % |
| Sleep-EDF | 0.0365 | 0.0441 | −76.2 % |
| Speech Commands | 0.0515 | 0.0549 | +11.4 % |
| HUST | 0.0777 | 0.1291 | −27.2 % |
| UORED | 0.0788 | 0.1258 | −15.7 % |

(H3 sign as in the reports: negative = B4, the uncertified best single representation, is cheaper.)

- **D1. Mean fold risk is at or below α + 0.002 on 6 of 8 datasets (descriptive).** Pooled over
  those 6, mean fold risk − α is −0.0004 at α = 0.05, 95 % CI [−0.0037, +0.0029]
  (`docs/research/cross-dataset.md`, descriptive, not a test of the guarantee). H2a cannot be
  supported because its pre-registered test requires mean risk *strictly below* α, and CRC lands at
  α by construction (`results.md`: "cannot reject by design"); only the exploratory
  non-inferiority test (ADR 0022) is limited by power. HMC's S-H2a already uses non-inferiority.
- **D2. On HUST and UORED mean fold risk exceeds α** (0.0777, 0.0788 at α = 0.05), though the
  fold CIs [0.031, 0.129] and [0.035, 0.126] include α. Hypothesis: windows are nested in units
  (two-layer sampling) and a few large units dominate the window-level quantile. Their folds have
  3 and 4 calibration units; Paderborn 5, HAR 6, Sleep-EDF 15, Icentia11k 194, PTB-XL 2052.
  A unit-level distribution-free certificate needs ≥ ⌈1/α⌉ − 1 = 19 calibration units at α = 0.05
  (ADR 0020), so on the bearing datasets and HAR **no unit-level guarantee is possible with this
  data** — a limit to report, not to engineer around.
- **D3. Certification is expensive with probe-only scores.** ĝ sees only cheap probe features φ,
  so its scores are weak, safe sets are small and the selector falls back to costly
  representations. B4 pays no safety margin because it has no certificate.
- **D4. f_raw on the edge (b14) wins whenever the edge can run it.** This is a regime boundary to
  report, not a defect: Kai's premise is an edge that cannot afford f_raw (ADR 0027).

## 2. Methods, ranked by expected effect

| # | Method | Fixes | Guarantee kept | Effort | Needs |
|---|---|---|---|---|---|
| M1 | **Escalation to raw on the cloud head's confidence.** ptrain fixes the cheap representation r* (per link regime, regime chosen from exogenous state only); calib sets τ by CRC (or group CRC where ≥ ⌈1/α⌉ − 1 calib units: 49, 19, 9 at α 0.02, 0.05, 0.10) on loss 1{d_r* ∧ margin ≥ τ}, monotone in τ; windows with margin < τ are re-sent as raw (d = 0). Escalation goes to **raw only** (escalating to another r breaks monotonicity). A raw fetch that misses the deadline is an uncertified decision (SLO event). | D3 | V0-type expected bound, no multiplicity (r* fixed on ptrain). The LTT variant over a (r, τ) grid would change it to PAC with iid windows (Bonferroni over r, fixed sequence over τ) — not planned | L | per-rep head margins in the Disagreement Table (fold rebuild), escalation in DES first, then runtime/cloud (one extra round trip), ADR + theory review |
| M2 | **Group CRC (ADR 0020) as the certificate where units allow.** The 1/N_unit weighting of hierarchical CP is exactly `group_crc_threshold`: it bounds a new unit's mean loss (= a random window of a new unit), with slack 1/(n_units + 1). | D2 | yes, under exchangeable units within a class stratum | S | ≥ 19 calibration units at α = 0.05 (PTB-XL, Icentia11k; HMC to be counted before freezing; not the bearing datasets, HAR or Sleep-EDF); E2 must report `risk_unit_mean`, the quantity it bounds |
| M3 | **Unit-grouped cross-validation CRC.** Reuse ptrain and calib across K unit-grouped folds instead of one split. | D1 variance | expected risk up to the CV-CRC slack, for the per-fold predictors; needs iid units, whole-unit folds, unit-mean loss, no tuning on the CV folds | M | `certify/` change, ADR |
| M4 | **Evaluation with power.** (a) Descriptive random-effects summary of (risk − α) across the 8 datasets and their folds; (b) for HMC, 10 subject folds instead of 5 (gain mostly from df: t crit 2.13 → 1.83; modest), the fold t-test stays the single primary test. | D1 | n/a (reporting) | S | a script over `summary.json`; a pre-registration change before freezing |
| M5 | **Betting-based p-values in LTT (V1).** | V1 tightness | PAC | S | swap the p-value function, ADR |
| M6 | **FDR selection by conformal alignment.** Admit windows to cheap r by a BH-style rule on the score. | D3 | expected FDR over accepted windows: a different guarantee from Kai's | M | ADR; only if M1 fails |

References (checked by the research pass on 2026-11-29): hierarchical CP — Lee, Barber, Willett,
arXiv 2306.06342; CV-CRC — Cohen, Park, Simeone, Shamai, arXiv 2401.11974; CRC — Angelopoulos et
al., arXiv 2208.02814; LTT — Angelopoulos et al., arXiv 2110.01052; early exit with risk
control — Jazbec et al., arXiv 2405.20915; cascade deferral — Jitkrittum et al., arXiv
2307.02764; conformal alignment — Gui, Jin, Ren, arXiv 2405.10301; edge–cloud cascades by
conformal alignment — Huang, Park, Paoletti, Simeone, arXiv 2510.17543.

## 3. Order of work

1. **M4 (a) now.** Reads stored summaries only; no CPU load during the queue.
2. **M1 (and M2 reporting), in a git worktree** while the queue runs (the queue re-imports `src/kai` for every
   experiment, so `main`'s working tree must not change under it). Tests run after the queue.
3. Exploratory runs of M1/M2 on the existing datasets (needs a deadline from the user).
4. **HMC pre-registration amended before freezing:** arms A0 = current Kai, A1 = M2, A2 = M1,
   controls B4 and b14; 10 subject folds; endpoints = cost at equal α and mean fold risk vs α + 0.01 (A1 on unit-mean risk); Holm within
   HMC. A failed arm is reported as failed.
5. Paper: the certificate's calibration across 8 datasets (M4), the two-layer failure, the ≥ 19-unit limit and whether
   M2 fixes it where units allow, the price of certification and how far escalation closes it (M1), the b14 regime boundary
   (D4), and the HMC confirmatory result, whichever way it goes.

## 4. What this plan does not do

- It does not re-test the existing datasets until a hypothesis passes, or change any threshold
  of record.
- It does not count `folds within α` as evidence of the guarantee (descriptive only).
- It does not compare against B4 as if B4 were certified.

## 5. M1 results (exploratory, 2026-12-01; theory-reviewed)

Designed after the results of all eight datasets were seen (ADR 0030). r* is fixed on ptrain;
λ̂ is set by CRC on calib. Sources: `experiments/e3/by_policy.csv` and
`transfer/{har,hust,uored,sleepedf}/experiments/e3/by_policy.csv` (preset `metered_cellular`,
pooled over cells and α), E2 tables in the `docs/research/results-*.md` reports.

- **Cost.** `kai_esc` cost 1.00, 0.68, 0.33, 0.39 and 0.84 times the uncertified B4 on
  Paderborn, HAR, HUST, UORED and Sleep-EDF, and 0.23–0.90 times Kai V0. Edge inference (b14)
  was cheaper on all five. `kai_esc` ran on every fold (15, 5, 5, 5, 5).
- **No guarantee.** `kai_esc` uses window-level CRC, which gives no guarantee on leave-units-out
  folds (it has V0's status). Its certified disagreement rate exceeded α at α = 0.02 on HAR,
  HUST, UORED and Sleep-EDF, and at α = 0.10 on Sleep-EDF (0.115; E2 gives 0.112, so this is
  calibration, not the simulator).
- **Unit-level variant.** `esc_group` was feasible (≥ ⌈1/α⌉ − 1 calib units) only on Sleep-EDF at
  α = 0.10: risk 0.039, 5/5 folds within α (descriptive), escalation rate 0.44. Elsewhere it
  escalates every window.
- **Not comparable.** E2 `uplink_frame_bytes_vs_raw` (esc, counts frame overhead) and
  `bytes_vs_raw` (V0, payload only) are different quantities; do not set them side by side.
  Compare `risk_sent`, not `risk_certified_joint`, against B4.
- **Open.** E3 risk is above E2 risk at α = 0.02 on HUST (0.0232 vs 0.0192) and UORED
  (0.0238 vs 0.0199), although the simulator can only remove losses. Cause: the E3 grid plays
  `n_windows` = 1200 windows per cell, but the test partition holds 375 (HUST) and 612 (UORED)
  windows, so `spread` repeats them unevenly (3 or 4 times on HUST, 1 or 2 on UORED). E3 risk is
  that weighted mean, not E2's uniform one. Same for every policy; not a bug in the bound.
- These results motivate arm A2 of the HMC pre-registration. They confirm nothing.
