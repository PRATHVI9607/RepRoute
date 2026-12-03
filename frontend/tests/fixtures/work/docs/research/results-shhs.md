## Confirmatory family — SHHS (confirmatory)

S-H3′ over the full grid of `e3_slow10` (10× edge; `kai_s1_v0` vs B4 ≥ 0.20 and vs b14 ≥ 0.10, per fold, totals over every cell), S-H2a (V0 safe-set risk < α + 0.01, α ∈ {0.02, 0.05, 0.10}), S-H5 (E5, ≥ 0.10) and S-H6 (`kai_esc_group` at α = 0.02: (a) 1 − total_A2 / total_B4 ≥ 0.20 from `e3` on the cells feasible for both, (b) E2 `risk_unit_mean` < 0.02 + 0.01; certified decisions only, agreement with f_raw, not accuracy; expected bound under exchangeable participants); one-sided t over 5 folds, p = max over components, Holm at 0.05 within this dataset (family of 4). Supported = threshold met and Holm-adjusted p < 0.05. The N–B p is a sensitivity column, not used for the verdict. A missing fold or summary gives no verdict for the family.

| hypothesis | threshold | p | Holm-adjusted p | N–B p (sensitivity) | verdict |
|---|---|---|---|---|---|
| S-H3′ | not met | 1 | 1 | 1 | not supported |
| S-H2a | met | 0.0068 | 0.0136 | 0.0243 | **supported** |
| S-H5 | met | 1.07e-05 | 4.27e-05 | 5.35e-05 | **supported** |
| S-H6 | met | 6.08e-05 | 0.000183 | 0.000298 | **supported** |

- Sample: 997 of 1000 drawn participants (3 dropped before fold assignment: no recording, EEG missing or unreadable). Each night is a sorted random subsample of at most 300 epochs, not a whole night; cost claims describe these gapped sequences. The draw depends only on `nsrrid`, so participants stay exchangeable.
- S-H2a is non-inferiority (margin 0.01): in expectation over calibration draws, mean V0 safe-set risk of certified decisions ≤ α + 0.01. It does not show expected risk ≤ α (the generic H2a line above tests that).
- S-H6: passing (b) does not show risk ≤ α; the margin is 50% of α. α = 0.02 was chosen after seeing other datasets (amendment item 4). (a) uses laptop edge timings.
- The generic H1–H7 family elsewhere in this report is not the SHHS family of record.

