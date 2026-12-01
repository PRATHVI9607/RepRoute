# Pre-registered hypotheses

Frozen on **10 Oct 2026**, before any evaluation experiment (E2–E8) was run on the Paderborn data.
Source: PRD §4. This file fixes the *operational* definitions that the PRD leaves open, so that no
metric can be chosen after seeing results. The repository had no commits when this was written; the
freeze is anchored by the first commit that contains this file.

Amendments: only via an ADR in `docs/adr/` with a date and a reason, and never after seeing
test-fold results for the hypothesis being amended. A failed hypothesis is reported as failed.

## Research question

Can an edge runtime pick, per window, the cheapest representation from a heterogeneous menu that is
statistically certified to preserve the cloud task decision, while meeting deadlines under changing
bandwidth, queue and compute?

## Common definitions

| Term | Definition used in the code |
|---|---|
| Risk | Decision-agreement loss with the raw model, `d_r(x) = 1[ŷ_r(x) ≠ f_raw(x)]`. Never label accuracy. |
| Safe-set risk | `mean(max_{r ∈ S_λ̂(x)} d_r(x))` on test windows: the risk of the *worst* policy inside the safe set. |
| Fold | One leave-bearings-out assignment (L1). The unit of replication and of every confidence interval. |
| Cell | One point of the scenario grid: link × deadline × edge load × sensors × α (`configs/scenario/grid.yaml`). |
| Cost of a run | Mean per-window realised cost under the price preset: actual bytes, actual CPU time, modelled energy, and lateness `max(0, L − D)` capped at 10·D. A window that is never delivered is charged the cap. |
| Total cost | Sum over all grid cells of the cost of a run, per fold. Reductions are `1 − total_A / total_B`, computed per fold, then averaged. |
| Matched risk | Policies are compared at the same α. B4, B8 and B11 may only use representations whose marginal disagreement passes the same finite-sample bound on the calibration partition. |
| Default preset | `metered_cellular`, mission `fidelity_first`. |
| Edge timings | Measured on the development laptop (E1). A Pi-class edge is a labelled sensitivity analysis until the Raspberry Pi is available. |
| Energy | Modelled, never measured, in every result of this pass. |

## Hypotheses

| ID | Statement | Metric and test | Threshold | If false |
|---|---|---|---|---|
| **H1** Diversity | The oracle uses several representations, and no single one is close to it. | (a) Number of representations that are the oracle's most-used choice in ≥ 10 % of (fold, cell) pairs. (b) `total_B4 / total_oracle − 1`, mean over folds. | (a) ≥ 3 and (b) ≥ 0.25 | Reframe as benchmark / regime-analysis paper (C3–C5) |
| **H2a** Certificate, expected | V0 (CRC) controls the safe-set risk on held-out bearings. | Safe-set risk per fold for α ∈ {0.02, 0.05, 0.10}; mean over folds; 95 % bearing-block bootstrap CI on the pooled test windows. | mean ≤ α and CI upper bound ≤ α + 0.01, for every α | Diagnose exchangeability; fall back to per-bearing calibration |
| **H2b** Certificate, PAC | V1 (single-threshold LTT, δ = 0.1) holds in most folds. | Fraction of folds whose safe-set risk ≤ α, for every α. | ≥ 0.90 | Report as limitation; keep H2a |
| **H3** Adaptation value | Kai (S1 greedy-safe, V0) is cheaper than the best single representation and more reliable than a context-blind selector. | (a) `1 − total_Kai / total_B4` over the full grid. (b) `1 − SLO_Kai / SLO_B5` on the bursty-trace cells, where SLO = fraction of windows not delivered within the deadline, summed over cells. | (a) ≥ 0.20 and (b) ≥ 0.30 | Descriptive trade-off paper |
| **H4** Encode cost matters | A planner that believes encoding is free chooses differently under load and misses more deadlines. | On cells with ρ = 0.8 and α = 0.05: (a) fraction of (fold, cell) pairs whose most-used representation differs between Kai and the "no encode cost" ablation; (b) mean SLO violation of the ablation vs Kai. | (a) ≥ 0.15 and (b) ablation > Kai | Drop heavy learned representations |
| **H5** Heterogeneity pays | The full menu beats the best within-family controller. | `1 − total_Kai / min(total_compression-only, total_learned-only)` at α = 0.05, per fold. | ≥ 0.10 | Narrow to the families that matter |
| **H6** Theory predicts reality | Closed-form break-even bandwidths locate the measured phase boundaries. | For every boundary of the predicted latency envelope that is also observed: `|B*_measured − B*_theory| / B*_theory`, where measured latencies come from the real socket runtime. | every matched boundary ≤ 0.20, and ≥ 1 boundary matched | Report the empirical map only |
| **H7** Sim-to-real | The simulator reproduces the real runtime. | Same bundle, workload and scenario in the DES and over real sockets: relative difference of p50 latency, and per-window agreement of the chosen representation. | p50 within 10 % and agreement ≥ 85 % | Report the gap; recalibrate the cost model |

## Multiple testing

One-sided tests of each threshold over folds, Holm–Bonferroni across H1–H7 at family-wise 0.05.
Effect sizes and confidence intervals are reported for every hypothesis regardless of the test outcome.

## Known limits of this pass (stated before the results)

- **Few folds.** Training is expensive; the number of folds and repeats actually run is reported with
  every result. With fewer than the planned 5 folds × 20 repeats the intervals are wide.
- **Six healthy bearings.** Each fold has only two or three healthy bearings for training and one
  each for predictor training and calibration, so the bearing-level exchangeability of the
  certificate rests on very few machines.
- **H7 and H6 without a Raspberry Pi** compare the simulator with a real-socket run on the same
  laptop, not with separate hardware. They are labelled as such.
- **Synthetic cellular traces.** The 3G / 4G / 5G traces are synthetic and labelled as such.

## Log of additions after the freeze

No metric, threshold or definition above was changed. These are additions, listed so that nothing
looks pre-registered that was not.

| Date | What | Why | Seen before adding |
|---|---|---|---|
| 2026-10-10 | Gate G1 threshold (reference-model macro-F1 ≥ 0.40) fixed in ADR 0004 | The PRD leaves it to an ADR | Fold r0f0 results of the discarded waveform model only |
| 2026-10-10 | Reference model, heads and bottleneck changed (ADR 0004) | The waveform model did not transfer across bearings | Label accuracy and marginal disagreement of fold r0f0; no E2–E8 result |
| 2026-10-10 | E2 exchangeability control: V0 calibrated and tested on halves of the *same* calibration bearings | H2a failed; the PRD's pivot is "diagnose exchangeability" | **The H2a / H2b results.** The control is a diagnostic and does not alter either verdict |
| 2026-10-10 | H7 is evaluated on two real-socket backends: loopback with pacing (E7) and Docker with `tc netem` (E7d) | The PRD's fallback names Docker; loopback also runs in CI | No sim-to-real result on Paderborn data |
| 2026-10-10 | V2 and `liveness_first` rows are reported next to the pre-registered Kai (S1, V0, `fidelity_first`) in E3 | They show the cost of V0's any-policy guarantee | Synthetic-fixture results only. They are exploratory and do not enter H3 |
| 2026-10-10 | "Pi-class" E5 rerun with edge CPU times × 8 | H4 depends on how slow the edge is; no Pi was available | Nothing; labelled a modelled sensitivity run |
| 2026-10-14 | Reference model changed from SpecNet to EnvNet ([ADR 0006](../adr/0006-envelope-reference-model.md)); all experiments re-run on the new folds | SpecNet reached macro-F1 0.47 on unseen bearings; the certificate is only as meaningful as the model it agrees with | **All E1–E8 results of the SpecNet folds.** The model was chosen by inner CV on training bearings only and frozen before any calibration or test partition was evaluated with it. No hypothesis, metric or threshold changed; the SpecNet runs stay in the registry |
| 2026-10-14 | Verdict rule made explicit: a tested hypothesis (H1, H2a, H3, H5) is *supported* only if its threshold is met **and** the Holm test over all eight hypotheses rejects; H2b, H4, H6, H7 are descriptive and enter the family with p = 1 ([ADR 0007](../adr/0007-certificate-review.md)) | The statistics plan above already says Holm across H1–H7; the report had been applying it to four and printing verdicts from thresholds alone | **All 2026-10-10 results.** The rule can only weaken a claim: H5, printed as supported on 2026-10-10, had a Holm-adjusted p of 0.94 |
| 2026-10-14 | `risk_certified_joint` (disagreeing and certified, per offered window) reported next to `risk_certified`; exchangeability control averaged over 20 halvings; raw decisions audited for free in the audit loop (ADR 0007) | A review found the proposition bounds the joint rate, not the rate among certified decisions, and that the audit loop could lock at raw-only | All 2026-10-10 results. No threshold changed |
| 2026-10-14 | R6 built on the reference model's front-end ([ADR 0006](../adr/0006-envelope-reference-model.md), addendum); E10 privacy probe added, exploratory, no hypothesis | A generic 16-byte latent could not follow EnvNet on unseen bearings | Test-fold disagreement of the generic R6 on three folds; the choice was made on inner-CV numbers |
| 2026-10-14 | Simulator: timings measured at each node's duty cycle; a calibrated per-frame runtime overhead in the cost model; three measured 4G trace classes added to the grid (972 → 1296 cells); policies `kai_s1_v0_static` (exploratory) and a single-threshold `kai_s1_v1` added, the former `kai_s1_v1` renamed `kai_s1_v1_per_rep` ([ADR 0008](../adr/0008-simulator-timing-static-certificate-traces.md)) | The 32-sensor cells were charged cold-start timings that do not apply to a node that is never idle; real latency under load was 40 % above the model; the cellular traces were all synthetic | **All results of the 2026-10-14 morning run**, including H3 at −560 %. No hypothesis, metric or threshold changed; H1 and H3 are evaluated on the larger grid |
| 2026-10-14 | Implementation bug fixed: the scenario-grid workload is spread over the whole test partition instead of its first 1200 windows (one healthy bearing per fold); H1's count no longer labels empty cells as raw; folds with a zero reference total are left out of a reduction ([ADR 0010](../adr/0010-code-audit-fixes.md)) | A code audit | **All E3 / E5 / E7 results so far**, which are invalid and are not quoted. No definition or threshold changed |
| 2026-10-15 | Cascade selector `kai_s1_cascade` and certificate row `v0_cascade` added, exploratory ([ADR 0011](../adr/0011-cascade-selector.md)); the CPU-priced preset re-run on all 15 folds | The per-window and the static certificate each win in one pricing regime | **All results after ADR 0010.** No hypothesis, metric or threshold changed |
| 2026-12-01 | SHHS: 1000 participants × at most 300 epochs per night; split seed stated; S-H6 at α = 0.02 added to the SHHS Holm family ([ADR 0032](../adr/0032-shhs-amendment.md)) | Compute (RAM); arm A2; the cost derivation in ADR 0032 | NSRR file listing and one EDF header of SHHS; for the other datasets, the list in the SHHS amendment below |

## SHHS confirmatory pre-registration (2026-11-10)

Written on 2026-11-10, before any SHHS data is downloaded (NSRR request submitted 2026-11-09, not yet
approved). Everything below is frozen from this date; any deviation is added to the log above with
its reason and what had been seen. The six earlier datasets are exploratory for these hypotheses:
the policy, the edge setting and the thresholds were chosen after their results were seen
(ADR 0025, 0026, 0027), so their numbers there are post-selection. Only SHHS tests them.
At k = 10, `kai_s1_v0` met both S-H3′ thresholds on 3 of the 6 exploratory datasets (HAR, Sleep-EDF,
Speech Commands with log-mel) and failed on Paderborn, Icentia11k and raw Speech Commands; threshold
(b) = 0.10 was set after these numbers were seen, and k = 10 was preferred over k = 100 after k = 100
saturated (ADR 0027 addendum). This deviates from the ADR 0025 addendum, which expected an ADR 0025 /
0026 variant to be named: the pre-registered `kai_s1_v0` is named instead. SHHS is the same task and
modality as Sleep-EDF, so it tests replication, not generality. The 10× edge is a model, not a
measured device.

**Data.** SHHS visit 1 (`shhs1`), EEG channel `EEG` (C4-A1, 125 Hz), resampled to 102.4 Hz (3072
samples per 30-s epoch, as Sleep-EDF). Stages from the NSRR XML annotations, mapped as in the
Sleep-EDF loader (W, N1, N2, N3 = stages 3 + 4, REM); movement and unscored epochs dropped; 30 min
of wake kept on each side of the sleep period. Resampling with `resample_poly(x, 512, 625)`. A random
1000 participants: `np.random.default_rng(0).choice(sorted(nsrrid), 1000, replace=False)` over the
`shhs1` participants of the NSRR release current at download (its version is logged), before any
signal file is read. Nights whose EEG channel is missing or unreadable are dropped and counted,
before fold assignment, and are not replaced.

**Protocol.** Unit = participant (`nsrrid`). 5 leave-participants-out folds, one repeat, training seed 0,
`make_l1_splits` defaults as for Sleep-EDF (`configs/dataset/sleepedf.yaml`: `f_calib` = 0.25,
`f_ptrain` = 0.25). The reference model f_raw is chosen by inner CV on
training participants only (`select_reference`); every candidate is recorded. α ∈ {0.02, 0.05,
0.10}, δ = 0.1, the E3 grid of `configs/scenario/grid.yaml` (1296 cells), price preset
`metered_cellular`, mission `fidelity_first`. `test` is read once.

**Edge setting (S-H3′ only).** Every edge time × 10, f_raw's and any head's run on the edge included, and CPU power
÷ 10 (energy per window unchanged), as in ADR 0027 (`e3s`, k = 10).

| ID | Statement | Metric and test | Threshold |
|---|---|---|---|
| **S-H3′** Cost on a slow edge | Kai (`kai_s1_v0`: S1 greedy-safe, V0) is cheaper than both the best single representation and running f_raw on the edge. B4 is uncertified (multiple testing); b14 has zero disagreement; Kai is compared at expected risk ≤ α. | (a) `1 − total_Kai / total_B4` and (b) `1 − total_Kai / total_b14` over the full grid at the 10× edge, per fold. One-sided test of each threshold over folds; p = max(p_a, p_b) (intersection–union). | (a) ≥ 0.20 and (b) ≥ 0.10 |
| **S-H2a** Certificate | In expectation over calibration draws, under exchangeable participants, V0 keeps the mean safe-set risk of certified decisions within α + 0.01 (non-inferiority, ADR 0022; weaker than H2a, which requires ≤ α). | Safe-set risk per fold for each α; one-sided test that the mean over folds is below α + 0.01 (non-inferiority, ADR 0022); p = max over α. | mean ≤ α + 0.01 for every α |
| **S-H5** Heterogeneity | The full menu beats the best within-family controller. | `1 − total_Kai / min(total_compression-only, total_learned-only)` (E5, laptop edge timings, α = 0.05), per fold; one-sided test. | ≥ 0.10 |

**Tests.** Every test is `kai.analysis.stats.one_sided_p`: a one-sample Student t over the 5 fold
values, df = 4, H1: mean > threshold (S-H2a: mean < α + 0.01). Folds with zero spread or a non-finite
value give p = 1 (so an S-H2a with zero risk in every fold fails by convention; accepted, it can
only weaken a claim). "Threshold met" means the fold mean meets it. The intersection–union p is the
maximum of its component p-values (S-H3′ over (a) and (b); S-H2a over α). All 5 folds enter every
test whatever G1 says; G1 is reported per fold. If a fold does not complete, no hypothesis is
supported. No fold is re-run with a new seed. Test participants are disjoint across folds, but
training sets overlap, so p-values are mildly optimistic; the Nadeau–Bengio p (ADR 0024) is reported
as a sensitivity check and is not used for the verdict. CIs: `bca_ci` over folds (under-covers at
n = 5) and `block_bootstrap_ci` by participant, 95 %, `default_rng(0)`.

**Multiple testing.** Holm–Bonferroni over {S-H3′, S-H2a, S-H5} at family-wise 0.05, within SHHS
only. A hypothesis is *supported* only if its threshold is met and its Holm-adjusted p < 0.05. With
5 folds the tests have little power; that is accepted, not repaired after the fact.

**Reported, not tested.** Full H3 (including the SLO part versus B5), `b1_raw`, every ADR 0025 /
0026 variant, the laptop-speed (1×) E3, and the 100× edge. None enters the family or replaces a
verdict above.

**Implementation before download.** An SHHS loader (EDF + NSRR XML) beside the Sleep-EDF one, and a
report section that computes S-H3′, S-H2a and S-H5 with this Holm family. Both are tested on
synthetic files only.

### Amendment of 2026-12-01 (ADR 0032; before any SHHS signal or annotation file is downloaded)

NSRR access was granted on 2026-12-01. Before this amendment only the SHHS file listing and one EDF
header (256 bytes, to test the token) were fetched; no signal or annotation was read. The reasons and
the cost derivation are in [ADR 0032](../adr/0032-shhs-amendment.md). Everything not named here is
unchanged.

1. **Epochs per night.** The 1000 participants are drawn as above. Per night, after stage mapping,
   dropping movement and unscored epochs and the wake margin, at most 300 epochs are kept:
   `np.sort(np.random.default_rng([0, int(nsrrid)]).choice(n_kept, 300, replace=False))` when
   n_kept > 300, else all. Reason: RAM. Sleep-EDF's 153 nights gave 195,469 windows; 1000 full nights
   would give roughly 1 M (estimated, not measured), more than the 15 GB of the only machine holds
   through fold building. The unit of every test and of group CRC stays the participant, so the number
   of units is unchanged; each participant's mean is estimated from at most 300 windows.
2. **Splits.** `make_l1_splits(strata, id, seed=20261012, n_folds=5, n_repeats=1)` with one stratum and
   the defaults `f_calib` = `f_ptrain` = 0.25 of `src/kai/data/splits.py` (the citation of
   `configs/dataset/sleepedf.yaml` above for these fractions was wrong). With 1000 usable nights each
   fold has 200 test, 200 `calib`, 200 `ptrain` and 400 training participants; `calib` stays ≥ 49
   (group CRC at α = 0.02) while ≥ 245 nights remain.
3. **S-H3′ source.** S-H3′ stays as frozen: the full 1296-cell grid of `e3_slow10` (`e3s_slow_edge`),
   not the feasible-cell `e3_k10` comparison used for the HMC draft (ADR 0028 §2 does not apply to SHHS).
4. **S-H6 added, at α = 0.02.** The HMC-draft row (`docs/research/hmc-prereg-draft.md`, S-H6), with
   participants for subjects and α = 0.02 instead of 0.05:

| ID | Statement | Metric and test | Threshold |
|---|---|---|---|
| **S-H6** Escalation (arm A2, ADR 0030) | Kai with unit-level escalation to raw (`kai_esc_group`: r* fixed on `ptrain`, λ̂ by group CRC over `calib` participants) is cheaper than the best single representation and, in expectation over calibration draws under exchangeable participants, keeps E[`risk_unit_mean`] within α + 0.01 (non-inferiority, ADR 0022), at α = 0.02. This covers certified decisions only, measured as agreement with f_raw, not accuracy. | (a) `1 − total_A2 / total_B4` per fold, from `kai exp e3` (laptop edge timings, preset `metered_cellular`, grid of `configs/scenario/grid.yaml`) at α = 0.02, over the cells feasible for both policies (`c_summary`); (b) E2 `esc_group` mean over test participants of each participant's mean d_{r*} · 1{s ≤ λ̂} (`risk_unit_mean`) at α = 0.02, one-sided test that the fold mean is below α + 0.01 (ADR 0022 margin). Intersection–union: p = max(p_a, p_b). E3 risk (window-level, `spread`-weighted) is not used for S-H6. | (a) ≥ 0.20 and (b) mean ≤ 0.03 (the absolute ADR 0022 margin is 50 % of α here; passing (b) does not show risk ≤ α) |

   **Chosen after seeing other datasets.** The user settled α = 0.05 for the HMC draft. α = 0.02 was
   chosen for SHHS (user, 2026-12-01) after seeing, on other datasets, that `kai_esc` costs no less than B4 at α = 0.05 and 0.10
   (exactly B4 except Sleep-EDF at α = 0.10: 1.168 × B4) and less only at α = 0.02 (mostly `kai_esc`;
   `kai_esc_group` only on Icentia11k). ADR 0032 gives the argument and the numbers. Also seen before this amendment: everything listed in [OPEN] item 4 of the HMC draft;
   the E3 rows of `kai_esc_group` on PTB-XL and Icentia11k (cost 0.35 and 0.86 × B4, pooled over cells,
   α and folds); their E2 `esc_group` tables (α = 0.05 unit-mean risk 0.0284 and 0.0199; PTB-XL
   α = 0.02: 0.0205, 3/5 folds within α, descriptive). These are exploratory numbers on other
   modalities, not S-H6 values on SHHS. S-H6's form and its (a) threshold were settled before these
   runs (HMC draft item 4); only α, and with it the (b) threshold α + 0.01, changed.
5. **Holm family** {S-H3′, S-H2a, S-H5, S-H6}, family-wise 0.05, within SHHS only. The added
   hypothesis lowers the power of the other three.
6. **Reported, not tested (added).** `kai_esc`, S-H6 at α = 0.05 and 0.10, and `kai_s1_v0_edge`
   (ADR 0031, exploratory). HMC is not downloaded while SHHS runs; its draft stays a draft.
