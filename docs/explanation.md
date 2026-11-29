# Kai (RepRoute): the story of the project

Written 2026-11-12 for the project owner. Plain English, short sentences. Each term is explained where it first matters. A short glossary sits at the very end, for reference only.

Two rules hold for the whole page.

- Anything decided after results were seen is called **exploratory**. It never replaces a pre-registered verdict (CLAUDE.md "Statistics and claims").
- **Failed hypotheses stay failed.** A later re-measurement is shown next to the verdict, never instead of it (CLAUDE.md; `docs/research/hypotheses.md`).

Sources sit in one line at the end of each section. A number with no source is a count of items on this page. Numbers come from the generated reports in `docs/research/results*.md`, from `summary.json` files, from configs, or from docs. Many reports carry a **Stale** warning. This page repeats the warning next to the numbers it affects.

---

## 1. What Kai is

Kai is a research system for sensors. The sensor sits at the "edge", a small device near the machine. It sends data to the "cloud", a bigger computer that makes the final decision. For each short slice of signal, called a **window**, the edge must choose what to send. It can send the raw samples, a lossless-compressed copy, a lossy-compressed copy, a handful of engineered numbers, or a tiny learned code. Kai makes that choice per window. It first uses a statistical test to find the choices that are "safe", meaning that, on average, at most an α share of offered windows get a different decision than f_raw would give. It then picks the cheapest safe choice. The method is called **certify-then-optimize**. The repository holds the runtime, a benchmark ("Kai-Bench"), a simulator and the experiment scripts. The paper is not finished.

Sources: PRD §0 (`PRD.md`).

## 2. Where we are right now (2026-11-12)

Taken from the run logs (`~/.cache/kai/logs/night1111.log`, `next.log`) and the experiment folders.

**Done.**
- Paderborn: the leave-bearings-out folds were rebuilt. E1, E2, E3, E5, E5pi, E8 and E10 ran, and the report exists (11-11).
- Icentia11k: E1, E2, E3, E5, E8 and E10 ran, and the report exists (11-12).
- A reduced E3k (k = 1, 10, 100; one fold; exploratory) ran on Paderborn, Sleep-EDF and Icentia11k. It checks whether Kai ever beats running the reference model on the edge.

**Invalid.** The HAR E3k used a stale HAR E1. It is invalid until rerun.

**Queued.**
- HAR full rerun, then E3k and report (about 2.3 h).
- Paderborn price presets, then E4, E7 and report (about 6 h).
- Speech Commands, three variants one at a time: raw, log-mel, wav2vec2.
- Paderborn L2 folds, then E6.
- D: the 400 MHz slow-edge profile (needs sudo).
- HMC download, then folds, then runs (about 8 h). This waits until its pre-registration is frozen.
- SHHS, when access arrives.

**Settled 2026-11-29.** HMC pre-registration: k = 10, S-H3′ thresholds as drafted.

**What the results have shown so far.**
- The reference model is good enough on every dataset (gate G1 met on all eight reported datasets).
- H1, H3, H4 and H6 failed on every report. They stay failed.
- H5 (a mixed menu beats a single family) meets its rule on Sleep-EDF and Icentia11k, and on some older or exploratory runs.
- Running the reference model on the edge (`b14`) beats Kai in the exploratory comparisons. In the reduced E3k it was never beaten up to k = 10 on Paderborn and k = 100 on Sleep-EDF and Icentia11k.
- The expected-risk guarantee works as an expectation. It does not pass the pre-registered threshold test, for reasons given in section 11.

Long jobs run with `systemd-run --user`, with `notify-send` per stage. Progress is shown by `scripts/status.sh`.

Sources: the project owner's status list; sections 11.1 to 11.6 below; CLAUDE.md.

## 3. The problem and why it matters

A factory sensor can sample at 64,000 values per second. Sending all of it over a mobile network is expensive and slow. Sending too little makes the cloud model decide differently than it would from the full signal. Every choice costs something, and the cost has four parts.

- **Bytes.** How much is sent. It matters on metered links. A 28-byte frame header is added to every message.
- **Energy (J).** CPU work on the edge plus radio energy per bit. It matters for battery nodes. Energy is modelled, never measured, in every result so far.
- **Time (ms).** Encode time on the edge, waiting in the queue, transmission, decode and model time in the cloud.
- **Deadline.** A window that arrives after its deadline D is late. Lateness is priced. It is also reported as an "SLO violation".

Existing work tunes the compression of one family, or switches between two modes. Kai uses a mixed menu and adds a statistical certificate.

Why a guarantee at all? The cloud has a reference model called `f_raw`, trained on raw data. If a cheap payload makes the cloud decide differently from `f_raw`, the system lost information that mattered. So the certificate bounds how often the chosen payload makes the cloud disagree with `f_raw`. Without a bound, "send fewer bytes" is a guess.

A warning comes with this. **Decision agreement with `f_raw` is not label accuracy.** Where `f_raw` is wrong, a payload that agrees with it is wrong too. **Macro-F1 is not accuracy** either. Macro-F1 is the average of per-class F1 scores, so each class counts equally.

Sources: PRD §0, §5.6, §6.1, §6.2; `src/kai/contracts/schemas.py` (`EnergyModel`); `docs/research/hypotheses.md`; `docs/theory/limitations.md` §5; CLAUDE.md.

## 4. The idea: certify, then optimize

The idea has two steps.

**Step 1, certify.** A statistical test finds a **safe set** for each window. The safe set always contains raw. It also contains every other representation that the test believes will agree with `f_raw`.

**Step 2, optimize.** Any cost-aware rule picks the cheapest member of the safe set. The guarantee covers every member. So the picking rule can be as clever as you like without breaking it.

The guarantee is on *expected* disagreement with the raw-data model, for certified decisions, under stated assumptions. Section 7 says what those assumptions are.

### 4.1 The pieces of the certificate

- **Representation.** A payload format: an edge encoder plus a cloud head. The ordered list of them is the **menu**. Column 0 is always raw. Section 5 describes each one.
- **Disagreement loss** `d_r(x)`. It is 1 if the cloud's decision from representation r differs from `f_raw`'s decision, else 0. The average of this is "risk".
- **Probe** `φ(x)`. 20 cheap features computed for every window (one FFT plus time statistics). It uses numpy only.
- **Sufficiency predictor** `ĝ_r(φ)`. A small network per representation. It estimates `P(d_r = 1 | φ)`, the chance that representation r will disagree with `f_raw`. It is trained only on the `ptrain` partition. A weak predictor makes the safe set small and saves nothing. It does not break the bound.
- **Safe set** `S_λ(x)` = `{raw} ∪ {r : ĝ_r(φ(x)) ≤ λ}`. Raw is always a member.
- **λ̂** (lambda hat). The calibrated threshold. A value of −1 means "raw only".
- **Safe-set loss.** 1 if *any* member of the safe set disagrees with `f_raw` on that window.
- **α** (alpha). The target risk. The runs use α ∈ {0.02, 0.05, 0.10}.
- **δ** (delta). The failure probability for the high-probability variant V1. It is set to 0.1.

### 4.2 The certificate variants

- **CRC / V0.** Conformal Risk Control. From calibration windows it picks the largest λ̂ with `(n·R̂ + 1)/(n + 1) ≤ α`. It bounds the *expected* safe-set risk, and holds for any policy that stays inside the safe set. Under exchangeable units, the bound is per offered window: E[d_π·1{certified}] ≤ α. It does not bound the disagreement rate among certified decisions (`docs/theory/proposition1.md`).
- **LTT / V1.** Learn-then-Test. It uses an exact binomial test with fixed-sequence testing to bound risk with probability ≥ 1−δ. The binomial model assumes independent windows, so its p-values are optimistic. `V1` is a single threshold. `v1_per_rep` has one threshold per representation.
- **V2.** CRC calibrated for one specific policy. It is valid only for that policy and state distribution.
- **ACI.** Adaptive Conformal Inference. With small probability `p_audit` (0.02) the edge also sends raw. The cloud sees whether the choice agreed, and ACI moves the working level. It tracks realised risk and has no finite-sample guarantee.
- **Drift monitor.** A per-feature two-sample KS test (Bonferroni-corrected). It switches the runtime to raw-only if recent windows stop looking like the calibration windows.
- **Cascade.** An exploratory selector (ADR 0011). It skips the probe on windows that a certified static safe set already serves. It refuses the drift monitor and ACI.
- **`v0_static`.** V0 with constant scores. One safe set for all windows, with no probe and no predictor.
- **`v0_group`.** V0 with one sample per unit ("group CRC", ADR 0020). Exploratory.

### 4.3 What a decision can end as

When Kai picks a payload, the decision lands on a "degradation ladder" with four outcomes.

- **certified.** A representation inside the safe set was sent. Only these decisions are covered by the guarantee. Under exchangeable units, the bound is per offered window: E[d_π·1{certified}] ≤ α. It does not bound the disagreement rate among certified decisions (`docs/theory/proposition1.md`).
- **deferred.** Nothing safe met the deadline under `fidelity_first`, so the window is cached and sent later. This is outside the certificate.
- **uncertified.** Under `liveness_first`, the cheapest deadline-feasible representation was sent even though it is outside the safe set.
- **dropped.** The buffer was full and policy allowed discarding.

`uncertified_rate`, `deferred_rate` and `dropped_rate` are reported as first-class metrics. A missed deadline is an **SLO event** (service-level objective event). It is reported separately and is never counted as risk. The SLO figure is the fraction of windows not delivered within the deadline, summed over cells.

**Missions** pick the ladder behaviour. `fidelity_first` defers rather than send something unsafe. `liveness_first` sends something on time even if uncertified. `certified_late` (ADR 0025, exploratory) sends the cheapest safe option even if late. The default is `fidelity_first`.

Sources: `PRD.md` §5.3, §6.2; `src/kai/certify/{probe,predictor,fit,crc,ltt,aci,drift}.py`; `src/kai/select/base.py: ladder`; `bench/calibrate.py: static_safe_set`; `configs/config.yaml`; `docs/theory/proposition1.md`; `docs/theory/limitations.md` §1, §2, §3, §4, §5; `docs/research/hypotheses.md`; ADR 0011, 0020, 0025.

## 5. How it works, end to end

The system has four places: the lab, the edge, the link and the cloud. The lab is offline and may use torch. The edge and the cloud run what the lab exports.

### 5.1 The big picture

```mermaid
flowchart LR
  subgraph LAB["LAB plane (offline, torch allowed)"]
    D["raw data"] --> W["windows (int16)"]
    W --> S["leave-units-out splits"]
    S --> T["train f_raw, encoders, heads"]
    T --> P["fit predictor on ptrain"]
    P --> C["calibrate lambda on calib"]
    C --> B["calibration bundle (hashed)"]
  end
  subgraph EDGE["EDGE plane (numpy + onnxruntime only, NO torch)"]
    A["window arrives"] --> PR["probe phi(x)"]
    PR --> G["predictor g(phi)"]
    G --> SS["safe set"]
    SS --> SEL["selector picks ONE rep"]
    SEL --> ENC["encode only that rep"]
  end
  subgraph LINK["LINK"]
    L["uplink: simulator (DES), loopback sockets, or Docker + tc netem"]
  end
  subgraph CLOUD["CLOUD plane"]
    F["decode, check contract hash"] --> H["head per rep, or f_raw"]
    H --> R["reply and telemetry"]
  end
  B -. "signed bundle" .-> EDGE
  B -. "heads and f_raw" .-> CLOUD
  ENC --> L --> F
  R -. "audit feedback (ACI)" .-> SS
```

**The edge rule.** `kai.edge` and `kai.contracts` never import torch, sklearn, pandas, scipy or lightgbm. They use numpy and onnxruntime only. That is why learned encoders are exported to ONNX, and why the probe, predictor and certifier are plain numpy. It keeps the edge small and the timing honest.

**Select-then-encode.** Only the probe, predictor and selector run for every window. Exactly one encoder runs. All three overheads are charged to the same latency and energy budget.

### 5.2 Step 1: data and windows

A dataset is fetched by `scripts/download_*.py`. `scripts/prepare_*.py` then builds a `WindowSet` (`.npz`) of non-overlapping windows of `window_n` samples. Each window is int16 with a fixed full scale, so "raw" is what an ADC would deliver. Example: Paderborn `vibration_1` is quantised once to int16. Window defaults come from the prepare scripts (section 10).

A **window** `x` is a fixed number of consecutive int16 samples of one sensor channel. A **unit** is the physical thing a window comes from: a bearing, a patient, a speaker, a subject. The code still calls it `bearing_id` in every dataset. Splits leave whole units out.

### 5.3 Step 2: splits that cannot leak

`make_l1_splits` stratifies by class and gives each unit exactly one test fold per repeat. The rest is divided into four partitions.

- **train.** Trains `f_raw`, the learned encoders and the cloud heads.
- **ptrain.** Trains the sufficiency predictor. It is also used to choose `f_raw` per fold (ADR 0028 §7).
- **calib.** Calibrates λ̂ only. It never selects models.
- **test.** Read once. Reported results only.

Default fractions are `f_calib` = 0.25 and `f_ptrain` = 0.25 of the non-test units. Test and calibration windows do not overlap (hop = N).

A **fold** is one such assignment. The **L1** rule is leave-units-out: no unit appears in two partitions. L0 (random-window splits) is forbidden, and a script guards it (`scripts/check_no_l0_splits.py`). **L2** is L1 plus holding one operating condition out (`make_l2_splits`). E6 uses it. A test asserts no unit is in two partitions.

### 5.4 Step 3: training the models

This happens in `kai folds` (`tasks/pipeline.py: run_fold`). For each fold, using only that fold's `train` windows unless noted:

1. **Choose and train `f_raw`.** `f_raw` is the cloud's reference model, trained on raw windows. Examples: EnvNet (envelope-spectrum features plus a linear model) for Paderborn, a waveform CNN for several other datasets. When a dataset lists candidates, each is trained on `train`. The one with the best macro-F1 on that fold's `ptrain` units wins. Ties go to the smaller model. `calib` and `test` never take part (`choose_f_raw`). For wav2vec2 on Speech Commands, it replaces the incumbent only if a unit-bootstrap 95 % lower bound on the `ptrain` macro-F1 difference is above 0.
2. **Export to ONNX.** Decisions come from the exported model, so what is certified is exactly what the cloud runs.
3. **Train the learned representations:** the autoencoder r5, the bottleneck r6 and the VQ-VAE r7. Their int8 scale was changed by ADR 0028 fix 15 to use a seeded sample of all train windows.
4. **Fit the cloud heads.** They reproduce `f_raw`'s *decision* (distillation, ADR 0004). Each head gets an equal Optuna budget (`tasks/heads.py`).
5. **Write the Disagreement Table** for all windows. It has one row per window and one column per representation: decision, `d_r`, correctness, payload bytes (`kai.tasks.pipeline.Table`). `ptrain`, `calib` and `test` windows see models that never saw their units.

**Label fidelity** is the macro-F1 of a decision against ground truth. It is reported next to agreement and never certified.

**CPU versus GPU.** Training takes `--device auto|cpu|cuda`. CPU torch is the default build (ADR 0003). `auto` uses CUDA only if the installed torch has it. A code comment says the small networks run about 4× faster on the CPU than on the RTX 2050, so they follow the fold's device. wav2vec2 always trains and infers on the GPU (ADR 0028 §8). Only the main session runs GPU jobs (4 GB card).

### 5.5 Step 4: the menu of representations

The menu is fixed in `MENU_ORDER` (`src/kai/reps/registry.py`). The names r8 and r9 are skipped. The log-mel family took the number 10.

- **r0_raw.** The int16 window as the sensor delivered it. It is the reference and always in the safe set.
- **r1_lossless.** Delta coding, byte shuffling, then zstd. It is bit-exact, so it never disagrees with raw.
- **r2a_wavelet, r2b_wavelet.** A db4 wavelet transform, quantised so the relative L2 error stays below ε = 1 % and 5 %, then zstd. Lossy but waveform-preserving.
- **r2c_wavelet, r2d_wavelet.** The same codec at ε = 15 % and 30 %. Opt-in and exploratory (ADR 0016).
- **r3_spectral.** Envelope-spectrum and raw-spectrum band energies plus time statistics, in float16.
- **r4_summary.** Ten time statistics plus spectral centroid and entropy, float16, 24 bytes.
- **r5_ae.** A learned latent code from a 1-D convolutional autoencoder. It is task-agnostic and runs as ONNX, with no torch.
- **r6_bottleneck.** A task-aware learned code, 16 values as int8. For Paderborn it is `f_raw`'s fixed front-end plus a learned projection, so the edge runs the reference model's feature extraction.
- **r7_vq.** A discrete code from a VQ-VAE (a learned dictionary of code indices), 16 bytes.
- **r10a_logmel, r10b_logmel.** Coarse log-mel spectrogram grids (16×16 and 12×12) with a small CNN head in the cloud. Audio only. Exploratory (ADR 0018).

Not built: R8 (JEPA-style predictive latent) and R9 (MiniRocket features). See ADR 0009. The E1 reports profile 9 representations (11 with log-mel).

Payload sizes at Paderborn: raw 8,192 B (4,096 int16 samples), r6 and r7 16 B, r4 24 B, r5 32 B, r3 128 B.

### 5.6 Step 5: predictor, calibration and bundle

In `bench/calibrate.py`, `score` fits ĝ on `ptrain` only. `calibrate` computes λ̂ per α and per variant on `calib`. Then `kai bundle` (`bench/bundle.py`) packs the predictor, the λ̂ table, the profiles, the ONNX encoders, the lockfile hash and the git sha, all hashed. A bundle is immutable and hash-verified. A new calibration means a new bundle id. `load_bundle` refuses a bundle whose hashes do not match.

### 5.7 Step 6: choosing what to send

Kai prices every safe option and takes the cheapest feasible one.

`cost(r | z) = p_byte·(S_r+28) + p_J·E_r + p_cpu·t_edge,r + p_late·max(0, L_r − D)`

Here `S_r` is the bytes plus the 28-byte header, `E_r` is energy in joules, `t_edge,r` is edge CPU time in ms, and `L_r` is lateness in ms. The prices come from four presets in `configs/profile/`, each a one-line YAML. Prices are (p_byte, p_j, p_cpu_ms, p_late_ms).

- `metered_cellular` (default): pay-per-MB private LTE/5G. 1.0, 0.0, 0.0, 100.0.
- `battery_node`: solar or battery sensor. 0.0, 1.0, 0.0, 0.001.
- `wired_gateway`: plant Ethernet, shared edge CPU. 1e-4, 0.0, 1.0, 10.0.
- `deadline_critical`: closed-loop alarm path. 1e-3, 0.0, 0.1, 1000.0.

Energy is modelled as `P_cpu·t_edge + e_bit·bits`. The default constants are `p_cpu_w` 1.0 and `e_bit_j` 2.0e-7. The realised cost of a run caps the lateness of an undelivered window at 10·D (`late_cap_factor`).

The selectors live in `src/kai/select/policies.py`.

- **S0** static (`Static`).
- **S1** greedy-safe (`GreedySafe`): the cheapest option inside the safe set that is feasible now.
- **S2** MPC-safe (`MpcSafe`): looks a few windows ahead.
- The **oracle**.

`kai_s1_v0` is S1 with the V0 certificate. This is the **pre-registered Kai**. It stays as registered (ADR 0025). The variants are all exploratory unless noted.

- `kai_s1_v1`, `kai_s1_v1_per_rep`, `kai_s1_v2`, `kai_s2_v0`, `kai_s1_cascade`, `kai_s1_v0_static`, `kai_s1_v0_group`.
- `kai_s1_v0_live` (liveness mission).
- `kai_s1_auto`: the static set if the predictor's cross-validated AUC is below 0.55, otherwise V0 (ADR 0022 §2).
- ADR 0025 variants: `kai_s1_v0_late` (send late instead of defer), `kai_s1_v0_lldefer` (defer the lossless copy), latent-score variants (`_latent`, `_zsel`), and combinations (`_abc`, `_ab_zsel`).
- ADR 0026 variants: a head-committee sufficiency score (`_committee`, `_late_committee`) and `_dec` variants that send the committee's 1-byte decision. The `_dec` variant is a certified edge-or-cloud cascade.
- `kai_s1_v0_classical` (ADR 0028 §3 A): the menu restricted to r0 to r4, so no model file on the edge.

### 5.8 Baselines B1 to B14

Kai is compared to these. B9 to B11 and B13 are adaptations, not the original authors' code.

- **B1** `b1_raw`: always send raw. It needs no safe set. It is the reference.
- **B2** `b2_compress`: always send r2a_wavelet.
- **B3** `b3_features`: always send r3_spectral.
- **B4** `b4_best_single`: the cheapest representation whose *marginal* calibration disagreement passes the CRC-style bound. Fixed per run. **Uncertified.** The check is valid for one representation named before calibration. B4 applies it to all, which is multiple testing (ADR 0022 §2).
- **B5** `b5_context_blind`: the smallest member of Kai's per-window safe set. It ignores bandwidth, queue and load.
- **B6** `kai_s1_v0` and friends: Kai itself. Certified per V0.
- **B7** `oracle`: knows each window's true `d_r` and the future link. An upper bound, never deployed.
- **B8** `b8_profile_table`: the "obvious engineer's" lookup. Bandwidth bin × load gives the best representation. No predictor. **Uncertified**, same screening issue as B4.
- **B9** `b9_adaptive_threshold`: drift-driven data reduction inside one codec family, after Zhang et al. 2023. A conceptual re-implementation.
- **B10** `b10_two_mode`: switches between a semantic mode (r6) and a traditional mode (r1) at the break-even bandwidth, after Qu et al. 2026. Conceptual.
- **B11** `b11_cms`: state-aware choice among representations whose marginal risk is certified offline (Bonferroni-corrected binomial), after Kalør and Ohtsuki 2025. Conceptual. The code reports "membership" and reserves the word "certified" for Kai.
- **B12**: an RL selector. **Not built** (ADR 0009).
- **B13** `b13_adaedge`: lossless first, then an ε-greedy bandit over lossy options, after the AdaEdge paper (2024). Best effort.
- **B14** `b14_edge_inference`: run `f_raw` on the edge and send 1 byte. Disagreement is 0 by construction. Added by ADR 0026. Exploratory.

### 5.9 Step 7: the link

The link is simulated or real. The discrete-event simulator (DES, SimPy) runs the edge CPU and the uplink as two FIFO stages. It checks `offered = delivered + backlog + dropped` (`link/des.py`). The scenario grid has 1,296 cells: 5 static bandwidths plus 7 traces (12 in all), 4 deadlines, 3 loads, 3 sensor counts and 3 α values. The product 12×4×3×3×3 is computed here. The trace list mixes synthetic and measured 4G logs.

Real runs come in two forms. E4 and E7 use the edge runtime over loopback sockets with a token-bucket pacer (`bench/realrun.py`). E7d uses Docker containers with `tc netem` (`make docker-loop`). A Raspberry Pi run is still owed.

### 5.10 Step 8: the cloud

The cloud server decodes the frame and checks the contract hash. It replies `NEEDS_BUNDLE` for an unknown hash. It then runs the head for that representation, or `f_raw` for raw. The head zoo uses ONNX and LightGBM, with no torch. It replies with the decision and telemetry. The audit replies feed ACI.

### 5.11 The offline pipeline

```mermaid
flowchart TD
  RAW["scripts/download_*.py, prepare_*.py"] --> WS["WindowSet .npz"]
  WS --> SPL["split manifest L1 (and L2)"]
  SPL --> FOLD["kai folds: one directory per fold"]
  FOLD --> TAB["Disagreement Table + models + f_raw.onnx"]
  TAB --> E1["E1 profile (timings, sizes, G1)"]
  TAB --> E2["E2 certificate (V0, V1, V2)"]
  E1 --> GRID["E3, E5 and variants: DES over scenario grid"]
  E2 --> GRID
  TAB --> BUN["kai bundle"]
  BUN --> REAL["E4, E7 loopback; E7d Docker"]
  GRID --> REP["scripts/report.py -> docs/research/results*.md"]
  REAL --> REP
  E2 --> REP
```

### 5.12 The command line

- `uv run --no-sync kai folds [--repeats --folds --level --f-raw --device --stale --force …]` trains models and builds the Disagreement Table for every fold. `--stale` retrains only folds of another recipe or windows. `--extra-wavelets` and `--logmel` add the exploratory reps.
- `kai synth` writes the synthetic fixture for smoke tests and the CI mini-paper. It is never used for reported results.
- `kai exp <name> [key=value]` runs one experiment and prints its summary. Overrides are `dataset=<har|speechcmd|sleepedf>`, `reuse=true` (re-analyse stored rows), `max_folds=`, `k_grid=` and `profile=<preset>`. Transfer runs need `KAI_WORK=transfer/<name>`.
- `kai bundle`, `kai replay`, `kai cloud`, `kai edge` build a bundle from a fold, export test windows, run the cloud server, and run the edge against it (Docker, Raspberry Pi).
- `uv run --no-sync python scripts/report.py --out docs/research/<file>.md --dataset "<name>"` regenerates the results report from the run registry and the `summary.json` files (same `KAI_WORK`). It lists summaries older than E1 as stale (ADR 0028 §8).

Always use `uv run --no-sync …`. A plain `uv run` may re-sync and swap the torch build.

Sources: `PRD.md` §5.1 to §5.6, §8.3, §9.1; `src/kai/edge/runtime.py`; `src/kai/cloud/server.py`; `src/kai/cli.py`; `src/kai/data/{pu,splits}.py`; `src/kai/tasks/{pipeline,heads}.py`; `src/kai/reps/{registry,classical,latent}.py`; `bench/{calibrate,bundle,realrun}.py`; `src/kai/select/{baselines,policies}.py`; `src/kai/link/des.py`; `configs/{config.yaml,scenario/grid.yaml,profile/*.yaml}`; `docs/glossary.md`; `docs/research/baselines-repro.md`; `docs/research/hypotheses.md`; `docs/research/results.md`, `results-speechcmd-logmel.md`; `docs/theory/limitations.md` §6; ADR 0003, 0004, 0009, 0016, 0018, 0022, 0025, 0026, 0028; CLAUDE.md.

## 6. The codebase: a short tour

Everything lives in `src/kai`. Each package has one job.

- **`contracts`** holds schemas, the representation Protocol, the wire frame and the `WindowSet`. No heavy libraries. Key files: `frame.py` (`pack`, `unpack`; 28-byte overhead), `representation.py` (`contract_hash_of`), `schemas.py` (`Prices`, `EnergyModel`, `SplitManifest`, `BundleManifest`), `windows.py`.
- **`data`** holds loaders and leakage-safe splits: `pu.py`, `sleepedf.py`, `icentia.py`, `har.py`, `speechcmd.py`, `hmc.py`, `hust.py`, `uored.py`, `ptbxl.py`, `synthetic.py`, and `splits.py` (`make_l1_splits`, `make_l2_splits`).
- **`reps`** holds the menu r0 to r10: `registry.py` (`MENU_ORDER`, `classical_menu`), `classical.py`, `latent.py`, `logmel.py`, `features.py`.
- **`tasks`** holds `f_raw`, cloud heads and training. Lab only. `models.py` (`EnvNet`, `SpecNet`, `RawNet`, `Bottleneck`, `VQVAE`, `LogMelNet`, `W2VClassifier`), `train.py`, `heads.py` (Optuna head search with equal budget), `pipeline.py` (`run_fold`, `choose_f_raw`, `Table`).
- **`certify`** holds the probe, predictor, CRC, LTT, ACI and drift: `crc.py` (`crc_threshold`, `group_crc_threshold`), `ltt.py`, `aci.py`, `drift.py`, `probe.py`, `predictor.py` (numpy, edge-safe), `fit.py` (sklearn, lab), `runtime.py` (`Certifier`).
- **`select`** holds the cost model, policies, baselines and the ladder: `cost.py` (`CostModel`, `State`), `base.py` (`ladder`), `policies.py` (`GreedySafe`, `MpcSafe`, `CascadeSafe`, `Oracle`), `baselines.py`.
- **`link`** holds framing, the discrete-event simulator and traces: `des.py` (`simulate`, SimPy), `framing.py`, `traces.py` (`HarmonicMeanEstimator`, `markov_bursty`, `cellular`).
- **`edge`** is the edge runtime loop, with no torch: `runtime.py` (`Edge`, `build_selector`, `build_certifier`), `bundle.py` (`load_bundle`).
- **`cloud`** is the cloud server and head zoo: `server.py` (`CloudServer`), `heads.py` (`HeadZoo`, ONNX and LightGBM).
- **`profile`** does timing and memory measurement: `profiler.py` (`profile_menu`, `time_ms`, `fit_load_exponent`, `pin_process`), `memory.py`.
- **`bench`** holds experiments and glue: `experiments.py` (E1 to E10), `evaluate.py` (scenario cells, policy zoo, metrics), `calibrate.py`, `bundle.py` (`build_bundle`), `realrun.py`, `registry.py` (run registry), `config.py`.
- **`analysis`** holds statistics, phase theory and figures: `stats.py` (`bca_ci`, `block_bootstrap_ci`, `one_sided_p`, `nb_corrected_one_sided_p`, `holm`), `phase.py` (`break_even_bps`, `latency_envelope`), `plots.py`.

Rules that shape the code:

- Units appear in names: `payload_bytes`, `t_enc_ms`, `energy_j`. Random numbers: pass an `np.random.Generator`, no global seeds.
- Timing uses `time.perf_counter_ns`, warm-up, median and MAD. Never single-shot.
- A change in `contracts/` or `certify/` needs a test and an ADR. `mypy --strict` covers `contracts/ certify/ select/`, with coverage ≥ 85 % there.
- Edge-side codecs avoid multi-threaded BLAS (ADR 0017).
- Layout is checked with `uv run --no-sync lint-imports`. The usual checks are `uv run --no-sync nox -s lint types tests`.

Sources: `src/kai/*` file names as listed; CLAUDE.md; ADR 0017; PRD §5.4.

## 7. How we prove it: methodology and statistics

### 7.1 Pre-registration

The hypotheses H1 to H7 were **frozen on 10 Oct 2026**, before any E2 to E8 evaluation on the Paderborn data. Amendments need an ADR with a date and a reason. They are never allowed after seeing test results for that hypothesis.

Each tested hypothesis is a **one-sided t-test over folds** against its threshold. The fold is the replication unit. **Holm–Bonferroni**, a step-down correction for testing several hypotheses at once, is applied across all eight rows (H1, H2a, H2b, H3 to H7). It is used within each dataset's report, never across datasets. H2b, H4, H6 and H7 have no replication unit in this pass, so they are descriptive and enter the family with p = 1 (ADR 0007).

A hypothesis is **supported** only if its threshold is met **and** Holm rejects the null (`hypotheses.md` log, 2026-10-14).

### 7.2 How we guard against fooling ourselves

- Every candidate model is recorded, losers included. Hyper-parameters are tuned only by inner cross-validation on training units.
- `test` is read once. `calib` never selects models; `ptrain` chooses `f_raw` per fold (ADR 0028 §7), and `calib` and `test` take no part, so the certificate's validity is unchanged.
- Repeats share test units, so p-values are optimistic.
- Confidence intervals come in two kinds. The **BCa CI** (bias-corrected and accelerated bootstrap) is over folds. It under-covers with about 5 folds. The **block bootstrap** resamples whole units, because windows inside a unit are dependent.
- The **N–B correction** (Nadeau–Bengio) is a corrected resampled t-test that widens the variance because folds share training data. It is used only as a sensitivity column and is exploratory (ADR 0024).
- Timing is always median plus **MAD** (median absolute deviation), with warm-up.
- **Gate G1** ("diversity") needs `f_raw` to be well above a majority-class baseline. The threshold, macro-F1 ≥ 0.40, is fixed in ADR 0004.

### 7.3 What the certificate guarantees, and what it does not

- The certificate covers **certified decisions only**. Deadline misses are **SLO events**, not certificate failures.
- CRC / V0 / cascade bound the **expected** risk, under **exchangeable units**. This is **never per fold**. "Folds within α" is descriptive only. Even with exact exchangeability, about 47 % of folds can exceed α (ADR 0020).
- The formal guarantee is for a test window exchangeable with the calibration windows. Windows from one unit are autocorrelated, and a new unit may be shifted. On Paderborn a fold has about five calibration bearings, so at machine level the sample is tiny.
- A drift monitor detects covariate shift in φ, not a change in `P(d | φ)`. ACI has no finite-sample guarantee.
- **B4 and B8 screen representations marginally on calib. That gives no guarantee (multiple testing). They are uncertified.**
- Proposition 1 was corrected after an automated review (ADR 0007). A check by a human other than the author is **still owed**.
- Energy is modelled. Cellular traces 3G/4G/5G are synthetic. Edge timings come from a development laptop, not a Raspberry Pi.

### 7.4 Exploratory versus confirmatory

- **Confirmatory** means decided and written down before the data were seen. The pre-registered H1 to H7 on Paderborn count. The S-H3′, S-H2a and S-H5 text for SHHS counts once it is run on SHHS. The HMC text counts only after it is frozen (section 8).
- **Exploratory** means anything added after seeing results. CLAUDE.md names cascade, static set, group CRC, log-mel and the ADR 0022 fixes. This page also treats ADR 0024 to 0028 additions as exploratory, as each ADR says.
- The six earlier datasets are exploratory for S-H3′, S-H2a and S-H5. The policy, edge setting and thresholds were chosen after their results were seen.
- **A re-measurement never replaces a pre-registered verdict of record.**

Sources: `docs/research/hypotheses.md` (including the SHHS section and the 2026-10-14 log); `docs/research/results.md` ("Multiple testing", E2 notes); `src/kai/analysis/stats.py`; `docs/theory/limitations.md` §1, §2, §6; `docs/theory/proposition1.md`; ADR 0004, 0007, 0020, 0024; CLAUDE.md.

## 8. The hypotheses

### 8.1 In plain words

Seven were frozen on 10 Oct 2026.

- **H1, diversity.** The best possible chooser (the oracle) should use many representations, and no single one should come close to it.
- **H2a, certificate in expectation.** Kai's V0 should keep safe-set risk at or below α on held-out units.
- **H2b, certificate PAC.** The high-probability variant V1 should hold in most folds.
- **H3, adaptation value.** Kai should be at least 20 % cheaper than the best single representation, and at least 30 % better on deadline misses than a context-blind selector.
- **H4, encode cost matters.** A planner that thinks encoding is free should choose differently under load and miss more deadlines.
- **H5, heterogeneity pays.** The full menu should beat the best controller that stays inside one family.
- **H6, theory predicts reality.** Closed-form break-even bandwidths should locate the boundaries measured on real sockets.
- **H7, sim-to-real.** The simulator should reproduce the real runtime.

"Fold" is one leave-units-out assignment. It is the unit of replication for the hypothesis tests. The CIs are BCa over folds or a block bootstrap over units. A negative H1 (b) figure means best-single is cheaper than the oracle.

### 8.2 The table

| ID | Statement | Metric and test | Threshold |
|---|---|---|---|
| **H1** Diversity | The oracle uses several representations, and no single one is close to it. | (a) number of representations that are the oracle's most-used choice in ≥ 10 % of (fold, cell) pairs; (b) `total_B4 / total_oracle − 1`, mean over folds | (a) ≥ 3 and (b) ≥ 0.25 |
| **H2a** Certificate, expected | V0 (CRC) controls safe-set risk on held-out units. | Safe-set risk per fold at α ∈ {0.02, 0.05, 0.10}; mean over folds; 95 % bearing-block bootstrap CI on the pooled test windows | mean ≤ α and CI upper bound ≤ α + 0.01 for every α |
| **H2b** Certificate, PAC | V1 (single-threshold LTT, δ = 0.1) holds in most folds. | Fraction of folds with safe-set risk ≤ α | ≥ 0.90 for every α |
| **H3** Adaptation value | Kai (S1 greedy-safe, V0) is cheaper than the best single representation and more reliable than a context-blind selector. | (a) `1 − total_Kai / total_B4` over the full grid; (b) `1 − SLO_Kai / SLO_B5` on bursty-trace cells | (a) ≥ 0.20 and (b) ≥ 0.30 |
| **H4** Encode cost matters | A planner that believes encoding is free chooses differently under load and misses more deadlines. | At ρ = 0.8 and α = 0.05: (a) share of (fold, cell) pairs whose main representation differs from the "no encode cost" ablation; (b) ablation SLO > Kai SLO | (a) ≥ 0.15 and (b) ablation > Kai |
| **H5** Heterogeneity pays | The full menu beats the best within-family controller. | `1 − total_Kai / min(total_compression-only, total_learned-only)` at α = 0.05, per fold | ≥ 0.10 |
| **H6** Theory predicts reality | Closed-form break-even bandwidths locate the measured phase boundaries. | `\|B*_measured − B*_theory\| / B*_theory` for each matched boundary, from real sockets | every matched boundary ≤ 0.20, and ≥ 1 matched |
| **H7** Sim-to-real | The simulator reproduces the real runtime. | Relative p50 latency gap, and per-window agreement of the chosen representation | p50 within 10 % and agreement ≥ 85 % |

**H2a amendment, exploratory.** ADR 0022 §4 adds a non-inferiority test: mean V0 risk below α + 0.01. The user fixed the margin before it was computed. It is not in the Holm family.

### 8.3 The SHHS confirmatory trio (written 2026-11-10)

SHHS is the same task and modality as Sleep-EDF, so it tests **replication, not generality**. The text was written before any SHHS data were downloaded. The NSRR request was submitted 2026-11-09 and is not yet approved. The 10× edge is a model, not a measured device.

| ID | Statement | Metric and test | Threshold |
|---|---|---|---|
| **S-H3′** Cost on a slow edge | Kai (`kai_s1_v0`) is cheaper than both the best single representation (B4, uncertified) and running `f_raw` on the edge (`b14`). B4 is uncertified; b14 has zero disagreement; Kai is compared at expected risk ≤ α. | (a) `1 − total_Kai / total_B4` and (b) `1 − total_Kai / total_b14` over the full grid at the 10× edge, per fold. One-sided test of each threshold; p = max(p_a, p_b) | (a) ≥ 0.20 and (b) ≥ 0.10 |
| **S-H2a** Certificate | In expectation, under exchangeable participants, V0 keeps mean safe-set risk of certified decisions within α + 0.01 (non-inferiority, ADR 0022; weaker than H2a, which requires ≤ α). | Per-fold risk for each α; one-sided test that the fold mean is below α + 0.01; p = max over α | mean ≤ α + 0.01 for every α |
| **S-H5** Heterogeneity | The full menu beats the best within-family controller. | `1 − total_Kai / min(total_compression-only, total_learned-only)`, E5 at laptop speed, α = 0.05, per fold; one-sided test | ≥ 0.10 |

Protocol: 5 leave-participants-out folds, one repeat, a random 1,000 participants (seeded), Holm over the three hypotheses within SHHS only. The text says threshold (b) = 0.10 was set after the exploratory numbers were seen, and k = 10 was preferred over k = 100 after k = 100 saturated. "Reported, not tested": full H3, `b1_raw`, the ADR 0025/0026 variants, the 1× E3, and the 100× edge.

### 8.4 The HMC draft (not frozen)

**This is a DRAFT. It is not frozen.** It was drafted 2026-11-12. ADR 0028 §4 freezes it after the remaining ADR 0028 runs and **before** HMC is downloaded. HMC must not be downloaded or read before freezing. It uses the same S-H3′, S-H2a and S-H5 tests as SHHS, on the HMC sleep data (151 subjects, one night each). `f_raw` is chosen per outer fold from `wave` and `spec` by `ptrain` macro-F1. S-H3′ is revised to be computed over cells feasible for both policies of each pair.

Items still marked **[OPEN]**:
1. k for S-H3′ and the S-H3′ thresholds: settled 2026-11-29, k = 10, thresholds as drafted.
2. A written statement of what the remaining ADR 0028 runs showed.
3. A `theory-reviewer` pass over every sentence that states a guarantee.

Sources: `docs/research/hypotheses.md` (frozen H1 to H7; "SHHS confirmatory pre-registration"); `docs/research/hmc-prereg-draft.md`; `docs/research/results.md` ("Multiple testing"); ADR 0007, 0022 §4, 0028 §4.

## 9. The experiments

Each experiment writes `experiments/<id>/summary.json` and a run-registry row. E9 (escalation) was never built (ADR 0009).

- **E1, profile.** Size, encode, decode and head time per representation, time versus edge load, label fidelity, and disagreement with raw. It also covers the G1 gate and per-window overheads. Output: `e1/summary.json` and the E1 table in each report.
- **E2, certificate validity.** Held-out risk of V0, V1, V2 (and exploratory variants) across α and folds, with a block-bootstrap CI and an exchangeability control. Feeds H2a and H2b. The H2a non-inferiority line is exploratory.
- **E3, Kai versus baselines.** Kai against B1 to B13 and the oracle across the 1,296-cell grid. Under another price preset it writes `e3_<preset>/`, limited by `max_folds`. Feeds H1 and H3, plus the exploratory ADR 0025/0026 variants. Output: total-cost reductions with CIs, SLO rates, and an edge memory-budget sweep.
- **E3 presets.** E3 under `battery_node`, `wired_gateway` and `deadline_critical`. Exploratory. Output: `e3_<preset>/`.
- **E3s** (`e3s_slow_edge`). E3 with every edge time × k, k ∈ {10, 100}, and CPU power ÷ k so energy per window is unchanged. First 5 folds. ADR 0027. Exploratory, and it motivated S-H3′. Output: `e3_slow10/`, `e3_slow100/`.
- **E3k** (`e3k_crossover`). E3 on a grid of k to find the crossover k\* where Kai beats `b14`. Cells infeasible for a policy (edge utilisation ≥ 1) are excluded. It uses the fixed grid K_GRID, or a subset via `k_grid`. ADR 0028 §3 C. Descriptive, no test, exploratory. Output: `e3_k<k>/`, `e3_kstar/summary.json`.
- **E3d** (`e3d_measured`). E3 with edge times *measured* on a slow edge profile (400 MHz, one pinned core). It needs sudo to set the clock. ADR 0028 §3 D. Exploratory. Output: `e3_slow400/`. **Not run yet.**
- **E4, phase diagram.** Closed-form break-even bandwidths against boundaries measured over real sockets. Feeds H6.
- **E5, mechanism ablations.** No encode cost, no queue awareness, no certificate, no predictor, compression-only, learned-only and more, at α = 0.05. Feeds H4 and H5. Output: cost relative to Kai per ablation.
- **E5pi.** E5 again with edge CPU times × 8, a *modelled* Pi-class edge. Labelled sensitivity. Output: `e5_pi_class/`.
- **E6, drift and condition shift.** L1 versus L2 folds, static λ̂ versus audit-in-the-loop ACI. No registered hypothesis.
- **E7, sim-to-real.** The same bundle, workload and scenario in the DES and over loopback sockets. It measures the relative gap of p50 latency and agreement of the chosen representation. Feeds H7.
- **E7d.** The same comparison against Docker plus `tc netem`. This is the H7 fallback named in the PRD.
- **E8, selector overhead.** Decisions per second on one core (median and MAD over blocks). Feasibility only, no hypothesis. Output: µs per decision per selector.
- **E10, privacy probe.** How well an observer of the uplink can infer operating condition or re-identify a machine. Exploratory, no hypothesis registered. Output: attacker accuracy per representation.

Sources: docstrings in `src/kai/bench/experiments.py`; PRD §9.4; ADR 0009, 0027, 0028; `docs/research/hypotheses.md`.

## 10. The datasets

Paderborn is the primary dataset. The others test whether the method transfers, or confirm it. "Role" follows `docs/research/hypotheses.md` and ADR 0012/0028. Window durations are N divided by the rate, computed here from the stated N and rate.

| Dataset | Signal and unit | Classes | Window and rate | Role and status | Why it helps |
|---|---|---|---|---|---|
| **Paderborn (PU) bearings** | Vibration (`vibration_1`), 64 kHz, 4 operating conditions. Unit = bearing. | 3: healthy, inner race, outer race | 4,096 samples (64 ms). `pu16k.yaml` is a 16,384-sample window-length study. | **Primary** (PRD §8.1). Done: folds rebuilt, E1 to E3, E5, E5pi, E8, E10 and report. | Many physical bearings allow leave-bearings-out. Only six healthy bearings, so machine-level exchangeability rests on few units. |
| **Sleep-EDF (Cassette)** | EEG `Fpz-Cz`, 100 Hz resampled to 102.4 Hz. Unit = subject. | 5: W, N1, N2, N3, REM | 3,072 samples, 30 s (raw 6.14e3 B) | **Transfer**, other sensor domain. Done. | A low-rate biosignal with many subjects. The calibration sample is larger in units. |
| **Icentia11k** | Single-lead ambulatory ECG, 250 Hz. Unit = patient. | 3: N-only, S beat, V beat | 4,096 samples (16.4 s); raw 8.19e3 B | **Transfer**. Done: E1, E2, E3, E5, E8, E10 and report; reduced E3k. | Thousands of patients. Tests the method on rare-event ECG. |
| **HAR (HAPT)** | Smartphone accelerometer magnitude, 50 Hz. Unit = user. | 6 activities | 256 samples (5.12 s); raw 512 B | **Transfer**, sanity check. Needs a full rerun (queued). | A tiny, low-rate signal where most payloads are very small. |
| **Speech Commands v0.02** | 1-s 16 kHz audio. Unit = speaker. `speechcmd_lm` adds log-mel (r10); `speechcmd_w2v` adds a wav2vec2 `f_raw` candidate (ADR 0028 B). | 10 keywords | 16,384 samples; raw 3.28e4 B | **Transfer**. Raw and log-mel have reports (dated 11-10). The w2v variant is queued. | Many speakers. Payloads between "tiny and wrong" and "large and right" were missing, which motivated ADR 0016/0018. |
| **HMC sleep staging v1.1** | EEG `C4-M1`, 256 Hz resampled to 102.4 Hz. Unit = subject. | 5 (W/N1/N2/N3/REM) | 3,072 samples, 30 s | **Confirmatory** (draft pre-registration, not frozen). **Not downloaded.** | A second clinic, montage and scorer for the sleep task. |
| **SHHS (visit 1)** | EEG C4-A1, 125 Hz to 102.4 Hz. Unit = participant. | 5 | 3,072 samples, 30 s | **Confirmatory**, pre-registered 2026-11-10. **Access pending.** A loader is promised before download; this page did not check that it exists. | A larger sleep cohort for replication. |
| HUST bearings | Vibration, 51.2 kHz, three loads. Unit = defect and bearing type. | 3: normal, inner, outer | 4,096 samples (80 ms) | Transfer. Report is old (2026-10-14). | A second bearing set, 3 loads. |
| UORED-VAFCLS | Bearing vibration, 42 kHz, 20 bearings. Unit = bearing. | 3 used | 4,096 samples (97.5 ms) | Transfer. Report is old (2026-10-16). Known confound: fault types come from different bearing models (ADR 0012). | The vibration set with the most healthy machines (20, against 6 in Paderborn). |
| PTB-XL | 12-lead ECG, lead II, 500 Hz. Unit = patient. | 3: NORM, MI, STTC | 4,096 samples (8.2 s) | Transfer. Report is old (2026-10-16). | 10,266 patients, so the guarantee is per patient. |
| Synthetic fixture | Generated by `kai synth`. | n/a | n/a | Smoke tests and the CI mini-paper only. | Catches breakage. Never in reported results. |
| CWRU, NASA C-MAPSS | Mentioned in PRD §8.1. | n/a | n/a | CWRU is a smoke-test option only. C-MAPSS was **not added** (ADR 0012). Neither has a config. | n/a |

Other transfer configs exist for Speech Commands (`speechcmd_w2v.yaml`). The dataset folders under `transfer/` also hold `speechcmd_lm` and `speechcmd_x` (older ADR 0016 menu runs).

Sources: loader docstrings in `src/kai/data/*.py`; `scripts/prepare_*.py`; `configs/dataset/*.yaml`; PRD §8.1, §8.2; `docs/research/hypotheses.md`; `docs/research/hmc-prereg-draft.md`; `docs/research/results*.md` (raw sizes); ADR 0012, 0016, 0018, 0028.

## 11. Results so far

Every number here is copied from a generated report under `docs/research/`. Each report says "Generated by `scripts/report.py` from the run registry". All use the `metered_cellular` preset, laptop timings and modelled energy unless stated.

### 11.1 Which reports are current

| Report | Generated | "Stale:" warning in the report |
|---|---|---|
| `results.md` (Paderborn, 15 folds) | 2026-11-12T05:52:04, git `3d151b6ad9` (uncommitted tree) | `drift_study`, `e3_battery_node`, `e3_deadline_critical`, `e3_slow10`, `e3_slow100`, `e3_wired_gateway`, `e4`, `e6`, `e7`, `e7d` predate E1, so they ran on earlier folds. Rerun them before quoting their numbers. |
| `results-sleepedf.md` (5 folds) | 2026-11-12T05:56:17, git `3d151b6ad9` | `e3_k2`, `e3_k20`, `e3_k3`, `e3_k30`, `e3_k5`, `e3_slow10`, `e3_slow100`, `e4`, `e7` predate E1. Rerun before quoting. |
| `results-icentia.md` (5 folds) | 2026-11-12T05:48:16, git `3d151b6ad9` | `e3_slow10`, `e3_slow100`, `e4`, `e7` predate E1. Rerun before quoting. |
| `results-har.md` (5 folds) | 2026-11-10T05:54:42, git `0bd81ebeeb` | No warning line. It predates the 11-11/12 rebuilds. A full rerun is queued, so treat as **not current**. |
| `results-speechcmd.md` | 2026-11-10T06:01:16, git `0bd81ebeeb` | No warning line. Not rebuilt since. **Not current.** |
| `results-speechcmd-logmel.md` (exploratory ADR 0018) | 2026-11-10T06:09:38, git `0bd81ebeeb` | No warning line. **Not current.** |
| `results-speechcmd-x.md` (exploratory ADR 0016 menu) | 2026-10-31T19:07:37, git `40d602a2bf` | No warning line. Old. |
| `results-hust.md` | 2026-10-14T21:14:02, git `d515920d36` | No warning line. Old. |
| `results-uored.md`, `results-ptbxl.md` | 2026-10-16T02:38:06 and 02:38:33, git `70a9516b1d` | No warning line. Old. |

HUST, UORED, PTB-XL and Speech Commands (x) predate ADR 0021 and ADR 0023. ADR 0023 describes a simulator bug that changes results and has been present since the first commit. Read those older reports as history, not as current evidence.

### 11.2 The reference model is good enough (gate G1)

All datasets met the label-fidelity criterion (macro-F1 ≥ 0.40, ADR 0004). Test macro-F1 of `f_raw` on unseen units, against the majority baseline:

| Dataset | `f_raw` | Test macro-F1 | Majority baseline | G1 | Source |
|---|---|---|---|---|---|
| Paderborn | env | 0.604 | 0.184 | met | `results.md` |
| Sleep-EDF | wave | 0.671 | 0.105 | met | `results-sleepedf.md` |
| Icentia11k | wave | 0.650 | 0.257 | met | `results-icentia.md` |
| HAR | wave | 0.779 | 0.053 | met | `results-har.md` |
| Speech Commands | wave | 0.917 | 0.018 | met | `results-speechcmd.md` |
| HUST | env | 0.636 | 0.167 | met | `results-hust.md` |
| UORED | env | 0.751 | 0.267 | met | `results-uored.md` |
| PTB-XL | wave | 0.673 | 0.261 | met | `results-ptbxl.md` |

### 11.3 The honest headline

**Failed hypotheses stay failed.** On every report below, H1, H3 and H4 are **not supported**, and H6 is not supported on every report that has an H6 line. H3 fails on all datasets, also on HAR where part (a) alone passes. H2b is not supported on every report.

H2a is "not supported" (threshold not met) on Paderborn, HAR, Speech Commands (raw, log-mel, x), HUST and UORED. On Sleep-EDF, Icentia11k and PTB-XL its threshold is met but Holm does not reject, so it is not supported either. H7 is not supported on Speech Commands (all three), HUST, UORED and PTB-XL, and on Paderborn in a stale run (below).

"Not supported" for H2a has two causes. The one-sided test of mean < α cannot reject by design when CRC's expected risk lands at α (`docs/research/results.md:52`). On Paderborn the threshold also fails: the CI upper bound is 0.062 at α = 0.05 and 0.118 at α = 0.10, against ≤ α + 0.01 (`results.md:72,82`). The exploratory non-inferiority test is the more informative reading, and it is listed separately.

### 11.4 Paderborn

`docs/research/results.md`, 2026-11-12, 15 folds. **Stale: the E4, E6, E7 and E7d runs predate E1. Their numbers (H6 and H7 below) must not be read as current.**

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| H1 | not supported | 1 representation at ≥ 10 % (need ≥ 3). B4's total is 52.5 % below the oracle's (H1 (b) = −52.5 %; need ≥ +25 %). A negative H1 (b) figure means best-single is cheaper than the oracle. |
| H2a | not supported | Mean V0 risk 0.0131, 0.0429, 0.0830 at α = 0.02, 0.05, 0.10. Means are ≤ α. The threshold fails on the block-bootstrap CI upper bound. Exploratory non-inferiority (margin 0.01): max p = 0.0507, does not reject at 0.05. |
| H2b | not supported | – |
| H3 | not supported | (a) −336.1 % reduction, CI [−510.7 %, −233.0 %] (need ≥ +20 %). (b) +35.3 % SLO reduction vs B5, CI [+29.0 %, +40.4 %] (need ≥ +30 %). |
| H4 | not supported | Main choice changed in 0.0 % of ρ = 0.8 cells (need ≥ 15 %). |
| H5 | not supported | +5.9 %, CI [+3.2 %, +8.7 %] (need ≥ +10 %). |
| H6 (**stale**) | not supported | 2 boundaries predicted, 19 argmin changes measured, 0 matched. |
| H7 (**stale**, E7) | not supported | Worst p50 gap 11.6 % (need ≤ 10 %). Agreement 100.0 %. E7d (also stale): 1.0 % gap, threshold met (descriptive). |

Exploratory ADR 0026 line in the same report: `b14_edge_inference` is +16.7 % versus best-single, and its total cost is 0.58× that of the best committee variant. Other exploratory Kai variants there are all costlier than best-single (for example `kai_s1_v0_late` −437.3 %).

### 11.5 Sleep-EDF and Icentia11k

**Sleep-EDF** (`results-sleepedf.md`, 2026-11-12, 5 folds). **Stale: `e3_k*`, `e3_slow10`, `e3_slow100`, `e4`, `e7` predate E1.**

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| H1 | not supported | 1 representation (need ≥ 3). Best-single costs +134.2 % more than the oracle. |
| H2a | threshold met, **not significant** | Holm-adjusted p = 0.76. Risk 0.0155, 0.0365, 0.0792. Non-inferiority (exploratory): max p = 0.03, rejects at 0.05. |
| H2b | not supported | – |
| H3 | not supported | (a) −76.2 %, CI [−83.3 %, −69.4 %]. (b) −14.6 %, CI [−16.0 %, −13.6 %]. |
| H4 | not supported | 0.7 % of ρ = 0.8 cells. |
| H5 | **supported** | +20.4 %, CI [+15.8 %, +22.4 %]. Raw p 0.0016, Holm p 0.0128. |
| H6 (**stale**) | not supported | 2 predicted, 8 measured, 2 matched, worst relative error 387.7 %. |
| H7 (**stale**) | threshold met (descriptive) | Worst p50 gap 1.4 %, agreement 100.0 %. |

**Icentia11k** (`results-icentia.md`, 2026-11-12, 5 folds). **Stale: `e3_slow10`, `e3_slow100`, `e4`, `e7` predate E1.**

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| H1 | not supported | 1 representation. Best-single costs +121.2 % more than the oracle. |
| H2a | threshold met, **not significant** | Holm p = 1.00. Risk 0.0187, 0.0469, 0.0953. Non-inferiority (exploratory): max p = 0.0546, does not reject. |
| H2b | not supported | – |
| H3 | not supported | (a) −145.3 %, CI [−149.7 %, −139.8 %]. (b) −88.6 %, CI [−89.7 %, −87.4 %]. |
| H4 | not supported | 0.0 %. |
| H5 | **supported** | +18.0 %, CI [+16.5 %, +19.2 %]. |
| H6 (**stale**) | not supported | 15 measured, 1 matched, worst error 811.0 %. |
| H7 (**stale**) | threshold met (descriptive) | Worst p50 gap 2.5 %, agreement 100.0 %. |

### 11.6 HAR and Speech Commands (not current)

**HAR** (`results-har.md`, 2026-11-10). **Not current; full rerun queued.**

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| H1 | not supported | 2 representations (need ≥ 3). Best-single costs +86.3 % more than the oracle. |
| H2a | not supported | Risk 0.0206, 0.0490, 0.1040. Non-inferiority (exploratory): max p = 0.338. |
| H2b | not supported | – |
| H3 | not supported | (a) +24.4 %, CI [+21.0 %, +30.0 %] (meets +20 %). (b) −1.4 %, CI [−2.5 %, −0.8 %] (fails +30 %). Both are required. |
| H4 | not supported | 0.0 %. |
| H5 | threshold met, not significant | +10.7 %, CI [+7.2 %, +14.9 %], Holm p = 1.00. |
| H6 | not supported | 2 predicted, 11 measured, 2 matched, worst error 3245.2 %. |
| H7 | threshold met (descriptive) | Worst p50 gap 3.3 %, agreement 100.0 %. |

**Speech Commands, raw** (`results-speechcmd.md`, 2026-11-10; not current). H1 not supported (1 representation; +329.8 %). H2a not supported (risk 0.0210, 0.0515, 0.1008; non-inferiority max p = 0.0401, rejects). H3 not supported: (a) +11.4 % [+8.9 %, +14.4 %], (b) −31.5 %. H4 not supported (3.3 %). H5 not supported (+9.3 %). H6 not supported (1 match, worst error 20.2 %, just above 20 %). H7 not supported (gap 12.4 %, agreement 98.7 %).

**Speech Commands, log-mel** (`results-speechcmd-logmel.md`, exploratory ADR 0018, 2026-11-10; not current). H1 not supported (+411.6 %). H2a not supported (non-inferiority max p = 0.0344, rejects). H3 not supported: (a) +17.6 % [+7.1 %, +24.0 %], (b) −6.5 %. H4 not supported (1.4 %). H5 supported (+33.5 % [+32.0 %, +37.2 %]). H6 not supported (8 predicted, 6 measured, 1 matched, worst 31.4 %). H7 not supported (gap 10.2 %, agreement 97.7 %).

### 11.7 Older reports (history only)

- HUST (2026-10-14): H1, H3 (−27.2 %, CI [−53.1 %, +12.8 %]), H4, H6, H7 (11.9 %) not supported. H5 threshold met (+15.1 %), not significant.
- UORED (2026-10-16): H1, H3 (−15.7 %), H6, H7 (13.1 %) not supported. H5 threshold met (+15.2 %), Holm p = 0.68.
- PTB-XL (2026-10-16): H1, H3 (−61.4 %), H6, H7 (23.4 %) not supported. H5 supported (+15.9 %).
- Speech Commands (x) (2026-10-31): H1, H3 (−25.5 %), H5 (+2.2 %), H7 (12.7 %, agreement 80.7 %) not supported.

### 11.8 What these verdicts mean, and do not mean

- **H3 failed everywhere.** Kai (S1, V0) is costlier than the best single representation on Paderborn, Sleep-EDF, Icentia11k, HUST, UORED, PTB-XL and Speech Commands (x). It is cheaper on HAR (+24.4 %, meets the +20 % bar), Speech Commands raw (+11.4 %) and log-mel (+17.6 %). But H3 needs both parts, and the SLO part (b) passes only on Paderborn (+35.3 %), where part (a) fails badly. A negative H3 percentage means Kai costs more than best-single.
- **H1 failed everywhere.** One or two representations dominate the oracle's choices. On Paderborn it is r6 (16 bytes), at 99.54 % of cells in `results.md`. HAR has two.
- **H5 (heterogeneity pays).** H5 meets the pre-registered rule on Sleep-EDF and Icentia11k (current reports), on PTB-XL (old report, history only) and on the exploratory log-mel variant. All transfer results are exploratory. Holm is applied within each dataset. H5 is not supported on Paderborn, Speech Commands raw or Speech Commands (x). On HAR, HUST and UORED the threshold is met but Holm does not reject. The SHHS S-H5 will test it.
- **H2a non-inferiority (exploratory).** It is met at the 0.05 level on Sleep-EDF, Speech Commands raw and Speech Commands log-mel (the last two not current). It is not met on Paderborn (p = 0.0507), Icentia11k (p = 0.0546) or HAR (p = 0.338). These are descriptive, and the fold p-values are optimistic.
- **Edge inference beats Kai in exploratory comparisons.** `b14` is cheaper than best-single by +16.7 % (Paderborn), +87.3 % (Sleep-EDF), +82.1 % (Icentia11k) and +55.0 % (HAR; HAR report not current). These are exploratory (ADR 0026), at laptop speed.
- **H7 and H6.** They compare the simulator with real sockets on the same laptop, never a Raspberry Pi.

### 11.9 Reduced E3k (exploratory, descriptive, one fold)

This is the crossover check, with k = 1, 10, 100 on fold `s0_r0f0` only. Δ(k) = 1 − C_Kai / C_b14 over cells feasible for both policies. A negative value means Kai costs more than running `f_raw` on the edge.

| Dataset | Δ at k = 1 | Δ at k = 10 | Δ at k = 100 | k\* | Source |
|---|---|---|---|---|---|
| Paderborn | −0.845 | −4.475 | undefined (no cell feasible for both) | > 10 | `results.md` |
| Sleep-EDF | −13.119 | −0.909 | −0.063 | > 100 | `results-sleepedf.md` |
| Icentia11k | −12.225 | −2.301 | −0.170 | > 100 | `transfer/icentia/experiments/e3_kstar/summary.json` (not yet in the Icentia report) |

For `kai_s1_v0` versus best-single (b4) on Sleep-EDF: −0.788 at k = 1, −0.410 at k = 10, −0.040 at k = 100. One fold means no interval. The CIs are labelled "structural".

The Sleep-EDF report's Stale warning lists `e3_k2`, `e3_k20`, `e3_k3`, `e3_k30`, `e3_k5`. These are older sweeps on earlier folds (5 folds, 360 cells), separate from the k = 1, 10, 100 runs above. The report does not say so. Do not quote the listed k points. **HAR's E3k used a stale HAR E1 and is invalid until rerun.**

Sources: `docs/research/results.md` (incl. lines 52, 72, 82, 439, 441; "Multiple testing"; E2 notes), `results-sleepedf.md`, `results-icentia.md`, `results-har.md`, `results-speechcmd.md`, `results-speechcmd-logmel.md`, `results-speechcmd-x.md`, `results-hust.md`, `results-uored.md`, `results-ptbxl.md`; `transfer/icentia/experiments/e3_kstar/summary.json`; ADR 0004, 0021, 0023, 0026.

## 12. The history: the ADRs as a story

The decisions are recorded as ADRs in `docs/adr/`. They fall into five phases. Dates are the ADR dates.

**Phase A: foundations (2026-10-10).** The team chose the tools and the rules.
- 0001: Python 3.12 everywhere, managed by `uv`, one lockfile.
- 0002: Certify-then-optimize and select-then-encode become binding rules. Only the certifier produces the safe set.
- 0003: CPU torch by default. CUDA is an opt-in extra.
- 0004: The reference model falls back to a low-capacity spectral-shape model (SpecNet). The first waveform model memorised its training bearings. Heads are distilled from `f_raw`'s decision. The G1 threshold 0.40 is fixed.
- 0005: AI tooling notes (provisional).

**Phase B: first review and rebuild (2026-10-14/15).** A review found problems, and the team rebuilt.
- 0006: `f_raw` becomes EnvNet (envelope-spectrum plus linear model), after SpecNet reached macro-F1 0.47 on unseen bearings. All experiments were re-run.
- 0007: Review of the certificate. The calibration code was found correct. The written statement and the experiment reporting were corrected. The verdict rule was made explicit (threshold met and Holm rejects).
- 0008: Timings measured at each node's duty cycle. A certified static safe set and measured 4G traces were added.
- 0009: What was deliberately not built: R8, R9, S3 bandit, S4/B12 RL, C6/E9 escalation, with reasons and reopening conditions.
- 0010: Code audit. The scenario-grid workload used one healthy bearing per fold. Earlier E3/E5/E7 numbers are invalid.
- 0011: The cascade selector (exploratory).
- 0012: More datasets: UORED and PTB-XL.

**Phase C: edge realism (2026-10-24).** Making the timing trustworthy.
- 0013: Precise loopback pacer and fresh I/O calibration.
- 0014: Pin the timing regime to the `performance` CPU profile.
- 0015: Keep the configured bandwidth prior for frames under 1,000 bytes.

**Phase D: new modalities and fixes (2026-10-30 to 2026-11-01).** The menu grew, and a whole-repo review followed.
- 0016: Opt-in mid-size wavelets r2c and r2d (exploratory).
- 0017: Edge codecs avoid multi-threaded BLAS.
- 0018: Opt-in coarse log-mel representation with a distilled CNN head (exploratory).
- 0019: Time the cloud as the server runs it. Remove cloud time from the goodput estimate.
- 0020: Group CRC, one sample per unit (exploratory).
- 0021: Fixes from a whole-repo review (four reviewers).
- 0022: Exploratory fixes after the rerun. The lossless fallback was checked and not needed. B4's screening and a gated static fallback. H6 noise-aware crossings. H2a non-inferiority.

**Phase E: audit and slow-edge study (2026-11-09 to 2026-11-12).** The team asked whether a slow edge changes the answer.
- 0023: Audit fixes. A positional-argument bug stored `seed` in `probe_s` (this changes results). Delivery-time accounting. Reuse provenance.
- 0024: H6 median-standard-error rule and the Nadeau–Bengio column (exploratory).
- 0025: Send late, defer the lossless copy, latent sufficiency score (exploratory).
- 0026: Head-committee score, decision payloads, and the edge-inference baseline `b14` (exploratory).
- 0027: Compute-limited edge sweep, k ∈ {10, 100} (exploratory).
- 0028: Nineteen audit fixes, a feasibility-based slow-edge method, crossover k\*, a memory-tight Kai, a measured slow edge, wav2vec2 as a bigger `f_raw` for Speech Commands, an HMC confirmatory test, nested per-fold `f_raw` selection, and execution fixes found on 2026-11-12.

Sources: titles and decision text in `docs/adr/*.md`.

## 13. End goal, conclusion, what remains

**Aim.** Show that an edge device can pick, per window, the cheapest payload from a heterogeneous menu, with a statistical certificate that holds for any policy inside the safe set. It must also meet deadlines under changing bandwidth, queue and compute.

### 13.1 Contributions planned

- **C1. Certify-then-optimize.** A safe set with a CRC guarantee on decision agreement with raw, valid for any inside policy. Implemented. Proposition 1 was corrected after review, and a human check is still owed. Empirical coverage: see below.
- **C2. Select-then-encode runtime.** It charges probe, predictor and selector to the same budget. Implemented (ADR 0002; `edge/runtime.py`).
- **C3. Representation Phase Diagram** with closed-form break-even thresholds. H6 is not supported on every report. Exploratory, not part of H6: inside the waveform family, 2 of 4 predicted boundaries matched, worst error 73.1 % (`results.md:441`; stale E4). The H6 verdict itself: 0 matched (`results.md:439`).
- **C4. Kai-Bench.** A plug-in benchmark, leakage-safe protocol, and DES plus real-socket validation. Implemented on seven transfer datasets plus Paderborn. No Raspberry Pi run yet.
- **C5. Empirical study of when summaries, features or learned latents pay.** Under way. H5 meets the pre-registered rule on Sleep-EDF and Icentia11k (current reports), on PTB-XL (old report, history only) and on the exploratory log-mel variant. All transfer results are exploratory. H1 and H3 fail.
- **C6. Escalation across families** (stretch). **Not built** (ADR 0009).

### 13.2 What is supported so far

- G1 is met on every dataset (11.2).
- The expected-risk idea works as an *expectation*. Mean V0 risk is ≤ α + 0.01 on most reports. The exploratory non-inferiority test rejects on 3 of 6 reports (only Sleep-EDF is current; log-mel is exploratory). This is descriptive, not a confirmed guarantee. The pre-registered H2a threshold test is not supported where it was run.
- Heterogeneity (H5): H5 meets the pre-registered rule on Sleep-EDF and Icentia11k (current reports), on PTB-XL (old report, history only) and on the exploratory log-mel variant. All transfer results are exploratory.
- Simulator and real runtime: H7's threshold was met descriptively (no test) on Sleep-EDF and Icentia11k (stale E7), HAR (report not current) and Paderborn E7d (stale). H7 is not supported on any dataset.

### 13.3 What is not supported

- H1 (diversity), H3 (adaptation value), H4 (encode cost matters) and H6 (theory predicts reality), on every dataset reported. These stay failed.
- In the reduced E3k (feasible cells only, one fold), neither `kai_s1_v0` nor `kai_s1_v0_classical` was cheaper than b14 at k = 1, 10 or 100. Paderborn k = 100 is undefined. The earlier full-grid ADR 0027 sweep (exploratory) showed the opposite at k = 10 on three datasets (e3_slow10, stale; rerun before quoting).
- The confirmatory SHHS and HMC tests are still to come.

### 13.4 Limitations

1. Exchangeability rests on few units in some datasets (about five calibration bearings on Paderborn).
2. Drift handling is approximate. ACI has no finite-sample guarantee.
3. Deadline misses are SLO events, not risk.
4. A weak predictor limits savings, not validity.
5. The certificate controls agreement with `f_raw`, not correctness. R6 on Paderborn runs the reference model's front-end on the edge.
6. Timings come from a development laptop. Energy is modelled. Cellular traces are synthetic. B9 to B11 are conceptual re-implementations.
7. The cascade has no drift protection.
8. Few folds (5 on most datasets), so the intervals are wide and BCa under-covers.

### 13.5 What remains

Section 2 lists the runs. Beyond them:
- Freeze the HMC pre-registration after a `theory-reviewer` pass.
- Run the confirmatory HMC and SHHS tests.
- Produce a measured slow-edge profile (D).
- Run a Raspberry Pi validation.
- Get a human check of Proposition 1.
- Finish the paper in `docs/paper/`.

Sources: `docs/research/hypotheses.md` (research question); PRD §0, §3.1; `docs/research/results.md` (lines 439, 441); `docs/theory/proposition1.md`; `docs/theory/limitations.md`; ADR 0002, 0009, 0026, 0027, 0028; sections 11.2 to 11.9 above.

## 14. Glossary (reference only)

- **α (alpha):** target risk; runs use 0.02, 0.05, 0.10.
- **ACI:** Adaptive Conformal Inference; audit-driven level tracking, no finite-sample guarantee.
- **B1 to B14:** baselines (section 5.8).
- **Bundle:** hashed, immutable package of predictor, thresholds, profiles and encoders.
- **BCa CI:** bias-corrected and accelerated bootstrap CI over folds.
- **Block bootstrap:** resamples whole units.
- **calib:** partition that calibrates λ̂ only.
- **Cascade:** exploratory selector that skips the probe when a static safe set serves.
- **Certified / deferred / uncertified / dropped:** outcomes of the degradation ladder.
- **CRC / V0:** Conformal Risk Control; bounds expected safe-set risk.
- **δ (delta):** failure probability for V1; 0.1.
- **Disagreement Table:** per-window, per-representation decisions and `d_r`.
- **Drift monitor:** per-feature KS test that falls back to raw.
- **`d_r(x)`:** decision-agreement loss; 1 if representation r disagrees with `f_raw`.
- **DES:** discrete-event simulator (SimPy).
- **Edge / cloud:** the sensor-side device / the decision-making computer.
- **`f_raw`:** reference model trained on raw windows.
- **Fold:** one leave-units-out assignment; unit of replication.
- **G1:** label-fidelity gate, macro-F1 ≥ 0.40.
- **Holm:** step-down multiple-testing correction, within each dataset's report.
- **L1 / L2:** leave-units-out splits / plus a held-out operating condition.
- **λ̂ (lambda hat):** calibrated threshold; −1 means raw only.
- **LTT / V1:** Learn-then-Test; high-probability variant.
- **MAD:** median absolute deviation.
- **Macro-F1:** mean of per-class F1; not accuracy.
- **Menu:** the ordered list of representations.
- **Mission:** ladder behaviour (`fidelity_first`, `liveness_first`, `certified_late`).
- **N–B correction:** Nadeau–Bengio corrected resampled t-test; exploratory.
- **Oracle:** knows true `d_r` and the future link; never deployed.
- **Probe `φ(x)`:** 20 cheap features per window.
- **ptrain:** partition for the predictor and `f_raw` choice.
- **Representation:** payload format, edge encoder plus cloud head.
- **Safe set:** raw plus every representation with `ĝ_r ≤ λ`.
- **SLO event:** a window not delivered within the deadline; never counted as risk.
- **Sufficiency predictor `ĝ_r`:** estimates the chance that representation r disagrees.
- **test:** partition read once.
- **train:** partition for `f_raw`, encoders and heads.
- **Unit:** the physical thing a window comes from.
- **V2:** CRC calibrated for one specific policy.
- **Window:** a fixed number of consecutive int16 samples of one channel.

Sources: `docs/glossary.md`; sections 4 to 8 above.
