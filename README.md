<div align="center">

<!-- HERO BANNER -->
<img src="assets/banners/hero-banner.svg" alt="RepRoute — Risk-Certified Edge-Cloud Representation Offloading" width="100%"/>

<br/>

<!-- TECHNOLOGY BADGES -->
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.31+-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Docker](https://img.shields.io/badge/Docker-NetEm_Enabled-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![uv](https://img.shields.io/badge/managed_by-uv-7C3AED?style=for-the-badge&logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-22C55E?style=for-the-badge)](https://mypy.readthedocs.io)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?style=for-the-badge&logo=pre-commit&logoColor=black)](https://pre-commit.com)
[![Linux NetEm](https://img.shields.io/badge/Linux-NetEm_Shaping-FCC624?style=for-the-badge&logo=linux&logoColor=black)](https://wiki.linuxfoundation.org/networking/netem)

<br/>

<!-- TAGLINE -->
<p align="center">
  <b>"Certify the Decision. Minimize the Transmission. Preserve the Diagnosis."</b>
</p>

<p align="center">
  <i>A research system for studying risk-aware edge-to-cloud representation selection, statistical sufficiency certification, and network cost under explicit leave-units-out evaluation assumptions.</i>
</p>

<!-- REPOSITORY LINKS -->
[**Repository**](https://github.com/PRATHVI9607/RepRoute.git) • [**Project Status**](status.md) • [**PRD Specification**](PRD.md) • [**Architecture**](docs/architecture.md) • [**Experimental Results**](docs/research/results.md) • [**Theory & Proofs**](docs/theory/)

</div>

<!-- LIVE WAVEFORM SIMULATION STRIP -->
<div align="center">
  <img src="assets/animations/vibration-waveform.svg" alt="Active Vibration Waveform & Representation Synthesis" width="100%"/>
</div>

<br/>

<!-- METRICS HUD STRIP -->
<div align="center">
  <img src="assets/banners/metrics-strip.svg" alt="RepRoute Verified Performance Metrics" width="100%"/>
</div>

---

## 📑 Table of Contents

- [Executive Overview](#-executive-overview)
- [The Core Paradigm: Certify-then-Optimize](#-the-core-paradigm-certify-then-optimize)
- [End-to-End System Architecture](#-end-to-end-system-architecture)
- [Heterogeneous Representation Zoo (R0–R7)](#-heterogeneous-representation-zoo-r0r7)
- [Technical Stack & Tooling](#-technical-stack--tooling)
- [Experimental Benchmarks & Validation](#-experimental-benchmarks--validation)
- [Edge Runtime, Cloud Server & Raspberry Pi 4](#-edge-runtime-cloud-server--raspberry-pi-4)
- [Network Emulation & Simulation Suite](#-network-emulation--simulation-suite)
- [Research Dashboard (Read-Only)](#-research-dashboard-read-only)
- [Repository Anatomy](#-repository-anatomy)
- [Developer Onboarding & Quick Start](#-developer-onboarding--quick-start)
- [Reproducing Academic Artifacts](#-reproducing-academic-artifacts)
- [Academic Phase Deck Preview](#-academic-phase-deck-preview)
- [Roadmap & Milestones](#-roadmap--milestones)
- [Research Contributions & Integrity](#-research-contributions--integrity)
- [Data Governance & Licensing](#-data-governance--licensing)

---

## 🔬 Executive Overview

### The Industrial IoT Bottleneck

In condition-based predictive maintenance, high-rate vibration accelerometers deployed on rotating machinery (bearings, gearboxes, turbines) sample continuously at **64,000 samples/sec (64 kHz)**. A single 64 ms diagnostic window produces **4,096 samples**, translating to **8,192 bytes** of uncompressed `int16` sensor data.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  THE INDUSTRIAL EDGE DILEMMA                                                           │
│                                                                                        │
│  [64 kHz Sensor] ───►  8,192 Bytes / 64 ms window  ───►  ~1.024 Mbps per channel      │
│                                                                                        │
│  Continuous Uplink   ❌ Metered Cellular / Private LTE costs explode                   │
│  Naive Compression   ❌ Destroys high-frequency transient impact peaks (fault signals) │
│  Cloud Diagnosis     ❌ Drops frames under latency deadlines & congested queues       │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Existing industrial frameworks either:
1. **Compress uniformly** using a single compression algorithm (lossless delta-zstd or lossy wavelets), which chokes during bandwidth drops; or
2. **Switch statically** between two binary modes (raw vs. local feature) without mathematical error bounds.

### The RepRoute Solution

**RepRoute** (package `kai`) reformulates edge-cloud communication as a **heterogeneous representation selection problem** governed by statistical sufficiency:

1. **Menu of Diverse Representations (R0–R7, plus opt-in wavelets & R10 log-mel):** At every window, the edge can choose among uncompressed waveforms, lossless streams, bounded wavelets, envelope-spectral energy bands, time-domain summary statistics, and compact learned latent codes (16 bytes).
2. **Distribution-Free Certificate:** Rather than hoping a compressed representation preserves diagnosis, a cheap probe evaluates a **Conformal Risk Control (CRC)** certificate calibrated on held-out physical bearing units.
3. **Provable Guarantee:** Under exchangeable units, any policy that stays inside the certified safe set $\mathcal{S}_{\hat{\lambda}}$ satisfies $\mathbb{E}[d_\pi \cdot \mathbb{1}\{\text{certified}\}] \leq \alpha$ ($\alpha = 0.05$): an expected bound per offered window, not per fold and not the rate among certified decisions (`docs/theory/proposition1.md`).

---

## 💡 The Core Paradigm: Certify-then-Optimize

RepRoute fundamentally decouples statistical safety from transmission cost minimization into two distinct, orthogonal stages:

<div align="center">
  <img src="assets/diagrams/certify-optimize.svg" alt="Two-Stage Certify-then-Optimize Architecture" width="100%"/>
</div>

### Stage 1: Statistical Certification
For every arriving sensor window $x \in \mathbb{R}^N$:
- **Compute Lightweight Probe $\phi(x)$:** An ultra-fast, NumPy-only routine extracts 20 temporal and spectral descriptors (RMS, peak-to-peak, kurtosis, crest factor, 8 log-FFT subbands) in **~0.21 ms** (Paderborn E1).
- **Sufficiency Predictor $\hat{g}_r(\phi)$:** A lightweight predictor estimates the probability that representation $r$ will alter the cloud's decision:
  $$\hat{g}_r(\phi(x)) \approx \mathbb{P}\left(\hat{y}_r(x) \neq f_{\text{raw}}(x) \mid \phi(x)\right)$$
- **Conformal Safe Set $\mathcal{S}_{\hat{\lambda}}(x)$:**
  $$\mathcal{S}_{\hat{\lambda}}(x) = \{r_0 \text{ (raw)}\} \cup \left\{ r \in \mathcal{M} : \hat{g}_r(\phi(x)) \leq \hat{\lambda} \right\}$$
  where threshold $\hat{\lambda}$ is calibrated via Conformal Risk Control (CRC) over held-out physical machines.

> **Proposition 1 (Certify-then-Optimize):**  
> *Under exchangeable units, for **any** selection policy $\pi$ choosing strictly within $\mathcal{S}_{\hat{\lambda}}(x)$, $\mathbb{E}[d_\pi \cdot \mathbb{1}\{\text{certified}\}] \leq \alpha$: an expected bound per offered window, not per fold and not the rate among certified decisions (`docs/theory/proposition1.md`).*

### Stage 2: System-State Cost Optimization
Once the safe set $\mathcal{S}_{\hat{\lambda}}(x)$ is formed, any cost-minimizing policy (Greedy `S1`, Model Predictive Control `S2`, or Cascade) evaluates the live operational state $z_t = (\hat{B}, \hat{\text{RTT}}, Q_{\text{backlog}}, \rho_{\text{load}}, E_{\text{budget}}, D)$:

$$\text{cost}(r \mid z) = p_{\text{byte}} \cdot (S_r + 28) + p_J \cdot E_r + p_{\text{cpu}} \cdot t_{\text{edge}, r} + p_{\text{late}} \cdot \max(0, L_r - D)$$

$$r^* = \arg\min_{r \in \mathcal{S}_{\hat{\lambda}}(x) \cap \text{Feasible}(z)} \text{cost}(r \mid z)$$

For any selector choosing inside $\mathcal{S}_{\hat{\lambda}}$ whose state never depends on $d_r$, the expected rate of certified decisions that disagree with $f_{\text{raw}}$ is $\leq \alpha$, under exchangeable units (Prop. 1). The certificate covers certified decisions only; deadline misses are SLO events.

### The 4-Tier Degradation Ladder

When link degradation or edge CPU saturation prevents meeting hard deadlines ($L_r > D$), RepRoute executes a deterministic degradation ladder:

| Level | Condition | Runtime Action | Telemetry Flag |
|:---:|:---|:---|:---:|
| **1** | $\exists r \in \mathcal{S}_{\hat{\lambda}}$ meeting deadline $D$ and energy/storage budgets | Transmit $\arg\min \text{cost}(r \mid z)$ | `certified` ✅ |
| **2** | No safe rep meets $D$ under `fidelity_first` mission | Store raw in local ring buffer; retry on link recovery | `deferred` 🕐 |
| **3** | No safe rep meets $D$ under `liveness_first` mission | Transmit cheapest deadline-feasible representation outside $\mathcal{S}_{\hat{\lambda}}$ | `uncertified` ⚠️ |
| **4** | Edge memory buffer completely saturated | Policy drops oldest low-priority window to preserve queue | `dropped` ❌ |

---

## 🏛 End-to-End System Architecture

RepRoute is architectured across two strictly isolated runtime planes: an offline **Lab Plane** (GPU/Torch allowed) and an ultra-lean **Edge/Cloud Deployment Plane** (strictly NumPy + ONNX Runtime, zero PyTorch overhead).

<div align="center">
  <img src="assets/diagrams/pipeline-flow.svg" alt="RepRoute End-to-End Data Pipeline Flow" width="100%"/>
</div>

### Complete Dataflow Pipeline

```mermaid
flowchart TD
    classDef lab fill:#0B1A2C,stroke:#00BFFF,stroke-width:1.5px,color:#F1F5F9;
    classDef edge fill:#081827,stroke:#00E5FF,stroke-width:1.5px,color:#F1F5F9;
    classDef link fill:#1A1325,stroke:#C084FC,stroke-width:1.5px,color:#F1F5F9;
    classDef cloud fill:#24120E,stroke:#FF8C32,stroke-width:1.5px,color:#F1F5F9;

    subgraph LAB["🔬 LAB PLANE (Offline · PyTorch · Model Discovery)"]
        D_RAW["Raw Vibration Archive\n(Paderborn PU 64 kHz)"] --> W_GEN["Window Partitioning\n(N=4,096 · int16)"]
        W_GEN --> SPLITS["Leave-Bearings-Out Splits\ntrain · ptrain · calib · test"]
        SPLITS --> TRAIN["Train Reference f_raw\n& Encoders / Heads"]
        TRAIN --> DTAB["Disagreement Table\n[Window × Rep Matrix]"]
        DTAB --> FIT_P["Fit Sufficiency Predictor\non ptrain"]
        FIT_P --> CALIB["CRC Calibration\non calib → λ̂(α)"]
        CALIB --> BUNDLE["📦 Immutable Bundle\n(ONNX + Hashes + λ̂)"]
    end
    class D_RAW,W_GEN,SPLITS,TRAIN,DTAB,FIT_P,CALIB,BUNDLE lab;

    subgraph EDGE["⚡ EDGE RUNTIME (Online · numpy + onnxruntime only · No Torch)"]
        SENS["64 kHz Sensor Window\n(8,192 Bytes)"] --> PROBE["Lightweight Probe φ(x)\n(20 features · ~0.21 ms)"]
        PROBE --> PRED["Sufficiency Predictor ĝ_r\n(K Score Vector)"]
        PRED --> CRC["Safe Set Filter S_λ\n(ĝ_r ≤ λ̂)"]
        CRC --> SEL["Cost Selector π\n(Greedy S1 / MPC S2)"]
        SEL --> ENC["Select-then-Encode\n(Runs ONE Encoder Only)"]
        ENC --> FRAME["28-Byte Framed Wire Packet\n[Magic | RepID | Hash | CRC32]"]
    end
    class SENS,PROBE,PRED,CRC,SEL,ENC,FRAME edge;

    subgraph LINK["📡 NETWORK EMULATION (DES SimPy / Docker Linux NetEm / mTLS)"]
        FRAME --> NET["Live Shaper / Mutual TLS\n[64 kbps - 20 Mbps · 4G Traces]"]
    end
    class NET link;

    subgraph CLOUD["☁️ CLOUD INFERENCE SERVER (Asynchronous · AsyncIO)"]
        NET --> VALID["CRC32 & Contract Hash Verification"]
        VALID --> ZOO["Specialized Head Zoo\n(EnvNet / LightGBM / MLP)"]
        ZOO --> DIAG["3-Class Bearing Fault Diagnosis\n[Normal / Inner Race / Outer Race]"]
        DIAG --> ACI["Audit Sampling (p ≈ 2%)\nAdaptive Conformal Calibration"]
    end
    class VALID,ZOO,DIAG,ACI cloud;

    BUNDLE -. "Deploy Signed Bundle" .-> EDGE
    BUNDLE -. "Deploy Heads & Manifest" .-> CLOUD
    ACI -. "Feedback online drift adjustments" .-> CRC
```

### Frame Wire Format (28-Byte Canonical Overhead)

To eliminate unmeasured communication overhead, every representation uses an identical binary frame specification:

```
┌───────────┬──────────────┬────────────┬──────────────────┬──────────────┬────────────┬────────────┬────────────────┬───────────┐
│ Magic (2) │ ProtoVer (1) │ Rep_ID (1) │ ContractHash (4) │ WindowID (4) │ TS_ns (8)  │ Len (4)    │ Payload (S_r)  │ CRC32 (4) │
└───────────┴──────────────┴────────────┴──────────────────┴──────────────┴────────────┴────────────┴────────────────┴───────────┘
 ◄───────────────────────────────────── 24-Byte Header ──────────────────────────────────────► ◄── Variable ──► ◄─ 4B Check ─►
```

---

## 📦 Heterogeneous Representation Zoo (R0–R7)

RepRoute orchestrates a **heterogeneous spectrum** spanning raw signals, traditional signal processing, and neural bottlenecks:

<div align="center">
  <img src="assets/charts/representation-sizes.svg" alt="Measured Payload Size per Representation (Paderborn E1)" width="100%"/>
</div>

| Rep ID | Representation Family | Mathematical Formulation | Payload Size | Edge Encode Time | Cloud Head Model | Macro-F1 / Disagreement (E1) |
|:---:|:---|:---|:---:|:---:|:---|:---:|
| **R0** | **Raw Signal** | Unprocessed ADC samples | **8,192 B** | **0.021 ms** | Reference `f_raw` | 0.604 / 0.000 |
| **R1** | **Lossless Codec** | First-order delta + zstandard | **5.45e+03 B** | **0.133 ms** | Reconstruct $\to f_{\text{raw}}$ | 0.604 / 0.000 |
| **R2a** | **Bounded Wavelet (1%)** | Daubechies `db4` L5 | **4,209.74 B** | **0.431 ms** | Reconstruct $\to f_{\text{raw}}$ | 0.604 / 0.005 |
| **R2b** | **Bounded Wavelet (5%)** | Daubechies `db4` L5 | **2,200.95 B** | **0.450 ms** | Reconstruct $\to f_{\text{raw}}$ | 0.604 / 0.024 |
| **R3** | **Spectral Envelope** | Hilbert envelope + band energy | **128 B** | **0.326 ms** | Profiled E1 head | 0.521 / 0.381 |
| **R4** | **Summary Statistics** | Time moments + spectral entropy | **24 B** | **0.208 ms** | Profiled E1 head | 0.469 / 0.448 |
| **R5** | **Task-Agnostic AE** | 1D-CNN Convolutional Autoencoder | **32 B** | **0.243 ms** | Profiled E1 head | 0.481 / 0.471 |
| **R6** | **Supervised Bottleneck** | `f_raw` frontend + learned projection | **16 B** | **0.359 ms** | Profiled E1 head | 0.603 / 0.007 ★ |
| **R7** | **Discrete Vector Quant** | VQ-VAE discrete codebook indices | **16 B** | **0.237 ms** | Profiled E1 head | 0.490 / 0.469 |

> *Values above are measured from `experiments/e1/profile_table.csv` for the Paderborn E1 configuration (15 folds). They are payload bytes, excluding the 28-byte wire frame overhead. The codebase registers 13 representations total (including exploratory `r2c`/`r2d` wavelets and `r10a`/`r10b` audio log-mel), while E1 profiles the 9 core representations.*

---

## 🛠 Technical Stack & Tooling

RepRoute enforces strict type safety and clean isolation between training, deployment, and dashboard runtimes:

<div align="center">

### Core Runtime (Edge-Safe · Zero Torch)
[![NumPy](https://img.shields.io/badge/NumPy-2.5+-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.31+-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![PyWavelets](https://img.shields.io/badge/PyWavelets-1.10+-008080?style=for-the-badge)](https://pywavelets.readthedocs.io)
[![zstandard](https://img.shields.io/badge/zstandard-0.25+-4B5563?style=for-the-badge)](https://github.com/indygreg/python-zstandard)

### Lab & Model Discovery Plane (Offline Training Only)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7+-00A86B?style=for-the-badge)](https://lightgbm.readthedocs.io)
[![Optuna](https://img.shields.io/badge/Optuna-5.0+-1E3A8A?style=for-the-badge)](https://optuna.org)
[![SimPy](https://img.shields.io/badge/SimPy-4.1+-F59E0B?style=for-the-badge)](https://simpy.readthedocs.io)
[![Hydra](https://img.shields.io/badge/Hydra-1.3+-2563EB?style=for-the-badge)](https://hydra.cc)

### Infrastructure, Security & Research Dashboard
[![Docker](https://img.shields.io/badge/Docker-24.0+-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React_18-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![uv](https://img.shields.io/badge/uv-Package_Manager-7C3AED?style=for-the-badge)](https://github.com/astral-sh/uv)
[![mypy](https://img.shields.io/badge/mypy-Strict_Type_Check-22C55E?style=for-the-badge)](https://mypy.readthedocs.io)
[![pytest](https://img.shields.io/badge/pytest-9.0+-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org)

</div>

### Architectural Boundary Enforcement
The codebase enforces package isolation through `import-linter`. Any attempt to import `torch`, `scipy`, `pandas`, `sklearn`, or `lightgbm` inside `kai.edge`, `kai.certify.runtime`, or `kai.contracts` triggers an immediate CI failure.

---

## 📊 Experimental Benchmarks & Validation

Validation adheres to a strict **leave-physical-units-out protocol**. Windows from the same physical machine or participant are never mixed across training, calibration, and testing sets.

<div align="center">
  <img src="assets/charts/dataset-results.svg" alt="Cross-Domain Leave-Units-Out Evaluation" width="100%"/>
</div>

### Cross-Dataset V0 Calibration Summary ($\alpha = 0.05$)

From `docs/research/cross-dataset.md` (exploratory descriptive summary across `e2/results.parquet`) and `docs/research/context-head.md`:

| Dataset | Signal & Physical Unit | Folds | Reference Macro-F1 ($f_{\text{raw}}$) | V0 Mean Risk ($\alpha=0.05$) |
|:---|:---|:---:|:---:|:---:|
| **Paderborn PU** | 64 kHz Vibration (29 Bearings) | 15 | **0.604** | **0.0429** (`-0.0071`) |
| **UCI HAR** | 50 Hz Triaxial Accel (30 Users) | 5 | **0.783** | **0.0499** (`-0.0001`) |
| **Sleep-EDF** | 100 Hz EEG Fpz-Cz (78 Subjects) | 5 | **0.671** | **0.0365** (`-0.0135`) |
| **PTB-XL** | 500 Hz Diagnostic ECG (10,266 Pts) | 5 | **0.673** | **0.0489** (`-0.0011`) |
| **Icentia11k** | 250 Hz Single-Lead ECG | 5 | **0.650** | **0.0469** (`-0.0031`) |
| **Speech Commands** | 16 kHz Audio (2,492 Speakers) | 5 | **0.917** | **0.0515** (`+0.0015`) |
| **HUST** | Bearing Vibration (15 Bearings) | 5 | **0.636** | **0.0777** (`+0.0277`) |
| **UORED** | Bearing Vibration (20 Bearings) | 5 | **0.751** | **0.0788** (`+0.0288`) |

*Note: HUST and UORED mean risk exceeds α; per-fold values are descriptive (`docs/research/cross-dataset.md`). `docs/research/results.md` is the generated Paderborn report. Processed WindowSet `.npz` files are external and not committed to git.*

<details>
<summary>📋 <b>View Pre-Registered Research Hypotheses Audit (Paderborn PU, H1–H7)</b></summary>
<br/>

The following hypotheses were formally frozen on **10 Oct 2026** prior to evaluation. Under the strict pre-registered rule (threshold met **and** Holm–Bonferroni rejection across the family), failed hypotheses remain documented:

| ID | Hypothesis Statement | Pre-Registered Metric Threshold | Observed Result | Verdict |
|:---:|:---|:---|:---:|:---:|
| **H1** | Diversity: Oracle utilizes multiple representations | $\geq 3$ representations in $\geq 10\%$ cells | 1 representation $\geq 10\%$ (need $\geq 3$); r6 100% | ❌ Not supported |
| **H2a** | Certificate: Held-out safe-set risk controlled in expectation | Mean risk $\leq \alpha$ + Holm rejection | Mean risk 0.0429 ($\alpha=0.05$); pre-registered $p=0.24$ (Holm $p=1$). Non-inferiority $p=0.0507$ is exploratory (ADR 0022) | ❌ Not supported |
| **H2b** | PAC Bound: LTT single-threshold holds in $\geq 90\%$ folds | Fold coverage $\geq 90\%$ | 11 / 15 folds at $\alpha=0.05$ | ❌ Not supported |
| **H3** | Adaptation: Kai beats best-single baseline cost by $\geq 20\%$ | Cost reduction $\geq 20\%$ vs B4 | $-336.1\%$, CI $[-510.7\%, -233.0\%]$ | ❌ Not supported |
| **H4** | Encode Cost: Edge compute shifts optimal selection | $\geq 15\%$ cell choices shift under load | Shift in 0.0% of cells (laptop), 0.4% (×8 edge) | ❌ Not supported |
| **H5** | Heterogeneity: Mixed menu beats single-family controllers | Cost reduction $\geq 10\%$ vs single family | +5.9% on PU; +20.4% on Sleep-EDF | ❌ Not supported (PU); supported within the Sleep-EDF family (verdicts per dataset; Holm is within one dataset) |
| **H6** | Regime Theory: Closed-form break-even matches measurements | Predicted bandwidth within $\pm 20\%$ | 2 predicted, 19 measured, 0 matched | ❌ Not supported |
| **H7** | Sim-to-Real: Simulator matches real socket runtime | p50 latency gap $\leq 10\%$, agreement $\geq 85\%$ | Agreement 100%; loopback gap 6.0%, threshold met | ❌ Not supported (no replication unit; enters Holm with $p=1$) |

</details>

---

## ⚡ Edge Runtime, Cloud Server & Raspberry Pi 4

RepRoute distributes functional roles between constrained edge hardware (tested on **Raspberry Pi 4** over **mutual TLS**, ADR 0035) and an asynchronous cloud server:

```
┌────────────────────────────────────────────────────────┐      ┌────────────────────────────────────────────────────────┐
│                   EDGE RUNTIME NODE                    │      │                  CLOUD INFERENCE NODE                  │
│                                                        │      │                                                        │
│  • Continuous Sensor Sampling (int16 FIFO buffer)      │      │  • AsyncIO TCP / mTLS Non-Blocking Wire Server         │
│  • Probe Feature Extraction (Pure NumPy, ~0.21 ms)     │ ───► │  • 28-Byte Frame Unpacking & CRC32 Verification        │
│  • Conformal Risk Threshold Evaluation (ĝ_r ≤ λ̂)       │ mTLS │  • Dynamic Contract Hash & Peer CN Validation          │
│  • Cost Optimization & Degradation Ladder Dispatch     │ Wire │  • Specialized Head Inference Zoo (ONNX + LightGBM)    │
│  • Zero Dependency on PyTorch / SciPy / Pandas         │ ◄─── │  • Real-Time Diagnostic Fault Classification           │
│  • Decision Overhead (Laptop E1): ~0.407 ms            │ Tele │  • Audit Loop: Inverse Probability Feedback for ACI    │
└────────────────────────────────────────────────────────┘      └────────────────────────────────────────────────────────┘
```

### Real Hardware Validation (Raspberry Pi 4, Dec 2026 — Exploratory)

Product-readiness testing (`experiments/pi/2026-12-10/`, `experiments/load/2026-12-10/`) validated the edge–cloud runtime over **mutual TLS (mTLS)** on a Raspberry Pi 4:
- **Endurance Soak (two short runs, not proof):** 0.71 h run (power saving off): 500/500 HAR windows, 0 disconnects, 2 deadline misses (`p50 = 17.0 ms`, `p95 = 23.5 ms`, 29.7–33.6 °C). 2.13 h run (defaults): 500/500 delivered, `p50` up to 124.2 ms, up to 113 deadline misses, 30.1–40.4 °C, edge RSS max 90 MB.
- **Simulator vs Pi (exploratory):** the H7 latency rule failed in all three Pi runs (`experiments/pi/2026-12-10/README.md`).
- **Fault Recovery:** Passed all 4 fault injections (cloud kill 10 s, Pi Wi-Fi drop 20 s, Pi reboot, cloud late start), resuming within 19–51 s.
- **mTLS Overhead:** Negligible latency delta vs. plain TCP (`74.7 ms` TLS vs `74.1 ms` plain).
- **Cloud Load Scalability:** Tested up to $K = 32$ concurrent edges on loopback (`1,593.2 windows/s`, `100%` delivered, `p95 = 1.7 ms`, 15.4% of one core, `0` errors).
- **H7 on Pi:** Representation selection agreement was **1.00 (100%)** across all rates (256k, 1M, 5M), while latency failed the strict 10% gap rule due to unmodeled Wi-Fi jitter (3.6–6.1 ms residual).

---

## 🌐 Network Emulation & Simulation Suite

RepRoute evaluates network behavior across a three-tiered emulation infrastructure:

1. **Discrete-Event Simulator (DES - SimPy):** Simulates coupled FIFO edge CPU queues, uplink packet transmission, and cloud inference across **1,296 distinct scenario cells**:
   - 12 Channel Traces (Static 64 kbps–20 Mbps + measured 4G cellular logs + Markov bursty)
   - 4 Latency Deadlines ($D \in \{50, 100, 250, 1000\}$ ms)
   - 3 Edge CPU Throttling Loads ($\rho \in \{0.0, 0.5, 0.8\}$)
   - 3 Sensor Node Densities ($S \in \{1, 8, 32\}$ channels)
   - 3 Risk Budgets ($\alpha \in \{0.02, 0.05, 0.10\}$)
2. **Docker Linux NetEm Kernel Shaping:** Live testing inside Docker containers with `tc qdisc` kernel token-bucket shapers validating packet loss, jitter, and delay (`make docker-loop`).
3. **Egress Shaping on Raspberry Pi 4:** Tested at 64 kbps, 256 kbps, 1 Mbps, 4 Mbps, and bursty lossy profiles with 100/100 delivery.

---

## 🖥 Research Dashboard (Read-Only)

The `backend/` (FastAPI) and `frontend/` (React + TypeScript + Vite) directories provide a read-only research dashboard for inspecting registries, E1 profiles, E2/E3 results, live Pi streams (`/api/live`), Sleep-EDF night replays, and bandwidth what-if analyses. The [Evaluator Bench](docs/evaluator-bench.md) at `/bench` combines those committed results with an optional, separate localhost replay slice for evaluators.

### One-Command Launch
```bash
make demo
```
*(Starts FastAPI on `:8000` and Vite UI on `:5173`. First run requires network for `uv` and `cd frontend && npm ci`. Run `make demo-replay` first if `experiments/demo/` is missing.)*

Live edge-to-cloud stream in two terminals or on two laptops: `make demo-pack`, then `make demo-cloud` and `make demo-edge` (see [docs/DEMO.md](docs/DEMO.md)).

---

## 📂 Repository Anatomy

```
RepRoute/
├── src/kai/
│   ├── contracts/          # Protocol definitions, 28B wire framing, schemas
│   ├── certify/            # CRC, LTT, ACI, drift monitor, probe & predictor
│   ├── select/             # Cost model, S0/S1/S2/Cascade/Oracle, B1–B14 baselines
│   ├── reps/               # Heterogeneous representations (R0–R10) & registry
│   ├── tasks/              # f_raw models, cloud heads, fold training pipeline
│   ├── edge/               # Edge runtime daemon (numpy + onnxruntime only)
│   ├── cloud/              # AsyncIO TCP / mTLS server & HeadZoo
│   ├── link/               # SimPy DES kernel, traces & framing
│   ├── data/               # Dataset loaders & leave-units-out splitters
│   ├── profile/            # Timing harness & memory profiler
│   ├── bench/              # Experiments E1–E10 & run registry
│   └── analysis/           # BCa / block-bootstrap stats, phase theory & plots
├── backend/                # Read-only FastAPI research dashboard API
├── frontend/               # React + TypeScript + Vite dashboard UI + Playwright e2e
├── deploy/                 # Systemd service units & installer for Cloud & Pi 4
├── configs/                # Hydra YAML configs (datasets, presets, scenario grids)
├── docker/                 # Edge/Cloud/Lab Dockerfiles + compose.yaml + tc netem
├── scripts/                # Bootstrap, download, prepare, Pi setup, soak & report tools
├── experiments/            # Summary JSONs, Parquet results, Pi soak & load logs
├── transfer/               # Separate workspaces for HAR, Sleep-EDF, PTB-XL, etc.
├── assets/                 # SVG banners, diagrams, charts & screenshots
├── docs/                   # ADRs (0001–0035+), theory proofs, research reports
├── status.md               # Concise project progress & status report
├── PRD.md                  # Full Product & Research Requirements Document
├── CHANGELOG.md            # Version & milestone history
├── Makefile                # One-command shortcuts for all workflows
└── pyproject.toml          # Locked dependency declarations (uv)
```

---

## 🚀 Developer Onboarding & Quick Start

### Prerequisites
- Linux, macOS, or Windows WSL2 (Ubuntu 24.04 recommended)
- Python 3.12 (`uv` automatically manages the isolated interpreter)

### 1. Environment Setup
```bash
git clone https://github.com/PRATHVI9607/RepRoute.git
cd RepRoute

# Bootstrap locked CPU-only laboratory environment
scripts/bootstrap.sh

# Or for CUDA 13.0 GPU training:
KAI_TORCH=gpu scripts/bootstrap.sh
```

### 2. Verify Quality Gates
```bash
# Runs Ruff lint, strict Mypy type-checking, import-linter, and Pytest coverage gates
make check
```

### 3. Run Synthetic End-to-End Pipeline
```bash
# Full pipeline on a synthetic dataset (~5 minutes)
make mini-paper
```

---

## 🔁 Reproducing Academic Artifacts

```bash
# Step 1: Download Paderborn archives (~5 GB) + 4G traces and build splits
make data

# Step 2: Train models and export Disagreement Table (5 folds)
make folds FOLDS=5

# Step 3: Run full experiment grid (E1–E8, E10) and regenerate docs/research/results.md
make paper-artifacts
```

> ⚠️ Always use `uv run --no-sync …`. A plain `uv run` may re-sync and swap the CPU/GPU torch build.

### Raspberry Pi 4 & Cloud Service Shortcuts
```bash
make pi-up      # Install & start cloud service + remote kai-edge on Pi 4
make pi-status  # Check service status, temperature & throttling flags
make pi-logs    # Follow both cloud & edge journals
make pi-down    # Stop edge & cloud services
```

---

## 🖼 Academic Phase Deck Preview

<div align="center">
  <img src="assets/screenshots/slide_deck_overview.png" alt="RepRoute Academic Slide Deck Overview" width="95%"/>
</div>

---

## 🗺 Roadmap & Milestones

<div align="center">

| Phase | Milestone Description | Target Subsystem | Status |
|:---:|:---|:---|:---:|
| **v1.0** | Core Representation Zoo (R0–R7) + Wire Protocol | `kai.reps`, `kai.contracts` | ✅ **Completed** |
| **v1.1** | Conformal Risk Control (V0/V1/V2) & ACI Calibration | `kai.certify` | ✅ **Completed** |
| **v1.2** | Select-then-Encode Edge Runtime (NumPy + ONNX) | `kai.edge` | ✅ **Completed** |
| **v1.3** | DES Simulator (1,296 Cells) & Docker NetEm Loop | `kai.link.des`, `docker/` | ✅ **Completed** |
| **v1.4** | Multi-Domain Transfer (8 Datasets, Leave-Units-Out) | `kai.data`, `transfer/` | ✅ **Completed** |
| **v2.0** | Read-Only Research Dashboard (FastAPI + React) | `backend/`, `frontend/` | ✅ **Completed** |
| **v2.1** | Raspberry Pi 4 Hardware Deployment + Mutual TLS | `deploy/`, `scripts/pi/` | ✅ **Completed** |
| **v2.2** | Physical Energy Measurement (USB Power Meter) | Hardware Lab | 🔄 *In Progress* |
| **v2.3** | HMC Pre-Registration Freeze & SHHS Full Run | `docs/research/` | 🔄 *In Progress* |
| **v2.4** | Multi-Sensor Array Sync & Zero-Knowledge Defenses | Industrial Edge | ⏳ *Planned* |

</div>

---

## 🔬 Research Contributions & Integrity

1. **Certify-then-Optimize Decoupling:** The expected-risk bound of Prop. 1 holds for any $d_r$-independent policy inside $\mathcal{S}_{\hat{\lambda}}$.
2. **Select-then-Encode System Efficiency:** Charging probe, prediction, selection, and encoding overhead directly to the latency budget.
3. **Leakage-Safe Partitioning Protocol:** Enforcing strict leave-physical-units-out splits, exposing inflation caused by random-window splitting.
4. **Honest Reporting:** All pre-registered hypotheses (including negative/failed outcomes on Paderborn) are preserved in `docs/research/hypotheses.md` and `docs/research/results.md`.

---

## ⚖️ Data Governance & Licensing

- **Paderborn University Bearing Dataset:** **CC BY-NC 4.0** (Non-Commercial Academic Use). Derived models inherit this restriction.
- **4G Throughput Traces (Raca et al., ACM MMSys 2018):** **CC BY 4.0**.
- **Project Source:** Available for non-commercial academic research and reproducibility verification.

---

<div align="center">

### RepRoute Research Consortium
**Department of Computer Science & Engineering • RV College of Engineering (RVCE)**

`Maintainer: PRATHVI9607` • `Project: Kai / RepRoute v2.0`

[Project Status](status.md) • [Report Bug](https://github.com/PRATHVI9607/RepRoute/issues) • [Read PRD](PRD.md)

</div>
