# Novelty log

Format (PRD §19): date · query · new hits · overlap with C1–C6 (none / partial / high) · action.

| Date | Query | New hits | Overlap | Action |
|---|---|---|---|---|
| 2026-10-10 | (carried over from PRD §3.3; no new sweep was run in the implementation pass) | Kalør & Ohtsuki 2025 (arXiv 2506.11391); Huang et al. 2025 (arXiv 2510.17543) | partial (C1) | Cited; B11 adapts the first as a baseline |
| 2026-10-14 | The seven PRD §19 strings, 31 follow-up queries, 5 arXiv API listings, cited-by of arXiv 2506.11391 and 2510.17543 (full list in the 2026-10-14 section below) | 24 works added to `lit-matrix.csv` (ids 13–36); closest is AdaEdge (ICDE 2024, doi 10.1109/ICDE60146.2024.00124) | no `high` (nothing found meets §3.4 a + b + c together); partial on C1 (18 works), C2 (2), C3 (3), C5 (1), C6 (4); none on C4 | Cite AdaEdge and add it as an uncertified-selector baseline; correct the §3.3 item 11 / matrix row 11 wording (that paper does choose an encoder/decoder pair); reword the §3.3 "defensible gap" sentence; no pivot |
| 2026-12-01 | Focused scan (not the weekly sweep): split computing / early exit / hierarchical inference vs on-device baseline; conformal or selective offloading cascades; TinyML ECG / sleep on MCU vs offload; MobiSys/SenSys/IPSN/MLSys norms for negative or measurement results. 8 web searches, 6 abstract fetches. | 7 works added (ids 37-43): Behera 2024 (2407.11061), Moothedath 2024, Qiu 2022, Ibrahim 2025 (2510.18668), SPINN 2020, Matsubara survey, Ben Sada 2024 | no `high` (none gives a per-window certificate for a payload representation over >= 3 families); partial C6 (37, 38, 39, 41), partial C3 regime evidence (37, 40); none on C1 | Use 37, 40, 41, 42 for the regime framing; no pivot. LiteEMG-FM (arXiv 2610.02497) reported 65 ms / 240 mW offloading vs 17 s / 422 mW on-MCU but the arXiv entry is marked withdrawn by the authors for insufficient evaluation: not added, not to be cited. Venue-norm question not settled (no official CFP read) |
| 2026-12-02 | Candidate "certified delta coding" (CDC), not the weekly sweep: send-on-delta / event-triggered reporting; report-on-change for classifier outputs; video-analytics filtering and label reuse (NoScope, Reducto, Glimpse, FilterForward, InFi); semantic communication with age of information; conformal / risk-controlled skipping or caching; non-monotone and sequential CRC; hysteresis on sleep-staging labels. About 14 web searches, 12 abstract-page fetches. | 15 works added (ids 44-58); nearest for the lossy part is Lam Quoc 2026 (SSRN 7578377) | C1-C6: none for all 15 (no per-window payload certificate over >= 3 families). CDC lossless (send on change + heartbeat): high (ids 44, 48, 57). CDC lossy with CRC on held-label loss: partial (ids 52, 53, 54, 56), partial-to-high for id 52 | Do not claim lossless delta coding as a contribution; cite 44, 48, 57 for it. For lossy CDC, read the full text of id 52 before any novelty claim; cite 55 (monotonisation versus finite-grid accounting) when justifying the monotonised loss. See the 2026-12-02 section at the end |

The first sweep was run on 2026-10-14 (detail below). The next ones are due weekly; hard
checkpoints are W12, T−14 days and T−2 days before submission.

`lit-matrix.csv` is transcribed from PRD §3.3. Entries 11–12 were checked against their arXiv
abstracts by the PRD authors on 2026-10-10; nothing in it was re-verified in the implementation pass.

## 2026-10-14 sweep (detail for the table row above)

**Verdict.** Nothing found meets all three §3.4 kill criteria together, so there is no `high` hit and
no pivot is triggered. Two findings still require re-wording of claims. (1) AdaEdge (ICDE 2024) is
missing from PRD §3.3 and already does per-segment selection over a heterogeneous menu of 6 lossless
and 5 lossy time-series codecs on an edge device under bandwidth, storage and throughput limits, and
it scores a choice by agreement between the model's predictions on decompressed and on raw data. It
meets criterion (b) and most of (c); it does not meet (a): the paper calls itself best-effort, picks
by per-arm bandit averages, and offers no per-window certificate, safe set or risk bound. So neither
"selection over a heterogeneous representation menu" nor "agreement with the raw-data model as the
target" can be presented as new on their own; what remains for C1 is the per-window sufficiency
certificate and the any-selector statement of Proposition 1. (2) PRD §3.3 item 11 and matrix row 11
say Kalør & Ohtsuki select "models not payloads". Their system model has a set of encoder/decoder
pairs, and the experiments use WebP at four quality settings; the pair is chosen a priori from
channel statistics (not per sample), and the CRC loss is a missed true label in a prediction set
(not agreement with a raw model). The differentiation holds but must be re-stated on those grounds.
Beyond that: conformal guarantees on a transmitted payload exist for a single family (rows 20–23),
and the "bound one quantity, optimise the other" pattern exists for model cascades (rows 25–28), so
C1 is a combination of known parts applied to a payload menu. C3 has partial neighbours (ZipMate's
throughput model, Ng et al.'s closed-form queueing cross-overs); C6 has single-family neighbours
(ProgressFTX, Huang & Zhou, ARTOVeQ, Zhao et al.); C5 overlaps partly with AdaEdge's study of lossy
codecs against model agreement on UCR/UCI; nothing was found for C4 or for the Paderborn dataset in
an offloading setting, but those two were searched with one or two queries each.

**Screened.** 38 web queries (about 350 result links, with duplicates) + 5 arXiv API listings (94 of
99 entries read; one listing was truncated at 41 of 46) + Semantic Scholar and OpenAlex cited-by
lookups for both tracked papers. 37 papers opened; 2 were already in the matrix, 24 added, 11 rated
none.

**Queries.** PRD §19: "representation selection" edge offloading · "task-oriented" compression
conformal · "conformal" edge inference payload · "heterogeneous representation" semantic offloading ·
"sufficiency" certificate sensor data · "adaptive bitrate" machine perception · Paderborn bearing
edge cloud offloading adaptive compression representation. Follow-ups: conformal risk control ×
{semantic communication, task-oriented edge inference, split computing, early exit, split /
collaborative inference, remote inference, IoT selective transmission, video analytics
configuration, feature / image compression / token pruning / quantization} · adaptive compression
level selection per-sample with "risk control" OR "conformal" · codec selection / representation
switching per-sample with accuracy guarantee · "what to send" raw vs features vs latent · lossy
compression "downstream task" guarantee · goal-oriented communication "statistical guarantee" rate
selection · semantic "mode selection" bit/semantic switching · "Learn then Test" OR "conformal risk
control" routing / cascade · early exit "risk control" · progressive transmission
uncertainty-triggered refinement · break-even bandwidth "compress or not" closed-form · "phase
diagram" OR "regime map" OR "break-even" offloading · edge-cloud time-series compression benchmark
"trace-driven" · AdaEdge, VergeDB and follow-ups · time-series compressor selection under a
downstream ML accuracy constraint · bearing vibration edge-cloud adaptive compression (three
phrasings, two naming Paderborn / CWRU) · "conformal" bearing fault diagnosis / predictive
maintenance · title searches for both tracked papers. arXiv API: abs:conformal AND (offloading OR
"split computing" OR "edge inference" OR "semantic communication") · (conformal OR "risk control" OR
"learn then test") AND (compression OR codec OR bitrate OR "rate-distortion") AND (edge OR cloud OR
task OR downstream) · (bearing OR vibration OR "predictive maintenance" OR "condition monitoring")
AND (offloading OR "edge-cloud") AND (compression OR representation OR semantic OR bandwidth) ·
all:conformal AND ("edge AI" OR "edge-cloud" OR "remote inference" OR "task-oriented" OR
"goal-oriented" OR "split inference") · ("representation selection" OR "codec selection" OR
"adaptive compression" OR "task-aware compression") AND (edge OR IoT OR offloading).

**Cited-by.** arXiv 2506.11391: Semantic Scholar 0 entries, OpenAlex count 0. arXiv 2510.17543:
Semantic Scholar 1 entry (arXiv 2604.14251), OpenAlex count 0; web search also surfaced arXiv
2512.20012 and a monograph chapter (arXiv 2605.10351) from the same group.

**Works with partial overlap** (none rated `high`; evidence is in `lit-matrix.csv`):

| Id | Work | URL | Touches |
|---|---|---|---|
| 13 | AdaEdge, ICDE 2024 | https://par.nsf.gov/biblio/10613188 | C1, C2, C5 |
| 14 | VergeDB, CIDR 2021 | https://vldb.org/cidrdb/2021/vergedb-a-database-for-iot-analytics-on-edge-devices.html | C1 |
| 15 | ZipMate, HotEdge 2020 | https://www.usenix.org/system/files/hotedge20_paper_lu.pdf | C2, C3 |
| 16 | Huang & Zhou 2020 | https://arxiv.org/abs/2005.12235 | C1, C6 |
| 17 | Dynamic-Deep 2021 | https://arxiv.org/abs/2106.00606 | C1 |
| 18 | CD-CRC 2024 | https://arxiv.org/abs/2409.07902 | C1 |
| 19 | Conformal Lyapunov Optimization 2025 | https://arxiv.org/abs/2503.00486 | C1 |
| 20 | Conformal sparsification for edge-cloud speculative decoding 2025 | https://arxiv.org/abs/2510.09942 | C1 |
| 21 | Online conformal compression 2025 | https://arxiv.org/abs/2503.08340 | C1 |
| 22 | Prediction-powered communication 2025 | https://arxiv.org/abs/2509.24373 | C1 |
| 23 | Weighted conformal semantic communication, ICML 2026 workshop | https://icml.cc/virtual/2026/78447 | C1 |
| 24 | OCP-PLS 2025 | https://arxiv.org/abs/2503.14453 | C1 (audit / ACI loop) |
| 25 | Edge-cloud-expert cascades 2025 | https://arxiv.org/abs/2512.20012 | C1 |
| 26 | Calibrate-Then-Delegate 2026 | https://arxiv.org/abs/2604.14251 | C1 |
| 27 | Fast yet Safe, NeurIPS 2024 | https://arxiv.org/abs/2405.20915 | C1 |
| 28 | Conformal Arbitrage 2025 | https://arxiv.org/abs/2506.00911 | C1 |
| 29 | IB-MHT 2024 | https://arxiv.org/abs/2409.07325 | C1 |
| 30 | COOPERTRIM, ICLR 2026 | https://arxiv.org/abs/2602.13287 | C1 |
| 31 | MuSeCo 2024 | https://arxiv.org/abs/2405.08949 | C1 |
| 32 | ProgressFTX 2021 | https://arxiv.org/abs/2112.07244 | C6 |
| 33 | Zhao et al. 2026 | https://arxiv.org/abs/2601.14942 | C6 |
| 34 | ARTOVeQ 2025 | https://arxiv.org/abs/2501.02521 | C6 |
| 35 | Ng et al. 2025 | https://arxiv.org/abs/2504.15162 | C3 |
| 36 | Sagduyu & Erpek 2026 | https://arxiv.org/abs/2605.05514 | C3 |

**Opened and rated none** (not added to the matrix): arXiv 2507.06040 (EdgeCodec), 2604.05045
(PCA-Triage), 2503.13246 (SHRINK analytics), 2512.09319, 2604.23577 (RouteNLP), 2609.26625,
2609.01082, 2608.14991, 2606.22496, 2505.17604, 2601.18765.

**Not checked / limits.** Abstracts were read through a fetch tool that returns a close paraphrase
with short quotes, not the verbatim text; only AdaEdge (14 pages) and ZipMate (5 pages) were read as
PDFs, and Kalør & Ohtsuki was queried on its HTML full text (first 100k of 130k characters). All
other ratings are abstract-level. Google Scholar, IEEE Xplore and ACM DL were not searched directly;
Semantic Scholar keyword search returned HTTP 429. The cited-by indexes used may lag. IEEE Xplore
document 11431889 ("Reliable Real-Time Edge AI via Conformal Model Selection") surfaced as a possible
published version of arXiv 2506.11391 but could not be opened. Cardiff ORCA 157633 (QoS-aware choice
among autoencoders for compressive offloading) returned HTTP 403 and is not in the matrix. Cited-by
of Qu, Yang and Girgis (also named in §19) was not run. Whether any cascade paper (rows 25–28)
states an any-selector property like Proposition 1 was not checked. Matrix rows 1–10 were not
re-verified.

## 2026-12-02 CDC check (detail for the table row above)

**Scope.** Candidate CDC: the edge device holds f_raw (or an approximation) and sends a frame only when
the cloud's held decision should change. Lossless form ("b14delta"): send exactly on a change of
f_raw's decision, plus a heartbeat. Lossy form: stay silent despite a flip when a score is below a
threshold lambda, with lambda calibrated by CRC over exchangeable participants so that expected
disagreement between held label and f_raw is at most alpha; the loss is path-dependent and is
monotonised over the lambda grid. This check is separate from the C1-C6 criteria of PRD §3.4; the
matrix rows 44-58 carry a "CDC check" tag and an overlap rating for CDC.

**Lossless b14delta.** Works that already do the pattern: send-on-delta reporting (id 57; scalar
signals, heartbeat variants), change-triggered and end-to-end-difference sampling for a receiver that
holds the last update (id 44), label reuse by difference detectors against a reference network
(NoScope, id 48), threshold update policies on task-oriented age (ids 45, 46). None gives a risk
guarantee. The pattern is not new.

**Lossy CDC with a unit-level CRC certificate on a path-dependent loss.** No work found that does
this exact thing. Nearest, in order: (1) Lam Quoc 2026 (id 52): CRC with a per-event miss loss that
depends on the gate's schedule, a sliding-window online update and an ACI-style budget, for frame
skipping in video detection; differs in loss (missed detections, not held-label disagreement with a
reference classifier), no label hold or heartbeat, exchangeability at video level; read only through
a search summary because the SSRN page returned 403. (2) ToolChain-CRC (id 56): trajectory as the
exchangeable unit. (3) StreamLTT (id 54): certified policy region under history-dependent losses;
abstract silent on dependence on the policy's own past actions. (4) Aldirawi et al. (id 55): for
non-monotone grid losses, explicit finite-sample accounting is reported to be more stable than
monotonisation transforms; a reviewer may ask why CDC monotonises. (5) Conformal Cache (id 53):
calibrated reuse in generation, not sensor streams. Video filters (Reducto id 49, InFi id 50) calibrate
a threshold empirically with no distribution-free bound.

**Not checked / limits.** The SSRN paper (id 52), Reducto (id 49) and the ACM/UCLA PDFs could not be
opened; ratings for them rest on search summaries. Fetch-tool abstracts are paraphrases with short
quotes, not verbatim text. Glimpse and FilterForward were seen only in search summaries and are not
in the matrix. The wearable-activity-recognition transmission paper (62.3 % energy saved; ResearchGate
360443652) was seen only as a snippet and is not in the matrix. No work on hysteresis or
change-only reporting of sleep stages or ECG labels was opened; searches returned smoothing (majority
vote, Viterbi) and abstention papers only. Google Scholar, IEEE Xplore, ACM DL and cited-by indexes
were not queried. The PRD §19 seven-string sweep and the cited-by check of arXiv 2506.11391 and
2510.17543 were not re-run in this pass. Full texts of ids 54-56 were not read, so whether any of them
covers a loss that depends on the policy's own earlier actions is open. (Closed in part by the
full-text check below.)

## 2026-12-02 full-text check (ids 52, 54, 55, 56)

**Date / query.** 2026-12-02; full text of the four works nearest to CDC, read as PDF page images
(arXiv) where reachable. Question per work: is the controlled loss path-dependent on the policy's own
past actions; expected or high-probability; exchangeability unit; any hold or reuse of a previous
decision to save transmissions or compute.

**Results.**
- Lam Quoc 2026 (id 52, SSRN 7578377): NOT read. SSRN abstract page and Delivery.cfm returned HTTP 403;
  a further search found no arXiv, ResearchGate or GitHub copy. Only the abstract as relayed by a
  search summary: loss couples the gate schedule, sliding-window online CRC, cheaper certificate
  controls expected risk only. All four questions are unverified. Remains the nearest competitor for
  the lossy part; cite as abstract-level.
- StreamLTT (id 54, arXiv 2611.04062): read, main text and appendix. Risk is average predictable risk
  over one realised stream (martingale sum), FWER-controlled, high-probability (Thm 3.2 Hoeffding,
  finite-sample) or asymptotic (Thm 3.4 CLT). No exchangeable units. Losses are adapted to the
  filtration, which includes the decision, and two risks use previously revealed outcomes or the
  action a_i(theta); decisions for all candidate policies are formed on one shared stream. No hold or
  reuse of decisions, no transmission setting (forecasting only). Different guarantee and different
  loss structure from CDC; overlap partial (theory neighbour).
- Aldirawi et al. (id 55, arXiv 2604.01502v3): pages 1-9 and 16-23 read. Exchangeable (X,Y) pairs,
  per-example bounded loss on a finite grid, expected risk with excess sqrt(log m / n) and a matching
  lower bound; exact CRC if L_i is non-increasing (Prop 3). No sequential or path-dependent loss, no
  held decision. Section 5 (comparison with monotonisation approaches), Section 6, Section 7 and the
  supplement were not read. Not prior art for CDC; a fallback route to the monotonisation step.
- ToolChain-CRC (id 56, arXiv 2606.18467v1): pages 1-10 read (through Theorem 2). Expected risk
  (Thm 1), trajectory as exchangeable unit, actions inside a trajectory may be adaptive and dependent.
  Loss is Y_traj times an accept gate 1{S_traj <= lambda} with Assumption 1 (pointwise monotone in
  lambda); lambda does not feed back into the trajectory, so the loss is not path-dependent on the
  lambda-policy's own earlier decisions in the CDC sense. No hold or reuse; the anytime alarm stops or
  escalates. Drift Thm 2 is high-probability with a Wasserstein term. Later sections and appendix not
  read.

**Overlap with CDC.** ids 54, 55, 56: partial (neighbouring theory). id 52: partial-to-high, unverified.
No C1-C6 change.

**Action.** Safe sentence for CDC: among the works read in full text (ids 54, 55, 56) none controls, in
expectation over exchangeable units, a loss that depends on the policy's own earlier suppressions
through a held decision, and none holds or reuses a decision to save transmissions; Lam Quoc 2026 could
not be read and is the open item. Do not claim priority until id 52 is read. Ask a reviewer or the
author for the paper, or try a university SSRN proxy.

**Not checked.** Id 52 full text. Aldirawi Sections 5-7 and supplement, ToolChain-CRC after page 10.
Google Scholar, IEEE Xplore and ACM DL not searched. Other items in the 2026-12-02 CDC check were not
re-read.

## 2026-12-05 retry: Lam Quoc 2026 (id 52)

NOT read again. SSRN abstract page, Delivery.cfm, ssrn.com/abstract and the DOI all returned 403;
Semantic Scholar 429/404; Wayback 404; arXiv API 0 hits; Crossref has the title only. Abstract (via a
search summary, not verbatim): "Online Conformal Risk Control for Streaming Detection under Frame
Skipping and Drift", D. Lam Quoc, 37 pp., posted 2026-10-07; per-event miss loss coupling the gate
schedule, sliding-window online CRC, ACI-style budget; expected risk only, reported to exceed α in
31–44 % of deployments. Loss is missed detections, not held-label disagreement with a reference
classifier. Status unchanged: nearest competitor, cite at abstract level, claim no priority for CDC.
Remaining routes: e-mail the author or an institutional SSRN proxy (user's decision).
