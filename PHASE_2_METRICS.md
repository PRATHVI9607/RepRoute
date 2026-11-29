# RepRoute Phase 2 Metric Reference

Values are displayed only when the corresponding API field is present. Missing fields remain empty and are labeled unavailable in the UI.

| Metric | Definition | Unit | Backend source | Artifact / implementation source | Dashboard |
|---|---|---|---|---|---|
| Registered runs | Rows in readable root and transfer registries | runs | `/api/overview`, `/api/experiments` | `experiments/registry.parquet`, `transfer/*/experiments/registry.parquet` | Overview, Experiments |
| Processed windows | Count of rows in the dataset WindowSet `label` array | windows | `/api/datasets` | Configured NPZ WindowSet | Datasets |
| Class distribution | Count of WindowSet labels | windows/class | `/api/datasets` | Configured NPZ WindowSet labels | Datasets |
| Split units and folds | Fold count and partition unit counts from split manifest | units, folds | `/api/datasets` | `data/splits/*.json` | Datasets |
| Representation payload mean / q95 | Profiled serialized representation size; excludes framing | bytes/window | `/api/representations` | `experiments/e1/profile_table.csv` | Representation Laboratory |
| Wire mean | Profile mean payload plus `OVERHEAD_BYTES` from the frame implementation | bytes/window | `/api/representations` | `src/kai/contracts/frame.py` | Representation Laboratory |
| Compression ratio | Raw mean payload bytes divided by representation mean payload bytes | ratio | `/api/representations` | `experiments/e1/profile_table.csv` | Representation Laboratory |
| Encoding / decoding / cloud-head time | Recorded profile timing fields | ms | `/api/representations` | `experiments/e1/profile_table.csv` | Representation Laboratory |
| Macro F1 | Profile metric against dataset labels; not reference disagreement | score | `/api/representations` | `experiments/e1/profile_table.csv` | Representation Laboratory |
| Disagreement | Profile disagreement with the raw reference decision; not classification error | fraction | `/api/representations` | `experiments/e1/profile_table.csv` | Representation Laboratory |
| Calibration mean risk | Summary risk mean for the recorded method and target alpha | fraction | `/api/certification` | `experiments/e2/summary.json` | Certification |
| Unit mean risk | Unit-level mean risk as reported by certification summary | fraction | `/api/certification` | `experiments/e2/summary.json` | Certification |
| Calibration risk interval | Lower/upper interval reported for that calibration summary key | fraction | `/api/certification` | `experiments/e2/summary.json` | Certification table |
| Fold-level safe-set size | Number of representations in the recorded safe set for that fold and certification variant; membership identities are not included | representations/fold | `/api/certification` | `experiments/e2/results.parquet` | Certification |
| Fold-level worst-policy risk | Worst-policy risk recorded for the fold and certification variant | fraction | `/api/certification` | `experiments/e2/results.parquet` | Certification scatter/table |
| Fold-level calibration sample count | Calibration units recorded for the fold result | units | `/api/certification` | `experiments/e2/results.parquet` | Certification table |
| Policy wire bytes, latency, violations | Per-policy aggregate fields as written by the experiment; `bytes` is mean `res.wire_bytes`, including frame overhead | wire bytes/window, ms, fraction | `/api/selection-cost` | `src/kai/bench/evaluate.py` and `experiments/e3/by_policy.csv` | Selection & Cost |
| Energy | Experiment-provided model estimate; not a physical measurement | J (modelled) | `/api/selection-cost` | `experiments/e3/by_policy.csv` and research results documentation | Selection & Cost |
| Measured / simulated latency | Runtime summary observation, fields explicitly labeled by backend result | ms | `/api/network-runtime` | E7/E7d `summary.json` | Network & System |
| Hypothesis p and Holm p | Reported test values and preregistered Holm correction | probability | `/api/hypotheses` | `docs/research/results.md` | Experiments & Results |
| Hypothesis status | Supported only when the experiment threshold passes and reported Holm adjusted p < 0.05; otherwise not supported, exploratory or not evaluated | categorical | `/api/hypotheses` | Summary artifacts plus `docs/research/hypotheses.md`, `docs/research/results.md` | Experiments & Results |
| Artifact mtime / size | File metadata, not scientific freshness or validity | UTC / bytes | `/api/artifacts` | Indexed experiment artifact files | Research Artifacts |
| Dataset configured status | Matching YAML configuration exists | categorical | `/api/datasets` | `configs/dataset/*.yaml` | Datasets & Models |
| Dataset processed status | Configured WindowSet NPZ exists and its labels can be read | categorical | `/api/datasets` | Configured `data/processed/*.npz` within its matching workspace | Datasets & Models |
| Dataset evaluated status / workspace run count | Registry rows assigned by dataset-specific registry workspace; this does not prove the source NPZ is currently present | categorical / runs | `/api/datasets` | `experiments/registry.parquet`, `transfer/*/experiments/registry.parquet` | Datasets & Models |
| Configured modality, sample rate and window length | Loader source constants and its documented `build_windowset` default; PU 16k value is the preparation command documented in its config | modality / Hz / samples | `/api/datasets` | `src/kai/data/*.py`, `configs/dataset/*.yaml` | Datasets & Models |
| Registry counts by workspace | Rows read from the root registry and separate transfer registries | runs | `/api/overview` | Root and transfer `registry.parquet` files | Overview |
| Run dataset label | Explicit `params.dataset` when present; otherwise a workspace-derived label, visibly identified as workspace provenance | categorical | `/api/experiments`, `/api/runs/{run_id}` | Serialized RunRecord `params`, registry file path, matching dataset config | Experiments & Results |
| Run policy label | Serialized `params.policy`; otherwise “Not recorded” | categorical | `/api/experiments`, `/api/runs/{run_id}` | RunRecord `params`; aggregate policy files have no run-level join key | Experiments & Results |
| E1 profile fold count | Number of folds recorded in E1 summary | folds | `/api/representations` | `experiments/e1/summary.json` | Representation Laboratory |
| E1 profile generation timestamp / freshness | Unavailable when the artifact contains no generation timestamp; filesystem mtime is not substituted | timestamp / categorical | `/api/representations` | `experiments/e1/profile_table.csv` and summary | Representation Laboratory |
| E2 expected disagreement risk | For V0/V1, mean safe-set loss over test windows; V2 records greedy-policy loss | fraction | `/api/certification` | E2 `summary.json`, implementation in `src/kai/bench/experiments.py` | Certification Analysis |
| E2 safe-set worst-policy risk | Risk of the worst admissible policy as recorded per fold | fraction | `/api/certification` | E2 `results.parquet`, `risk_worst_policy` | Certification Analysis |
| E2 conditional certified risk / certified coverage | Not recorded in E2 artifacts; remains explicitly unavailable | fraction | `/api/certification` | No source field in E2 summary/result artifacts | Certification Analysis |
| Selection payload bytes | Recorded policy mean wire bytes minus source-defined frame overhead when the result provides both | bytes/window | `/api/selection-cost` | E3 `by_policy.csv`; `src/kai/contracts/frame.py` | Selection & Cost |
| Network observation count | Parsed only from the recorded environment statement when it includes “N windows per rate” | observations/setting | `/api/network-runtime` | E7/E7d summary `backend` and rows | Network & System |
| Network delivery rate | Recorded `delivered_real` field exposed with a UI-friendly `delivery_rate` name | fraction | `/api/network-runtime` | E7/E7d summary rows | Network & System |

## Unavailable in current artifacts

Per-window decision traces and selected-representation counts, safe-set membership composition, edge/cloud queue and compute traces, per-scenario cost decomposition, and measured physical energy are not exposed by the current experiment artifacts. The API returns explicit unavailable statuses for those analyses. No class statistics are inferred from dataset names or descriptions.
