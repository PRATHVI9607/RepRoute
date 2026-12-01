# ADR 0031 — Deciding on the edge as a menu option (exploratory)

Date: 2026-12-01. Status: proposed. **Exploratory**: decided after the results of all datasets
were seen, in particular that b14 (f_raw on the edge) cost less than `kai_esc` on all five datasets
where both ran (`docs/research/improvement-plan.md` §5). No pre-registered policy,
threshold or verdict changes.

## Context

Kai's menu offers, per window, raw or a cheaper representation sent to the cloud. b14 is a fixed
baseline that runs f_raw on the edge and sends its one-byte decision. When the edge is fast enough,
b14 beats every Kai policy, but Kai cannot choose it, because it is not on the menu.

## Decision

- **Policy `kai_s1_v0_edge` (E3, main zoo only).** It is `kai_s1_v0`'s selector (`GreedySafe`) and
  certifier (the same V0 λ̂), on b14's cost model (`evaluate.edge_model`). Column 0 means
  "run f_raw on the edge, send 1 byte" instead of "send raw". Columns 1..K are unchanged.
- **Certificate.** Column 0 reproduces f_raw's decision, so d = 0 for it, as for raw. The safe set and
  λ̂ are those of `kai_s1_v0`. The guarantee has V0's status: an expected bound on the joint rate
  (certified and disagreeing) per offered window (`risk_certified_joint`), not on `risk_certified`,
  under exchangeable windows; no guarantee on leave-units-out folds. d = 0 for column 0 assumes the
  edge f_raw (same weights, CPU) decides exactly as the cloud f_raw; edge/cloud agreement was not
  measured (b14 shares this assumption). It covers certified decisions only, measured
  as agreement with f_raw, not accuracy.
- **Edge cost of column 0.** It is b14's measured time: f_raw's stored head time × `edge_slowdown`, or
  the measured edge head time. Probe and predictor run on every window, as in `kai_s1_v0`.
- **Audits.** Audits of non-raw decisions send the edge's f_raw decision (1 B, f_raw's edge time),
  not a raw copy, so audit costs differ from `kai_s1_v0`'s whenever p_audit > 0. The E3 grid has
  p_audit = 0 (audits run only in E6), so no E3 number is affected.
- **Memory.** The edge holds f_raw, the predictor and every encoder (`required_bytes`).

## Consequences

- The policy is not guaranteed to cost no more than b14. It also pays the probe and predictor on
  every window, which b14 does not. GreedySafe plans with modelled costs, while E3 reports realised
  costs.
- On a slow edge (S-H3′, k = 10) column 0 becomes expensive, and the policy falls back to the
  cloud menu.
- On datasets whose f_raw runs on the cloud GPU (w2v), column 0 uses the profiled CPU time, as b14 does.
- It needs the theory-reviewer before any number is quoted. Every result is exploratory.
- Tests: `tests/unit/test_kai_edge_policy.py`.
