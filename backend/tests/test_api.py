from __future__ import annotations

import json
from pathlib import Path

import pytest
from app import main, repository
from fastapi.testclient import TestClient

from kai.contracts.decision_trace import DecisionTraceWriter, TraceProvenance

client = TestClient(main.app)


def test_health_and_representation_contract_are_repository_backed() -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    response = client.get("/api/representations")
    assert response.status_code == 200
    body = response.json()
    assert body["items"]
    assert body["items"][0]["id"] == "r0_raw"
    assert "payload_mean_bytes" in body["items"][0]
    assert "representations" not in body


def test_registry_unavailable_is_explicit(monkeypatch) -> None:
    monkeypatch.setattr(repository, "all_registry_records", lambda: ([], ["not present"]))
    response = client.get("/api/overview")
    assert response.status_code == 200
    assert response.json()["run_count"] is None
    assert response.json()["registry"]["status"] == "unavailable"
    assert response.json()["registry"]["reason"] == "not present"


def test_summary_absence_is_not_zero_or_success() -> None:
    response = client.get("/api/results/summary?experiment=missing_phase2_fixture")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["summary"] is None
    assert "Not available" in response.json()["reason"]


def test_safe_path_blocks_repository_escape(tmp_path) -> None:
    assert repository.safe_path(tmp_path, "../outside") is None
    assert repository.safe_path(tmp_path, "inside.json") == tmp_path / "inside.json"


def test_non_finite_json_values_are_sanitized(tmp_path) -> None:
    artifact = tmp_path / "summary.json"
    artifact.write_text('{"risk": NaN, "upper": Infinity}', encoding="utf-8")
    assert repository.read_json(artifact) == {"risk": None, "upper": None}
    assert repository.sanitize({"nested": [float("inf")]}) == {"nested": [None]}


def test_corrupt_json_is_reported_as_missing_not_as_zero(tmp_path) -> None:
    artifact = tmp_path / "broken.json"
    artifact.write_text('{"risk":', encoding="utf-8")
    assert repository.read_json(artifact) is None


def test_missing_and_corrupt_parquet_artifacts_are_explicit(tmp_path) -> None:
    missing_rows, missing_error = repository.parquet_records(tmp_path / "missing.parquet")
    assert missing_rows is None
    assert "not present" in (missing_error or "")
    corrupt = tmp_path / "broken.parquet"
    corrupt.write_bytes(b"not a parquet file")
    corrupt_rows, corrupt_error = repository.parquet_records(corrupt)
    assert corrupt_rows is None
    assert "could not be read" in (corrupt_error or "")


def test_representation_metrics_match_profile_csv() -> None:
    profile_file = repository.DATA_ROOT / "experiments/e1/profile_table.csv"
    raw_rows, error = repository.csv_records(profile_file)
    assert error is None and raw_rows
    response = client.get("/api/representations")
    assert response.status_code == 200
    body = response.json()
    observed = {row["id"]: row for row in body["items"]}
    source = {row["rep_id"]: row for row in raw_rows}
    for rep_id, profile in source.items():
        row = observed[rep_id]
        assert row["payload_mean_bytes"] == pytest.approx(profile["size_mean_bytes"])
        assert row["payload_q95_bytes"] == pytest.approx(profile["size_q95_bytes"])
        assert row["disagreement_vs_reference"] == pytest.approx(profile["disagreement_mean"])
        assert row["macro_f1_vs_labels"] == pytest.approx(profile["macro_f1_mean"])
        assert row["compression_ratio"] == pytest.approx(
            source["r0_raw"]["size_mean_bytes"] / profile["size_mean_bytes"]
        )


def test_e2_safe_set_fold_results_match_authoritative_parquet() -> None:
    source_file = repository.DATA_ROOT / "experiments/e2/results.parquet"
    source_rows, error = repository.parquet_records(source_file)
    assert error is None and source_rows
    source = next(row for row in source_rows if "safe_set_size" in row)
    response = client.get("/api/certification?experiment=e2")
    assert response.status_code == 200
    body = response.json()
    assert body["safe_set_results_status"] == "available"
    observed = next(
        row for row in body["safe_set_results"]
        if row["fold"] == source["fold"] and row["variant"] == source["variant"] and row["alpha"] == source["alpha"]
    )
    for key in ("risk", "risk_worst_policy", "safe_set_size", "non_raw_available", "n_calib", "n_test"):
        if key in source:
            assert observed[key] == pytest.approx(source[key])
    assert body["safe_set_composition"]["status"] == "unavailable"


def test_hypothesis_verdicts_keep_negative_findings_and_holm_values() -> None:
    response = client.get("/api/hypotheses")
    assert response.status_code == 200
    body = response.json()
    by_id = {item["id"]: item for item in body["items"]}
    assert set(by_id) == {"H1", "H2a", "H2b", "H3", "H4", "H5", "H6", "H7"}
    assert by_id["H1"]["holm_adjusted_p_value"] == pytest.approx(1.0)
    assert by_id["H1"]["threshold_pass"] is False
    assert by_id["H1"]["status"] == "not_supported"
    assert by_id["H5"]["holm_adjusted_p_value"] == pytest.approx(1.0)


def test_dashboard_endpoints_return_structured_responses() -> None:
    paths = (
        "/api/health", "/api/project", "/api/overview", "/api/datasets",
        "/api/representations", "/api/certification", "/api/selection-cost",
        "/api/network-runtime", "/api/hypotheses", "/api/experiments",
        "/api/experiments/catalog?prefix=e3", "/api/results/summary",
        "/api/decisions", "/api/artifacts", "/api/hypotheses/source",
    )
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, (path, response.text)
        assert response.headers["content-type"].startswith("application/json")


def test_decision_trace_is_explicitly_unavailable_without_decision_log(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)  # no fold tables, whatever is on disk
    response = client.get("/api/decisions?experiment=not-a-real-experiment")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert "Per-window decision records" in response.json()["reason"] or "Per-window decision" in response.json()["reason"]


def test_versioned_decision_trace_endpoints_paginate_and_expose_stages(monkeypatch, tmp_path) -> None:
    import json

    run_id = "trace-run-1"
    trace_dir = tmp_path / "decision-traces"
    trace_dir.mkdir()
    trace_path = trace_dir / f"{run_id}.jsonl"
    manifest = {"record_type": "manifest", "schema_version": 1, "provenance": {"run_id": run_id, "dataset_id": "pu-v1", "experiment_id": "e7", "seed": 5}}
    records = [
        {"record_type": "window", "schema_version": 1, "run_id": run_id, "window_id": i,
         "selection": {"selected_representation_id": "r0_raw"},
         "transmission": {"status": "delivered"}, "cloud": {"prediction": i % 2},
         "input": {"dataset_id": "pu-v1"}, "candidates": []}
        for i in (21, 22, 23)
    ]
    footer = {"record_type": "footer", "schema_version": 1, "complete": True, "window_count": len(records)}
    trace_path.write_text("\n".join(json.dumps(row) for row in [manifest, *records, footer]) + "\n", encoding="utf-8")
    monkeypatch.setattr(main, "TRACE_DIR", trace_dir)
    registry_rows = [{"run_id": run_id, "experiment": "e7", "params": {"dataset": "pu-v1"}, "registry_workspace": "root", "registry_source": "experiments/registry.parquet", "metrics": {}}]
    monkeypatch.setattr(main, "registry_rows", lambda: (registry_rows, []))

    listing = client.get("/api/decision-traces/runs?dataset=pu-v1&experiment=e7").json()
    assert listing["available_count"] == 1
    assert listing["items"][0]["trace_available"] is True

    summary = client.get(f"/api/decision-traces/runs/{run_id}/summary").json()
    assert summary["window_count"] == 3
    assert summary["representation_counts"] == {"r0_raw": 3}

    page = client.get(f"/api/decision-traces/runs/{run_id}/windows?offset=1&limit=1").json()
    assert page["total"] == 3
    assert [row["window_id"] for row in page["items"]] == [22]
    detail = client.get(f"/api/decision-traces/runs/{run_id}/windows/22").json()
    assert detail["item"]["cloud"]["prediction"] == 0
    stage = client.get(f"/api/decision-traces/runs/{run_id}/windows/22/stages/selection").json()
    assert stage["data"]["selected_representation_id"] == "r0_raw"
    assert client.get(f"/api/decision-traces/runs/{run_id}/windows/22/stages/arbitrary").status_code == 422


def test_historical_run_without_trace_has_explicit_trace_status(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(main, "TRACE_DIR", tmp_path / "no-traces")
    rows = [{"run_id": "historic-1", "experiment": "e3", "params": {"dataset": "pu-v1"}, "registry_workspace": "root", "registry_source": "experiments/registry.parquet", "metrics": {}}]
    monkeypatch.setattr(main, "registry_rows", lambda: (rows, []))
    response = client.get("/api/decision-traces/runs/historic-1/summary")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert "historical run" in response.json()["reason"]


def test_trace_writer_persists_versioned_records_and_never_overwrites(tmp_path) -> None:
    import json

    path = tmp_path / "decision-traces" / "run-123.jsonl"
    provenance = TraceProvenance(
        run_id="run-123", dataset_id="pu-v1", experiment_id="e7", fold=2,
        repeat=0, seed=17, git_sha="abc123", config_hash="cfg123", bundle_id="bundle1",
    )
    writer = DecisionTraceWriter(path, provenance)
    row = {
        "window_id": 9, "timestamp_utc": "2026-11-22T00:00:00+00:00",
        "candidates": [{"representation_id": "r0_raw", "predictor_score": None, "eligible": True}],
        "certification": {"variant": "v0", "alpha": 0.05, "threshold": 0.1},
        "cost_evaluation": {"bandwidth_bps": 1000.0}, "selection": {"selected_representation_id": "r0_raw"},
        "encoding": {"payload_bytes": 8}, "transmission": {"status": "delivered"}, "cloud": {"prediction": 1},
    }
    try:
        writer.write_window(row)
        writer.write_window({**row, "window_id": 10})
    finally:
        writer.close()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["record_type"] == "manifest" and records[0]["schema_version"] == 1
    assert records[0]["provenance"]["run_id"] == "run-123"
    assert [entry["window_id"] for entry in records[1:-1]] == [9, 10]
    assert records[-1] == {"schema_version": 1, "record_type": "footer", "complete": True, "window_count": 2}
    with pytest.raises(FileExistsError):
        DecisionTraceWriter(path, provenance)


def test_trace_provenance_rejects_path_traversal_run_ids() -> None:
    with pytest.raises(ValueError):
        TraceProvenance(run_id="../outside")


def test_artifact_preview_rejects_unindexed_paths() -> None:
    response = client.get("/api/artifacts/preview", params={"path": "../../outside.json"})
    assert response.status_code == 404


def test_comparison_uses_dataset_protocol_and_shared_metric_provenance(monkeypatch) -> None:
    rows = [
        {"run_id": "a", "experiment": "e3", "config_hash": "run-a", "params": {"dataset": "d", "policy": "p1"}, "metrics": {"latency": 2.0, "bytes": 10.0}},
        {"run_id": "b", "experiment": "e3", "config_hash": "run-b", "params": {"dataset": "d", "policy": "p1"}, "metrics": {"latency": 3.0, "bytes": 12.0}},
        {"run_id": "x", "experiment": "e3", "config_hash": "c", "params": {"dataset": "other"}, "metrics": {"latency": 4.0}},
        {"run_id": "w", "experiment": "e3_alt", "config_hash": "c", "params": {"dataset": "d"}, "metrics": {"latency": 4.0}},
        {"run_id": "t", "experiment": "e4", "config_hash": "c", "params": {"dataset": "d"}, "metrics": {"latency": 4.0}},
        {"run_id": "caveat", "experiment": "e3_slow10", "config_hash": "c", "params": {"dataset": "d", "workload": "slow10"}, "metrics": {"latency": 5.0, "queue": 2.0}},
        {"run_id": "missing", "experiment": "e3_missing", "config_hash": "c", "params": {"dataset": "d"}, "metrics": {"latency": 5.0}},
    ]
    metadata = {
        "e3": {"split_id": "split-a", "folds": "f0,f1", "config_hash": "cfg-a"},
        "e3_slow10": {"split_id": "split-a", "folds": "f0,f1", "config_hash": "cfg-b"},
        "e3_alt": {"split_id": "split-b", "folds": "f0,f1", "config_hash": "cfg-a"},
        "e4": {"split_id": "split-a", "folds": "f0,f1", "config_hash": "cfg-a"},
        "e3_missing": None,
    }
    monkeypatch.setattr(repository, "all_registry_records", lambda: (rows, []))
    monkeypatch.setattr(main.repo, "read_json", lambda path: metadata.get(path.parent.name))

    def compare(*ids: str):
        return client.get("/api/experiments/compare", params=[("run_ids", run_id) for run_id in ids]).json()

    strict = compare("a", "b")
    assert strict["status"] == "compatible"
    assert strict["category"] == "strictly_comparable"
    assert {row["metric"] for row in strict["metrics"]} == {"latency", "bytes"}
    assert strict["metrics"][0]["delta_vs_first"]["a"] == 0.0

    different_dataset = compare("a", "x")
    assert different_dataset["status"] == "incompatible"
    assert "dataset/task" in different_dataset["reason"]

    different_split = compare("a", "w")
    assert different_split["status"] == "incompatible"
    assert "evaluation split protocol" in different_split["reason"]

    different_task_family = compare("a", "t")
    assert different_task_family["status"] == "incompatible"
    assert "experiment/metric family" in different_task_family["reason"]

    caveated = compare("a", "b", "caveat")
    assert caveated["status"] == "compatible_with_caveats"
    assert [row["metric"] for row in caveated["metrics"]] == ["latency"]
    assert caveated["metrics"][0]["delta_vs_first"]["caveat"] == 3.0
    assert "descriptive comparison" in caveated["reason"]

    missing = compare("a", "missing")
    assert missing["status"] == "cannot_establish"
    assert "split_id" in missing["reason"]

    duplicate = client.get("/api/experiments/compare", params=[("run_ids", "a"), ("run_ids", "a")])
    assert duplicate.status_code == 422


def test_dataset_classification_and_processing_are_separate() -> None:
    response = client.get("/api/datasets")
    assert response.status_code == 200
    body = response.json()
    by_id = {row["id"]: row for row in body}
    assert len(body) == len({row["id"] for row in body})  # one row per dataset, whatever is configured
    assert {"pu-v1", "har-v1", "hust-v1", "sleepedf-v2", "ptbxl-v1", "hmc-v1", "icentia-v1", "uored-v1"} <= set(by_id)
    assert by_id["pu-v1"]["designation"] == "primary benchmark"
    assert by_id["pu-v1"]["configuration_variants"] == ["pu", "pu16k"]
    assert {row["window_samples"] for row in by_id["pu-v1"]["window_variants"]} == {4096, 16384}
    assert by_id["har-v1"]["designation"] == "transfer / sanity check"
    assert by_id["hust-v1"]["designation"] == "transfer bearing"
    assert by_id["sleepedf-v2"]["designation"] == "transfer"
    assert by_id["ptbxl-v1"]["designation"] == "transfer"
    assert by_id["hmc-v1"]["designation"] == "additional sleep-staging dataset"
    assert by_id["icentia-v1"]["designation"] == "additional ECG dataset"
    assert by_id["uored-v1"]["designation"] == "transfer bearing"
    assert all(row["configured_status"] == "configured" for row in body)
    assert all(row["processed_status"] in {"processed", "not present"} for row in body)  # depends on local data
    assert by_id["hmc-v1"]["evaluated_status"] == "not evaluated"
    assert by_id["har-v1"]["evaluated_status"] == "evaluated"


def test_registry_metadata_resolution_and_run_count_reconciliation() -> None:
    overview_response = client.get("/api/overview")
    assert overview_response.status_code == 200
    overview = overview_response.json()
    import pyarrow.parquet as pq

    counts = overview["registry_counts"]
    transfer = sum(pq.read_metadata(f).num_rows for f in repository.DATA_ROOT.glob("transfer/*/experiments/registry.parquet"))
    root = repository.DATA_ROOT / "experiments/registry.parquet"
    root_rows = pq.read_metadata(root).num_rows if root.exists() else 0
    assert counts["root_paderborn"] == root_rows
    assert counts["transfer"] == transfer  # counted from disk: grows with every new dataset
    assert counts["total_readable"] == root_rows + transfer == overview["run_count"]
    assert counts["source"] == "experiments/registry.parquet plus transfer/*/experiments/registry.parquet"
    runs = client.get("/api/experiments?dataset=har-v1&limit=2").json()["items"]
    assert runs
    assert all(row["registry_workspace"] == "har" for row in runs)
    assert all(row["dataset_label"] == "har-v1" for row in runs)
    assert all(row["policy_label"] == "Not recorded" for row in runs)
    assert all("empty" in row["policy_resolution"].lower() for row in runs)


def test_global_search_returns_repository_backed_grouped_results() -> None:
    response = client.get("/api/search?q=r6_bottleneck")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] >= 1
    group = next(group for group in body["groups"] if group["kind"] == "Representations")
    assert group["items"][0]["title"] == "r6_bottleneck"
    run_id = repository.all_registry_records()[0][0]["run_id"]
    run_search = client.get(f"/api/search?q={run_id}").json()
    assert any(group["kind"] == "Run IDs" for group in run_search["groups"])
    assert client.get("/api/search?q=unknown-not-present").json()["total"] == 0


def test_certification_filters_to_selected_real_experiment_artifact() -> None:
    response = client.get("/api/certification?experiment=e2&dataset=har-v1&alpha=0.05&variant=v0")
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "transfer/har/experiments/e2/summary.json"
    assert body["records"]
    assert all(row["alpha"] == pytest.approx(0.05) and row["method"] == "v0" for row in body["records"])
    assert all(row["alpha"] == pytest.approx(0.05) and row["variant"] == "v0" for row in body["safe_set_results"])
    assert body["conditional_certified_risk_status"] == "unavailable"
    assert body["certified_coverage_status"] == "unavailable"


def test_representation_context_has_no_invented_generation_timestamp() -> None:
    body = client.get("/api/representations").json()
    assert len(body["items"]) == 13
    assert sum(row["profile_available"] for row in body["items"]) == 9
    assert body["experiment"] == "e1"
    assert body["dataset_context"] == "pu-v1"
    assert body["fold_count"] == 15
    assert body["generation_timestamp"] is None
    assert body["freshness_status"] == "unknown"
    assert body["items"][0]["payload_mean_bytes"] == pytest.approx(8192)


def test_network_observations_expose_source_environment_and_delivery_field() -> None:
    body = client.get("/api/network-runtime?experiment=e7").json()
    assert body["experiment"] == "e7"
    assert body["observations_per_setting"] == 300
    assert "loopback" in body["measurement_classification"]
    assert "same laptop" in body["test_environment"]
    assert body["rows"][0]["delivery_rate"] == body["rows"][0]["delivered_real"]


FIXTURE_WORK = Path(__file__).resolve().parents[2] / "frontend/tests/fixtures/work"


@pytest.fixture
def work(monkeypatch):
    monkeypatch.setattr(repository, "DATA_ROOT", FIXTURE_WORK)
    return FIXTURE_WORK


def test_demo_summary_and_stream(work) -> None:
    summary = client.get("/api/demo/summary").json()
    assert set(summary["policies"]) == {"b14", "b14_delta", "kai_cdc"}
    stream = client.get("/api/demo/stream/kai_cdc").json()
    assert stream["n_windows"] == summary["n_windows"] == len(stream["windows"])
    assert stream["windows"][0]["sent"] is True


@pytest.mark.parametrize("policy", ["..%2Fsummary", "other", "B14"])
def test_demo_stream_policy_whitelist(work, policy) -> None:
    assert client.get(f"/api/demo/stream/{policy}").status_code == 404


def test_demo_stream_rejects_invalid_rows(work, monkeypatch, tmp_path) -> None:
    (tmp_path / "experiments/demo").mkdir(parents=True)
    (tmp_path / "experiments/demo/b14.jsonl").write_text('{"window_id": 0, "label": 9}\n')
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    assert client.get("/api/demo/stream/b14").status_code == 422
    assert client.get("/api/demo/summary").status_code == 404


def test_delta_results_lists_datasets_from_folders(work) -> None:
    body = client.get("/api/delta-results").json()
    assert body["status"] == "exploratory"
    assert [d["dataset"] for d in body["datasets"]] == ["har", "shhs"]
    assert "kai_cdc/cost_reduction_vs_b14_ci_lo" in body["datasets"][1]["summary"]


def test_confirmatory_verdicts_as_written(work) -> None:
    body = client.get("/api/confirmatory/shhs").json()
    verdicts = {r["hypothesis"]: r["verdict"] for r in body["rows"]}
    assert verdicts == {"S-H3′": "not supported", "S-H2a": "supported", "S-H5": "supported", "S-H6": "supported"}
    assert client.get("/api/confirmatory/..%2Fx").status_code in (404, 422)
    assert client.get("/api/confirmatory/nope").status_code == 404


def test_experiments_sort_seed_numerically(monkeypatch) -> None:
    rows = [{"run_id": str(s), "seed": s, "params": {}} for s in (10, 2, 1)]
    monkeypatch.setattr(main, "registry_rows", lambda: (rows, []))
    body = client.get("/api/experiments?sort_by=seed&descending=false").json()
    assert [row["seed"] for row in body["items"]] == [1, 2, 10]


def test_experiment_catalog_names_the_transfer_dataset(monkeypatch, tmp_path) -> None:
    exp = tmp_path / "transfer" / "har" / "experiments" / "e3_x"
    exp.mkdir(parents=True)
    (exp / "summary.json").write_text("{}")
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    items = client.get("/api/experiments/catalog?prefix=e3").json()["items"]
    assert [item["dataset"] for item in items] == ["har"]


def test_csv_records_keep_leading_zero_ids(tmp_path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("id,x,z\n0001,0.5,0\n")
    rows, error = repository.csv_records(path)
    assert error is None
    assert rows == [{"id": "0001", "x": 0.5, "z": 0.0}]


def test_context_results_endpoint(work) -> None:
    body = client.get("/api/context-results").json()
    assert body["status"] == "exploratory"
    assert body["datasets"][0]["candidates"]
    assert body["speech_w2v"]["macro_f1"] == pytest.approx(0.9688629264317747)


def test_context_results_missing_is_404(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    assert client.get("/api/context-results").status_code == 404
    assert client.get("/api/demo/night").status_code == 404


def test_bench_evidence_exposes_committed_shhs_results(work) -> None:
    response = client.get("/api/bench/evidence")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "available"
    assert "Recorded evidence only" in body["notice"]
    assert body["unavailable"] == []
    sections = {section["id"]: section for section in body["sections"]}
    assert list(sections) == ["shhs", "sleepedf", "device"]

    for section in body["sections"]:
        for source in section["sources"]:
            assert not source.startswith("/")
            assert ".." not in source

    shhs = sections["shhs"]
    assert shhs["status"] == "confirmatory"
    hypotheses = {row["hypothesis"]: row for row in shhs["hypotheses"]}
    assert hypotheses["S-H2a"]["verdict"] == "supported"
    assert hypotheses["S-H5"]["verdict"] == "supported"
    assert hypotheses["S-H6"]["verdict"] == "supported"
    assert hypotheses["S-H3′"]["verdict"] == "not supported"
    assert hypotheses["S-H2a"]["holm_p"] == "0.0136"
    shhs_metrics = {metric["label"]: metric for metric in shhs["metrics"]}
    cost = shhs_metrics["Lower total cost vs best single family"]
    assert cost["value"] == "31.3%"
    assert "30.1" in cost["detail"]
    assert "33.9" in cost["detail"]
    assert "S-H3′ not supported" in shhs["summary"]
    assert "S-H6 supported" in shhs["summary"]
    assert "docs/research/results-shhs.md" in shhs["sources"]
    assert "transfer/shhs/experiments/e5/summary.json" in shhs["sources"]
    assert shhs_metrics["Cost on a slow edge (vs B4 and raw edge)"]["value"] == "not supported"
    assert "cost-budget" not in json.dumps(shhs)
    shhs_caveats = " ".join(shhs["caveats"])
    assert "non-inferiority" in shhs_caveats
    assert "+1 pp" in shhs_caveats
    assert "50% margin" in shhs_caveats
    assert "α = 0.02 was chosen after seeing other datasets" in shhs_caveats


def test_bench_evidence_exposes_exploratory_sleep_and_device_results(work) -> None:
    body = client.get("/api/bench/evidence").json()
    sections = {section["id"]: section for section in body["sections"]}

    sleep = sections["sleepedf"]
    assert sleep["status"] == "exploratory"
    sleep_metrics = {metric["label"]: metric for metric in sleep["metrics"]}
    assert sleep_metrics["Night macro-F1 (two-sided vs raw)"]["value"] == "73.3% vs 72.0%"
    assert sleep_metrics["Wire data"]["value"] == "15,283 B"
    assert "54,027 B" in sleep_metrics["Wire data"]["detail"]
    assert "71.7%" in sleep_metrics["Wire data"]["detail"]
    assert any("one night" in caveat.lower() for caveat in sleep["caveats"])
    assert "kai_cdc" in sleep["summary"]
    assert "b14" in sleep_metrics["Wire data"]["detail"]
    assert "decision frame" in sleep_metrics["Wire data"]["detail"]
    assert any("separate recorded" in caveat.lower() for caveat in sleep["caveats"])

    device = sections["device"]
    assert device["status"] == "exploratory"
    device_metrics = {metric["label"]: metric for metric in device["metrics"]}
    assert device_metrics["Soak delivery"]["value"] == "500/500"
    assert "17.0 ms" in device_metrics["Soak delivery"]["detail"]
    assert "23.5 ms" in device_metrics["Soak delivery"]["detail"]
    assert device_metrics["Fault recovery"]["value"] == "4/4 pass"
    assert "19.1" in device_metrics["Fault recovery"]["detail"]
    assert "51.0" in device_metrics["Fault recovery"]["detail"]
    tls = device_metrics["mTLS vs plain TCP"]
    assert "74.7" in tls["value"]
    assert "143.6" in tls["detail"]
    assert "overhead" not in json.dumps(tls)
    assert device_metrics["Simulator latency check"]["value"] == "not met"
    assert "0.323" in device_metrics["Simulator latency check"]["detail"]
    assert device_metrics["Cloud load at K=32"]["value"] == "1,593 windows/s"
    assert "15.4%" in device_metrics["Cloud load at K=32"]["detail"]
    caveat_text = " ".join(device["caveats"]).lower()
    assert "power saving" in caveat_text
    assert "exploratory" in caveat_text


def test_bench_evidence_reports_missing_artifacts_as_unavailable(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    body = client.get("/api/bench/evidence").json()
    assert body["status"] == "unavailable"
    assert body["sections"] == []
    assert {item["id"] for item in body["unavailable"]} == {"shhs", "sleepedf", "device"}
    assert str(tmp_path) not in str(body)


def test_bench_evidence_handles_unreadable_shhs_report(monkeypatch, tmp_path) -> None:
    report = tmp_path / "docs/research/results-shhs.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_bytes(b"\xff\xfe not utf-8")
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    response = client.get("/api/bench/evidence")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["sections"] == []
    assert {item["id"] for item in body["unavailable"]} == {"shhs", "sleepedf", "device"}


def test_bench_evidence_partial_when_some_artifacts_are_missing(monkeypatch, tmp_path) -> None:
    import shutil

    for relative in (
        "docs/research/results-shhs.md",
        "transfer/shhs/experiments/e5/summary.json",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FIXTURE_WORK / relative, target)
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    body = client.get("/api/bench/evidence").json()
    assert body["status"] == "partial"
    assert [section["id"] for section in body["sections"]] == ["shhs"]
    assert {item["id"] for item in body["unavailable"]} == {"sleepedf", "device"}


def test_demo_night_is_served_from_the_fixture(work) -> None:
    body = client.get("/api/demo/night").json()
    assert body["participant"] == "participant A"
    assert len(body["label"]) == len(body["f_raw"]) == len(body["causal"]) == len(body["two_sided"])
    assert body["n_windows"] == len(body["label"])


def _e3_fixture(root: Path) -> None:
    import pandas as pd

    rows = []
    for policy, cost in (("kai_s1_v0", 100.0), ("b14_edge_inference", 30.0), ("b1_raw", 9.0)):
        for bw in (64000.0, 1000000.0):
            rows.append(
                {
                    "fold": "s0_r0f0",
                    "link": "static",
                    "bandwidth_bps": bw,
                    "deadline_ms": 250.0,
                    "load": 0.0,
                    "n_sensors": 1,
                    "alpha": 0.05,
                    "policy": policy,
                    "cost": cost * (10 if bw < 1e6 else 1),
                    "bytes": cost,
                    "slo_violation": 0.0,
                    "rate_certified": 1.0,
                    "share/r0_raw": 0.25 if policy == "kai_s1_v0" else 1.0,
                    "share/r2a_wavelet": 0.75 if policy == "kai_s1_v0" else 0.0,
                }
            )
    target = root / "transfer/sleepedf/experiments/e3"
    target.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(target / "results.parquet")


def test_bandwidth_whatif_reads_the_stored_grid(monkeypatch, tmp_path) -> None:
    _e3_fixture(tmp_path)
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    body = client.get("/api/bandwidth-whatif?dataset=sleepedf").json()
    assert [r["bandwidth_bps"] for r in body["bandwidths"]] == [64000.0, 1000000.0]
    fast = body["bandwidths"][1]
    assert fast["kai"]["top_rep"] == "r2a_wavelet"
    assert fast["cost_ratio"] == pytest.approx(100 / 30)
    assert body["bandwidths"][0]["kai"]["cost"] == pytest.approx(1000.0)
    assert body["source"].endswith("transfer/sleepedf/experiments/e3/results.parquet")


@pytest.mark.parametrize(
    ("query", "status"),
    [("experiment=e9", 404), ("dataset=nope", 404), ("alpha=0.5", 422), ("deadline_ms=7", 422), ("dataset=..%2Fx", 422)],
)
def test_bandwidth_whatif_rejects_unknown_inputs(monkeypatch, tmp_path, query, status) -> None:
    _e3_fixture(tmp_path)
    monkeypatch.setattr(repository, "DATA_ROOT", tmp_path)
    assert client.get(f"/api/bandwidth-whatif?{query}").status_code == status
