from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Availability(BaseModel):
    status: str
    reason: str | None = None
    source: str | None = None


class ProjectMetadata(BaseModel):
    name: str
    description: str
    repository_root: str
    data_root: str
    registry: Availability
    api_version: str


class DatasetRecord(BaseModel):
    id: str
    title: str
    config_path: str
    windows_path: str | None
    available: bool
    registry_runs: int
    reference_model: str | None = None
    bottleneck: str | None = None
    split_manifests: list[dict[str, Any]] = Field(default_factory=list)
    window_count: int | None = None
    class_distribution: dict[str, int] | None = None
    details_availability: str
    designation: str
    modality: str | None = None
    sample_rate_hz: float | None = None
    configured_window_samples: int | None = None
    physical_unit: str | None = None
    configuration_variants: list[str] = Field(default_factory=list)
    window_variants: list[dict[str, Any]] = Field(default_factory=list)
    available_experiments: list[str] = Field(default_factory=list)
    configured_status: str = "configured"
    processed_status: str
    evaluated_status: str
    compatible_experiment_runs: int = 0


class ArtifactRecord(BaseModel):
    path: str
    kind: str
    status: str
    modified_utc: str | None = None
    size_bytes: int | None = None
    run_id: str | None = None
    generation_utc: str | None = None
    scientific_status: str = "unverified"


class RepresentationRecord(BaseModel):
    id: str
    profile_available: bool
    payload_mean_bytes: float | None = None
    payload_q95_bytes: float | None = None
    wire_mean_bytes: float | None = None
    compression_ratio: float | None = None
    encode_ms: float | None = None
    encode_q95_ms: float | None = None
    decode_ms: float | None = None
    cloud_head_ms: float | None = None
    macro_f1_vs_labels: float | None = None
    disagreement_vs_reference: float | None = None
    disagreement_sd: float | None = None
    source: str | None = None


class RepresentationDashboard(BaseModel):
    items: list[RepresentationRecord]
    dataset: str | None
    framing_overhead_bytes: int | None
    profile_status: str
    profile_reason: str | None = None
    profile_source: str | None = None
    payload_unit: str = "bytes/window, excluding frame overhead"
    compression_ratio_definition: str = "raw mean payload bytes / representation mean payload bytes"
    disagreement_definition: str = "decision disagreement with f_raw; not classification error"
    experiment: str = "e1"
    fold_count: int | None = None
    generation_timestamp: str | None = None
    freshness_status: str = "unknown"
    freshness_reason: str | None = None
    dataset_context: str | None = None


class CertificationDashboard(BaseModel):
    experiment: str
    dataset: str | None
    records: list[dict[str, Any]]
    hypotheses: dict[str, Any]
    safe_set_composition: dict[str, Any]
    safe_set_results: list[dict[str, Any]] = Field(default_factory=list)
    safe_set_results_status: str = "unavailable"
    safe_set_results_reason: str | None = None
    safe_set_results_source: str | None = None
    calibration_units: int | None
    fold_count: int | None
    source: str | None
    status: str
    reason: str | None = None
    conditional_certified_risk_status: str = "unavailable"
    conditional_certified_risk_reason: str = "E2 artifacts do not record conditional risk among certified decisions."
    certified_coverage_status: str = "unavailable"
    certified_coverage_reason: str = "E2 artifacts do not record certified-decision coverage."


class SelectionDashboard(BaseModel):
    experiment: str
    dataset: str | None
    scenario: str | None
    policies: list[dict[str, Any]]
    summary: dict[str, Any] | None
    source: str | None
    status: str
    reason: str | None = None
    cost_unit: str = "configured cost units; see experiment price preset"
    energy_source: str = "modelled"
    selection_distribution: dict[str, Any]
    bytes_definition: str = "mean wire bytes per window, including representation frame overhead"


class NetworkDashboard(BaseModel):
    experiment: str
    dataset: str | None
    backend: str | None
    rows: list[dict[str, Any]]
    framing_overhead_bytes: int | None
    source: str | None
    status: str
    reason: str | None = None
    observations_per_setting: int | None = None
    measurement_classification: str | None = None
    test_environment: str | None = None


class HypothesisRecord(BaseModel):
    id: str
    statement: str | None = None
    metric: str | None = None
    threshold: str | None = None
    status: str
    preregistered: bool | None = None
    threshold_pass: bool | None = None
    raw_p_value: float | None = None
    holm_adjusted_p_value: float | None = None
    effect_size: float | None = None
    confidence_interval: list[float] | None = None
    interpretation: str | None = None
    source: str | None = None


class HypothesesDashboard(BaseModel):
    question: str | None
    items: list[HypothesisRecord]
    correction: str | None
    source: str


class DecisionsDashboard(BaseModel):
    status: str
    experiment: str
    total: int | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)
    reason: str | None = None
    source: str | None = None


class DecisionTraceRun(BaseModel):
    run_id: str
    experiment: str | None = None
    dataset: str | None = None
    trace_available: bool
    trace_status: str


class DecisionTraceRuns(BaseModel):
    status: str
    items: list[DecisionTraceRun]
    total: int
    available_count: int
    unavailable_count: int
    reason: str | None = None
    source: str


class DecisionTraceSummary(BaseModel):
    status: str
    run_id: str
    provenance: dict[str, Any] | None = None
    window_count: int | None = None
    outcomes: dict[str, int] = Field(default_factory=dict)
    representation_counts: dict[str, int] = Field(default_factory=dict)
    source: str | None = None
    reason: str | None = None


class DecisionTracePage(BaseModel):
    status: str
    run_id: str
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int | None = None
    offset: int
    limit: int
    source: str | None = None
    reason: str | None = None


class Overview(BaseModel):
    registry: Availability
    run_count: int | None
    dataset_count: int | None
    latest_run: dict[str, Any] | None
    datasets: list[DatasetRecord]
    freshness: str
    provenance: dict[str, Any]
    representation_count: int | None = None
    representation_profiles_available: int | None = None
    registry_counts: dict[str, Any] = Field(default_factory=dict)
    processed_dataset_count: int | None = None
