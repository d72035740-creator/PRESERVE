"""Tests for PreserveBench-Industrial v2 scientific protocol, P1 schema, and isolation."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.preservebench_industrial.v2.evaluate_v2 import _verify_digests
from benchmarks.preservebench_industrial.v2.export_p1 import P1Manifest, sha256_file

BENCH_ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "preservebench_industrial"
V2_ROOT = BENCH_ROOT / "v2"
SEALED_ROOT = V2_ROOT / "sealed_final"


def test_v1_frozen_configs_unchanged() -> None:
    split = json.loads((BENCH_ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    assert (
        sha256_file(BENCH_ROOT / "configs" / "frozen_benchmark.json")
        == split["frozen_benchmark_sha256"]
    )


def test_p1_manifests_validate_and_digests_match() -> None:
    for root in (V2_ROOT, SEALED_ROOT):
        info = _verify_digests(root)
        assert int(info["verified_captures"]) > 0
        manifest = P1Manifest.model_validate_json(
            (root / "operational" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest.evaluator_sha256 == info["evaluator_sha256"]
        assert len(manifest.episodes) >= 2


def test_operational_has_zero_reference_leakage() -> None:
    forbidden_tokens = (
        "expected_reference_verdict",
        "reference_scene.json",
        "expected_blocking_sets",
    )
    for root in (V2_ROOT, SEALED_ROOT):
        op_dir = root / "operational"
        for json_file in op_dir.rglob("*.json"):
            text = json_file.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in text, f"Forbidden token {tok!r} found in {json_file}"


def test_calibration_and_optical_z_audit_confirmed() -> None:
    audit = json.loads(
        (V2_ROOT / "results" / "calibration_depth_audit.json").read_text(encoding="utf-8")
    )
    assert audit["depth_convention_confirmed"] == "optical_axis_z_m"
    assert audit["mean_optical_z_rmse_m"] < 0.05
    assert audit["mean_euclidean_ray_rmse_m"] > 0.5


def test_v2_evaluation_report_present_and_isolated() -> None:
    report = json.loads(
        (V2_ROOT / "results" / "evaluation_v2_report.json").read_text(encoding="utf-8")
    )
    assert report["preservebench_industrial_v2"]["staged_isolation_verified"] is True
    assert report["preservebench_industrial_v2"]["total_scenarios"] == 30
    assert report["sealed_final"]["staged_isolation_verified"] is True
    assert report["sealed_final"]["total_scenarios"] == 6
