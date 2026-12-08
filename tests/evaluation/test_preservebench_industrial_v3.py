"""Tests for PreserveBench-Industrial v3 final dataset handover & P1 external.py compatibility."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from benchmarks.preservebench_industrial.v3.export_handover import P1Manifest, sha256_file
from preserve.schemas import SpatialObservation

BENCH_ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "preservebench_industrial"
V3_ROOT = BENCH_ROOT / "v3"
BLIND_ROOT = V3_ROOT / "blind_holdout"


def _p1_external_style_load(op_root: Path, labels_path: Path) -> tuple[int, dict[str, object]]:
    """Mirror P1 benchmarks/physical_intelligence/external.py loader contract."""
    root = op_root.resolve(strict=True)
    m_path = root / "manifest.json"
    assert m_path.resolve() == m_path and m_path.is_file() and m_path.stat().st_size <= 10_000_000
    manifest = P1Manifest.model_validate_json(m_path.read_bytes())

    for case in manifest.episodes:
        cap_map = {item.id: item for item in case.captures}
        offer_ids = {opt.candidate.candidate_id for opt in case.offers}
        assert len(offer_ids) == len(case.offers)
        assert set(cap_map) == offer_ids
        assert len(cap_map) == len(case.captures)
        assert not (set(cap_map) & {item.id for item in case.initial})

        for item in case.initial + case.captures:
            c_path = root / "captures" / case.id / f"{item.id}.json"
            assert c_path.resolve() == c_path and c_path.is_file()
            assert c_path.stat().st_size <= 10_000_000
            assert sha256_file(c_path) == item.sha256
            SpatialObservation.model_validate_json(c_path.read_bytes())

    assert sha256_file(labels_path) == manifest.evaluator_sha256
    return len(manifest.episodes), json.loads(labels_path.read_text(encoding="utf-8"))


def test_v3_checksummed_operational_manifests() -> None:
    for root in (V3_ROOT, BLIND_ROOT):
        op_root = root / "operational"
        ds = json.loads((op_root / "dataset_manifest.json").read_text(encoding="utf-8"))
        assert ds["file_count"] == len(ds["files"])
        for entry in ds["files"]:
            fp = op_root / entry["path"]
            assert fp.is_file()
            assert fp.stat().st_size == entry["bytes"]
            assert sha256_file(fp) == entry["sha256"]


def test_v3_zero_category_and_answer_leakage_in_operational() -> None:
    forbidden = (
        "cand_decision_opt",
        "cand_useless_far",
        "cand_costly_redun",
        "partial_obs_resolvable",
        "unresolvable_sensing",
        "collective_blocking",
        "irreversible_sequencing",
        "expected_reference_verdict",
        "expected_blocking_sets",
        "reference_scene.json",
    )
    for root in (V3_ROOT, BLIND_ROOT):
        op_root = root / "operational"
        for jf in op_root.rglob("*.json"):
            txt = jf.read_text(encoding="utf-8")
            for tok in forbidden:
                assert tok not in txt, f"Leakage token {tok!r} in {jf}"


def test_v3_p1_external_loader_compatibility() -> None:
    with tempfile.TemporaryDirectory(prefix="p1_compat_") as tmp:
        staged = Path(tmp) / "op"
        shutil.copytree(V3_ROOT / "operational", staged)
        ep_count, labels = _p1_external_style_load(staged, V3_ROOT / "evaluator" / "labels.json")
        assert ep_count == 6
        assert len(labels["labels"]) == 36  # type: ignore[arg-type]

    ep_blind, blind_labels = _p1_external_style_load(
        BLIND_ROOT / "operational",
        BLIND_ROOT / "undisclosed_evaluator" / "labels.json",
    )
    assert ep_blind == 1
    assert len(blind_labels["labels"]) == 4  # type: ignore[arg-type]


def test_v3_project_records_preserve_unresolved_and_evidence() -> None:
    all_m = json.loads(
        (V3_ROOT / "operational" / "all_scenarios_manifest.json").read_text(encoding="utf-8")
    )
    assert len(all_m["cases"]) == 36
    statuses = set()
    for c in all_m["cases"]:
        rec = json.loads((V3_ROOT / "operational" / c["project_record_path"]).read_text("utf-8"))
        statuses.add(rec["transport_rating"]["evidence_status"])
        assert "surface_geometry" in rec
        assert "overhead_constraints" in rec
    assert "unresolved_missing_evidence" in statuses
    assert "verified_from_structural_drawing" in statuses
