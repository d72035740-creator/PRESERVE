"""Live execution test for separated P0 Industrial and P2 Synthetic demonstrations."""

from __future__ import annotations

from pathlib import Path

from scripts.run_competition_demo import run_demo


def test_separated_p0_and_p2_demonstrations(tmp_path: Path) -> None:
    bundle = run_demo(db_path=tmp_path / "demo.sqlite")
    p0 = bundle["industrial_p0_demo"]
    p2 = bundle["synthetic_p2_demo"]

    assert p0["project_id"] == "preserve-industrial-p0"
    assert p0["baseline_verdict"] == "FEASIBLE_UNDER_MODEL"
    assert p0["wall_a_only_verdict"] == "FEASIBLE_UNDER_MODEL"
    assert p0["wall_b_only_verdict"] == "FEASIBLE_UNDER_MODEL"
    assert p0["recommended_camera"] == "cam_05_resolving_viewpoint"
    assert len(p0["selected_rgb_sha256"]) == 64
    assert len(p0["selected_depth_sha256"]) == 64
    assert p0["physical_transport_verdict"] == "UNRESOLVED"

    assert p2["project_id"] == "preserve-switchgear-p2-synthetic"
    assert p2["certificate_status"] == "pending_approval"
    assert p2["approval"] == "pending"
    assert p2["minimal_cut_sets"] == [["wall-A", "wall-B"]]
    assert p2["verifier_id"] == "independent-schedule-replay"
    assert p2["physical_transport_verdict"] == "UNRESOLVED"
    assert p2["proposal_state"] == "pending_review"
    assert p2["approval_attempt_rejected"] == (
        "transport must be independently verified before approval"
    )
