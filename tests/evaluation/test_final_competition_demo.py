"""Test the uninterrupted 12-step P0 + P2 competition demonstration bundle."""

from __future__ import annotations

import json
from pathlib import Path


def test_competition_demo_12_steps() -> None:
    saved = Path("submission/evidence/competition_demo_bundle.json")
    assert saved.is_file()
    disk = json.loads(saved.read_text(encoding="utf-8"))
    assert disk["step_count"] == 12
    steps = disk["steps"]
    assert steps[0]["verdict"] == "FEASIBLE_UNDER_MODEL"
    assert steps[1]["wall_a_only"] == "FEASIBLE_UNDER_MODEL"
    assert steps[1]["wall_b_only"] == "FEASIBLE_UNDER_MODEL"
    assert steps[4]["unknown_cells"] > 0
    assert steps[4]["physical_transport_verdict"] == "UNRESOLVED"
    assert steps[5]["recommended_camera"] == "cam_05_resolving_viewpoint"
    assert len(steps[6]["rgb_sha256"]) == 64
    assert len(steps[6]["depth_sha256"]) == 64
    assert steps[8]["verifier_id"] == "independent-schedule-replay"
    assert steps[9]["physical_verdict"] == "UNRESOLVED"
    assert steps[10]["approval"] == "pending"
    assert steps[10]["evidence_confidence_score"] == 80
    assert steps[11]["approval_attempt_rejected"] == (
        "transport must be independently verified before approval"
    )
    assert steps[11]["recorded_state"] == "revision_requested"
