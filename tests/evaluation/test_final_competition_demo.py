"""Test the uninterrupted 12-step competition demonstration bundle."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_competition_demo import run_demo


def test_competition_demo_12_steps() -> None:
    bundle = run_demo()
    assert bundle["step_count"] == 12
    steps = bundle["steps"]
    assert steps[0]["verdict"] == "FEASIBLE_UNDER_MODEL"
    assert steps[1]["wall_a_only"] == "FEASIBLE_UNDER_MODEL"
    assert steps[1]["wall_b_only"] == "FEASIBLE_UNDER_MODEL"
    assert steps[2]["verdict"] == "CERTIFIED_INFEASIBLE_UNDER_MODEL"
    assert ["wall-A", "wall-B"] in steps[3]["minimal_cut_sets"]
    assert steps[4]["unknown_cells"] > 0
    assert steps[4]["transport_status"] == "UNRESOLVED"
    assert steps[6]["updated_verdict"] == "FEASIBLE_UNDER_MODEL"
    assert steps[8]["verified"] is True
    assert steps[9]["physical_verdict"] == "UNRESOLVED"
    assert steps[10]["approval"] == "pending"
    assert steps[11]["decision"] == "approved_with_vertical_hold"

    saved = Path("submission/evidence/competition_demo_bundle.json")
    assert saved.is_file()
    disk = json.loads(saved.read_text(encoding="utf-8"))
    assert disk["step_count"] == 12
