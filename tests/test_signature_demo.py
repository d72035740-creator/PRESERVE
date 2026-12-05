import json
from pathlib import Path

from examples.signature_demo import run
from preserve.schemas import ReachabilityVerdict, ScheduleRepairPlan


def test_production_signature_demo(tmp_path: Path) -> None:
    report = run(tmp_path)
    assert report["observation_count"] == 2
    assert report["baseline"]["verdict"] == ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    assert report["scheduled"]["verdict"] == ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
    assert report["debt"] == "confirmed"
    cut = report["blocking_sets"][0]
    assert cut["activity_ids"] == ["wall-A", "wall-B"]
    assert len(cut["proper_subset_checks"]) == 3
    repair = ScheduleRepairPlan.model_validate_json(json.dumps(report["repair"]))
    assert repair.revalidation.results[0].verdict == ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    starts = {entry.activity.activity_id: entry.start_s for entry in repair.candidate.activities}
    assert starts["wall-B"] >= starts["delivery"] + 5
    assert report["requires_human_approval"]
    assert len(list(tmp_path.glob("view-*.png"))) == 2
