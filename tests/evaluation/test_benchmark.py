import numpy as np
import pytest
from scipy.spatial import cKDTree

from benchmarks.evaluation.perception import counts
from benchmarks.evaluation.run import metrics
from preserve.schemas import MetricPoint, OccupancyState
from preserve.world_model.grid import GridSpec


def test_occupancy_scoring_preserves_unknown_and_denominators():
    free, occ, unk = OccupancyState.FREE, OccupancyState.OCCUPIED, OccupancyState.UNKNOWN
    spec = GridSpec(
        frame_id="test",
        origin=MetricPoint(x_m=-1.0, y_m=0.0),
        resolution_m=0.1,
        width_cells=4,
        height_cells=1,
    )
    tree = cKDTree(np.array([[-0.95, 0.05]]))
    row = counts(spec.grid(((free, free, unk, free),)), spec.grid(((free, occ, occ, unk),)), tree)
    summary = metrics([row])
    assert summary["occupancy_precision"] is None
    assert summary["occupancy_recall"] == 0.0
    assert summary["false_free_rate"] == 0.5
    assert summary["unknown_on_labeled"] == pytest.approx(1 / 3)
    assert summary["unknown_coverage"] == 0.25


def test_synthetic_benchmark_exercises_collective_debt_and_repair(tmp_path):
    from benchmarks.evaluation.run import run

    run(None, tmp_path)
    import json

    payload = json.loads((tmp_path / "results.json").read_text())
    result = payload["synthetic"]
    assert result["debt"]["1"]["cuts"] == []
    assert result["debt"]["2"]["cuts"] == [["wall-A", "wall-B"]]
    assert result["no_reachability_constraints"]["audit"] == "CERTIFIED_INFEASIBLE_UNDER_MODEL"
    assert result["repair"]["revalidation"] == "FEASIBLE_UNDER_MODEL"
    assert payload["rgb"] == {}
    assert (tmp_path / "results.csv").exists()
