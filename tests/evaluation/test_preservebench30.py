import csv
import json
from pathlib import Path

from benchmarks.preservebench30 import CATEGORIES, build_scenarios
from benchmarks.preservebench30.run import run_benchmark


def test_catalog_has_30_distinct_valid_scenarios():
    scenarios = build_scenarios()
    assert len(scenarios) == 30
    ids = [s.scenario_id for s in scenarios]
    assert len(set(ids)) == 30

    by_category = {cat: [s for s in scenarios if s.category == cat] for cat in CATEGORIES}
    assert set(by_category.keys()) == {
        "narrow_corridor_rotation",
        "collective_blocking",
        "unknown_occluded",
        "swept_collision",
        "schedule_repair",
    }
    for cat, items in by_category.items():
        assert len(items) == 6, f"Expected 6 scenarios in {cat}, got {len(items)}"

    # Verify order-2 and order-3 collective blocking coverage
    collective_orders = {
        len(cut) for s in by_category["collective_blocking"] for cut in s.expected_cut_sets
    }
    assert collective_orders == {2, 3}


def test_subset_run_emits_valid_json_csv_markdown(tmp_path: Path):
    subset = {"corridor-03", "collective-04", "unknown-01", "swept-01", "repair-03"}
    payload = run_benchmark(tmp_path, scenario_ids=subset)

    assert payload["scenario_count"] == 5
    assert payload["total_runtime_s"] > 0.0
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "SUMMARY.md").exists()

    parsed = json.loads((tmp_path / "results.json").read_text())
    assert len(parsed["scenarios"]) == 5
    assert parsed["summary"]["production"]["false_feasibility_rate"] == 0.0
    assert parsed["summary"]["production"]["cut_set_recall"] == 1.0
    assert parsed["summary"]["production"]["repair_validity_rate"] == 1.0

    # Baselines exhibit expected failures on targeted subset
    assert parsed["summary"]["point_proxy"]["false_feasibility_rate"] > 0.0
    assert parsed["summary"]["unknown_as_free"]["false_feasibility_rate"] > 0.0
    assert parsed["summary"]["single_activity_blocking"]["cut_set_recall"] == 0.0
    assert parsed["summary"]["scheduling_only"]["false_feasibility_rate"] > 0.0

    with (tmp_path / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) > 0
    summary_md = (tmp_path / "SUMMARY.md").read_text()
    assert "# PreserveBench-30 Evaluation Summary" in summary_md
    assert "`production`" in summary_md


def test_committed_artifacts_match_full_30_scenario_contract():
    artifacts_dir = Path("benchmarks/preservebench30/artifacts")
    results_json = artifacts_dir / "results.json"
    results_csv = artifacts_dir / "results.csv"
    summary_md = artifacts_dir / "SUMMARY.md"

    assert results_json.exists()
    assert results_csv.exists()
    assert summary_md.exists()

    payload = json.loads(results_json.read_text())
    assert payload["scenario_count"] == 30
    assert payload["total_runtime_s"] > 0.0

    summary = payload["summary"]
    assert summary["production"]["false_feasibility_rate"] == 0.0
    assert summary["production"]["cut_set_recall"] == 1.0
    assert summary["production"]["repair_validity_rate"] == 1.0

    assert summary["point_proxy"]["false_feasibility_rate"] > 0.0
    assert summary["unknown_as_free"]["false_feasibility_rate"] > 0.0
    assert summary["no_rotation"]["verdict_accuracy"] < summary["production"]["verdict_accuracy"]
    assert summary["single_activity_blocking"]["cut_set_recall"] < 1.0
    assert summary["scheduling_only"]["false_feasibility_rate"] > 0.0
    assert summary["scheduling_only"]["repair_validity_rate"] < 1.0
