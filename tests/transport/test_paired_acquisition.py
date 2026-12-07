"""The evaluation keeps labels out of the policy pass and records abstention."""

from dataclasses import replace

from benchmarks.physical_intelligence.acquisition import BLOCKED, POLICIES, UNKNOWN, evaluate
from benchmarks.physical_intelligence.fixtures import synthetic_case


def test_paired_evaluation_uses_identical_menu_budget_and_delays_labels():
    fixture = synthetic_case(1, 5, True, False, True)
    original = fixture.capture
    captured = []
    phases = []

    def capture(name):
        captured.append(name)
        return original(name)

    def labels():
        phases.append(len(captured))
        return {fixture.id: BLOCKED}

    report = evaluate([replace(fixture, capture=capture)], labels, seed=73, budget=1, draws=100)
    native = report["suites"]["analytic_scenarios"]
    [episode] = native["episodes"]
    assert len(phases) == 1 and 0 < phases[0] <= len(POLICIES)
    assert set(episode["policies"]) == set(POLICIES)
    assert all(
        row["observations"] <= 1 and row["regret"] >= 0 for row in episode["policies"].values()
    )
    assert episode["policies"]["maximum_coverage"]["verdict"] == UNKNOWN
    assert native["summary"]["maximum_coverage"]["false_feasible_interval_95"][1] > 0
    assert all(x["resolved"]["interval_95"] is None for x in native["paired"].values())


def test_external_ingest_keeps_label_and_candidate_files_lazy(tmp_path):
    import hashlib
    import json

    import pytest

    from benchmarks.physical_intelligence.external import external

    fixture = synthetic_case(1, 5, True, False, True)
    initial = fixture.initial[0].model_dump_json().encode()
    directory = tmp_path / "captures" / fixture.id
    directory.mkdir(parents=True)
    (directory / "initial.json").write_bytes(initial)
    option = fixture.offers[0]
    ident = option.candidate.candidate_id
    manifest = {
        "version": 1,
        "suite": "holdout-fixture",
        "evaluator_sha256": "1" * 64,
        "episodes": [
            {
                "id": fixture.id,
                "config": fixture.config.model_dump(mode="json"),
                "operation": fixture.operation.model_dump(mode="json"),
                "schedule": fixture.schedule.model_dump(mode="json"),
                "initial": [{"id": "initial", "sha256": hashlib.sha256(initial).hexdigest()}],
                "captures": [{"id": ident, "sha256": "2" * 64}],
                "offers": [option.model_dump(mode="json")],
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    cases, read_labels = external(tmp_path)
    [case] = cases
    assert case.initial == fixture.initial
    with pytest.raises(ValueError, match="bounded non-symlink"):
        case.capture(ident)
    with pytest.raises(ValueError, match="bounded non-symlink"):
        read_labels()
