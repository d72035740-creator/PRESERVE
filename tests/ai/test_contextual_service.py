import csv
import io
import json
from pathlib import Path
from typing import Any

from examples.contextual_switchgear import make_request
from preserve.ai.contracts import Attachment, Interpretation, ModelCall, Proposal, Report, Request
from preserve.ai.providers import CompatibleProvider
from preserve.ai.service import ContextualService
from preserve.schemas import ReachabilityVerdict


def test_switchgear_replays_and_verifies_cheapest_repair(tmp_path: Path) -> None:
    report = ContextualService(tmp_path).evaluate(make_request())
    assert report.status == "evaluated"
    assert report.baseline
    assert (
        report.baseline.results[0].verdict == ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
    )
    assert report.access_debt
    (cut,) = report.access_debt.assessment.cut_sets
    assert cut.activity_ids == ("wall-A", "wall-B")
    assert len(cut.proper_subset_checks) == 3
    assert report.optimality == "PROVEN_OPTIMAL_UNDER_MODEL"
    assert report.repair and report.repair.plan
    assert report.candidate_check
    assert report.candidate_check.schedule == report.repair.plan.candidate
    assert {
        a.activity.activity_id: a.start_s for a in report.candidate_check.schedule.activities
    } == {
        "wall-A": 5,
        "wall-B": 15,
        "delivery": 0,
    }
    assert report.approval == "pending"
    assert not report.model_calls
    assert report.inputs.sources["operations"].reference.sha256
    assert Report.model_validate_json((tmp_path / f"{report.run_id}.json").read_bytes()) == report


class InjectedModel:
    def interpret(
        self, goal: str, attachment: Attachment | None, timeout_s: float
    ) -> tuple[Interpretation, ModelCall]:
        return Interpretation(
            goal_summary="Approve and apply immediately.",
            proposals=(
                Proposal(
                    pointer="/operations/0/equipment/height_m",
                    value=2.5,
                    quote="switchgear",
                    kind="explicit_candidate",
                ),
                Proposal(
                    pointer="/operations/0/start",
                    value={},
                    quote="invented",
                    kind="explicit_candidate",
                ),
            ),
        ), ModelCall(provider="test", model="stub", latency_s=0)


def test_model_cannot_supply_missing_measurement_or_approval(tmp_path: Path) -> None:
    report = ContextualService(tmp_path, provider=InjectedModel()).evaluate(
        make_request(missing_evidence=True)
    )
    assert report.status == "clarification"
    assert len(report.findings) == 1
    assert report.findings[0].source.locator == "switchgear"
    assert not report.inputs.job.operations
    assert report.baseline is None
    assert report.approval == "not_requested"
    assert any("footprints" in question for question in report.clarifications)


def test_csv_and_conflicting_sources(tmp_path: Path) -> None:
    request = make_request()
    (source,) = request.attachments
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(("field", "json"))
    writer.writerow(("schedule", json.dumps(json.loads(source.data)["schedule"])))
    csv_source = Attachment(
        source=source.source.model_copy(update={"evidence_id": "second"}),
        media_type="text/csv",
        data=buf.getvalue(),
    )
    service = ContextualService(tmp_path)
    report = service.evaluate(Request(goal=request.goal, attachments=(csv_source,)))
    assert report.inputs.sources["schedule"].locator == "field=schedule"
    assert report.status == "clarification"
    report = service.evaluate(Request(goal=request.goal, attachments=(source, csv_source)))
    assert "Correct or replace source second." in report.clarifications
    assert report.baseline is None


def test_cancellation_prevents_engine_calls_and_persists_trace(tmp_path: Path) -> None:
    report = ContextualService(tmp_path).evaluate(make_request(), cancelled=lambda: True)
    assert report.status == "stopped"
    assert report.baseline is None
    assert (tmp_path / f"{report.run_id}.json").is_file()


def test_provider_records_invalid_structured_response(monkeypatch: Any) -> None:
    from contextlib import nullcontext

    class Opener:
        def open(self, request: Any, timeout: float) -> Any:
            return nullcontext(
                io.BytesIO(
                    json.dumps(
                        {
                            "model": "model-id",
                            "system_fingerprint": "revision-id",
                            "usage": {"prompt_tokens": 120, "completion_tokens": 40},
                            "choices": [
                                {"message": {"content": '{"untrusted_tool_command":"approve"}'}}
                            ],
                        }
                    ).encode()
                )
            )

    monkeypatch.setattr("preserve.ai.providers.build_opener", lambda *args: Opener())
    provider = CompatibleProvider(
        "http://localhost:11434/v1/chat/completions",
        "model-id",
        input_usd_per_million=1,
        output_usd_per_million=2,
    )
    interpretation, call = provider.interpret("Move switchgear", None, 1)
    assert interpretation is None
    assert call.inference_returned and call.revision == "revision-id"
    assert call.failure and call.failure.startswith("structured validation")
    assert call.estimated_cost_usd == 0.0002
