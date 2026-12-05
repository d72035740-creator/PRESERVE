"""Run python -m examples.contextual_switchgear [--missing-evidence]."""

import argparse
from pathlib import Path

from preserve.ai.contracts import Attachment, Job, Request
from preserve.ai.providers import CompatibleProvider
from preserve.ai.service import ContextualService
from preserve.optimization import Resource, Settings
from preserve.schemas import EvidenceReference, Schedule

from .two_corridor_integration import fixture

GOAL = (
    "We need to deliver a switchgear unit before the installation of two partition walls. "
    "Determine whether our current construction sequence preserves access, and recommend "
    "the lowest-cost feasible repair."
)


def make_request(*, missing_evidence: bool = False) -> Request:
    if missing_evidence:
        return Request(goal=GOAL)
    world, baseline, operation = fixture()
    equipment = operation.equipment.model_copy(
        update={"equipment_id": "switchgear", "height_m": 1.9}
    )
    operation = operation.model_copy(
        update={"equipment": equipment, "operation_id": "move-switchgear"}
    )
    activities = tuple(
        entry.model_copy(
            update={
                "activity": entry.activity.model_copy(
                    update={
                        "reschedule_penalty_per_s": {"wall-A": 2, "wall-B": 1, "delivery": 0}[
                            entry.activity.activity_id
                        ],
                    }
                )
            }
        )
        for entry in baseline.activities
    )
    job = Job(
        world=world,
        schedule=Schedule(schedule_id=baseline.schedule_id, activities=activities),
        operations=(operation,),
        settings=Settings(
            horizon_s=40,
            # The supplier confirms a five-second loading slot before wall work.
            equipment_windows={"move-switchgear": ((0, 5),)},
            resources=(Resource(capacity=1, demands={"wall-A": 1, "wall-B": 1, "delivery": 1}),),
        ),
    )
    return Request(
        goal=GOAL,
        attachments=(
            Attachment(
                source=EvidenceReference(
                    evidence_id="synthetic-project-record",
                    source_uri="urn:preserve:demo:switchgear",
                    description="Synthetic survey, equipment data, sequence and costs.",
                ),
                media_type="application/json",
                data=job.model_dump_json(exclude_unset=True),
            ),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing-evidence", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=Path("contextual-traces"))
    args = parser.parse_args()
    service = ContextualService(args.trace_dir, provider=CompatibleProvider.from_env())
    print(
        service.evaluate(make_request(missing_evidence=args.missing_evidence)).model_dump_json(
            indent=2
        )
    )


if __name__ == "__main__":
    main()
