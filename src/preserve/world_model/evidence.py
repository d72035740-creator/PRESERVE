"""Provenance boundary for visual occupancy produced before evidence gating."""

from preserve.schemas import UncertaintyReport

GATE_ASSUMPTION = "Visual occupancy evidence gate: reviewed support v1."
UNGATED_DETAIL = "Regenerate legacy visual occupancy with the reviewed evidence gate."


def legacy_visual_evidence(report: UncertaintyReport) -> bool:
    return GATE_ASSUMPTION not in report.assumptions and any(
        item.startswith("Perception assistance mode: ") for item in report.assumptions
    )
