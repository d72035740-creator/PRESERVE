"""Ground supported questions in fields of a sealed investigation."""

import re
from typing import Any

from preserve.project.context import canonical_sha
from preserve.schemas.base import Contract

from .workflow import Investigation


class Answer(Contract):
    investigation_sha256: str
    status: str
    fields: dict[str, Any]


def answer(run: Investigation, question: str) -> Answer:
    envelope = run.certificate
    cert = envelope.certificate
    if canonical_sha(cert) != envelope.certificate_sha256:
        raise ValueError("certificate integrity check failed")
    words = set(re.findall(r"[a-z]+", question.casefold()))
    if words & {"transport", "traversable", "slope", "headroom", "overhead"}:
        fields: dict[str, Any] = {
            "/certificate/limitations": cert.limitations,
            "/certificate/independent_verification/verifier_id": (
                cert.independent_verification.verifier_id if cert.independent_verification else None
            ),
        }
        status = "separate_physical_verification_required"
    elif words & {"evidence", "assumptions", "missing", "uncertainty"}:
        fields = {
            "/certificate/assumptions": cert.assumptions,
            "/certificate/limitations": cert.limitations,
            "/certificate/citations": [v.model_dump(mode="json") for v in cert.citations],
        }
        status = cert.status
    elif words & {"blocks", "blocking", "obstruction", "combination"}:
        fields = {
            "/certificate/access_debt": cert.access_debt.model_dump(mode="json")
            if cert.access_debt is not None
            else None
        }
        status = cert.status
    elif words & {"cost", "repair", "proposal", "optimization", "approval"}:
        report = cert.independent_verification
        fields = {
            "/certificate/objective": cert.objective,
            "/certificate/optimality": cert.optimality.value,
            "/certificate/approval": cert.approval,
            "/certificate/independent_verification/schedule": (
                report.schedule.model_dump(mode="json") if report else None
            ),
        }
        status = cert.status
    elif words & {
        "date",
        "friday",
        "tomorrow",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "saturday",
        "sunday",
        "when",
    }:
        fields = {}
        status = "requires_typed_date_and_schedule"
    else:
        fields = {}
        status = "unsupported_question"
    return Answer(investigation_sha256=canonical_sha(run), status=status, fields=fields)
