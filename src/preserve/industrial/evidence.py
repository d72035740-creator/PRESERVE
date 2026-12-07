"""Resolve the original project context bound to an industrial decision certificate."""

from typing import Any

from preserve.project.certificate import SealedCertificate
from preserve.project.context import ProjectContext, canonical_sha


def bound_context(run: dict[str, Any], envelope: SealedCertificate) -> ProjectContext:
    for entry in run["trace"]:
        if (
            entry["tool"] == "certify_project_decision"
            and entry["response"]["certificate_sha256"] == envelope.certificate_sha256
        ):
            context = ProjectContext.model_validate_json(entry["arguments"]["context_json"])
            if canonical_sha(context) == envelope.certificate.context_sha256:
                return context
    raise ValueError("original schedule context digest mismatch")
