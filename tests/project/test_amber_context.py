"""Adversarial checks at the procurement matching and advisory boundaries."""

from datetime import timedelta

import numpy as np
import pytest

from examples.amber_switchgear import project
from preserve.mcp.server import certify_project_decision
from preserve.perception.depth_advisory import fit_inverse_depth
from preserve.project.context import canonical_sha, resolve_context


def test_join_rejects_wrong_vendor_model_and_ambiguous_submittal() -> None:
    context = project()
    assert resolve_context(context).status == "ready"
    wrong_record = context.submittals[0].model_copy(update={"manufacturer_model": "WRONG-FRAME"})
    for submittals in ((wrong_record,), (*context.submittals, wrong_record), ()):
        changed = context.model_copy(update={"submittals": submittals})
        resolution = resolve_context(changed)
        assert resolution.status == "escalated"
        assert resolution.issues and not resolution.operations


def test_contract_rejects_milestone_mismatch_and_digest_binds_limits() -> None:
    context = project()
    delivery = context.deliveries[0]
    wrong = delivery.model_copy(update={"arrival": delivery.arrival + timedelta(hours=1)})
    changed = context.model_copy(update={"deliveries": (wrong,)})
    sealed = certify_project_decision(changed.model_dump_json(), "[]")
    assert sealed.certificate.status == "escalated"
    assert sealed.certificate.approval == "not_requested"
    assert sealed.certificate_sha256 == canonical_sha(sealed.certificate)
    edited = sealed.certificate.model_copy(update={"limitations": ("modified",)})
    assert sealed.certificate_sha256 != canonical_sha(edited)


def test_malformed_observation_fails_closed() -> None:
    result = certify_project_decision(project().model_dump_json(), "[1]")
    assert result.certificate.status == "escalated"
    assert result.certificate.approval == "not_requested"
    assert not result.certificate.observations


def test_affine_alignment_and_corruption_fallback() -> None:
    x = np.linspace(0.15, 2.0, 128 * 128).reshape(128, 128)
    measured = 1.0 / (0.35 * x + 0.15)
    good = fit_inverse_depth(x, measured)
    assert good is not None
    assert good[:2] == pytest.approx((0.35, 0.15))
    assert good[-1] < 1e-8
    assert fit_inverse_depth(np.zeros_like(x), measured) is None
    assert fit_inverse_depth(-x, measured) is None
