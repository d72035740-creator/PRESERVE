"""Helpers to build and verify EvidenceReference digests and provenance chains."""

from collections.abc import Iterable
from hashlib import sha256

from pydantic import BaseModel

from preserve.schemas import (
    EvidenceReference,
    ScheduleRepairPlan,
    SpatialObservation,
    SpatialWorldState,
)
from preserve.schemas.base import Contract, Identifier, PositiveInt


def compute_sha256(data: bytes | str) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of bytes or UTF-8 text."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return sha256(raw).hexdigest()


def compute_model_sha256(model: BaseModel) -> str:
    """Return the canonical JSON SHA-256 digest of a Pydantic model."""
    return compute_sha256(model.model_dump_json())


def _payload_digest(payload: bytes | str | BaseModel) -> str:
    if isinstance(payload, BaseModel):
        return compute_model_sha256(payload)
    return compute_sha256(payload)


def build_evidence_reference(
    evidence_id: str,
    source_uri: str,
    description: str,
    *,
    payload: bytes | str | BaseModel | None = None,
    digest: str | None = None,
) -> EvidenceReference:
    """Construct an EvidenceReference, computing and checking its SHA-256 digest when supplied."""
    computed = _payload_digest(payload) if payload is not None else None
    if computed is not None and digest is not None and computed != digest:
        raise ValueError(f"evidence digest mismatch for {evidence_id}")
    return EvidenceReference(
        evidence_id=evidence_id,
        source_uri=source_uri,
        sha256=computed if computed is not None else digest,
        description=description,
    )


def verify_evidence_digest(
    reference: EvidenceReference,
    payload: bytes | str | BaseModel,
) -> bool:
    """Verify that reference.sha256 is present and matches the payload digest."""
    if reference.sha256 is None:
        return False
    return reference.sha256 == _payload_digest(payload)


def collect_evidence_references(
    references: Iterable[EvidenceReference],
) -> tuple[EvidenceReference, ...]:
    """Deduplicate EvidenceReference entries, rejecting conflicting metadata for the same ID."""
    indexed: dict[str, EvidenceReference] = {}
    for ref in references:
        existing = indexed.get(ref.evidence_id)
        if existing is not None and existing != ref:
            raise ValueError(f"evidence ID reused with conflicting metadata: {ref.evidence_id}")
        indexed[ref.evidence_id] = ref
    return tuple(indexed.values())


def _observation_digest_id(observation_id: str) -> str:
    return f"observation:{compute_sha256(observation_id)}"


def verify_world_provenance(
    world: SpatialWorldState,
    observations: tuple[SpatialObservation, ...] = (),
) -> tuple[str, ...]:
    """Verify evidence consistency and observation digest links for a SpatialWorldState."""
    issues: list[str] = []
    try:
        refs = collect_evidence_references((*world.evidence, *world.uncertainty.evidence))
    except ValueError as exc:
        issues.append(str(exc))
        return tuple(issues)
    by_id = {ref.evidence_id: ref for ref in refs}
    obs_by_id = {obs.observation_id: obs for obs in observations}
    for obs_id in world.observation_ids:
        obs = obs_by_id.get(obs_id)
        if obs is None:
            continue
        if obs.image.evidence_id not in by_id:
            issues.append(f"world {world.world_id} missing image evidence for {obs_id}")
        digest_ref = by_id.get(_observation_digest_id(obs_id))
        if digest_ref is None:
            issues.append(f"world {world.world_id} missing observation digest for {obs_id}")
        elif not verify_evidence_digest(digest_ref, obs):
            issues.append(f"world {world.world_id} observation digest mismatch for {obs_id}")
    return tuple(issues)


def verify_repair_provenance(
    plan: ScheduleRepairPlan,
    initial_world: SpatialWorldState | None = None,
) -> tuple[str, ...]:
    """Verify revalidation and world-identity provenance for a ScheduleRepairPlan."""
    issues: list[str] = []
    refs: list[EvidenceReference] = [*plan.revalidation.evidence]
    for result in plan.revalidation.results:
        if initial_world is not None and result.context.world_id != initial_world.world_id:
            issues.append(
                f"revalidation world_id {result.context.world_id} does not match "
                f"initial world {initial_world.world_id}"
            )
        if result.verification is None or not result.verification.swept_motion_verified:
            issues.append(
                f"operation {result.context.operation_id} lacks verified swept trajectory"
            )
        else:
            refs.extend(result.verification.evidence)
        refs.extend(result.uncertainty.evidence)
        if result.obstruction is not None:
            refs.extend(result.obstruction.evidence)
    try:
        collect_evidence_references(refs)
    except ValueError as exc:
        issues.append(str(exc))
    return tuple(issues)


class ProvenanceAudit(Contract):
    """Structured provenance summary across observations, world revisions, and repairs."""

    references: tuple[EvidenceReference, ...]
    observation_ids: tuple[Identifier, ...]
    world_versions: tuple[PositiveInt, ...]
    repair_schedule_ids: tuple[Identifier, ...]
    verified: bool
    issues: tuple[str, ...] = ()


def audit_provenance_chain(
    *,
    observations: tuple[SpatialObservation, ...] = (),
    worlds: tuple[SpatialWorldState, ...] = (),
    repairs: tuple[ScheduleRepairPlan, ...] = (),
) -> ProvenanceAudit:
    """Build and verify an end-to-end provenance chain across PRESERVE artifacts."""
    refs: list[EvidenceReference] = []
    issues: list[str] = []

    for obs in observations:
        refs.append(obs.image)
        refs.extend(obs.uncertainty.evidence)
        if obs.calibration is not None:
            refs.extend(obs.calibration.evidence)
            refs.extend(obs.calibration.uncertainty.evidence)

    seen_versions: dict[str, int] = {}
    for world in worlds:
        refs.extend(world.evidence)
        refs.extend(world.uncertainty.evidence)
        prev_version = seen_versions.get(world.world_id)
        if prev_version is not None and world.version <= prev_version:
            issues.append(
                f"world {world.world_id} version {world.version} is not strictly greater "
                f"than prior version {prev_version}"
            )
        seen_versions[world.world_id] = world.version
        issues.extend(verify_world_provenance(world, observations))

    initial_world = worlds[0] if worlds else None
    for plan in repairs:
        refs.extend(plan.revalidation.evidence)
        for result in plan.revalidation.results:
            refs.extend(result.uncertainty.evidence)
            if result.verification is not None:
                refs.extend(result.verification.evidence)
            if result.obstruction is not None:
                refs.extend(result.obstruction.evidence)
        issues.extend(verify_repair_provenance(plan, initial_world))

    deduped: tuple[EvidenceReference, ...] = ()
    try:
        deduped = collect_evidence_references(refs)
    except ValueError as exc:
        issues.append(str(exc))

    return ProvenanceAudit(
        references=deduped,
        observation_ids=tuple(obs.observation_id for obs in observations),
        world_versions=tuple(world.version for world in worlds),
        repair_schedule_ids=tuple(plan.candidate.schedule_id for plan in repairs),
        verified=not issues,
        issues=tuple(dict.fromkeys(issues)),
    )
