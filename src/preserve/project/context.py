"""Normalize project records through explicit identifiers and traceable matching."""

import json
from collections.abc import Callable
from hashlib import sha256
from typing import Annotated, Literal, TypeVar

from pydantic import AwareDatetime, Field

from preserve.optimization import Settings
from preserve.schemas import (
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    MetricPoint,
    Polygon2D,
    PoseSE2,
    Schedule,
    SpatialObservation,
)
from preserve.schemas.base import Contract, Identifier, Nonnegative, Positive, PositiveInt, Text
from preserve.world_model.fusion import FusionConfig

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def canonical_sha(value: Contract) -> str:
    """Hash the documented PRESERVE canonical JSON profile."""
    data = json.dumps(
        value.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return sha256(data.encode("utf-8")).hexdigest()


class PurchaseLine(Contract):
    line_id: Identifier
    equipment_tag: Identifier
    manufacturer_model: Identifier
    quantity: PositiveInt


class PurchaseOrder(Contract):
    order_id: Identifier
    lines: tuple[PurchaseLine, ...]
    source: EvidenceReference


class EquipmentSubmittal(Contract):
    submittal_id: Identifier
    equipment_tag: Identifier
    manufacturer_model: Identifier
    approval: Literal["approved", "pending", "rejected"]
    length_m: Positive
    width_m: Positive
    height_m: Positive
    minimum_side_clearance_m: Nonnegative
    source: EvidenceReference


class DeliveryMilestone(Contract):
    milestone_id: Identifier
    order_id: Identifier
    line_id: Identifier
    submittal_id: Identifier
    operation_id: Identifier
    activity_id: Identifier
    arrival: AwareDatetime
    start: PoseSE2
    goal: PoseSE2
    source: EvidenceReference


class SitePlan(Contract):
    plan_id: Identifier
    revision: Identifier
    frame_id: Identifier
    source: EvidenceReference


class CameraRecord(Contract):
    observation_id: Identifier
    observed_at: AwareDatetime
    rgb_sha256: Digest
    observation_sha256: Digest
    source: EvidenceReference


class ProjectContext(Contract):
    project_id: Identifier
    title: Text
    scenario_kind: Literal["synthetic_project", "operational_project"]
    schedule_epoch: AwareDatetime
    purchase_orders: Annotated[tuple[PurchaseOrder, ...], Field(max_length=100)] = ()
    submittals: Annotated[tuple[EquipmentSubmittal, ...], Field(max_length=100)] = ()
    deliveries: Annotated[tuple[DeliveryMilestone, ...], Field(max_length=16)] = ()
    site_plans: Annotated[tuple[SitePlan, ...], Field(max_length=16)] = ()
    plan_id: Identifier
    camera_records: Annotated[tuple[CameraRecord, ...], Field(max_length=24)] = ()
    schedule: Schedule
    schedule_source: EvidenceReference
    fusion: FusionConfig
    settings: Settings


class ResolvedContext(Contract):
    status: Literal["ready", "escalated"]
    issues: tuple[str, ...]
    operations: tuple[EquipmentOperation, ...]
    citations: tuple[EvidenceReference, ...]
    context_sha256: Digest


T = TypeVar("T")


def resolve_context(context: ProjectContext) -> ResolvedContext:
    issues: list[str] = []
    used: dict[str, EvidenceReference] = {}
    operations: list[EquipmentOperation] = []
    entries = {entry.activity.activity_id: entry for entry in context.schedule.activities}

    def cite(source: EvidenceReference) -> None:
        if source.sha256 is None:
            issues.append(f"source {source.evidence_id} requires a SHA-256")
        if used.setdefault(source.evidence_id, source) != source:
            issues.append(f"contradictory source ID {source.evidence_id}")

    def pick(records: tuple[T, ...], field: Callable[[T], str], value: str, label: str) -> T | None:
        found = [item for item in records if field(item) == value]
        if len(found) != 1:
            issues.append(f"{label}: {'missing' if not found else 'ambiguous'}")
            return None
        return found[0]

    cite(context.schedule_source)
    site = pick(context.site_plans, lambda p: p.plan_id, context.plan_id, "site drawing")
    if site is not None:
        cite(site.source)
        if site.frame_id != context.fusion.grid.frame_id:
            issues.append("site drawing and capture frames disagree")
    if not context.deliveries:
        issues.append("delivery milestone missing")
    if len({x.operation_id for x in context.deliveries}) != len(context.deliveries):
        issues.append("delivery operation IDs are ambiguous")
    if len({x.observation_id for x in context.camera_records}) != len(context.camera_records):
        issues.append("camera record IDs are ambiguous")

    for milestone in context.deliveries:
        cite(milestone.source)
        order = pick(
            context.purchase_orders,
            lambda po: po.order_id,
            milestone.order_id,
            f"purchase order {milestone.order_id}",
        )
        submittal = pick(
            context.submittals,
            lambda record: record.submittal_id,
            milestone.submittal_id,
            f"equipment submittal {milestone.submittal_id}",
        )
        if order is None or submittal is None:
            continue
        cite(order.source)
        cite(submittal.source)
        line = pick(
            order.lines,
            lambda row: row.line_id,
            milestone.line_id,
            f"purchase line {milestone.line_id}",
        )
        if line is None:
            continue
        if (
            (line.equipment_tag, line.manufacturer_model)
            != (submittal.equipment_tag, submittal.manufacturer_model)
            or line.quantity != 1
            or submittal.approval != "approved"
        ):
            issues.append(f"unresolved equipment match or approval for {milestone.operation_id}")
            continue
        entry = entries.get(milestone.activity_id)
        offset = (milestone.arrival - context.schedule_epoch).total_seconds()
        if entry is None or offset != entry.start_s:
            issues.append(f"milestone and schedule disagree for {milestone.operation_id}")
            continue
        x = submittal.length_m / 2 + submittal.minimum_side_clearance_m
        y = submittal.width_m / 2 + submittal.minimum_side_clearance_m
        operations.append(
            EquipmentOperation(
                operation_id=milestone.operation_id,
                activity_id=milestone.activity_id,
                frame_id=context.fusion.grid.frame_id,
                equipment=EquipmentSpec(
                    equipment_id=submittal.equipment_tag,
                    height_m=submittal.height_m,
                    footprint=Polygon2D(
                        exterior=tuple(
                            MetricPoint(x_m=u, y_m=v)
                            for u, v in ((-x, -y), (x, -y), (x, y), (-x, y))
                        )
                    ),
                ),
                start=milestone.start,
                goal=milestone.goal,
            )
        )
    return ResolvedContext(
        status="escalated" if issues else "ready",
        issues=tuple(dict.fromkeys(issues)),
        operations=() if issues else tuple(operations),
        citations=tuple(used.values()),
        context_sha256=canonical_sha(context),
    )


def bind_observations(
    context: ProjectContext,
    observations: tuple[SpatialObservation, ...],
) -> tuple[CameraRecord, ...]:
    records = {item.observation_id: item for item in context.camera_records}
    matched = []
    seen = set()
    for observation in observations:
        item = records.get(observation.observation_id)
        if (
            item is None
            or item.observation_id in seen
            or item.observed_at != observation.captured_at
            or item.rgb_sha256 != observation.image.sha256
            or item.observation_sha256 != canonical_sha(observation)
            or item.source != observation.image
        ):
            raise ValueError("physical observation does not match a unique declared camera record")
        context.fusion.scene.validate_observation(observation)
        seen.add(item.observation_id)
        matched.append(item)
    return tuple(matched)
