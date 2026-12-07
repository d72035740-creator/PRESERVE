"""Convert the synthetic PO-4412 records into the existing typed project context."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from preserve.optimization import Resource, Settings
from preserve.project.context import (
    DeliveryMilestone,
    EquipmentSubmittal,
    ProjectContext,
    PurchaseLine,
    PurchaseOrder,
    SitePlan,
)
from preserve.schemas import (
    ConstructionActivity,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricPoint,
    Polygon2D,
    PoseSE2,
    Schedule,
    ScheduledActivity,
)
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.scene import StaticScene

from .observations import FLOOR, GRID, SURVEY, sha


def _read(root: Path, name: str) -> tuple[dict[str, Any], str]:
    path = root / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 100_000:
        raise ValueError(f"invalid synthetic project record: {name}")
    data = path.read_bytes()
    return json.loads(data), sha(data)


def _source(id_: str, file: str, digest: str, pointer: str) -> EvidenceReference:
    return EvidenceReference(
        evidence_id=id_,
        source_uri=f"urn:preserve:industrial:{file}#/{pointer}",
        sha256=digest,
        description=f"Declared synthetic project input: {pointer}.",
    )


def pose(value: dict[str, float]) -> PoseSE2:
    return PoseSE2(
        position=MetricPoint(x_m=value["x_m"], y_m=value["y_m"]),
        yaw_rad=value["yaw_rad"],
    )


def project(records: Path, window: datetime) -> ProjectContext:
    raw, digest = _read(records, "project_context.json")
    plan, plan_digest = _read(records, "planned_partitions.json")
    if (
        raw["record_type"] != "synthetic_demonstration_project_context"
        or plan["record_type"] != "synthetic_prospective_scope"
        or plan["frame_id"] != GRID.frame_id
    ):
        raise ValueError("industrial project input is not a synthetic site planning record")
    project_info = raw["project"]
    equipment = raw["equipment_spec"]
    dims = equipment["dimensions_m"]
    hx, hy = dims["length_m"] / 2, dims["width_m"] / 2
    if equipment["footprint_local_m"] != [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]:
        raise ValueError("declared footprint contradicts submittal length or width")
    epoch = datetime.fromisoformat(project_info["epoch_utc"])
    line = PurchaseLine(
        line_id="001",
        equipment_tag=equipment["equipment_id"],
        manufacturer_model=project_info["submittal_id"],
        quantity=1,
    )
    activities = []
    delivery = None
    for item in raw["baseline_schedule"]["activities"]:
        wall = item["obstacle_id"]
        effects: tuple[GeometryTransformation, ...] = ()
        if wall:
            x0, y0, x1, y1 = plan["bounds_m"][wall]
            if not (0 <= x0 < x1 <= 24 and 0 <= y0 < y1 <= 16):
                raise ValueError("planned partition is outside the site frame")
            effects = (
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id=GRID.frame_id,
                    obstacle_id=wall,
                    footprint=Polygon2D(
                        exterior=tuple(
                            MetricPoint(x_m=x, y_m=y)
                            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
                        )
                    ),
                ),
            )
        activity = ConstructionActivity(
            activity_id=item["activity_id"],
            name=item["name"],
            duration_s=item["duration_s"],
            earliest_start_s=item["earliest_start_s"],
            latest_finish_s=item["latest_finish_s"],
            predecessor_ids=tuple(item["predecessor_ids"]),
            reschedule_penalty_per_s=item["reschedule_penalty_per_s"],
            completion_effects=effects,
        )
        entry = ScheduledActivity(activity=activity, start_s=item["start_s"])
        activities.append(entry)
        if not wall:
            if delivery is not None:
                raise ValueError("ambiguous switchgear delivery milestone")
            delivery = entry
    if delivery is None:
        raise ValueError("missing switchgear delivery")
    return ProjectContext(
        project_id=project_info["project_id"],
        title=project_info["project_name"],
        scenario_kind="synthetic_project",
        schedule_epoch=epoch,
        purchase_orders=(
            PurchaseOrder(
                order_id=project_info["purchase_order"],
                lines=(line,),
                source=_source(
                    project_info["purchase_order"], "project_context.json", digest, "project"
                ),
            ),
        ),
        submittals=(
            EquipmentSubmittal(
                submittal_id=project_info["submittal_id"],
                equipment_tag=line.equipment_tag,
                manufacturer_model=line.manufacturer_model,
                approval="approved",
                length_m=dims["length_m"],
                width_m=dims["width_m"],
                height_m=dims["height_m"],
                minimum_side_clearance_m=0,
                source=_source(
                    project_info["submittal_id"], "project_context.json", digest, "equipment_spec"
                ),
            ),
        ),
        deliveries=(
            DeliveryMilestone(
                milestone_id="switchgear-delivery",
                order_id=project_info["purchase_order"],
                line_id=line.line_id,
                submittal_id=project_info["submittal_id"],
                activity_id=delivery.activity.activity_id,
                operation_id="move-sub108",
                arrival=epoch + timedelta(seconds=delivery.start_s),
                start=pose(equipment["start_pose"]),
                goal=pose(equipment["goal_pose"]),
                source=_source("delivery-milestone", "project_context.json", digest, "milestones"),
            ),
        ),
        plan_id=plan["drawing"],
        site_plans=(
            SitePlan(
                plan_id=plan["drawing"],
                revision="R1",
                frame_id=GRID.frame_id,
                source=_source(plan["drawing"], "planned_partitions.json", plan_digest, "bounds_m"),
            ),
        ),
        schedule=Schedule(
            schedule_id=raw["baseline_schedule"]["schedule_id"], activities=tuple(activities)
        ),
        schedule_source=_source(
            "po4412-schedule", "project_context.json", digest, "baseline_schedule"
        ),
        fusion=FusionConfig(
            world_id="po4412-survey",
            floor_plane_id=FLOOR,
            grid=GRID,
            scene=StaticScene(
                scene_version=SURVEY, valid_from=window, valid_until=window + timedelta(hours=1)
            ),
        ),
        settings=Settings(
            horizon_s=604800,
            fixed_activity_ids=("act_wall_a", delivery.activity.activity_id),
            resources=(
                Resource(
                    capacity=1, demands={entry.activity.activity_id: 1 for entry in activities}
                ),
            ),
        ),
    )
