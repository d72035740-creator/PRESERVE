"""Only infer an interval rule when a crew excludes all mid-transport changes."""

from preserve.interfaces import AccessDebtAssessment
from preserve.schemas import EquipmentOperation, GeometryEffect, Schedule, SpatialWorldState

from .model import Blocker, BlockingRule, Settings


def crew_scoped_rules(
    initial: SpatialWorldState,
    schedule: Schedule,
    operations: tuple[EquipmentOperation, ...],
    assessment: AccessDebtAssessment,
    settings: Settings,
) -> tuple[BlockingRule, ...]:
    """Use certified cuts for monotone additions under an exclusive shared crew."""
    geometry = {
        entry.activity.activity_id: entry.activity.completion_effects
        for entry in schedule.activities
        if entry.activity.completion_effects
    }
    effects = [effect for effects in geometry.values() for effect in effects]
    # Additions must never overwrite initial or previously installed obstacles.
    obstacle_ids = {o.obstacle_id for o in initial.obstacles}
    for effect in effects:
        if effect.effect is not GeometryEffect.ADD or effect.obstacle_id in obstacle_ids:
            return ()
        obstacle_ids.add(effect.obstacle_id)

    operations_by_id = {item.operation_id: item for item in operations}
    rules = []
    for cut in assessment.cut_sets:
        op = operations_by_id.get(cut.obstruction.context.operation_id)
        if op is None or not set(cut.activity_ids) <= geometry.keys():
            continue
        controlled = geometry.keys() | {op.activity_id}
        shared = any(
            controlled <= resource.demands.keys()
            and all(resource.demands[key] == resource.capacity for key in controlled)
            for resource in settings.resources
        )
        if shared:
            # An overlapping installed cut is then present for the entire operation:
            # every completion is at or outside both endpoints. More additions cannot open it.
            rules.append(
                BlockingRule(
                    initial_world_version=initial.version,
                    cut=cut,
                    blockers=tuple(Blocker(activity_id=key) for key in cut.activity_ids),
                )
            )
    return tuple(rules)
