"""Independent replay and swept-motion verification orchestration."""

from hashlib import sha256
from itertools import groupby
from math import isfinite
from time import monotonic

from preserve.interfaces import MotionPlanner, MotionQuery, TemporalSimulator, TrajectoryVerifier
from preserve.planning import SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    EvidenceReference,
    GeometryEffect,
    PlanningContext,
    PlanningTerminationReason,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    ScheduleRevalidationReport,
    SpatialWorldState,
)

from .model import AlternateRoute


class ReplayScheduleVerifier:
    def __init__(
        self,
        simulator: TemporalSimulator,
        planner: MotionPlanner,
        trajectory_verifier: TrajectoryVerifier,
        *,
        model_id: str,
        verifier_id: str = "independent-schedule-replay",
        operation_timeout_s: float = 5.0,
        alternate_routes: tuple[AlternateRoute, ...] = (),
    ) -> None:
        if not isfinite(operation_timeout_s) or operation_timeout_s <= 0:
            raise ValueError("operation_timeout_s must be finite and positive")
        self.simulator = simulator
        self.planner = planner
        self.trajectory_verifier = trajectory_verifier
        self.model_id = model_id
        self.verifier_id = verifier_id
        self.operation_timeout_s = operation_timeout_s
        self.alternate_routes = alternate_routes

    def revalidate(
        self,
        initial: SpatialWorldState,
        candidate: Schedule,
        operations: tuple[EquipmentOperation, ...],
    ) -> ScheduleRevalidationReport:
        return self.revalidate_until(initial, candidate, operations, float("inf"))

    def revalidate_until(
        self,
        initial: SpatialWorldState,
        candidate: Schedule,
        operations: tuple[EquipmentOperation, ...],
        deadline: float,
    ) -> ScheduleRevalidationReport:
        entries = {entry.activity.activity_id: entry for entry in candidate.activities}
        changes = {
            entry.finish_s for entry in candidate.activities if entry.activity.completion_effects
        }
        timeline_valid = self._valid_effect_timeline(initial, candidate)
        results = tuple(
            self._revalidate_operation(initial, candidate, operation, entries, changes, deadline)
            if timeline_valid
            else ReachabilityResult(
                context=self._context(initial, operation),
                verdict=ReachabilityVerdict.UNKNOWN,
                reason=PlanningTerminationReason.MISSING_EVIDENCE,
                uncertainty=initial.uncertainty,
            )
            for operation in operations
        )
        evidence = EvidenceReference(
            evidence_id=candidate.schedule_id,
            source_uri=f"urn:preserve:schedule:{candidate.schedule_id}",
            sha256=sha256(candidate.model_dump_json().encode()).hexdigest(),
            description="Exact schedule revision supplied to independent replay.",
        )
        return ScheduleRevalidationReport(
            schedule=candidate,
            verifier_id=self.verifier_id,
            results=results,
            evidence=(evidence, *initial.evidence),
        )

    def _revalidate_operation(
        self,
        initial: SpatialWorldState,
        candidate: Schedule,
        operation: EquipmentOperation,
        entries: dict[str, ScheduledActivity],
        changes: set[int],
        deadline: float,
    ) -> ReachabilityResult:
        def unknown(
            world: SpatialWorldState, reason: PlanningTerminationReason
        ) -> ReachabilityResult:
            return ReachabilityResult(
                context=self._context(world, operation),
                verdict=ReachabilityVerdict.UNKNOWN,
                reason=reason,
                uncertainty=world.uncertainty,
            )

        if monotonic() >= deadline:
            return unknown(initial, PlanningTerminationReason.TIMEOUT)
        transport = entries.get(operation.activity_id)
        if transport is None:
            return unknown(initial, PlanningTerminationReason.MISSING_EVIDENCE)
        try:
            world = self.simulator.before_operation(initial, candidate, operation)
        except ValueError:
            return unknown(initial, PlanningTerminationReason.MISSING_EVIDENCE)
        if any(transport.start_s < change < transport.finish_s for change in changes):
            return unknown(world, PlanningTerminationReason.UNSUPPORTED_GEOMETRY)

        query = MotionQuery(world=world, operation=operation, model_id=self.model_id)
        context = self._context(world, operation)
        routes = [
            route
            for route in self.alternate_routes
            if route.operation_id == operation.operation_id and route.activity_id in entries
        ]
        remaining = min(self.operation_timeout_s, deadline - monotonic())
        if remaining <= 0:
            return unknown(world, PlanningTerminationReason.TIMEOUT)
        if routes:
            if len(routes) != 1 or entries[routes[0].activity_id].finish_s > transport.start_s:
                return unknown(world, PlanningTerminationReason.VERIFICATION_FAILED)
            route_path = routes[0].trajectory
            uncertainty = world.uncertainty
        else:
            result = self.planner.assess(query, timeout_s=remaining)
            if result.context != context:
                return unknown(world, PlanningTerminationReason.VERIFICATION_FAILED)
            if result.trajectory is None:
                return result
            route_path = result.trajectory
            uncertainty = result.uncertainty

        if (
            route_path.frame_id != operation.frame_id
            or route_path.poses[0] != operation.start
            or route_path.poses[-1] != operation.goal
        ):
            return unknown(world, PlanningTerminationReason.VERIFICATION_FAILED)
        if isinstance(self.trajectory_verifier, SweptMotionVerifier):
            check = self.trajectory_verifier.verify(query, route_path, deadline=deadline)
        else:
            check = self.trajectory_verifier.verify(query, route_path)
        if monotonic() >= deadline:
            return unknown(world, PlanningTerminationReason.TIMEOUT)
        if (
            not check.swept_motion_verified
            or check.context != context
            or check.trajectory_id != route_path.trajectory_id
        ):
            return unknown(world, PlanningTerminationReason.VERIFICATION_FAILED)
        return ReachabilityResult(
            context=context,
            verdict=ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            reason=PlanningTerminationReason.VERIFIED_PATH,
            uncertainty=uncertainty,
            trajectory=route_path,
            verification=check,
        )

    @staticmethod
    def _valid_effect_timeline(initial: SpatialWorldState, candidate: Schedule) -> bool:
        # Validate all transitions, including those after the last delivery.
        present = {obstacle.obstacle_id for obstacle in initial.obstacles}
        for _, simultaneous in groupby(
            sorted(candidate.activities, key=lambda entry: entry.finish_s),
            key=lambda entry: entry.finish_s,
        ):
            touched: set[str] = set()
            for entry in simultaneous:
                for effect in entry.activity.completion_effects:
                    key = effect.obstacle_id
                    if key in touched or effect.frame_id != initial.occupancy.frame_id:
                        return False
                    touched.add(key)
                    if effect.effect is GeometryEffect.ADD:
                        if key in present:
                            return False
                        present.add(key)
                    else:
                        if key not in present:
                            return False
                        present.remove(key)
        return True

    def _context(self, world: SpatialWorldState, operation: EquipmentOperation) -> PlanningContext:
        return PlanningContext(
            world_id=world.world_id,
            world_version=world.version,
            operation_id=operation.operation_id,
            model_id=self.model_id,
            frame_id=operation.frame_id,
        )


IndependentScheduleVerifier = ReplayScheduleVerifier
