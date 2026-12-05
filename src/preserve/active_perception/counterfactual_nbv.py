"""Counterfactual schedule-aware Decision-Value Next-Best-View (DV-NBV) service."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import exp, hypot

from shapely.geometry import Polygon, box

from preserve.interfaces import CameraViewCandidate, MotionQuery, RepairStatus
from preserve.optimization import (
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.planning.geometry import footprint_at
from preserve.schemas import (
    EquipmentOperation,
    MetricPoint,
    MitigationOption,
    OccupancyState,
    PoseSE2,
    ReachabilityVerdict,
    Schedule,
    SpatialObservation,
    SpatialWorldState,
    Trajectory,
)
from preserve.schemas.base import Contract, Identifier, Nonnegative, Text
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import SCENE_PREFIX, StaticScene

from .dv_nbv import DecisionValueNBV, NBVConfig, _wrap_angle
from .requests import EvidenceRequest, requests_for_world


class UnknownBottleneckCluster(Contract):
    """Connected cluster of decision-relevant UNKNOWN cells on optimistic routes."""

    cluster_id: Identifier
    cells: tuple[tuple[int, int], ...]
    centroid: MetricPoint
    affected_operation_ids: tuple[Identifier, ...]


class CounterfactualConsequence(Contract):
    """Conditional scheduling consequence of a bottleneck cluster being FREE vs OCCUPIED."""

    cluster_id: Identifier
    clear_status: RepairStatus
    occupied_status: RepairStatus
    clear_objective: float | None = None
    occupied_objective: float | None = None
    cost_delta: float | None = None
    unresolved_impact: bool = False
    affected_deliveries: int = 0


class RankedObservationRequest(Contract):
    """Actionable viewpoint request grounded in counterfactual scheduling impact."""

    candidate: CameraViewCandidate
    target_cluster_id: Identifier | None = None
    schedule_cost_impact: float | None = None
    affected_deliveries: int = 0
    is_human_safe_location: bool = False
    capture_effort: Nonnegative = 0.0
    evidence_request: EvidenceRequest | None = None
    rationale: Text


class CounterfactualNBVReport(Contract):
    """Full DV-NBV analysis preserving original world evidence."""

    world_id: Identifier
    optimistic_trajectory_count: int
    clusters: tuple[UnknownBottleneckCluster, ...]
    consequences: tuple[CounterfactualConsequence, ...]
    ranked_requests: tuple[RankedObservationRequest, ...]
    has_useful_viewpoint: bool
    detail: Text


@dataclass(frozen=True)
class CounterfactualNBVConfig:
    """Configuration for counterfactual schedule-aware DV-NBV."""

    max_optimistic_paths: int = 3
    max_clusters: int = 4
    planning_timeout_s: float = 2.0
    repair_timeout_s: float = 3.0
    nbv_config: NBVConfig = NBVConfig()
    diversity_min_separation_m: float = 0.75


def _optimistic_world(
    world: SpatialWorldState,
    *,
    blocked_cells: set[tuple[int, int]] | None = None,
    suffix: str = "optimistic",
) -> SpatialWorldState:
    """Create an isolated optimistic world copy (UNKNOWN -> FREE), preserving original."""
    blocked = blocked_cells or set()
    new_cells = tuple(
        tuple(
            OccupancyState.OCCUPIED
            if (r, c) in blocked
            else (OccupancyState.FREE if cell is OccupancyState.UNKNOWN else cell)
            for c, cell in enumerate(row)
        )
        for r, row in enumerate(world.occupancy.cells)
    )
    occ = world.occupancy.model_copy(update={"cells": new_cells})
    return world.model_copy(
        update={
            "world_id": f"{world.world_id}-{suffix}",
            "version": world.version + 1,
            "occupancy": occ,
        }
    )


def _swept_cells_for_trajectory(
    trajectory: Trajectory,
    operation: EquipmentOperation,
    spec: GridSpec,
) -> set[tuple[int, int]]:
    """Compute grid cells intersected by the swept equipment footprint along a trajectory."""
    touched: set[tuple[int, int]] = set()
    poses = trajectory.poses
    samples: list[PoseSE2] = list(poses)
    for idx in range(len(poses) - 1):
        p0, p1 = poses[idx], poses[idx + 1]
        for alpha in (0.25, 0.5, 0.75):
            dyaw = _wrap_angle(p1.yaw_rad - p0.yaw_rad)
            samples.append(
                PoseSE2(
                    position=MetricPoint(
                        x_m=p0.position.x_m + alpha * (p1.position.x_m - p0.position.x_m),
                        y_m=p0.position.y_m + alpha * (p1.position.y_m - p0.position.y_m),
                    ),
                    yaw_rad=_wrap_angle(p0.yaw_rad + alpha * dyaw),
                )
            )
    eq_poly = Polygon([(p.x_m, p.y_m) for p in operation.equipment.footprint.exterior])
    for pose in samples:
        poly = footprint_at(eq_poly, pose)
        minx, miny, maxx, maxy = poly.bounds
        c0 = max(0, int((minx - spec.origin.x_m) // spec.resolution_m))
        c1 = min(spec.width_cells - 1, int((maxx - spec.origin.x_m) // spec.resolution_m))
        r0 = max(0, int((miny - spec.origin.y_m) // spec.resolution_m))
        r1 = min(spec.height_cells - 1, int((maxy - spec.origin.y_m) // spec.resolution_m))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                x0, y0, x1, y1 = spec.bounds(r, c)
                if poly.intersects(box(x0, y0, x1, y1)):
                    touched.add((r, c))
    return touched


def generate_distinct_optimistic_trajectories(
    world: SpatialWorldState,
    operation: EquipmentOperation,
    *,
    max_paths: int = 3,
    timeout_s: float = 2.0,
) -> tuple[Trajectory, ...]:
    """Generate multiple spatially distinct optimistic SE(2) trajectories."""
    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    spec = GridSpec.from_grid(world.occupancy)
    trajectories: list[Trajectory] = []
    blocked_midpoints: set[tuple[int, int]] = set()

    for idx in range(max_paths):
        opt_world = _optimistic_world(world, blocked_cells=blocked_midpoints, suffix=f"opt-{idx}")
        query = MotionQuery(world=opt_world, operation=operation, model_id="holonomic-se2-v1")
        res = planner.assess(query, timeout_s=timeout_s)
        if res.verdict is not ReachabilityVerdict.FEASIBLE_UNDER_MODEL or res.trajectory is None:
            break
        trajectories.append(res.trajectory)
        cells = _swept_cells_for_trajectory(res.trajectory, operation, spec)
        # Block interior cells of this route to encourage discovering an alternative corridor.
        start_c = (
            int((operation.start.position.y_m - spec.origin.y_m) // spec.resolution_m),
            int((operation.start.position.x_m - spec.origin.x_m) // spec.resolution_m),
        )
        goal_c = (
            int((operation.goal.position.y_m - spec.origin.y_m) // spec.resolution_m),
            int((operation.goal.position.x_m - spec.origin.x_m) // spec.resolution_m),
        )
        interior = {
            cell
            for cell in cells
            if hypot(cell[0] - start_c[0], cell[1] - start_c[1]) > 1.5
            and hypot(cell[0] - goal_c[0], cell[1] - goal_c[1]) > 1.5
        }
        if not interior:
            break
        blocked_midpoints.update(interior)
    return tuple(trajectories)


def cluster_unknown_bottlenecks(
    world: SpatialWorldState,
    relevant_unknown_cells: dict[tuple[int, int], set[str]],
) -> tuple[UnknownBottleneckCluster, ...]:
    """Cluster connected decision-relevant UNKNOWN cells into bottleneck regions."""
    spec = GridSpec.from_grid(world.occupancy)
    unvisited = set(relevant_unknown_cells)
    clusters: list[UnknownBottleneckCluster] = []
    idx = 0
    while unvisited:
        seed = min(unvisited)
        queue: deque[tuple[int, int]] = deque([seed])
        unvisited.remove(seed)
        component: list[tuple[int, int]] = []
        ops: set[str] = set()
        while queue:
            r, c = queue.popleft()
            component.append((r, c))
            ops.update(relevant_unknown_cells[(r, c)])
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (r + dr, c + dc)
                if nb in unvisited:
                    unvisited.remove(nb)
                    queue.append(nb)
        xs = [spec.origin.x_m + (c + 0.5) * spec.resolution_m for _, c in component]
        ys = [spec.origin.y_m + (r + 0.5) * spec.resolution_m for r, _ in component]
        idx += 1
        clusters.append(
            UnknownBottleneckCluster(
                cluster_id=f"bottleneck-{idx}",
                cells=tuple(sorted(component)),
                centroid=MetricPoint(x_m=sum(xs) / len(xs), y_m=sum(ys) / len(ys)),
                affected_operation_ids=tuple(sorted(ops)),
            )
        )
    clusters.sort(key=lambda cl: (-len(cl.cells), cl.cluster_id))
    return tuple(clusters)


def _counterfactual_world(
    world: SpatialWorldState,
    cluster_cells: set[tuple[int, int]],
    state: OccupancyState,
    suffix: str,
) -> SpatialWorldState:
    """Construct an isolated counterfactual world setting cluster_cells to state."""
    new_cells = tuple(
        tuple(state if (r, c) in cluster_cells else cell for c, cell in enumerate(row))
        for r, row in enumerate(world.occupancy.cells)
    )
    occ = world.occupancy.model_copy(update={"cells": new_cells})
    return world.model_copy(
        update={
            "world_id": f"{world.world_id}-{suffix}",
            "version": world.version + 1,
            "occupancy": occ,
        }
    )


def _evaluate_schedule_cost(
    world: SpatialWorldState,
    baseline: Schedule,
    operations: tuple[EquipmentOperation, ...],
    mitigations: tuple[MitigationOption, ...],
    settings: Settings,
    timeout_s: float,
) -> tuple[RepairStatus, float | None]:
    swept = SweptMotionVerifier()
    planner = LatticeMotionPlanner(verifier=swept)
    debt = BlockingSetDiscovery(planner, model_id="holonomic-se2-v1").discover(
        world, baseline, operations, max_order=2, timeout_s=timeout_s
    )
    verifier = ReplayScheduleVerifier(
        TemporalSimulator(), planner, swept, model_id="holonomic-se2-v1"
    )
    run = CpSatScheduleOptimizer(verifier, settings).repair_with_trace(
        world, baseline, operations, debt, mitigations, timeout_s=timeout_s
    )
    if run.outcome.status is RepairStatus.VERIFIED_REPAIR and run.iterations:
        obj = run.iterations[-1].objective
        return run.outcome.status, (float(obj.weighted_total) if obj is not None else 0.0)
    return run.outcome.status, None


class CounterfactualDVNBV:
    """Schedule-aware Decision-Value NBV service."""

    def __init__(self, config: CounterfactualNBVConfig | None = None) -> None:
        self.config = CounterfactualNBVConfig() if config is None else config
        self._geom_nbv = DecisionValueNBV(self.config.nbv_config)

    def analyze(
        self,
        initial: SpatialWorldState,
        schedule: Schedule,
        operations: tuple[EquipmentOperation, ...],
        *,
        mitigations: tuple[MitigationOption, ...] = (),
        settings: Settings | None = None,
        human_safe_positions: tuple[MetricPoint, ...] = (),
    ) -> CounterfactualNBVReport:
        """Rank viewpoints by counterfactual scheduling consequence and visibility."""
        spec = GridSpec.from_grid(initial.occupancy)
        planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
        cfg_settings = settings or Settings(
            horizon_s=max((e.finish_s for e in schedule.activities), default=0) + 100
        )

        # 1-3: Find unresolved operations at their scheduled start, generate optimistic routes.
        sim = TemporalSimulator()
        relevant_unknown: dict[tuple[int, int], set[str]] = {}
        opt_count = 0
        unresolved_queries: list[tuple[MotionQuery, object]] = []
        for op in operations:
            world_at_op = sim.before_operation(initial, schedule, op)
            q = MotionQuery(world=world_at_op, operation=op, model_id="holonomic-se2-v1")
            res = planner.assess(q, timeout_s=self.config.planning_timeout_s)
            if res.verdict is not ReachabilityVerdict.UNKNOWN:
                continue
            unresolved_queries.append((q, res))
            trajs = generate_distinct_optimistic_trajectories(
                world_at_op,
                op,
                max_paths=self.config.max_optimistic_paths,
                timeout_s=self.config.planning_timeout_s,
            )
            opt_count += len(trajs)
            for traj in trajs:
                for r, c in _swept_cells_for_trajectory(traj, op, spec):
                    if world_at_op.occupancy.cells[r][c] is OccupancyState.UNKNOWN:
                        relevant_unknown.setdefault((r, c), set()).add(op.operation_id)

        if not unresolved_queries:
            return CounterfactualNBVReport(
                world_id=initial.world_id,
                optimistic_trajectory_count=0,
                clusters=(),
                consequences=(),
                ranked_requests=(),
                has_useful_viewpoint=False,
                detail="All operations are already resolved; no additional view requested.",
            )

        # 4: Cluster unknown bottlenecks.
        clusters = cluster_unknown_bottlenecks(initial, relevant_unknown)[
            : self.config.max_clusters
        ]
        if not clusters:
            return CounterfactualNBVReport(
                world_id=initial.world_id,
                optimistic_trajectory_count=opt_count,
                clusters=(),
                consequences=(),
                ranked_requests=(),
                has_useful_viewpoint=False,
                detail=(
                    "No decision-relevant UNKNOWN bottleneck clusters found on optimistic routes."
                ),
            )

        # 5-6: Evaluate FREE vs OCCUPIED counterfactual worlds.
        consequences: list[CounterfactualConsequence] = []
        consequence_by_cluster: dict[str, CounterfactualConsequence] = {}
        for cluster in clusters:
            cset = set(cluster.cells)
            w_free = _counterfactual_world(
                initial, cset, OccupancyState.FREE, f"{cluster.cluster_id}-free"
            )
            w_occ = _counterfactual_world(
                initial, cset, OccupancyState.OCCUPIED, f"{cluster.cluster_id}-occ"
            )
            st_free, obj_free = _evaluate_schedule_cost(
                w_free,
                schedule,
                operations,
                mitigations,
                cfg_settings,
                self.config.repair_timeout_s,
            )
            st_occ, obj_occ = _evaluate_schedule_cost(
                w_occ, schedule, operations, mitigations, cfg_settings, self.config.repair_timeout_s
            )
            delta = obj_occ - obj_free if (obj_free is not None and obj_occ is not None) else None
            unresolved_impact = (st_free is RepairStatus.VERIFIED_REPAIR) and (
                st_occ is not RepairStatus.VERIFIED_REPAIR
            )
            cons = CounterfactualConsequence(
                cluster_id=cluster.cluster_id,
                clear_status=st_free,
                occupied_status=st_occ,
                clear_objective=obj_free,
                occupied_objective=obj_occ,
                cost_delta=delta,
                unresolved_impact=unresolved_impact,
                affected_deliveries=len(cluster.affected_operation_ids),
            )
            consequences.append(cons)
            consequence_by_cluster[cluster.cluster_id] = cons

        # 7-8: Generate & rank candidate viewpoints (including human-declared safe positions).
        base_q, base_res = unresolved_queries[0]
        from preserve.schemas import ReachabilityResult

        assert isinstance(base_res, ReachabilityResult)
        geom_candidates = list(self._geom_nbv.rank_views(base_q, base_res))
        obstacles = [
            Polygon([(p.x_m, p.y_m) for p in obs.footprint.exterior]) for obs in initial.obstacles
        ]
        safe_extra: list[tuple[CameraViewCandidate, bool]] = []
        for idx, pt in enumerate(human_safe_positions):
            # Ensure safe position is not inside a declared obstacle.
            from shapely.geometry import Point

            if any(obs.contains(Point(pt.x_m, pt.y_m)) for obs in obstacles):
                continue
            best_cl = min(
                clusters,
                key=lambda cl: hypot(cl.centroid.x_m - pt.x_m, cl.centroid.y_m - pt.y_m),
            )
            dist = hypot(best_cl.centroid.x_m - pt.x_m, best_cl.centroid.y_m - pt.y_m)
            if dist < 0.1:
                continue
            safe_extra.append(
                (
                    CameraViewCandidate(
                        candidate_id=f"safe-vp-{idx + 1}",
                        frame_id=initial.occupancy.frame_id,
                        floor_position=pt,
                        camera_height_m=self.config.nbv_config.camera_height_m,
                        target_on_floor=best_cl.centroid,
                        information_gain_bits=max(0.5, 4.0 * exp(-dist / 5.0)),
                        rationale="Human-declared safe observation standpoint aimed at bottleneck.",
                    ),
                    True,
                )
            )

        all_candidates = [(cand, False) for cand in geom_candidates] + safe_extra
        reqs = requests_for_world(initial)
        scored_requests: list[tuple[float, RankedObservationRequest]] = []
        for cand, is_safe in all_candidates:
            nearest_cl = min(
                clusters,
                key=lambda cl: hypot(
                    cl.centroid.x_m - cand.target_on_floor.x_m,
                    cl.centroid.y_m - cand.target_on_floor.y_m,
                ),
            )
            cons = consequence_by_cluster[nearest_cl.cluster_id]
            dist = hypot(
                cand.target_on_floor.x_m - cand.floor_position.x_m,
                cand.target_on_floor.y_m - cand.floor_position.y_m,
            )
            effort = 0.1 * dist
            impact_score = (
                max(0.0, cons.cost_delta)
                if cons.cost_delta is not None
                else (20.0 if cons.unresolved_impact else 1.0)
            )
            safe_bonus = 2.0 if is_safe else 0.0
            total_score = (
                impact_score
                + 2.0 * cons.affected_deliveries
                + cand.information_gain_bits
                + safe_bonus
                - effort
            )
            matched_req = reqs[0] if reqs else None
            scored_requests.append(
                (
                    total_score,
                    RankedObservationRequest(
                        candidate=cand,
                        target_cluster_id=nearest_cl.cluster_id,
                        schedule_cost_impact=cons.cost_delta,
                        affected_deliveries=cons.affected_deliveries,
                        is_human_safe_location=is_safe,
                        capture_effort=effort,
                        evidence_request=matched_req,
                        rationale=(
                            f"Targets {nearest_cl.cluster_id} (affecting "
                            f"{cons.affected_deliveries} operation(s); "
                            f"clear={cons.clear_status.value}, "
                            f"occupied={cons.occupied_status.value}, delta={cons.cost_delta})."
                        ),
                    ),
                )
            )

        # Enforce viewpoint diversity when selecting final ranked list.
        scored_requests.sort(key=lambda item: -item[0])
        selected: list[RankedObservationRequest] = []
        for _, req in scored_requests:
            px = req.candidate.floor_position.x_m
            py = req.candidate.floor_position.y_m
            if any(
                hypot(
                    px - prev.candidate.floor_position.x_m,
                    py - prev.candidate.floor_position.y_m,
                )
                < self.config.diversity_min_separation_m
                for prev in selected
            ):
                continue
            selected.append(req)
            if len(selected) >= self.config.nbv_config.max_candidates:
                break

        return CounterfactualNBVReport(
            world_id=initial.world_id,
            optimistic_trajectory_count=opt_count,
            clusters=clusters,
            consequences=tuple(consequences),
            ranked_requests=tuple(selected),
            has_useful_viewpoint=bool(selected),
            detail=(
                f"Ranked {len(selected)} diverse viewpoint(s) across {len(clusters)} "
                f"UNKNOWN bottleneck cluster(s)."
                if selected
                else "No accessible viewpoint found for remaining UNKNOWN bottlenecks."
            ),
        )


def fuse_and_recompute_decision(
    prior_world: SpatialWorldState,
    new_observation: SpatialObservation,
    schedule: Schedule,
    operations: tuple[EquipmentOperation, ...],
    *,
    mitigations: tuple[MitigationOption, ...] = (),
    settings: Settings | None = None,
) -> tuple[SpatialWorldState, CounterfactualNBVReport, RepairStatus]:
    """Steps 10-11: Fuse newly acquired observation and recompute construction decision."""
    spec = GridSpec.from_grid(prior_world.occupancy)
    floor_plane_id = (
        new_observation.calibration.floor_plane_id
        if new_observation.calibration is not None
        else "floor-z0"
    )
    declared_scene = next(
        (
            a[len(SCENE_PREFIX) :].strip()
            for a in new_observation.uncertainty.assumptions
            if a.startswith(SCENE_PREFIX)
        ),
        None,
    )
    scene_ver = declared_scene or f"{prior_world.world_id}-v{prior_world.version + 1}"
    scene = StaticScene(
        scene_version=scene_ver,
        valid_from=new_observation.captured_at - timedelta(seconds=60),
        valid_until=new_observation.captured_at + timedelta(seconds=60),
    )
    fusion = ConservativeFusion(
        FusionConfig(
            world_id=prior_world.world_id,
            floor_plane_id=floor_plane_id,
            grid=spec,
            scene=scene,
        )
    )
    plane_token = f"Floor plane: {floor_plane_id}."
    if (
        prior_world.world_id == scene.qualify_world_id(prior_world.world_id)
        and plane_token in prior_world.assumptions
    ):
        updated_world = fusion.fuse((new_observation,), prior=prior_world)
    else:
        fused_new = fusion.fuse((new_observation,), prior=None)
        merged_cells = tuple(
            tuple(
                OccupancyState.UNKNOWN
                if (
                    (a is OccupancyState.FREE and b is OccupancyState.OCCUPIED)
                    or (a is OccupancyState.OCCUPIED and b is OccupancyState.FREE)
                )
                else (
                    b if a is OccupancyState.UNKNOWN else (a if b is OccupancyState.UNKNOWN else a)
                )
                for a, b in zip(row_a, row_b, strict=True)
            )
            for row_a, row_b in zip(
                prior_world.occupancy.cells, fused_new.occupancy.cells, strict=True
            )
        )
        updated_world = prior_world.model_copy(
            update={
                "version": prior_world.version + 1,
                "occupancy": prior_world.occupancy.model_copy(update={"cells": merged_cells}),
                "evidence": (*prior_world.evidence, *fused_new.evidence),
            }
        )

    swept = SweptMotionVerifier()
    planner = LatticeMotionPlanner(verifier=swept)
    debt = BlockingSetDiscovery(planner, model_id="holonomic-se2-v1").discover(
        updated_world, schedule, operations, max_order=2, timeout_s=5.0
    )
    cfg_settings = settings or Settings(
        horizon_s=max((e.finish_s for e in schedule.activities), default=0) + 100
    )
    verifier = ReplayScheduleVerifier(
        TemporalSimulator(), planner, swept, model_id="holonomic-se2-v1"
    )
    repair_run = CpSatScheduleOptimizer(verifier, cfg_settings).repair_with_trace(
        updated_world, schedule, operations, debt, mitigations, timeout_s=5.0
    )
    nbv_report = CounterfactualDVNBV().analyze(
        updated_world, schedule, operations, mitigations=mitigations, settings=cfg_settings
    )
    return updated_world, nbv_report, repair_run.outcome.status
