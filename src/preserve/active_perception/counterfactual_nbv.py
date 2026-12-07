"""Counterfactual schedule-aware Decision-Value Next-Best-View (DV-NBV) service."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from math import atan2, exp, hypot, isfinite
from typing import TYPE_CHECKING

from shapely.geometry import Point, Polygon, box

from preserve.interfaces import CameraViewCandidate, MotionQuery, RepairStatus
from preserve.optimization import (
    CpSatScheduleOptimizer,
    RepairRun,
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
    ReachabilityResult,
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
from preserve.world_model.scene import SCENE_PREFIX, StaticScene, scene_assumption

from .acquisition import AcquisitionOption, net_acquisition_value
from .dv_nbv import DecisionValueNBV, NBVConfig, _wrap_angle
from .requests import EvidenceRequest, requests_for_world
from .visibility import FloorVisibility, ViewCoverage

if TYPE_CHECKING:
    from preserve.perception.depth_advisory import DepthAdvisory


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
    prior_decision_risk: Nonnegative = 0.0
    posterior_decision_risk: Nonnegative = 0.0
    clear_reachability: tuple[ReachabilityVerdict, ...] = ()
    occupied_reachability: tuple[ReachabilityVerdict, ...] = ()
    affected_deliveries: int = 0


class RankedObservationRequest(Contract):
    """Actionable viewpoint request grounded in counterfactual scheduling impact."""

    candidate: CameraViewCandidate
    target_cluster_id: Identifier | None = None
    schedule_cost_impact: float | None = None
    affected_deliveries: int = 0
    is_human_safe_location: bool = False
    capture_effort: Nonnegative = 0.0
    usable_probability: float = 1.0
    full_cluster_visibility: bool = False
    calibrated_cluster_coverage: ViewCoverage | None = None
    net_decision_value: float = 0.0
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
    decision_model_assumptions: tuple[Text, ...] = ()


@dataclass(frozen=True)
class CounterfactualNBVConfig:
    """Configuration for counterfactual schedule-aware DV-NBV."""

    max_optimistic_paths: int = 3
    max_clusters: int = 4
    planning_timeout_s: float = 2.0
    repair_timeout_s: float = 3.0
    nbv_config: NBVConfig = NBVConfig()
    diversity_min_separation_m: float = 0.75
    assumed_free_probability: float = 0.5
    defer_decision_cost: float = 100.0
    capture_cost_per_m: float = 0.1

    def __post_init__(self) -> None:
        if not 0 <= self.assumed_free_probability <= 1:
            raise ValueError("assumed_free_probability must be in [0, 1]")
        for cost in (self.defer_decision_cost, self.capture_cost_per_m):
            if not isfinite(cost) or cost < 0:
                raise ValueError("decision costs must be finite and nonnegative")


def _world_with_cells(
    world: SpatialWorldState, cells: tuple[tuple[OccupancyState, ...], ...], suffix: str
) -> SpatialWorldState:
    occupancy = world.occupancy.model_copy(update={"cells": cells})
    digest = sha256(f"{world.world_id}/{world.version}/{suffix}".encode())
    digest.update(occupancy.model_dump_json().encode())
    return world.model_copy(
        update={
            "world_id": f"{world.world_id[:45]}-cf-{digest.hexdigest()}",
            "version": world.version + 1,
            "occupancy": occupancy,
            "assumptions": (*world.assumptions, f"Hypothetical occupancy: {suffix}."),
        }
    )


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
    return _world_with_cells(world, new_cells, suffix)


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
    return _world_with_cells(world, new_cells, suffix)


def _evaluate_schedule(
    world: SpatialWorldState,
    baseline: Schedule,
    operations: tuple[EquipmentOperation, ...],
    mitigations: tuple[MitigationOption, ...],
    settings: Settings,
    timeout_s: float,
    verifier: ReplayScheduleVerifier,
) -> RepairRun:
    debt = BlockingSetDiscovery(verifier.planner, model_id=verifier.model_id).discover(
        world, baseline, operations, max_order=2, timeout_s=timeout_s
    )
    return CpSatScheduleOptimizer(verifier, settings).repair_with_trace(
        world, baseline, operations, debt, mitigations, timeout_s=timeout_s
    )


def _verified_cost(run: RepairRun) -> float | None:
    if run.outcome.plan is None or not run.iterations:
        return None
    objective = run.iterations[-1].objective
    return float(objective.weighted_total) if objective is not None else None


def _decision_risks(
    free_cost: float | None,
    occupied_cost: float | None,
    free_plan_works_when_occupied: bool,
    occupied_plan_works_when_free: bool,
    p_free: float,
    defer_cost: float,
) -> tuple[float, float]:
    """Choose one jointly verified plan or defer, then compare to state-specific decisions."""
    prior_costs = [defer_cost]
    if free_cost is not None and (free_plan_works_when_occupied or p_free == 1):
        prior_costs.append(free_cost)
    if occupied_cost is not None and (occupied_plan_works_when_free or p_free == 0):
        prior_costs.append(occupied_cost)
    # A cross-verified plan is also available in the corresponding posterior.
    free = min(defer_cost, free_cost if free_cost is not None else defer_cost)
    occupied = min(defer_cost, occupied_cost if occupied_cost is not None else defer_cost)
    if free_plan_works_when_occupied and free_cost is not None:
        occupied = min(occupied, free_cost)
    if occupied_plan_works_when_free and occupied_cost is not None:
        free = min(free, occupied_cost)
    return min(prior_costs), p_free * free + (1 - p_free) * occupied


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
        available_views: tuple[AcquisitionOption, ...] | None = None,
        neural_advisory: DepthAdvisory | None = None,
    ) -> CounterfactualNBVReport:
        """Rank viewpoints by counterfactual scheduling consequence and visibility."""
        spec = GridSpec.from_grid(initial.occupancy)
        swept = SweptMotionVerifier()
        planner = LatticeMotionPlanner(verifier=swept)
        cfg_settings = settings or Settings(
            horizon_s=max((e.finish_s for e in schedule.activities), default=0) + 100
        )

        # 1-3: Find unresolved operations at their scheduled start, generate optimistic routes.
        sim = TemporalSimulator()
        relevant_unknown: dict[tuple[int, int], set[str]] = {}
        opt_count = 0
        unresolved_queries: list[tuple[MotionQuery, ReachabilityResult]] = []
        for op in operations:
            try:
                world_at_op = sim.before_operation(initial, schedule, op)
            except ValueError:
                return CounterfactualNBVReport(
                    world_id=initial.world_id,
                    optimistic_trajectory_count=0,
                    clusters=(),
                    consequences=(),
                    ranked_requests=(),
                    has_useful_viewpoint=False,
                    detail="Temporal replay is invalid. Schedule validation requires valid replay.",
                )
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
        replay = ReplayScheduleVerifier(
            sim,
            planner,
            swept,
            model_id="holonomic-se2-v1",
            operation_timeout_s=self.config.planning_timeout_s,
        )
        supported_priors: dict[tuple[int, int], float] = {}
        if (
            neural_advisory is not None
            and neural_advisory.usable
            and neural_advisory.grid == spec
            and neural_advisory.observation_id in initial.observation_ids
            and any(ref.sha256 == neural_advisory.rgb_sha256 for ref in initial.evidence)
        ):
            supported_priors = {
                (cell.row, cell.column): min(0.75, max(0.25, cell.clear_score))
                for cell in neural_advisory.cells
            }
        for cluster in clusters:
            cset = set(cluster.cells)
            default_prior = self.config.assumed_free_probability
            p_free = sum(supported_priors.get(cell, default_prior) for cell in cset) / len(cset)
            w_free = _counterfactual_world(
                initial, cset, OccupancyState.FREE, f"{cluster.cluster_id}-free"
            )
            w_occ = _counterfactual_world(
                initial, cset, OccupancyState.OCCUPIED, f"{cluster.cluster_id}-occ"
            )
            free = _evaluate_schedule(
                w_free,
                schedule,
                operations,
                mitigations,
                cfg_settings,
                self.config.repair_timeout_s,
                replay,
            )
            occ = _evaluate_schedule(
                w_occ,
                schedule,
                operations,
                mitigations,
                cfg_settings,
                self.config.repair_timeout_s,
                replay,
            )
            obj_free, obj_occ = _verified_cost(free), _verified_cost(occ)
            free_plan, occ_plan = free.outcome.plan, occ.outcome.plan

            def verifies(world: SpatialWorldState, candidate: Schedule) -> bool:
                return all(
                    result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
                    for result in replay.revalidate(world, candidate, operations).results
                )

            prior, posterior = _decision_risks(
                obj_free,
                obj_occ,
                free_plan is not None and verifies(w_occ, free_plan.candidate),
                occ_plan is not None and verifies(w_free, occ_plan.candidate),
                p_free,
                self.config.defer_decision_cost,
            )
            cons = CounterfactualConsequence(
                cluster_id=cluster.cluster_id,
                clear_status=free.outcome.status,
                occupied_status=occ.outcome.status,
                clear_objective=obj_free,
                occupied_objective=obj_occ,
                cost_delta=obj_occ - obj_free
                if obj_free is not None and obj_occ is not None
                else None,
                unresolved_impact=(free_plan is None) != (occ_plan is None),
                prior_decision_risk=prior,
                posterior_decision_risk=posterior,
                clear_reachability=tuple(
                    result.verdict
                    for result in replay.revalidate(w_free, schedule, operations).results
                ),
                occupied_reachability=tuple(
                    result.verdict
                    for result in replay.revalidate(w_occ, schedule, operations).results
                ),
                affected_deliveries=len(cluster.affected_operation_ids),
            )
            consequences.append(cons)
            consequence_by_cluster[cluster.cluster_id] = cons

        # Geometry proposes views. Full-cluster line of sight gates the binary decision model.
        geom_candidates = (
            [
                candidate
                for query, result in unresolved_queries
                for candidate in self._geom_nbv.rank_views(query, result)
            ]
            if available_views is None
            else []
        )
        obstacles = [
            Polygon([(p.x_m, p.y_m) for p in obs.footprint.exterior]) for obs in initial.obstacles
        ]
        occupied = self._geom_nbv._occupied_boxes(spec, initial.occupancy.cells, obstacles)
        cfg = self.config.nbv_config

        def visible(candidate: CameraViewCandidate, cluster: UnknownBottleneckCluster) -> bool:
            vx, vy = candidate.floor_position.x_m, candidate.floor_position.y_m
            aim = atan2(candidate.target_on_floor.y_m - vy, candidate.target_on_floor.x_m - vx)
            for row, col in cluster.cells:
                x0, y0, x1, y1 = spec.bounds(row, col)
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                if (
                    not cfg.min_range_m <= hypot(x - vx, y - vy) <= cfg.max_range_m
                    or abs(_wrap_angle(atan2(y - vy, x - vx) - aim)) > cfg.fov_rad / 2
                    or self._geom_nbv._line_blocked(vx, vy, x, y, occupied)
                ):
                    return False
            return True

        safe_extra: list[tuple[CameraViewCandidate, bool]] = []
        for idx, pt in enumerate(human_safe_positions[:64]):
            # Ensure safe position is not inside a declared obstacle.
            if any(obs.covers(Point(pt.x_m, pt.y_m)) for obs in occupied):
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
                        visibility_score=exp(-dist / 5.0),
                        rationale="Human-declared safe observation standpoint aimed at bottleneck.",
                    ),
                    True,
                )
            )

        calibrated_menu = available_views is not None and any(
            option.calibration is not None for option in available_views
        )
        offered = (
            sorted(available_views or (), key=lambda offer: offer.candidate.candidate_id)
            if calibrated_menu
            else available_views or ()
        )
        all_candidates = (
            [(option.candidate, option.human_declared_safe, option) for option in offered]
            if available_views is not None
            else [
                (cand, safe, None)
                for cand, safe in ([(cand, False) for cand in geom_candidates] + safe_extra)
            ]
        )
        reqs = requests_for_world(initial)
        scored_requests: list[
            tuple[tuple[float, bool, float, float], RankedObservationRequest]
        ] = []
        consequences_by_value = {
            c.cluster_id: c.posterior_decision_risk - c.prior_decision_risk for c in consequences
        }
        floor_visibility = FloorVisibility.from_world(initial) if calibrated_menu else None
        for cand, is_safe, option in all_candidates:
            if cand.frame_id != spec.frame_id:
                raise ValueError("available viewpoint must use the same metric frame")
            if (option is None or option.calibration is None) and any(
                obs.covers(Point(cand.floor_position.x_m, cand.floor_position.y_m))
                for obs in occupied
            ):
                continue
            dist = hypot(
                cand.target_on_floor.x_m - cand.floor_position.x_m,
                cand.target_on_floor.y_m - cand.floor_position.y_m,
            )
            effort = (
                self.config.capture_cost_per_m * dist if option is None else option.acquisition_cost
            )
            reliability = 1.0 if option is None else option.usable_probability
            support = {}
            if option and option.calibration and floor_visibility is not None:
                origin = (cand.floor_position.x_m, cand.floor_position.y_m)
                support = {
                    cl.cluster_id: floor_visibility.classify(origin, option.calibration, cl.cells)
                    for cl in clusters
                }
            fractions = {
                cl.cluster_id: support[cl.cluster_id].weighted_fraction
                if cl.cluster_id in support
                else float(visible(cand, cl))
                for cl in clusters
            }
            nearest_cl = min(
                clusters,
                key=lambda cl: (
                    consequences_by_value[cl.cluster_id] * fractions[cl.cluster_id],
                    -fractions[cl.cluster_id],
                    hypot(
                        cl.centroid.x_m - cand.target_on_floor.x_m,
                        cl.centroid.y_m - cand.target_on_floor.y_m,
                    ),
                    cl.cluster_id,
                ),
            )
            cons = consequence_by_cluster[nearest_cl.cluster_id]
            coverage = support.get(nearest_cl.cluster_id)
            fraction = fractions[nearest_cl.cluster_id]
            perfect_value = (cons.prior_decision_risk - cons.posterior_decision_risk) * fraction
            net_value = net_acquisition_value(perfect_value, reliability, effort)
            matched_req = next(
                (
                    req
                    for req in reqs
                    if req.bounds_xyxy_m is None
                    or (
                        req.bounds_xyxy_m[0] <= nearest_cl.centroid.x_m <= req.bounds_xyxy_m[2]
                        and req.bounds_xyxy_m[1] <= nearest_cl.centroid.y_m <= req.bounds_xyxy_m[3]
                    )
                ),
                None,
            )
            scored_requests.append(
                (
                    (net_value, is_safe, fraction, cand.visibility_score),
                    RankedObservationRequest(
                        candidate=cand,
                        target_cluster_id=nearest_cl.cluster_id,
                        schedule_cost_impact=cons.cost_delta,
                        affected_deliveries=cons.affected_deliveries,
                        is_human_safe_location=is_safe,
                        capture_effort=effort,
                        usable_probability=reliability,
                        full_cluster_visibility=fraction == 1,
                        calibrated_cluster_coverage=coverage,
                        net_decision_value=net_value,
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
        scored_requests.sort(key=lambda item: item[0], reverse=True)
        selected: list[RankedObservationRequest] = []
        for _, req in scored_requests:
            px = req.candidate.floor_position.x_m
            py = req.candidate.floor_position.y_m
            if not calibrated_menu and any(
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
            has_useful_viewpoint=any(req.net_decision_value > 0 for req in selected),
            decision_model_assumptions=(
                f"Aligned neural prior supported {len(supported_priors)} raster cells.",
                f"Illustrative all-FREE prior: {self.config.assumed_free_probability:g}; "
                "the other outcome sets the entire cluster OCCUPIED. Mixed states are omitted.",
                "A plan can be committed only where independently verified. The action menu "
                "contains verified conditional repair candidates and deferral.",
                f"Deferral loss: {self.config.defer_decision_cost:g} objective units; capture "
                f"cost: {self.config.capture_cost_per_m:g} units per metre of target range.",
                "Full cluster coverage assumes line of sight to every cell centre and ideal "
                "observation. Scores are scenario sensitivities, with no calibration claim.",
                "Available-view options use supplied capture cost and usable-evidence probability. "
                "An unusable acquisition preserves the prior decision loss.",
                "Calibrated offers require full-cell in-frame projection and classify intervening "
                "floor-map rays as clear, uncertain or obstructed. Uncertain cells receive half "
                "weight for heuristic ranking only. The weight is not a learned probability.",
            ),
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
    plane_token = f"Floor plane: {floor_plane_id}."
    existing_scene = next(
        (
            value[len(SCENE_PREFIX) :]
            for value in prior_world.assumptions
            if value.startswith(SCENE_PREFIX)
        ),
        None,
    )
    world_id, _, _ = prior_world.world_id.partition(":scene:")
    if existing_scene is not None:
        prefix = "Static capture window [from, until): "
        window = next(
            (value[len(prefix) :] for value in prior_world.assumptions if value.startswith(prefix)),
            "",
        )
        start, separator, stop = window.partition(" / ")
        if not separator:
            raise ValueError("prior world does not specify a static capture window")
        scene = StaticScene(
            scene_version=existing_scene,
            valid_from=datetime.fromisoformat(start),
            valid_until=datetime.fromisoformat(stop),
        )
    else:
        if (
            declared_scene is None
            or prior_world.observation_ids
            or ":scene:" in prior_world.world_id
        ):
            raise ValueError("fusion requires a declared static scene and compatible prior")
        if any(
            value.startswith("Floor plane: ") and value != plane_token
            for value in prior_world.assumptions
        ):
            raise ValueError("the prior and observation use different floor planes")
        scene = StaticScene(
            scene_version=declared_scene,
            valid_from=new_observation.captured_at - timedelta(seconds=60),
            valid_until=new_observation.captured_at + timedelta(seconds=60),
        )
        # Adopt a supplied reference map into the observation epoch, preserving its evidence.
        prior_world = prior_world.model_copy(
            update={
                "world_id": scene.qualify_world_id(world_id),
                "assumptions": (
                    *prior_world.assumptions,
                    plane_token,
                    scene_assumption(declared_scene),
                    scene.window_assumption,
                    "Supplied reference map assumed valid for the declared static scene.",
                ),
            }
        )
    fusion = ConservativeFusion(
        FusionConfig(world_id=world_id, floor_plane_id=floor_plane_id, grid=spec, scene=scene)
    )
    updated_world = fusion.fuse((new_observation,), prior=prior_world)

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
