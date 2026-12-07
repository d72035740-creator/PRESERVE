"""Decision-Value Next-Best-View (DV-NBV) active perception and repair loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, exp, hypot, isfinite, pi
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point, Polygon, box

from preserve.interfaces import (
    ActivePerception,
    CameraViewCandidate,
    MotionPlanner,
    MotionQuery,
    RepairOutcome,
    ScheduleOptimizer,
)
from preserve.planning.geometry import footprint_at, polygon
from preserve.schemas import (
    EquipmentOperation,
    MetricPoint,
    OccupancyState,
    PlanningContext,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    SpatialWorldState,
)
from preserve.schemas.base import Contract
from preserve.world_model.grid import GridSpec

from .requests import EvidenceRequest, requests_for_world

if TYPE_CHECKING:
    from preserve.interfaces import AccessDebtAssessment
    from preserve.schemas import MitigationOption


def _wrap_angle(angle_rad: float) -> float:
    return (angle_rad + pi) % (2.0 * pi) - pi


@dataclass(frozen=True)
class NBVConfig:
    """Configuration for Decision-Value Next-Best-View ranking."""

    camera_height_m: float = 1.6
    fov_rad: float = pi / 2.0
    max_range_m: float = 12.0
    min_range_m: float = 0.25
    max_candidates: int = 8
    allow_unknown_standpoint_fallback: bool = True

    def __post_init__(self) -> None:
        if not isfinite(self.camera_height_m) or self.camera_height_m <= 0:
            raise ValueError("camera_height_m must be finite and positive")
        if not isfinite(self.fov_rad) or not (0 < self.fov_rad <= 2.0 * pi):
            raise ValueError("fov_rad must be in (0, 2*pi]")
        if not isfinite(self.max_range_m) or self.max_range_m <= 0:
            raise ValueError("max_range_m must be finite and positive")
        if not isfinite(self.min_range_m) or self.min_range_m < 0:
            raise ValueError("min_range_m must be finite and nonnegative")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")


@dataclass(frozen=True)
class _CellInfo:
    row: int
    col: int
    center: tuple[float, float]
    state: OccupancyState
    blocked_by_obstacle: bool
    weight: float
    is_bottleneck: bool
    touches_endpoint: bool
    request_reasons: tuple[str, ...]


class DecisionValueNBV(ActivePerception):
    """Rank camera viewpoints by weighted visibility over UNKNOWN regions."""

    def __init__(self, config: NBVConfig | None = None) -> None:
        self.config = NBVConfig() if config is None else config

    def rank_views(
        self, query: MotionQuery, result: ReachabilityResult
    ) -> tuple[CameraViewCandidate, ...]:
        if result.context != PlanningContext(
            world_id=query.world.world_id,
            world_version=query.world.version,
            operation_id=query.operation.operation_id,
            frame_id=query.operation.frame_id,
            model_id=query.model_id,
        ):
            raise ValueError("reachability result does not match the motion query")
        if result.verdict is not ReachabilityVerdict.UNKNOWN:
            return ()

        world = query.world
        grid = world.occupancy
        spec = GridSpec.from_grid(grid)
        obstacles = [
            Polygon([(p.x_m, p.y_m) for p in obs.footprint.exterior]) for obs in world.obstacles
        ]
        occupied_boxes = self._occupied_boxes(spec, grid.cells, obstacles)
        requests = requests_for_world(world)

        cells = self._classify_cells(spec, grid.cells, obstacles, query, requests)
        unknown_cells = [
            c for c in cells if c.state is OccupancyState.UNKNOWN and not c.blocked_by_obstacle
        ]
        if not unknown_cells:
            return ()

        standpoints = [
            c for c in cells if c.state is OccupancyState.FREE and not c.blocked_by_obstacle
        ]
        if not standpoints and self.config.allow_unknown_standpoint_fallback:
            standpoints = list(unknown_cells)
        if not standpoints:
            return ()

        unknown_coords = {(c.row, c.col) for c in unknown_cells}
        half_fov = 0.5 * self.config.fov_rad
        scored: list[tuple[tuple[bool, float], CameraViewCandidate]] = []

        # Evaluate each valid standpoint aimed at each decision-relevant UNKNOWN target.
        # To keep runtime bounded on large grids, focus targets on the top-weighted UNKNOWN cells.
        ranked_targets = sorted(unknown_cells, key=lambda c: (-c.weight, c.row, c.col))[:64]

        for vp in standpoints:
            vx, vy = vp.center
            best_for_vp: tuple[tuple[bool, float], CameraViewCandidate] | None = None
            visible: dict[tuple[int, int], tuple[_CellInfo, float, float]] = {}
            for cell in unknown_cells:
                ux, uy = cell.center
                distance = hypot(ux - vx, uy - vy)
                if (
                    (cell.row, cell.col) == (vp.row, vp.col)
                    or not self.config.min_range_m <= distance <= self.config.max_range_m
                    or self._line_blocked(vx, vy, ux, uy, occupied_boxes)
                ):
                    continue
                intervening = self._count_intervening_unknown(vp, cell, unknown_coords, spec)
                range_factor = exp(-0.5 * (distance / self.config.max_range_m) ** 2)
                visible[cell.row, cell.col] = (
                    cell,
                    atan2(uy - vy, ux - vx),
                    cell.weight * 0.7**intervening * range_factor,
                )

            for target in ranked_targets:
                aim = visible.get((target.row, target.col))
                if aim is None:
                    continue
                aim_yaw = aim[1]
                gain = 0.0
                visible_count = 0
                bottleneck_count = 0
                sees_endpoint = False
                reasons: set[str] = set()
                for cell, bearing, base_gain in visible.values():
                    off_axis = abs(_wrap_angle(bearing - aim_yaw))
                    if off_axis > half_fov:
                        continue
                    gain += base_gain * exp(-0.5 * (off_axis / half_fov) ** 2)
                    visible_count += 1
                    bottleneck_count += cell.is_bottleneck
                    sees_endpoint |= cell.touches_endpoint
                    reasons.update(cell.request_reasons)

                if gain <= 0.0:
                    continue

                if vp.state is OccupancyState.FREE:
                    gain *= 1.1  # Prefer verified FREE standpoints over UNKNOWN ones

                ptx, pty = target.center
                cand_id = f"nbv-r{vp.row}c{vp.col}-to-r{target.row}c{target.col}"
                reason_summary = (
                    f"requests={','.join(sorted(reasons))}" if reasons else "requests=corridor-gap"
                )
                rationale = (
                    f"Verdict={result.reason.value}; observes {visible_count} UNKNOWN cell(s) "
                    f"({bottleneck_count} bottleneck; endpoint support={sees_endpoint}) "
                    f"for operation {query.operation.operation_id}; standpoint={vp.state.value}; "
                    f"target=({ptx:.2f},{pty:.2f}); {reason_summary}."
                )
                candidate = CameraViewCandidate(
                    candidate_id=cand_id,
                    frame_id=query.operation.frame_id,
                    floor_position=MetricPoint(x_m=vx, y_m=vy),
                    camera_height_m=self.config.camera_height_m,
                    target_on_floor=MetricPoint(x_m=ptx, y_m=pty),
                    visibility_score=gain,
                    rationale=rationale,
                )
                # Seeing required start/goal support outranks unrelated coverage.
                priority = (sees_endpoint, gain)
                if best_for_vp is None or priority > best_for_vp[0]:
                    best_for_vp = (priority, candidate)

            if best_for_vp is not None:
                scored.append(best_for_vp)

        scored.sort(key=lambda item: (-item[0][0], -item[0][1], item[1].candidate_id))
        return tuple(cand for _, cand in scored[: self.config.max_candidates])

    @staticmethod
    def _occupied_boxes(
        spec: GridSpec,
        cells: tuple[tuple[OccupancyState, ...], ...],
        obstacles: list[Polygon],
    ) -> list[Polygon]:
        boxes: list[Polygon] = list(obstacles)
        for row, row_cells in enumerate(cells):
            for col, state in enumerate(row_cells):
                if state is OccupancyState.OCCUPIED:
                    x0, y0, x1, y1 = spec.bounds(row, col)
                    boxes.append(box(x0, y0, x1, y1))
        return boxes

    @staticmethod
    def _line_blocked(
        x0: float, y0: float, x1: float, y1: float, occupied_boxes: list[Polygon]
    ) -> bool:
        if not occupied_boxes:
            return False
        ray = LineString([(x0, y0), (x1, y1)])
        return any(ray.intersects(obs) and not ray.touches(obs) for obs in occupied_boxes)

    @staticmethod
    def _count_intervening_unknown(
        vp: _CellInfo,
        target: _CellInfo,
        unknown_coords: set[tuple[int, int]],
        spec: GridSpec,
    ) -> int:
        vx, vy = vp.center
        tx, ty = target.center
        dist = hypot(tx - vx, ty - vy)
        steps = max(2, int(dist / (0.5 * spec.resolution_m)))
        seen: set[tuple[int, int]] = set()
        for idx in range(1, steps):
            t = idx / steps
            px = vx + t * (tx - vx)
            py = vy + t * (ty - vy)
            col = int((px - spec.origin.x_m) / spec.resolution_m)
            row = int((py - spec.origin.y_m) / spec.resolution_m)
            if (row, col) != (vp.row, vp.col) and (row, col) != (target.row, target.col):
                if (row, col) in unknown_coords:
                    seen.add((row, col))
        return len(seen)

    @staticmethod
    def _classify_cells(
        spec: GridSpec,
        cells: tuple[tuple[OccupancyState, ...], ...],
        obstacles: list[Polygon],
        query: MotionQuery,
        requests: tuple[EvidenceRequest, ...],
    ) -> list[_CellInfo]:
        op = query.operation
        sx, sy = op.start.position.x_m, op.start.position.y_m
        gx, gy = op.goal.position.x_m, op.goal.position.y_m
        corridor = LineString([(sx, sy), (gx, gy)]) if (sx, sy) != (gx, gy) else Point(sx, sy)

        eq_radius = max(
            (hypot(p.x_m, p.y_m) for p in op.equipment.footprint.exterior),
            default=spec.resolution_m,
        )
        sigma = max(eq_radius + spec.resolution_m, 1.5 * spec.resolution_m)

        # Precompute occupied cell coordinates for fast bottleneck detection
        occupied_coords: set[tuple[int, int]] = set()
        for r, row_cells in enumerate(cells):
            for c, state in enumerate(row_cells):
                if state is OccupancyState.OCCUPIED:
                    occupied_coords.add((r, c))

        endpoint_bodies = (
            footprint_at(polygon(op.equipment.footprint), op.start),
            footprint_at(polygon(op.equipment.footprint), op.goal),
        )
        classified: list[_CellInfo] = []
        for row, row_cells in enumerate(cells):
            for col, state in enumerate(row_cells):
                x0, y0, x1, y1 = spec.bounds(row, col)
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                pt = Point(cx, cy)
                cell_box = box(x0, y0, x1, y1)
                blocked = state is OccupancyState.OCCUPIED or any(
                    obs.contains(pt) or (obs.intersects(cell_box) and not obs.touches(cell_box))
                    for obs in obstacles
                )

                d_corridor = corridor.distance(pt)
                d_start = hypot(cx - sx, cy - sy)
                d_goal = hypot(cx - gx, cy - gy)

                corridor_score = exp(-((d_corridor / sigma) ** 2))
                endpoint_score = 0.5 * exp(-((min(d_start, d_goal) / sigma) ** 2))

                # Bottleneck check: adjacent occupied cells or nearby obstacle
                adj_occ = sum(
                    1
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr != 0 or dc != 0) and (row + dr, col + dc) in occupied_coords
                )
                near_obs = any(obs.distance(pt) <= 1.5 * spec.resolution_m for obs in obstacles)
                is_bottleneck = (adj_occ >= 1 or near_obs) and corridor_score >= 0.15
                bottleneck_mult = 1.0 + (0.6 if is_bottleneck else 0.0) + 0.15 * min(adj_occ, 4)

                req_reasons: list[str] = []
                req_boost = 0.0
                for req in requests:
                    if req.bounds_xyxy_m is not None:
                        rx0, ry0, rx1, ry1 = req.bounds_xyxy_m
                        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                            req_reasons.append(req.reason)
                            req_boost += 0.4
                    else:
                        req_reasons.append(req.reason)
                        req_boost += 0.1

                weight = (0.1 + corridor_score + endpoint_score + req_boost) * bottleneck_mult
                classified.append(
                    _CellInfo(
                        row=row,
                        col=col,
                        center=(cx, cy),
                        state=state,
                        blocked_by_obstacle=blocked,
                        weight=weight,
                        is_bottleneck=is_bottleneck,
                        touches_endpoint=any(body.intersects(cell_box) for body in endpoint_bodies),
                        request_reasons=tuple(dict.fromkeys(req_reasons)),
                    )
                )
        return classified


class ActivePerceptionCycleResult(Contract):
    """Traceable outcome of iterative DV-NBV viewpoint acquisition + re-planning."""

    final_world: SpatialWorldState
    final_result: ReachabilityResult
    selected_views: tuple[CameraViewCandidate, ...]
    assessments: tuple[ReachabilityResult, ...]


def select_next_best_view(
    query: MotionQuery,
    result: ReachabilityResult,
    *,
    nbv: ActivePerception | None = None,
) -> CameraViewCandidate | None:
    """Return the highest decision-value viewpoint candidate, if any."""
    ranker = DecisionValueNBV() if nbv is None else nbv
    ranked = ranker.rank_views(query, result)
    return ranked[0] if ranked else None


def active_repair_cycle(
    initial_world: SpatialWorldState,
    operation: EquipmentOperation,
    model_id: str,
    planner: MotionPlanner,
    acquire_view: Callable[[SpatialWorldState, CameraViewCandidate], SpatialWorldState],
    *,
    nbv: ActivePerception | None = None,
    max_views: int = 5,
    timeout_s: float = 5.0,
) -> ActivePerceptionCycleResult:
    """Iteratively acquire ranked DV-NBV views when reachability is UNKNOWN, then re-plan."""
    if max_views < 0:
        raise ValueError("max_views must be nonnegative")
    ranker = DecisionValueNBV() if nbv is None else nbv
    world = initial_world
    selected: list[CameraViewCandidate] = []
    assessments: list[ReachabilityResult] = []

    query = MotionQuery(world=world, operation=operation, model_id=model_id)
    result = planner.assess(query, timeout_s=timeout_s)
    assessments.append(result)

    while result.verdict is ReachabilityVerdict.UNKNOWN and len(selected) < max_views:
        candidate = select_next_best_view(query, result, nbv=ranker)
        if candidate is None:
            break
        selected.append(candidate)
        next_world = acquire_view(world, candidate)
        if next_world.version <= world.version:
            raise ValueError("acquire_view must advance world.version")
        world = next_world
        query = MotionQuery(world=world, operation=operation, model_id=model_id)
        result = planner.assess(query, timeout_s=timeout_s)
        assessments.append(result)

    return ActivePerceptionCycleResult(
        final_world=world,
        final_result=result,
        selected_views=tuple(selected),
        assessments=tuple(assessments),
    )


def active_schedule_repair(
    initial_world: SpatialWorldState,
    baseline: Schedule,
    operations: tuple[EquipmentOperation, ...],
    model_id: str,
    planner: MotionPlanner,
    acquire_view: Callable[[SpatialWorldState, CameraViewCandidate], SpatialWorldState],
    discover_debt: Callable[[SpatialWorldState], AccessDebtAssessment],
    optimizer: ScheduleOptimizer,
    mitigations: tuple[MitigationOption, ...],
    *,
    nbv: ActivePerception | None = None,
    max_views: int = 5,
    planning_timeout_s: float = 5.0,
    repair_timeout_s: float = 10.0,
) -> tuple[ActivePerceptionCycleResult, RepairOutcome]:
    """Resolve UNKNOWN access gaps via DV-NBV before running CP-SAT schedule repair."""
    world = initial_world
    all_views: list[CameraViewCandidate] = []
    all_assessments: list[ReachabilityResult] = []
    last_result: ReachabilityResult | None = None

    for operation in operations:
        cycle = active_repair_cycle(
            world,
            operation,
            model_id,
            planner,
            acquire_view,
            nbv=nbv,
            max_views=max_views - len(all_views),
            timeout_s=planning_timeout_s,
        )
        world = cycle.final_world
        all_views.extend(cycle.selected_views)
        all_assessments.extend(cycle.assessments)
        last_result = cycle.final_result

    assert last_result is not None
    combined_cycle = ActivePerceptionCycleResult(
        final_world=world,
        final_result=last_result,
        selected_views=tuple(all_views),
        assessments=tuple(all_assessments),
    )
    access_debt = discover_debt(world)
    outcome = optimizer.repair(
        world,
        baseline,
        operations,
        access_debt,
        mitigations,
        timeout_s=repair_timeout_s,
    )
    return combined_cycle, outcome
