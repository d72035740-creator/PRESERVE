"""Deterministic holonomic SE(2) lattice search and three-valued reachability."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
from heapq import heappop, heappush
from itertools import count
from math import ceil, hypot, isfinite, pi, sqrt, tau, ulp
from threading import Lock
from time import monotonic

from shapely.affinity import rotate, translate
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from preserve.interfaces import MotionQuery, TrajectoryVerifier
from preserve.schemas import (
    PlanningTerminationReason as Reason,
)
from preserve.schemas import (
    PoseSE2,
    ReachabilityResult,
    Trajectory,
    UncertaintyReport,
)
from preserve.schemas import (
    ReachabilityVerdict as Verdict,
)
from preserve.world_model.evidence import UNGATED_DETAIL, legacy_visual_evidence

from .geometry import PlanarModel, Scene, context, pose, yaw_delta
from .obstruction import certify
from .verifier import SweptMotionVerifier, trajectory_evidence

LatticeNode = tuple[int, int, int]


@dataclass(frozen=True)
class SearchConfig:
    translation_step_m: float = 0.25
    angular_step_rad: float = pi / 8
    max_expansions: int = 20_000
    test_optimistic: bool = True

    def __post_init__(self) -> None:
        if not isfinite(self.translation_step_m) or self.translation_step_m <= 0:
            raise ValueError("translation_step_m must be finite and positive")
        if not isfinite(self.angular_step_rad) or self.angular_step_rad <= 0:
            raise ValueError("angular_step_rad must be finite and positive")
        if type(self.max_expansions) is not int or self.max_expansions < 0:
            raise ValueError("max_expansions must be a nonnegative integer")


@dataclass(frozen=True)
class SearchStatistics:
    expanded: int
    checked_edges: int
    elapsed_s: float


@dataclass(frozen=True)
class PlanningAssessment:
    result: ReachabilityResult
    conservative: SearchStatistics | None
    optimistic: SearchStatistics | None
    optimistic_route_found: bool
    elapsed_s: float
    detail: str
    cache_hit: bool = False


@dataclass(frozen=True)
class _SearchOutcome:
    poses: tuple[PoseSE2, ...]
    reason: Reason
    statistics: SearchStatistics


class _Deadline(Exception):
    pass


class _LatticeSearch:
    def __init__(
        self,
        scene: Scene,
        model: PlanarModel,
        config: SearchConfig,
        deadline: float,
        *,
        optimistic: bool,
        expansion_budget: int,
    ) -> None:
        self.scene = scene
        self.model = model
        self.config = config
        self.deadline = deadline
        self.optimistic = optimistic
        self.budget = expansion_budget
        self.expanded = 0
        self.checked = 0
        self.gaps: dict[PoseSE2, float] = {}
        self.convex = scene.footprint.equals(scene.footprint.convex_hull)
        self.bodies: dict[PoseSE2, Polygon] = {}
        self.orientations: dict[float, Polygon] = {}
        self.edges: dict[tuple[PoseSE2, PoseSE2], bool] = {}

    def place(self, q: PoseSE2) -> Polygon:
        oriented = self.orientations.get(q.yaw_rad)
        if oriented is None:
            oriented = rotate(self.scene.footprint, q.yaw_rad, origin=(0, 0), use_radians=True)
            if len(self.orientations) < 4096:
                self.orientations[q.yaw_rad] = oriented
        return translate(oriented, q.position.x_m, q.position.y_m)

    def body(self, q: PoseSE2) -> Polygon:
        if q not in self.bodies:
            self.bodies[q] = self.place(q)
        return self.bodies[q]

    def check_time(self) -> None:
        if monotonic() >= self.deadline:
            raise _Deadline

    def gap(self, q: PoseSE2) -> float:
        if q not in self.gaps:
            self.gaps[q] = self.scene.gap(self.place(q), optimistic=self.optimistic)
        return self.gaps[q]

    def edge(self, a: PoseSE2, b: PoseSE2) -> bool:
        key = (a, b)
        if key in self.edges:
            return self.edges[key]
        self.checked += 1
        angle = yaw_delta(a, b)
        accepted = self.screen_edge(a, b, angle)
        self.edges[key] = accepted
        return accepted

    def screen_edge(self, a: PoseSE2, b: PoseSE2, angle: float) -> bool:
        """Prove each interval by endpoint gaps or subdivide the search edge."""
        if angle and not self.model.allow_rotation:
            return False
        dx = b.position.x_m - a.position.x_m
        dy = b.position.y_m - a.position.y_m
        threshold = self.model.clearance_m + self.scene.guard
        ga, gb = self.gap(a), self.gap(b)
        if min(ga, gb) <= threshold:
            return False
        length = hypot(dx, dy) + self.scene.radius * abs(angle)
        if (ga - threshold) + (gb - threshold) > length:
            return True
        if angle == 0:
            hull = self.body(a).union(self.body(b)).convex_hull
            if (
                isinstance(hull, Polygon)
                and self.scene.gap(hull, optimistic=self.optimistic) > threshold
            ):
                return True
            if self.convex:
                return False
        intervals = [(0.0, 1.0, ga, gb, 0)]
        while intervals:
            self.check_time()
            lo, hi, left_gap, right_gap, depth = intervals.pop()
            if (left_gap - threshold) + (right_gap - threshold) > length * (hi - lo):
                continue
            if depth == 8:
                return False
            mid = (lo + hi) / 2
            q = pose(
                a.position.x_m + mid * dx,
                a.position.y_m + mid * dy,
                a.yaw_rad + mid * angle,
            )
            gap = self.gap(q)
            if gap <= threshold:
                return False
            intervals.extend(
                ((mid, hi, gap, right_gap, depth + 1), (lo, mid, left_gap, gap, depth + 1))
            )
        return True

    def connect(self, a: PoseSE2, b: PoseSE2) -> tuple[PoseSE2, ...] | None:
        if a == b:
            return ()
        if a.position == b.position or a.yaw_rad == b.yaw_rad:
            return (b,) if self.edge(a, b) else None
        for intermediate in (
            PoseSE2(position=b.position, yaw_rad=a.yaw_rad),
            PoseSE2(position=a.position, yaw_rad=b.yaw_rad),
        ):
            if self.edge(a, intermediate) and self.edge(intermediate, b):
                return intermediate, b
        return None

    def run(self, start: PoseSE2, goal: PoseSE2) -> _SearchOutcome:
        started = monotonic()
        try:
            poses, reason = self.search(start, goal)
        except _Deadline:
            poses, reason = (), Reason.TIMEOUT
        return _SearchOutcome(
            poses, reason, SearchStatistics(self.expanded, self.checked, monotonic() - started)
        )

    def search(self, start: PoseSE2, goal: PoseSE2) -> tuple[tuple[PoseSE2, ...], Reason]:
        self.check_time()
        threshold = self.model.clearance_m + self.scene.guard
        if min(self.gap(start), self.gap(goal)) <= threshold:
            return (), Reason.VERIFICATION_FAILED
        direct = self.connect(start, goal)
        if direct is not None:
            return (start, *direct), Reason.VERIFIED_PATH

        step = self.config.translation_step_m
        bins = 1
        angle_step = 0.0
        if self.model.allow_rotation:
            if self.config.angular_step_rad <= ulp(tau):
                return (), Reason.DISCRETIZATION_LIMIT
            bins = max(3, ceil(tau / self.config.angular_step_rad))
            angle_step = tau / bins
        x0, y0 = start.position.x_m, start.position.y_m
        gx, gy = goal.position.x_m, goal.position.y_m
        xmin, ymin, xmax, ymax = self.scene.bounds
        radius = self.scene.radius
        if step <= self.scene.guard:
            return (), Reason.DISCRETIZATION_LIMIT

        def lattice_pose(node: LatticeNode) -> PoseSE2:
            ix, iy, it = node
            return pose(x0 + ix * step, y0 + iy * step, start.yaw_rad + it * angle_step)

        def distance(q: PoseSE2) -> float:
            return hypot(q.position.x_m - gx, q.position.y_m - gy)

        # A grid route pays Manhattan distance until the final straight connector.
        # A connector of length at most 1.5 * step saves at most (sqrt(2)-1) times that.
        connector_limit = 1.5 * step
        diagonal_saving = (sqrt(2) - 1) * connector_limit

        def heuristic(q: PoseSE2) -> float:
            manhattan = abs(q.position.x_m - gx) + abs(q.position.y_m - gy)
            translation = max(distance(q), manhattan - diagonal_saving)
            return translation + radius * abs(yaw_delta(q, goal))

        offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        if self.model.allow_rotation:
            offsets.extend(((0, 0, 1), (0, 0, -1)))
        root: LatticeNode = (0, 0, 0)
        serial = count()
        queue = [(heuristic(start), next(serial), 0.0, root)]
        costs = {root: 0.0}
        parent: dict[LatticeNode, LatticeNode] = {}
        while queue:
            self.check_time()
            _, _, cost, node = heappop(queue)
            if cost != costs[node]:
                continue
            if self.expanded >= self.budget:
                return (), Reason.DISCRETIZATION_LIMIT
            self.expanded += 1
            current = lattice_pose(node)
            if distance(current) <= connector_limit:
                connector = self.connect(current, goal)
                if connector is not None:
                    route = [current]
                    while node in parent:
                        self.check_time()
                        node = parent[node]
                        route.append(lattice_pose(node))
                    return (*reversed(route), *connector), Reason.VERIFIED_PATH
            ix, iy, it = node
            for dx, dy, dt in offsets:
                self.check_time()
                neighbor = (ix + dx, iy + dy, (it + dt) % bins)
                candidate = lattice_pose(neighbor)
                x, y = candidate.position.x_m, candidate.position.y_m
                if not (
                    xmin - radius <= x <= xmax + radius and ymin - radius <= y <= ymax + radius
                ):
                    continue
                increment = step if dt == 0 else self.scene.radius * angle_step
                new_cost = cost + increment
                if new_cost >= costs.get(neighbor, float("inf")):
                    continue
                if self.edge(current, candidate):
                    costs[neighbor] = new_cost
                    parent[neighbor] = node
                    heappush(
                        queue, (new_cost + heuristic(candidate), next(serial), new_cost, neighbor)
                    )
        return (), Reason.SEARCH_EXHAUSTED


class LatticeMotionPlanner:
    def __init__(
        self,
        model: PlanarModel | None = None,
        config: SearchConfig | None = None,
        *,
        verifier: TrajectoryVerifier | None = None,
        cache_capacity: int = 16,
    ) -> None:
        if type(cache_capacity) is not int or cache_capacity < 0:
            raise ValueError("cache_capacity must be a nonnegative integer")
        self._cache_capacity = cache_capacity
        self._cache: OrderedDict[tuple[str, PlanarModel, SearchConfig], PlanningAssessment] = (
            OrderedDict()
        )
        self._cache_lock = Lock()
        self.model = PlanarModel() if model is None else model
        self.config = SearchConfig() if config is None else config
        if isinstance(verifier, SweptMotionVerifier) and verifier.model != self.model:
            raise ValueError("the verifier must use the planner's declared model")
        self.verifier = verifier

    def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
        return self.assess_detailed(query, timeout_s=timeout_s).result

    def assess_detailed(self, query: MotionQuery, *, timeout_s: float) -> PlanningAssessment:
        if not isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        started = monotonic()
        deadline = started + timeout_s
        model, config, verifier = self.model, self.config, self.verifier
        key = None
        if timeout_s > 0 and self._cache_capacity and verifier is None:
            key = query.model_dump_json(), model, config
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None and monotonic() < deadline:
                    self._cache.move_to_end(key)
                    return replace(
                        cached,
                        conservative=None,
                        optimistic=None,
                        cache_hit=True,
                        elapsed_s=monotonic() - started,
                    )
        assessment = self._assess(query, model, config, verifier, started, deadline)
        if key is not None and assessment.result.verdict is not Verdict.UNKNOWN:
            with self._cache_lock:
                self._cache[key] = assessment
                self._cache.move_to_end(key)
                if len(self._cache) > self._cache_capacity:
                    self._cache.popitem(last=False)
        return assessment

    def _assess(
        self,
        query: MotionQuery,
        model: PlanarModel,
        config: SearchConfig,
        verifier: TrajectoryVerifier | None,
        started: float,
        deadline: float,
    ) -> PlanningAssessment:
        conservative: SearchStatistics | None = None
        optimistic: SearchStatistics | None = None
        optimistic_found = False
        world = query.world
        rotation = "enabled" if model.allow_rotation else "disabled"
        uncertainty = UncertaintyReport(
            assumptions=tuple(
                dict.fromkeys(
                    (
                        *world.uncertainty.assumptions,
                        *world.assumptions,
                        f"Planar holonomic model with {model.clearance_m:g} m clearance "
                        f"and in-place rotation {rotation}.",
                        "Grid extent bounds the workspace. Boundary contact is forbidden.",
                        "Overhead clearance, structural loading and lifting are outside the model.",
                    )
                )
            ),
            unknown_region_ids=world.uncertainty.unknown_region_ids,
            empirical_error_m=world.uncertainty.empirical_error_m,
            sample_count=world.uncertainty.sample_count,
            evidence=world.uncertainty.evidence,
        )

        def complete(result: ReachabilityResult, detail: str) -> PlanningAssessment:
            return PlanningAssessment(
                result, conservative, optimistic, optimistic_found, monotonic() - started, detail
            )

        def unresolved(reason: Reason, detail: str) -> PlanningAssessment:
            return complete(
                ReachabilityResult(
                    context=context(query),
                    verdict=Verdict.UNKNOWN,
                    reason=reason,
                    uncertainty=uncertainty,
                ),
                detail,
            )

        try:
            if monotonic() >= deadline:
                raise _Deadline
            if not model.supports(query):
                return unresolved(Reason.UNSUPPORTED_GEOMETRY, "Unsupported transport model.")
            if legacy_visual_evidence(world.uncertainty):
                return unresolved(Reason.MISSING_EVIDENCE, UNGATED_DETAIL)
            scene = Scene(query)
            if monotonic() >= deadline:
                raise _Deadline
            obstruction = certify(query, scene)
            if monotonic() >= deadline:
                raise _Deadline
            if obstruction is not None:
                return complete(
                    ReachabilityResult(
                        context=context(query),
                        verdict=Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                        reason=Reason.VERIFIED_OBSTRUCTION,
                        uncertainty=uncertainty,
                        obstruction=obstruction,
                    ),
                    obstruction.proof_summary,
                )

            if scene.unknown:
                uncertainty = uncertainty.model_copy(
                    update={
                        "assumptions": (
                            *uncertainty.assumptions,
                            "Conservative search and verification exclude all grid UNKNOWN cells.",
                        ),
                    }
                )
            op = query.operation
            primary = _LatticeSearch(
                scene,
                model,
                config,
                deadline,
                optimistic=False,
                expansion_budget=config.max_expansions,
            ).run(op.start, op.goal)
            conservative = primary.statistics
            if monotonic() >= deadline or primary.reason is Reason.TIMEOUT:
                raise _Deadline
            if primary.poses:
                digest = sha256(
                    (
                        query.model_dump_json()
                        + "|"
                        + "|".join(q.model_dump_json() for q in primary.poses)
                    ).encode()
                ).hexdigest()
                trajectory = Trajectory(
                    trajectory_id=f"path:{digest}", frame_id=op.frame_id, poses=primary.poses
                )
                if verifier is None:
                    report = SweptMotionVerifier(model).verify(query, trajectory, deadline=deadline)
                else:
                    report = verifier.verify(query, trajectory)
                if monotonic() >= deadline:
                    raise _Deadline
                if (
                    report.swept_motion_verified
                    and report.context == context(query)
                    and report.trajectory_id == trajectory.trajectory_id
                    and trajectory_evidence(trajectory) in report.evidence
                ):
                    return complete(
                        ReachabilityResult(
                            context=context(query),
                            verdict=Verdict.FEASIBLE_UNDER_MODEL,
                            reason=Reason.VERIFIED_PATH,
                            uncertainty=uncertainty,
                            trajectory=trajectory,
                            verification=report,
                        ),
                        report.explanation,
                    )
                return unresolved(Reason.VERIFICATION_FAILED, report.explanation)
            if scene.unknown and config.test_optimistic:
                uncertainty = uncertainty.model_copy(
                    update={
                        "assumptions": (
                            *uncertainty.assumptions,
                            "Optimistic search allows UNKNOWN cells only to test for a route.",
                        ),
                    }
                )
                alternate = _LatticeSearch(
                    scene,
                    model,
                    config,
                    deadline,
                    optimistic=True,
                    expansion_budget=config.max_expansions - primary.statistics.expanded,
                ).run(op.start, op.goal)
                optimistic = alternate.statistics
                if monotonic() >= deadline or alternate.reason is Reason.TIMEOUT:
                    raise _Deadline
                optimistic_found = bool(alternate.poses)
                if optimistic_found:
                    return unresolved(
                        Reason.MISSING_EVIDENCE,
                        "A route candidate exists when UNKNOWN cells are allowed.",
                    )
            detail = {
                Reason.VERIFICATION_FAILED: "A required endpoint fails planar collision checks.",
                Reason.SEARCH_EXHAUSTED: "The finite lattice yielded no accepted route.",
                Reason.DISCRETIZATION_LIMIT: "Lattice resolution or expansion budget was limiting.",
            }[primary.reason]
            return unresolved(primary.reason, detail)
        except _Deadline:
            return unresolved(Reason.TIMEOUT, "The query deadline expired.")
        except (ValueError, GEOSException, OverflowError):
            return unresolved(Reason.UNSUPPORTED_GEOMETRY, "Geometry evaluation failed.")
