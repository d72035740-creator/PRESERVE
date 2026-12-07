"""Independent support and headroom verification of an exact planar trajectory."""

from itertools import pairwise
from math import ceil, cos, floor, hypot, sin
from typing import Literal

from shapely.geometry import MultiPoint, Point, Polygon, box

from preserve.interfaces import MotionQuery
from preserve.planning.geometry import footprint_at, pose, yaw_delta
from preserve.planning.verifier import SweptMotionVerifier, trajectory_evidence
from preserve.project.context import canonical_sha
from preserve.schemas import EvidenceReference, PoseSE2, Trajectory
from preserve.schemas.base import Contract, Nonnegative
from preserve.world_model.grid import GridSpec

from .support import SupportCell, SupportSurvey, TransportSpec

Index = tuple[int, int]
EPS = 1e-9


class TransportReport(Contract):
    verdict: Literal["FEASIBLE_UNDER_MODEL", "INFEASIBLE_FOR_TRAJECTORY", "UNRESOLVED"]
    trajectory_sha256: str
    world_sha256: str
    survey_sha256: str | None
    transport_spec_sha256: str | None
    planar_clearance_m: Nonnegative | None
    support_and_headroom_cells: int
    reasons: tuple[str, ...]
    evidence: tuple[EvidenceReference, ...]


def _patch_bounds(
    grid: GridSpec, cell: SupportCell, bounds: tuple[float, float, float, float]
) -> tuple[float, float]:
    assert cell.surface is not None
    x0, y0, x1, y1 = grid.bounds(cell.row, cell.column)
    lx, ly, ux, uy = bounds
    values = [
        cell.surface.at(x - (x0 + x1) / 2, y - (y0 + y1) / 2) for x in (lx, ux) for y in (ly, uy)
    ]
    return min(v[0] for v in values), max(v[1] for v in values)


def _cells(grid: GridSpec, bounds: tuple[float, float, float, float]) -> set[Index]:
    x0, y0, x1, y1 = bounds
    n = grid.resolution_m
    x, y = grid.origin.x_m, grid.origin.y_m
    return {
        (r, c)
        for r in range(
            max(0, floor((y0 - y - EPS) / n)), min(grid.height_cells, floor((y1 - y + EPS) / n) + 1)
        )
        for c in range(
            max(0, floor((x0 - x - EPS) / n)), min(grid.width_cells, floor((x1 - x + EPS) / n) + 1)
        )
    }


def _contact(pose: PoseSE2, u: float, v: float) -> tuple[float, float]:
    a = pose.yaw_rad
    return (
        pose.position.x_m + u * cos(a) - v * sin(a),
        pose.position.y_m + u * sin(a) + v * cos(a),
    )


def _track_samples(grid: GridSpec, a: tuple[float, float], b: tuple[float, float]) -> list[float]:
    """Interior sample of each exact raster traversal interval for translation."""
    cuts = {0.0, 1.0}
    for x, y, origin in zip(a, b, (grid.origin.x_m, grid.origin.y_m), strict=True):
        if x == y:
            continue
        interval = sorted(((x - origin) / grid.resolution_m, (y - origin) / grid.resolution_m))
        for i in range(floor(interval[0]) + 1, floor(interval[1]) + 1):
            t = (origin + i * grid.resolution_m - x) / (y - x)
            if 0 < t < 1:
                cuts.add(t)
    return sorted(cuts)


def verify_transport(
    query: MotionQuery,
    trajectory: Trajectory,
    survey: SupportSurvey | None = None,
    spec: TransportSpec | None = None,
) -> TransportReport:
    """Verify the existing planar proof plus conservative independent vertical conditions."""
    planar = SweptMotionVerifier().verify(query, trajectory)
    world_digest = canonical_sha(query.world)
    unknown, blocked = set[str](), set[str]()
    references = {ref.evidence_id: ref for ref in planar.evidence}
    inspected: set[Index] = set()
    grid = GridSpec.from_grid(query.world.occupancy)

    def bind(ref: EvidenceReference) -> None:
        if references.setdefault(ref.evidence_id, ref) != ref:
            raise ValueError("conflicting support evidence identifiers")

    if not planar.swept_motion_verified:
        unknown.add("No independent planar swept proof for the submitted trajectory.")
    if spec is None or survey is None:
        unknown.add("A rated transport configuration and registered support survey are required.")
    elif (
        spec.equipment_id != query.operation.equipment.equipment_id
        or survey.world_sha256 != world_digest
        or survey.grid != grid
    ):
        unknown.add("Support or transport evidence does not match the world and equipment.")
    elif planar.swept_motion_verified:
        bind(spec.source)
        footprint = query.operation.equipment.footprint
        body = Polygon(
            [(p.x_m, p.y_m) for p in footprint.exterior],
            [[(p.x_m, p.y_m) for p in ring] for ring in footprint.holes],
        )
        contacts = MultiPoint([(p.x_m, p.y_m) for p in spec.contacts])
        if not body.covers(contacts) or contacts.convex_hull.area <= EPS:
            unknown.add("Rated ground contacts are outside the footprint or lack a support area.")
        elif (
            query.operation.equipment.height_m is not None
            and spec.envelope_height_m < query.operation.equipment.height_m
        ):
            unknown.add("Transport envelope is smaller than the declared equipment height.")
        else:
            patch_map = {(cell.row, cell.column): cell for cell in survey.cells}
            poses = trajectory.poses
            segments = list(pairwise(poses)) or [(poses[0], poses[0])]
            headroom = spec.envelope_height_m + spec.overhead_margin_m
            radius = max(Point(p.x_m, p.y_m).distance(Point(0, 0)) for p in footprint.exterior)
            slices: list[tuple[PoseSE2, PoseSE2]] = []
            for a, b in segments:
                turn = yaw_delta(a, b)
                dx, dy = b.position.x_m - a.position.x_m, b.position.y_m - a.position.y_m
                count = max(1, ceil(2 * (hypot(dx, dy) + radius * abs(turn)) / grid.resolution_m))
                if len(slices) + count > 20_000:
                    unknown.add("Physical subdivision budget exhausted.")
                    break
                if turn == 0:
                    _translation_witness(grid, patch_map, a, b, spec, blocked)
                nodes = [a]
                for step in range(1, count):
                    t = step / count
                    nodes.append(
                        pose(a.position.x_m + t * dx, a.position.y_m + t * dy, a.yaw_rad + t * turn)
                    )
                nodes.append(b)
                slices.extend(pairwise(nodes))
            for a, b in slices:
                angular_expansion = radius * abs(yaw_delta(a, b))
                hull = footprint_at(body, a).union(footprint_at(body, b)).convex_hull
                # A square expansion contains all rotational deviations from translated A.
                x0, y0, x1, y1 = hull.bounds
                cover = (
                    x0 - angular_expansion,
                    y0 - angular_expansion,
                    x1 + angular_expansion,
                    y1 + angular_expansion,
                )
                touched = {
                    i
                    for i in _cells(grid, cover)
                    if angular_expansion or hull.intersects(box(*grid.bounds(*i)))
                }
                inspected.update(touched)
                ranges = []
                for i in sorted(touched):
                    cell = patch_map.get(i)
                    if cell is None or cell.surface is None:
                        unknown.add("Swept envelope lacks complete measured support.")
                    if cell is None:
                        continue
                    for ref in cell.evidence:
                        bind(ref)
                    if cell.free_through_z_m is None:
                        unknown.add("Swept envelope lacks a surveyed overhead free column.")
                    if cell.surface is not None:
                        ranges.append(_patch_bounds(grid, cell, grid.bounds(*i)))
                        if cell.surface.grade()[1] > spec.max_grade + EPS:
                            unknown.add("Surface grade cannot be bounded within the rated limit.")
                if len(ranges) == len(touched) and ranges:
                    lowest, highest = min(z[0] for z in ranges), max(z[1] for z in ranges)
                    if highest - lowest > spec.max_support_span_m + EPS:
                        unknown.add("Support variation may exceed the rated transport envelope.")
                    for i in touched:
                        cell = patch_map[i]
                        if cell.free_through_z_m is not None and (
                            cell.free_through_z_m < highest + headroom + EPS
                        ):
                            unknown.add(
                                "Surveyed headroom does not cover the maximum rated envelope."
                            )
                    _seams(grid, touched, patch_map, spec, unknown)
                _witness(grid, patch_map, body, a, spec, blocked)
                _witness(grid, patch_map, body, b, spec, blocked)
    state: Literal["FEASIBLE_UNDER_MODEL", "INFEASIBLE_FOR_TRAJECTORY", "UNRESOLVED"]
    state = (
        "INFEASIBLE_FOR_TRAJECTORY"
        if blocked
        else "UNRESOLVED"
        if unknown
        else "FEASIBLE_UNDER_MODEL"
    )
    return TransportReport(
        verdict=state,
        trajectory_sha256=trajectory_evidence(trajectory).sha256 or "",
        world_sha256=world_digest,
        survey_sha256=canonical_sha(survey) if survey else None,
        transport_spec_sha256=canonical_sha(spec) if spec else None,
        planar_clearance_m=planar.minimum_clearance_m,
        support_and_headroom_cells=len(inspected),
        reasons=tuple(sorted(blocked | unknown)),
        evidence=tuple(references.values()),
    )


def _seams(
    grid: GridSpec,
    indices: set[Index],
    patches: dict[Index, SupportCell],
    spec: TransportSpec,
    unknown: set[str],
) -> None:
    for r, c in indices:
        a = patches[r, c]
        x0, y0, x1, y1 = grid.bounds(r, c)
        for k in ((r + 1, c - 1), (r + 1, c), (r + 1, c + 1), (r, c + 1)):
            if k not in indices:
                continue
            b = patches[k]
            bx0, by0, bx1, by1 = grid.bounds(*k)
            # A contact can cross at a corner. Check both edge endpoints or that one vertex.
            p, q, u, v = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
            for x, y in ((p, q), (u, v)):
                al, ah = _patch_bounds(grid, a, (x, y, x, y))
                bl, bh = _patch_bounds(grid, b, (x, y, x, y))
                if max(ah - bl, bh - al) > min(spec.max_step_up_m, spec.max_step_down_m) + EPS:
                    unknown.add("Continuity across a swept cell seam is unverified.")


def _witness(
    grid: GridSpec,
    patches: dict[Index, SupportCell],
    body: Polygon,
    pose: PoseSE2,
    spec: TransportSpec,
    blocked: set[str],
) -> None:
    ground = []
    for contact in spec.contacts:
        x, y = _contact(pose, contact.x_m, contact.y_m)
        candidates = [patches.get(i) for i in _cells(grid, (x, y, x, y))]
        if not candidates or any(c is None or c.surface is None for c in candidates):
            if candidates and all(c is not None and c.confirmed_void for c in candidates):
                blocked.add("A rated ground contact intersects confirmed missing support.")
            return
        ground.append(min(_patch_bounds(grid, c, (x, y, x, y))[0] for c in candidates if c))
    shape = footprint_at(body, pose)
    xmin, ymin, xmax, ymax = shape.bounds
    for idx in _cells(grid, (xmin, ymin, xmax, ymax)):
        cell = patches.get(idx)
        if (
            cell is not None
            and cell.obstruction_at_or_below_z_m is not None
            and (
                shape.intersection(box(*grid.bounds(*idx))).area > EPS
                and cell.obstruction_at_or_below_z_m
                < min(ground) + spec.envelope_height_m + spec.overhead_margin_m - EPS
            )
        ):
            blocked.add(
                "Confirmed overhead obstruction violates rated headroom at a verified pose."
            )


def _translation_witness(
    grid: GridSpec,
    patches: dict[Index, SupportCell],
    a: PoseSE2,
    b: PoseSE2,
    spec: TransportSpec,
    blocked: set[str],
) -> None:
    for contact in spec.contacts:
        p = _contact(a, contact.x_m, contact.y_m)
        q = _contact(b, contact.x_m, contact.y_m)
        cuts = _track_samples(grid, p, q)
        previous = None
        for lo, hi in pairwise(cuts):
            t = (lo + hi) / 2
            x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
            cells = _cells(grid, (x, y, x, y))
            cell = patches.get(next(iter(cells))) if len(cells) == 1 else None
            if cell is not None and cell.confirmed_void:
                blocked.add("A rated ground contact crosses confirmed missing support.")
            if cell is not None and cell.surface is not None:
                if cell.surface.grade()[0] > spec.max_grade + EPS:
                    blocked.add("A required contact crosses a surface exceeding the rated grade.")
                if (
                    previous is not None
                    and abs(previous.row - cell.row) + abs(previous.column - cell.column) == 1
                ):
                    x0, y0 = p[0] + lo * (q[0] - p[0]), p[1] + lo * (q[1] - p[1])
                    bounds = (x0, y0, x0, y0)
                    al, ah = _patch_bounds(grid, previous, bounds)
                    bl, bh = _patch_bounds(grid, cell, bounds)
                    if bl - ah > spec.max_step_up_m + EPS or al - bh > spec.max_step_down_m + EPS:
                        blocked.add("A required contact crosses a step exceeding its rated limit.")
                previous = cell
            else:
                previous = None
