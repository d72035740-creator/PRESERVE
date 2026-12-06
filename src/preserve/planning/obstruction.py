"""Sufficient continuous obstructions in an optimistic geometric relaxation."""

from collections import deque
from fractions import Fraction
from math import pi

from shapely import STRtree
from shapely.geometry import box

from preserve.interfaces import MotionQuery
from preserve.schemas import ObstructionCertificate, Polygon2D

from .geometry import Scene, context, evidence


def _centered_disk_limit(body: Polygon2D) -> Fraction:
    """Exact squared distance to the closest ring, or zero if the origin is outside."""
    inside = False
    minimum: Fraction | None = None
    for ring in (body.exterior, *body.holes):
        points = [(Fraction(p.x_m), Fraction(p.y_m)) for p in ring]
        for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1], strict=True):
            dx, dy = bx - ax, by - ay
            if (ay > 0) != (by > 0) and ax - ay * dx / dy > 0:
                inside = not inside
            t = max(Fraction(0), min(Fraction(1), -(ax * dx + ay * dy) / (dx**2 + dy**2)))
            distance = (ax + t * dx) ** 2 + (ay + t * dy) ** 2
            minimum = distance if minimum is None else min(minimum, distance)
    return minimum if inside and minimum is not None else Fraction(0)


def _slice_is_blocked(
    intervals: list[tuple[float, float]], low: float, high: float, squared_diameter: Fraction
) -> bool:
    # Every free interval on the slice must fit the disk's diameter along that line.
    for start, end in sorted(intervals):
        if end < low:
            continue
        gap = Fraction(min(start, high)) - Fraction(low)
        if gap > 0 and gap**2 >= squared_diameter:
            return False
        low = max(low, end)
        if low >= high:
            return True
    return (Fraction(high) - Fraction(low)) ** 2 < squared_diameter


def _connected_crosscut(
    scene: Scene, axis: int, a: float, b: float
) -> tuple[tuple[float, float, float, float], ...]:
    """Find a chain of occupied rectangles across the endpoint slab."""
    other = 1 - axis
    low, high = scene.bounds[other], scene.bounds[other + 2]
    # The tree's x axis represents the endpoint axis, y the perpendicular axis.
    # Ignore degenerate clips. This only makes the relaxation more permissive.
    clips: list[tuple[float, float, float, float]] = []
    for rect in scene.rectangles:
        left, right = max(a, rect[axis]), min(b, rect[axis + 2])
        bottom, top = max(low, rect[other]), min(high, rect[other + 2])
        if left < right and bottom < top:
            clips.append((left, bottom, right, top))
    roots = [i for i, rect in enumerate(clips) if rect[1] == low]
    if not roots or not any(rect[3] == high for rect in clips):
        return ()
    shapes = [box(*rect) for rect in clips]
    index = STRtree(shapes)
    parents: dict[int, int | None] = dict.fromkeys(roots)
    frontier = deque(roots)
    while frontier:
        current = frontier.popleft()
        if clips[current][3] == high:
            chain = []
            cursor: int | None = current
            while cursor is not None:
                chain.append(clips[cursor])
                cursor = parents[cursor]
            return tuple(reversed(chain))
        # For axis-aligned rectangles the bounding-box query is exact, including contact.
        for neighbor in sorted(map(int, index.query(shapes[current]))):
            if neighbor not in parents:
                parents[neighbor] = current
                frontier.append(neighbor)
    return ()


def _diagonal_orientation_barrier(query: MotionQuery, scene: Scene) -> str:
    """Separate endpoint yaw sectors when both gates have no legal reference point."""
    low_gate, high_gate = pi / 4, 3 * pi / 4
    start, goal = query.operation.start.yaw_rad, query.operation.goal.yaw_rad
    # Keep endpoint classification away from floating-point representations of the gates.
    if min(abs(yaw - gate) for yaw in (start, goal) for gate in (low_gate, high_gate)) < 1e-12:
        return ""
    if (low_gate < start < high_gate) == (low_gate < goal < high_gate):
        return ""

    workspace = scene.bounds
    limits = list(workspace)
    for axis in (0, 1):
        other = 1 - axis
        for rect in scene.rectangles:
            if rect[other] > workspace[other] or rect[other + 2] < workspace[other + 2]:
                continue
            if rect[axis] <= workspace[axis]:
                limits[axis] = max(limits[axis], rect[axis + 2])
            if rect[axis + 2] >= workspace[axis + 2]:
                limits[axis + 2] = min(limits[axis + 2], rect[axis])

    # Rational interval enclosing 1/sqrt(2). Widen all reference-point bounds.
    lower = Fraction(70710678, 100000000)
    upper = Fraction(70710679, 100000000)
    points = [(Fraction(x), Fraction(y)) for x, y in scene.footprint.exterior.coords]
    for sign in (1, -1):
        x = [sign * a - b for a, b in points]
        y = [a + sign * b for a, b in points]
        bounds = []
        for coefficients, lo, hi in zip((x, y), limits[:2], limits[2:], strict=True):
            minimum, maximum = min(coefficients), max(coefficients)
            bounds.append(
                (
                    Fraction(lo) - max(minimum * lower, minimum * upper),
                    Fraction(hi) - min(maximum * lower, maximum * upper),
                )
            )
        (x0, x1), (y0, y1) = bounds
        if x0 > x1 or y0 > y1:
            continue
        if not any(
            Fraction(a) <= x0 <= x1 <= Fraction(c) and Fraction(b) <= y0 <= y1 <= Fraction(d)
            for a, b, c, d in scene.rectangles
        ):
            return ""
    return (
        "Full-span known boundary bands restrict the footprint to an inner rectangle. "
        "At yaw pi/4 and 3pi/4, outward-rounded reference-point bounds are empty "
        "or lie within a known occupied rectangle. The endpoint yaws are in different "
        "components of the orientation circle with these two yaws removed."
    )


def certify(query: MotionQuery, scene: Scene) -> ObstructionCertificate | None:
    x0, y0, x1, y1 = scene.bounds
    workspace = (x0, y0, x1, y1)
    op = query.operation
    radius_squared = _centered_disk_limit(op.equipment.footprint)
    if radius_squared == 0:
        return None
    method = ""
    proof = ""
    for axis, name in enumerate(("x", "y")):
        lo, hi = workspace[axis], workspace[axis + 2]
        span = Fraction(hi) - Fraction(lo)
        if 4 * radius_squared > span**2:
            method = "centered-disk-workspace-span-v1"
            proof = (
                f"The squared diameter of a disk contained in the footprint is "
                f"{4 * radius_squared}, strictly greater than the squared workspace "
                f"{name} span {span**2}. Every orientation contains this disk."
            )
            break
        other = 1 - axis
        low, high = workspace[other], workspace[other + 2]
        a, b = sorted(getattr(p.position, f"{name}_m") for p in (op.start, op.goal))
        cut = a / 2 + b / 2
        for rect in scene.rectangles:
            left = max(a, rect[axis])
            right = min(b, rect[axis + 2])
            if left < right and rect[other] <= low and rect[other + 2] >= high:
                cut = left / 2 + right / 2
                break
        if a < cut < b and _slice_is_blocked(
            [
                (rect[other], rect[other + 2])
                for rect in scene.rectangles
                if rect[axis] <= cut <= rect[axis + 2]
            ],
            low,
            high,
            4 * radius_squared,
        ):
            method = "known-occupied-center-crosscut-v1"
            proof = (
                f"Known closed occupied rectangles and workspace limits leave no gap "
                f"wide enough for the centered disk on the slice {name}={cut!r} m. "
                "The endpoint reference points straddle the slice. Every continuous "
                "reference-point path crosses it while carrying the disk at every yaw."
            )
            break
        chain = _connected_crosscut(scene, axis, a, b)
        if chain:
            method = "known-occupied-connected-crosscut-v1"
            proof = (
                f"In coordinates with {name} as the endpoint axis, the closed occupied "
                f"rectangle chain {chain!r} connects the opposite workspace boundaries "
                f"inside the endpoint slab [{a!r}, {b!r}]. The chain contains a boundary "
                "crosscut, which separates the endpoint sides for a continuous "
                "reference-point path avoiding known occupancy."
            )
            break
    if not proof:
        proof = _diagonal_orientation_barrier(query, scene)
        method = "known-occupied-diagonal-orientation-barrier-v1"
    if not proof:
        return None
    return ObstructionCertificate(
        certificate_id=f"{method}:{query.world.version}",
        context=context(query),
        method=method,
        assumptions=(
            *query.world.assumptions,
            *query.world.uncertainty.assumptions,
            "Grid extent is the workspace and known obstacles and occupied cells are closed.",
            "The relaxation ignores UNKNOWN occupancy, clearance and transport restrictions.",
        ),
        evidence=evidence(query),
        proof_summary=proof,
    )
