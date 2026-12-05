"""Sufficient continuous obstructions in an optimistic geometric relaxation."""

from fractions import Fraction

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
