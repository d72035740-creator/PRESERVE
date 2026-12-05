"""Independent continuous swept-motion verification."""

from hashlib import sha256
from itertools import pairwise
from math import hypot
from time import monotonic

from shapely.errors import GEOSException

from preserve.interfaces import MotionQuery
from preserve.schemas import EvidenceReference, Trajectory, TrajectoryVerificationReport
from preserve.world_model.evidence import UNGATED_DETAIL, legacy_visual_evidence

from .geometry import PlanarModel, Scene, context, evidence, footprint_at, pose, yaw_delta


class SweptMotionVerifier:
    def __init__(self, model: PlanarModel | None = None, *, max_depth: int = 16) -> None:
        if type(max_depth) is not int or not 0 <= max_depth <= 24:
            raise ValueError("max_depth must be an integer between 0 and 24")
        self.model = PlanarModel() if model is None else model
        self.max_depth = max_depth

    def verify(
        self, query: MotionQuery, trajectory: Trajectory, *, deadline: float = float("inf")
    ) -> TrajectoryVerificationReport:
        try:
            lower, detail = self._check(query, trajectory, deadline)
        except (ValueError, GEOSException, OverflowError):
            lower, detail = None, "Geometry could not be evaluated reliably."
        reference = trajectory_evidence(trajectory)
        return TrajectoryVerificationReport(
            context=context(query),
            trajectory_id=trajectory.trajectory_id,
            verifier_id="independent-midpoint-sweep-v1",
            swept_motion_verified=lower is not None,
            minimum_clearance_m=lower,
            evidence=(*evidence(query), reference),
            explanation=detail,
        )

    def _check(
        self, query: MotionQuery, trajectory: Trajectory, deadline: float
    ) -> tuple[float | None, str]:
        if not self.model.supports(query):
            return None, "Unsupported transport model."
        if legacy_visual_evidence(query.world.uncertainty):
            return None, UNGATED_DETAIL
        poses = trajectory.poses
        if (
            trajectory.frame_id != query.operation.frame_id
            or poses[0] != query.operation.start
            or poses[-1] != query.operation.goal
        ):
            return None, "Trajectory frame or required endpoints differ."
        scene = Scene(query)
        threshold = self.model.clearance_m + scene.guard
        minimum = float("inf")
        for q in poses:
            if monotonic() >= deadline:
                return None, "Verification deadline reached."
            gap = scene.gap(footprint_at(scene.footprint, q))
            if gap <= threshold:
                return None, "A trajectory pose violates containment, occupancy or clearance."
            minimum = min(minimum, gap - scene.guard)
        for a, b in pairwise(poses):
            dx = b.position.x_m - a.position.x_m
            dy = b.position.y_m - a.position.y_m
            angle = yaw_delta(a, b)
            if angle and not self.model.allow_rotation:
                return None, "Rotation is disabled for this model."
            speed = hypot(dx, dy) + scene.radius * abs(angle)
            intervals = [(0.0, 1.0, 0)]
            while intervals:
                if monotonic() >= deadline:
                    return None, "Verification deadline reached."
                lo, hi, depth = intervals.pop()
                mid = (lo + hi) / 2
                q = pose(
                    a.position.x_m + mid * dx, a.position.y_m + mid * dy, a.yaw_rad + mid * angle
                )
                gap = scene.gap(footprint_at(scene.footprint, q))
                if gap <= threshold:
                    return None, "An intermediate pose violates a geometry or clearance constraint."
                lower = gap - speed * (hi - lo) / 2 - scene.guard
                if lower > self.model.clearance_m:
                    minimum = min(minimum, lower)
                elif depth >= self.max_depth:
                    return None, "Subdivision limit reached before a safe sweep could be proved."
                else:
                    intervals.extend(((mid, hi, depth + 1), (lo, mid, depth + 1)))
        return minimum, "Verified every pose and bounded the continuous conservative sweep."


def trajectory_evidence(trajectory: Trajectory) -> EvidenceReference:
    digest = sha256(trajectory.model_dump_json().encode()).hexdigest()
    return EvidenceReference(
        evidence_id="verified-trajectory-input",
        source_uri=f"urn:sha256:{digest}",
        sha256=digest,
        description="SHA-256 of the canonical trajectory JSON supplied to the verifier",
    )
