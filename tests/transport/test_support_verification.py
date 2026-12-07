"""Analytic and fail-closed regressions for physical transport verification."""

from hashlib import sha256

import pytest

from preserve.interfaces import MotionQuery
from preserve.project.context import canonical_sha
from preserve.schemas import (
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    SpatialWorldState,
    Trajectory,
    UncertaintyReport,
)
from preserve.transport.mcp import verify_physical_transport
from preserve.transport.support import Elevation, SupportCell, SupportSurvey, TransportSpec
from preserve.transport.verify import verify_transport
from preserve.world_model.grid import GridSpec


def point(x, y):
    return MetricPoint(x_m=x, y_m=y)


def ref(name):
    return EvidenceReference(
        evidence_id=name,
        source_uri=f"urn:analytic:{name}",
        sha256=sha256(name.encode()).hexdigest(),
        description="Analytic test assertion.",
    )


def case(condition="flat"):
    grid = GridSpec(
        frame_id="site", origin=point(0, 0), resolution_m=1, width_cells=8, height_cells=5
    )
    world = SpatialWorldState(
        world_id="analytic-route",
        version=1,
        uncertainty=UncertaintyReport(assumptions=("Analytic test floor.",)),
        occupancy=grid.grid(((OccupancyState.FREE,) * 8,) * 5),
    )
    start, goal = (
        PoseSE2(position=point(1.5, 2.5), yaw_rad=0),
        PoseSE2(position=point(6.5, 2.5), yaw_rad=0),
    )
    supports = tuple(point(x, y) for x, y in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)))
    op = EquipmentOperation(
        operation_id="move",
        equipment=EquipmentSpec(
            equipment_id="rated-trolley",
            footprint=Polygon2D(exterior=supports),
            height_m=1.0,
        ),
        activity_id="delivery",
        frame_id="site",
        start=start,
        goal=goal,
    )
    query = MotionQuery(world=world, operation=op, model_id="holonomic-se2-v1")
    path = Trajectory(trajectory_id="exact-path", frame_id="site", poses=(start, goal))
    spec = TransportSpec(
        equipment_id="rated-trolley",
        contacts=supports,
        envelope_height_m=1.05,
        overhead_margin_m=0.05,
        max_grade=0.15,
        max_step_up_m=0.025,
        max_step_down_m=0.03,
        max_support_span_m=0.30,
        source=ref("rating"),
    )
    cells = []
    for r in range(5):
        for c in range(8):
            feature = r == 2 and c == 3
            z = (0.08 if c >= 3 else 0) if condition == "step" else 0
            g = 0
            if condition in {"ramp", "steep"}:
                g = (0.05 if condition == "ramp" else 0.20) if c == 3 else 0
                z = g / 2 if c == 3 else (0.05 if condition == "ramp" else 0.20) if c > 3 else 0
            if condition == "missing" and feature:
                continue
            cells.append(
                SupportCell(
                    row=r,
                    column=c,
                    surface=None
                    if condition == "void" and feature
                    else Elevation(center_z_m=z, grade_x=g, z_error_m=0.001),
                    confirmed_void=condition == "void" and feature,
                    free_through_z_m=None
                    if condition in {"missing-headroom", "obstruction"} and feature
                    else 2,
                    obstruction_at_or_below_z_m=0.85
                    if condition == "obstruction" and feature
                    else None,
                    evidence=(ref("survey"),),
                )
            )
    return (
        query,
        path,
        SupportSurvey(world_sha256=canonical_sha(world), grid=grid, cells=tuple(cells)),
        spec,
    )


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("flat", "FEASIBLE_UNDER_MODEL"),
        ("ramp", "FEASIBLE_UNDER_MODEL"),
        ("step", "INFEASIBLE_FOR_TRAJECTORY"),
        ("steep", "INFEASIBLE_FOR_TRAJECTORY"),
        ("void", "INFEASIBLE_FOR_TRAJECTORY"),
        ("missing", "UNRESOLVED"),
        ("missing-headroom", "UNRESOLVED"),
    ],
)
def test_analytic_independent_cases(condition, expected):
    result = verify_transport(*case(condition))
    assert result.planar_clearance_m is not None
    assert result.verdict == expected
    assert len(result.evidence) >= 3


def test_positive_planar_distance_does_not_imply_transport_or_headroom():
    query, path, _, rating = case()
    result = verify_transport(query, path)
    assert result.planar_clearance_m > 0
    assert result.verdict == "UNRESOLVED"
    query, path, survey, rating = case("obstruction")
    assert verify_transport(query, path, survey, rating).verdict == "INFEASIBLE_FOR_TRAJECTORY"


def test_transport_mismatch_and_unbounded_sensor_error_fail_closed():
    query, path, survey, spec = case()
    invalid = survey.model_copy(update={"world_sha256": "0" * 64})
    assert verify_transport(query, path, invalid, spec).verdict == "UNRESOLVED"
    cells = tuple(
        c.model_copy(update={"surface": Elevation(center_z_m=0, z_error_m=0.1)})
        if (c.row, c.column) == (2, 3)
        else c
        for c in survey.cells
    )
    uncertain = survey.model_copy(update={"cells": cells})
    assert verify_transport(query, path, uncertain, spec).verdict == "UNRESOLVED"


def test_wire_endpoint_keeps_provenance():
    query, path, survey, spec = case()
    result = verify_physical_transport(
        query.model_dump_json(),
        path.model_dump_json(),
        survey.model_dump_json(),
        spec.model_dump_json(),
    )
    assert result.verdict == "FEASIBLE_UNDER_MODEL"
    assert result.world_sha256 == survey.world_sha256 and result.survey_sha256 == canonical_sha(
        survey
    )


def test_long_continuous_grade_uses_local_support_span():
    query, path, survey, rating = case()
    cells = tuple(
        c.model_copy(
            update={
                "surface": Elevation(
                    center_z_m=0.065 * (c.column + 0.5), grade_x=0.065, z_error_m=0.001
                )
            }
        )
        for c in survey.cells
    )
    result = verify_transport(query, path, survey.model_copy(update={"cells": cells}), rating)
    assert result.verdict == "FEASIBLE_UNDER_MODEL"


def test_corner_continuity_checks_direct_diagonal_jump():
    from preserve.transport.verify import _seams

    _, _, survey, rating = case()
    patches = {}
    for r in (2, 3):
        for c in (2, 3):
            patches[r, c] = SupportCell(
                row=r,
                column=c,
                surface=Elevation(center_z_m=0.02 * (r + c - 4), z_error_m=0),
                evidence=(ref("diagonal-survey"),),
            )
    issues = set()
    _seams(survey.grid, set(patches), patches, rating, issues)
    # Each edge differs by 20 mm, but one direct diagonal jump differs by 40 mm.
    assert "Continuity across a swept cell seam is unverified." in issues
