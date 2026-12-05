"""Test registration, revision semantics and retained contradictory evidence."""

from datetime import UTC, datetime

import pytest

from preserve.interfaces import ObservationFusion
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
)
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec

FREE, OCCUPIED, UNKNOWN = OccupancyState


def spec(x=0, width=3, height=1, resolution=1):
    return GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=x, y_m=0),
        resolution_m=resolution,
        width_cells=width,
        height_cells=height,
    )


def observation(name, grid, cells, *, plane="ground", error=0.02):
    evidence = EvidenceReference(
        evidence_id=f"image:{name}", source_uri=f"fixture/{name}", description="Synthetic."
    )
    uncertainty = UncertaintyReport(evidence=(evidence,), empirical_error_m=error, sample_count=5)
    calibration = CalibrationEvidence(
        calibration_id=f"cal:{name}",
        frame_id="site",
        floor_plane_id=plane,
        pixel_to_floor_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        evidence=(evidence,),
        uncertainty=uncertainty,
    )
    return SpatialObservation(
        observation_id=name,
        captured_at=datetime(2026, 12, 5, tzinfo=UTC),
        image=evidence,
        frame_id="site",
        floor_occupancy=grid.grid(cells),
        calibration=calibration,
        uncertainty=uncertainty,
    )


def test_conflicts_stick_across_serialized_revisions_and_replays():
    grid = spec()
    fusion = ConservativeFusion(FusionConfig(world_id="world", floor_plane_id="ground", grid=grid))
    protocol: ObservationFusion = fusion
    first = observation("first", grid, ((FREE, UNKNOWN, OCCUPIED),))
    second = observation("second", grid, ((OCCUPIED, FREE, UNKNOWN),), error=0.03)
    third = observation("third", grid, ((FREE, UNKNOWN, UNKNOWN),))
    base = protocol.fuse((first,))
    detailed = fusion.fuse_detailed((second,), base)
    assert detailed.world.version == 2
    assert detailed.world.occupancy.cells == ((UNKNOWN, FREE, OCCUPIED),)
    assert detailed.world.uncertainty.unknown_region_ids == ("conflict:0:0:1",)
    assert detailed.conflict_cells == 1
    assert detailed.sources[0][0].occupied == ("second",)
    assert detailed.sources[0][0].inherited
    assert detailed.world.uncertainty.empirical_error_m == 0.03
    assert detailed.world.uncertainty.sample_count == 5
    assert {ref.evidence_id for ref in detailed.world.evidence} >= {"image:first", "image:second"}
    prior = SpatialWorldState.model_validate_json(detailed.world.model_dump_json())
    next_world = protocol.fuse((third,), prior)
    assert next_world.version == 3
    assert next_world.occupancy == prior.occupancy
    assert protocol.fuse((third, first), next_world) == next_world
    replay = fusion.fuse_detailed((third, first, second))
    assert replay.world.occupancy == next_world.occupancy
    assert replay.sources[0][0].free == ("first", "third")
    assert replay.sources[0][0].occupied == ("second",)
    with pytest.raises(ValueError, match="ID reused"):
        protocol.fuse((observation("second", grid, ((FREE, FREE, FREE),)),), prior)


def test_metric_registration_conservative_partial_coverage_and_point_intersections():
    fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", grid=spec())
    )
    shifted = observation(
        "shifted",
        spec(x=0.5, width=4, height=2, resolution=0.5),
        ((FREE, FREE, FREE, FREE), (FREE, FREE, FREE, FREE)),
    )
    small_block = observation(
        "block", spec(x=2.25, width=1, height=1, resolution=0.5), ((OCCUPIED,),)
    )
    result = fusion.fuse_detailed((shifted, small_block))
    assert result.world.occupancy.cells == ((UNKNOWN, FREE, OCCUPIED),)
    assert result.unknown_area_m2 == 1
    assert result.conflict_cells == 0


def test_wrong_plane_and_wrong_prior_fail():
    grid = spec()
    fusion = ConservativeFusion(FusionConfig(world_id="world", floor_plane_id="ground", grid=grid))
    good = observation("good", grid, ((FREE, UNKNOWN, FREE),))
    wrong_plane = observation("wrong", grid, ((FREE, FREE, FREE),), plane="other")
    with pytest.raises(ValueError, match="same metric frame and floor plane"):
        fusion.fuse((good, wrong_plane))
    other = ConservativeFusion(FusionConfig(world_id="second", floor_plane_id="ground", grid=grid))
    with pytest.raises(ValueError, match="prior"):
        other.fuse((good,), fusion.fuse((good,)))
