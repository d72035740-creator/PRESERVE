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
from preserve.world_model.scene import StaticScene, scene_assumption

FREE, OCCUPIED, UNKNOWN = OccupancyState
START = datetime(2026, 12, 5, tzinfo=UTC)
SCENE = StaticScene(scene_version="before", valid_from=START, valid_until=START.replace(hour=1))


def spec(x=0, width=3, height=1, resolution=1):
    return GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=x, y_m=0),
        resolution_m=resolution,
        width_cells=width,
        height_cells=height,
    )


def observation(
    name,
    grid,
    cells,
    *,
    plane="ground",
    error=0.02,
    scene="before",
    captured_at=START,
    regions=(),
):
    evidence = EvidenceReference(
        evidence_id=f"image:{name}", source_uri=f"fixture/{name}", description="Synthetic."
    )
    uncertainty = UncertaintyReport(
        evidence=(evidence,),
        empirical_error_m=error,
        sample_count=5,
        assumptions=(scene_assumption(scene),) if scene else (),
        unknown_region_ids=regions,
    )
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
        captured_at=captured_at,
        image=evidence,
        frame_id="site",
        floor_occupancy=grid.grid(cells),
        calibration=calibration,
        uncertainty=uncertainty,
    )


def test_conflicts_stick_across_serialized_revisions_and_replays():
    grid = spec()
    fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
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
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=spec())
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
    fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
    good = observation("good", grid, ((FREE, UNKNOWN, FREE),))
    wrong_plane = observation("wrong", grid, ((FREE, FREE, FREE),), plane="other")
    with pytest.raises(ValueError, match="same metric frame and floor plane"):
        fusion.fuse((good, wrong_plane))
    other = ConservativeFusion(
        FusionConfig(world_id="second", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
    with pytest.raises(ValueError, match="prior"):
        other.fuse((good,), fusion.fuse((good,)))


def test_positive_area_sliver_never_disappears_at_grid_alignment():
    grid = spec(width=1)
    fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
    clear = observation("clear", grid, ((FREE,),))
    sliver = observation("sliver", spec(x=1 - 1e-10, width=1), ((OCCUPIED,),))
    tangent = observation("tangent", spec(x=1, width=1), ((OCCUPIED,),))
    shifted_free = observation("shifted-free", spec(x=1e-10, width=1), ((FREE,),))
    assert fusion.fuse((shifted_free,)).occupancy.cells == ((UNKNOWN,),)
    assert fusion.fuse((clear, tangent)).occupancy.cells == ((FREE,),)
    assert fusion.fuse((clear, sliver)).occupancy.cells == ((UNKNOWN,),)


def test_inferred_footprint_and_input_conflict_block_replayed_free_evidence():
    grid = spec()
    fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
    suspect = observation(
        "suspect",
        grid,
        ((UNKNOWN, UNKNOWN, UNKNOWN),),
        regions=("inferred-footprint:0:0:1", "conflict:0:1:2", "occluded:0:2:3"),
    )
    free = observation("free", grid, ((FREE, FREE, FREE),))
    fused = fusion.fuse((suspect, free))
    assert fused.occupancy.cells == ((UNKNOWN, UNKNOWN, FREE),)
    assert fused.uncertainty.unknown_region_ids == ("conflict:0:0:2",)
    for early, late in ((suspect, free), (free, suspect)):
        prior = SpatialWorldState.model_validate_json(fusion.fuse((early,)).model_dump_json())
        assert fusion.fuse((late,), prior).occupancy == fused.occupancy
    invalid = observation("invalid", grid, ((FREE, FREE, FREE),), regions=("conflict:0:0:1",))
    with pytest.raises(ValueError, match="blocking unknown spans"):
        fusion.fuse((invalid,))


def test_changed_scene_is_separate_and_timestamps_gate_stale_labels():
    grid = spec()
    old_fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
    before = observation("before", grid, ((OCCUPIED, FREE, FREE),))
    transition = SCENE.valid_until
    next_scene = StaticScene(
        scene_version="after", valid_from=transition, valid_until=transition.replace(hour=2)
    )
    new_fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=next_scene, grid=grid)
    )
    after = observation(
        "after", grid, ((FREE, FREE, OCCUPIED),), scene="after", captured_at=transition
    )
    stale_label = observation("stale", grid, ((FREE, FREE, OCCUPIED),), captured_at=transition)
    undeclared = observation("undeclared", grid, ((FREE, FREE, OCCUPIED),), scene=None)
    prior = old_fusion.fuse((before,))
    with pytest.raises(ValueError, match="matching static scene version"):
        old_fusion.fuse((before, after))
    with pytest.raises(ValueError, match="outside the static scene capture window"):
        old_fusion.fuse((stale_label,), prior)
    with pytest.raises(ValueError, match="matching static scene version"):
        old_fusion.fuse((undeclared,))
    with pytest.raises(ValueError, match="prior"):
        new_fusion.fuse((after,), prior)
    next_world = new_fusion.fuse((after,))
    assert next_world.world_id != prior.world_id
    assert next_world.version == 1
    assert next_world.occupancy.cells == ((FREE, FREE, OCCUPIED),)


def test_canonical_planning_query_consumes_serialized_fused_world():
    from preserve.interfaces import MotionQuery

    grid = spec(x=-1, height=2, width=3, resolution=0.5)
    fusion = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    )
    captured = observation("capture", grid, ((FREE, UNKNOWN, OCCUPIED), (FREE, FREE, FREE)))
    world = SpatialWorldState.model_validate_json(fusion.fuse((captured,)).model_dump_json())
    query = MotionQuery.model_validate(
        {
            "world": world,
            "model_id": "conservative-se2",
            "operation": {
                "operation_id": "move",
                "activity_id": "delivery",
                "frame_id": "site",
                "equipment": {
                    "equipment_id": "cart",
                    "footprint": {
                        "exterior": (
                            {"x_m": -0.1, "y_m": -0.1},
                            {"x_m": 0.1, "y_m": -0.1},
                            {"x_m": 0.1, "y_m": 0.1},
                            {"x_m": -0.1, "y_m": 0.1},
                        )
                    },
                },
                "start": {"position": {"x_m": -0.75, "y_m": 0.75}, "yaw_rad": 0.0},
                "goal": {"position": {"x_m": 0.25, "y_m": 0.75}, "yaw_rad": 0.0},
            },
        }
    )
    assert query.world is world
    assert query.world.occupancy.origin.x_m == -1
    assert query.world.occupancy.cells[0] == (FREE, UNKNOWN, OCCUPIED)
    assert MotionQuery.model_validate_json(query.model_dump_json()) == query


def test_reused_scene_label_cannot_reuse_world_identity_across_windows():
    grid = spec(width=1)
    config = FusionConfig(world_id="world", floor_plane_id="ground", scene=SCENE, grid=grid)
    early = ConservativeFusion(config).fuse((observation("early", grid, ((FREE,),)),))
    window = StaticScene(
        scene_version=SCENE.scene_version,
        valid_from=SCENE.valid_until,
        valid_until=SCENE.valid_until.replace(hour=2),
    )
    fuser = ConservativeFusion(
        FusionConfig(world_id="world", floor_plane_id="ground", grid=grid, scene=window)
    )
    later = observation("later", grid, ((OCCUPIED,),), captured_at=window.valid_from)
    with pytest.raises(ValueError, match="prior"):
        fuser.fuse((later,), early)
    assert fuser.fuse((later,)).world_id != early.world_id
