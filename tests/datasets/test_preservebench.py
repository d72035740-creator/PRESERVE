# Dataset extras are installed separately from the foundation dev environment.
# ruff: noqa: E402

import json
import tarfile
from io import BytesIO

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from preserve.schemas import EquipmentOperation, Schedule, SpatialObservation, SpatialWorldState
from scripts.data.acquire import acquire
from scripts.data.build import build
from scripts.data.fixture import FIXTURE, generate
from scripts.data.geometry import occupancy
from scripts.data.preservebench import candidates
from scripts.data.tum import extract, indexed


def test_fixture_end_to_end(tmp_path):
    source, review, digest = generate(tmp_path / "fixture")
    archive = tmp_path / "cache" / "fixture.tgz"
    acquire(source.as_uri(), digest, 100_000, archive)
    acquire(source.as_uri(), digest, 100_000, archive)
    output = tmp_path / "evaluation"
    build(FIXTURE, archive, review, digest, output)

    rgb_root = output / "rgb_input"
    rgb_paths = sorted(str(path.relative_to(rgb_root)) for path in rgb_root.rglob("*"))
    assert rgb_paths == ["observations.json", "rgb", "rgb/1.000000.png", "rgb/2.000000.png"]
    for entry in json.loads((rgb_root / "observations.json").read_text()):
        assert "calibration" not in entry and "floor_occupancy" not in entry
        SpatialObservation.model_validate_json(json.dumps(entry))

    reference = output / "evaluator"
    world = SpatialWorldState.model_validate_json((reference / "world.json").read_text())
    assert {state.value for row in world.occupancy.cells for state in row} == {
        "FREE",
        "OCCUPIED",
        "UNKNOWN",
    }
    points = np.load(reference / "surface_points_m.npy", allow_pickle=False)
    assert np.max(points[:, 2]) == pytest.approx(0.5)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["floor_holdout_vertical_rmse_m"] == pytest.approx(0)
    assert manifest["archive_sha256"] == digest
    scenario = json.loads((output / "project" / "scenario.json").read_text())
    assert scenario["status"] == "generated"
    schedule = Schedule.model_validate_json(json.dumps(scenario["schedule"]))
    operation = EquipmentOperation.model_validate_json(json.dumps(scenario["operation"]))
    assert schedule.activities[1].activity.activity_id == operation.activity_id
    with pytest.raises(FileExistsError):
        build(FIXTURE, archive, review, digest, output)


def test_review_fails_closed(tmp_path):
    archive, review_path, digest = generate(tmp_path / "fixture")
    review = json.loads(review_path.read_text())
    review["frames"][0]["decision"] = "person_present"
    review_path.write_text(json.dumps(review))
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="people-free viewpoints"):
        build(FIXTURE, archive, review_path, digest, output)
    assert not output.exists()
    review["frames"][0]["decision"] = "people_free"
    review["frames"][0]["rgb_sha256"] = "0" * 64
    review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="review image SHA-256"):
        build(FIXTURE, archive, review_path, digest, output)
    assert not output.exists()


def test_candidates_are_unreviewed(tmp_path):
    archive, _, digest = generate(tmp_path / "fixture")
    output = tmp_path / "candidates"
    candidates(FIXTURE, archive, digest, output, 2)
    review = json.loads((output / "review.json").read_text())
    assert {row["decision"] for row in review["frames"]} == {"unreviewed"}
    assert len(list((output / "rgb").glob("*.png"))) == 2


def test_failed_acquisition_has_no_partial_destination(tmp_path):
    source, _, digest = generate(tmp_path / "fixture")
    target = tmp_path / "cache" / "archive.tgz"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        acquire(source.as_uri(), "0" * 64, 100_000, target)
    with pytest.raises(ValueError, match="byte budget"):
        acquire(source.as_uri(), digest, 1, target)
    assert not list(target.parent.iterdir())


def test_archive_link_is_rejected(tmp_path):
    path = tmp_path / "invalid.tgz"
    with tarfile.open(path, "w:gz") as archive:
        link = tarfile.TarInfo("scene/rgb.txt")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside"
        archive.addfile(link, BytesIO())
    with pytest.raises(ValueError, match="invalid or duplicate"):
        extract(path, "scene", {"rgb.txt"})


def test_occupancy_never_clears_occlusion():
    grid = occupancy(np.array([[0, 0, 0], [0, 0, 0.5], [0.21, 0, 0]]), "site")
    assert tuple(cell.value for cell in grid.cells[0]) == ("OCCUPIED", "UNKNOWN", "FREE")


def test_duplicate_timestamps_rejected():
    with pytest.raises(ValueError, match="duplicate timestamp"):
        indexed(b"1 a\n1.000 b\n", 2)


def test_scan_floor_fit_uses_semantic_samples():
    from scripts.data.rohbau import SAMPLE_STRIDE, scan_geometry

    ground = np.array([[i / 4, j / 4, -1.5] for i in range(-3, 4) for j in range(-3, 4)])
    obstacle = np.array([[0.3, 0.6, -0.9]])
    noise = np.array([[0.5, 0.56, -0.6]])
    coords = np.repeat(np.vstack([ground, obstacle, noise]), SAMPLE_STRIDE, axis=0)
    classes = np.repeat([4] * len(ground) + [5, 0], SAMPLE_STRIDE)
    site, labels, transform, residual, checks = scan_geometry(coords, classes, 4)
    assert residual == pytest.approx(0)
    assert checks == len(ground)
    assert transform[2, 3] == pytest.approx(1.5)
    assert np.all(site[labels == 4, 2] == pytest.approx(0))
    grid = occupancy(site, "scan", floor_mask=labels == 4, unlabeled_mask=labels == 0)
    assert sum(cell.value == "OCCUPIED" for row in grid.cells for cell in row) == 1
    with pytest.raises(ValueError, match="point-aligned"):
        scan_geometry(coords, classes[:-1], 4)


def test_unlabeled_scan_return_downgrades_free_to_unknown():
    points = np.array([[0.05, 0.05, 0], [0.05, 0.05, 0.5], [0.2, 0.2, 0]])
    floor = np.array([True, False, True])
    unlabeled = np.array([False, True, False])
    grid = occupancy(points, "scan", floor_mask=floor, unlabeled_mask=unlabeled)
    assert grid.cells[0][0].value == "UNKNOWN"
    assert grid.cells[2][2].value == "FREE"
