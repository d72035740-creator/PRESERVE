"""Observation and record boundary regressions for the imported testbed."""

import json
from datetime import UTC, datetime
from pathlib import Path
from shutil import copytree

import pytest

from preserve.industrial.observations import read_metadata, stage_capture
from preserve.industrial.project import project
from preserve.project.context import resolve_context

ROOT = Path(__file__).resolve().parents[2] / "industrial_testbed"
SCENE, CAMERA = "scene_01_baseline", "cam_01_delivery_entrance"


def test_corrected_sensor_staging_uses_float_depth_and_excludes_reference(tmp_path):
    native = tmp_path / "observations"
    copytree(ROOT / "observations" / SCENE / CAMERA, native / SCENE / CAMERA)
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "reference_scene.json").write_text("invalid evaluator payload")
    staged = stage_capture(native, SCENE, CAMERA, tmp_path / "allowed")
    assert staged.saturated_pixels == 0
    assert len(staged.request.config.checks) >= 4
    assert len(list((tmp_path / "allowed").iterdir())) == 2
    assert staged.request.config.scene_version == SCENE
    assert staged.request.depth.description and "Source SHA-256" in staged.request.depth.description


def test_wrong_hash_and_metadata_alias_rejected(tmp_path):
    native = tmp_path / "observations"
    folder = native / SCENE / CAMERA
    copytree(ROOT / "observations" / SCENE / CAMERA, folder)
    meta = folder / "observation_metadata.json"
    original = json.loads(meta.read_bytes())
    altered = json.loads(meta.read_bytes())
    altered["files"]["rgb_png"]["path"] = "../../reference/rgb.png"
    meta.write_text(json.dumps(altered))
    with pytest.raises(ValueError):
        read_metadata(native, SCENE, CAMERA)
    meta.write_text(json.dumps(original))
    (folder / "rgb.png").write_bytes(b"not the hashed image")
    with pytest.raises(ValueError, match="digest mismatch"):
        stage_capture(native, SCENE, CAMERA, tmp_path / "allowed")


def test_wrong_camera_coordinates_fail_calibration(tmp_path):
    native = tmp_path / "observations"
    folder = native / SCENE / CAMERA
    copytree(ROOT / "observations" / SCENE / CAMERA, folder)
    meta = folder / "observation_metadata.json"
    altered = json.loads(meta.read_bytes())
    altered["camera_to_world"][0][3] += 1
    meta.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="camera transform"):
        read_metadata(native, SCENE, CAMERA)


def test_project_footprint_and_milestone_are_bound(tmp_path):
    records = tmp_path / "records"
    copytree(ROOT / "project_context", records)
    window = datetime(2026, 12, 1, tzinfo=UTC)
    ctx = project(records, window)
    resolved = resolve_context(ctx)
    assert resolved.status == "ready"
    (operation,) = resolved.operations
    assert operation.equipment.height_m == 2.2
    assert operation.equipment.footprint.exterior[0].x_m == -1.2
    assert operation.equipment.footprint.exterior[0].y_m == -0.6
    assert ctx.schedule.activities[-1].start_s == 345600
    path = records / "project_context.json"
    altered = json.loads(path.read_bytes())
    altered["equipment_spec"]["dimensions_m"]["width_m"] = 1.4
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="contradicts"):
        project(records, window)
