"""Tests for PRESERVE synthetic construction-interior scenes and loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from preserve.synthetic.generate import generate_scenes
from preserve.synthetic.loader import discover_scenes, load_manifest, summarize_scenes
from preserve.synthetic.spec import SCENARIO_FAMILY_ID, SceneStateId, build_scenario_family


def test_scenario_family_states_and_collective_blocking() -> None:
    specs = build_scenario_family()
    assert len(specs) == 6
    by_state = {spec.state_id: spec for spec in specs}
    assert set(by_state) == set(SceneStateId)

    assert by_state[SceneStateId.BASELINE_ACCESSIBLE].expected_accessible is True
    assert by_state[SceneStateId.WALL_A_ONLY].expected_accessible is True
    assert by_state[SceneStateId.WALL_B_ONLY].expected_accessible is True
    assert by_state[SceneStateId.WALL_A_AND_B_BLOCKED].expected_accessible is False
    assert by_state[SceneStateId.WALL_A_AND_B_BLOCKED].collective_blocking is True
    assert by_state[SceneStateId.OCCLUDED_VIEW_UNKNOWN].expected_accessible is None
    assert by_state[SceneStateId.OCCLUDED_VIEW_UNKNOWN].uncertainty_status == "occluded_unknown"
    assert by_state[SceneStateId.RESOLVED_ADDITIONAL_VIEW].expected_accessible is False
    assert by_state[SceneStateId.RESOLVED_ADDITIONAL_VIEW].uncertainty_status == "resolved"

    for spec in specs:
        assert spec.scenario_family_id == SCENARIO_FAMILY_ID
        ids = {obj.object_id for obj in spec.objects}
        assert {"floor_slab", "central_divider", "switchgear_cabinet", "delivery_target"} <= ids


def test_generate_and_load_scenes_in_tmp_path(tmp_path: Path) -> None:
    manifests = generate_scenes(tmp_path, backend="software")
    assert len(manifests) == 6
    assert (tmp_path / "index.json").is_file()

    scenes = discover_scenes(tmp_path)
    assert len(scenes) == 6
    by_state = {s.manifest.scene_state.state_id: s for s in scenes}

    for scene in scenes:
        assert scene.rgb_path.is_file()
        assert scene.depth_path.is_file()
        assert scene.segmentation_path.is_file()
        assert scene.topdown_path.is_file()
        assert scene.manifest_path.is_file()
        loaded = load_manifest(scene.manifest_path)
        assert loaded == scene.manifest

        with Image.open(scene.rgb_path) as rgb_img:
            assert rgb_img.size == (1280, 720)
        with Image.open(scene.depth_path) as depth_img:
            assert depth_img.size == (1280, 720)
            depth_arr = np.asarray(depth_img)
            assert depth_arr.dtype == np.uint16
            assert int(depth_arr.max()) > 0
        with Image.open(scene.segmentation_path) as seg_img:
            assert seg_img.size == (1280, 720)

    # Verify physical occlusion in 3D: wall_b (semantic_id=7) is occluded in occluded_view_unknown
    # and directly visible in resolved_additional_view.
    occ_seg = np.asarray(Image.open(by_state[SceneStateId.OCCLUDED_VIEW_UNKNOWN].segmentation_path))
    res_seg = np.asarray(
        Image.open(by_state[SceneStateId.RESOLVED_ADDITIONAL_VIEW].segmentation_path)
    )
    assert int(np.sum(occ_seg == 7)) == 0
    assert int(np.sum(res_seg == 7)) > 1000

    summary = summarize_scenes(tmp_path)
    assert len(summary) == 6


def test_committed_synthetic_scenes_present() -> None:
    repo_scenes = Path(__file__).resolve().parents[1] / "assets" / "synthetic_scenes"
    scenes = discover_scenes(repo_scenes)
    assert len(scenes) == 6
    for scene in scenes:
        assert scene.manifest.render_backend == "blender"
        with Image.open(scene.rgb_path) as rgb_img:
            assert rgb_img.size == (1280, 720)
        assert (scene.scene_dir / "overview.png").is_file()
        assert (scene.scene_dir / "smartphone_view.png").is_file()
        assert (scene.scene_dir / "scene.blend").is_file()

    for asset_name in (
        "comparison_4panel.png",
        "comparison_occlusion_2panel.png",
        "contact_sheet_6states.png",
    ):
        assert (repo_scenes / asset_name).is_file()


def test_explicit_blender_backend_without_binary_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="Blender binary not found"):
        generate_scenes(tmp_path, backend="blender")
