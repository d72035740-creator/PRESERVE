"""Synthetic construction-interior scene generation and loading for PRESERVE."""

from .spec import (
    SCENARIO_FAMILY_ID,
    BoxObjectSpec,
    CameraExtrinsics,
    CameraIntrinsicsSpec,
    CameraSpec,
    SceneManifest,
    SceneStateId,
    SceneStateSpec,
    build_scenario_family,
    get_scene_spec,
)

__all__ = [
    "BoxObjectSpec",
    "CameraExtrinsics",
    "CameraIntrinsicsSpec",
    "CameraSpec",
    "SCENARIO_FAMILY_ID",
    "SceneManifest",
    "SceneStateId",
    "SceneStateSpec",
    "build_scenario_family",
    "get_scene_spec",
]
