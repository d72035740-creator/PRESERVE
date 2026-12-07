"""Convert metadata alone into the shared MCP acquisition option."""

import json

import numpy as np

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.interfaces import CameraViewCandidate
from preserve.schemas import MetricPoint

from .observations import SensorMetadata


def offer(meta: SensorMetadata) -> AcquisitionOption:
    pose = np.asarray(meta.camera_to_world)
    projection = np.asarray(meta.intrinsics_matrix_K) @ np.asarray(meta.world_to_camera)[:3]
    return AcquisitionOption.model_validate_json(
        json.dumps(
            {
                "candidate": CameraViewCandidate(
                    candidate_id=meta.camera_id,
                    frame_id="site",
                    floor_position=MetricPoint(x_m=pose[0, 3], y_m=pose[1, 3]),
                    camera_height_m=pose[2, 3],
                    target_on_floor=MetricPoint(
                        x_m=pose[0, 3] + pose[0, 2], y_m=pose[1, 3] + pose[1, 2]
                    ).model_dump(mode="json"),
                    visibility_score=0,
                    rationale="Declared calibrated synthetic camera. Unopened candidate capture.",
                ),
                "usable_probability": 1,
                "acquisition_cost": 1,
                "calibration": {
                    "projection": projection.tolist(),
                    "width_px": meta.resolution_px.width,
                    "height_px": meta.resolution_px.height,
                },
            }
        )
    )
