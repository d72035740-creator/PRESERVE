"""Production Geo3D and ConservativeFusion adapters for ContextualService."""

from __future__ import annotations

import base64
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from preserve.interfaces import ObservationFusion
from preserve.perception import Geo3DPerceptionBackend, Geo3DPerceptionConfig
from preserve.perception.backend import CalibrationRequired
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    SpatialObservation,
    SpatialWorldState,
)
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import SCENE_PREFIX, StaticScene

from .contracts import Attachment
from .providers import Provider, provider_from_env
from .service import ContextualService, Geo3D


class Geo3DAttachmentAdapter(Geo3D):
    """Adapt image Attachments into calibrated Geo3DPerceptionBackend observations."""

    def __init__(
        self,
        *,
        capture_config: Geo3DPerceptionConfig | None = None,
        calibration: CalibrationEvidence | None = None,
    ) -> None:
        self.capture_config = capture_config
        self.calibration = calibration

    def observe(self, photo: Attachment, *, timeout_s: float) -> SpatialObservation | None:
        """Decode image attachment and run Geo3DPerceptionBackend when configured."""
        del timeout_s  # Bounded by caller; Geo3DPerceptionBackend runs single-frame CPU/GPU pass.
        if self.capture_config is None:
            return None
        ext = ".png" if photo.media_type == "image/png" else ".jpg"
        raw = base64.b64decode(photo.data, validate=True)
        with TemporaryDirectory(prefix="preserve-geo3d-att-") as tmp:
            img_path = Path(tmp) / f"capture{ext}"
            img_path.write_bytes(raw)
            bound_ref = photo.source.model_copy(
                update={
                    "evidence_id": f"{photo.source.evidence_id}-local",
                    "source_uri": img_path.as_uri(),
                }
            )
            cfg_ref = EvidenceReference(
                evidence_id=f"{photo.source.evidence_id}-config",
                source_uri=photo.source.source_uri,
                description="Geo3D capture configuration",
            )
            backend = Geo3DPerceptionBackend(self.capture_config, cfg_ref)
            try:
                obs = backend.observe(bound_ref, self.calibration)
            except CalibrationRequired:
                return None
            return obs.model_copy(update={"image": photo.source})


class DynamicObservationFusion(ObservationFusion):
    """Derive FusionConfig from canonical observations/prior and run ConservativeFusion."""

    def fuse(
        self,
        observations: tuple[SpatialObservation, ...],
        prior: SpatialWorldState | None = None,
    ) -> SpatialWorldState:
        if not observations:
            if prior is not None:
                return prior
            raise ValueError("observations must not be empty when prior is None")
        first = observations[0]
        grid = (
            GridSpec.from_grid(prior.occupancy)
            if prior is not None
            else (
                GridSpec.from_grid(first.floor_occupancy)
                if first.floor_occupancy is not None
                else None
            )
        )
        if grid is None:
            raise ValueError(
                "observation lacks floor_occupancy and no prior SpatialWorldState was supplied"
            )
        floor_plane_id: str | None = None
        for obs in observations:
            if obs.calibration is not None:
                floor_plane_id = obs.calibration.floor_plane_id
                break
        if floor_plane_id is None and prior is not None:
            for assumption in prior.assumptions:
                if assumption.startswith("Floor plane: ") and assumption.endswith("."):
                    floor_plane_id = assumption.removeprefix("Floor plane: ").removesuffix(".")
                    break
        if floor_plane_id is None:
            raise ValueError(
                "calibrated observation or prior floor_plane_id is required for fusion"
            )

        scene_version: str | None = None
        for assumption in first.uncertainty.assumptions:
            if assumption.startswith(SCENE_PREFIX):
                scene_version = assumption.removeprefix(SCENE_PREFIX).removesuffix(".")
                break
        if scene_version is None:
            scene_version = "contextual-scene-v1"

        valid_from = min(obs.captured_at for obs in observations)
        valid_until = max(obs.captured_at for obs in observations) + timedelta(seconds=1)
        world_id = prior.world_id if prior is not None else "site-world"
        config = FusionConfig(
            world_id=world_id,
            floor_plane_id=floor_plane_id,
            grid=grid,
            scene=StaticScene(
                scene_version=scene_version,
                valid_from=valid_from,
                valid_until=valid_until,
            ),
        )
        return ConservativeFusion(config).fuse(observations, prior=prior)


def build_contextual_service(
    trace_dir: Path,
    *,
    provider: Provider | None = None,
    capture_config: Geo3DPerceptionConfig | None = None,
    calibration: CalibrationEvidence | None = None,
) -> ContextualService:
    """Compose ContextualService with live provider, Geo3D perception, and ConservativeFusion."""
    resolved_provider = provider if provider is not None else provider_from_env()
    return ContextualService(
        trace_dir,
        provider=resolved_provider,
        geo3d=Geo3DAttachmentAdapter(capture_config=capture_config, calibration=calibration),
        fusion=DynamicObservationFusion(),
    )
