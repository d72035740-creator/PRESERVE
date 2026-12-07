"""MCP boundary for local, content-addressed physical observation files."""

import os
from hashlib import sha256
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from pydantic import AwareDatetime, model_validator

from preserve.perception.depth_advisory import DepthAdvisory, align_advisory
from preserve.perception.depth_onnx import RelativeDepthReport, infer_relative_depth
from preserve.perception.rgbd import (
    DepthDiagnostics,
    RegisteredDepthConfig,
    decode_optical_depth,
    observe_registered_depth,
)
from preserve.schemas import EvidenceReference, SpatialObservation, ToolTelemetry
from preserve.schemas.base import Contract
from preserve.telemetry import ToolTimer

from .store import safe_resolve_within

MAX_DEPTH_BYTES = 140_000_000
MAX_IMAGE_BYTES = 20_000_000


class PhysicalObservationResult(Contract):
    observation: SpatialObservation
    diagnostics: DepthDiagnostics
    model: RelativeDepthReport | None = None
    model_evidence: EvidenceReference | None = None
    advisory_disagreement_fraction: float | None = None
    advisory_compared_pairs: int = 0
    neural_advisory: DepthAdvisory | None = None
    model_failure: str | None = None
    capture_time_basis: str
    telemetry: ToolTelemetry


class PhysicalInput(Contract):
    rgb_path: str
    rgb: EvidenceReference
    depth_path: str
    depth: EvidenceReference
    config: RegisteredDepthConfig
    # A public archival recording can have only a logical replay time.
    sensor_recorded_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def distinct_sources(self) -> Self:
        if (
            len(
                {
                    self.rgb.evidence_id,
                    self.depth.evidence_id,
                    self.config.calibration_source.evidence_id,
                }
            )
            != 3
        ):
            raise ValueError("RGB, depth and calibration must have distinct evidence IDs")
        return self


def _read_local(relative: str, evidence: EvidenceReference, limit: int) -> bytes:
    root = os.getenv("PRESERVE_PHYSICAL_INPUT_ROOT")
    if not root or Path(relative).is_absolute():
        raise ValueError("configure PRESERVE_PHYSICAL_INPUT_ROOT and provide a relative path")
    path = safe_resolve_within(Path(root), relative)
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("physical input file missing or exceeds its byte limit")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != evidence.sha256:
        raise ValueError("physical input content does not match its declared SHA-256")
    return data


def ingest_registered_depth(input_json: str) -> PhysicalObservationResult:
    """Ingest measured optical Z and optionally run pinned RGB-only geometric inference."""
    if len(input_json) > 100_000:
        raise ValueError("registered-depth metadata exceeds its size limit")
    request = PhysicalInput.model_validate_json(input_json)
    if request.sensor_recorded_at is not None and (
        request.sensor_recorded_at != request.config.captured_at
    ):
        raise ValueError("sensor timestamp and observation timestamp differ")
    model = None
    model_evidence = None
    disagreement = None
    compared_pairs = 0
    model_failure = None
    advisory = None
    with ToolTimer("ingest_registered_depth") as timer:
        image_bytes = _read_local(request.rgb_path, request.rgb, MAX_IMAGE_BYTES)
        depth_bytes = _read_local(request.depth_path, request.depth, MAX_DEPTH_BYTES)
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        depth = decode_optical_depth(depth_bytes)
        if image is None or image.shape[:2] != depth.shape:
            raise ValueError("RGB and optical depth must be co-registered on the same pixel grid")
        observation, diagnostics = observe_registered_depth(
            depth, request.config, request.rgb, request.depth
        )
        checkpoint = os.getenv("PRESERVE_DEPTH_ONNX")
        if checkpoint:
            try:
                prediction, model = infer_relative_depth(
                    np.asarray(image, dtype=np.uint8), Path(checkpoint)
                )
                # Compare relative ordering on a fixed, disjoint pixel grid. This diagnostic
                # never changes the measured occupancy or signs a planning witness.
                ph, pw = prediction.shape
                ref = np.asarray(
                    cv2.resize(depth, (pw, ph), interpolation=cv2.INTER_NEAREST), dtype=np.float64
                )
                d1, d2 = ref[::8, :-16:16], ref[::8, 16::16]
                p1, p2 = prediction[::8, :-16:16], prediction[::8, 16::16]
                n = min(d1.shape[1], d2.shape[1])
                d1, d2, p1, p2 = d1[:, :n], d2[:, :n], p1[:, :n], p2[:, :n]
                valid = np.isfinite(d1) & np.isfinite(d2) & (d1 > 0) & (d2 > 0)
                valid &= abs(d1 - d2) > 0.03
                compared_pairs = int(np.count_nonzero(valid))
                if compared_pairs:
                    disagreement = float(np.mean(((d1 < d2) != (p1 > p2))[valid]))
                advisory = align_advisory(
                    prediction, depth, request.config, observation, model.output_sha256
                )
                model_evidence = EvidenceReference(
                    evidence_id=f"depth-hypothesis-{request.config.observation_id[:90]}",
                    source_uri=f"urn:sha256:{model.output_sha256}",
                    sha256=model.output_sha256,
                    description=(
                        f"Relative neural depth derived from RGB SHA-256 {request.rgb.sha256}"
                    ),
                )
            except Exception as exc:
                model_failure = type(exc).__name__
    return PhysicalObservationResult(
        observation=observation,
        diagnostics=diagnostics,
        model=model,
        model_evidence=model_evidence,
        advisory_disagreement_fraction=disagreement,
        advisory_compared_pairs=compared_pairs,
        neural_advisory=advisory,
        model_failure=model_failure,
        capture_time_basis="sensor" if request.sensor_recorded_at else "archival replay order",
        telemetry=timer.telemetry,
    )
