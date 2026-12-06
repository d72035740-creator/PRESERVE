"""Geo3D neural/monocular perception backend with strict evidence gating."""

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from typing import Any, Literal

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np  # type: ignore[import-not-found, unused-ignore]
from pydantic import Field
from shapely.geometry import Polygon

from preserve.active_perception.requests import EvidenceRequest, region_requests
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    SpatialObservation,
    ToolTelemetry,
    UncertaintyReport,
)
from preserve.schemas.base import Contract, Positive, PositiveInt, Text
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.grid import runs
from preserve.world_model.scene import scene_assumption

from .backend import (
    CalibrationRequired,
    CaptureConfig,
    OpenCVBackend,
    _marker_floor_seeds,
    _validate_capture_points,
    read_local_image,
)
from .calibration import XY, CalibrationResult, Image, detect_markers
from .floor import (
    FloorAnnotations,
    FloorResult,
    SegmentationConfig,
    _polygon_mask,
    _undistorted,
    floor_evidence,
    occupancy,
)
from .neural_models import SequentialNeuralRunner, pretrained_checkpoint_cached


class Geo3DCapabilities(Contract):
    """Runtime probe result for optional torch/CUDA and pretrained Geo3D models."""

    torch_available: bool
    torch_version: Text | None = None
    cuda_available: bool = False
    transformers_available: bool = False
    neural_depth_available: bool = False
    neural_segmentation_available: bool = False
    pretrained_depth_model: Text | None = None
    pretrained_segmentation_model: Text | None = None
    active_device: Literal["cpu", "cuda"] = "cpu"
    fallback_mode: Literal["cpu-deterministic", "torch-classical-cues", "pretrained-neural"]
    detail: Text


def geo3d_capabilities(*, prefer_gpu: bool = True) -> Geo3DCapabilities:
    """Detect torch/CUDA and whether actual pretrained neural checkpoints are available."""
    try:
        torch = import_module("torch")
    except ImportError:
        return Geo3DCapabilities(
            torch_available=False,
            torch_version=None,
            cuda_available=False,
            transformers_available=False,
            neural_depth_available=False,
            neural_segmentation_available=False,
            active_device="cpu",
            fallback_mode="cpu-deterministic",
            detail=(
                "torch is not installed; using deterministic CPU classical Lab/edge "
                "floor-obstacle estimator."
            ),
        )

    cuda_available = bool(torch.cuda.is_available())
    active_device: Literal["cpu", "cuda"] = "cuda" if (prefer_gpu and cuda_available) else "cpu"
    version = str(getattr(torch, "__version__", "unknown"))

    try:
        import_module("transformers")
        tf_avail = True
    except ImportError:
        tf_avail = False

    depth_model: str | None = None
    seg_model: str | None = None
    if tf_avail:
        for candidate in (
            "depth-anything/Depth-Anything-V2-Small-hf",
            "depth-anything/DA3-SMALL",
            "depth-anything/DA3-BASE",
            "Ruicheng/moge-2-vitb-normal",
        ):
            if pretrained_checkpoint_cached(candidate):
                depth_model = candidate
                break
        if pretrained_checkpoint_cached("nvidia/segformer-b2-finetuned-ade-512-512"):
            seg_model = "nvidia/segformer-b2-finetuned-ade-512-512"

    neural_depth = depth_model is not None
    neural_seg = seg_model is not None
    if neural_depth or neural_seg:
        mode: Literal["cpu-deterministic", "torch-classical-cues", "pretrained-neural"] = (
            "pretrained-neural"
        )
        detail = (
            f"torch {version} on {active_device}; pretrained models cached: "
            f"depth={depth_model}, seg={seg_model}."
        )
    else:
        mode = "torch-classical-cues"
        detail = (
            f"torch {version} on {active_device}, but no pretrained neural depth/segmentation "
            f"checkpoints are cached locally; using classical Sobel/Lab cues (not trained neural "
            f"inference)."
        )

    return Geo3DCapabilities(
        torch_available=True,
        torch_version=version,
        cuda_available=cuda_available,
        transformers_available=tf_avail,
        neural_depth_available=neural_depth,
        neural_segmentation_available=neural_seg,
        pretrained_depth_model=depth_model,
        pretrained_segmentation_model=seg_model,
        active_device=active_device,
        fallback_mode=mode,
        detail=detail,
    )


class Geo3DPerceptionConfig(CaptureConfig):
    """Capture and Geo3D monocular/neural cue configuration."""

    device: Literal["auto", "cpu", "cuda"] = "auto"
    edge_gradient_threshold: Positive = 28.0
    depth_proxy_threshold: Positive = 0.22
    min_hypothesis_area_m2: Positive = Field(default=0.04)
    max_hypotheses: PositiveInt = 16
    emit_neural_hypotheses: bool = True


@dataclass(frozen=True)
class Geo3DObservationResult:
    """Full Geo3D analysis bundle including telemetry and unreviewed hypotheses."""

    observation: SpatialObservation
    calibration: CalibrationResult
    floor: FloorResult
    image: Image
    evidence_requests: tuple[EvidenceRequest, ...]
    capabilities: Geo3DCapabilities
    device: Literal["cpu", "cuda"]
    telemetry: ToolTelemetry
    inferred_footprints: tuple[Polygon2D, ...]


def _in_front_mask(
    shape: tuple[int, int],
    valid: Image,
    occluders: Image,
    calibrated: CalibrationResult,
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    height, width = shape
    forward = np.asarray(calibrated.calibration.pixel_to_floor_homography, dtype=np.float64)
    side = float(forward[2] @ (*calibrated.reference_pixel, 1.0))
    sign = 1.0 if side >= 0.0 else -1.0
    u_coords, v_coords = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    w = forward[2, 0] * u_coords + forward[2, 1] * v_coords + forward[2, 2]
    return np.asarray((valid == 255) & (occluders == 0) & ((w * sign) > 1e-9), dtype=np.bool_)


def _reference_lab_samples(
    lab: np.ndarray[Any, np.dtype[np.float32]],
    in_front: np.ndarray[Any, np.dtype[np.bool_]],
    seeds: tuple[XY, ...],
    calibrated: CalibrationResult,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    height, width = lab.shape[:2]
    if seeds:
        points = np.asarray(seeds, dtype=np.float64)
        if calibrated.intrinsics is not None:
            points = calibrated.intrinsics.undistort(points)
        coords = np.rint(points).astype(np.int32)
        valid_pts = [
            (int(u), int(v))
            for u, v in coords
            if 0 <= u < width and 0 <= v < height and in_front[v, u]
        ]
        if valid_pts:
            return np.asarray([lab[v, u] for u, v in valid_pts], dtype=np.float32)

    lower_half = in_front.copy()
    lower_half[: height // 2, :] = False
    candidates = lab[lower_half] if np.any(lower_half) else lab[in_front]
    if len(candidates) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    median_lab = np.median(candidates, axis=0).astype(np.float32)
    return np.asarray(median_lab.reshape(1, 3), dtype=np.float32)


def _cpu_cue_masks(
    corrected: Image,
    valid: Image,
    occluders: Image,
    calibrated: CalibrationResult,
    seeds: tuple[XY, ...],
    config: Geo3DPerceptionConfig,
) -> tuple[Image, Image]:
    """Deterministic CPU monocular depth-proxy + Lab/edge floor-obstacle cue estimator."""
    shape = (corrected.shape[0], corrected.shape[1])
    in_front = _in_front_mask(shape, valid, occluders, calibrated)
    if not np.any(in_front):
        empty = np.zeros(shape, dtype=np.uint8)
        return empty, empty

    lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy) / 4.0

    samples = _reference_lab_samples(lab, in_front, seeds, calibrated)
    if len(samples) == 0:
        empty = np.zeros(shape, dtype=np.uint8)
        return empty, empty

    lab_dist = np.min(
        np.stack([np.linalg.norm(lab - sample, axis=-1) for sample in samples], axis=0),
        axis=0,
    )
    floor_mask = (
        in_front & (lab_dist <= config.lab_threshold) & (grad <= config.edge_gradient_threshold)
    )
    obstacle_mask = in_front & (
        (lab_dist > config.lab_threshold) | (grad > config.edge_gradient_threshold)
    )

    kernel = np.ones((3, 3), dtype=np.uint8)
    obstacle_u8 = cv2.morphologyEx((obstacle_mask.astype(np.uint8) * 255), cv2.MORPH_OPEN, kernel)
    floor_u8 = floor_mask.astype(np.uint8) * 255
    return np.asarray(obstacle_u8, dtype=np.uint8), np.asarray(floor_u8, dtype=np.uint8)


def _torch_cue_masks(
    corrected: Image,
    valid: Image,
    occluders: Image,
    calibrated: CalibrationResult,
    seeds: tuple[XY, ...],
    config: Geo3DPerceptionConfig,
    device: Literal["cpu", "cuda"],
) -> tuple[Image, Image]:
    """Lightweight torch tensor plane/edge cue estimator (no external weight downloads)."""
    torch = import_module("torch")
    f = import_module("torch.nn.functional")

    shape = (corrected.shape[0], corrected.shape[1])
    in_front = _in_front_mask(shape, valid, occluders, calibrated)
    if not np.any(in_front):
        empty = np.zeros(shape, dtype=np.uint8)
        return empty, empty

    lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY).astype(np.float32)
    samples = _reference_lab_samples(lab, in_front, seeds, calibrated)
    if len(samples) == 0:
        empty = np.zeros(shape, dtype=np.uint8)
        return empty, empty

    with torch.no_grad():
        gray_t = torch.from_numpy(gray).to(device=device).unsqueeze(0).unsqueeze(0)
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).view(1, 1, 3, 3)
        gx_t = f.conv2d(gray_t, kx, padding=1)
        gy_t = f.conv2d(gray_t, ky, padding=1)
        grad_t = torch.hypot(gx_t, gy_t).squeeze(0).squeeze(0) / 4.0

        lab_t = torch.from_numpy(lab).to(device=device)
        samples_t = torch.from_numpy(samples).to(device=device)
        diff = lab_t.unsqueeze(0) - samples_t.view(-1, 1, 1, 3)
        lab_dist_t = torch.min(torch.linalg.norm(diff, dim=-1), dim=0).values

        in_front_t = torch.from_numpy(in_front).to(device=device)
        floor_t = (
            in_front_t
            & (lab_dist_t <= config.lab_threshold)
            & (grad_t <= config.edge_gradient_threshold)
        )
        obs_t = in_front_t & (
            (lab_dist_t > config.lab_threshold) | (grad_t > config.edge_gradient_threshold)
        )

        obstacle_np = obs_t.detach().cpu().numpy().astype(np.uint8) * 255
        floor_np = floor_t.detach().cpu().numpy().astype(np.uint8) * 255

    kernel = np.ones((3, 3), dtype=np.uint8)
    obstacle_u8 = cv2.morphologyEx(obstacle_np, cv2.MORPH_OPEN, kernel)
    return np.asarray(obstacle_u8, dtype=np.uint8), np.asarray(floor_np, dtype=np.uint8)


def _extract_inferred_footprints(
    obstacle_mask: Image,
    calibrated: CalibrationResult,
    config: Geo3DPerceptionConfig,
) -> tuple[Polygon2D, ...]:
    """Project obstacle cue contours to unreviewed Polygon2D hypotheses on the floor plane."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(obstacle_mask, connectivity=8)
    candidates: list[tuple[float, Polygon2D]] = []
    height, width = obstacle_mask.shape[:2]

    for comp_id in range(1, num_labels):
        x, y, bw, bh, area_px = (int(v) for v in stats[comp_id])
        if area_px < 9:
            continue
        # Skip image-spanning background border frames so they do not swallow the floor.
        if bw >= int(0.9 * width) and bh >= int(0.9 * height):
            continue
        comp_mask = (labels == comp_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if len(contour) < 3 or cv2.contourArea(contour) < 9.0:
                continue
            approx = cv2.approxPolyDP(contour, 2.0, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            pixels = tuple(
                (float(np.clip(u, 0, width - 1)), float(np.clip(v, 0, height - 1)))
                for u, v in approx
            )
            try:
                metric = calibrated.floor_points(pixels)
            except ValueError:
                continue
            pts = [(float(px), float(py)) for px, py in metric]
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if (
                poly.is_empty
                or poly.geom_type != "Polygon"
                or poly.area < config.min_hypothesis_area_m2
            ):
                continue
            ring = list(poly.exterior.coords)[:-1]
            if len(ring) < 3:
                continue
            candidates.append(
                (
                    float(poly.area),
                    Polygon2D(
                        exterior=tuple(MetricPoint(x_m=float(px), y_m=float(py)) for px, py in ring)
                    ),
                )
            )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return tuple(poly for _, poly in candidates[: config.max_hypotheses])


class Geo3DPerceptionBackend:
    """Monocular/neural Geo3D perception backend implementing PerceptionBackend."""

    def __init__(
        self,
        config: Geo3DPerceptionConfig | CaptureConfig,
        config_source: EvidenceReference,
    ) -> None:
        if isinstance(config, Geo3DPerceptionConfig):
            self.config = config
        else:
            self.config = Geo3DPerceptionConfig.model_validate(config.model_dump())
        self.config_source = config_source
        self._last_telemetry: ToolTelemetry | None = None

    @property
    def capabilities(self) -> Geo3DCapabilities:
        return geo3d_capabilities(prefer_gpu=self.config.device != "cpu")

    @property
    def last_telemetry(self) -> ToolTelemetry | None:
        return self._last_telemetry

    def observe(
        self, source: EvidenceReference, calibration: CalibrationEvidence | None = None
    ) -> SpatialObservation:
        return self.analyze(source, calibration).observation

    def analyze(
        self, source: EvidenceReference, calibration: CalibrationEvidence | None = None
    ) -> Geo3DObservationResult:
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()

        caps = self.capabilities
        if self.config.device == "cuda" and not caps.cuda_available:
            raise RuntimeError(
                "Geo3DPerceptionConfig requested device='cuda', but CUDA is not available"
            )
        active_device: Literal["cpu", "cuda"] = (
            "cpu" if self.config.device == "cpu" else caps.active_device
        )

        image, digest = read_local_image(source)
        source = EvidenceReference(
            evidence_id=source.evidence_id,
            source_uri=source.source_uri,
            sha256=digest,
            description=(
                f"Synthetic capture: {source.description}"
                if self.config.synthetic
                else source.description
            ),
        )
        config = self.config
        marker_ids = {marker.marker_id for marker in config.markers}
        if len(marker_ids) != len(config.markers):
            raise ValueError("marker layout IDs must be unique")
        detected = detect_markers(image, config.dictionary) if marker_ids else {}
        matched = {marker: points for marker, points in detected.items() if marker in marker_ids}
        if config.review is not None and config.review.image_sha256 != digest:
            raise ValueError("capture review does not match the image SHA-256")

        base_config = CaptureConfig.model_validate(
            {field: getattr(config, field) for field in CaptureConfig.model_fields}
        )
        opencv_helper = OpenCVBackend(base_config, self.config_source)
        try:
            calibrated = opencv_helper._calibration(image, source, calibration, matched)
        except (ValueError, cv2.error) as error:
            raise CalibrationRequired(
                str(error),
                EvidenceRequest(
                    frame_id=config.grid.frame_id,
                    subject_id=source.evidence_id,
                    reason="metric-calibration-unavailable",
                    action="calibrate",
                ),
            ) from error

        reviewed = config.review is not None or config.assistance_mode == "ground-truth-assisted"
        footprints = list(config.reviewed_footprints)
        for vertices in config.reviewed_footprint_pixels:
            _validate_capture_points(image, vertices)
            metric = calibrated.floor_points(vertices)
            footprints.append(
                Polygon2D(
                    exterior=tuple(MetricPoint(x_m=float(x), y_m=float(y)) for x, y in metric)
                )
            )
        seeds = (
            _marker_floor_seeds(image, matched)
            if config.assistance_mode == "automatic"
            else config.floor_seeds
        )

        shape = (image.shape[0], image.shape[1])
        corrected = _undistorted(image, calibrated)
        valid = _undistorted(np.full(shape, 255, dtype=np.uint8), calibrated)
        occluders = _polygon_mask(shape, config.occluder_polygons, calibrated)

        used_pretrained_model: str | None = None
        if caps.neural_depth_available and caps.pretrained_depth_model == (
            "depth-anything/Depth-Anything-V2-Small-hf"
        ):
            try:
                rgb = cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
                runner = SequentialNeuralRunner(prefer_gpu=(active_device == "cuda"))
                depth_out = runner.run_depth_anything_v2_hf(
                    (np.asarray(rgb, dtype=np.uint8),), local_files_only=True
                )
                rel = depth_out.depth_m[0]
                rel_norm = (rel - float(np.min(rel))) / max(float(np.max(rel) - np.min(rel)), 1e-6)
                in_front = _in_front_mask(shape, valid, occluders, calibrated)
                obstacle_mask = (in_front & (rel_norm > 0.65)).astype(np.uint8) * 255
                used_pretrained_model = depth_out.telemetry.model_id
            except Exception:
                used_pretrained_model = None

        if used_pretrained_model is None:
            if caps.torch_available:
                obstacle_mask, _ = _torch_cue_masks(
                    corrected, valid, occluders, calibrated, seeds, config, active_device
                )
            else:
                obstacle_mask, _ = _cpu_cue_masks(
                    corrected, valid, occluders, calibrated, seeds, config
                )

        estimated_hypotheses = (
            _extract_inferred_footprints(obstacle_mask, calibrated, config)
            if config.emit_neural_hypotheses
            else ()
        )
        all_inferred = tuple(config.inferred_footprints) + estimated_hypotheses

        floor = floor_evidence(
            image,
            calibrated,
            config.grid,
            FloorAnnotations(
                config.floor_polygons,
                config.contact_segments,
                config.occluder_polygons,
                all_inferred,
                tuple(footprints),
                reviewed,
            ),
            SegmentationConfig(
                seeds,
                config.lab_threshold,
                config.min_floor_fraction,
                config.max_floor_fraction,
            ),
        )
        cells = tuple(tuple(occupancy(label) for label in row) for row in floor.labels)
        reasons = tuple(
            tuple(
                label.value if state is OccupancyState.UNKNOWN else ""
                for label, state in zip(row, cell_row, strict=True)
            )
            for row, cell_row in zip(floor.labels, cells, strict=True)
        )
        identity = sha256(
            (
                GATE_ASSUMPTION
                + digest
                + config.model_dump_json()
                + self.config_source.model_dump_json()
                + calibrated.calibration.model_dump_json()
                + caps.fallback_mode
                + active_device
            ).encode()
        ).hexdigest()
        evidence = tuple(
            dict.fromkeys((source, self.config_source, *calibrated.calibration.evidence))
        )
        report = calibrated.calibration.uncertainty
        regions = tuple(run.region_id for run in runs(reasons))
        review_label = (
            f"Capture reviewed by {config.review.reviewer_id}."
            if config.review
            else "Synthetic ground-truth annotations."
            if reviewed
            else "Capture geometry is unreviewed."
        )
        observation = SpatialObservation(
            observation_id=f"obs:geo3d:{identity}"[:128],
            captured_at=config.captured_at,
            frame_id=config.grid.frame_id,
            image=source,
            calibration=calibrated.calibration,
            floor_occupancy=config.grid.grid(cells),
            uncertainty=UncertaintyReport(
                empirical_error_m=report.empirical_error_m,
                sample_count=report.sample_count,
                evidence=evidence,
                unknown_region_ids=regions,
                assumptions=(
                    scene_assumption(config.scene_version),
                    f"Perception assistance mode: {config.assistance_mode}.",
                    *report.assumptions,
                    GATE_ASSUMPTION,
                    review_label,
                    f"Geo3D backend mode: {caps.fallback_mode} on device={active_device}.",
                    "Neural/monocular obstacle hypotheses are unreviewed proposals "
                    "and never promote to FREE or OCCUPIED.",
                    "FREE requires complete reviewed floor coverage under the calibrated model.",
                    "Opaque foreground annotations explain occlusion under the pinhole model.",
                    f"Automatic segmentation accepted: {floor.automated_accepted}.",
                ),
            ),
        )
        elapsed_s = max(0.0, time.perf_counter() - t0)
        telemetry = ToolTelemetry(
            tool_name="geo3d_perception",
            elapsed_s=elapsed_s,
            started_at=started_at,
            model_id=used_pretrained_model or f"geo3d-{caps.fallback_mode}-{active_device}",
        )
        self._last_telemetry = telemetry
        return Geo3DObservationResult(
            observation=observation,
            calibration=calibrated,
            floor=floor,
            image=image,
            evidence_requests=region_requests(config.grid, observation.observation_id, regions),
            capabilities=caps,
            device=active_device,
            telemetry=telemetry,
            inferred_footprints=estimated_hypotheses,
        )
