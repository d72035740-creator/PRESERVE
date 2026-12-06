"""Sequential GPU/CPU neural model runners and deterministic prediction cache."""

import gc
import json
import time
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from preserve.schemas.base import Contract, Nonnegative, Text

PINNED_MODEL_REVISIONS: dict[str, str] = {
    "depth-anything/Depth-Anything-V2-Small-hf": "main",
    "depth-anything/DA3-BASE": "main",
    "depth-anything/DA3-SMALL": "main",
    "Ruicheng/moge-2-vitb-normal": "main",
    "nvidia/segformer-b2-finetuned-ade-512-512": "main",
}


def pretrained_checkpoint_cached(model_id: str, revision: str = "main") -> bool:
    """Return True only if pretrained weights for model_id exist in the local HF cache."""
    try:
        hf_hub = import_module("huggingface_hub")
        for filename in ("model.safetensors", "pytorch_model.bin"):
            hit = hf_hub.try_to_load_from_cache(
                repo_id=model_id, filename=filename, revision=revision
            )
            if isinstance(hit, str) and Path(hit).is_file():
                return True
    except Exception:
        return False
    return False


ADE20K_FLOOR_CLASS_IDS: tuple[int, ...] = (3, 6, 11, 13, 28)


class ModelRunTelemetry(Contract):
    """Measured latency, device, revision, and memory telemetry for a neural model pass."""

    model_id: Text
    checkpoint_revision: Text
    device: Literal["cpu", "cuda"]
    dtype: Text
    cache_hit: bool
    latency_s: Nonnegative
    peak_allocated_mb: Nonnegative = 0.0
    peak_reserved_mb: Nonnegative = 0.0
    peak_rss_mb: Nonnegative = 0.0
    input_count: int = Field(ge=1)


@dataclass(frozen=True)
class NeuralDepthOutput:
    """Standardized depth/point/extrinsic prediction from DA3 or MoGe-2."""

    depth_m: NDArray[np.float64]  # (N, H, W) optical-axis Z
    confidence: NDArray[np.float64]  # (N, H, W) in [0, 1]
    points_cam: NDArray[np.float64] | None  # (N, H, W, 3) when provided (MoGe-2)
    normals_cam: NDArray[np.float64] | None  # (N, H, W, 3) when provided (MoGe-2)
    extrinsics_w2c: NDArray[np.float64] | None  # (N, 3, 4) when provided (DA3)
    intrinsics: NDArray[np.float64] | None  # (N, 3, 3) when provided (DA3)
    telemetry: ModelRunTelemetry
    depth_is_relative: bool = False  # True for relative monocular inverse-depth (DA-V2)


@dataclass(frozen=True)
class SemanticFloorOutput:
    """Standardized floor probability and class-ID map from SegFormer-B2."""

    floor_prob: NDArray[np.float64]  # (N, H, W) in [0, 1]
    class_ids: NDArray[np.int32]  # (N, H, W) ADE20K class ids
    telemetry: ModelRunTelemetry


def _peak_rss_mb() -> float:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return float(usage.ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def _clear_torch_memory(device: str) -> None:
    gc.collect()
    if device == "cuda":
        try:
            torch = import_module("torch")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def compute_cache_key(
    images_rgb: tuple[NDArray[np.uint8], ...],
    model_id: str,
    revision: str,
    config: dict[str, Any],
) -> str:
    """Deterministic SHA-256 cache key over ordered images, model revision, and config."""
    hasher = sha256()
    hasher.update(model_id.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(revision.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for img in images_rgb:
        hasher.update(str(img.shape).encode("ascii"))
        hasher.update(img.tobytes())
    return hasher.hexdigest()


class SequentialNeuralRunner:
    """Resource-aware sequential GPU/CPU runner for DA3, MoGe-2, and SegFormer-B2."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        prefer_gpu: bool = True,
        max_edge_px: int = 640,
    ) -> None:
        self.cache_dir = cache_dir
        self.prefer_gpu = prefer_gpu
        self.max_edge_px = max_edge_px
        self._memory_cache: dict[str, dict[str, Any]] = {}

    def select_device(self) -> Literal["cpu", "cuda"]:
        try:
            torch = import_module("torch")
            if self.prefer_gpu and bool(torch.cuda.is_available()):
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def _load_cache(self, key: str) -> dict[str, Any] | None:
        if key in self._memory_cache:
            return self._memory_cache[key]
        if self.cache_dir is not None:
            npz_path = self.cache_dir / f"{key}.npz"
            meta_path = self.cache_dir / f"{key}.json"
            if npz_path.exists() and meta_path.exists():
                loaded = np.load(npz_path, allow_pickle=False)
                arrays = {name: loaded[name] for name in loaded.files}
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                entry = {"arrays": arrays, "meta": meta}
                self._memory_cache[key] = entry
                return entry
        return None

    def _save_cache(self, key: str, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> None:
        entry = {"arrays": arrays, "meta": meta}
        self._memory_cache[key] = entry
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            savez_fn: Any = np.savez_compressed
            savez_fn(self.cache_dir / f"{key}.npz", **arrays)
            (self.cache_dir / f"{key}.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )

    def run_da3(
        self,
        images_rgb: tuple[NDArray[np.uint8], ...],
        *,
        model_id: Literal["depth-anything/DA3-BASE", "depth-anything/DA3-SMALL"] = (
            "depth-anything/DA3-SMALL"
        ),
        revision: str | None = None,
    ) -> NeuralDepthOutput:
        rev = revision or PINNED_MODEL_REVISIONS[model_id]
        cfg = {"max_edge_px": self.max_edge_px}
        key = compute_cache_key(images_rgb, model_id, rev, cfg)
        cached = self._load_cache(key)
        if cached is not None:
            arr = cached["arrays"]
            tel = ModelRunTelemetry.model_validate(cached["meta"])
            tel = tel.model_copy(update={"cache_hit": True})
            return NeuralDepthOutput(
                depth_m=arr["depth_m"],
                confidence=arr["confidence"],
                points_cam=None,
                normals_cam=None,
                extrinsics_w2c=arr.get("extrinsics_w2c"),
                intrinsics=arr.get("intrinsics"),
                telemetry=tel,
            )

        torch = import_module("torch")
        da3_mod = import_module("depth_anything_3.api")
        device = self.select_device()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        model = da3_mod.DepthAnything3.from_pretrained(model_id, revision=rev).to(device=device)
        try:
            with torch.no_grad():
                pred = model.inference(list(images_rgb))
            depth_m = np.asarray(pred.depth, dtype=np.float64)
            conf = (
                np.asarray(pred.conf, dtype=np.float64)
                if getattr(pred, "conf", None) is not None
                else np.ones_like(depth_m, dtype=np.float64)
            )
            # Normalize confidence to [0, 1] when raw confidence exceeds 1.0.
            if conf.size > 0 and float(np.nanmax(conf)) > 1.0:
                conf = np.clip(conf / max(float(np.nanmax(conf)), 1e-6), 0.0, 1.0)
            extr = (
                np.asarray(pred.extrinsics, dtype=np.float64)
                if getattr(pred, "extrinsics", None) is not None
                else None
            )
            intr = (
                np.asarray(pred.intrinsics, dtype=np.float64)
                if getattr(pred, "intrinsics", None) is not None
                else None
            )
        finally:
            peak_alloc = (
                float(torch.cuda.max_memory_allocated()) / (1024**2) if device == "cuda" else 0.0
            )
            peak_res = (
                float(torch.cuda.max_memory_reserved()) / (1024**2) if device == "cuda" else 0.0
            )
            del model
            _clear_torch_memory(device)

        tel = ModelRunTelemetry(
            model_id=model_id,
            checkpoint_revision=rev,
            device=device,
            dtype="float32",
            cache_hit=False,
            latency_s=max(0.0, time.perf_counter() - started),
            peak_allocated_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            peak_rss_mb=_peak_rss_mb(),
            input_count=len(images_rgb),
        )
        arrays: dict[str, NDArray[Any]] = {"depth_m": depth_m, "confidence": conf}
        if extr is not None:
            arrays["extrinsics_w2c"] = extr
        if intr is not None:
            arrays["intrinsics"] = intr
        self._save_cache(key, arrays, tel.model_dump(mode="json"))
        return NeuralDepthOutput(
            depth_m=depth_m,
            confidence=conf,
            points_cam=None,
            normals_cam=None,
            extrinsics_w2c=extr,
            intrinsics=intr,
            telemetry=tel,
        )

    def run_moge2(
        self,
        images_rgb: tuple[NDArray[np.uint8], ...],
        *,
        model_id: str = "Ruicheng/moge-2-vitb-normal",
        revision: str | None = None,
    ) -> NeuralDepthOutput:
        rev = revision or PINNED_MODEL_REVISIONS.get(model_id, "main")
        cfg = {"max_edge_px": self.max_edge_px}
        key = compute_cache_key(images_rgb, model_id, rev, cfg)
        cached = self._load_cache(key)
        if cached is not None:
            arr = cached["arrays"]
            tel = ModelRunTelemetry.model_validate(cached["meta"])
            tel = tel.model_copy(update={"cache_hit": True})
            return NeuralDepthOutput(
                depth_m=arr["depth_m"],
                confidence=arr["confidence"],
                points_cam=arr.get("points_cam"),
                normals_cam=arr.get("normals_cam"),
                extrinsics_w2c=None,
                intrinsics=None,
                telemetry=tel,
            )

        torch = import_module("torch")
        to_tensor = import_module("torchvision.transforms.functional").to_tensor
        moge_v2 = import_module("moge.model.v2")
        device = self.select_device()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        model = moge_v2.MoGeModel.from_pretrained(model_id).to(device).eval()
        depths: list[NDArray[np.float64]] = []
        confs: list[NDArray[np.float64]] = []
        pts_list: list[NDArray[np.float64]] = []
        norms_list: list[NDArray[np.float64]] = []
        try:
            with torch.no_grad():
                for img in images_rgb:
                    tensor = to_tensor(img).unsqueeze(0).to(device)
                    out = model.infer(tensor)
                    pts = out["points"].squeeze(0).detach().cpu().numpy().astype(np.float64)
                    mask = out["mask"].squeeze(0).detach().cpu().numpy().astype(np.float64)
                    norm = (
                        out["normal"].squeeze(0).detach().cpu().numpy().astype(np.float64)
                        if out.get("normal") is not None
                        else np.zeros_like(pts)
                    )
                    # MoGe points[..., 2] is optical-axis Z depth in metres.
                    depths.append(pts[..., 2])
                    confs.append(mask)
                    pts_list.append(pts)
                    norms_list.append(norm)
        finally:
            peak_alloc = (
                float(torch.cuda.max_memory_allocated()) / (1024**2) if device == "cuda" else 0.0
            )
            peak_res = (
                float(torch.cuda.max_memory_reserved()) / (1024**2) if device == "cuda" else 0.0
            )
            del model
            _clear_torch_memory(device)

        depth_m = np.stack(depths, axis=0)
        conf = np.stack(confs, axis=0)
        points_cam = np.stack(pts_list, axis=0)
        normals_cam = np.stack(norms_list, axis=0)
        tel = ModelRunTelemetry(
            model_id=model_id,
            checkpoint_revision=rev,
            device=device,
            dtype="float32",
            cache_hit=False,
            latency_s=max(0.0, time.perf_counter() - started),
            peak_allocated_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            peak_rss_mb=_peak_rss_mb(),
            input_count=len(images_rgb),
        )
        arrays: dict[str, NDArray[Any]] = {
            "depth_m": depth_m,
            "confidence": conf,
            "points_cam": points_cam,
            "normals_cam": normals_cam,
        }
        self._save_cache(key, arrays, tel.model_dump(mode="json"))
        return NeuralDepthOutput(
            depth_m=depth_m,
            confidence=conf,
            points_cam=points_cam,
            normals_cam=normals_cam,
            extrinsics_w2c=None,
            intrinsics=None,
            telemetry=tel,
        )

    def run_segformer(
        self,
        images_rgb: tuple[NDArray[np.uint8], ...],
        *,
        model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512",
        revision: str | None = None,
        floor_class_ids: tuple[int, ...] = ADE20K_FLOOR_CLASS_IDS,
    ) -> SemanticFloorOutput:
        rev = revision or PINNED_MODEL_REVISIONS.get(model_id, "main")
        cfg = {"floor_class_ids": list(floor_class_ids)}
        key = compute_cache_key(images_rgb, model_id, rev, cfg)
        cached = self._load_cache(key)
        if cached is not None:
            arr = cached["arrays"]
            tel = ModelRunTelemetry.model_validate(cached["meta"])
            tel = tel.model_copy(update={"cache_hit": True})
            return SemanticFloorOutput(
                floor_prob=arr["floor_prob"],
                class_ids=arr["class_ids"],
                telemetry=tel,
            )

        torch = import_module("torch")
        f_nn = import_module("torch.nn.functional")
        tf = import_module("transformers")
        device = self.select_device()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        processor = tf.SegformerImageProcessor.from_pretrained(model_id, revision=rev)
        model = tf.SegformerForSemanticSegmentation.from_pretrained(model_id, revision=rev).to(
            device
        )
        model.eval()
        probs_list: list[NDArray[np.float64]] = []
        classes_list: list[NDArray[np.int32]] = []
        try:
            with torch.no_grad():
                for img in images_rgb:
                    inputs = processor(images=img, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(device)
                    logits = model(pixel_values=pixel_values).logits
                    upsampled = f_nn.interpolate(
                        logits,
                        size=img.shape[:2],
                        mode="bilinear",
                        align_corners=False,
                    )
                    probs = torch.softmax(upsampled, dim=1).squeeze(0)
                    floor_p = probs[list(floor_class_ids), :, :].sum(dim=0)
                    cls_map = probs.argmax(dim=0)
                    probs_list.append(floor_p.detach().cpu().numpy().astype(np.float64))
                    classes_list.append(cls_map.detach().cpu().numpy().astype(np.int32))
        finally:
            peak_alloc = (
                float(torch.cuda.max_memory_allocated()) / (1024**2) if device == "cuda" else 0.0
            )
            peak_res = (
                float(torch.cuda.max_memory_reserved()) / (1024**2) if device == "cuda" else 0.0
            )
            del model
            _clear_torch_memory(device)

        floor_prob = np.stack(probs_list, axis=0)
        class_ids = np.stack(classes_list, axis=0)
        tel = ModelRunTelemetry(
            model_id=model_id,
            checkpoint_revision=rev,
            device=device,
            dtype="float32",
            cache_hit=False,
            latency_s=max(0.0, time.perf_counter() - started),
            peak_allocated_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            peak_rss_mb=_peak_rss_mb(),
            input_count=len(images_rgb),
        )
        self._save_cache(
            key,
            {"floor_prob": floor_prob, "class_ids": class_ids},
            tel.model_dump(mode="json"),
        )
        return SemanticFloorOutput(floor_prob=floor_prob, class_ids=class_ids, telemetry=tel)

    def run_depth_anything_v2_hf(
        self,
        images_rgb: tuple[NDArray[np.uint8], ...],
        *,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        revision: str | None = None,
        local_files_only: bool = True,
    ) -> NeuralDepthOutput:
        """Run pretrained Depth-Anything-V2-Small-hf (outputs relative inverse-depth)."""
        rev = revision or PINNED_MODEL_REVISIONS.get(model_id, "main")
        cfg = {"max_edge_px": self.max_edge_px, "relative": True}
        key = compute_cache_key(images_rgb, model_id, rev, cfg)
        cached = self._load_cache(key)
        if cached is not None:
            arr = cached["arrays"]
            tel = ModelRunTelemetry.model_validate(cached["meta"]).model_copy(
                update={"cache_hit": True}
            )
            return NeuralDepthOutput(
                depth_m=arr["depth_m"],
                confidence=arr["confidence"],
                points_cam=None,
                normals_cam=None,
                extrinsics_w2c=None,
                intrinsics=None,
                telemetry=tel,
                depth_is_relative=True,
            )

        torch = import_module("torch")
        f_nn = import_module("torch.nn.functional")
        tf = import_module("transformers")
        device = self.select_device()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        dtype_name = "float16" if device == "cuda" else "float32"
        processor = tf.AutoImageProcessor.from_pretrained(
            model_id, revision=rev, local_files_only=local_files_only
        )
        model = tf.AutoModelForDepthEstimation.from_pretrained(
            model_id, revision=rev, local_files_only=local_files_only
        ).to(device)
        if device == "cuda":
            model = model.half()
        model.eval()
        depths_list: list[NDArray[np.float64]] = []
        confs_list: list[NDArray[np.float64]] = []
        try:
            with torch.no_grad():
                for img in images_rgb:
                    inputs = processor(images=img, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(device)
                    if device == "cuda":
                        pixel_values = pixel_values.half()
                    pred = model(pixel_values=pixel_values).predicted_depth
                    upsampled = (
                        f_nn.interpolate(
                            pred.unsqueeze(1).float(),
                            size=img.shape[:2],
                            mode="bicubic",
                            align_corners=False,
                        )
                        .squeeze(0)
                        .squeeze(0)
                    )
                    rel_depth = upsampled.detach().cpu().numpy().astype(np.float64)
                    depths_list.append(rel_depth)
                    confs_list.append(np.ones_like(rel_depth, dtype=np.float64))
        finally:
            peak_alloc = (
                float(torch.cuda.max_memory_allocated()) / (1024**2) if device == "cuda" else 0.0
            )
            peak_res = (
                float(torch.cuda.max_memory_reserved()) / (1024**2) if device == "cuda" else 0.0
            )
            del model
            _clear_torch_memory(device)

        depth_arr = np.stack(depths_list, axis=0)
        conf_arr = np.stack(confs_list, axis=0)
        tel = ModelRunTelemetry(
            model_id=model_id,
            checkpoint_revision=rev,
            device=device,
            dtype=dtype_name,
            cache_hit=False,
            latency_s=max(0.0, time.perf_counter() - started),
            peak_allocated_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            peak_rss_mb=_peak_rss_mb(),
            input_count=len(images_rgb),
        )
        self._save_cache(
            key, {"depth_m": depth_arr, "confidence": conf_arr}, tel.model_dump(mode="json")
        )
        return NeuralDepthOutput(
            depth_m=depth_arr,
            confidence=conf_arr,
            points_cam=None,
            normals_cam=None,
            extrinsics_w2c=None,
            intrinsics=None,
            telemetry=tel,
            depth_is_relative=True,
        )
