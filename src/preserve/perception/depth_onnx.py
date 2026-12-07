"""Pinned CPU Depth Anything V2 inference for advisory geometric evidence."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from preserve.schemas.base import Contract, Nonnegative

MODEL_ID = "onnx-community/depth-anything-v2-small"
REVISION = "4472b7362082ad9968fee890ca0f1e5aca36b93d"
WEIGHTS_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"


class RelativeDepthReport(Contract):
    model_id: str = MODEL_ID
    checkpoint_revision: str = REVISION
    weights_sha256: str = WEIGHTS_SHA256
    runtime: str
    device: Literal["CPUExecutionProvider"] = "CPUExecutionProvider"
    output_semantics: Literal["relative_inverse_depth"] = "relative_inverse_depth"
    confidence: None = None
    api_cost_usd: Nonnegative = 0
    compute_cost_usd: None = None
    load_s: Nonnegative
    inference_s: Nonnegative
    preprocess_s: Nonnegative
    output_shape: tuple[int, int]
    output_sha256: str
    output_quantiles: tuple[float, float, float]


def load_depth_session(checkpoint: Path) -> tuple[Any, str, float]:
    """Load and verify the pinned CPU checkpoint."""
    started = perf_counter()
    ort = import_module("onnxruntime")
    weights = checkpoint.read_bytes()
    if sha256(weights).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("unexpected SHA-256 for the Depth Anything V2 checkpoint")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return session, str(ort.__version__), perf_counter() - started


def infer_relative_depth(
    image_bgr: NDArray[np.uint8], checkpoint: Path
) -> tuple[NDArray[np.float32], RelativeDepthReport]:
    """Execute the pinned graph. Keep output relative and confidence unavailable."""
    session, runtime_version, load_s = load_depth_session(checkpoint)
    return predict_relative_depth(image_bgr, session, runtime_version, load_s=load_s)


def predict_relative_depth(
    image_bgr: NDArray[np.uint8], session: Any, runtime_version: str, *, load_s: float = 0
) -> tuple[NDArray[np.float32], RelativeDepthReport]:
    """Run one image through a previously verified ONNX Runtime session."""
    started = perf_counter()
    height, width = image_bgr.shape[:2]
    scale = min(518 / height, 518 / width)
    size = (max(14, round(width * scale / 14) * 14), max(14, round(height * scale / 14) * 14))
    rgb = cv2.cvtColor(
        cv2.resize(image_bgr, size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
    )
    normalized = (
        rgb.astype(np.float32) / 255 - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    model_input = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...])
    preprocess_s = perf_counter() - started
    started = perf_counter()
    predictions = session.run(["predicted_depth"], {"pixel_values": model_input})[0]
    inference_s = perf_counter() - started
    prediction = np.asarray(predictions[0], dtype=np.float32)
    if prediction.shape != size[::-1] or not np.all(np.isfinite(prediction)):
        raise ValueError("pretrained graph returned invalid relative depth")
    p05, p50, p95 = map(float, np.quantile(prediction, [0.05, 0.5, 0.95]))
    report = RelativeDepthReport(
        runtime=f"onnxruntime {runtime_version}",
        load_s=load_s,
        preprocess_s=preprocess_s,
        inference_s=inference_s,
        output_shape=prediction.shape,
        output_sha256=sha256(prediction.astype("<f4").tobytes()).hexdigest(),
        output_quantiles=(p05, p50, p95),
    )
    return prediction, report
