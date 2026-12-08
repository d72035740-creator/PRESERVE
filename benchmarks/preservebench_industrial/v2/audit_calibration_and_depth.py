"""Non-circular calibration and optical-axis Z depth convention audit for PreserveBench-Industrial.

Independently projects known 3D floor-grid fiducials (z = 0.0 outside reference
obstacle footprints) into each camera's image plane using K and world_to_camera,
and compares measured depth.npy values against:
  1. True optical-axis Z (Z_cam)
  2. True Euclidean ray distance (||p_cam||_2)

This avoids circular unprojection of depth.npy onto itself and proves the
optical-axis Z convention against independent reference geometry.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from preserve.perception.rgbd import decode_optical_depth


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(bench_root: Path) -> dict[str, Any]:
    frozen = json.loads(
        (bench_root / "configs" / "frozen_benchmark.json").read_text(encoding="utf-8")
    )
    split_manifest = json.loads(
        (bench_root / "configs" / "split_manifest.json").read_text(encoding="utf-8")
    )
    frozen_sha = _sha256(bench_root / "configs" / "frozen_benchmark.json")
    assert frozen_sha == split_manifest["frozen_benchmark_sha256"], "Frozen config digest mismatch"

    envs = frozen["environments"]
    scenarios = frozen["scenarios"]
    camera_audits: list[dict[str, Any]] = []
    seen_views: set[tuple[str, str, str]] = set()

    for sc in scenarios:
        eid = sc["env_id"]
        sid = sc["scenario_id"]
        env = envs[eid]
        lx, ly, _ = env["size_m"]
        ref_scene = json.loads(
            (bench_root / "reference" / eid / sid / "reference_scene.json").read_text(
                encoding="utf-8"
            )
        )
        all_obj_polys = [
            (
                Polygon(o["footprint_polygon_m"]).buffer(0.30),
                float(o.get("z_min_m", 0.0)),
                o.get("category", ""),
            )
            for o in ref_scene["objects"]
            if o.get("category") != "floor_slab" and o.get("object_id") != "floor_slab"
        ]

        all_cams = list(sc["initial_camera_ids"]) + [
            c for c in sc["candidate_camera_ids"] if c not in sc["initial_camera_ids"]
        ]
        for cid in all_cams:
            key = (eid, sid, cid)
            if key in seen_views:
                continue
            seen_views.add(key)

            obs_dir = bench_root / "observations" / eid / sid / cid
            meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
            npy_path = obs_dir / "depth.npy"
            assert _sha256(npy_path) == meta["files"]["depth_npy"]["sha256"]
            depth_m = decode_optical_depth(npy_path.read_bytes())
            h, w = depth_m.shape

            k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
            w2c = np.asarray(meta["world_to_camera"], dtype=np.float64)
            c2w = np.linalg.inv(w2c)
            cam_xy = (float(c2w[0, 3]), float(c2w[1, 3]))
            cam_z = float(c2w[2, 3])
            jitter = float(meta["perturbations"]["calib_jitter_rad"])

            z_errs: list[float] = []
            euc_errs: list[float] = []
            for x_m in np.linspace(1.0, lx - 1.0, 18):
                for y_m in np.linspace(1.0, ly - 1.0, 12):
                    pt = Point(float(x_m), float(y_m))
                    ray_2d = LineString([cam_xy, (float(x_m), float(y_m))])
                    if any(
                        (p.contains(pt) or (cat != "perimeter_wall" and p.intersects(ray_2d)))
                        and z_min < cam_z
                        for p, z_min, cat in all_obj_polys
                    ):
                        continue
                    p_cam = (w2c @ np.array([x_m, y_m, 0.0, 1.0]))[:3]
                    if p_cam[2] <= 0.8:
                        continue
                    uv_h = k_mat @ p_cam
                    u = int(round(uv_h[0] / uv_h[2]))
                    v = int(round(uv_h[1] / uv_h[2]))
                    if not (2 <= u < w - 2 and 2 <= v < h - 2):
                        continue
                    meas = float(depth_m[v, u])
                    if not np.isfinite(meas) or meas <= 0.0:
                        continue
                    z_true = float(p_cam[2])
                    euc_true = float(np.linalg.norm(p_cam))
                    z_errs.append(abs(meas - z_true))
                    euc_errs.append(abs(meas - euc_true))

            if len(z_errs) >= 4:
                z_rmse = float(np.sqrt(np.mean(np.square(z_errs))))
                euc_rmse = float(np.sqrt(np.mean(np.square(euc_errs))))
                calib_status = (
                    "perturbed_calibration_verified_within_tolerance"
                    if jitter != 0.0 and z_rmse < 0.05
                    else ("verified_optical_axis_z" if z_rmse < 0.05 else "calibration_unverified")
                )
            else:
                z_rmse = None
                euc_rmse = None
                calib_status = "unverified_insufficient_fiducials"

            camera_audits.append(
                {
                    "scenario_id": sid,
                    "camera_id": cid,
                    "fiducial_count": len(z_errs),
                    "calib_jitter_rad": jitter,
                    "optical_z_rmse_m": round(z_rmse, 6) if z_rmse is not None else None,
                    "euclidean_ray_rmse_m": round(euc_rmse, 6) if euc_rmse is not None else None,
                    "status": calib_status,
                }
            )

    verified_z = [a["optical_z_rmse_m"] for a in camera_audits if a["optical_z_rmse_m"] is not None]
    verified_e = [
        a["euclidean_ray_rmse_m"] for a in camera_audits if a["euclidean_ray_rmse_m"] is not None
    ]
    summary = {
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "frozen_benchmark_sha256": frozen_sha,
        "total_camera_views": len(camera_audits),
        "verified_views": sum(
            1
            for a in camera_audits
            if a["status"].startswith(("verified", "perturbed_calibration_verified"))
        ),
        "unverified_views": sum(1 for a in camera_audits if a["status"].startswith("unverified")),
        "mean_optical_z_rmse_m": round(float(np.mean(verified_z)), 6) if verified_z else None,
        "mean_euclidean_ray_rmse_m": round(float(np.mean(verified_e)), 6) if verified_e else None,
        "depth_convention_confirmed": (
            "optical_axis_z_m"
            if verified_z and verified_e and np.mean(verified_z) < 0.05 < np.mean(verified_e)
            else "inconclusive"
        ),
        "camera_audits": camera_audits,
    }
    out = bench_root / "v2" / "results" / "calibration_depth_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = run_audit(root)
    print(json.dumps({k: v for k, v in res.items() if k != "camera_audits"}, indent=2))
