"""Generate judge-facing presentation assets (Assets B overlay, C, D, E, F, G).

Uses actual PRESERVE validation outputs (`validation_report.json`, `verified_trajectory.json`)
and Blender Cycles renders (`observations/`, `asset_a_hero.png`, `asset_b_cutaway_raw.png`).
Pure OpenCV + NumPy (no matplotlib dependency).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from industrial_testbed.scripts.scene_spec import (
    SITE_LENGTH_M,
    SITE_WIDTH_M,
    SWITCHGEAR_LENGTH_M,
    SWITCHGEAR_WIDTH_M,
    CameraViewpoint,
    build_static_objects,
    wall_a_object,
    wall_b_object,
)


def _render_plan_canvas(
    width: int,
    height: int,
    *,
    wall_a: bool,
    wall_b: bool,
    trajectory: list[dict[str, float]] | None = None,
    pose_idx: int | None = None,
    title: str = "",
    badge: str = "",
    badge_bgr: tuple[int, int, int] = (74, 163, 22),
) -> np.ndarray:
    canvas = np.full((height, width, 3), (42, 23, 15), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 45, 25, 52, 32
    avail_w = width - pad_l - pad_r
    avail_h = height - pad_t - pad_b
    scale = min(avail_w / SITE_LENGTH_M, avail_h / SITE_WIDTH_M)
    ox = pad_l + (avail_w - SITE_LENGTH_M * scale) / 2.0
    oy = pad_t + (avail_h - SITE_WIDTH_M * scale) / 2.0

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        return int(round(ox + x_m * scale)), int(round(oy + (SITE_WIDTH_M - y_m) * scale))

    # Floor background
    p0 = to_px(0.0, SITE_WIDTH_M)
    p1 = to_px(SITE_LENGTH_M, 0.0)
    cv2.rectangle(canvas, p0, p1, (59, 41, 30), -1)

    for gx in range(0, 25, 4):
        cv2.line(canvas, to_px(gx, 0.0), to_px(gx, SITE_WIDTH_M), (78, 56, 44), 1)
    for gy in range(0, 17, 4):
        cv2.line(canvas, to_px(0.0, gy), to_px(SITE_LENGTH_M, gy), (78, 56, 44), 1)

    for obj in build_static_objects():
        if obj.category == "floor":
            continue
        cx, cy, _ = obj.center_m
        sx, sy, _ = obj.size_m
        tl = to_px(cx - sx / 2.0, cy + sy / 2.0)
        br = to_px(cx + sx / 2.0, cy - sy / 2.0)
        if obj.object_id == "ofci_switchgear_sub108":
            if trajectory is not None and pose_idx is not None:
                continue
            cv2.rectangle(canvas, tl, br, (248, 189, 56), -1)
            cv2.rectangle(canvas, tl, br, (254, 242, 224), 2)
        elif obj.object_id == "delivery_pad_goal":
            cv2.rectangle(canvas, tl, br, (45, 83, 20), -1)
            cv2.rectangle(canvas, tl, br, (94, 197, 34), 2)
            gx, gy = to_px(cx - 0.9, cy - 0.2)
            cv2.putText(
                canvas,
                "GOAL",
                (gx, gy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (172, 239, 134),
                1,
                cv2.LINE_AA,
            )
        elif obj.category == "staging":
            cv2.rectangle(canvas, tl, br, (9, 83, 180), -1)
            cv2.rectangle(canvas, tl, br, (11, 158, 245), 1)
        else:
            cv2.rectangle(canvas, tl, br, (105, 85, 71), -1)
            cv2.rectangle(canvas, tl, br, (184, 163, 148), 1)

    if wall_a:
        wa = wall_a_object()
        cx, cy, _ = wa.center_m
        sx, sy, _ = wa.size_m
        cv2.rectangle(
            canvas,
            to_px(cx - sx / 2, cy + sy / 2),
            to_px(cx + sx / 2, cy - sy / 2),
            (68, 68, 239),
            -1,
        )
        cv2.putText(
            canvas,
            "Wall A",
            to_px(cx + 0.4, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (165, 165, 252),
            1,
            cv2.LINE_AA,
        )

    if wall_b:
        wb = wall_b_object()
        cx, cy, _ = wb.center_m
        sx, sy, _ = wb.size_m
        cv2.rectangle(
            canvas,
            to_px(cx - sx / 2, cy + sy / 2),
            to_px(cx + sx / 2, cy - sy / 2),
            (68, 68, 239),
            -1,
        )
        cv2.putText(
            canvas,
            "Wall B",
            to_px(cx + 0.4, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (165, 165, 252),
            1,
            cv2.LINE_AA,
        )

    if trajectory:
        hx, hy = SWITCHGEAR_LENGTH_M / 2.0, SWITCHGEAR_WIDTH_M / 2.0
        limit = pose_idx + 1 if pose_idx is not None else len(trajectory)
        overlay = canvas.copy()
        for p in trajectory[:limit:2]:
            c, s = math.cos(p["yaw_rad"]), math.sin(p["yaw_rad"])
            pts = np.array(
                [
                    to_px(p["x_m"] + dx * c - dy * s, p["y_m"] + dx * s + dy * c)
                    for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [pts], (94, 197, 34))
        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

        line_pts = np.array([to_px(p["x_m"], p["y_m"]) for p in trajectory[:limit]], dtype=np.int32)
        if len(line_pts) >= 2:
            cv2.polylines(canvas, [line_pts], False, (128, 222, 74), 2, cv2.LINE_AA)

        if pose_idx is not None:
            p = trajectory[pose_idx]
            c, s = math.cos(p["yaw_rad"]), math.sin(p["yaw_rad"])
            pts = np.array(
                [
                    to_px(p["x_m"] + dx * c - dy * s, p["y_m"] + dx * s + dy * c)
                    for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [pts], (248, 189, 56))
            cv2.polylines(canvas, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "CENTRAL CORE",
        to_px(9.3, 8.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (225, 213, 203),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Corridor A (North)",
        to_px(9.2, 13.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (184, 163, 148),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Corridor B (South)",
        to_px(9.2, 3.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (184, 163, 148),
        1,
        cv2.LINE_AA,
    )

    if title:
        cv2.putText(
            canvas,
            title,
            (pad_l, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (250, 248, 245),
            2,
            cv2.LINE_AA,
        )
    if badge:
        (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        bx1 = width - pad_r - 8
        bx0 = bx1 - bw - 16
        cv2.rectangle(canvas, (bx0, 10), (bx1, 38), badge_bgr, -1)
        cv2.putText(
            canvas,
            badge,
            (bx0 + 8, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def generate_asset_b_overlay(pres_dir: Path) -> None:
    raw_path = pres_dir / "asset_b_cutaway_raw.png"
    if not raw_path.is_file():
        return
    img = cv2.imread(str(raw_path))
    h, w = img.shape[:2]
    cam = CameraViewpoint(
        "cutaway",
        "cutaway",
        (12.0, -5.5, 16.5),
        (12.0, 8.0, 0.8),
        width_px=w,
        height_px=h,
        fov_horizontal_deg=54.0,
    )
    w2c, _, _ = cam.compute_matrices()
    k = np.asarray(cam.intrinsics_matrix(), dtype=np.float64)
    w2c_np = np.asarray(w2c, dtype=np.float64)

    def proj(x: float, y: float, z: float) -> tuple[int, int]:
        pt = w2c_np @ np.array([x, y, z, 1.0])
        px = k @ pt[:3]
        return int(round(px[0] / px[2])), int(round(px[1] / px[2]))

    labels = [
        ("EQUIPMENT ENTRANCE", (0.5, 8.0, 2.8), (248, 189, 56)),
        ("OFCI SWITCHGEAR (2.4x1.2x2.2m)", (2.5, 8.0, 2.4), (248, 189, 56)),
        ("CORRIDOR A (NORTH)", (11.75, 13.0, 2.0), (21, 204, 250)),
        ("PLANNED WALL A", (11.675, 13.25, 3.8), (113, 113, 248)),
        ("CENTRAL CORE", (11.75, 8.0, 4.6), (225, 213, 203)),
        ("CORRIDOR B (SOUTH)", (11.75, 3.0, 2.0), (21, 204, 250)),
        ("PLANNED WALL B", (12.675, 2.75, 3.8), (113, 113, 248)),
        ("INSTALLATION PAD (GOAL)", (20.0, 8.0, 1.5), (128, 222, 74)),
    ]
    for text, xyz, bgr in labels:
        u, v = proj(*xyz)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        u_txt = max(16, min(w - tw - 20, u - tw // 2))
        v_txt = max(th + 24, min(h - 16, v))
        cv2.circle(img, (max(8, min(w - 8, u)), max(8, min(h - 8, v))), 6, bgr, -1)
        cv2.rectangle(
            img, (u_txt - 6, v_txt - th - 16), (u_txt + tw + 8, v_txt - 4), (42, 23, 15), -1
        )
        cv2.rectangle(img, (u_txt - 6, v_txt - th - 16), (u_txt + tw + 8, v_txt - 4), bgr, 1)
        cv2.putText(
            img,
            text,
            (u_txt, v_txt - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (250, 248, 245),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        img,
        "PRESERVE INDUSTRIAL DIGITAL TWIN - ARCHITECTURAL CUTAWAY (SYNTHETIC)",
        (36, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (250, 248, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(pres_dir / "asset_b_cutaway_annotated.png"), img)


def generate_asset_c_collective_blocking(root_dir: Path, traj: list[dict[str, float]]) -> None:
    pw, ph = 800, 520
    p1 = _render_plan_canvas(
        pw,
        ph,
        wall_a=False,
        wall_b=False,
        trajectory=traj,
        title="Scene 01 - Baseline",
        badge="FEASIBLE",
        badge_bgr=(58, 163, 22),
    )
    p2 = _render_plan_canvas(
        pw,
        ph,
        wall_a=True,
        wall_b=False,
        trajectory=traj,
        title="Scene 02 - Wall A Only",
        badge="FEASIBLE",
        badge_bgr=(58, 163, 22),
    )
    p3 = _render_plan_canvas(
        pw,
        ph,
        wall_a=False,
        wall_b=True,
        trajectory=None,
        title="Scene 03 - Wall B Only",
        badge="FEASIBLE (CORR A)",
        badge_bgr=(58, 163, 22),
    )
    p4 = _render_plan_canvas(
        pw,
        ph,
        wall_a=True,
        wall_b=True,
        trajectory=None,
        title="Scene 04 - Both Walls",
        badge="INFEASIBLE",
        badge_bgr=(38, 38, 220),
    )

    grid = np.vstack((np.hstack((p1, p2)), np.hstack((p3, p4))))
    header = np.full((64, grid.shape[1], 3), (30, 16, 10), dtype=np.uint8)
    cv2.putText(
        header,
        "PRESERVE - Physical Access Debt: Collective Blocking Comparison (24m x 16m)",
        (32, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (250, 248, 245),
        2,
        cv2.LINE_AA,
    )
    out = np.vstack((header, grid))
    cv2.imwrite(str(root_dir / "presentation" / "asset_c_collective_blocking.png"), out)


def generate_asset_d_active_perception(root_dir: Path) -> None:
    img5 = cv2.imread(
        str(
            root_dir
            / "observations"
            / "scene_05_occluded_observation"
            / "cam_04_occluded_viewpoint"
            / "rgb.png"
        )
    )
    img6 = cv2.imread(
        str(
            root_dir
            / "observations"
            / "scene_06_resolving_observation"
            / "cam_05_resolving_viewpoint"
            / "rgb.png"
        )
    )
    if img5 is None or img6 is None:
        return
    w, h = 760, 428
    r5 = cv2.resize(img5, (w, h))
    r6 = cv2.resize(img6, (w, h))

    cv2.rectangle(r5, (14, h - 78), (520, h - 14), (15, 53, 120), -1)
    cv2.putText(
        r5,
        "Scene 05 (cam_04): Wall A visible; Corridor B occluded",
        (24, h - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 243, 254),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        r5,
        "Verdict: UNKNOWN (MISSING_EVIDENCE) -> Inspect Corridor B",
        (24, h - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (120, 220, 254),
        1,
        cv2.LINE_AA,
    )

    cv2.rectangle(r6, (14, h - 78), (540, h - 14), (27, 27, 153), -1)
    cv2.putText(
        r6,
        "Scene 06 (cam_05): Resolving view observes Wall B",
        (24, h - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 250, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        r6,
        "Verdict: CERTIFIED_INFEASIBLE (Access Debt Confirmed)",
        (24, h - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 250, 200),
        1,
        cv2.LINE_AA,
    )

    body = np.hstack((r5, np.full((h, 16, 3), (30, 16, 10), dtype=np.uint8), r6))
    header = np.full((60, body.shape[1], 3), (30, 16, 10), dtype=np.uint8)
    cv2.putText(
        header,
        "PRESERVE - Evidence-Gated Active Perception (Synthetic Blender Cycles)",
        (24, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
        (250, 248, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(
        str(root_dir / "presentation" / "asset_d_active_perception.png"), np.vstack((header, body))
    )


def generate_asset_e_schedule_repair(root_dir: Path, report: dict[str, Any]) -> None:
    ctx = json.loads(
        (root_dir / "project_context" / "project_context.json").read_text(encoding="utf-8")
    )
    base_acts = ctx["baseline_schedule"]["activities"]
    rep_acts = {
        a["activity_id"]: a
        for a in report["schedule_repair_observation_only"]["repaired_activities"]
    }

    w, h = 1400, 620
    canvas = np.full((h, w, 3), (42, 23, 15), dtype=np.uint8)
    cv2.putText(
        canvas,
        "PRESERVE - CP-SAT Schedule Repair (PO-4412 / SUB-108 Synthetic)",
        (36, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (250, 248, 245),
        2,
        cv2.LINE_AA,
    )

    def draw_gantt(y_off: int, title: str, is_rep: bool) -> None:
        cv2.rectangle(canvas, (30, y_off), (w - 30, y_off + 240), (59, 41, 30), -1)
        cv2.putText(
            canvas,
            title,
            (48, y_off + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        x_start, x_end = 360, w - 70
        for d in range(1, 7):
            xd = int(x_start + (d - 1) / 5.5 * (x_end - x_start))
            cv2.line(canvas, (xd, y_off + 52), (xd, y_off + 225), (85, 65, 52), 1)
            cv2.putText(
                canvas,
                f"Day {d}",
                (xd - 16, y_off + 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (184, 163, 148),
                1,
                cv2.LINE_AA,
            )

        rows = [
            ("Wall A (North)", "act_wall_a", y_off + 78),
            ("Wall B (South)", "act_wall_b", y_off + 125),
            ("OFCI Switchgear", "act_deliver_switchgear", y_off + 172),
        ]
        for label, aid, ry in rows:
            cv2.putText(
                canvas,
                label,
                (48, ry + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 228, 220),
                1,
                cv2.LINE_AA,
            )
            b = next(a for a in base_acts if a["activity_id"] == aid)
            s_sec = rep_acts[aid]["start_s"] if is_rep else b["start_s"]
            s_day = s_sec / 86400.0
            d_day = max(0.32, b["duration_s"] / 86400.0)
            bx0 = int(x_start + s_day / 5.5 * (x_end - x_start))
            bx1 = int(x_start + (s_day + d_day) / 5.5 * (x_end - x_start))
            if aid == "act_deliver_switchgear":
                col = (58, 163, 22) if is_rep else (38, 38, 220)
                txt = "VERIFIED FEASIBLE" if is_rep else "BLOCKED (CUT-SET)"
            else:
                col = (11, 158, 245) if (is_rep and aid == "act_wall_b") else (246, 130, 59)
                txt = (
                    "DEFERRED AFTER DELIVERY"
                    if (is_rep and aid == "act_wall_b")
                    else b["day_label"]
                )
            cv2.rectangle(canvas, (bx0, ry - 4), (bx1, ry + 22), col, -1)
            cv2.rectangle(canvas, (bx0, ry - 4), (bx1, ry + 22), (255, 255, 255), 1)
            cv2.putText(
                canvas,
                txt,
                (bx1 + 12, ry + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (250, 248, 245),
                1,
                cv2.LINE_AA,
            )

    draw_gantt(75, "Baseline Schedule (PO-4412) - Collective Blocking on Day 5", False)
    draw_gantt(340, "CP-SAT Repaired Schedule - Independently Verified Feasible", True)
    cv2.imwrite(str(root_dir / "presentation" / "asset_e_schedule_repair.png"), canvas)


def generate_asset_f_swept_animation(root_dir: Path, traj_data: dict[str, Any]) -> None:
    frames_dir = root_dir / "presentation" / "_frames_f"
    frames_dir.mkdir(parents=True, exist_ok=True)
    poses = traj_data["poses"]
    min_clr = traj_data["minimum_clearance_m"]

    for i in range(len(poses)):
        img = _render_plan_canvas(
            1280,
            720,
            wall_a=True,
            wall_b=False,
            trajectory=poses,
            pose_idx=i,
            title=f"Asset F - Verified Swept-Footprint Trajectory (Pose {i + 1}/{len(poses)})",
            badge=f"SWEPT VERIFIED | Min Clearance: {min_clr:.3f} m",
            badge_bgr=(58, 163, 22),
        )
        cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), img)

    mp4_path = root_dir / "presentation" / "asset_f_swept_verification.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "16",
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for p in frames_dir.glob("*.png"):
        p.unlink()
    frames_dir.rmdir()


def generate_asset_g_cinematic(root_dir: Path) -> None:
    pres = root_dir / "presentation"
    slides = [
        (pres / "asset_a_hero.png", 4.0),
        (pres / "asset_b_cutaway_annotated.png", 4.0),
        (
            root_dir
            / "observations"
            / "scene_02_wall_a_only"
            / "cam_02_corridor_a_inspection"
            / "rgb.png",
            3.5,
        ),
        (pres / "asset_c_collective_blocking.png", 4.5),
        (pres / "asset_d_active_perception.png", 4.0),
        (pres / "asset_e_schedule_repair.png", 4.0),
    ]
    tmp_dir = pres / "_cinematic_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    for idx, (img_path, dur) in enumerate(slides):
        if not img_path.is_file():
            continue
        clip_path = tmp_dir / f"clip_{idx:02d}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(img_path),
                "-t",
                str(dur),
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=#0f172a,format=yuv420p",
                "-r",
                "24",
                "-c:v",
                "libx264",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        clips.append(clip_path)

    swept_mp4 = pres / "asset_f_swept_verification.mp4"
    if swept_mp4.is_file():
        clip_f = tmp_dir / "clip_99.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(swept_mp4),
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=#0f172a,format=yuv420p",
                "-r",
                "24",
                "-c:v",
                "libx264",
                str(clip_f),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        clips.append(clip_f)

    concat_txt = tmp_dir / "concat.txt"
    concat_txt.write_text("".join(f"file '{c.resolve()}'\n" for c in clips), encoding="utf-8")
    out_mp4 = pres / "asset_g_cinematic_demo.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for p in tmp_dir.glob("*"):
        p.unlink()
    tmp_dir.rmdir()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pres_dir = root / "presentation"
    pres_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads(
        (root / "validation" / "validation_report.json").read_text(encoding="utf-8")
    )
    traj_data = json.loads(
        (root / "validation" / "verified_trajectory.json").read_text(encoding="utf-8")
    )

    generate_asset_b_overlay(pres_dir)
    generate_asset_c_collective_blocking(root, traj_data["poses"])
    generate_asset_d_active_perception(root)
    generate_asset_e_schedule_repair(root, report)
    generate_asset_f_swept_animation(root, traj_data)
    generate_asset_g_cinematic(root)
    print("Generated all presentation assets in", pres_dir)


if __name__ == "__main__":
    main()
