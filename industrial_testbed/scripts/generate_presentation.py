"""Generate judge-facing presentation assets (Assets B-G) with modern Lato typography.

Evidence-backed overlays are derived from a sealed certificate and its independent MCP replay.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from shutil import copy2
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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
from preserve.planning.verifier import trajectory_evidence
from preserve.project.certificate import SealedCertificate
from preserve.project.context import ProjectContext, canonical_sha
from preserve.schemas import ReachabilityResult

FONT_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"
FONT_SEMI = "/usr/share/fonts/truetype/lato/Lato-Semibold.ttf"
FONT_REG = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


def _draw_text(
    bgr: np.ndarray,
    text: str,
    xy: tuple[int, int],
    *,
    size: int = 20,
    color_rgb: tuple[int, int, int] = (248, 250, 252),
    font_path: str = FONT_BOLD,
    anchor: str = "la",
) -> None:
    pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.text(xy, text, font=_font(font_path, size), fill=color_rgb, anchor=anchor)
    bgr[:, :] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _measure_text(text: str, size: int, font_path: str = FONT_BOLD) -> tuple[int, int]:
    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=_font(font_path, size))
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_pill_label(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    *,
    font: ImageFont.FreeTypeFont,
    bg_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    text_rgb: tuple[int, int, int] = (248, 250, 252),
    pad_x: int = 12,
    pad_y: int = 6,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = xy
    draw.rounded_rectangle(
        [x, y, x + tw + pad_x * 2, y + th + pad_y * 2],
        radius=6,
        fill=bg_rgb,
        outline=border_rgb,
        width=2,
    )
    draw.text((x + pad_x, y + pad_y - 2), text, font=font, fill=text_rgb)


def _denoise_presentation_render(path: Path) -> None:
    """Apply gentle non-local means denoising to presentation Cycles renders."""
    if not path.is_file():
        return
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return
    clean = cv2.fastNlMeansDenoisingColored(
        img, None, h=3.5, hColor=3.5, templateWindowSize=7, searchWindowSize=21
    )
    cv2.imwrite(str(path), clean)


def verified_payload(result: ReachabilityResult) -> dict[str, Any]:
    path, report = result.trajectory, result.verification
    if (
        path is None
        or report is None
        or not report.swept_motion_verified
        or report.context != result.context
        or report.trajectory_id != path.trajectory_id
        or trajectory_evidence(path) not in report.evidence
    ):
        raise ValueError("displayed path lacks independent verification for its exact poses")
    return {
        "trajectory_id": path.trajectory_id,
        "minimum_clearance_m": report.minimum_clearance_m,
        "frame_id": path.frame_id,
        "trajectory_sha256": trajectory_evidence(path).sha256,
        "poses": [
            {"x_m": pose.position.x_m, "y_m": pose.position.y_m, "yaw_rad": pose.yaw_rad}
            for pose in path.poses
        ],
    }


def presentation_evidence(report: dict[str, Any]) -> dict[str, Any]:
    episode = next(e for e in report["episodes"] if e["separate_protocol_verification"])
    envelope = SealedCertificate.model_validate_json(json.dumps(episode["after"]))
    cert = envelope.certificate
    if canonical_sha(cert) != envelope.certificate_sha256 or cert.approval != "pending":
        raise ValueError("invalid decision certificate")
    separate = episode["separate_protocol_verification"]
    if (
        cert.independent_verification is None
        or cert.access_debt is None
        or not separate["all_feasible"]
    ):
        raise ValueError("missing independent replay")
    if (
        cert.independent_verification.schedule.model_dump(mode="json")
        != separate["report"]["schedule"]
    ):
        raise ValueError("certificate and independent protocol schedule differ")
    (cut,) = cert.access_debt.cut_sets
    paths = {
        "+".join(sorted(check.applied_activity_ids)): verified_payload(check.result)
        for check in cut.proper_subset_checks
    }
    (approved_candidate,) = cert.independent_verification.results
    exact = verified_payload(approved_candidate)
    (separate_result,) = separate["report"]["results"]
    if (
        exact["trajectory_sha256"]
        != verified_payload(ReachabilityResult.model_validate_json(json.dumps(separate_result)))[
            "trajectory_sha256"
        ]
    ):
        raise ValueError("replayed trajectory differs from certificate")
    matching_context = next(
        entry["arguments"]["context_json"]
        for entry in report["trace"]
        if entry["tool"] == "certify_project_decision"
        and entry["response"]["certificate_sha256"] == envelope.certificate_sha256
    )
    source = ProjectContext.model_validate_json(matching_context)
    if canonical_sha(source) != cert.context_sha256:
        raise ValueError("original schedule context digest mismatch")
    original = {row.activity.activity_id: row for row in source.schedule.activities}
    rows = []
    for row in cert.independent_verification.schedule.activities:
        prior = original[row.activity.activity_id]
        if prior.activity.duration_s != row.activity.duration_s:
            raise ValueError("certificate duration differs from declared schedule")
        rows.append(
            {
                "activity_id": row.activity.activity_id,
                "start_s": row.start_s,
                "duration_s": row.activity.duration_s,
                "original_start_s": prior.start_s,
            }
        )
    return {
        "certificate_sha256": envelope.certificate_sha256,
        "schedule": rows,
        "scope": "Pre-delivery survey variant. Planar schematic. Decorative geometry omitted.",
        "paths": paths,
        "repair": exact,
        "cut": list(cut.activity_ids),
        "approval": cert.approval,
    }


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
    badge_rgb: tuple[int, int, int] = (22, 163, 74),
) -> np.ndarray:
    canvas = np.full((height, width, 3), (38, 22, 14), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 46, 28, 56, 36
    avail_w = width - pad_l - pad_r
    avail_h = height - pad_t - pad_b
    scale = min(avail_w / SITE_LENGTH_M, avail_h / SITE_WIDTH_M)
    ox = pad_l + (avail_w - SITE_LENGTH_M * scale) / 2.0
    oy = pad_t + (avail_h - SITE_WIDTH_M * scale) / 2.0

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        return int(round(ox + x_m * scale)), int(round(oy + (SITE_WIDTH_M - y_m) * scale))

    cv2.rectangle(canvas, to_px(0.0, SITE_WIDTH_M), to_px(SITE_LENGTH_M, 0.0), (54, 37, 26), -1)
    for gx in range(0, 25, 4):
        cv2.line(canvas, to_px(gx, 0.0), to_px(gx, SITE_WIDTH_M), (72, 52, 38), 1)
    for gy in range(0, 17, 4):
        cv2.line(canvas, to_px(0.0, gy), to_px(SITE_LENGTH_M, gy), (72, 52, 38), 1)

    for obj in build_static_objects() if trajectory is None else ():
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
        elif obj.category == "staging":
            cv2.rectangle(canvas, tl, br, (75, 65, 58), -1)
            cv2.rectangle(canvas, tl, br, (130, 115, 102), 1)
        else:
            cv2.rectangle(canvas, tl, br, (98, 80, 68), -1)
            cv2.rectangle(canvas, tl, br, (168, 148, 134), 1)

    # Distinct Wall A (Amber) and Wall B (Crimson)
    if wall_a and trajectory is None:
        wa = wall_a_object()
        cx, cy, _ = wa.center_m
        sx, sy, _ = wa.size_m
        cv2.rectangle(
            canvas,
            to_px(cx - sx / 2, cy + sy / 2),
            to_px(cx + sx / 2, cy - sy / 2),
            (11, 158, 245),
            -1,
        )
        cv2.rectangle(
            canvas,
            to_px(cx - sx / 2, cy + sy / 2),
            to_px(cx + sx / 2, cy - sy / 2),
            (199, 243, 254),
            1,
        )
    if wall_b and trajectory is None:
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
        cv2.rectangle(
            canvas,
            to_px(cx - sx / 2, cy + sy / 2),
            to_px(cx + sx / 2, cy - sy / 2),
            (226, 226, 254),
            1,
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
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)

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

    # Crisp PIL typography overlay
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    f_title = _font(FONT_BOLD, 20)
    f_sub = _font(FONT_SEMI, 13)
    f_badge = _font(FONT_BOLD, 13)

    draw.text(to_px(11.75, 8.0), "CENTRAL CORE", font=f_sub, fill=(203, 213, 225), anchor="mm")
    draw.text(
        to_px(11.75, 13.0),
        "Corridor A (North)",
        font=f_sub,
        fill=(148, 163, 184),
        anchor="mm",
    )
    draw.text(
        to_px(11.75, 3.0),
        "Corridor B (South)",
        font=f_sub,
        fill=(148, 163, 184),
        anchor="mm",
    )
    draw.text(
        to_px(20.0, 8.0),
        "DELIVERY GOAL",
        font=_font(FONT_BOLD, 11),
        fill=(134, 239, 172),
        anchor="mm",
    )
    if trajectory is None or pose_idx is None:
        draw.text(
            to_px(2.5, 8.0), "SUB-108", font=_font(FONT_BOLD, 11), fill=(15, 23, 42), anchor="mm"
        )
    if wall_a:
        draw.text(
            to_px(12.3, 13.5),
            "WALL A",
            font=_font(FONT_BOLD, 12),
            fill=(252, 211, 77),
            anchor="lm",
        )
    if wall_b:
        draw.text(
            to_px(13.3, 2.5),
            "WALL B",
            font=_font(FONT_BOLD, 12),
            fill=(252, 165, 165),
            anchor="lm",
        )

    if title:
        draw.text((pad_l, 16), title, font=f_title, fill=(248, 250, 252))
    if badge:
        bw, bh = _measure_text(badge, 13, FONT_BOLD)
        bx1 = width - pad_r
        bx0 = bx1 - bw - 22
        draw.rounded_rectangle([bx0, 14, bx1, 42], radius=6, fill=badge_rgb)
        draw.text((bx0 + 11, 28), badge, font=f_badge, fill=(255, 255, 255), anchor="lm")

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def generate_asset_b_overlay(pres_dir: Path) -> None:
    raw_path = pres_dir / "asset_b_cutaway_raw.png"
    if not raw_path.is_file():
        return
    img = cv2.imread(str(raw_path))
    h, w = img.shape[:2]
    cam = CameraViewpoint(
        "cutaway",
        "cutaway",
        (12.0, -10.5, 19.5),
        (12.0, 8.0, 0.5),
        width_px=w,
        height_px=h,
        fov_horizontal_deg=48.0,
    )
    w2c, _, _ = cam.compute_matrices()
    k = np.asarray(cam.intrinsics_matrix(), dtype=np.float64)
    w2c_np = np.asarray(w2c, dtype=np.float64)

    def proj(x: float, y: float, z: float) -> tuple[int, int]:
        pt = w2c_np @ np.array([x, y, z, 1.0])
        px = k @ pt[:3]
        return int(round(px[0] / px[2])), int(round(px[1] / px[2]))

    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    # Project planned Wall A (Amber) and Wall B (Crimson) footprints on the cutaway
    for poly_pts, line_col, _label_txt, _lx_off in (
        (
            ((11.5, 10.75, 0.05), (11.85, 10.75, 0.05), (11.85, 15.75, 0.05), (11.5, 15.75, 0.05)),
            (245, 158, 11),
            "PLANNED WALL A",
            -120,
        ),
        (
            ((12.5, 0.25, 0.05), (12.85, 0.25, 0.05), (12.85, 5.25, 0.05), (12.5, 5.25, 0.05)),
            (239, 68, 68),
            "PLANNED WALL B",
            -120,
        ),
    ):
        scr = [proj(*p) for p in poly_pts]
        draw.polygon(scr, outline=line_col, width=4)

    f_lbl = _font(FONT_BOLD, 18)
    callouts = [
        ("EQUIPMENT ENTRANCE", (0.4, 8.0, 2.2), (15, 23, 42), (56, 189, 248)),
        ("OFCI SWITCHGEAR (2.4 x 1.2 x 2.2 m)", (2.5, 8.0, 2.3), (15, 23, 42), (56, 189, 248)),
        ("CORRIDOR A (NORTH)", (9.2, 13.0, 0.2), (15, 23, 42), (56, 189, 248)),
        ("PLANNED WALL A", (11.675, 13.25, 2.1), (69, 26, 3), (245, 158, 11)),
        ("CENTRAL CORE", (11.75, 8.0, 2.65), (15, 23, 42), (148, 163, 184)),
        ("CORRIDOR B (SOUTH)", (9.2, 3.0, 0.2), (15, 23, 42), (34, 197, 94)),
        ("PLANNED WALL B", (12.675, 2.75, 2.1), (69, 10, 10), (239, 68, 68)),
        ("INSTALLATION PAD (GOAL)", (20.0, 8.0, 0.4), (6, 78, 59), (34, 197, 94)),
    ]
    for text, xyz, bg_rgb, border_rgb in callouts:
        u, v = proj(*xyz)
        tw, th = _measure_text(text, 18, FONT_BOLD)
        px = max(20, min(w - tw - 48, u - tw // 2))
        py = max(72, min(h - th - 28, v - th - 22))
        draw.ellipse([u - 6, v - 6, u + 6, v + 6], fill=border_rgb)
        _draw_pill_label(draw, text, (px, py), font=f_lbl, bg_rgb=bg_rgb, border_rgb=border_rgb)

    draw.rectangle([0, 0, w, 60], fill=(15, 23, 42))
    draw.text(
        (32, 30),
        "PRESERVE INDUSTRIAL DIGITAL TWIN  |  ARCHITECTURAL CUTAWAY (SYNTHETIC)",
        font=_font(FONT_BOLD, 24),
        fill=(248, 250, 252),
        anchor="lm",
    )
    out = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(pres_dir / "asset_b_cutaway_annotated.png"), out)


def generate_asset_c_collective_blocking(root_dir: Path, paths: dict[str, Any]) -> None:
    pw, ph = 840, 540
    p1 = _render_plan_canvas(
        pw,
        ph,
        wall_a=False,
        wall_b=False,
        trajectory=paths[""]["poses"],
        title="Counterfactual | Neither partition",
        badge="VERIFIED FEASIBLE",
        badge_rgb=(22, 163, 74),
    )
    p2 = _render_plan_canvas(
        pw,
        ph,
        wall_a=True,
        wall_b=False,
        trajectory=paths["act_wall_a"]["poses"],
        title="Counterfactual | Wall A only",
        badge="VERIFIED FEASIBLE",
        badge_rgb=(22, 163, 74),
    )
    p3 = _render_plan_canvas(
        pw,
        ph,
        wall_a=False,
        wall_b=True,
        trajectory=paths["act_wall_b"]["poses"],
        title="Counterfactual | Wall B only",
        badge="VERIFIED FEASIBLE",
        badge_rgb=(22, 163, 74),
    )
    p4 = _render_plan_canvas(
        pw,
        ph,
        wall_a=True,
        wall_b=True,
        trajectory=None,
        title="Forecast | Wall A and Wall B",
        badge="CERTIFIED INFEASIBLE",
        badge_rgb=(220, 38, 38),
    )

    grid = np.vstack((np.hstack((p1, p2)), np.hstack((p3, p4))))
    header = np.full((72, grid.shape[1], 3), (30, 16, 10), dtype=np.uint8)
    _draw_text(
        header,
        "PRESERVE  |  Collective blocking | verified poses in the pre-delivery survey",
        (36, 36),
        size=26,
        anchor="lm",
    )
    cv2.imwrite(
        str(root_dir / "presentation" / "asset_c_collective_blocking.png"),
        np.vstack((header, grid)),
    )


def generate_asset_d_active_perception(
    root_dir: Path, observations: Path, report: dict[str, Any]
) -> None:
    p5 = observations / "scene_05_occluded_observation" / "cam_04_occluded_viewpoint" / "rgb.png"
    p6 = observations / "scene_06_resolving_observation" / "cam_05_resolving_viewpoint" / "rgb.png"
    img5 = cv2.imread(str(p5))
    img6 = cv2.imread(str(p6))
    if img5 is None or img6 is None:
        return
    img5 = cv2.fastNlMeansDenoisingColored(
        img5, None, h=3.0, hColor=3.0, templateWindowSize=7, searchWindowSize=21
    )
    img6 = cv2.fastNlMeansDenoisingColored(
        img6, None, h=3.0, hColor=3.0, templateWindowSize=7, searchWindowSize=21
    )

    w, h = 800, 450
    r5 = cv2.resize(img5, (w, h))
    r6 = cv2.resize(img6, (w, h))

    def annotate(
        bgr: np.ndarray, line1: str, line2: str, bg: tuple[int, int, int], bdr: tuple[int, int, int]
    ) -> np.ndarray:
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil)
        dr.rounded_rectangle([16, h - 84, w - 16, h - 14], radius=8, fill=bg, outline=bdr, width=2)
        dr.text((32, h - 68), line1, font=_font(FONT_BOLD, 17), fill=(248, 250, 252))
        dr.text((32, h - 42), line2, font=_font(FONT_SEMI, 15), fill=(226, 232, 240))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    predictions = report["corrected_sensor_replay"]["predictions"]["conditional_flat_projection"]
    before = predictions["scene_05_occluded_observation"]["result"]["verdict"]
    after = predictions["scene_06_resolving_observation"]["result"]["verdict"]
    r5 = annotate(
        r5,
        "Scene 05 (cam_04) · Calibrated synthetic RGB (display copy)",
        f"Scene replay with conditional flat support: {before}",
        (69, 26, 3),
        (245, 158, 11),
    )
    r6 = annotate(
        r6,
        "Scene 06 (cam_05) · Calibrated synthetic RGB (display copy)",
        f"Full scene replay with conditional flat support: {after}",
        (69, 10, 10),
        (239, 68, 68),
    )

    body = np.hstack((r5, np.full((h, 16, 3), (30, 16, 10), dtype=np.uint8), r6))
    header = np.full((68, body.shape[1], 3), (30, 16, 10), dtype=np.uint8)
    _draw_text(
        header,
        "PRESERVE  |  Evidence-Gated Active Perception (Synthetic Blender Cycles)",
        (28, 34),
        size=24,
        anchor="lm",
    )
    cv2.imwrite(
        str(root_dir / "presentation" / "asset_d_active_perception.png"),
        np.vstack((header, body)),
    )


def generate_asset_e_schedule_repair(root_dir: Path, report: dict[str, Any]) -> None:
    rows_by_id = {row["activity_id"]: row for row in report["schedule"]}
    w, h = 1480, 640
    canvas = np.full((h, w, 3), (38, 22, 14), dtype=np.uint8)
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    draw.text(
        (40, 36),
        "PRESERVE  |  CP-SAT Schedule Repair (PO-4412 / SUB-108 Synthetic Demonstration)",
        font=_font(FONT_BOLD, 26),
        fill=(248, 250, 252),
        anchor="lm",
    )

    def draw_gantt(y_off: int, title: str, is_rep: bool) -> None:
        draw.rounded_rectangle([32, y_off, w - 32, y_off + 245], radius=10, fill=(30, 41, 59))
        draw.text(
            (52, y_off + 28), title, font=_font(FONT_BOLD, 20), fill=(248, 250, 252), anchor="lm"
        )
        x_start, x_end = 370, w - 330
        for d in range(1, 7):
            xd = int(x_start + (d - 1) / 5.5 * (x_end - x_start))
            draw.line([(xd, y_off + 54), (xd, y_off + 224)], fill=(51, 65, 85), width=1)
            draw.text(
                (xd, y_off + 228),
                f"Day {d}",
                font=_font(FONT_SEMI, 14),
                fill=(148, 163, 184),
                anchor="mm",
            )

        rows = [
            ("Wall A (North Corridor)", "act_wall_a", y_off + 82),
            ("Wall B (South Corridor)", "act_wall_b", y_off + 128),
            ("OFCI Switchgear (SUB-108)", "act_deliver_switchgear", y_off + 174),
        ]
        for label, aid, ry in rows:
            draw.text(
                (52, ry + 11), label, font=_font(FONT_SEMI, 16), fill=(226, 232, 240), anchor="lm"
            )
            b = rows_by_id[aid]
            s_sec = b["start_s"] if is_rep else b["original_start_s"]
            s_day = s_sec / 86400.0
            d_day = b["duration_s"] / 86400.0
            bx0 = int(x_start + s_day / 5.5 * (x_end - x_start))
            bx1 = int(x_start + (s_day + d_day) / 5.5 * (x_end - x_start))
            if aid == "act_deliver_switchgear":
                col = (22, 163, 74) if is_rep else (220, 38, 38)
                txt = "VERIFIED FEASIBLE" if is_rep else "BLOCKED (CUT-SET {Wall A, Wall B})"
            elif aid == "act_wall_a":
                col = (245, 158, 11)
                txt = ""
            else:
                col = (245, 158, 11) if is_rep else (239, 68, 68)
                txt = "DEFERRED AFTER DELIVERY" if is_rep else ""
            draw.rounded_rectangle(
                [bx0, ry - 4, bx1, ry + 24], radius=5, fill=col, outline=(248, 250, 252), width=1
            )
            draw.text(
                (bx1 + 14, ry + 10),
                f"{s_sec:,}–{s_sec + b['duration_s']:,} s  {txt}",
                font=_font(FONT_BOLD, 13),
                fill=(248, 250, 252),
                anchor="lm",
            )

    draw_gantt(78, "Baseline Schedule (PO-4412) — Collective Blocking on Day 5", False)
    draw_gantt(352, "Repaired Schedule — Verified Planar Motion | Human Approval Pending", True)
    cv2.imwrite(
        str(root_dir / "presentation" / "asset_e_schedule_repair.png"),
        cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR),
    )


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
            title=f"Verified poses | pre-delivery survey | schematic ({i + 1}/{len(poses)})",
            badge=f"Certified planar clearance ≥ {math.floor(min_clr * 10000) / 10000:.4f} m",
            badge_rgb=(22, 163, 74),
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
            "-threads",
            "2",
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
        (pres / "asset_b_cutaway_annotated.png", 4.5),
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
                (
                    "scale=1280:720:force_original_aspect_ratio=decrease,"
                    "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=#0f172a,format=yuv420p"
                ),
                "-r",
                "24",
                "-c:v",
                "libx264",
                "-threads",
                "2",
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
                (
                    "scale=1280:720:force_original_aspect_ratio=decrease,"
                    "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=#0f172a,format=yuv420p"
                ),
                "-r",
                "24",
                "-c:v",
                "libx264",
                "-threads",
                "2",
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
            "-threads",
            "2",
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assets = Path(__file__).resolve().parents[1]
    pres_dir = args.output / "presentation"
    pres_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_bytes())
    evidence = presentation_evidence(report)
    for name in ("asset_a_hero.png", "asset_b_cutaway_raw.png"):
        copy2(assets / "presentation" / name, pres_dir / name)
    generate_asset_b_overlay(pres_dir)
    for name in ("asset_a_hero.png", "asset_b_cutaway_raw.png", "asset_b_cutaway_annotated.png"):
        path = pres_dir / name
        img = cv2.imread(str(path))
        header = np.full((52, img.shape[1], 3), (30, 16, 10), dtype=np.uint8)
        _draw_text(
            header,
            "Illustrative architectural render | decorative geometry | no clearance claim",
            (24, 26),
            size=21,
            anchor="lm",
        )
        cv2.imwrite(str(path), np.vstack((header, img)))
    generate_asset_c_collective_blocking(args.output, evidence["paths"])
    generate_asset_d_active_perception(args.output, assets / "observations", report)
    generate_asset_e_schedule_repair(args.output, evidence)
    generate_asset_f_swept_animation(args.output, evidence["repair"])
    generate_asset_g_cinematic(args.output)
    (pres_dir / "presentation-provenance.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Generated reconciled presentation assets in", pres_dir)


if __name__ == "__main__":
    main()
