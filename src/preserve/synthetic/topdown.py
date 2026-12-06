"""Top-down metric architectural schematic renderer for synthetic scenes."""

from __future__ import annotations

from math import cos, radians, sin
from pathlib import Path

from PIL import Image, ImageDraw

from .spec import SceneStateSpec


def render_topdown_schematic(spec: SceneStateSpec, output_path: Path) -> Path:
    """Render an annotated 2D top-down schematic PNG for the given SceneStateSpec."""
    width, height = 800, 620
    margin_left, margin_top = 70, 75
    scale = 82.0  # pixels per metre (8m -> 656px, 6m -> 492px)

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        # Site +X right, +Y up -> image +X right, +Y down
        px = int(round(margin_left + x_m * scale))
        py = int(round(margin_top + (6.0 - y_m) * scale))
        return px, py

    img = Image.new("RGB", (width, height), (246, 247, 249))
    draw = ImageDraw.Draw(img, "RGBA")

    # Header banner
    status_label = (
        "ACCESSIBLE"
        if spec.expected_accessible is True
        else ("BLOCKED" if spec.expected_accessible is False else "UNKNOWN (OCCLUDED)")
    )
    banner_color = (
        (36, 128, 78)
        if spec.expected_accessible is True
        else ((182, 54, 48) if spec.expected_accessible is False else (196, 132, 28))
    )
    draw.rectangle([0, 0, width, 54], fill=(28, 34, 42))
    draw.text((18, 12), f"PRESERVE Synthetic Scene: {spec.state_id.value}", fill=(245, 247, 250))
    draw.text((18, 32), spec.description[:88], fill=(185, 194, 206))
    draw.rectangle([width - 210, 10, width - 16, 44], fill=banner_color)
    draw.text((width - 196, 20), status_label, fill=(255, 255, 255))

    # Floor slab background
    fx0, fy1 = to_px(0.0, 0.0)
    fx1, fy0 = to_px(8.0, 6.0)
    draw.rectangle([fx0, fy0, fx1, fy1], fill=(224, 222, 216), outline=(90, 94, 100), width=2)

    # 1m metric grid lines
    for gx in range(1, 8):
        p0, p1 = to_px(float(gx), 0.0), to_px(float(gx), 6.0)
        draw.line([p0, p1], fill=(202, 200, 194), width=1)
    for gy in range(1, 6):
        p0, p1 = to_px(0.0, float(gy)), to_px(8.0, float(gy))
        draw.line([p0, p1], fill=(202, 200, 194), width=1)

    # Corridor labels
    draw.text(to_px(0.3, 5.65), "UPPER CORRIDOR (y: 4.5-6.0m)", fill=(70, 76, 84))
    draw.text(to_px(0.3, 0.45), "LOWER CORRIDOR (y: 0.0-1.5m)", fill=(70, 76, 84))

    # Draw occluded unknown zone if applicable
    if "lower_corridor" in spec.occluded_regions:
        ox0, oy1 = to_px(3.0, 0.0)
        ox1, oy0 = to_px(6.5, 1.5)
        draw.rectangle(
            [ox0, oy0, ox1, oy1],
            fill=(235, 165, 35, 75),
            outline=(196, 128, 20),
            width=2,
        )
        draw.text(to_px(3.35, 1.25), "OCCLUDED / UNKNOWN", fill=(150, 92, 10))

    # Draw objects (excluding floor)
    for obj in spec.objects:
        if obj.category == "floor":
            continue
        x0, y0, _ = obj.bounds_min_m
        x1, y1, _ = obj.bounds_max_m
        px0, py1 = to_px(x0, y0)
        px1, py0 = to_px(x1, y1)
        is_occluded_wall = obj.object_id == "wall_b" and "lower_corridor" in spec.occluded_regions
        fill_alpha = 110 if is_occluded_wall else 230
        fill = (*obj.color_rgb, fill_alpha)
        outline = (160, 90, 20) if is_occluded_wall else (32, 36, 42)
        draw.rectangle([px0, py0, px1, py1], fill=fill, outline=outline, width=2)
        label_ids = {
            "central_divider",
            "switchgear_cabinet",
            "delivery_target",
            "wall_a",
            "wall_b",
        }
        if obj.object_id in label_ids:
            lx, ly = to_px(obj.center_m[0] - 0.35, obj.center_m[1] + 0.12)
            draw.text((lx, ly), obj.object_id, fill=(20, 24, 28))

    # Draw nominal delivery path arrow when accessible
    if spec.expected_accessible is True:
        route_y = 0.75 if spec.corridor_status.get("lower_corridor") == "FREE" else 5.25
        pts = [
            to_px(1.4, 3.0),
            to_px(2.3, route_y),
            to_px(5.7, route_y),
            to_px(6.5, 3.0),
        ]
        draw.line(pts, fill=(36, 138, 82, 200), width=3)

    # Draw camera position & FOV cone
    cx, cy, _ = spec.camera.position_m
    tx, ty, _ = spec.camera.target_m
    c_px = to_px(cx, cy)
    dx, dy = tx - cx, ty - cy
    norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / norm, dy / norm
    half_fov = radians(spec.camera.fov_horizontal_deg / 2.0)
    ray_len = 2.4
    left_dir = (
        ux * cos(half_fov) - uy * sin(half_fov),
        ux * sin(half_fov) + uy * cos(half_fov),
    )
    right_dir = (
        ux * cos(-half_fov) - uy * sin(-half_fov),
        ux * sin(-half_fov) + uy * cos(-half_fov),
    )
    p_left = to_px(cx + ray_len * left_dir[0], cy + ray_len * left_dir[1])
    p_right = to_px(cx + ray_len * right_dir[0], cy + ray_len * right_dir[1])
    draw.polygon([c_px, p_left, p_right], fill=(56, 120, 216, 48), outline=(42, 96, 184, 180))
    draw.ellipse(
        [c_px[0] - 6, c_px[1] - 6, c_px[0] + 6, c_px[1] + 6],
        fill=(42, 96, 184),
        outline=(255, 255, 255),
    )
    draw.text((c_px[0] + 10, c_px[1] - 6), spec.camera.camera_id, fill=(32, 72, 146))

    # Footer coordinate note
    draw.text(
        (margin_left, height - 28),
        "Site Frame (Z-up, SI metres): Floor 8.0m x 6.0m | Grid = 1.0m",
        fill=(84, 90, 98),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path
