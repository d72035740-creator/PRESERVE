"""Presentation comparison sheets and contact sheets for PRESERVE synthetic scenes."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .spec import SceneManifest, SceneStateId


def _make_panel_grid(
    items: list[tuple[str, str, tuple[int, int, int], Path]],
    *,
    cols: int,
    title: str,
    output_path: Path,
    panel_w: int = 640,
    panel_h: int = 360,
) -> Path:
    """Assemble a clean multi-panel comparison image from individual RGB renders."""
    pad = 18
    header_h = 52
    caption_h = 44
    rows = (len(items) + cols - 1) // cols
    canvas_w = cols * panel_w + (cols + 1) * pad
    canvas_h = header_h + rows * (panel_h + caption_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 28, 34))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(18, 22, 28))
    draw.text((pad, 18), title, fill=(242, 245, 248))

    for idx, (label, badge_text, badge_color, img_path) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (panel_w + pad)
        y0 = header_h + pad + r * (panel_h + caption_h + pad)

        with Image.open(img_path) as im:
            resized = im.convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, y0))

        cap_y = y0 + panel_h
        draw.rectangle([x0, cap_y, x0 + panel_w, cap_y + caption_h], fill=(34, 40, 48))
        draw.text((x0 + 12, cap_y + 14), label, fill=(235, 240, 245))

        badge_w = 185
        draw.rectangle(
            [x0 + panel_w - badge_w - 8, cap_y + 8, x0 + panel_w - 8, cap_y + caption_h - 8],
            fill=badge_color,
        )
        draw.text((x0 + panel_w - badge_w + 4, cap_y + 14), badge_text, fill=(255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def _badge_for_manifest(m: SceneManifest) -> tuple[str, tuple[int, int, int]]:
    acc = m.scene_state.accessible
    if acc is True:
        return "ACCESSIBLE", (36, 134, 80)
    if acc is False:
        return "BLOCKED", (184, 54, 48)
    return "UNKNOWN (OCCLUDED)", (196, 130, 24)


def generate_presentation_assets(output_dir: Path, manifests: list[SceneManifest]) -> list[Path]:
    """Generate 4-panel, 2-panel occlusion, and 6-state contact sheet PNGs."""
    by_state = {m.scene_state.state_id: m for m in manifests}
    created: list[Path] = []

    four_states = [
        (SceneStateId.BASELINE_ACCESSIBLE, "1. Baseline (Both Corridors Clear)"),
        (SceneStateId.WALL_A_ONLY, "2. Wall A Only (Lower Corridor Open)"),
        (SceneStateId.WALL_B_ONLY, "3. Wall B Only (Upper Corridor Open)"),
        (SceneStateId.WALL_A_AND_B_BLOCKED, "4. Wall A + Wall B (Collective Blocking)"),
    ]
    if all(s in by_state for s, _ in four_states):
        items_4 = [
            (
                label,
                *_badge_for_manifest(by_state[s]),
                output_dir / s.value / by_state[s].artifacts.rgb_image,
            )
            for s, label in four_states
        ]
        created.append(
            _make_panel_grid(
                items_4,
                cols=2,
                title=(
                    "PRESERVE - Collective Blocking Across Two Delivery Corridors "
                    "(Synthetic Blender)"
                ),
                output_path=output_dir / "comparison_4panel.png",
            )
        )

    occ_states = [
        (SceneStateId.OCCLUDED_VIEW_UNKNOWN, "Occluded View: Wall B Hidden Behind Core"),
        (SceneStateId.RESOLVED_ADDITIONAL_VIEW, "Additional View: Lower Corridor Reveals Wall B"),
    ]
    if all(s in by_state for s, _ in occ_states):
        items_2 = [
            (
                label,
                *_badge_for_manifest(by_state[s]),
                output_dir / s.value / by_state[s].artifacts.rgb_image,
            )
            for s, label in occ_states
        ]
        created.append(
            _make_panel_grid(
                items_2,
                cols=2,
                title=(
                    "PRESERVE - Occlusion Uncertainty vs. Additional-View Resolution "
                    "(Synthetic Blender)"
                ),
                output_path=output_dir / "comparison_occlusion_2panel.png",
            )
        )

    all_items = [
        (
            m.scene_state.state_id.value,
            *_badge_for_manifest(m),
            output_dir / m.scene_state.state_id.value / m.artifacts.rgb_image,
        )
        for m in manifests
    ]
    if all_items:
        created.append(
            _make_panel_grid(
                all_items,
                cols=3,
                title="PRESERVE - All 6 Synthetic Construction Scene States",
                output_path=output_dir / "contact_sheet_6states.png",
                panel_w=480,
                panel_h=270,
            )
        )
    return created
