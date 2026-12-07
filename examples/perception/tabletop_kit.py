"""Generate a true-size ArUco sheet and an initial phone-capture configuration."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2

MM_TO_PT = 72 / 25.4
MARKERS = {11: (40, 40), 12: (900, 40), 13: (40, 500), 14: (900, 500)}
SIDE_MM = 60


def _pdf(path: Path) -> None:
    commands = []

    def label(x: float, y: float, value: str, size: float = 10) -> None:
        commands.append(
            f"BT /F1 {size:g} Tf {x * MM_TO_PT:.4f} {y * MM_TO_PT:.4f} Td ({value}) Tj ET"
        )

    def square(x: float, y: float, w: float, h: float) -> str:
        return " ".join(f"{v * MM_TO_PT:.4f}" for v in (x, y, w, h)) + " re"

    label(15, 278, "PRESERVE tabletop calibration - A4 actual size / 100%", 13)
    label(15, 269, "Keep the white margin. Black outer square must measure exactly 60 x 60 mm.")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, (marker, (x, y)) in enumerate(MARKERS.items()):
        sheet_x, sheet_y = 25 + 95 * (i % 2), 163 - 92 * (i // 2)
        image = cv2.aruco.generateImageMarker(dictionary, marker, 6)
        for row, values in enumerate(image):
            for col, value in enumerate(values):
                if not value:
                    commands.append(
                        square(sheet_x + 10 * col, sheet_y + 10 * (5 - row), 10, 10) + " f"
                    )
        label(sheet_x, sheet_y - 7, f"ID {marker} - board lower-left {x}, {y} mm")
        label(sheet_x, sheet_y + 63, "This edge faces board +Y")
    commands.append(square(25, 32, 100, 0.25) + " f")
    for edge in (25, 125):
        commands.append(square(edge - 0.125, 30, 0.25, 4) + " f")
    label(25, 22, "Verify 100 mm between outer tick centers.")
    label(25, 14, "Board coordinates are given in the accompanying protocol.")
    stream = ("\n".join(commands) + "\n").encode("ascii")
    parts = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {210 * MM_TO_PT:.6f} "
            f"{297 * MM_TO_PT:.6f}] /Resources << /Font << /F1 4 0 R >> >> "
            "/Contents 5 0 R >>"
        ).encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, part in enumerate(parts, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode() + part + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(pdf)


def _config(at: datetime) -> dict:
    return {
        "grid": {
            "frame_id": "tabletop-board",
            "origin": {"x_m": 0, "y_m": 0},
            "resolution_m": 0.01,
            "width_cells": 100,
            "height_cells": 60,
        },
        "floor_plane_id": "tabletop-z0",
        "scene_version": "tabletop-static-01",
        "captured_at": at.isoformat(),
        "dictionary": "DICT_4X4_50",
        "synthetic": False,
        "assistance_mode": "automatic",
        "max_holdout_error_m": 0.006,
        "markers": [
            {
                "marker_id": marker,
                "floor_corners_m": [
                    [a / 1000, b / 1000]
                    for a, b in (
                        (x, y + SIDE_MM),
                        (x + SIDE_MM, y + SIDE_MM),
                        (x + SIDE_MM, y),
                        (x, y),
                    )
                ],
            }
            for marker, (x, y) in MARKERS.items()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture-time", type=datetime.fromisoformat)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _pdf(args.output / "tabletop-marker-sheet.pdf")
    if args.capture_time is not None:
        if args.capture_time.utcoffset() is None:
            parser.error("capture time requires an explicit UTC offset")
        (args.output / "capture.json").write_text(
            json.dumps(_config(args.capture_time), indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
