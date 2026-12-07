"""Score completed sensor-only predictions against the supplier's development labels."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any


def evaluate(predictions: Path, labels: Path) -> dict[str, Any]:
    prediction_bytes = predictions.read_bytes()
    report = json.loads(prediction_bytes)
    labels_bytes = labels.read_bytes()
    scenarios = json.loads(labels_bytes)["scenarios"]
    modes = report["predictions"]
    rows = []
    for item in scenarios:
        scene = item["scene_id"]
        expected = item["expected_outcome"]
        outcomes = {name: result[scene]["result"]["verdict"] for name, result in modes.items()}
        rows.append({"scene": scene, "development_label": expected, **outcomes})
    return {
        "prediction_sha256": sha256(prediction_bytes).hexdigest(),
        "development_labels_sha256": sha256(labels_bytes).hexdigest(),
        "comparison": rows,
        "matches": {
            mode: sum(row[mode] == row["development_label"] for row in rows) for mode in modes
        },
        "support_scope": report["support_scope"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    labels = Path(__file__).resolve().parents[1] / "configs" / "scenarios.json"
    args.output.write_text(json.dumps(evaluate(args.predictions, labels), indent=2) + "\n")


if __name__ == "__main__":
    main()
