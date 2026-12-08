"""Create a label-free input index from a SHA-256 pinned industrial freeze."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

_ENVIRONMENT = (
    "size_m",
    "grid_resolution_m",
    "equipment_id",
    "equipment_size_m",
    "start_pose",
    "goal_pose",
)
_SCENARIO = ("scenario_id", "env_id", "initial_camera_ids", "candidate_camera_ids")
_ACTIVITY = (
    "activity_id",
    "name",
    "start_s",
    "duration_s",
    "earliest_start_s",
    "latest_finish_s",
    "reschedule_penalty_per_s",
    "obstacle_id",
)


def operational_index(frozen_bytes: bytes, expected_sha256: str) -> dict:
    actual = sha256(frozen_bytes).hexdigest()
    if actual != expected_sha256:
        raise ValueError("independent industrial freeze digest mismatch")
    source = json.loads(frozen_bytes)
    return {
        "benchmark_id": source["benchmark_id"],
        "frozen_sha256": actual,
        "environments": {
            key: {field: environment[field] for field in _ENVIRONMENT}
            for key, environment in source["environments"].items()
        },
        "scenarios": [
            {
                **{key: scenario[key] for key in _SCENARIO},
                "activities": [
                    {key: activity[key] for key in _ACTIVITY if key in activity}
                    for activity in scenario.get("activities", [])
                ],
            }
            for scenario in source["scenarios"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = operational_index(args.frozen.read_bytes(), args.sha256)
    args.output.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
