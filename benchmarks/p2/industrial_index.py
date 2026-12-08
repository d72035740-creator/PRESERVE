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


def operational_index(frozen_bytes: bytes, expected_sha256: str) -> tuple[dict, dict]:
    actual = sha256(frozen_bytes).hexdigest()
    if actual != expected_sha256:
        raise ValueError("independent industrial freeze digest mismatch")
    source = json.loads(frozen_bytes)
    environment_keys = {key: f"site-{i:03d}" for i, key in enumerate(source["environments"])}
    scenarios = []
    private_map = {}
    for index, scenario in enumerate(source["scenarios"]):
        alias = f"case-{index:03d}"
        initial, offers = scenario["initial_camera_ids"], scenario["candidate_camera_ids"]
        cameras = {key: f"view-{i:03d}" for i, key in enumerate(dict.fromkeys([*initial, *offers]))}
        private_map[alias] = {
            "scenario": scenario["scenario_id"],
            "environment": scenario["env_id"],
            "cameras": {opaque: original for original, opaque in cameras.items()},
        }
        scenarios.append(
            {
                "scenario_id": alias,
                "environment_id": environment_keys[scenario["env_id"]],
                "initial_camera_ids": [cameras[key] for key in initial],
                "candidate_camera_ids": [cameras[key] for key in offers],
                "activities": [
                    {key: activity[key] for key in _ACTIVITY if key in activity}
                    for activity in scenario.get("activities", [])
                ],
            }
        )
    return {
        "benchmark_id": source["benchmark_id"],
        "frozen_sha256": actual,
        "environments": {
            environment_keys[key]: {field: environment[field] for field in _ENVIRONMENT}
            for key, environment in source["environments"].items()
        },
        "scenarios": scenarios,
    }, private_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("private_mapping", type=Path)
    args = parser.parse_args()
    index, private_map = operational_index(args.frozen.read_bytes(), args.sha256)
    args.private_mapping.write_text(json.dumps(private_map, indent=2) + "\n")
    args.output.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
