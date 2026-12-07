"""Independently audit the compact DC17 repair and constant-yaw rectangular sweep."""

import argparse
import json
from itertools import pairwise, permutations
from pathlib import Path

from shapely.geometry import Polygon, box


def _audit(trace: dict) -> dict:
    before, final = [x["certificate"] for x in trace["certificates"]]
    assert before["status"] == "awaiting_evidence" and final["approval"] == "pending"
    assert final["world_version"] == before["world_version"] + 1
    entries = {
        entry["activity"]["activity_id"]: entry
        for entry in final["independent_verification"]["schedule"]["activities"]
    }
    steps = {item["tool"]: item["response"] for item in trace["trace"]}
    operation = steps["ingest_project_context"]["operations"][0]
    world = steps["ingest_site_observation"]["world"]
    spec = world["occupancy"]
    assert spec["width_cells"] == 14 and spec["height_cells"] == 2
    # For release auditing, independently join measurement snapshots cell by cell.
    samples = [
        item["response"]["observation"]["floor_occupancy"]["cells"]
        for item in trace["trace"]
        if item["tool"] == "ingest_registered_depth"
    ]
    assert len(samples) == 2
    assert all(
        {first, second} <= {"FREE", "UNKNOWN"} and "FREE" in (first, second)
        for a, b in zip(*samples, strict=True)
        for first, second in zip(a, b, strict=True)
    )

    south, north, delivery = "partition-south", "partition-north", "receive-switchgear"
    ids = (south, north, delivery)
    durations = {key: entries[key]["activity"]["duration_s"] for key in ids}
    starts = {south: 0, north: 7200, delivery: 14400}
    penalty = {south: 2, north: 1, delivery: 0}
    release = starts[delivery]
    objective_candidates = []
    # Each crew order that places a partition after delivery has a feasible opening.
    # For this fixture the start costs are nondecreasing after the delivery slot.
    # A single pre-delivery activity can take its original start, without compaction.
    for order in permutations(ids):
        if order[-1] == delivery:
            continue
        when, cursor = {}, 0
        for key in order:
            when[key] = max(cursor, starts[key] if key in (delivery, order[0]) else 0)
            cursor = when[key] + durations[key]
        assert when[delivery] == release
        makespan_delay = max(0, cursor - (release + durations[delivery]))
        movement = sum(abs(when[key] - starts[key]) * penalty[key] for key in ids)
        objective_candidates.append((makespan_delay + movement, order, when))
    optimal, _, optimal_starts = min(objective_candidates)
    assert optimal == final["objective"]["weighted_total"]
    assert optimal_starts == {key: entry["start_s"] for key, entry in entries.items()}

    walls = {}
    for wall in (south, north):
        walls[wall] = Polygon(
            [
                (p["x_m"], p["y_m"])
                for p in entries[wall]["activity"]["completion_effects"][0]["footprint"]["exterior"]
            ]
        )
    whole_workspace = box(0, 0, 28, 4)
    crosscut = walls[south].union(walls[north])
    assert crosscut.covers(box(11.2, 0, 12.8, 4))
    equipment = Polygon(
        [(p["x_m"], p["y_m"]) for p in operation["equipment"]["footprint"]["exterior"]]
    )

    def sweep(witness: dict, installed: set[str]) -> tuple[int, float]:
        poses = witness["trajectory"]["poses"]
        assert poses[0] == operation["start"] and poses[-1] == operation["goal"]
        assert all(p["yaw_rad"] == 0 for p in poses)
        clearance = float("inf")
        for a, b in pairwise(poses):
            x = [pose["position"]["x_m"] for pose in (a, b)]
            y = [pose["position"]["y_m"] for pose in (a, b)]
            x0, y0, x1, y1 = equipment.bounds
            # A rectangle enclosing the entire translated footprint, including diagonal segments.
            swept = box(min(x) + x0, min(y) + y0, max(x) + x1, max(y) + y1)
            assert whole_workspace.contains(swept)
            clearance = min(clearance, swept.distance(whole_workspace.boundary))
            for wall in installed:
                assert swept.disjoint(walls[wall])
                clearance = min(clearance, swept.distance(walls[wall]))
        assert clearance > 0
        return len(poses) - 1, clearance

    (cut,) = final["access_debt"]["cut_sets"]
    checked = {}
    for item in cut["proper_subset_checks"]:
        ids_in_subset = item["applied_activity_ids"]
        checked["+".join(ids_in_subset) or "empty"] = sweep(item["result"], set(ids_in_subset))
    assert len(checked) == 3
    (result,) = final["independent_verification"]["results"]
    steps_checked, clearance = sweep(result, {south})
    return {
        "collective_crosscut": True,
        "proper_subset_checks": checked,
        "candidate_segments": steps_checked,
        "independent_rectangle_clearance_lower_bound_m": clearance,
        "candidate_matches_minimum_encoded_schedule_objective": True,
        "examined_crew_orders": [list(row[1]) for row in objective_candidates],
        "candidate_objective": optimal,
        "approval": final["approval"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = _audit(json.loads(args.trace.read_bytes()))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
