"""Independently audit the physical replay's compact schedule and straight sweep."""

import argparse
import json
from pathlib import Path


def audit(demo: dict) -> dict:
    completed = {
        event["step"]: event["response"] for event in demo["trace"] if event["event"] == "completed"
    }
    decision = demo["decision"]
    assert decision["status"] == "pending_approval" and decision["approval"] == "pending"
    repair = completed[decision["repair_step"]]
    verification = completed[decision["verification_step"]]
    world = completed[f"view-{decision['observations']}:fusion"]["world"]
    grid = world["occupancy"]
    schedule = demo["job"]["schedule"]
    candidate = repair["outcome"]["plan"]["candidate"]
    assert verification["report"]["schedule"] == candidate
    entries = {e["activity"]["activity_id"]: e for e in schedule["activities"]}
    changed = {e["activity"]["activity_id"]: e for e in candidate["activities"]}
    assert entries["delivery"] == changed["delivery"]
    barrier_finished = entries["barrier"]["activity"]["duration_s"]
    delivery_start = entries["delivery"]["start_s"]
    delivery_end = delivery_start + entries["delivery"]["activity"]["duration_s"]
    baseline_end = max(e["start_s"] + e["activity"]["duration_s"] for e in entries.values())

    # For this fixture the wall spans the entire workspace y-range and separates start and goal.
    # Moving the wall's completion strictly into transport is outside the encoded static policy.
    hull = entries["barrier"]["activity"]["completion_effects"][0]["footprint"]["exterior"]
    y0 = grid["origin"]["y_m"]
    y1 = y0 + grid["height_cells"] * grid["resolution_m"]
    assert min(p["y_m"] for p in hull) <= y0 < y1 <= max(p["y_m"] for p in hull)
    independent_cases = []
    for start in range(entries["barrier"]["activity"]["latest_finish_s"] - barrier_finished + 1):
        finish = start + barrier_finished
        if finish <= delivery_start:
            verdict = "closed_crosscut"
        elif finish < delivery_end:
            verdict = "unresolved_mid_transport_change"
        else:
            verdict = "static_open"
        cost = abs(start - entries["barrier"]["start_s"]) + max(0, finish - baseline_end)
        independent_cases.append(
            {"start_s": start, "finish_s": finish, "status": verdict, "cost": cost}
        )
    winner = min(
        (case for case in independent_cases if case["status"] == "static_open"),
        key=lambda case: case["cost"],
    )
    assert changed["barrier"]["start_s"] == winner["start_s"]
    assert repair["objective"]["weighted_total"] == winner["cost"]
    unresolved_lower = [
        c
        for c in independent_cases
        if c["status"] == "unresolved_mid_transport_change" and c["cost"] < winner["cost"]
    ]

    # Reference AABB sweep covers the entire straight, constant-yaw witness in this fixture.
    # It is derived independently of planner code and conservative for this axis-aligned body.
    op = demo["job"]["operations"][0]
    points = op["equipment"]["footprint"]["exterior"]
    trajectory = verification["report"]["results"][0]["trajectory"]["poses"]
    start, goal = op["start"]["position"], op["goal"]["position"]
    assert start["y_m"] == goal["y_m"] and all(
        p["yaw_rad"] == 0 and p["position"]["y_m"] == start["y_m"] for p in trajectory
    )
    xs = [p["position"]["x_m"] for p in trajectory]
    assert xs[0] == start["x_m"] and xs[-1] == goal["x_m"]
    swept = (
        min(xs) + min(p["x_m"] for p in points),
        start["y_m"] + min(p["y_m"] for p in points),
        max(xs) + max(p["x_m"] for p in points),
        start["y_m"] + max(p["y_m"] for p in points),
    )
    assert start["x_m"] < min(p["x_m"] for p in hull) < max(p["x_m"] for p in hull) < goal["x_m"]
    x0 = grid["origin"]["x_m"]
    res = grid["resolution_m"]
    assert x0 < swept[0] < swept[2] < x0 + res * grid["width_cells"]
    assert y0 < swept[1] < swept[3] < y1
    checked_cells = 0
    for row, values in enumerate(grid["cells"]):
        for col, state in enumerate(values):
            if (
                x0 + col * res <= swept[2]
                and x0 + (col + 1) * res >= swept[0]
                and y0 + row * res <= swept[3]
                and y0 + (row + 1) * res >= swept[1]
            ):
                assert state == "FREE"
                checked_cells += 1
    assert checked_cells
    return {
        "run_id": decision["run_id"],
        "world_revision": world["version"],
        "baseline_obstructed_by_crosscut": True,
        "enumerated_integer_barrier_starts": independent_cases,
        "candidate_matches_minimum_static_interval_cost": True,
        "minimum_static_interval_cost": winner["cost"],
        "lower_cost_mid_transport_cases_remain_unresolved": unresolved_lower,
        "straight_swept_bounds_m": swept,
        "all_intersected_cells_free": True,
        "intersected_cells": checked_cells,
        "approval": decision["approval"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [audit(json.loads(path.read_bytes())) for path in args.trace]
    args.output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
