"""Run with PYTHONPATH=tests python benchmarks/sprint_1b_planning.py."""

import argparse
import platform
from statistics import median
from time import perf_counter

import shapely
from planning.scenarios import rotation_collision, scenarios, trajectory, tunneling

from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(
        f"Python {platform.python_version()} | Shapely {shapely.__version__} | "
        f"GEOS {shapely.geos_version_string} | {platform.machine()} | {args.repeats} repeats"
    )
    print("Planner case | reason | median ms | conservative expansions/edges | optimistic")
    planner = LatticeMotionPlanner()
    for case in scenarios():
        runs = [
            planner.assess_detailed(case.motion, timeout_s=case.timeout_s)
            for _ in range(args.repeats)
        ]
        for run in runs:
            assert (run.result.verdict, run.result.reason) == (case.verdict, case.reason)
        sample = runs[0]
        conservative = sample.conservative
        optimistic = sample.optimistic
        primary = f"{conservative.expanded}/{conservative.checked_edges}" if conservative else "-"
        alternate = f"{optimistic.expanded}/{optimistic.checked_edges}" if optimistic else "-"
        print(
            f"{case.name} | {sample.result.reason.value} | "
            f"{median(run.elapsed_s for run in runs) * 1000:.3f} | {primary} | {alternate}"
        )
    verifier = SweptMotionVerifier()
    print("Independent verifier case | decision | median ms")
    for make_query in (rotation_collision, tunneling):
        motion = make_query()
        candidate = trajectory(motion)
        samples = []
        for _ in range(args.repeats):
            start = perf_counter()
            report = verifier.verify(motion, candidate)
            samples.append(perf_counter() - start)
            assert not report.swept_motion_verified
        print(f"{make_query.__name__} | rejected | {median(samples) * 1000:.3f}")


if __name__ == "__main__":
    main()
