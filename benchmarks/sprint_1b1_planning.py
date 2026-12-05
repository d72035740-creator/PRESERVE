"""Measure the alternative-route case with fresh and reused planner instances."""

import argparse
import cProfile
import platform
from pstats import Stats
from statistics import median

import shapely
from planning.scenarios import scenarios

from preserve.planning import LatticeMotionPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    case = next(c for c in scenarios() if c.name == "alternative routes")
    print(
        f"Python {platform.python_version()} | Shapely {shapely.__version__} | "
        f"GEOS {shapely.geos_version_string} | {platform.machine()} | {args.repeats} repeats"
    )

    def assess(planner: LatticeMotionPlanner):
        assessment = planner.assess_detailed(case.motion, timeout_s=60)
        assert assessment.result.verdict == case.verdict
        return assessment

    cold = [assess(LatticeMotionPlanner()) for _ in range(args.repeats)]
    planner = LatticeMotionPlanner()
    prime = assess(planner)
    warm = [assess(planner) for _ in range(args.repeats)]
    assert all(run.result == prime.result for run in (*cold, *warm))
    for name, runs in (("cold", cold), ("warm", warm)):
        representative = runs[0].conservative
        counts = (
            f"{representative.expanded}/{representative.checked_edges}"
            if representative is not None
            else "-"
        )
        hits = sum(getattr(run, "cache_hit", False) for run in runs)
        print(
            f"{name}: {median(run.elapsed_s for run in runs) * 1_000:.3f} ms median | "
            f"{counts} expansions/edge checks (first run) | {hits} cache hits"
        )

    if args.profile:
        planner = LatticeMotionPlanner()
        with cProfile.Profile() as profiler:
            run = assess(planner)
        print(f"profiled cold: {run.elapsed_s:.3f} s")
        Stats(profiler).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
