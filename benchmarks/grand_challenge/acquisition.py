"""Paired one-view evaluation with an independent oracle for decision and capture loss."""

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from preserve.active_perception.acquisition import net_acquisition_value


@dataclass(frozen=True)
class Offer:
    name: str
    covers_gate: bool
    area: int
    cost: float
    reliability: float


def evaluate() -> dict:
    rng = random.Random(50417)
    methods = ("availability_aware", "perfect_capture_ablation", "maximum_coverage", "random")
    rows = []
    for case in range(96):
        # Isolated two-state gate schedule. Deferring the barrier is verified in both states.
        # If clear, delivery can use the surveyed aperture without deferring the barrier.
        p_clear = rng.choice((0.25, 0.5, 0.75))
        penalty = rng.choice((8, 12, 24, 36))
        offers = (
            Offer("peek", True, 4, rng.uniform(0.3, 1.2), rng.uniform(0.05, 0.70)),
            Offer("direct", True, 6, rng.uniform(1.3, 6), rng.uniform(0.60, 0.98)),
            Offer("overview", False, 18, rng.uniform(0.5, 2.0), rng.uniform(0.60, 0.95)),
            Offer("defer", False, 0, 0, 0),
        )
        true_gate_clear = rng.random() < p_clear
        # One common outcome per available view, shared by every policy.
        usable = {offer.name: rng.random() < offer.reliability for offer in offers}
        choices = (
            max(
                offers,
                key=lambda o: net_acquisition_value(
                    p_clear * penalty if o.covers_gate else 0.0,
                    o.reliability,
                    o.cost,
                ),
            ),
            max(offers, key=lambda o: (p_clear * penalty if o.covers_gate else 0) - o.cost),
            max(offers, key=lambda o: o.area),
            rng.choice(offers[:-1]),
        )
        results = {}
        for name, offer in zip(methods, choices, strict=True):
            observed_gate = offer.covers_gate and usable[offer.name]
            # Independent action oracle. It has no access to the selection scores.
            moved_barrier = not (observed_gate and true_gate_clear)
            results[name] = {
                "choice": offer.name,
                "resolved": observed_gate,
                "capture_cost": offer.cost,
                "decision_loss": penalty if moved_barrier else 0,
                "total_loss": offer.cost + (penalty if moved_barrier else 0),
                "unsupported_clearance": (not moved_barrier) and not true_gate_clear,
            }
        rows.append(
            {
                "case": case,
                "clear_prior": p_clear,
                "barrier_deferral_cost": penalty,
                "true_gate_clear": true_gate_clear,
                "offer_menu": [asdict(o) for o in offers],
                "usable_outcomes": usable,
                "results": results,
            }
        )
    return {
        "scope": "Synthetic paired one-view decision oracle, no physical reliability calibration.",
        "seed": 50417,
        "trials": len(rows),
        "summary": {
            method: {
                "resolved": sum(row["results"][method]["resolved"] for row in rows),
                "mean_total_loss": sum(row["results"][method]["total_loss"] for row in rows)
                / len(rows),
                "unsupported_clearance": sum(
                    row["results"][method]["unsupported_clearance"] for row in rows
                ),
            }
            for method in methods
        },
        "paired_vs_perfect_capture": {
            "wins": sum(
                row["results"]["availability_aware"]["total_loss"]
                < row["results"]["perfect_capture_ablation"]["total_loss"]
                for row in rows
            ),
            "losses": sum(
                row["results"]["availability_aware"]["total_loss"]
                > row["results"]["perfect_capture_ablation"]["total_loss"]
                for row in rows
            ),
        },
        "trials_detail": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    result = evaluate()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
