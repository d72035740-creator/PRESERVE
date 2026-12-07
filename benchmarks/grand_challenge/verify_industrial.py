"""Audit the published industrial trace and independently bound the crew-order objective."""

import argparse
import json
from pathlib import Path
from typing import Any

from preserve.project.certificate import SealedCertificate
from preserve.project.context import canonical_sha


def audit(report: dict[str, Any]) -> dict[str, Any]:
    original = report["project"]["schedule"]["activities"]
    entries = {activity["activity"]["activity_id"]: activity for activity in original}
    a, b, d = (entries[key] for key in ("act_wall_a", "act_wall_b", "act_deliver_switchgear"))
    assert a["start_s"] + a["activity"]["duration_s"] <= d["start_s"]
    assert set(report["project"]["settings"]["fixed_activity_ids"]) == {
        "act_wall_a",
        "act_deliver_switchgear",
    }
    assert report["project"]["settings"]["resources"] == [
        {
            "capacity": 1,
            "demands": {name: 1 for name in entries},
        }
    ]
    end = d["start_s"] + d["activity"]["duration_s"]
    original_end = max(x["start_s"] + x["activity"]["duration_s"] for x in entries.values())
    shift = end - b["start_s"]
    extension = max(0, end + b["activity"]["duration_s"] - original_end)
    independent_minimum = extension + shift * b["activity"]["reschedule_penalty_per_s"]
    audited = []
    for item in report["episodes"]:
        certificates = [
            SealedCertificate.model_validate_json(json.dumps(item[name]))
            for name in ("before", "after")
        ]
        for certificate in certificates:
            assert canonical_sha(certificate.certificate) == certificate.certificate_sha256
        first, final = (envelope.certificate for envelope in certificates)
        if final.approval != "pending":
            continue
        assert first.status == "awaiting_evidence"
        assert first.world_version is not None and final.world_version == first.world_version + 1
        assert final.access_debt is not None
        (cut,) = final.access_debt.cut_sets
        assert set(cut.activity_ids) == {"act_wall_a", "act_wall_b"}
        assert len(cut.proper_subset_checks) == 3
        assert final.independent_verification is not None
        candidate = final.independent_verification.schedule
        selected = {x.activity.activity_id: x.start_s for x in candidate.activities}
        # Both partitions installed at the fixed milestone constitute the observed
        # cut. With wall A fixed and one crew, B cannot overlap the delivery.
        # Starting B at the delivery endpoint minimizes both nondecreasing terms.
        assert selected == {
            "act_wall_a": a["start_s"],
            "act_wall_b": end,
            "act_deliver_switchgear": d["start_s"],
        }
        assert final.objective and final.objective["weighted_total"] == independent_minimum
        verified = item["separate_protocol_verification"]
        assert verified["all_feasible"]
        assert verified["report"]["schedule"] == candidate.model_dump(mode="json")
        audited.append(
            {
                "initial": item["initial"],
                "selected": item["selected"],
                "policy": item["policy"],
                "proper_subset_witnesses": len(cut.proper_subset_checks),
                "clearance_lower_bound_m": final.minimum_clearance_m,
                "certificate_sha256": certificates[1].certificate_sha256,
            }
        )
    if not audited:
        raise RuntimeError("recorded industrial run contains no independently audited repair")
    return {
        "certificate_integrity": True,
        "encoded_objective_lower_bound": independent_minimum,
        "wall_b_first_permitted_post_delivery_start_s": end,
        "verified": audited,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.report.read_bytes()))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
