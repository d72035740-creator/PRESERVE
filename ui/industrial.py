"""Show the measured observation-only industrial protocol run in the command center."""

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

from preserve.industrial.evidence import bound_context
from preserve.industrial.observations import observation_folder, sha
from preserve.project.certificate import SealedCertificate
from preserve.project.context import canonical_sha


def _certificate(payload: dict[str, Any]) -> SealedCertificate:
    result = SealedCertificate.model_validate_json(json.dumps(payload))
    if canonical_sha(result.certificate) != result.certificate_sha256:
        raise ValueError("certificate digest mismatch")
    return result


def render_industrial() -> None:
    report = Path(os.environ["PRESERVE_INDUSTRIAL_REPORT"])
    try:
        data = json.loads(report.read_bytes())
        episodes = data["episodes"]
        if not episodes:
            raise ValueError("report has no recorded outcomes")
        episode = st.selectbox(
            "Recorded policy replay",
            episodes,
            format_func=lambda item: f"{item['initial']} · {item['policy']}",
        )
        assert episode is not None
        first = _certificate(episode["before"]).certificate
        final_envelope = _certificate(episode["after"])
        final = final_envelope.certificate
        source_schedule = bound_context(data, final_envelope).schedule
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Unable to load the measured industrial run: {exc}")
        return

    st.header("Industrial switchgear delivery · PO-4412 / SUB-108")
    st.caption(data["site_variant"] + " Calibrated synthetic observations. Local MCP stdio.")
    metrics = st.columns(3)
    metrics[0].metric("Initial decision", first.status.replace("_", " ").title())
    metrics[1].metric("Final decision", final.status.replace("_", " ").title())
    metrics[2].metric("MCP calls", len(data["trace"]))
    observation_root = os.getenv("PRESERVE_INDUSTRIAL_OBSERVATIONS")
    if observation_root:
        columns = st.columns(max(1, len(final.observations)))
        for col, item in zip(columns, final.observations, strict=False):
            scene, name = item.observation_id.rsplit("__", 1)
            try:
                path = observation_folder(Path(observation_root), scene, name) / "rgb.png"
                rgb = path.read_bytes()
                if sha(rgb) != item.rgb_sha256:
                    raise ValueError("image digest mismatch")
                col.image(rgb, caption=name)
            except (OSError, ValueError) as exc:
                col.warning(f"Cannot display the acquired frame: {exc}")

    schedule = final.independent_verification
    if final.approval == "pending" and schedule is not None:
        st.success("Independent verification passed. Human approval is pending.")
        original = {item.activity.activity_id: item.start_s for item in source_schedule.activities}
        st.table(
            [
                {
                    "Activity": entry.activity.name,
                    "Baseline start (s)": original[entry.activity.activity_id],
                    "Candidate start (s)": entry.start_s,
                    "Shift (s)": entry.start_s - original[entry.activity.activity_id],
                }
                for entry in schedule.schedule.activities
            ]
        )
        if final.minimum_clearance_m is not None:
            st.caption(f"Planar swept clearance lower bound: {final.minimum_clearance_m:.4f} m.")
    else:
        st.warning(final.rationale)

    if final.access_debt:
        st.subheader("Minimal collective blocking")
        for cut in final.access_debt.cut_sets:
            st.write(f"{' + '.join(cut.activity_ids)} · {len(cut.proper_subset_checks)} witnesses")
    st.subheader("One-view acquisition comparison")
    st.table(
        [
            {
                "Policy": name,
                "Verified repairs": stats["resolved"],
                "Paired episodes": stats["episodes"],
            }
            for name, stats in data["summary"].items()
        ]
    )
    native = data.get("corrected_sensor_replay")
    if native:
        st.subheader("Corrected industrial scenarios")
        st.caption(native["support_scope"])
        prediction = native["predictions"]
        st.table(
            [
                {
                    "Scene": scene,
                    "Slab-height model": evidence["result"]["verdict"],
                    "Conditional flat projection": prediction["conditional_flat_projection"][scene][
                        "result"
                    ]["verdict"],
                }
                for scene, evidence in sorted(prediction["strict_slab"].items())
            ]
        )
        with st.expander("Native equal-budget acquisition"):
            st.table(
                [
                    {
                        "Policy": name,
                        "Camera selected": row.get("selected", "None"),
                        "Acquisitions": row["actual_acquisitions"],
                        "Observed bottleneck cell states": str(
                            row.get("bottleneck_cells_after", {})
                        ),
                    }
                    for name, row in native["paired_acquisitions"].items()
                ]
            )
    archviz = os.getenv("PRESERVE_INDUSTRIAL_ARCHVIZ")
    if archviz and Path(archviz).is_file():
        with st.expander("Illustrative architectural visualization"):
            st.image(
                archviz,
                caption="Decorative geometry. Certified clearance comes from the planar replay.",
            )
    with st.expander("Selected evidence and model assumptions"):
        st.json({"rankings": episode["rankings"], "assumptions": episode["model_assumptions"]})
    st.download_button(
        "Download decision certificate",
        final_envelope.model_dump_json(indent=2),
        file_name="po4412-decision-certificate.json",
        mime="application/json",
    )
    st.caption("Certificate SHA-256 " + final_envelope.certificate_sha256)
