"""Smoke test switching across all 8 PRESERVE Command Center workspaces."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_all_eight_command_center_workspaces_render_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    workspaces = (
        "Overview",
        "Spatial Intelligence",
        "Future Accessibility",
        "Active Perception",
        "Schedule Repair",
        "Physical Verification",
        "Evidence & Review",
        "Scientific Results",
    )
    for name in workspaces:
        at.sidebar.radio[0].set_value(name).run()
        assert not at.exception, f"Workspace {name!r} raised {at.exception}"
