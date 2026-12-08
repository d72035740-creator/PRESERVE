"""Regression tests for demonstration bundle/SQLite lifecycle and KeyError prevention."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_competition_demo import run_demo, validate_demo_bundle


def test_isolated_output_dir_prevents_stale_sqlite_keyerror(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    bundle_a = run_demo(output_dir=dir_a)
    bundle_b = run_demo(output_dir=dir_b)

    ok_a, msg_a = validate_demo_bundle(bundle_a)
    ok_b, msg_b = validate_demo_bundle(bundle_b)
    assert ok_a, msg_a
    assert ok_b, msg_b

    # Simulate the original KeyError: bundle_a pointing to bundle_b's SQLite DB
    mismatched = json.loads(json.dumps(bundle_a))
    mismatched["synthetic_p2_demo"]["database_path"] = bundle_b["synthetic_p2_demo"][
        "database_path"
    ]
    ok_bad, msg_bad = validate_demo_bundle(mismatched)
    assert not ok_bad
    assert "integrity" in msg_bad.lower() or "unavailable" in msg_bad.lower()

    # Corrupted digest or missing DB fails gracefully without uncaught KeyError
    missing_db = json.loads(json.dumps(bundle_a))
    missing_db["synthetic_p2_demo"]["database_path"] = str(tmp_path / "missing.sqlite")
    ok_miss, _ = validate_demo_bundle(missing_db)
    assert not ok_miss
