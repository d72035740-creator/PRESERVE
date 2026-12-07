"""Kill the physical replay client after MCP verification and before its durable commit."""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from examples.physical_challenge import job_for_capture, run
from preserve.ai.checkpoint_agent import AgentJournal
from preserve.mcp.physical import PhysicalInput

RUN_ID = "physical-crash-recovery"
CANDIDATE_STEP = "view-2:candidate"


def _capture(inputs: Path, view: str) -> PhysicalInput:
    return PhysicalInput.model_validate_json((inputs / f"Motorcycle-view-{view}.json").read_bytes())


def _kill_after_verification(name: str, response: dict[str, Any]) -> None:
    if name == "verify_schedule" and response["all_feasible"]:
        contexts = response["report"]["results"]
        print(
            json.dumps(
                {"observed_response": name, "all_feasible": True, "operation_count": len(contexts)}
            ),
            flush=True,
        )
        # This callback runs after protocol/schema validation and before journal publication.
        os.kill(os.getpid(), signal.SIGKILL)


async def _worker(args: argparse.Namespace) -> None:
    job = job_for_capture(_capture(args.inputs, "0"), RUN_ID)
    view = {"initial": "1", "interrupt": "0", "resubmit": "0"}.get(args.worker)
    observation = _capture(args.inputs, view) if view is not None else None
    decision = await run(
        job,
        observation,
        args.inputs,
        args.checkpoint,
        args.output / "recovery.sqlite",
        args.output / f"{args.worker}.json",
        on_response=_kill_after_verification if args.worker == "interrupt" else None,
    )
    print(decision.model_dump_json(), flush=True)


def _invoke(args: argparse.Namespace, phase: str) -> tuple[int, str, float]:
    command = [
        sys.executable,
        "-m",
        "benchmarks.grand_challenge.crash_recovery",
        "--inputs",
        str(args.inputs),
        "--checkpoint",
        str(args.checkpoint),
        "--output",
        str(args.output),
        "--worker",
        phase,
    ]
    with subprocess.Popen(
        command, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as worker:
        started = perf_counter()
        try:
            stdout, stderr = worker.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.communicate()
            raise
    (args.output / f"{phase}.process.log").write_text(stderr, encoding="utf-8")
    return worker.returncode, stdout.strip(), perf_counter() - started


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    database = args.output / "recovery.sqlite"
    if database.exists():
        raise FileExistsError("use a fresh recovery output directory")
    journal = AgentJournal(database)
    initial_code, initial_out, initial_s = _invoke(args, "initial")
    _require(initial_code == 0, "initial physical replay failed")
    initial_decision = json.loads(initial_out)
    _require(initial_decision["status"] == "awaiting_evidence", "expected second-view request")

    interrupted_code, interrupted_out, interrupted_s = _invoke(args, "interrupt")
    _require(interrupted_code == -signal.SIGKILL, "worker did not exit with SIGKILL")
    response_marker = json.loads(interrupted_out)
    _require(response_marker["all_feasible"] is True, "candidate MCP response was not observed")
    interrupted = journal.snapshot(RUN_ID)
    steps = [e for e in interrupted["trace"] if e["step"] == CANDIDATE_STEP]
    _require([e["event"] for e in steps] == ["started"], "unexpected candidate commit before kill")
    _require(
        all(e.get("status") != "pending_approval" for e in interrupted["trace"]),
        "interrupted run published approval status",
    )
    (args.output / "interrupted-journal.json").write_text(
        json.dumps(interrupted, indent=2) + "\n", encoding="utf-8"
    )

    resumed_code, resumed_out, resumed_s = _invoke(args, "resume")
    _require(resumed_code == 0, "resumed physical replay failed")
    resumed_decision = json.loads(resumed_out)
    _require(
        resumed_decision["status"] == "pending_approval", "candidate was not verified on resume"
    )
    resumed = journal.snapshot(RUN_ID)
    new_steps = resumed["trace"][len(interrupted["trace"]) :]
    _require(
        [(e["step"], e["event"]) for e in new_steps if e["event"] != "decision"]
        == [(CANDIDATE_STEP, "started"), (CANDIDATE_STEP, "completed")],
        "resume repeated a committed call or skipped candidate verification",
    )
    _require(
        steps[0]["arguments"] == new_steps[0]["arguments"], "retry changed candidate arguments"
    )
    duplicate_code, duplicate_out, duplicate_s = _invoke(args, "resubmit")
    _require(duplicate_code == 0, "duplicate capture resubmission failed")
    _require(json.loads(duplicate_out) == resumed_decision, "duplicate capture changed decision")
    _require(journal.snapshot(RUN_ID) == resumed, "duplicate capture mutated the journal")
    result = {
        "transport": "FastMCP stdio, separate worker processes",
        "initial": {"elapsed_s": initial_s, "exit_code": initial_code, **initial_decision},
        "interruption": {
            "elapsed_s": interrupted_s,
            "exit_code": interrupted_code,
            "signal": signal.SIGKILL.name,
            "response_received_before_checkpoint": response_marker,
            "pending_approval_published_before_kill": False,
        },
        "resume": {
            "elapsed_s": resumed_s,
            "exit_code": resumed_code,
            "new_mcp_calls": [e["tool"] for e in new_steps if e["event"] == "started"],
            "replayed_exact_candidate_arguments": True,
            **resumed_decision,
        },
        "duplicate_capture": {
            "elapsed_s": duplicate_s,
            "exit_code": duplicate_code,
            "decision_retained": True,
            "journal_unchanged": True,
        },
    }
    rendered = json.dumps(result, indent=2) + "\n"
    (args.output / "recovery-result.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--worker", choices=("initial", "interrupt", "resume", "resubmit"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.worker is None:
        _run(args)
    else:
        asyncio.run(_worker(args))


if __name__ == "__main__":
    main()
