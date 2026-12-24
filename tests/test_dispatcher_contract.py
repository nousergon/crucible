"""The dispatcher runs without crucible beside it, so what both must agree on is compared here."""

from __future__ import annotations

import ast
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from crucible import config, keys, replay, runner, weekly
from crucible.dispatcher import contract
from crucible.models import (
    JOB_VALUES,
    TRADER_JOB_VALUES,
    DispatchRecordDocument,
)
from crucible.synthetic import args_synthetic_marker

CRUCIBLE = Path(config.__file__).parent
FRIDAY = "2026-12-18"


@pytest.mark.parametrize(
    ("copied", "owned"),
    [
        (contract.SYSTEM, config.DEFAULT_STACK_NAME),
        (contract.DISPATCH_ROOT, contract.STORE_ROOT + keys.DISPATCH_ROOT),
        (contract.EXIT_RECORD_SUFFIX, keys.DISPATCH_EXIT_SUFFIX),
        (contract.BACKSTOP_ROOT, contract.STORE_ROOT + keys.WEEKLY_BACKSTOP_ROOT),
        (contract.BACKSTOP_EXHAUSTED_NAME, keys.WEEKLY_BACKSTOP_EXHAUSTED_NAME),
        (contract.MAX_ATTEMPTS, runner.MAX_ATTEMPTS),
        (contract.SPOT_INTERRUPTION, runner.SPOT_INTERRUPTION_REASON),
        (contract.WEEKLY_JOB, weekly.ARC_JOB),
        (contract.REPLAY_JOB, replay.REPLAY_JOB),
    ],
)
def test_a_copied_fact_drifted_from_its_owner(copied: object, owned: object) -> None:
    assert copied == owned


def test_a_job_the_dispatcher_treats_apart_was_renamed_or_added() -> None:
    assert set(contract.TRADING_JOBS) <= set(JOB_VALUES)
    by_prefix = {job for job in JOB_VALUES if job.startswith(contract.TRADER_JOB_PREFIX)}
    assert by_prefix == set(TRADER_JOB_VALUES)


def test_the_zip_lacks_a_file_or_imports_something_lambda_does_not_have(tmp_path: Path) -> None:
    shutil.copytree(CRUCIBLE / "dispatcher", tmp_path / "crucible/dispatcher")
    (tmp_path / "boto3.py").write_text("")
    (tmp_path / "botocore").mkdir()
    (tmp_path / "botocore/exceptions.py").write_text("class ClientError(Exception): ...")
    program = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
from dataclasses import fields
import crucible.dispatcher.handler
from crucible.dispatcher.bootstrap import Dispatch, start_up_script
from crucible.dispatcher.context import Settings
for env, job in (("prod", "weekly"), ("staging", "trader.session")):
    for args in ("", "--run-mode replay"):
        settings = Settings(**{{f.name: "x" for f in fields(Settings)}} | {{"ne_env": env}})
        assert start_up_script(settings, Dispatch(job, args, "id", [])).startswith("#!/bin/bash")
"""
    done = subprocess.run(
        # -S: no installed package is reachable, as in the function.
        [sys.executable, "-I", "-S", "-c", program],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "args",
    [
        "",
        "--date 2026-12-18 --run-mode live",
        "--run-mode",
        "--note run-mode-replay",
        "--run-mode replay --date 2026-12-18",
        "--run-mode=replay",
        "--run-mode live --fault-capability-class chaos_probe",
        "--fault-capability-class=chaos_probe --run-mode=replay",
    ],
)
def test_a_real_failure_is_paged_as_an_exercise_or_the_reverse(dispatcher, args: str) -> None:
    started = dispatcher.start("data.heal", args, market="on-demand")
    script = dispatcher.aws.objects[_stem("data.heal", started) + ".bootstrap.sh"].decode()
    marker = args_synthetic_marker(args)
    expected = f"crucible-v2 SYNTHETIC ({marker}) job exited" if marker else "crucible-v2 job"
    assert expected in script
    # The metric pages through its own alarm, which cannot tell an exercise from a failure.
    assert ("--metric-name JobFailed" in script) == (marker is None)


def test_alerts_cannot_read_what_was_dispatched(dispatcher) -> None:
    started = dispatcher.start("weekly", "--date 2026-12-18", requested_by="schedule:weekly")
    written = _stem("weekly", started) + ".json"
    relative = keys.dispatch_key("weekly", started["dispatch_id"])
    assert written == contract.STORE_ROOT + relative
    record = DispatchRecordDocument.model_validate(dispatcher.aws.document(written))
    assert (record.job, record.args, record.instance_id, record.requested_by) == (
        "weekly",
        "--date 2026-12-18",
        started["instance_id"],
        "schedule:weekly",
    )
    assert record.dispatched_at_utc == "2026-12-21T23:15:00Z"


def test_the_morning_report_cannot_name_the_stage_that_used_up_a_week(
    dispatcher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_STORE", str(tmp_path / "store"))

    def fail(argv: list[str]) -> int:
        return 3

    with pytest.raises(weekly.ArcStageFailed) as failure:
        weekly.run_arc(dt.date.fromisoformat(FRIDAY), store=None, run_mode="live", main=fail)
    week = f"{contract.STORE_ROOT}{keys.weekly_backstop_exhausted_key(FRIDAY)}"
    for tries in range(1, 4):
        dispatcher.aws.put(week.replace("exhausted", f"attempt-{tries}"), {})
    dispatcher.aws.put(
        f"crucible/{keys.manifest_key('weekly', dt.date.fromisoformat(FRIDAY))}",
        {"status": "failed", "reason": str(failure.value)},
    )
    dispatcher.start("heartbeat", requested_by="schedule:heartbeat")
    assert dispatcher.aws.document(week)["failed_stage"] == failure.value.stage.job


def test_the_box_starts_a_job_without_a_variable_crucible_requires(dispatcher, box) -> None:
    started = dispatcher.start("weekly", market="on-demand")
    box.boot(started["instance_id"])
    given = {line.split("=", 1)[0] for line in box.text("job-env").splitlines()}
    required = _required_variables()
    assert "CRUCIBLE_PAGES_TOPIC" in required
    assert required <= given


def _stem(job: str, started: dict) -> str:
    return f"{contract.DISPATCH_ROOT}{job}/{started['dispatch_id']}"


def _required_variables() -> set[str]:
    """The `CRUCIBLE_` names of every `require_env` call in crucible."""
    found: set[str] = set()
    for path in CRUCIBLE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {
            target.id: node.value.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "require_env":
                name = node.args[0]
                value = constants[name.id] if isinstance(name, ast.Name) else name.value
                found.add(value)
    return {name for name in found if name.startswith("CRUCIBLE_")}


def test_the_boxs_own_registry_check_names_nothing_in_crucible() -> None:
    import crucible.llm

    script = (CRUCIBLE / "dispatcher/box/bootstrap.sh").read_text(encoding="utf-8")
    assert "import crucible.llm as l;print(l.registry_preflight())" in script
    assert callable(crucible.llm.registry_preflight)
