"""When the weekly job is started, started again, or left to a person."""

from __future__ import annotations

import datetime as dt
import json

import pytest

FRIDAY, THURSDAY = "2026-12-18", "2026-12-17"
WEEK = f"crucible/runs/_dispatch/weekly-backstop/{FRIDAY}/"
FAILED = {"status": "failed", "reason": "weekly arc stage report exited 1 for 2026-12-18; stopped"}


def _file_run(dispatcher, day: str, run: object) -> None:
    dispatcher.aws.put(f"crucible/runs/weekly/{day}/run.json", run)


@pytest.mark.parametrize("day", [FRIDAY, THURSDAY])
def test_a_finished_week_starts_a_machine(dispatcher, day: str) -> None:
    _file_run(dispatcher, day, {"status": "ok"})
    answer = dispatcher.start("weekly", "--skip-if-ok")
    assert (answer["instance_id"], answer["skipped"]) == (None, "weekly arc reads 'ok'")
    assert dispatcher.aws.machines == {}


@pytest.mark.parametrize("args", ["--skip-if-ok --date 2026-12-18", ""])
def test_a_named_or_forced_week_is_judged_by_the_latest_one(dispatcher, args: str) -> None:
    _file_run(dispatcher, FRIDAY, {"status": "ok"})
    assert dispatcher.start("weekly", args)["instance_id"]


def test_an_unreadable_week_is_never_run(dispatcher) -> None:
    _file_run(dispatcher, FRIDAY, ["not a run record"])
    assert dispatcher.start("weekly", "--skip-if-ok")["instance_id"]


@pytest.mark.parametrize("refused", ["get_object", "list_objects_v2"])
def test_an_unreadable_failed_week_is_passed_over_in_silence(dispatcher, refused: str) -> None:
    _file_run(dispatcher, THURSDAY, {"status": "ok"})
    _file_run(dispatcher, FRIDAY, FAILED)
    dispatcher.aws.refused = {refused}
    with pytest.raises(RuntimeError, match=f"{FRIDAY}/run.json unread"):
        dispatcher.start("data.daily", requested_by="schedule:data-daily")
    # The day's own job did start.
    assert len(dispatcher.aws.machines) == 1


def test_a_rerun_for_a_failed_week_starts_a_week_that_has_not_failed(dispatcher) -> None:
    answer = dispatcher.start("weekly", "--skip-if-ok", only_if_failed=True)
    assert answer["skipped"] == "weekly arc reads None"


@pytest.mark.parametrize(
    ("now", "friday"),
    [
        # Friday evening in New York is still the week before.
        (dt.datetime(2026, 12, 19, 4, 59, tzinfo=dt.UTC), "2026-12-11"),
        (dt.datetime(2026, 12, 19, 5, 0, tzinfo=dt.UTC), FRIDAY),
        (dt.datetime(2026, 12, 25, 23, 0, tzinfo=dt.UTC), FRIDAY),
    ],
)
def test_the_wrong_week_is_read(dispatcher, now: dt.datetime, friday: str) -> None:
    dispatcher.aws.now = now
    _file_run(dispatcher, friday, {"status": "ok"})
    assert "skipped" in dispatcher.start("weekly", "--skip-if-ok")


def test_a_failed_week_waits_a_week(dispatcher) -> None:
    _file_run(dispatcher, FRIDAY, FAILED)
    answer = dispatcher.start("data.daily", requested_by="schedule:data-daily")
    relaunched = answer["weekly_backstop"]["launched"]["dispatch_id"]
    record = dispatcher.aws.document(f"crucible/runs/_dispatch/weekly/{relaunched}.json")
    assert record["args"] == "--skip-if-ok"
    assert record["requested_by"] == f"backstop:data-daily:{FRIDAY}"
    assert dispatcher.aws.document(WEEK + "attempt-1.json")["reason"] == FAILED["reason"]


@pytest.mark.parametrize(
    ("run", "requested_by"),
    [
        ({"status": "ok"}, "schedule:heartbeat"),
        ({"status": "running"}, "schedule:heartbeat"),
        (FAILED, "schedule:alerts-sweep"),
        (FAILED, None),
    ],
)
def test_the_backstop_starts_a_week_nobody_asked_for(
    dispatcher, run: dict, requested_by: str | None
) -> None:
    _file_run(dispatcher, FRIDAY, run)
    dispatcher.start("heartbeat", requested_by=requested_by)
    assert len(dispatcher.aws.machines) == 1
    # Nor does it use up one of the week's relaunches.
    assert dispatcher.aws.keys(WEEK) == []


def test_a_week_that_keeps_failing_is_relaunched_for_ever_or_never_reported(dispatcher) -> None:
    _file_run(dispatcher, FRIDAY, FAILED)
    for _ in range(5):
        dispatcher.start("heartbeat", requested_by="schedule:heartbeat")
    machines = [
        tag["Value"]
        for facts in dispatcher.aws.machines.values()
        for tag in facts["Tags"]
        if tag["Key"] == "job"
    ]
    assert machines.count("weekly") == 3
    incident = dispatcher.aws.document(WEEK + "exhausted.json")
    assert (incident["week"], incident["attempts"]) == (FRIDAY, 3)
    writes = [request["Key"] for request in dispatcher.aws.requests("put_object")]
    assert writes.count(WEEK + "exhausted.json") == 1


def test_a_relaunch_that_failed_is_not_counted(dispatcher) -> None:
    _file_run(dispatcher, FRIDAY, FAILED)
    dispatcher.aws.fleet_errors = ["UnauthorizedOperation"]
    with pytest.raises(RuntimeError):
        dispatcher.start("heartbeat", requested_by="schedule:heartbeat", market="on-demand")
    assert dispatcher.aws.keys(WEEK) == [WEEK + "attempt-1.json"]


def _end_week(dispatcher, finish: dict | None, requested_by: str = "schedule:weekly") -> list[dict]:
    """Run a weekly machine to its end and return what the fixer was told."""
    started = dispatcher.start("weekly", "--skip-if-ok", requested_by=requested_by)
    if finish is not None:
        stem = f"crucible/runs/_dispatch/weekly/{started['dispatch_id']}"
        dispatcher.aws.put(f"{stem}.exit.json", finish)
    dispatcher.shut_down(started["instance_id"], after=7200)
    return [json.loads(request["Payload"]) for request in dispatcher.aws.requests("invoke")]


def test_a_failed_week_wakes_nobody(dispatcher) -> None:
    finish = {"exit_code": 1, "exit_class": "failed", "last_error_line": "Boom"}
    [wake] = _end_week(dispatcher, finish)
    assert wake["playbook"] == "sf-watch"
    facts = wake["payload"]
    assert facts["pipeline_name"] == "crucible-v2-weekly"
    assert (facts["cause"], facts["failed_state_detail"]) == ("failed: exit 1", "Boom")
    assert facts["run_date"] == FRIDAY


@pytest.mark.parametrize(
    ("finish", "requested_by"),
    [
        pytest.param({"exit_code": 0, "exit_class": "ok"}, "schedule:weekly", id="good week"),
        pytest.param(
            {"exit_code": 143, "exit_class": "spot_reclaimed"}, "schedule:weekly", id="reclaimed"
        ),
        pytest.param(
            {"exit_code": 1, "exit_class": "failed"}, "sf-watch:i-1", id="the fixer's own rerun"
        ),
        pytest.param(None, "schedule:weekly", id="no exit record"),
    ],
)
def test_the_fixer_is_woken_for_nothing_or_by_itself(
    dispatcher, finish: dict | None, requested_by: str
) -> None:
    assert _end_week(dispatcher, finish, requested_by) == []


def test_an_environment_without_a_router_fails_on_a_failed_week(dispatcher) -> None:
    dispatcher.use(SF_WATCH_ROUTER_FUNCTION="")
    assert _end_week(dispatcher, {"exit_code": 1, "exit_class": "failed"}) == []
