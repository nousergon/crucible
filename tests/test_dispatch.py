"""`python -m crucible.dispatch`: the wrong verdicts and launches it must not produce."""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any

import boto3
import pytest

from crucible import dispatch
from crucible.dispatch_exit import build_exit_document, write_exit_record
from crucible.keys import dispatch_key
from crucible.store import LocalStore

JOB, DAY = "data.daily", "2026-12-21"
ARGS = [JOB, "--", "--date", DAY, "--run-mode", "replay"]
MANIFEST = f"runs/{JOB}/{DAY}/run.json"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStore:
    monkeypatch.setenv("CRUCIBLE_STORE", str(tmp_path))
    monkeypatch.setenv(dispatch.FUNCTION_ENV, "a-function")
    return LocalStore(tmp_path)


def _exit(store: LocalStore, dispatch_id: str, exit_class: str, code: int, **over: Any) -> None:
    fields: dict[str, Any] = {
        "dispatch_id": dispatch_id,
        "instance_id": "i-0",
        "job": JOB,
        "argv": "",
        "exit_code": code,
        "exit_class": exit_class,
        "console": None,
        "log_group": None,
        "log_stream": None,
        "expected_manifest_key": MANIFEST,
        "manifest_written": True,
        "attempts": [{"n": 1, "reason": "initial"}],
        "max_attempts": 2,
    }
    write_exit_record(store, build_exit_document(**{**fields, **over}))


def _run(
    store: LocalStore,
    *end: Any,
    manifest: str | None = None,
    extra: str = "",
    first: str = "--wait=0",
) -> int:
    """Dispatch once; the box "ends" as the launch returns."""

    def launch(payload: dict[str, str]) -> dict[str, object]:
        args = " ".join([*ARGS[2:], *extra.split()])
        assert payload == {"job": JOB, "args": args, "requested_by": "operator"}
        store.put_bytes(dispatch_key(JOB, "abc"), b"{}")
        if manifest:
            store.put_bytes(MANIFEST, json.dumps({"status": manifest}).encode())
        for step in end:
            step()
        return {"dispatch_id": "abc", "instance_id": "i-0"}

    return dispatch.main([first, "--wait", "0", *ARGS, *extra.split()], launch=launch)


@pytest.mark.parametrize("reclaimed_first", [True, False], ids=["reclaimed", "died_in_bootstrap"])
def test_a_relaunched_box_is_graded_on_its_successor(
    store: LocalStore, reclaimed_first: bool
) -> None:
    def first() -> None:
        if reclaimed_first:
            _exit(store, "abc", "spot_reclaimed", 143, manifest_written=False)
        store.put_bytes(dispatch_key(JOB, "abc-r2"), b"{}")

    assert _run(store, first, lambda: _exit(store, "abc-r2", "ok", 0), manifest="ok") == 0


def test_a_run_that_left_no_verdict_is_unknown_not_passed(store: LocalStore) -> None:
    assert _run(store) == 75


@pytest.mark.parametrize("reclaimed", [False, True], ids=["running", "relaunch_promised"])
def test_the_same_job_never_runs_twice_at_once(store: LocalStore, reclaimed: bool) -> None:
    def first() -> None:
        started = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        document = json.dumps({"job": JOB, "dispatched_at_utc": started})
        store.put_bytes(dispatch_key(JOB, "abc"), document.encode())
        if reclaimed:
            _exit(store, "abc", "spot_reclaimed", 143, manifest_written=False)

    assert _run(store, first) == 75
    never = lambda _: {"skipped": "never reached"}  # noqa: E731
    assert dispatch.main(ARGS, launch=never) == 2
    assert dispatch.main(["--allow-concurrent", *ARGS], launch=never) == 0


def test_a_finished_run_can_be_run_again(store: LocalStore) -> None:
    assert _run(store, lambda: _exit(store, "abc", "failed", 1), manifest="failed") == 1
    assert dispatch.main(ARGS, launch=lambda _: {"skipped": "the launch was reached"}) == 0


def test_a_dispatch_lost_long_ago_does_not_block_its_job(store: LocalStore) -> None:
    lost = {"job": JOB, "dispatched_at_utc": "2026-09-30T01:00:36Z"}
    store.put_bytes(dispatch_key(JOB, "lost"), json.dumps(lost).encode())
    assert _run(store, lambda: _exit(store, "abc", "ok", 0), manifest="ok") == 0


def test_a_tenth_attempt_is_newer_than_the_second(store: LocalStore) -> None:
    _exit(store, "abc-r2", "failed", 1)
    for attempt in ("abc-r2", "abc-r10"):
        store.put_bytes(dispatch_key(JOB, attempt), b"{}")
    assert (
        _run(
            store,
            lambda: _exit(store, "abc-r10", "ok", 0),
            manifest="ok",
            first="--allow-concurrent",
        )
        == 0
    )


def test_an_earlier_runs_manifest_cannot_pass_a_failed_run(store: LocalStore) -> None:
    assert _run(store, lambda: _exit(store, "abc", "failed", 1), manifest="ok") == 1


def test_a_clean_exit_without_the_manifest_it_owed_fails(store: LocalStore) -> None:
    end = lambda: _exit(store, "abc", "ok", 0, manifest_written=False, expected_manifest_key=None)  # noqa: E731
    assert _run(store, end) == 1


@pytest.mark.parametrize(
    "args",
    [
        ["--run-mode", "live"],
        ["--date", DAY],
        ["--date", DAY, "--run-mode", "live", "--symbols", "A;reboot"],
        ["--date", DAY, "--run-mode", "live", "--no-such-flag"],
        ["--date", "2026-13-45", "--run-mode", "live"],
        ["--date", DAY, "--run-mode", "live", "--now", "2026-13-45"],
        ["--help"],
    ],
)
def test_a_malformed_dispatch_launches_nothing(store: LocalStore, args: list[str]) -> None:
    def launch(payload: dict[str, str]) -> dict[str, object]:
        raise AssertionError(f"launched {payload}")

    job = "alerts.sweep" if "--now" in args else JOB
    assert dispatch.main([job, "--", *args], launch=launch) == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--date=2026-09-04"],
        ["--dat", "2026-09-04"],
        ["--preflight"],
        ["--dry-run"],
        ["--store", "s3://another/store"],
    ],
)
def test_a_request_the_dispatcher_would_misread_is_not_reported_done(
    store: LocalStore, extra: list[str]
) -> None:
    """For `weekly --skip-if-ok` it reads this week's manifest, whatever else was asked."""
    args = ["weekly", "--", "--run-mode", "live", "--skip-if-ok", *extra]
    assert dispatch.main(args, launch=lambda _: {"skipped": "week already ok"}) == 2


def test_a_finished_week_is_not_started_again(store: LocalStore) -> None:
    args = ["weekly", "--", "--run-mode", "live", "--skip-if-ok"]
    assert dispatch.main(args, launch=lambda _: {"skipped": "weekly arc reads 'ok'"}) == 0


def test_a_rehearsal_is_graded_without_an_earlier_runs_manifest(store: LocalStore) -> None:
    end = lambda: _exit(store, "abc", "ok", 0)  # noqa: E731
    assert _run(store, end, manifest="failed", extra="--dry-run") == 0


@pytest.mark.parametrize(
    ("job", "args"),
    [
        ("migrate.code_sha", ["--run-mode", "live"]),
        ("gate", ["--every-gate", "--date", DAY, "--run-mode", "live"]),
    ],
)
def test_a_command_that_files_no_manifest_can_pass(
    store: LocalStore, job: str, args: list[str]
) -> None:
    def launch(_: dict[str, str]) -> dict[str, object]:
        store.put_bytes(dispatch_key(job, "abc"), b"{}")
        _exit(store, "abc", "ok", 0, job=job, expected_manifest_key=None, manifest_written=False)
        return {"dispatch_id": "abc"}

    assert dispatch.main(["--wait", "0", job, "--", *args], launch=launch) == 0


def test_a_missing_store_refuses_before_the_launch(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CRUCIBLE_STORE")
    assert dispatch.main(ARGS, launch=lambda _: {"skipped": "never reached"}) == 2


def test_losing_sight_of_a_run_is_not_reported_as_its_failure(store: LocalStore) -> None:
    def unreadable() -> None:
        store.put_bytes(f"{dispatch_key(JOB, 'abc').removesuffix('.json')}.exit.json", b"{")

    assert _run(store, unreadable) == 75


def test_one_dispatch_never_starts_two_boxes_or_hides_a_launch_error(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    class Client:
        def invoke(self, **_: Any) -> dict[str, Any]:
            return {
                "FunctionError": "Unhandled",
                "Payload": io.BytesIO(b'{"errorType": "NoCapacity"}'),
            }

    def client(name: str, config: Any) -> Client:
        seen[name] = config
        return Client()

    monkeypatch.setattr(boto3, "client", client)
    assert dispatch.main(ARGS) == 75  # a box may have started before the dispatcher failed
    assert "NoCapacity" in capsys.readouterr().out
    assert seen["lambda"].retries == {"total_max_attempts": 1}
