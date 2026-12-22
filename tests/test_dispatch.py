"""`python -m crucible.dispatch`: the wrong verdicts and launches it must not produce."""

from __future__ import annotations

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


def _run(store: LocalStore, *end: Any, manifest: str | None = None, wait: str = "0") -> int:
    """Dispatch once; the box "ends" as the launch returns."""

    def launch(payload: dict[str, str]) -> dict[str, object]:
        assert payload == {"job": JOB, "args": " ".join(ARGS[2:]), "requested_by": "operator"}
        store.put_bytes(dispatch_key(JOB, "abc"), b"{}")
        if manifest:
            store.put_bytes(MANIFEST, json.dumps({"status": manifest}).encode())
        for step in end:
            step()
        return {"dispatch_id": "abc", "instance_id": "i-0"}

    return dispatch.main(["--wait", wait, *ARGS], launch=launch)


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
    # Reclaimed, and the promised second box has not appeared.
    end = lambda: _exit(store, "abc", "spot_reclaimed", 143, manifest_written=False)  # noqa: E731
    assert _run(store, end) == 75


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
        ["--date", DAY, "--run-mode", "live;reboot"],
        ["--date", DAY, "--run-mode", "live", "--no-such-flag"],
    ],
)
def test_a_malformed_dispatch_launches_nothing(store: LocalStore, args: list[str]) -> None:
    def launch(payload: dict[str, str]) -> dict[str, object]:
        raise AssertionError(f"launched {payload}")

    try:
        code = dispatch.main([JOB, "--", *args], launch=launch)
    except SystemExit as refused:  # argparse's own refusal
        code = refused.code
    assert code == 2


def test_one_dispatch_never_starts_two_boxes_or_hides_a_launch_error(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    class Client:
        def invoke(self, **_: Any) -> dict[str, Any]:
            return {"FunctionError": "Unhandled", "Payload": io.BytesIO(b"no capacity")}

    def client(name: str, config: Any) -> Client:
        seen[name] = config
        return Client()

    monkeypatch.setattr(boto3, "client", client)
    with pytest.raises(RuntimeError, match="no capacity"):
        dispatch.main(ARGS)
    assert seen["lambda"].retries == {"total_max_attempts": 1}
