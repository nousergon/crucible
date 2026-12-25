"""Declared transient failures get one retry, with both attempts recorded in the manifest."""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import time

import pytest

from crucible.manifest import TRANSIENT_RETRY_REASONS, manifest_key
from crucible.runner import (
    DISPATCH_ATTEMPTS_ENV,
    MAX_ATTEMPTS,
    TRANSIENT_CLASSIFIERS,
    DispatchAttemptsError,
    RunContext,
    SpotInterruptionError,
    classify_transient,
    run_job,
)
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC)


def _manifest(store, job="data.daily"):
    return json.loads(store.get_bytes(manifest_key(job, FRIDAY.isoformat())))


class TestTheDeclaredClass:
    def test_the_class_matches_the_schema_enum_exactly(self) -> None:
        """A retry reason the schema cannot record must not exist."""
        assert {r for r, _, _ in TRANSIENT_CLASSIFIERS} == set(TRANSIENT_RETRY_REASONS)

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            (SpotInterruptionError("spot_interruption: signal 15"), "spot_interruption"),
            (TimeoutError("read timeout"), "provider_timeout"),
            (RuntimeError("HTTP 503 service unavailable"), "provider_5xx"),
            (RuntimeError("SlowDown: reduce your request rate"), "s3_throttling"),
        ],
    )
    def test_each_declared_failure_is_recognised(self, exc, expected) -> None:
        assert classify_transient(exc) == expected

    @pytest.mark.parametrize(
        "exc",
        [ValueError("schema drift in the fundamentals frame"), KeyError("missing_column")],
    )
    def test_an_undeclared_failure_is_not_transient(self, exc) -> None:
        """Treating unknown failures as transient would retry real defects and hide them."""
        assert classify_transient(exc) is None


class TestRetry:
    def test_a_transient_failure_is_retried_once_and_both_attempts_are_recorded(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "ok"
        assert manifest["attempts"] == [
            {"n": 1, "reason": "initial"},
            {"n": 2, "reason": "spot_interruption"},
        ]

    def test_exactly_one_manifest_is_written_across_both_attempts(self, tmp_path) -> None:
        """Two manifests at one key would let write order decide whether the run worked."""
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("read timeout")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        assert len([k for k in store.list_keys("runs/") if k.endswith("run.json")]) == 1

    def test_a_retry_that_also_fails_writes_one_failed_manifest_and_raises(self, tmp_path) -> None:
        """The page fires only when the retry also fails."""
        store = LocalStore(tmp_path)

        def always(ctx: RunContext) -> None:
            raise TimeoutError("read timeout")

        with pytest.raises(TimeoutError):
            run_job("data.daily", always, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "failed"
        assert len(manifest["attempts"]) == MAX_ATTEMPTS

    def test_an_undeclared_failure_is_not_retried(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        calls = []

        def broken(ctx: RunContext) -> None:
            calls.append(1)
            raise ValueError("schema drift")

        with pytest.raises(ValueError):
            run_job("data.daily", broken, store=store, trading_day=FRIDAY, now=NOW)
        assert len(calls) == 1
        assert _manifest(store)["attempts"] == [{"n": 1, "reason": "initial"}]

    def test_the_retry_ladder_is_one_rung_and_never_a_loop(self, tmp_path) -> None:
        """A fault that survives a fresh instance is not transient, and more retries only delay the
        page.
        """
        store = LocalStore(tmp_path)
        calls = []

        def always(ctx: RunContext) -> None:
            calls.append(1)
            raise SpotInterruptionError("spot_interruption")

        with pytest.raises(SpotInterruptionError):
            run_job("data.daily", always, store=store, trading_day=FRIDAY, now=NOW)
        assert len(calls) == MAX_ATTEMPTS == 2

    def test_retry_can_be_disabled_for_a_caller_that_must_see_the_first_failure(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            raise SpotInterruptionError("spot_interruption")

        with pytest.raises(SpotInterruptionError):
            run_job("smoke", flaky, store=store, trading_day=FRIDAY, now=NOW, transient_retry=False)
        assert len(calls) == 1

    def test_the_second_attempt_gets_a_fresh_context(self, tmp_path) -> None:
        """Its lineage is its own rather than a merge of two runs."""
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            ctx.record_rows(rows_in=10, rows_out=10)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        assert _manifest(store)["rows_in"] == 10  # not 20


class TestInterruptionsCounter:
    """`resource.interruptions` is derived from `attempts[]`, so an absorbed interruption is
    counted.
    """

    def test_an_absorbed_interruption_reports_one(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "ok"
        assert manifest["resource"]["interruptions"] == 1

    def test_a_clean_run_reports_zero(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def clean(ctx: RunContext) -> None:
            pass

        run_job("data.daily", clean, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "ok"
        assert manifest["resource"]["interruptions"] == 0

    def test_a_run_that_fails_after_one_absorbed_interruption_still_counts_it(
        self, tmp_path
    ) -> None:
        """The count reflects what was observed, whatever the outcome."""
        store = LocalStore(tmp_path)
        calls = []

        def flaky_then_broken(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")
            raise ValueError("schema drift in the fundamentals frame")

        with pytest.raises(ValueError):
            run_job("data.daily", flaky_then_broken, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "failed"
        assert manifest["attempts"] == [
            {"n": 1, "reason": "initial"},
            {"n": 2, "reason": "spot_interruption"},
        ]
        assert manifest["resource"]["interruptions"] == 1


class TestInterruptionsOnNoRetry:
    """With `transient_retry=False` the spot guard is still installed, so an interruption still
    counts.
    """

    def test_a_classified_transient_with_no_retry_records_the_interruption(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def reclaimed(ctx: RunContext) -> None:
            raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")

        with pytest.raises(SpotInterruptionError):
            run_job(
                "smoke",
                reclaimed,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                transient_retry=False,
            )
        manifest = _manifest(store, job="smoke")
        assert manifest["status"] == "failed"
        assert "spot_interruption" in manifest["reason"]
        assert manifest["attempts"] == [{"n": 1, "reason": "initial"}]
        assert manifest["resource"]["interruptions"] == 1

    def test_a_non_transient_failure_with_no_retry_records_zero(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def broken(ctx: RunContext) -> None:
            raise ValueError("schema drift in the fundamentals frame")

        with pytest.raises(ValueError):
            run_job(
                "smoke",
                broken,
                store=store,
                trading_day=FRIDAY,
                now=NOW,
                transient_retry=False,
            )
        manifest = _manifest(store, job="smoke")
        assert manifest["status"] == "failed"
        assert manifest["attempts"] == [{"n": 1, "reason": "initial"}]
        assert manifest["resource"]["interruptions"] == 0

    def test_the_retry_path_is_unchanged(self, tmp_path) -> None:
        """`spot_interruption_observed` is set only on a terminal attempt, so a retried one counts
        once.
        """
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "ok"
        assert manifest["attempts"] == [
            {"n": 1, "reason": "initial"},
            {"n": 2, "reason": "spot_interruption"},
        ]
        assert manifest["resource"]["interruptions"] == 1


class TestSpotGuard:
    def test_sigterm_without_an_external_guard_still_produces_a_manifest(self, tmp_path) -> None:
        """`run_job` installs `spot_interruption_guard` itself; without it a SIGTERM leaves no
        manifest.

        No guard is added here, since that would pass whether or not `run_job` installs one. It
        runs in a subprocess because an uncaught SIGTERM kills the interpreter, so the check is
        the manifest on disk.
        """
        import subprocess
        import sys

        sub_root = tmp_path / "sub"
        script = (
            "import datetime as dt, os, signal\n"
            "from crucible.runner import run_job\n"
            "from crucible.store import LocalStore\n"
            f"store = LocalStore({str(sub_root)!r})\n"
            "def reclaimed(ctx):\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n"
            "try:\n"
            "    run_job(\n"
            "        'data.weekly', reclaimed, store=store,\n"
            f"        trading_day=dt.date({FRIDAY.year}, {FRIDAY.month}, {FRIDAY.day}),\n"
            f"        now=dt.datetime({NOW.year}, {NOW.month}, {NOW.day}, {NOW.hour}, "
            f"{NOW.minute}, tzinfo=dt.UTC),\n"
            "        transient_retry=False,\n"
            "    )\n"
            "except BaseException:\n"
            "    pass\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
        )
        manifest_path = sub_root / "runs" / "data.weekly" / FRIDAY.isoformat() / "run.json"
        assert manifest_path.is_file(), (
            "run_job must install the spot-interruption guard itself, so a caller "
            "that installs no guard of its own still gets a manifest rather than a "
            "silent process death. subprocess exit "
            f"{result.returncode}, stderr:\n{result.stderr[-4000:]}"
        )
        manifest = json.loads(manifest_path.read_text())
        assert manifest["status"] == "failed"
        assert "spot_interruption" in manifest["reason"]
        # With no retry, `attempts` has no `spot_interruption` entry;
        # `ctx.spot_interruption_observed` supplies the count.
        assert manifest["resource"]["interruptions"] == 1

    def test_the_previous_handler_is_restored(self) -> None:
        import signal

        from crucible.runner import spot_interruption_guard

        before = signal.getsignal(signal.SIGTERM)
        with spot_interruption_guard():
            pass
        assert signal.getsignal(signal.SIGTERM) is before


class TestSubstrateOwnedRedispatch:
    """On a dispatched spot box the dispatcher relaunches a reclaimed job, because the box goes
    away.

    The runner writes nothing for the reclaimed attempt and records the retry on the one that
    finishes.
    """

    FIRST = '[{"n": 1, "reason": "initial"}]'
    REDISPATCHED = '[{"n": 1, "reason": "initial"}, {"n": 2, "reason": "spot_interruption"}]'

    @staticmethod
    def _key_exists(store, job="data.daily") -> bool:
        try:
            store.get_bytes(manifest_key(job, FRIDAY.isoformat()))
        except Exception:  # noqa: BLE001 - absence is the assertion
            return False
        return True

    def test_an_in_job_interruption_on_a_dispatched_spot_box_writes_nothing_and_is_not_retried(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", self.FIRST)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "spot")
        store = LocalStore(tmp_path)
        calls = []

        def reclaimed(ctx: RunContext) -> None:
            calls.append(1)
            raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")

        with pytest.raises(SpotInterruptionError):
            run_job("data.daily", reclaimed, store=store, trading_day=FRIDAY, now=NOW)
        assert calls == [1], "a box being reclaimed must not start a second attempt"
        assert not self._key_exists(store), (
            "a manifest written by the reclaimed attempt would page for an absorbed fault "
            "and then be overwritten by the re-dispatched run at the same key"
        )

    def test_a_real_sigterm_mid_job_takes_the_same_path(self, tmp_path, monkeypatch) -> None:
        """Through the real guard, not a hand-raised exception: the box's
        IMDS watcher delivers SIGTERM, and that must reach the same branch."""
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", self.FIRST)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "spot")
        store = LocalStore(tmp_path)

        def signalled(ctx: RunContext) -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)

        with pytest.raises(SpotInterruptionError):
            run_job("data.daily", signalled, store=store, trading_day=FRIDAY, now=NOW)
        assert not self._key_exists(store)

    def test_the_redispatched_attempt_records_the_interruption_and_the_escalation(
        self, tmp_path, monkeypatch
    ) -> None:
        """The finished manifest shows the interruption and the move to on-demand."""
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", self.REDISPATCHED)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "on-demand")
        store = LocalStore(tmp_path)

        run_job("data.daily", lambda ctx: None, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "ok"
        assert manifest["attempts"] == [
            {"n": 1, "reason": "initial"},
            {"n": 2, "reason": "spot_interruption"},
        ]
        assert manifest["resource"]["interruptions"] == 1
        assert manifest["resource"]["spot"] is False
        assert manifest["resource"]["escalated_to_on_demand"] is True

    def test_a_signal_on_the_last_rung_writes_the_terminal_failed_manifest(
        self, tmp_path, monkeypatch
    ) -> None:
        """The dispatcher does not relaunch after the last attempt, so the runner must write the
        manifest.
        """
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", self.REDISPATCHED)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "on-demand")
        store = LocalStore(tmp_path)

        def reclaimed(ctx: RunContext) -> None:
            raise SpotInterruptionError("spot_interruption: the instance is being reclaimed")

        with pytest.raises(SpotInterruptionError):
            run_job("data.daily", reclaimed, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "failed"
        assert manifest["resource"]["interruptions"] == 2

    def test_an_on_demand_first_dispatch_is_not_handed_to_the_dispatcher(
        self, tmp_path, monkeypatch
    ) -> None:
        """An on-demand box gets no interruption warning, so nothing would relaunch it."""
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", self.FIRST)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "on-demand")
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise SpotInterruptionError("spot_interruption: signal 15")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        assert _manifest(store)["status"] == "ok"
        assert len(calls) == 2

    def test_other_transient_classes_still_retry_in_process_on_a_dispatched_box(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", self.FIRST)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "spot")
        store = LocalStore(tmp_path)
        calls = []

        def flaky(ctx: RunContext) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("HTTP 503 service unavailable")

        run_job("data.daily", flaky, store=store, trading_day=FRIDAY, now=NOW)
        manifest = _manifest(store)
        assert manifest["status"] == "ok"
        assert manifest["attempts"] == [
            {"n": 1, "reason": "initial"},
            {"n": 2, "reason": "provider_5xx"},
        ]
        assert manifest["resource"]["interruptions"] == 0

    @pytest.mark.parametrize(
        "raw",
        [
            "not json",
            "[]",
            '[{"n": 2, "reason": "initial"}]',
            '[{"n": 1, "reason": "spot_interruption"}]',
            '[{"n": 1, "reason": "initial"}, {"n": 2, "reason": "made_up"}]',
            '[{"n": 1, "reason": "initial"}, {"n": 2, "reason": "spot_interruption"},'
            ' {"n": 3, "reason": "spot_interruption"}]',
            '[{"n": 1, "reason": "initial", "extra": true}]',
        ],
    )
    def test_a_malformed_ladder_is_refused_before_the_job_runs(
        self, tmp_path, monkeypatch, raw
    ) -> None:
        monkeypatch.setenv("CRUCIBLE_DISPATCH_ATTEMPTS", raw)
        store = LocalStore(tmp_path)
        calls = []
        with pytest.raises(DispatchAttemptsError):
            run_job(
                "data.daily",
                lambda ctx: calls.append(1),
                store=store,
                trading_day=FRIDAY,
                now=NOW,
            )
        assert calls == []
        assert not self._key_exists(store)

    def test_the_env_name_is_the_one_the_box_shell_exports(self) -> None:
        """Lockstepped from the other side by nous-ergon-ops
        `tests/crossrepo/test_crucible_spot_redispatch_lockstep.py`."""
        assert DISPATCH_ATTEMPTS_ENV == "CRUCIBLE_DISPATCH_ATTEMPTS"
        assert MAX_ATTEMPTS == 2
