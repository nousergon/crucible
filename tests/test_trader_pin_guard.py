"""`scripts/trader_pin_guard.py`: "was tonight's post-close clean", read from
the trader's own `trader.reconcile` manifest in a local store.

Fixed date literals only. Tuesday 2026-09-08 is the session (EDT); Monday
2026-09-07 is Labor Day, the holiday a `weekday() < 5` check gets wrong.
Tuesday 2026-11-10 is the EST session.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import pathlib
import sys
from zoneinfo import ZoneInfo

import pytest

from crucible.keys import TRADER_RECONCILE_JOB

_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "trader_pin_guard.py"
_spec = importlib.util.spec_from_file_location("trader_pin_guard", _PATH)
guard = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = guard  # a dataclass resolves its module by name
_spec.loader.exec_module(guard)

ET = ZoneInfo("America/New_York")
SESSION = dt.date(2026, 9, 8)
#: The cron's own instant for the session: 02:45 UTC the next calendar day
#: (`45 2 * * 2-6`) = 22:45 EDT on the session.
ON_TIME = dt.datetime(2026, 9, 9, 2, 45, tzinfo=dt.UTC)
#: The same cron delivered at the measured worst lag, +304 minutes: 03:49 EDT
#: the next calendar day.
LATE = ON_TIME + dt.timedelta(minutes=304)
#: The cron's own instant from the trader-pin workflow, read from the YAML so
#: these tests move when it does.
_WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows" / "trader-pin.yml"


class TestNominalDay:
    def test_an_on_time_run_is_the_evening_it_fired(self) -> None:
        assert guard.nominal_day(ON_TIME) == SESSION

    def test_a_run_delivered_after_midnight_is_still_the_previous_evening(self) -> None:
        assert guard.nominal_day(LATE) == SESSION


class TestTheCronAgainstTheCalendar:
    """The cron is UTC and the session is New York: check both offsets."""

    @staticmethod
    def _cron() -> tuple[int, int, str]:
        import yaml  # noqa: PLC0415 - only this class reads the workflow

        raw = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
        triggers = raw.get(True, raw.get("on"))
        minute, hour, _, _, weekdays = triggers["schedule"][0]["cron"].split()
        return int(minute), int(hour), weekdays

    @pytest.mark.parametrize(
        ("session", "fired"),
        [
            # EDT: Tuesday 2026-09-08 evening, cron fires Wednesday 02:45Z.
            (dt.date(2026, 9, 8), dt.date(2026, 9, 9)),
            # EST: Tuesday 2026-11-10 evening, cron fires Wednesday 02:45Z.
            (dt.date(2026, 11, 10), dt.date(2026, 11, 11)),
            # EST Friday: the Saturday UTC run is Friday's evening.
            (dt.date(2026, 11, 6), dt.date(2026, 11, 7)),
        ],
    )
    def test_on_time_and_worst_late_runs_read_the_evening_and_miss_the_blackout(
        self, session: dt.date, fired: dt.date
    ) -> None:
        from crucible.release import trader_pin_window_refusal  # noqa: PLC0415

        minute, hour, weekdays = self._cron()
        assert weekdays == "2-6", "Tuesday-Saturday UTC is Monday-Friday New York evenings"
        on_time = dt.datetime(fired.year, fired.month, fired.day, hour, minute, tzinfo=dt.UTC)
        for run in (on_time, on_time + dt.timedelta(minutes=304)):
            assert guard.nominal_day(run) == session, run
            assert trader_pin_window_refusal(run) is None, run

    def test_the_on_time_run_is_after_the_trader_reconcile(self) -> None:
        """The trader's reconcile runs at 16:45 ET on the box and is filed well
        before 21:00 ET; the on-time cron is at 21:45 EST / 22:45 EDT."""
        minute, hour, _ = self._cron()
        for fired in (dt.date(2026, 9, 9), dt.date(2026, 11, 11)):
            on_time = dt.datetime(fired.year, fired.month, fired.day, hour, minute, tzinfo=dt.UTC)
            assert on_time.astimezone(ET).time() >= dt.time(21, 0), on_time


def _manifest(day: dt.date, status: str, **over: object) -> dict[str, object]:
    """A conforming run_manifest.v2 for the trader's reconcile on ``day``."""
    manifest: dict[str, object] = {
        "schema_version": "run_manifest.v2",
        "run_id": "01JG0000000000000000000000",
        "job": TRADER_RECONCILE_JOB,
        "trading_day": day.isoformat(),
        "calendar_date": day.isoformat(),
        "status": status,
        "reason": "" if status == "ok" else "the reconcile found a break",
        "run_mode": "live",
        "cost_usd": 0.0,
        "attempts": [{"n": 1, "reason": "initial"}],
        "started": f"{day.isoformat()}T20:45:00Z",
        "finished": f"{day.isoformat()}T20:46:00Z",
        "code_sha": "a" * 40,
        "release_sha": "a" * 40,
        "seed": 1,
        "inputs": [],
        "outputs": [],
        "rows_in": 0,
        "rows_out": 0,
        "rows_rejected": [],
        "llm_calls": [],
        "metrics": [],
        "resource": {
            "instance_type": "local",
            "spot": False,
            "escalated_to_on_demand": False,
            "interruptions": 0,
            "mem_peak_mb": 1.0,
            "disk_free_mb": 1.0,
        },
    }
    manifest.update(over)
    return manifest


def _store(tmp_path: pathlib.Path, day: dt.date | None = None, status: str | None = None, **over):
    from crucible.keys import manifest_key  # noqa: PLC0415
    from crucible.store import open_store  # noqa: PLC0415

    store = open_store(str(tmp_path / "store"))
    if day is not None:
        body = (
            b"{not json" if status is None else json.dumps(_manifest(day, status, **over)).encode()
        )
        store.put_bytes(manifest_key(TRADER_RECONCILE_JOB, day.isoformat()), body)
    return store


class TestReading:
    def test_an_ok_reconcile_that_day_is_clean(self, tmp_path) -> None:
        reading = guard.read(ON_TIME, _store(tmp_path, SESSION, "ok"))
        assert (reading.session, reading.postclose) == (SESSION, "clean")

    def test_a_late_delivery_reads_the_same_session(self, tmp_path) -> None:
        assert guard.read(LATE, _store(tmp_path, SESSION, "ok")).postclose == "clean"

    def test_a_failed_reconcile_is_not_clean(self, tmp_path) -> None:
        reading = guard.read(ON_TIME, _store(tmp_path, SESSION, "failed"))
        assert reading.postclose == "unclean" and "failed" in reading.detail

    def test_no_reconcile_that_day_is_not_clean(self, tmp_path) -> None:
        """Yesterday's ok does not certify tonight."""
        reading = guard.read(ON_TIME, _store(tmp_path, dt.date(2026, 9, 4), "ok"))
        assert reading.postclose == "unclean" and "no trader.reconcile manifest" in reading.detail

    @pytest.mark.parametrize(
        "over",
        [
            {"run_mode": "replay"},
            {"job": "trader.smoke"},
            {"trading_day": "2026-09-04"},
            {"rows_in": "many"},
        ],
        ids=["replay", "another-job", "another-day", "not-conforming"],
    )
    def test_an_ok_manifest_that_is_not_this_live_reconcile_is_not_clean(
        self, tmp_path, over
    ) -> None:
        reading = guard.read(ON_TIME, _store(tmp_path, SESSION, "ok", **over))
        assert reading.postclose == "unclean", reading.detail

    def test_a_status_only_document_is_not_clean(self, tmp_path) -> None:
        from crucible.keys import manifest_key  # noqa: PLC0415

        store = _store(tmp_path)
        store.put_bytes(
            manifest_key(TRADER_RECONCILE_JOB, SESSION.isoformat()), b'{"status": "ok"}'
        )
        assert guard.read(ON_TIME, store).postclose == "unclean"

    @pytest.mark.parametrize(
        ("fault", "expected"),
        [("list", "PermissionError"), ("get", "PermissionError"), ("parse", "JSONDecodeError")],
    )
    def test_a_fault_fails_the_run_and_reaches_the_log_by_class_only(
        self, tmp_path, capsys, fault, expected
    ) -> None:
        """Listing, reading or parsing: no reading at all, never `unclean`."""
        store = _store(tmp_path, SESSION, None)  # filed, and not JSON

        class Faulty:
            def list_keys(self, prefix: str) -> list[str]:
                if fault == "list":
                    raise PermissionError("denied: private-detail")
                return store.list_keys(prefix)

            def get_bytes(self, key: str) -> bytes:
                if fault == "get":
                    raise PermissionError("denied: private-detail")
                return store.get_bytes(key)

        assert guard.main([], now=ON_TIME, store=Faulty()) == 1
        out = capsys.readouterr().out
        assert expected in out and "private-detail" not in out and "not json" not in out

    def test_a_holiday_is_a_skip(self, tmp_path) -> None:
        labor_day = dt.datetime(2026, 9, 8, 2, 45, tzinfo=dt.UTC)
        reading = guard.read(labor_day, _store(tmp_path, dt.date(2026, 9, 7), "ok"))
        assert (reading.session, reading.postclose) == (None, "skip")

    def test_the_est_evening_reads_its_session(self, tmp_path) -> None:
        store = _store(tmp_path, dt.date(2026, 11, 10), "ok")
        for run in (
            dt.datetime(2026, 11, 11, 2, 45, tzinfo=dt.UTC),
            dt.datetime(2026, 11, 11, 7, 49, tzinfo=dt.UTC),
        ):
            reading = guard.read(run, store)
            assert (reading.session, reading.postclose) == (dt.date(2026, 11, 10), "clean")

    def test_presence_is_a_listing_never_a_head(self, tmp_path) -> None:
        """The role's list grant is prefix-conditioned, so a HEAD on an absent
        key is a 403; the guard must answer "missing" from a listing."""
        store = _store(tmp_path)

        def refuse(key: str) -> bool:
            raise PermissionError(f"HEAD {key}: 403")

        store.exists = refuse  # type: ignore[method-assign]
        assert guard.read(ON_TIME, store).postclose == "unclean"

    def test_a_naive_instant_is_refused(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="naive"):
            guard.read(dt.datetime(2026, 9, 9, 2, 45), _store(tmp_path))


class TestMain:
    def test_it_writes_the_reading_to_the_step_outputs(self, tmp_path, monkeypatch) -> None:
        output = tmp_path / "out"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        assert guard.main([], now=ON_TIME, store=_store(tmp_path, SESSION, "ok")) == 0
        assert output.read_text() == "session=2026-09-08\npostclose=clean\n"

    def test_unclean_is_a_reading_and_exits_zero(self, tmp_path, monkeypatch) -> None:
        output = tmp_path / "out"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        assert guard.main([], now=ON_TIME, store=_store(tmp_path)) == 0
        assert "postclose=unclean" in output.read_text()

    def test_a_holiday_writes_skip(self, tmp_path, monkeypatch) -> None:
        output = tmp_path / "out"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        labor_day = dt.datetime(2026, 9, 8, 2, 45, tzinfo=dt.UTC)
        assert guard.main([], now=labor_day, store=_store(tmp_path)) == 0
        assert output.read_text() == "session=\npostclose=skip\n"

    def test_the_live_path_opens_the_store_named_by_the_variable(
        self, tmp_path, monkeypatch
    ) -> None:
        _store(tmp_path, SESSION, "ok")
        monkeypatch.setenv(guard.STORE_URI_VAR, str(tmp_path / "store"))
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        assert guard.main([], now=ON_TIME) == 0

    def test_an_unset_store_fails_rather_than_reading_unclean(self, monkeypatch) -> None:
        monkeypatch.delenv(guard.STORE_URI_VAR, raising=False)
        assert guard.main([], now=ON_TIME) == 1

    def test_it_takes_no_arguments(self, tmp_path) -> None:
        assert guard.main(["--force"], now=ON_TIME, store=_store(tmp_path)) == 2
