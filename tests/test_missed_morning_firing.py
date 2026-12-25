"""A morning report that never fired is detected.

GitHub's `schedule:` cron is best effort and can skip a firing. The report's deadline falls on
the next calendar day, after that day's sweep ran, so the sweep must look at the day again.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.alerts import StoreAccessError, days_to_evaluate, evaluate_absence, sweep
from crucible.components import load_registry
from crucible.keys import TRIGGER_UNKNOWN, morning_trigger_key
from crucible.manifest import manifest_key
from crucible.morning import DELIVERY_CRON_UTC_HOUR, resolve_trigger
from crucible.store import LocalStore

#: Consecutive NYSE sessions, fixed rather than derived from today.
THURSDAY = dt.date(2026, 9, 3)
FRIDAY = dt.date(2026, 9, 4)

#: Friday 21:00 ET, the sweep's own slot, one day after Thursday's report was due.
FRIDAY_SWEEP = dt.datetime(2026, 9, 5, 1, 0, tzinfo=dt.UTC)

#: When `crucible.morning.DELIVERY_CRON_UTC` fires for Thursday's report: the next calendar day.
OCCURRENCE = dt.datetime(2026, 9, 4, DELIVERY_CRON_UTC_HOUR, 0, tzinfo=dt.UTC)

#: The worst of four measured GitHub Actions cron delays. The full table is in `components.yaml`, at
#: `report.morning.deadline`.
LATENCY_FLOOR_MINUTES = 304

MORNING = "report.morning"


def _manifest(store: LocalStore, job: str, day: dt.date, discriminator: str | None = None) -> None:
    payload = {
        "schema_version": "run_manifest.v1",
        "run_id": "01JG000000000000000000000" + job[0].upper(),
        "job": job,
        "trading_day": day.isoformat(),
        "calendar_date": (discriminator or day.isoformat()),
        "status": "ok",
        "reason": "",
        "cost_usd": 0.0,
        "attempts": [{"n": 1, "reason": "initial"}],
    }
    if discriminator is not None:
        payload["discriminator"] = discriminator
    store.put_bytes(
        manifest_key(job, day.isoformat(), discriminator=discriminator),
        json.dumps(payload).encode(),
    )


def _live_shape(store: LocalStore) -> None:
    """The sweep ran on Thursday; Thursday's report, due on Friday, never arrived."""
    _manifest(store, "alerts.sweep", THURSDAY, discriminator=FRIDAY.isoformat())


def _absent(pages, job: str) -> set[dt.date]:
    return {p.trading_day for p in pages if p.job == job and p.condition == "absence"}


class TestTheMissedFiringIsSeen:
    def test_the_day_a_next_calendar_day_deadline_comes_due_is_evaluated(self, tmp_path) -> None:
        """The sweep ran on Thursday before the deadline existed; skipping days it ran on would
        never check Thursday again.
        """
        store = LocalStore(tmp_path)
        _live_shape(store)
        assert THURSDAY in days_to_evaluate(store, FRIDAY_SWEEP)

    def test_an_undelivered_morning_report_pages_absence(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _live_shape(store)
        assert THURSDAY in _absent(evaluate_absence(store, now=FRIDAY_SWEEP), MORNING)

    def test_the_same_store_with_the_report_delivered_pages_nothing_for_it(self, tmp_path) -> None:
        """The detector stays quiet on a healthy store."""
        store = LocalStore(tmp_path)
        _live_shape(store)
        _manifest(store, MORNING, THURSDAY, discriminator=FRIDAY.isoformat())
        assert _absent(evaluate_absence(store, now=FRIDAY_SWEEP), MORNING) == set()

    def test_the_sweep_is_not_blind_before_it_first_ran(self, tmp_path) -> None:
        """A cold start reports only today, never a backlog of pages."""
        store = LocalStore(tmp_path)
        assert days_to_evaluate(store, FRIDAY_SWEEP) == [FRIDAY]


class TestTheDeadlineComesFromAMeasurement:
    def test_the_registry_allows_at_least_the_measured_account_envelope(self) -> None:
        """A tighter deadline would page almost daily about GitHub's scheduler, not about missing
        reports.
        """
        deadline = load_registry()[MORNING].deadline
        assert deadline is not None
        slack = (deadline.due_at(THURSDAY) - OCCURRENCE).total_seconds() / 60
        assert slack >= LATENCY_FLOOR_MINUTES

    def test_the_deadline_is_still_the_same_calendar_morning(self) -> None:
        """Past the next occurrence, one absent day could hide behind the following one."""
        deadline = load_registry()[MORNING].deadline
        assert deadline is not None
        assert deadline.due_at(THURSDAY) < OCCURRENCE + dt.timedelta(hours=24)


class TestTheCalibratedThresholdChangesTheReading:
    """A report 300 minutes late is within the measured cron delay: on time at the 360-minute
    deadline, absent at the earlier 210-minute one.
    """

    ARRIVAL = OCCURRENCE + dt.timedelta(minutes=300)

    def test_the_new_360_minute_deadline_reads_a_300_minute_arrival_as_on_time(self) -> None:
        deadline = load_registry()[MORNING].deadline
        assert deadline is not None
        assert self.ARRIVAL <= deadline.due_at(THURSDAY)

    def test_the_original_210_minute_deadline_would_have_read_it_as_absent(self) -> None:
        from crucible.components import Deadline

        old_deadline = Deadline(anchor="next_calendar_day_at", cadence="daily", at=dt.time(9, 30))
        assert self.ARRIVAL > old_deadline.due_at(THURSDAY)

    def test_the_two_readings_differ(self) -> None:
        """The same arrival gets a different verdict from each constant."""
        from crucible.components import Deadline

        new_deadline = load_registry()[MORNING].deadline
        assert new_deadline is not None
        old_deadline = Deadline(anchor="next_calendar_day_at", cadence="daily", at=dt.time(9, 30))

        new_reads_on_time = self.ARRIVAL <= new_deadline.due_at(THURSDAY)
        old_reads_on_time = self.ARRIVAL <= old_deadline.due_at(THURSDAY)

        assert new_reads_on_time is True
        assert old_reads_on_time is False
        assert new_reads_on_time != old_reads_on_time


class _Unlistable(LocalStore):
    """A store whose listing fails for ONE prefix. Everything else works."""

    def __init__(self, root, blocked: str) -> None:
        super().__init__(root)
        self._blocked = blocked

    def list_keys(self, prefix: str):
        if prefix.startswith(self._blocked):
            raise PermissionError("AccessDenied: s3:ListBucket")
        return super().list_keys(prefix)


class TestCouldNotAskIsNotNothingThere:
    """A failed listing says something about our access, not that the report is absent."""

    def test_an_unreadable_prefix_does_not_become_an_absence_page(self, tmp_path) -> None:
        store = _Unlistable(tmp_path, f"runs/{MORNING}/")
        _live_shape(store)
        faults: list[str] = []
        pages = evaluate_absence(store, now=FRIDAY_SWEEP, access_faults=faults)
        assert _absent(pages, MORNING) == set()
        assert any("could not be read" in f for f in faults)

    def test_an_unreadable_prefix_raises_rather_than_reading_as_covered(self, tmp_path) -> None:
        store = _Unlistable(tmp_path, f"runs/{MORNING}/")
        _live_shape(store)
        with pytest.raises(StoreAccessError, match=MORNING):
            evaluate_absence(store, now=FRIDAY_SWEEP)

    def test_one_unreadable_prefix_does_not_withhold_the_other_pages(
        self, tmp_path, transport
    ) -> None:
        """The sweep sends every page it did observe, then fails loudly."""
        store = _Unlistable(tmp_path, f"runs/{MORNING}/")
        _live_shape(store)
        with pytest.raises(StoreAccessError):
            sweep(store, now=FRIDAY_SWEEP, transport=transport, sweep_run_id="0" * 26)
        assert transport.pages, "pages observed before the fault were withheld"


class TestTheTriggerIsEvidence:
    """Records whether a schedule or a person started the delivery; the run manifest cannot say."""

    def test_the_platforms_own_variable_wins(self) -> None:
        """A workflow cannot override `GITHUB_*`, so a dispatched run cannot claim to be
        scheduled.
        """
        assert (
            resolve_trigger(
                {"GITHUB_EVENT_NAME": "workflow_dispatch", "CRUCIBLE_TRIGGER": "schedule"}
            )
            == "workflow_dispatch"
        )

    def test_a_non_github_dispatcher_can_still_say(self) -> None:
        assert resolve_trigger({"CRUCIBLE_TRIGGER": "eventbridge"}) == "eventbridge"

    def test_an_invocation_that_said_nothing_is_recorded_as_unknown(self) -> None:
        assert resolve_trigger({}) == TRIGGER_UNKNOWN

    def test_a_trigger_that_is_not_key_safe_is_refused(self) -> None:
        """It becomes an S3 key segment."""
        with pytest.raises(ValueError, match="not a usable trigger name"):
            resolve_trigger({"GITHUB_EVENT_NAME": "../../etc"})

    def test_the_predicate_key_is_the_answer_itself(self) -> None:
        """The trigger is in the key, so an S3 `exists` check answers without reading the body."""
        key = morning_trigger_key("2026-09-03", "2026-09-04", "schedule")
        assert key == "runs/report.morning/2026-09-03/2026-09-04/trigger.schedule"

    def test_the_evidence_is_not_a_manifest(self) -> None:
        """As a manifest it would satisfy the very absence check it supports."""
        from crucible.keys import is_manifest_key

        assert not is_manifest_key(morning_trigger_key("2026-09-03", "2026-09-04", "schedule"))
