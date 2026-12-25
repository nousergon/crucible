"""A deadline says when a manifest is due; the cadence says on which days.

Without the cadence, every weekly job is reported absent on the other weekdays, and the noise
hides the real page.
"""

from __future__ import annotations

import datetime as dt

import pytest

from crucible.alerts import evaluate_absence
from crucible.calendar import NonTradingDayKeyError, is_trading_day, is_week_final_trading_day
from crucible.components import CADENCES, NYSE_TZ, Deadline, load_registry
from crucible.store import LocalStore

#: A Tuesday. Mid-week: a weekly row binds to Friday and is not due here.
MIDWEEK = dt.date(2026, 9, 8)
#: The Friday that closes MIDWEEK's week.
WEEK_FINAL = dt.date(2026, 9, 11)

WEEKLY_ROWS = frozenset(
    {"console", "data.weekly", "drift", "experiment.grade", "experiment.run", "report", "weekly"}
)


class TestTheWeekFinalSessionIsReadFromTheCalendar:
    def test_a_friday_closes_its_week(self) -> None:
        assert is_week_final_trading_day(dt.date(2026, 9, 11))

    def test_a_tuesday_does_not(self) -> None:
        assert not is_week_final_trading_day(MIDWEEK)

    def test_a_short_holiday_week_moves_the_final_session_off_friday(self) -> None:
        """2026-07-03 is a holiday, so that week ends on Thursday. A `weekday() == 4` check would
        skip the week.
        """
        assert is_week_final_trading_day(dt.date(2026, 7, 2))
        assert not is_week_final_trading_day(dt.date(2026, 7, 1))

    def test_a_non_session_is_a_raise_not_a_false(self) -> None:
        """`False` would read as "not due today", hiding the caller's bug."""
        with pytest.raises(NonTradingDayKeyError):
            is_week_final_trading_day(dt.date(2026, 9, 12))  # a Saturday


class TestEveryDeadlineDeclaresItsCadence:
    def test_the_registry_leaves_none_undeclared(self) -> None:
        for name, component in load_registry().items():
            if component.deadline is None:
                continue
            assert component.deadline.cadence in CADENCES, name

    def test_the_prose_schedule_and_the_machine_cadence_agree(self) -> None:
        """A row whose `schedule` text says weekly must not be graded daily."""
        for name, component in load_registry().items():
            if component.deadline is None:
                continue
            assert component.schedule is not None
            says_weekly = component.schedule.lower().startswith("weekly")
            assert says_weekly == (component.deadline.cadence == "weekly"), (
                f"{name}: schedule reads {component.schedule!r} but its deadline cadence "
                f"is {component.deadline.cadence!r}. One of the two is wrong, and the "
                "prose is not the one anything reads."
            )

    def test_a_deadline_row_without_a_cadence_is_refused(self) -> None:
        """A default would let an omission read as a declaration."""
        with pytest.raises(ValueError, match="declares no `cadence`"):
            Deadline.from_yaml({"anchor": "close_plus", "offset_hours": 3})

    def test_a_cadence_outside_the_closed_set_is_refused(self) -> None:
        with pytest.raises(ValueError, match="is not a deadline cadence"):
            Deadline(anchor="close_plus", cadence="fortnightly", offset_hours=3)


class TestAWeeklyRowIsNotPagedMidWeek:
    def _absent_jobs(self, tmp_path, trading_day: dt.date) -> set[str]:
        """Every job reported absent for ``trading_day`` against an empty store, so only what was
        due decides.
        """
        store = LocalStore(tmp_path)
        # With no sweep manifests, `days_to_evaluate` grades only today's trading day.
        pages = evaluate_absence(store, now=self._close_of(trading_day))
        return {page.job for page in pages}

    @staticmethod
    def _close_of(trading_day: dt.date) -> dt.datetime:
        """One minute before the next session's close.

        Every deadline for ``trading_day`` has passed by then, and it is still the current
        session.
        """
        following = trading_day + dt.timedelta(days=1)
        while not is_trading_day(following):
            following += dt.timedelta(days=1)
        return dt.datetime.combine(following, dt.time(15, 59), tzinfo=NYSE_TZ)

    def test_no_weekly_row_appears_on_a_midweek_trading_day(self, tmp_path) -> None:
        assert not (self._absent_jobs(tmp_path, MIDWEEK) & WEEKLY_ROWS)

    def test_every_weekly_row_appears_on_the_week_final_session(self, tmp_path) -> None:
        """A cadence that only ever suppressed would be a mute, not a schedule."""
        assert WEEKLY_ROWS <= self._absent_jobs(tmp_path, WEEK_FINAL)

    def test_the_daily_rows_are_paged_on_both(self, tmp_path) -> None:
        """The cadence must not suppress `data.daily`, which is due every trading day."""
        assert "data.daily" in self._absent_jobs(tmp_path, MIDWEEK)
        assert "data.daily" in self._absent_jobs(tmp_path, WEEK_FINAL)
