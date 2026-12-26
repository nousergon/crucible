"""A weekly row's deadline falls on the Saturday it runs, in a holiday week too.

2026-12-25 was a Friday holiday, so the week's final session was Thursday
12-24. The sweep at 21:00 ET on 12-25 paged twelve weekly rows absent,
because "the calendar day after 12-24" was the holiday, while the weekly
was scheduled for Saturday 12-26. 2027-01-01 repeats the shape.
"""

from __future__ import annotations

import datetime as dt

from crucible.components import Deadline

WEEKLY = Deadline(anchor="next_calendar_day_at", cadence="weekly", at=dt.time(17, 30))
DAILY = Deadline(anchor="next_calendar_day_at", cadence="daily", at=dt.time(17, 30))


def test_a_holiday_friday_moves_the_weekly_deadline_to_saturday() -> None:
    # 17:30 ET on Saturday 2026-12-26 is 22:30Z.
    assert WEEKLY.due_at(dt.date(2026, 12, 24)) == dt.datetime(2026, 12, 26, 22, 30, tzinfo=dt.UTC)


def test_a_friday_session_is_due_the_next_day_as_before() -> None:
    assert WEEKLY.due_at(dt.date(2026, 12, 18)) == dt.datetime(2026, 12, 19, 22, 30, tzinfo=dt.UTC)


def test_a_daily_row_is_still_due_the_next_calendar_day() -> None:
    assert DAILY.due_at(dt.date(2026, 12, 24)) == dt.datetime(2026, 12, 25, 22, 30, tzinfo=dt.UTC)


def test_the_sentence_names_the_saturday() -> None:
    assert WEEKLY.describe(dt.date(2026, 12, 24)) == (
        "17:30 ET the Saturday after trading day 2026-12-24 (each week's final session)"
    )
