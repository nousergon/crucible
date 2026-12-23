"""What the store says about the latest week's run of the weekly job."""

import datetime as dt
from typing import NamedTuple

from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import STORE_ROOT, WEEKLY_JOB

#: New York's offset from UTC in winter. In summer the date is a day behind for one hour a night.
NEW_YORK_OFFSET = dt.timedelta(hours=-5)
SATURDAY = 5


class WeeklyRun(NamedTuple):
    """The day a week's run is filed under, its status and its reason. No status: unreadable."""

    day: str
    status: object
    reason: str


def latest_weekly_run(context: Context) -> WeeklyRun:
    """The run filed under the latest week's Friday, or its Thursday when Friday was a holiday.

    Weekday arithmetic only. The machine owns the exchange calendar and decides again.
    """
    friday, thursday = _candidate_days(context.now())
    for day in (friday, thursday):
        name = f"{STORE_ROOT}runs/{WEEKLY_JOB}/{day}/run.json"
        try:
            manifest = context.read_document(name)
            status = manifest.get("status")
        except Exception as error:  # noqa: BLE001 - logged, and an unreadable week launches the job
            print(f"weekly pre-check: {name} unread ({type(error).__name__})")
            continue
        print(f"weekly pre-check: {name} reads {status!r}")
        return WeeklyRun(day, status, str(manifest.get("reason") or ""))
    return WeeklyRun(friday, None, "")


def _candidate_days(now: dt.datetime) -> tuple[str, str]:
    today = (now + NEW_YORK_OFFSET).date()
    saturday = today - dt.timedelta(days=(today.weekday() - SATURDAY) % 7)
    friday, thursday = (saturday - dt.timedelta(days=back) for back in (1, 2))
    return friday.isoformat(), thursday.isoformat()
