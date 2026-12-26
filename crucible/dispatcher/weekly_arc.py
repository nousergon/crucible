"""What the store says about the latest week's run of the weekly job."""

import datetime as dt
from typing import NamedTuple

from crucible.dispatcher.context import NEW_YORK_OFFSET, Context
from crucible.dispatcher.contract import STORE_ROOT, WEEKLY_JOB

SATURDAY = 5


class WeeklyRun(NamedTuple):
    """The day a week's run is filed under, its status and its reason.

    No status: there is no run, or `unread` says why its record could not be read.
    """

    day: str
    status: object = None
    reason: str = ""
    unread: str | None = None


def latest_weekly_run(context: Context) -> WeeklyRun:
    """The run filed under the latest week's Friday, or its Thursday when Friday was a holiday.

    Weekday arithmetic only. The machine owns the exchange calendar and decides again.
    A record that cannot be read ends the search: another day's run says nothing about it.
    """
    friday, thursday = _candidate_days(context.now())
    for day in (friday, thursday):
        name = f"{STORE_ROOT}runs/{WEEKLY_JOB}/{day}/run.json"
        try:
            if not context.listed(name):
                print(f"weekly pre-check: {name} is absent")
                continue
            manifest = context.read_document(name)
            status = manifest.get("status")
        except Exception as error:  # noqa: BLE001 - each caller decides what an unread week means
            why = f"{name} unread ({type(error).__name__})"
            print(f"weekly pre-check: {why}")
            return WeeklyRun(day, unread=why)
        print(f"weekly pre-check: {name} reads {status!r}")
        return WeeklyRun(day, status, str(manifest.get("reason") or ""))
    return WeeklyRun(friday)


def _candidate_days(now: dt.datetime) -> tuple[str, str]:
    today = (now + NEW_YORK_OFFSET).date()
    saturday = today - dt.timedelta(days=(today.weekday() - SATURDAY) % 7)
    friday, thursday = (saturday - dt.timedelta(days=back) for back in (1, 2))
    return friday.isoformat(), thursday.isoformat()
