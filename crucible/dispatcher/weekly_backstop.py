"""Run a failed week again from schedules that fire anyway, a few times at most."""

import re

from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import (
    BACKSTOP_EXHAUSTED_NAME,
    BACKSTOP_ROOT,
    FAILED_STAGE_WORDS,
    WEEKLY_JOB,
)
from crucible.dispatcher.jobs import start_job
from crucible.dispatcher.weekly_arc import latest_weekly_run

#: The schedules that carry the backstop, by the name each puts in its request.
CARRIERS = {"schedule:data-daily": "data-daily", "schedule:heartbeat": "heartbeat"}
#: Relaunches per week. After the last one, a marker asks for an incident.
LIMIT = 3
MAX_REASON = 2000


def redrive_failed_week(context: Context, requested_by: str | None) -> dict[str, object] | None:
    """Relaunch the latest week when it reads failed. Nothing for any other request.

    The machine's own lease makes a duplicate launch harmless. Raises when the week cannot be read:
    the function's error alarm then pages, where a quiet answer would leave a failed week waiting.
    """
    carrier = CARRIERS.get(requested_by or "")
    if carrier is None:
        return None
    day, status, reason, unread = latest_weekly_run(context)
    if unread:
        raise RuntimeError(f"the weekly backstop does not know if the week is done: {unread}")
    if status != "failed":
        return {"week": day, "backstop": f"arc reads {status!r}"}
    folder = f"{BACKSTOP_ROOT}{day}/"
    markers = {item["Key"].removeprefix(folder) for item in context.listed(folder)}
    tries = sum(name.startswith("attempt-") for name in markers)
    if tries >= LIMIT:
        if BACKSTOP_EXHAUSTED_NAME not in markers:
            _ask_for_incident(context, folder, day, tries, reason)
        return {"week": day, "backstop": f"exhausted after {tries}"}
    return _relaunch(context, folder, day, tries + 1, reason, carrier)


def _relaunch(
    context: Context, folder: str, day: str, number: int, reason: str, carrier: str
) -> dict[str, object]:
    # The marker comes first: a launch that went uncounted would be an unlimited retry.
    context.write_document(
        f"{folder}attempt-{number}.json",
        {
            "week": day,
            "n": number,
            "reason": reason[-MAX_REASON:],
            "written_at": context.now_text(),
        },
    )
    launched = start_job(
        context,
        {
            "job": WEEKLY_JOB,
            "args": "--skip-if-ok",
            "requested_by": f"backstop:{carrier}:{day}",
            "only_if_failed": True,
        },
    )
    outcome = launched.get("dispatch_id") or launched.get("skipped")
    print(f"weekly backstop {day}: attempt {number} -> {outcome!r}")
    return {"week": day, "backstop": f"attempt {number}", "launched": launched}


def _ask_for_incident(context: Context, folder: str, day: str, tries: int, reason: str) -> None:
    """Write the one marker per week that crucible's morning report files as an incident."""
    context.write_document(
        folder + BACKSTOP_EXHAUSTED_NAME,
        {
            "schema": "weekly_backstop_exhausted.v1",
            "week": day,
            "attempts": tries,
            "failed_stage": _failed_stage(reason),
            "reason": reason[-MAX_REASON:],
            "written_at": context.now_text(),
        },
    )
    print(f"weekly backstop {day}: exhausted after {tries}; incident marker written")


def _failed_stage(reason: str) -> str | None:
    """The job of the stage a weekly run stopped at, without its slot."""
    found = re.search(re.escape(FAILED_STAGE_WORDS) + r"([^ \[]*)", reason)
    return (found and found.group(1)) or None
