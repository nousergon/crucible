"""Wake the agent that repairs failed pipelines, through the fleet's router function."""

import json

from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import DISPATCH_ROOT, EXIT_RECORD_SUFFIX, SYSTEM, WEEKLY_JOB
from crucible.dispatcher.weekly_arc import latest_weekly_run

PLAYBOOK = "sf-watch"
MAX_DETAIL = 2000


def wake_fixer(
    context: Context,
    pipeline: str,
    *,
    dispatch_id: str,
    run_date: str,
    failed_state: str,
    cause: str,
    detail: str,
) -> None:
    """Send one failure to the router and do not wait for the repair."""
    payload = {
        "pipeline_name": f"{SYSTEM}-{pipeline}",
        "cadence_slug": f"crucible_{pipeline}",
        "dispatch_id": dispatch_id,
        "run_date": run_date,
        "failed_state": failed_state,
        "is_preflight": "false",
        "cause": cause,
        "failed_state_detail": detail,
        "watch_log_key": f"consolidated/crucible_{pipeline}_sf_watch/{run_date}.json",
    }
    context.functions.invoke(
        FunctionName=context.settings.sf_watch_router_function,
        InvocationType="Event",
        Payload=json.dumps({"playbook": PLAYBOOK, "payload": payload}).encode("utf-8"),
    )


def wake_for_failed_week(context: Context, job: str, dispatch_id: str) -> None:
    """Wake the fixer when a weekly machine shut down after a failed run."""
    if job != WEEKLY_JOB or not context.settings.sf_watch_router_function:
        return
    stem = f"{DISPATCH_ROOT}{WEEKLY_JOB}/{dispatch_id}"
    if not context.listed(stem + EXIT_RECORD_SUFFIX):
        print(f"weekly {dispatch_id}: no exit record; sf-watch not woken")
        return
    finish = context.read_document(stem + EXIT_RECORD_SUFFIX)
    request = context.read_document(stem + ".json")
    if why := _why_not_to_wake(finish, request):
        print(f"weekly {dispatch_id}: {why}; sf-watch not woken")
        return
    day = latest_weekly_run(context).day
    cause = f"{finish.get('exit_class')}: exit {finish.get('exit_code')}"
    detail = str(finish.get("last_error_line") or finish.get("console_tail") or "")
    wake_fixer(
        context,
        "weekly",
        dispatch_id=dispatch_id,
        run_date=day,
        failed_state="weekly",
        cause=cause,
        detail=detail[-MAX_DETAIL:],
    )
    print(f"weekly {dispatch_id} failed ({cause}): sf-watch woken for {day}")


def _why_not_to_wake(finish: dict[str, object], request: dict[str, object]) -> str | None:
    if finish.get("exit_code") == 0:
        return "exit 0"
    if finish.get("exit_class") == "spot_reclaimed":
        return "a spot reclaim"
    # One failure must not chain fixers. The weekly backstop retries instead.
    if str(request.get("requested_by") or "").startswith(f"{PLAYBOOK}:"):
        return "the fixer's own rerun"
    return None
