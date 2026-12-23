"""Start one requested job."""

import os
from typing import Literal, NotRequired, TypedDict

from crucible.dispatcher.bootstrap import Attempt, Dispatch
from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import WEEKLY_JOB
from crucible.dispatcher.launch import (
    Machine,
    NoSpotCapacityError,
    launch_on_demand,
    launch_on_spot,
    record_dispatch,
    template_version,
)
from crucible.dispatcher.weekly_arc import latest_weekly_run

FIRST_ATTEMPT: Attempt = {"n": 1, "reason": "initial"}


class JobRequest(TypedDict):
    """What a schedule, a rule or a person sends to start a job."""

    job: str
    args: NotRequired[str]
    requested_by: NotRequired[str]
    #: Skips spot, for a job that would outlive it.
    market: NotRequired[Literal["on-demand"]]
    #: Starts the weekly job only over a week that reads failed. An absent week is its schedule's.
    only_if_failed: NotRequired[bool]


def start_job(context: Context, request: JobRequest) -> dict[str, object]:
    """Start the job on one machine and record it, or say why nothing was started.

    Raises when the machine or its record fails: an error that was only logged would make a missed
    job look like one that was never due.
    """
    job, market = request["job"], request.get("market")
    if market not in (None, "on-demand"):
        raise ValueError(f"market must be absent (spot first) or 'on-demand', got {market!r}")
    week = _week_status(context, request)
    if week == "ok" or (request.get("only_if_failed") and week != "failed"):
        return {"instance_id": None, "job": job, "skipped": f"weekly arc reads {week!r}"}

    dispatch = Dispatch(job, request.get("args", ""), os.urandom(16).hex(), [FIRST_ATTEMPT])
    requested_by = request.get("requested_by")
    if market is None:
        with template_version(context, dispatch) as version:
            machine = _launch_spot_first(context, dispatch, version)
            record_dispatch(context, dispatch, machine, requested_by=requested_by)
    else:
        machine = launch_on_demand(context, dispatch, reason="RequestedOnDemand")
        record_dispatch(context, dispatch, machine, requested_by=requested_by)
    return {
        "instance_id": machine.instance_id,
        "job": job,
        "dispatch_id": dispatch.dispatch_id,
    }


def _launch_spot_first(context: Context, dispatch: Dispatch, version: str) -> Machine:
    try:
        return launch_on_spot(context, dispatch, version)
    except NoSpotCapacityError as none:
        return launch_on_demand(context, dispatch, reason=none.reason)


def _week_status(context: Context, request: JobRequest) -> object:
    """The week's status for a weekly run that resumes the latest week, else nothing.

    Saves a machine when the week is already done. The machine itself makes the real decision.
    """
    words = request.get("args", "").split()
    if request["job"] != WEEKLY_JOB or "--skip-if-ok" not in words or "--date" in words:
        return None
    return latest_weekly_run(context).status
