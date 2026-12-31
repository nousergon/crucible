"""The function's entry point: `crucible.dispatcher.handler.handler`."""

from typing import NotRequired, TypedDict, cast

from crucible.dispatcher.aws import LambdaContext
from crucible.dispatcher.context import Context, current_context
from crucible.dispatcher.jobs import JobRequest, start_job
from crucible.dispatcher.relaunch import handle_shutdown, relaunch_reclaimed
from crucible.dispatcher.trading_faults import Alert, wake_for_trading_fault
from crucible.dispatcher.weekly_backstop import redrive_failed_week

InstanceDetail = TypedDict("InstanceDetail", {"instance-id": str})


class InstanceEvent(TypedDict):
    detail: InstanceDetail


class AlertEvent(TypedDict):
    time: str
    detail: NotRequired[Alert]


def handler(event: dict[str, object], invocation: LambdaContext) -> dict[str, object]:
    """Answer an EC2 or alert event by its type. Anything else is a request to start a job."""
    context = current_context(invocation.aws_request_id)
    match event.get("detail-type"):
        case "EC2 Spot Instance Interruption Warning":
            return relaunch_reclaimed(context, _instance_id(event))
        case "EC2 Instance State-change Notification":
            return handle_shutdown(context, _instance_id(event))
        case "nousergon.alert.v1":
            alert = cast("AlertEvent", event)
            return wake_for_trading_fault(context, alert.get("detail", {}), alert["time"])
        case _:
            return _start_requested_job(context, cast("JobRequest", event))


def _instance_id(event: dict[str, object]) -> str:
    return cast("InstanceEvent", event)["detail"]["instance-id"]


def _start_requested_job(context: Context, request: JobRequest) -> dict[str, object]:
    result = start_job(context, request)
    if "skipped" in result:
        return result
    # After the job's own launch, so a failure here cannot keep the job from starting.
    backstop = redrive_failed_week(context, request.get("requested_by"))
    return result | ({"weekly_backstop": backstop} if backstop else {})
