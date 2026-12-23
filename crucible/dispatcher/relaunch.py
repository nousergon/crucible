"""Give a job its next machine when EC2 or its own boot took the first one.

The lost machine cannot do this itself, so EC2's events about it arrive here. They name only an
instance, and every instance of the account sends them.
"""

import datetime as dt
from typing import cast

from crucible.dispatcher.aws import Instance
from crucible.dispatcher.bootstrap import RELAUNCH_MARK, Attempt, Dispatch
from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import (
    DISPATCH_ROOT,
    EXIT_RECORD_SUFFIX,
    MAX_ATTEMPTS,
    SPOT_INTERRUPTION,
    SYSTEM,
)
from crucible.dispatcher.fixer import wake_for_failed_week
from crucible.dispatcher.launch import DISPATCH_ID_TAG, launch_on_demand, record_dispatch

#: The stub's three fetches and its page end well within this time, boot included. A later shutdown
#: is one of the real bootstrap, which does its own recording.
STUB_WINDOW = dt.timedelta(seconds=600)
OWN_SHUTDOWN = "Client.InstanceInitiatedShutdown"


def relaunch_reclaimed(context: Context, instance_id: str) -> dict[str, object]:
    """EC2 is about to take a spot machine: start the job's next attempt on demand.

    On demand, because the retry is the last one and must not be reclaimed too.
    """
    lost = _crucible_machine(context, instance_id)
    if lost is None:
        return _not_relaunched(instance_id)
    job, prior = _dispatch_of(lost)
    record = context.read_document(f"{DISPATCH_ROOT}{job}/{prior}.json")
    attempts = cast("list[Attempt]", record["attempts"])
    if len(attempts) >= MAX_ATTEMPTS:
        print(
            f"{job} attempt {len(attempts)} on {instance_id} lost with the ladder exhausted; "
            "crucible.runner writes its failed manifest"
        )
        return _not_relaunched(instance_id)
    number = len(attempts) + 1
    successor = Dispatch(
        job,
        cast("str", record["args"]),
        f"{prior}{RELAUNCH_MARK}{number}",
        [*attempts, {"n": number, "reason": SPOT_INTERRUPTION}],
    )
    return _relaunch(
        context,
        successor,
        metric_reason="SpotInterruption",
        requested_by="event:spot-interruption-warning",
        retry_of={
            "dispatch_id": prior,
            "instance_id": instance_id,
            "reason": SPOT_INTERRUPTION,
        },
    )


def handle_shutdown(context: Context, instance_id: str) -> dict[str, object]:
    """A machine is shutting down: wake the fixer for a failed week, relaunch a failed boot.

    A boot that died in the stub never started the job, so its relaunch adds no attempt.
    """
    lost = _crucible_machine(context, instance_id)
    if lost is None:
        return _not_relaunched(instance_id)
    job, prior = _dispatch_of(lost)
    wake_for_failed_week(context, job, prior)
    if why := _why_not_a_failed_boot(context, lost, job, prior):
        print(f"{job} {prior} on {instance_id}: {why}; not re-dispatched")
        return _not_relaunched(instance_id)
    record = context.read_document(f"{DISPATCH_ROOT}{job}/{prior}.json")
    attempts = cast("list[Attempt]", record["attempts"])
    if len(attempts) >= MAX_ATTEMPTS or record.get("retry_of"):
        print(
            f"{job} attempt {len(attempts)} on {instance_id} lost with the ladder exhausted; "
            "the stub paged it"
        )
        return _not_relaunched(instance_id)
    successor = Dispatch(
        job,
        cast("str", record["args"]),
        f"{prior}{RELAUNCH_MARK}{len(attempts) + 1}",
        attempts,
    )
    return _relaunch(
        context,
        successor,
        metric_reason="BootstrapFetch",
        requested_by="event:bootstrap-stub-shutdown",
        retry_of={
            "dispatch_id": prior,
            "instance_id": instance_id,
            "reason": "bootstrap_fetch",
        },
    )


def _relaunch(
    context: Context,
    successor: Dispatch,
    *,
    metric_reason: str,
    requested_by: str,
    retry_of: dict[str, str],
) -> dict[str, object]:
    # Both events build the same successor id, and EC2 starts one machine per client token.
    machine = launch_on_demand(
        context, successor, reason=metric_reason, client_token=successor.dispatch_id
    )
    record_dispatch(context, successor, machine, requested_by=requested_by, retry_of=retry_of)
    return {
        "instance_id": machine.instance_id,
        "job": successor.job,
        "dispatch_id": successor.dispatch_id,
        "retry_of": retry_of["instance_id"],
    }


def _crucible_machine(context: Context, instance_id: str) -> Instance | None:
    found = context.ec2.describe_instances(InstanceIds=[instance_id])
    instance = found["Reservations"][0]["Instances"][0]
    if _tags(instance).get("system") == SYSTEM:
        return instance
    print(f"interruption warning for {instance_id}: not system={SYSTEM}; not re-dispatched")
    return None


def _dispatch_of(instance: Instance) -> tuple[str, str]:
    """The job and dispatch id a machine carries. Raises on one of ours without them."""
    tags = _tags(instance)
    return tags["job"], tags[DISPATCH_ID_TAG]


def _tags(instance: Instance) -> dict[str, str]:
    return {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}


def _why_not_a_failed_boot(
    context: Context, instance: Instance, job: str, prior: str
) -> str | None:
    """Nothing when the machine shut itself down in the stub and has no successor yet."""
    code = instance.get("StateReason", {}).get("Code")
    if code != OWN_SHUTDOWN:
        return f"state reason {code}, not the box's own shutdown"
    age = int((context.now() - instance["LaunchTime"]).total_seconds())
    if age > STUB_WINDOW.total_seconds():
        return f"shut down {age}s after launch, past the stub's window"
    stem = f"{DISPATCH_ROOT}{job}/{prior}"
    endings = {item["Key"].removeprefix(stem) for item in context.listed(stem)}
    if EXIT_RECORD_SUFFIX in endings:
        return "its exit record exists, so the real bootstrap ran"
    if f"{RELAUNCH_MARK}{MAX_ATTEMPTS}.json" in endings:
        return "already re-dispatched"
    return None


def _not_relaunched(instance_id: str) -> dict[str, object]:
    return {"instance_id": instance_id, "redispatched": False}
