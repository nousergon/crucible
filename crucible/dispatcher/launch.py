"""Start one machine: spot capacity first, on demand when no spot pool has any."""

import base64
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from crucible.dispatcher.aws import FleetInstances, Instance, Tag
from crucible.dispatcher.bootstrap import Dispatch, publish_and_stub
from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import SYSTEM

#: Every reason EC2 gives for having no spot capacity. Any other reason buys nothing: a refused
#: permission must not look like a busy afternoon on the bill.
CAPACITY_ERRORS = (
    "InsufficientInstanceCapacity",
    "SpotMaxPriceTooLow",
    "MaxSpotInstanceCountExceeded",
    "InsufficientSpotRequestCapacity",
)
#: What a single pool of a fleet may answer: also a type that one zone does not offer.
POOL_ERRORS = (*CAPACITY_ERRORS, "Unsupported")

#: Marks the template versions made here, so the next dispatch does not take one as its source.
VERSION_MARK = f"{SYSTEM} dispatch "
#: The most versions one answer lists.
MAX_VERSIONS = 200

DISPATCH_ID_TAG = "crucible:dispatch-id"


class NoSpotCapacityError(Exception):
    """No pool could start a spot machine; `reason` is EC2's code for it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Machine:
    """A started machine and where EC2 put it, without the facts EC2 left out."""

    instance_id: str
    placed: dict[str, str]


def already_launched(context: Context, dispatch: Dispatch) -> Machine | None:
    """The machine an earlier delivery of the same request started, in whatever state it is now.

    EC2 is asked, not the store: the delivery may have failed before it wrote its record.
    """
    found = context.ec2.describe_instances(
        Filters=[{"Name": f"tag:{DISPATCH_ID_TAG}", "Values": [dispatch.dispatch_id]}]
    )
    for reservation in found["Reservations"]:
        for instance in reservation["Instances"]:
            return Machine(instance["InstanceId"], _place(instance))
    return None


def launch_on_spot(context: Context, dispatch: Dispatch, version: str) -> Machine:
    """Ask for one machine in the best pool of every candidate type in every default subnet.

    One request over all pools lets EC2 weigh the chance of a reclaim. A request per type would put
    machines started together into one pool, to be reclaimed together.
    """
    subnets = _default_subnets(context)
    fleet = context.ec2.create_fleet(
        Type="instant",
        TargetCapacitySpecification={
            "TotalTargetCapacity": 1,
            "DefaultTargetCapacityType": "spot",
        },
        SpotOptions={"AllocationStrategy": "price-capacity-optimized"},
        LaunchTemplateConfigs=[
            {
                "LaunchTemplateSpecification": {
                    "LaunchTemplateId": context.settings.launch_template_id,
                    "Version": version,
                },
                "Overrides": [
                    {"InstanceType": instance_type, "SubnetId": subnet}
                    for instance_type in context.settings.candidate_types
                    for subnet in subnets
                ],
            }
        ],
        TagSpecifications=_tag_specifications(dispatch),
    )
    for started in fleet.get("Instances", []):
        if ids := started.get("InstanceIds"):
            return Machine(ids[0], _spot_place(started))
    codes = [error.get("ErrorCode", "") for error in fleet.get("Errors", [])]
    if not codes or any(code not in POOL_ERRORS for code in codes):
        raise RuntimeError(
            f"CreateFleet placed nothing and not for capacity: {fleet.get('Errors')!r}"
        )
    raise NoSpotCapacityError(next((c for c in codes if c in CAPACITY_ERRORS), codes[0]))


def launch_on_demand(
    context: Context, dispatch: Dispatch, *, reason: str, client_token: str | None = None
) -> Machine:
    """Buy one machine of the first candidate type, and count it with the reason.

    With a `client_token`, a second delivery of the same event gets the same machine.
    """
    _count_on_demand(context, dispatch.job, reason)
    result = context.ec2.run_instances(
        **({"ClientToken": client_token} if client_token else {}),
        **_instance_profile(context, dispatch),
        MinCount=1,
        MaxCount=1,
        LaunchTemplate={
            "LaunchTemplateId": context.settings.launch_template_id,
            "Version": "$Latest",
        },
        InstanceType=context.settings.candidate_types[0],
        InstanceMarketOptions={},
        TagSpecifications=_tag_specifications(dispatch),
        # Plain text: for this call alone botocore does the base64 encoding.
        UserData=publish_and_stub(context, dispatch),
    )
    started = result["Instances"][0]
    return Machine(started["InstanceId"], _place(started))


@contextmanager
def template_version(context: Context, dispatch: Dispatch) -> Generator[str]:
    """A launch template version that carries this dispatch's user data, removed afterwards.

    CreateFleet takes no user data of its own. The source is the newest version not made here:
    neither the template's default nor its latest version is reliably the deployed one.
    """
    template = context.settings.launch_template_id
    made = context.ec2.create_launch_template_version(
        LaunchTemplateId=template,
        SourceVersion=str(_deployed_version(context)),
        VersionDescription=VERSION_MARK + dispatch.dispatch_id,
        LaunchTemplateData={
            "UserData": base64.b64encode(publish_and_stub(context, dispatch).encode()).decode(),
            **_instance_profile(context, dispatch),
        },
    )
    version = str(made["LaunchTemplateVersion"]["VersionNumber"])
    try:
        yield version
    finally:
        _remove_version(context, version)


def record_dispatch(
    context: Context,
    dispatch: Dispatch,
    machine: Machine,
    *,
    requested_by: str | None,
    retry_of: dict[str, str] | None = None,
) -> None:
    """Write that this job was started, by whom and where.

    crucible's alerts compare this record with the runs that finished. A caller that gave no name is
    left out: a placeholder would read as an answer.
    """
    record: dict[str, object] = {
        "schema_version": "dispatch_record.v1",
        "job": dispatch.job,
        "args": dispatch.args,
        "instance_id": machine.instance_id,
        "dispatched_at_utc": context.now_text(),
        "attempts": dispatch.attempts,
        "placed": machine.placed,
    }
    if requested_by:
        record["requested_by"] = requested_by
    if retry_of:
        record["retry_of"] = retry_of
    context.write_document(dispatch.record_stem + ".json", record, sort_keys=True)


def _default_subnets(context: Context) -> list[str]:
    found = context.ec2.describe_subnets(Filters=[{"Name": "default-for-az", "Values": ["true"]}])
    subnets = [subnet["SubnetId"] for subnet in found["Subnets"]]
    if not subnets:
        raise RuntimeError(
            "no default-for-az subnet in this region: the fleet has no pool to launch into"
        )
    return subnets


def _deployed_version(context: Context) -> int:
    template = context.settings.launch_template_id
    page = context.ec2.describe_launch_template_versions(
        LaunchTemplateId=template, MaxResults=MAX_VERSIONS
    )
    if page.get("NextToken"):
        raise RuntimeError(
            f"{template} has over {MAX_VERSIONS} versions; prune the leaked dispatch versions"
        )
    return max(
        version["VersionNumber"]
        for version in page["LaunchTemplateVersions"]
        if not version.get("VersionDescription", "").startswith(VERSION_MARK)
    )


def _remove_version(context: Context, version: str) -> None:
    answer = context.ec2.delete_launch_template_versions(
        LaunchTemplateId=context.settings.launch_template_id, Versions=[version]
    )
    if kept := answer.get("UnsuccessfullyDeletedLaunchTemplateVersions"):
        raise RuntimeError(f"dispatch launch-template version {version} was not deleted: {kept!r}")


def _count_on_demand(context: Context, job: str, reason: str) -> None:
    context.cloudwatch.put_metric_data(
        Namespace=context.settings.metric_namespace,
        MetricData=[
            {
                "MetricName": "SpotEscalation",
                "Value": 1.0,
                "Unit": "Count",
                "Dimensions": [
                    {"Name": "Job", "Value": job},
                    {"Name": "Reason", "Value": reason},
                ],
            }
        ],
    )


def _instance_profile(context: Context, dispatch: Dispatch) -> dict[str, object]:
    """The trader's own role for its jobs. Every other job keeps the template's."""
    if not dispatch.for_trader:
        return {}
    return {"IamInstanceProfile": {"Arn": context.settings.trader_instance_profile_arn}}


def _tag_specifications(dispatch: Dispatch) -> list[dict[str, object]]:
    """The tags by which an EC2 event about this machine leads back to its dispatch record."""
    tags: list[Tag] = [
        {"Key": "system", "Value": SYSTEM},
        {"Key": "Name", "Value": f"{SYSTEM}-{dispatch.job}"},
        {"Key": "job", "Value": dispatch.job},
        {"Key": DISPATCH_ID_TAG, "Value": dispatch.dispatch_id},
        {"Key": "crucible:attempt", "Value": str(len(dispatch.attempts))},
    ]
    return [{"ResourceType": "instance", "Tags": tags}]


def _spot_place(started: FleetInstances) -> dict[str, str]:
    pool = started.get("LaunchTemplateAndOverrides", {}).get("Overrides", {})
    return _known(
        market="spot",
        instance_type=started.get("InstanceType") or pool.get("InstanceType"),
        subnet_id=started.get("SubnetId") or pool.get("SubnetId"),
        availability_zone=pool.get("AvailabilityZone"),
    )


def _place(started: Instance) -> dict[str, str]:
    return _known(
        market=started.get("InstanceLifecycle", "on-demand"),
        instance_type=started.get("InstanceType"),
        subnet_id=started.get("SubnetId"),
        availability_zone=started.get("Placement", {}).get("AvailabilityZone"),
    )


def _known(**facts: str | None) -> dict[str, str]:
    return {name: value for name, value in facts.items() if value}
