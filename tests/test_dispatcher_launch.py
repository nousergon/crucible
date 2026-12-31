"""What the dispatcher asks of EC2 when a job is due, and what it leaves behind."""

from __future__ import annotations

import pytest
from botocore.exceptions import ClientError

NO_CAPACITY = ["Unsupported", "InsufficientInstanceCapacity"]
DEPLOYED = {1: "", 7: "deployed by the stack", 9: "crucible-v2 dispatch left-over"}


def _record(dispatcher, started: dict) -> dict:
    name = f"crucible/runs/_dispatch/{started['job']}/{started['dispatch_id']}.json"
    return dispatcher.aws.document(name)


def test_a_job_competes_for_one_pool_instead_of_the_best_of_all(dispatcher) -> None:
    started = dispatcher.start("data.heal")
    [fleet] = dispatcher.aws.requests("create_fleet")
    assert fleet["SpotOptions"] == {"AllocationStrategy": "price-capacity-optimized"}
    [config] = fleet["LaunchTemplateConfigs"]
    pools = {(pool["InstanceType"], pool["SubnetId"]) for pool in config["Overrides"]}
    assert pools == {
        (kind, subnet) for kind in ("r6a.large", "r6i.large") for subnet in ("subnet-a", "subnet-b")
    }
    assert _record(dispatcher, started)["placed"] == {
        "market": "spot",
        "instance_type": "r6a.large",
        "subnet_id": "subnet-a",
    }


def test_a_machine_boots_from_another_dispatchs_template_version(dispatcher) -> None:
    dispatcher.start("data.heal")
    [made] = dispatcher.aws.requests("create_launch_template_version")
    assert made["SourceVersion"] == "7"
    [fleet] = dispatcher.aws.requests("create_fleet")
    used = fleet["LaunchTemplateConfigs"][0]["LaunchTemplateSpecification"]["Version"]
    assert used == "10"
    assert dispatcher.aws.versions == DEPLOYED


def test_a_busy_spot_market_skips_the_job_or_hides_the_purchase(dispatcher) -> None:
    dispatcher.aws.fleet_errors = NO_CAPACITY
    started = dispatcher.start("data.heal")
    assert _record(dispatcher, started)["placed"]["market"] == "on-demand"
    [metric] = dispatcher.aws.requests("put_metric_data")
    [row] = metric["MetricData"]
    assert row["MetricName"] == "SpotEscalation"
    assert {d["Name"]: d["Value"] for d in row["Dimensions"]} == {
        "Job": "data.heal",
        "Reason": "InsufficientInstanceCapacity",
    }
    assert dispatcher.aws.versions == DEPLOYED


@pytest.mark.parametrize("errors", [["UnauthorizedOperation"], [*NO_CAPACITY, "InvalidParameter"]])
def test_a_refused_permission_buys_a_machine(dispatcher, errors: list[str]) -> None:
    dispatcher.aws.fleet_errors = errors
    with pytest.raises(RuntimeError, match="not for capacity"):
        dispatcher.start("data.heal")
    assert dispatcher.aws.machines == {}
    assert dispatcher.aws.versions == DEPLOYED


@pytest.mark.parametrize(
    ("operation", "answer", "message"),
    [
        ("describe_subnets", {"Subnets": []}, "no default-for-az subnet"),
        (
            "describe_launch_template_versions",
            {"LaunchTemplateVersions": [{"VersionNumber": 1}], "NextToken": "more"},
            "prune the leaked",
        ),
        (
            "delete_launch_template_versions",
            {"UnsuccessfullyDeletedLaunchTemplateVersions": [{"VersionNumber": 10}]},
            "was not deleted",
        ),
    ],
)
def test_a_broken_account_goes_unnoticed(
    dispatcher, monkeypatch, operation: str, answer: dict, message: str
) -> None:
    monkeypatch.setattr(dispatcher.aws, operation, lambda _request: answer)
    with pytest.raises(RuntimeError, match=message):
        dispatcher.start("data.heal")


def test_a_started_job_without_a_record_looks_like_one_never_due(dispatcher) -> None:
    dispatcher.aws.refused = {"put_object"}
    with pytest.raises(ClientError):
        dispatcher.start("data.heal")


def test_lambdas_retry_of_a_late_error_starts_a_second_machine(dispatcher) -> None:
    request = {"job": "heartbeat", "requested_by": "schedule:heartbeat"}
    put, dispatcher.aws.put_object = dispatcher.aws.put_object, _refuse_the_dispatch_record
    with pytest.raises(PermissionError):
        dispatcher.send(request, "request-1")
    dispatcher.aws.put_object = put
    retried = dispatcher.send(request, "request-1")
    assert list(dispatcher.aws.machines) == [retried["instance_id"]]
    assert _record(dispatcher, retried)["placed"]["market"] == "spot"


def _refuse_the_dispatch_record(request: dict) -> dict:
    if request["Key"].endswith(".json"):
        raise PermissionError(request["Key"])
    return {}


def test_a_second_request_for_the_same_job_and_day_is_swallowed(dispatcher) -> None:
    for _ in range(2):
        dispatcher.start("data.daily", "--skip-if-ok")
    assert len(dispatcher.aws.machines) == 2


def test_a_job_that_must_outlive_spot_gets_spot(dispatcher) -> None:
    dispatcher.start("migrate.history", market="on-demand")
    assert dispatcher.aws.requests("create_fleet") == []
    assert len(dispatcher.aws.requests("run_instances")) == 1
    with pytest.raises(ValueError, match="market must be"):
        dispatcher.start("migrate.history", market="ondemand")


@pytest.mark.parametrize("fleet_errors", [[], NO_CAPACITY])
@pytest.mark.parametrize(
    ("job", "profile"),
    [
        ("trader.session", {"Arn": "trader-profile"}),
        ("data.heal", None),
    ],
)
def test_a_job_runs_under_the_wrong_role(
    dispatcher, fleet_errors: list[str], job: str, profile: dict | None
) -> None:
    dispatcher.aws.fleet_errors = fleet_errors
    dispatcher.start(job)
    [stamped] = dispatcher.aws.requests("create_launch_template_version")
    assert stamped["LaunchTemplateData"].get("IamInstanceProfile") == profile
    for bought in dispatcher.aws.requests("run_instances"):
        assert bought.get("IamInstanceProfile") == profile


def test_user_data_is_over_the_size_ec2_takes(dispatcher) -> None:
    dispatcher.use(NE_ENV="staging")
    args = "--fault-capability-class chaos_probe --run-mode replay " + "--date 2026-12-18 " * 50
    started = dispatcher.start("trader.session", args, market="on-demand")
    assert len(dispatcher.aws.user_data(started["instance_id"]).encode()) < 16_384


def test_staging_reads_productions_history_without_an_end(dispatcher) -> None:
    dispatcher.use(NE_ENV="staging", READ_THROUGH_BEFORE="")
    with pytest.raises(RuntimeError, match="READ_THROUGH_BEFORE"):
        dispatcher.start("data.heal", market="on-demand")
    assert dispatcher.aws.machines == {}
