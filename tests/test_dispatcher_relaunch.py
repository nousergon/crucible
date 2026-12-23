"""A machine that EC2 or its own boot took from a job is replaced once, and nothing else is."""

from __future__ import annotations

import pytest

INITIAL = {"n": 1, "reason": "initial"}


def _lost_job(dispatcher, job: str = "data.heal") -> tuple[str, str]:
    """Start a job on spot and return its record's stem and its machine."""
    started = dispatcher.start(job, "--date 2026-12-18")
    return f"crucible/runs/_dispatch/{job}/{started['dispatch_id']}", started["instance_id"]


def test_a_reclaimed_job_is_never_run(dispatcher) -> None:
    stem, machine = _lost_job(dispatcher)
    answer = dispatcher.reclaim(machine)
    successor = dispatcher.aws.document(f"{stem}-r2.json")
    assert successor["args"] == "--date 2026-12-18"
    assert successor["attempts"] == [INITIAL, {"n": 2, "reason": "spot_interruption"}]
    assert successor["placed"]["market"] == "on-demand"
    assert successor["instance_id"] == answer["instance_id"]
    assert successor["retry_of"] == {
        "dispatch_id": stem.rsplit("/", 1)[1],
        "instance_id": machine,
        "reason": "spot_interruption",
    }


def test_a_boot_that_died_before_the_job_costs_the_job_an_attempt_or_a_day(dispatcher) -> None:
    stem, machine = _lost_job(dispatcher)
    dispatcher.shut_down(machine)
    assert dispatcher.aws.document(f"{stem}-r2.json")["attempts"] == [INITIAL]


def test_a_page_promises_a_relaunch_that_never_comes(dispatcher) -> None:
    first = dispatcher.start("data.heal", market="on-demand")["instance_id"]
    second = dispatcher.shut_down(first)["instance_id"]
    assert "re-dispatches it once, on demand" in dispatcher.aws.user_data(first)
    assert "nothing relaunches it" in dispatcher.aws.user_data(second)


def test_one_event_delivered_twice_starts_two_machines(dispatcher) -> None:
    _stem, machine = _lost_job(dispatcher)
    first, second = dispatcher.reclaim(machine), dispatcher.reclaim(machine)
    assert first == second
    assert len(dispatcher.aws.machines) == 2


@pytest.mark.parametrize("lose", ["reclaim", "shut_down"])
def test_a_job_is_relaunched_for_ever(dispatcher, lose: str) -> None:
    _stem, machine = _lost_job(dispatcher)
    successor = getattr(dispatcher, lose)(machine)["instance_id"]
    assert getattr(dispatcher, lose)(successor)["redispatched"] is False
    assert len(dispatcher.aws.machines) == 2


@pytest.mark.parametrize(
    "shutdown",
    [
        pytest.param({"by": "Client.UserInitiatedShutdown"}, id="a person stopped it"),
        pytest.param({"after": 601}, id="the bootstrap had started"),
    ],
)
def test_a_normal_shutdown_runs_the_job_again(dispatcher, shutdown: dict) -> None:
    _stem, machine = _lost_job(dispatcher)
    assert dispatcher.shut_down(machine, **shutdown)["redispatched"] is False
    assert len(dispatcher.aws.machines) == 1


def test_a_short_job_that_finished_runs_again(dispatcher) -> None:
    stem, machine = _lost_job(dispatcher)
    dispatcher.aws.put(f"{stem}.exit.json", {"exit_code": 0})
    assert dispatcher.shut_down(machine)["redispatched"] is False
    assert len(dispatcher.aws.machines) == 1


def test_a_reclaimed_machines_shutdown_starts_a_third(dispatcher) -> None:
    _stem, machine = _lost_job(dispatcher)
    dispatcher.reclaim(machine)
    assert dispatcher.shut_down(machine)["redispatched"] is False
    assert len(dispatcher.aws.machines) == 2


@pytest.mark.parametrize("lose", ["reclaim", "shut_down"])
def test_another_systems_machine_is_relaunched(dispatcher, lose: str) -> None:
    dispatcher.aws.machines["i-other"] = {
        "Tags": [{"Key": "system", "Value": "other"}],
        "LaunchTime": dispatcher.aws.now,
    }
    assert getattr(dispatcher, lose)("i-other")["redispatched"] is False
    assert len(dispatcher.aws.machines) == 1


def test_our_machine_without_its_tags_is_lost_in_silence(dispatcher) -> None:
    dispatcher.aws.machines["i-bare"] = {
        "Tags": [{"Key": "system", "Value": "crucible-v2"}],
        "LaunchTime": dispatcher.aws.now,
    }
    with pytest.raises(KeyError, match="job"):
        dispatcher.reclaim("i-bare")
