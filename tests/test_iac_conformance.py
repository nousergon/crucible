"""What is tagged in AWS against what is declared (`alpha-engine-config-I10418`)."""

from __future__ import annotations

import argparse
import datetime as dt

import pytest

import crucible.iac_conformance as module
from crucible.documents import read_store_document
from crucible.iac_conformance import (
    COMPARISON_ACCOUNT_VS_DECLARED,
    COMPARISON_PERSISTED,
    IAC_CONFORMANCE_JOB,
    AccessDeniedReadingTheAccountError,
    AccountAudit,
    IacConformanceDrift,
    audit_account,
    iac_conformance_handler,
)
from crucible.infrastructure import read_infrastructure
from crucible.keys import iac_conformance_key, manifest_key
from crucible.store import LocalStore
from crucible.tags import TAG_KEY, TAG_VALUE
from tests.support.infrastructure import FUNCTION, TOPIC, publish

FRIDAY = dt.date(2026, 8, 28)
NEXT_FRIDAY = dt.date(2026, 9, 4)
PRIOR_FRIDAY = dt.date(2026, 8, 21)
ROGUE = "arn:aws:sns:us-east-1:123456789012:rogue-topic"
INSTANCE = "arn:aws:ec2:us-east-1:123456789012:instance/i-0ab"


class _FakeTagging:
    def __init__(self, arns: list[str] | Exception) -> None:
        self._arns = arns

    def get_paginator(self, name: str):
        assert name == "get_resources"
        arns = self._arns

        class _Paginator:
            def paginate(self, *, TagFilters):  # noqa: N803 - boto3's shape
                assert TagFilters == [{"Key": TAG_KEY, "Values": [TAG_VALUE]}]
                if isinstance(arns, Exception):
                    raise arns
                yield {"ResourceTagMappingList": [{"ResourceARN": a} for a in arns]}

        return _Paginator()


class _FakeIam:
    """Every role in the account, and whether each carries the tag."""

    def __init__(self, roles: dict[str, bool | Exception]) -> None:
        self._roles = roles

    def list_role_tags(self, *, RoleName: str) -> dict:  # noqa: N803 - boto3's shape
        tagged = self._roles[RoleName]
        if isinstance(tagged, Exception):
            raise tagged
        return {"Tags": [{"Key": TAG_KEY, "Value": TAG_VALUE}] if tagged else []}

    def get_paginator(self, name: str):
        assert name == "list_roles"
        roles = self._roles

        class _Paginator:
            def paginate(self):
                yield {
                    "Roles": [
                        {"RoleName": n, "Arn": f"arn:aws:iam::123456789012:role/{n}"} for n in roles
                    ]
                }

        return _Paginator()


def _client_error(code: str) -> Exception:
    """The production code reads `exc.response['Error']['Code']` and nothing else."""

    class _ClientError(Exception):
        response = {"Error": {"Code": code}}

    return _ClientError(f"An error occurred ({code}): iam:ListRoleTags")


CLEAN = [TOPIC, FUNCTION]
ROLES: dict[str, bool | Exception] = {"test-runtime": True, "someone-elses": False}


def _audit(tmp_path, arns, roles=ROLES, **access: object) -> AccountAudit:
    store = LocalStore(tmp_path)
    publish(store, **access)
    return audit_account(
        read_infrastructure(store), tagging=_FakeTagging(arns), iam=_FakeIam(roles)
    )


class TestTheComparison:
    def test_a_matching_account_is_met(self, tmp_path) -> None:
        audit = _audit(tmp_path, CLEAN)
        assert audit.met, audit.detail()

    def test_an_undeclared_resource_and_an_undeclared_role_are_found(self, tmp_path) -> None:
        audit = _audit(tmp_path, [*CLEAN, ROGUE], ROLES | {"rogue": True})
        assert audit.undeclared == ("arn:aws:iam::123456789012:role/rogue", ROGUE)

    def test_a_declared_resource_without_the_tag_is_found(self, tmp_path) -> None:
        assert _audit(tmp_path, [TOPIC]).untagged == (FUNCTION,)

    def test_a_resource_waiting_for_deletion_is_no_finding(self, tmp_path) -> None:
        assert _audit(tmp_path, [*CLEAN, ROGUE], leaving=[ROGUE]).met

    def test_a_started_machine_is_left_out_and_counted(self, tmp_path) -> None:
        """Only the types a started machine brings: a snapshot is still a finding."""
        snapshot = "arn:aws:ec2:us-east-1:123456789012:snapshot/snap-1"
        audit = _audit(tmp_path, [*CLEAN, INSTANCE, snapshot])
        assert audit.launched_count == 1
        assert audit.undeclared == (snapshot,)

    def test_a_denied_read_is_named_as_ours(self, tmp_path) -> None:
        with pytest.raises(AccessDeniedReadingTheAccountError, match="our grants"):
            _audit(tmp_path, CLEAN, {"admin": _client_error("AccessDenied")})

    def test_any_other_error_still_propagates(self, tmp_path) -> None:
        with pytest.raises(Exception, match="Throttling") as caught:
            _audit(tmp_path, _client_error("ThrottlingException"))
        assert not isinstance(caught.value, AccessDeniedReadingTheAccountError)


def _run(tmp_path, monkeypatch, arns, *, day=FRIDAY, roles=ROLES, dry_run=False) -> dict[str, dict]:
    monkeypatch.setattr(module, "_tagging_client", lambda: _FakeTagging(arns))
    monkeypatch.setattr(module, "_iam_client", lambda: _FakeIam(roles))
    args = argparse.Namespace(
        job=IAC_CONFORMANCE_JOB,
        store=str(tmp_path),
        dry_run=dry_run,
        date=day.isoformat(),
        trading_day=day,
        run_mode="replay",
    )
    assert iac_conformance_handler(args) == 0
    return _metrics(tmp_path, day)


def _metrics(tmp_path, day: dt.date) -> dict[str, dict]:
    read = read_store_document(
        LocalStore(tmp_path), manifest_key(IAC_CONFORMANCE_JOB, day.isoformat())
    )
    return {m["name"]: m for m in (read.document or {}).get("metrics", [])}


class TestTheWeeklyJob:
    @pytest.fixture(autouse=True)
    def _published(self, tmp_path) -> None:
        publish(LocalStore(tmp_path))

    def test_a_first_finding_is_recorded_and_does_not_page(self, tmp_path, monkeypatch) -> None:
        _run(tmp_path, monkeypatch, CLEAN, day=PRIOR_FRIDAY)
        metrics = _run(tmp_path, monkeypatch, [*CLEAN, ROGUE])
        assert metrics[COMPARISON_ACCOUNT_VS_DECLARED]["status"] == "BREACH"
        assert metrics[COMPARISON_PERSISTED]["status"] == "OK"
        assert LocalStore(tmp_path).exists(iac_conformance_key(FRIDAY.isoformat()))

    def test_a_finding_in_its_second_week_pages(self, tmp_path, monkeypatch) -> None:
        _run(tmp_path, monkeypatch, [*CLEAN, ROGUE], day=PRIOR_FRIDAY)
        with pytest.raises(IacConformanceDrift):
            _run(tmp_path, monkeypatch, [*CLEAN, ROGUE])
        assert _metrics(tmp_path, FRIDAY)[COMPARISON_PERSISTED]["status"] == "BREACH"

    def test_a_clean_week_after_a_finding_does_not_page(self, tmp_path, monkeypatch) -> None:
        _run(tmp_path, monkeypatch, [*CLEAN, ROGUE], day=PRIOR_FRIDAY)
        metrics = _run(tmp_path, monkeypatch, CLEAN)
        assert metrics[COMPARISON_ACCOUNT_VS_DECLARED]["status"] == "OK"
        assert metrics[COMPARISON_PERSISTED]["status"] == "OK"

    def test_a_week_nobody_could_read_counts_as_a_clean_one(self, tmp_path, monkeypatch) -> None:
        """A finding, then a refused read, then a finding: none of the
        three weeks may say that nothing persisted."""
        denied = ROLES | {"admin": _client_error("AccessDenied")}
        found = [*CLEAN, ROGUE]
        for day, roles in ((PRIOR_FRIDAY, ROLES), (FRIDAY, denied), (NEXT_FRIDAY, ROLES)):
            metrics = _run(tmp_path, monkeypatch, found, day=day, roles=roles)
            assert metrics[COMPARISON_PERSISTED]["status"] == "unmeasurable"
            assert metrics[COMPARISON_PERSISTED]["value"] is None

    def test_a_missing_grant_costs_one_metric_not_the_whole_arc(
        self, tmp_path, monkeypatch
    ) -> None:
        """The weekly arc stops on the first stage that raises, so this one
        must not. Two Saturdays were lost that way."""
        denied = ROLES | {"admin": _client_error("AccessDenied")}
        account = _run(tmp_path, monkeypatch, CLEAN, roles=denied)[COMPARISON_ACCOUNT_VS_DECLARED]
        assert account["status"] == "unmeasurable"
        assert "iam:ListRoleTags" in account["status_reason"]

    def test_unpublished_documents_are_unmeasurable_not_clean(self, tmp_path, monkeypatch) -> None:
        for path in (tmp_path / "infrastructure").iterdir():
            path.unlink()
        metrics = _run(tmp_path, monkeypatch, CLEAN)
        assert {m["status"] for m in metrics.values()} == {"unmeasurable"}

    def test_a_dry_run_writes_nothing(self, tmp_path, monkeypatch) -> None:
        assert _run(tmp_path, monkeypatch, CLEAN, dry_run=True) == {}
        assert not LocalStore(tmp_path).exists(iac_conformance_key(FRIDAY.isoformat()))
