"""Every v2 resource carries `system=crucible-v2`, or the ceiling has no denominator.

Normative source: plan §2 row 3 and §11 risk 7. The check is a DIFFERENCE
between what is declared and what carries the tag, not a count.
"""

from __future__ import annotations

import pytest

from crucible.infrastructure import read_infrastructure
from crucible.store import LocalStore
from crucible.tags import (
    TAG_KEY,
    TAG_VALUE,
    CostAllocationTagUnreadableError,
    TagAudit,
    audit_tags,
    cost_allocation_tag_status,
)
from tests.support.infrastructure import FUNCTION, ROLE, TOPIC, publish


class _FakeIam:
    """IAM's own tag surface. `resourcegroupstaggingapi` does not cover IAM."""

    def __init__(self, tagged_roles: set[str]) -> None:
        self._tagged = tagged_roles

    def list_role_tags(self, *, RoleName: str) -> dict:  # noqa: N803 - boto3's shape
        if RoleName in self._tagged:
            return {"Tags": [{"Key": TAG_KEY, "Value": TAG_VALUE}]}
        return {"Tags": []}


class _FakeTagging:
    def __init__(self, arns: list[str]) -> None:
        self._arns = arns

    def get_paginator(self, name: str):
        assert name == "get_resources"
        arns = self._arns

        class _Paginator:
            def paginate(self, *, TagFilters):  # noqa: N803 - boto3's shape
                assert TagFilters == [{"Key": TAG_KEY, "Values": [TAG_VALUE]}]
                yield {"ResourceTagMappingList": [{"ResourceARN": a} for a in arns]}

        return _Paginator()


def _audit(tmp_path, arns: list[str], roles: set[str]) -> TagAudit:
    store = LocalStore(tmp_path)
    publish(store)
    return audit_tags(read_infrastructure(store), tagging=_FakeTagging(arns), iam=_FakeIam(roles))


class TestTheDifference:
    def test_everything_tagged_is_met_with_the_role_read_from_iam(self, tmp_path) -> None:
        """The tagging API leaves the role out, exactly as it does live."""
        audit = _audit(tmp_path, [TOPIC, FUNCTION], {"test-runtime"})
        assert audit.met, audit.detail()
        assert audit.declared == 3

    def test_an_untagged_resource_or_role_is_missed_or_its_name_reaches_a_public_log(
        self, tmp_path
    ) -> None:
        audit = _audit(tmp_path, [TOPIC], set())
        assert audit.untagged == (ROLE, FUNCTION)
        assert "2 of 3 declared resources untagged: 1 iam, 1 lambda" in audit.detail()
        assert "test-" not in audit.detail()


class _FakeCe:
    """`ce:ListCostAllocationTags`'s own shape — distinct from Cost Explorer's
    `get_cost_and_usage`, and asserted on the request to catch a caller
    filtering on the wrong key."""

    def __init__(self, tags: list[dict] | Exception) -> None:
        self._tags = tags

    def list_cost_allocation_tags(self, *, TagKeys: list[str]):  # noqa: N803
        assert TagKeys == [TAG_KEY]
        if isinstance(self._tags, Exception):
            raise self._tags
        return {"CostAllocationTags": self._tags}


class TestCostAllocationTagStatus:
    """`alpha-engine-config-I10076`: the `system` key was `Inactive` in
    Billing while every resource carried it, and Cost Explorer's tag filter
    read a genuine `$0.00` forever. This is the reading that names the
    activation state `audit_tags` cannot answer."""

    def test_active_is_reported_with_its_date(self) -> None:
        status = cost_allocation_tag_status(
            _FakeCe([{"TagKey": TAG_KEY, "Status": "Active", "LastUpdatedDate": "2026-09-06"}])
        )
        assert status.active
        assert status.status == "Active"
        assert status.last_updated_date == "2026-09-06"

    def test_inactive_is_reported_not_active(self) -> None:
        status = cost_allocation_tag_status(
            _FakeCe([{"TagKey": TAG_KEY, "Status": "Inactive", "LastUpdatedDate": "2026-09-01"}])
        )
        assert not status.active
        assert status.status == "Inactive"

    def test_a_key_billing_has_never_seen_is_absent_not_inactive(self) -> None:
        """`Inactive` and `absent` share a remedy (activate it) but are
        different observations — a key present with a status and a key never
        returned at all are not the same finding."""
        status = cost_allocation_tag_status(_FakeCe([]))
        assert not status.active
        assert status.status == "absent"
        assert status.last_updated_date is None

    def test_a_denied_call_raises_naming_the_action_not_inactive(self) -> None:
        """The whole reason this raises rather than returning `Inactive`: a
        denied `ce:ListCostAllocationTags` and a genuinely deactivated key are
        different findings with different remedies."""
        error = RuntimeError("User is not authorized to perform ce:ListCostAllocationTags")
        with pytest.raises(CostAllocationTagUnreadableError, match="ce:ListCostAllocationTags"):
            cost_allocation_tag_status(_FakeCe(error))

    def test_serializes_with_status_and_date(self) -> None:
        status = cost_allocation_tag_status(
            _FakeCe([{"TagKey": TAG_KEY, "Status": "Active", "LastUpdatedDate": "2026-09-06"}])
        )
        assert status.to_dict() == {"status": "Active", "last_updated_date": "2026-09-06"}
