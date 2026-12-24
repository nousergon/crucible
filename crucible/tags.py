"""Whether every v2 AWS resource carries the cost-attribution tag.

Normative source: plan §2 row 3 and §11 risk 7 — "`system=crucible-v2` tag
from phase 0 and a monthly cost row on the console with the target as its
ceiling". Without the tag the ≤ $40/mo ceiling has no denominator: the number
on the console would be the whole account's bill, and the ceiling would be
asserted rather than measured.

**The check is a DIFFERENCE, not a count.** Asking the tagging API "how many
resources carry the tag" still returns a positive number after half of them
lost it. This subtracts the tagged set from what the infrastructure declares
(`crucible.infrastructure`), so the answer names the resources that are
missing the tag.

**Roles are read from IAM itself.** `resourcegroupstaggingapi` does not cover
IAM, and does not say so: it leaves the role out, which looks exactly like an
untagged one (measured 2026-09-01 on five correctly tagged roles).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

if TYPE_CHECKING:
    from crucible.cost import CostExplorerCache
    from crucible.infrastructure import Infrastructure

__all__ = [
    "TAG_KEY",
    "TAG_VALUE",
    "CostAllocationStatus",
    "CostAllocationTagUnreadableError",
    "IamClient",
    "TagAudit",
    "TaggingClient",
    "audit_tags",
    "cost_allocation_tag_status",
    "role_is_tagged",
    "tagged_arns",
]

TAG_KEY = "system"
TAG_VALUE = "crucible-v2"


class _Tag(TypedDict):
    """One AWS tag, as IAM and the resource-tagging API both return it."""

    Key: str
    Value: str


class _ListRoleTagsResponse(TypedDict, total=False):
    Tags: list[_Tag]


class IamClient(Protocol):
    """The one IAM call this module makes (a boto3 `iam` client satisfies it)."""

    def list_role_tags(self, *, RoleName: str) -> _ListRoleTagsResponse: ...


class _TagFilter(TypedDict):
    Key: str
    Values: list[str]


class _ResourceTagMapping(TypedDict):
    """One `ResourceTagMappingList` entry of `tag:GetResources`."""

    ResourceARN: str
    Tags: NotRequired[list[_Tag] | None]


class _GetResourcesPage(TypedDict, total=False):
    ResourceTagMappingList: list[_ResourceTagMapping]


class _GetResourcesPaginator(Protocol):
    def paginate(self, *, TagFilters: Sequence[_TagFilter]) -> Iterable[_GetResourcesPage]: ...


class TaggingClient(Protocol):
    """The one resource-tagging read this module makes, paginated."""

    def get_paginator(
        self, operation_name: Literal["get_resources"], /
    ) -> _GetResourcesPaginator: ...


class _CostAllocationTag(TypedDict, total=False):
    TagKey: str
    Status: str
    LastUpdatedDate: str


class _ListCostAllocationTagsResponse(TypedDict, total=False):
    CostAllocationTags: list[_CostAllocationTag] | None


class _CostAllocationTagsClient(Protocol):
    """The one Cost Explorer call :func:`cost_allocation_tag_status` makes."""

    def list_cost_allocation_tags(
        self, *, TagKeys: Sequence[str]
    ) -> _ListCostAllocationTagsResponse: ...


def tagged_arns(tagging: TaggingClient) -> frozenset[str]:
    """Every resource carrying the tag. Roles are missing: see the module docstring."""
    pages = tagging.get_paginator("get_resources").paginate(
        TagFilters=[{"Key": TAG_KEY, "Values": [TAG_VALUE]}]
    )
    return frozenset(
        entry["ResourceARN"] for page in pages for entry in page.get("ResourceTagMappingList", [])
    )


class CostAllocationTagUnreadableError(RuntimeError):
    """`ce:ListCostAllocationTags` could not be read, so activation is unknown.

    Raised rather than reporting `Inactive`: a denied call and a genuinely
    inactive key are different findings with different remedies, and
    `crucible.gate` must be able to tell them apart the same way
    `crucible.cost.CostUnreadableError` does for spend itself.
    """


@dataclass(frozen=True)
class CostAllocationStatus:
    """Whether Billing has activated `TAG_KEY` as a cost-allocation tag.

    Distinct question from :func:`audit_tags`: that answers whether the
    resources carry the tag; this answers whether Cost Explorer
    indexes spend under it at all. A fully-tagged system and an `Inactive` key
    both make a tag-filtered Cost Explorer read return exactly `$0.00` — this
    is the reading that tells the two apart.
    """

    status: str  # "Active" | "Inactive" | "absent" (key never seen by Billing)
    last_updated_date: str | None

    @property
    def active(self) -> bool:
        return self.status == "Active"

    def to_dict(self) -> dict[str, object]:
        return {"status": self.status, "last_updated_date": self.last_updated_date}


def cost_allocation_tag_status(
    ce: _CostAllocationTagsClient, *, cache: CostExplorerCache | None = None
) -> CostAllocationStatus:
    """Whether `TAG_KEY` is `Active` as a cost-allocation tag in Billing.

    `ce:ListCostAllocationTags` is a distinct IAM action from
    `ce:GetCostAndUsage` and from any resource-tagging permission — granting
    the others does not grant this one. A denial (or any other unreachable
    read) RAISES rather than reporting `Inactive`: `Inactive` is itself a
    valid, measured answer with its own remedy, and conflating "denied" with
    "Inactive" would hide the one case an operator cannot fix by re-running
    the render.

    **Cached and budgeted like every other Cost Explorer read**
    (`alpha-engine-config-I10389`): activation status changes rarely — an
    operator flips it once, by hand, with the exact command this module's
    UNMET message already names — so it is memoized as a CLOSED read for the
    process's lifetime and shares `crucible.cost`'s process-wide call budget,
    the same shared object `_clause_aws_cost_within_ceiling` reads through.
    `cache` is injectable for tests; production code should leave it `None`
    and get `crucible.cost.default_cache()`.
    """
    from crucible.cost import default_cache  # noqa: PLC0415 - avoids a cost<->tags import cycle

    cache = cache or default_cache()
    key = ("list_cost_allocation_tags", TAG_KEY)

    def fetch() -> _ListCostAllocationTagsResponse:
        try:
            return ce.list_cost_allocation_tags(TagKeys=[TAG_KEY])
        except Exception as exc:
            raise CostAllocationTagUnreadableError(
                f"ce:ListCostAllocationTags could not be read for {TAG_KEY!r}: "
                f"{type(exc).__name__}: {exc}. That is a statement about our access, not "
                "about whether the tag is activated."
            ) from exc

    # `closed=True`: unlike a spend total, an activation status has no
    # "window" to close — the one answer that could change is a human
    # flipping it, which this process cannot observe mid-run regardless of
    # TTL, so it is cached for the process's lifetime rather than re-read on
    # a timer.
    response: _ListCostAllocationTagsResponse = cache.get_or_fetch(key, closed=True, fetch=fetch)
    for entry in response.get("CostAllocationTags") or []:
        if entry.get("TagKey") == TAG_KEY:
            return CostAllocationStatus(
                status=entry.get("Status", "Inactive"),
                last_updated_date=entry.get("LastUpdatedDate"),
            )
    return CostAllocationStatus(status="absent", last_updated_date=None)


@dataclass(frozen=True)
class TagAudit:
    """What is declared, and what of it does not carry the tag."""

    declared: int
    untagged: tuple[str, ...]

    @property
    def met(self) -> bool:
        return not self.untagged

    def detail(self) -> str:
        if self.met:
            return f"{self.declared} declared resources, all carrying {TAG_KEY}={TAG_VALUE}"
        # Services and not names: the acceptance reading prints this in a public log.
        services = Counter(arn.split(":")[2] for arn in self.untagged)
        named = ", ".join(f"{count} {service}" for service, count in sorted(services.items()))
        return (
            f"{len(self.untagged)} of {self.declared} declared resources untagged: {named}. "
            "The weekly comparison of account and declaration names them"
        )


def role_is_tagged(iam: IamClient, name: str) -> bool:
    """Whether the role ``name`` carries the tag, read from IAM itself."""
    tags = iam.list_role_tags(RoleName=name).get("Tags", [])
    return any(t["Key"] == TAG_KEY and t["Value"] == TAG_VALUE for t in tags)


def audit_tags(
    infrastructure: Infrastructure, *, tagging: TaggingClient, iam: IamClient
) -> TagAudit:
    """Which declared resources lack `system=crucible-v2`."""
    roles = {arn for arn in infrastructure.resources if arn.startswith("arn:aws:iam:")}
    untagged = infrastructure.resources - roles - tagged_arns(tagging)
    untagged |= {arn for arn in roles if not role_is_tagged(iam, arn.rsplit("/", 1)[-1])}
    return TagAudit(len(infrastructure.resources), tuple(sorted(untagged)))
