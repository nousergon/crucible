"""Whether every v2 AWS resource carries the cost-attribution tag.

Normative source: plan §2 row 3 and §11 risk 7 — "`system=crucible-v2` tag
from phase 0 and a monthly cost row on the console with the target as its
ceiling". Without the tag the ≤ $40/mo ceiling has no denominator: the number
on the console would be the whole account's bill, and the ceiling would be
asserted rather than measured.

**The check is a DIFFERENCE, not a count.** Asking the tagging API "how many
resources carry the tag" answers a question nobody has: a stack that lost half
its resources still returns a positive number. This reads the stack's own
resource list and subtracts the tagged set, so the answer names the resources
that are missing the tag — which is the thing an operator acts on.

**An absent stack is UNMEASURABLE, never a pass.** Before the operator applies
the template there is nothing to tag, and an empty difference over an empty
stack is vacuous truth (principle 7). :class:`StackNotAppliedError` is raised
so the acceptance clause fails with the apply command as its remedy.

**Tags live behind more than one API, and reading one of them is the bug this
module was nearly an instance of.** The first revision resolved every resource
through `resourcegroupstaggingapi`, which **does not cover IAM at all**: run
live against the applied stack on 2026-09-01 it reported five correctly-tagged
roles as untagged, while `aws iam list-role-tags` returned
`system=crucible-v2` for every one of them. A checker that reads one of
several channels and reports the rest as absent is the fleet's own recurring
defect (`bugclass_a_checker_that_read_one_of_four_channels_260901`), and it
fails in the direction that looks like diligence. :data:`TAG_READERS` is the
per-type resolution table, and a type with no entry falls through to the
tagging API — so adding a service the API does not cover is a row here, not a
silent false positive.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

if TYPE_CHECKING:
    import datetime as dt

    from crucible.cost import CostExplorerCache

__all__ = [
    "TAG_KEY",
    "TAG_READERS",
    "TAG_VALUE",
    "UNTAGGABLE_TYPES",
    "CostAllocationStatus",
    "CostAllocationTagUnreadableError",
    "StackNotAppliedError",
    "TagAudit",
    "TaggedResource",
    "audit_stack_tags",
    "cost_allocation_tag_status",
    "identifier_candidates",
    "tagged_resources",
]

TAG_KEY = "system"
TAG_VALUE = "crucible-v2"

#: CloudFormation resource types that carry no tags at all, with the reason.
#: Declared rather than inferred from an empty tag list, because "this
#: resource has no tags" and "this resource cannot have tags" are the same
#: observation and only one of them is a finding.
UNTAGGABLE_TYPES: dict[str, str] = {
    # EventBridge Scheduler exposes NO `Tags` property on
    # `AWS::Scheduler::Schedule`, and `scheduler:ListTagsForResource` accepts
    # only a schedule-GROUP arn — measured 2026-09-01: passing a schedule arn
    # returns `ValidationException ... Member must satisfy ...schedule-group/`.
    # The group is the tagging surface, so the stack carries its own
    # `AWS::Scheduler::ScheduleGroup`, tagged, rather than putting schedules in
    # the account-wide `default` group and tagging that — which would label
    # every other system's schedules `crucible-v2` and corrupt the very
    # denominator this audit exists to establish.
    "AWS::Scheduler::Schedule": (
        "schedules carry no tags of their own; their schedule GROUP does, and it "
        "is a resource of this stack"
    ),
    # `alpha-engine-config-I10671` (`nous-ergon-ops-PR1275`) added the public
    # CloudFront surface, and the acceptance clause read three of its four new
    # resource types as untagged from 2026-09-14 (commit 1cb0a72): the
    # `PublicDistribution` carries `Tags` and reads correctly, but
    # `AWS::CloudFront::CachePolicy`, `AWS::CloudFront::OriginAccessControl`
    # and `AWS::CloudFront::ResponseHeadersPolicy` have NO `Tags` property in
    # their CloudFormation resource schema at all — measured live 2026-09-14
    # via `aws cloudformation describe-type` against each type name, the same
    # check that grounds the Scheduler and SNS-subscription entries above.
    # This is the same class the module docstring already names: a checker
    # that reports a genuinely untaggable resource as untagged looks like
    # diligence and is actually a false positive with no remedy an operator
    # can apply — there is no `Tags:` property CloudFormation would accept
    # here.
    "AWS::CloudFront::CachePolicy": "CloudFront cache policies expose no `Tags` property",
    "AWS::CloudFront::OriginAccessControl": (
        "CloudFront origin access controls expose no `Tags` property"
    ),
    "AWS::CloudFront::ResponseHeadersPolicy": (
        "CloudFront response headers policies expose no `Tags` property"
    ),
    # An instance profile is a container for a role; the role carries the tag
    # and the profile has no tag surface in IAM.
    "AWS::IAM::InstanceProfile": "IAM instance profiles have no tag surface",
    # Bucket policies, role policies and the like are properties of a tagged
    # parent, not resources with an identity of their own.
    "AWS::S3::BucketPolicy": "a bucket policy is a property of the tagged bucket",
    "AWS::IAM::Policy": "an inline policy is a property of the tagged role",
    "AWS::Lambda::Permission": "a permission is a property of the tagged function",
    "AWS::SNS::TopicPolicy": "a topic policy is a property of the tagged topic",
    # `AWS::SNS::Subscription` has no `Tags` property in CloudFormation and no
    # tagging API of its own; a subscription's cost is the topic's, and the
    # topic is tagged. Measured 2026-09-04: `nous-ergon-ops-PR1036` added the
    # pages topic's email and Lambda legs and the acceptance tag clause went
    # UNMET on both, taking the phase-0 `v2_resources_tagged_and_versioned`
    # clause with it — the audit had a rule for a permission and none for a
    # subscription, and the acceptance suite is the surface that noticed.
    "AWS::SNS::Subscription": "a subscription is a property of the tagged topic",
}


class _Tag(TypedDict):
    """One AWS tag, as IAM and the resource-tagging API both return it."""

    Key: str
    Value: str


class _ListRoleTagsResponse(TypedDict, total=False):
    Tags: list[_Tag]


class _IamClient(Protocol):
    """The one IAM call this module makes (a boto3 `iam` client satisfies it)."""

    def list_role_tags(self, *, RoleName: str) -> _ListRoleTagsResponse: ...


class _StackResourceSummary(TypedDict):
    """One `StackResourceSummaries` entry of `cloudformation:ListStackResources`."""

    LogicalResourceId: str
    ResourceType: str
    PhysicalResourceId: NotRequired[str]
    LastUpdatedTimestamp: NotRequired[dt.datetime]


class _ListStackResourcesPage(TypedDict, total=False):
    StackResourceSummaries: list[_StackResourceSummary]


class _ListStackResourcesPaginator(Protocol):
    def paginate(self, *, StackName: str) -> Iterable[_ListStackResourcesPage]: ...


class _CfnClient(Protocol):
    """The one CloudFormation read this module makes, paginated."""

    def get_paginator(
        self, operation_name: Literal["list_stack_resources"], /
    ) -> _ListStackResourcesPaginator: ...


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


class _TaggingClient(Protocol):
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


class StackNotAppliedError(RuntimeError):
    """The stack this audit reads does not exist yet."""


@dataclass(frozen=True)
class TaggedResource:
    """One live resource carrying `system=crucible-v2`, with its tags.

    ONE entry per resource, which is the distinction this type exists to
    carry: the identifier forms a physical id might take
    (:func:`identifier_candidates`) are spellings of this one thing, not
    things.
    """

    arn: str
    tags: dict[str, str]

    @property
    def service(self) -> str:
        """The ARN's service segment (`ec2`, `lambda`, `cloudformation`)."""
        parts = self.arn.split(":")
        return parts[2] if len(parts) > 2 else ""

    @property
    def resource_type(self) -> str:
        """The type segment after the account, without its identifier.

        `arn:aws:ec2:us-east-1:1234:instance/i-0ab` -> `instance`. Empty when
        the ARN carries no type segment, which is true of S3 buckets.
        """
        parts = self.arn.split(":", 5)
        if len(parts) < 6:
            return ""
        tail = parts[5]
        return tail.split("/", 1)[0] if "/" in tail else ""


@dataclass(frozen=True)
class TagAudit:
    """What the stack contains, what is tagged, and what is not."""

    stack: str
    resources: tuple[tuple[str, str, str], ...]  # (logical id, type, physical id)
    untagged: tuple[tuple[str, str, str], ...]
    skipped: tuple[tuple[str, str], ...]  # (logical id, why it carries no tag)

    @property
    def met(self) -> bool:
        return not self.untagged

    def to_dict(self) -> dict[str, object]:
        return {
            "stack": self.stack,
            "tag": f"{TAG_KEY}={TAG_VALUE}",
            "resources": len(self.resources),
            "untagged": [
                {"logical_id": lid, "type": kind, "physical_id": pid}
                for lid, kind, pid in self.untagged
            ],
            "skipped": [{"logical_id": lid, "reason": why} for lid, why in self.skipped],
            "met": self.met,
        }

    def detail(self) -> str:
        if self.met:
            return (
                f"{len(self.resources)} taggable resources in {self.stack}, all carrying "
                f"{TAG_KEY}={TAG_VALUE} ({len(self.skipped)} untaggable by type)"
            )
        names = ", ".join(f"{lid} ({kind})" for lid, kind, _ in self.untagged[:5])
        return f"{len(self.untagged)} of {len(self.resources)} resources untagged: {names}"


def _iam_role_tagged(clients: Mapping[str, _IamClient | None], physical_id: str) -> bool:
    """Whether an IAM role carries the tag, read from IAM itself.

    `resourcegroupstaggingapi` does not cover IAM, and it does not say so — it
    simply omits the resource, which is indistinguishable from an untagged one.
    """
    iam = clients.get("iam")
    if iam is None:
        raise ValueError(
            "auditing an AWS::IAM::Role needs an `iam` client: the tagging API does "
            "not cover IAM, so falling back to it would report every correctly "
            "tagged role as untagged."
        )
    tags = iam.list_role_tags(RoleName=physical_id).get("Tags", [])
    return any(t["Key"] == TAG_KEY and t["Value"] == TAG_VALUE for t in tags)


#: Per-type tag resolution. A type absent from this table resolves through
#: `resourcegroupstaggingapi`, which is right for most services and wrong for
#: the ones it does not cover.
TAG_READERS: dict[str, Callable[[Mapping[str, _IamClient | None], str], bool]] = {
    "AWS::IAM::Role": _iam_role_tagged,
}


def _stack_resources(cfn: _CfnClient, stack: str) -> list[_StackResourceSummary]:
    resources: list[_StackResourceSummary] = []
    try:
        paginator = cfn.get_paginator("list_stack_resources")
        for page in paginator.paginate(StackName=stack):
            resources.extend(page.get("StackResourceSummaries", []))
    except Exception as exc:  # noqa: BLE001 - narrowed immediately below
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        message = str(exc)
        if code == "ValidationError" and "does not exist" in message:
            raise StackNotAppliedError(
                f"stack {stack!r} does not exist. The cost-attribution tag is applied by "
                "the CloudFormation deploy, so this clause is UNMEASURABLE until the "
                "operator has run it (nous-ergon-ops, `Crucible v2 Stack` workflow)."
            ) from exc
        raise
    if not resources:
        raise StackNotAppliedError(
            f"stack {stack!r} lists no resources. An empty stack would make this audit "
            "vacuously true, which is the one answer it must never give."
        )
    return resources


def identifier_candidates(arn: str) -> set[str]:
    """The forms a CloudFormation `PhysicalResourceId` might take for `arn`.

    A physical id is a NAME for most types (a Lambda function, an alarm) and a
    full ARN for a few (an SNS topic), so a comparison has to accept either.
    These are ALTERNATIVE SPELLINGS OF ONE RESOURCE, and that is the whole
    point: a match on any of them is a match, and a miss on one of them is
    not a finding.

    An EventBridge rule on a custom event bus is the one compound case: its ARN
    is `...:rule/<bus>/<name>` and CloudFormation gives it the physical id
    `<bus>|<name>`, which neither suffix spelling produces.
    """
    candidates = {arn, arn.rsplit("/", 1)[-1], arn.rsplit(":", 1)[-1]}
    resource = arn.rsplit(":", 1)[-1]
    if arn.startswith("arn:") and ":events:" in arn and resource.count("/") == 2:
        _, bus, name = resource.split("/")
        if resource.startswith("rule/"):
            candidates.add(f"{bus}|{name}")
    return candidates


def tagged_resources(tagging: _TaggingClient) -> list[TaggedResource]:
    """Every resource carrying the tag, one entry each, with its tags.

    Replaces the flat identifier set this module used to return. That set
    mixed ARNs with their trailing segments, so ONE resource appeared as up to
    three members and a caller could not tell a resource from a spelling of
    one — see :func:`identifier_candidates` and
    `crucible.iac_conformance.audit_account_vs_template` for what that cost.

    The tags come back too: they are the only way to tell a resource the stack
    DECLARES from one a declared resource CREATED, and fetching them costs
    nothing extra (`get_resources` returns them in the same page).
    """
    found: list[TaggedResource] = []
    paginator = tagging.get_paginator("get_resources")
    for page in paginator.paginate(TagFilters=[{"Key": TAG_KEY, "Values": [TAG_VALUE]}]):
        for entry in page.get("ResourceTagMappingList", []):
            arn = entry["ResourceARN"]
            tags = {t["Key"]: t.get("Value", "") for t in entry.get("Tags") or []}
            found.append(TaggedResource(arn=arn, tags=tags))
    return found


def _tagged_identifiers(tagging: _TaggingClient) -> set[str]:
    """Every identifier form of every tagged resource, flattened.

    DERIVED from :func:`tagged_resources` rather than gathered separately, so
    the two cannot disagree about what is tagged. Still the right shape for
    `audit_stack_tags`, which asks only "is this physical id tagged" and never
    reports the set — the flattening is harmless there and wrong for anything
    that reports.
    """
    found: set[str] = set()
    for resource in tagged_resources(tagging):
        found |= identifier_candidates(resource.arn)
    return found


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

    Distinct question from :func:`audit_stack_tags`: that answers whether the
    stack's resources carry the tag; this answers whether Cost Explorer
    indexes spend under it at all. A fully-tagged stack and an `Inactive` key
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


def audit_stack_tags(
    *, stack: str, cfn: _CfnClient, tagging: _TaggingClient, iam: _IamClient | None = None
) -> TagAudit:
    """Which of ``stack``'s taggable resources lack `system=crucible-v2`."""
    summaries = _stack_resources(cfn, stack)
    tagged = _tagged_identifiers(tagging)
    clients = {"iam": iam}

    resources: list[tuple[str, str, str]] = []
    untagged: list[tuple[str, str, str]] = []
    skipped: list[tuple[str, str]] = []
    for summary in summaries:
        logical = summary["LogicalResourceId"]
        kind = summary["ResourceType"]
        physical = summary.get("PhysicalResourceId", "")
        if kind in UNTAGGABLE_TYPES:
            skipped.append((logical, UNTAGGABLE_TYPES[kind]))
            continue
        resources.append((logical, kind, physical))
        reader = TAG_READERS.get(kind)
        if reader is not None:
            if not reader(clients, physical):
                untagged.append((logical, kind, physical))
            continue
        if physical not in tagged and physical.rsplit("/", 1)[-1] not in tagged:
            untagged.append((logical, kind, physical))
    return TagAudit(
        stack=stack,
        resources=tuple(resources),
        untagged=tuple(untagged),
        skipped=tuple(skipped),
    )
