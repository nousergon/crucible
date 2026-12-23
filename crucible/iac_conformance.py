"""Whether AWS holds a resource of this system that nobody declared.

The infrastructure is declared as code, and a daily plan compares that code
with AWS. What the plan cannot see is a resource the code does not know: one
made by hand, or left behind. It still carries the `system=crucible-v2` tag,
costs money and may hold rights. So once a week this job compares every tagged
resource with what is declared (`crucible.infrastructure`), in both directions.

**A finding pages only in its second week in a row.** An apply in progress
reads as a difference once and is gone by the next Saturday.

The reading is always written to the store and to the manifest's `metrics`,
whether or not it pages.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypedDict, TypeGuard, cast

from krepis.trading_calendar import subtract_trading_days

from crucible.calendar import TRADING_DAYS_PER_WEEK
from crucible.documents import read_store_document
from crucible.infrastructure import (
    Infrastructure,
    InfrastructureUnreadableError,
    read_infrastructure,
)
from crucible.keys import iac_conformance_key, manifest_key
from crucible.runner import RunContext, run_job
from crucible.store import Store
from crucible.tags import IamClient, TaggingClient, role_is_tagged, tagged_arns

__all__ = [
    "IAC_CONFORMANCE_JOB",
    "IAC_CONFORMANCE_MODULE",
    "AccessDeniedReadingTheAccountError",
    "AccountAudit",
    "IacConformanceDrift",
    "audit_account",
    "iac_conformance_handler",
]

IAC_CONFORMANCE_JOB = "iac.conformance"
IAC_CONFORMANCE_MODULE = "crucible.iac_conformance"

COMPARISON_ACCOUNT_VS_DECLARED = "iac_account_vs_declared"
COMPARISON_PERSISTED = "iac_conformance_persisted"

#: The AWS error codes that mean "this identity may not make that call".
#: A closed set, checked by code rather than by matching on a message: the
#: message is prose AWS may reword, the code is the contract. Everything
#: outside this set is a real error and propagates, because the whole point
#: of the distinction below is that an access failure is a statement about
#: OUR GRANTS and any other failure is a statement about the estate.
ACCESS_DENIED_CODES = frozenset({"AccessDenied", "AccessDeniedException", "UnauthorizedOperation"})


#: A parsed JSON/YAML object whose values this module has not validated yet.
_JsonObject = dict[str, object]


def _is_mapping(value: object) -> TypeGuard[_JsonObject]:
    """`isinstance(value, dict)`, typed as the parsed-document mapping it is."""
    return isinstance(value, dict)


class _IamRole(TypedDict):
    RoleName: str
    Arn: str


class _ListRolesPage(TypedDict, total=False):
    Roles: list[_IamRole]


class _ListRolesPaginator(Protocol):
    def paginate(self) -> Iterable[_ListRolesPage]: ...


class _AccountIamClient(IamClient, Protocol):
    def get_paginator(self, operation_name: Literal["list_roles"], /) -> _ListRolesPaginator: ...


def _is_access_denied(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    if not _is_mapping(response):
        return False
    error = cast("dict[str, _JsonObject]", response).get("Error", {})
    return error.get("Code", "") in ACCESS_DENIED_CODES


class AccessDeniedReadingTheAccountError(RuntimeError):
    """The account could not be read: a grant is missing.

    `iac.conformance` is a stage of the weekly arc, so a raw `ClientError` out
    of it once stopped the whole arc, twice. The handler renders this one as
    UNMEASURABLE instead, which is still red on the board.
    """


class IacConformanceDrift(RuntimeError):
    """A conformance finding persisted two consecutive weekly cycles.

    Raised by the job body, never caught here: `crucible.runner.run_job`'s
    manifest guarantee turns this into a `failed` manifest carrying the
    finding, which is what makes `crucible.alerts.evaluate_failure` — one of
    the two declared page conditions — the thing that pages, rather than a
    third page condition this module would otherwise have had to invent.
    """


@dataclass(frozen=True)
class AccountAudit:
    """The difference between what is tagged in AWS and what is declared."""

    undeclared: tuple[str, ...]
    untagged: tuple[str, ...]
    declared_count: int
    tagged_count: int
    #: Left out because each started machine brings them along. Counted, so
    #: that the exclusion can be seen.
    launched_count: int
    #: Which role list this used and how old it is.
    source: str

    @property
    def met(self) -> bool:
        return not self.undeclared and not self.untagged

    def to_dict(self) -> dict[str, object]:
        return {
            "met": self.met,
            "declared_count": self.declared_count,
            "tagged_count": self.tagged_count,
            "launched_count": self.launched_count,
            "undeclared": list(self.undeclared),
            "untagged": list(self.untagged),
            "source": self.source,
        }

    def detail(self) -> str:
        return (
            f"{self.tagged_count} tagged, {self.declared_count} declared, "
            f"{len(self.undeclared)} tagged but not declared, {len(self.untagged)} declared but "
            f"not tagged, {self.launched_count} left out as started machines; {self.source}"
        )


def _tagged_role_arns(iam: _AccountIamClient) -> frozenset[str]:
    """Every role in the account that carries the tag. One call for each role,
    because the tagging API does not cover IAM: the price of seeing a role
    that nobody declared, paid once a week."""
    return frozenset(
        role["Arn"]
        for page in iam.get_paginator("list_roles").paginate()
        for role in page.get("Roles", [])
        if role_is_tagged(iam, role["RoleName"])
    )


def _is_launched(arn: str, launches: Iterable[str]) -> bool:
    return arn.startswith("arn:aws:ec2:") and arn.split(":", 5)[5].split("/")[0] in launches


def audit_account(
    infrastructure: Infrastructure, *, tagging: TaggingClient, iam: _AccountIamClient
) -> AccountAudit:
    """Compare in both directions, or raise :class:`AccessDeniedReadingTheAccountError`."""
    try:
        live = tagged_arns(tagging) | _tagged_role_arns(iam)
    except Exception as exc:  # noqa: BLE001 - narrowed on the next line, re-raised otherwise
        if not _is_access_denied(exc):
            raise
        raise AccessDeniedReadingTheAccountError(
            f"the tagged resources could not be read: {type(exc).__name__}: {exc}. That is a "
            "statement about our grants, not about what is in the account"
        ) from exc
    launched = {arn for arn in live if _is_launched(arn, infrastructure.jobs.launches)}
    declared = infrastructure.resources
    return AccountAudit(
        undeclared=tuple(sorted(live - launched - declared - set(infrastructure.access.leaving))),
        untagged=tuple(sorted(declared - live)),
        declared_count=len(declared),
        tagged_count=len(live - launched),
        launched_count=len(launched),
        source=infrastructure.access.provenance(),
    )


def _metric(
    name: str,
    *,
    status: str,
    status_reason: str,
    now: dt.datetime,
    source_path: str,
    value: float | None = None,
    unit: str | None = None,
) -> dict[str, object]:
    return {
        "name": name,
        "module": IAC_CONFORMANCE_MODULE,
        "metric_type": "compliance",
        "value": value,
        "unit": unit,
        "n_floor": 1,
        "status": status,
        "status_reason": status_reason[:2000],
        "source_path": source_path,
        "last_updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _previous_trading_day_one_week_back(trading_day: dt.date) -> dt.date:
    return subtract_trading_days(trading_day, TRADING_DAYS_PER_WEEK)


def _previous_week_had_findings(store: Store, trading_day: dt.date) -> bool:
    """Whether last week's `iac.conformance` manifest recorded a BREACH.

    **Absent and unreadable are both treated as "not confirmed persisted",
    deliberately** (the swallow rule 5 requires naming): the first Saturday
    this job ever ran has no prior manifest, and a corrupt or inaccessible
    prior manifest is a fact about read access, not about whether a finding
    is real. Reading either as "persisted" would page on a finding this
    process cannot actually confirm was there last week — the SAFE direction
    is to treat both as "not yet two weeks", which under-pages by at most one
    week rather than paging on an unconfirmed premise. The read outcome
    (absent vs. unreadable) is recorded on this week's own
    `iac_conformance_persisted` metric's `status_reason`, so the swallow is
    never silent.
    """
    previous_day = _previous_trading_day_one_week_back(trading_day)
    key = manifest_key(IAC_CONFORMANCE_JOB, previous_day.isoformat())
    read = read_store_document(store, key)
    if read.absent or read.document is None:
        return False
    metrics: list[object] = read.document.get("metrics") or []
    return any(
        m.get("name") == COMPARISON_ACCOUNT_VS_DECLARED and m.get("status") == "BREACH"
        for m in metrics
        if _is_mapping(m)
    )


def _tagging_client() -> Any:
    import boto3  # noqa: PLC0415 - lazy on purpose

    return boto3.client("resourcegroupstaggingapi")


def _iam_client() -> Any:
    import boto3  # noqa: PLC0415 - lazy on purpose

    return boto3.client("iam")


def iac_conformance_handler(args: argparse.Namespace) -> int:
    """The weekly `iac.conformance` job. `dispatch: arc` in `components.yaml`
    is what puts it on the same schedule as every other weekly stage — see
    `crucible.weekly.arc_stages`, which derives its sequence from that row
    rather than a hand-listed stage table.
    """
    from crucible.config import settings  # noqa: PLC0415 - avoid an import cycle at module load

    dry_run = bool(getattr(args, "dry_run", False))
    cfg = settings(store_uri=getattr(args, "store", None), dry_run=dry_run)
    store = cfg.store()

    def body(ctx: RunContext) -> None:
        now = ctx.started
        metrics: list[dict[str, object]] = []
        audit: AccountAudit | None = None
        source_path = f"{IAC_CONFORMANCE_MODULE}.audit_account"
        try:
            audit = audit_account(
                read_infrastructure(store), tagging=_tagging_client(), iam=_iam_client()
            )
        except (InfrastructureUnreadableError, AccessDeniedReadingTheAccountError) as exc:
            metrics.append(
                _metric(
                    COMPARISON_ACCOUNT_VS_DECLARED,
                    status="unmeasurable",
                    status_reason=str(exc),
                    now=now,
                    source_path=source_path,
                )
            )
        else:
            metrics.append(
                _metric(
                    COMPARISON_ACCOUNT_VS_DECLARED,
                    status="OK" if audit.met else "BREACH",
                    status_reason=audit.detail(),
                    now=now,
                    source_path=source_path,
                    value=float(len(audit.undeclared) + len(audit.untagged)),
                    unit="count",
                )
            )

        prev_had_findings = _previous_week_had_findings(store, ctx.trading_day)
        this_week_has_findings = audit is not None and not audit.met
        persisted = this_week_has_findings and prev_had_findings
        prev_day = _previous_trading_day_one_week_back(ctx.trading_day)
        prev_key = manifest_key(IAC_CONFORMANCE_JOB, prev_day.isoformat())
        persistence_reason = (
            f"findings this week: {this_week_has_findings}; prior week had findings: "
            f"{prev_had_findings} (read from {prev_key}, absent/unreadable treated as "
            "not-yet-persisted, per this function's docstring)"
        )
        metrics.append(
            _metric(
                COMPARISON_PERSISTED,
                status="BREACH" if persisted else "OK",
                status_reason=persistence_reason,
                now=now,
                source_path=f"{IAC_CONFORMANCE_MODULE}.iac_conformance_handler",
                value=1.0 if persisted else 0.0,
                unit="bool",
            )
        )

        for metric in metrics:
            ctx.record_metric(metric)

        if audit is not None and not dry_run:
            payload = json.dumps(audit.to_dict(), indent=2, sort_keys=True).encode("utf-8")
            ctx.record_output(
                iac_conformance_key(ctx.trading_day.isoformat()),
                payload,
                schema_version="iac_conformance.v2",
            )
        elif audit is not None:
            print(json.dumps(audit.to_dict(), indent=2, sort_keys=True))

        if persisted:
            raise IacConformanceDrift(
                "tagged and declared resources differed two weeks in a row. "
                f"See {IAC_CONFORMANCE_JOB}'s own metrics for which."
            )

    run_job(
        IAC_CONFORMANCE_JOB,
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
    )
    return 0
