"""Two page conditions, one heartbeat, and nothing else (plan §4.6, §9.3).

1. **Absence**: a scheduled job's manifest does not exist by its deadline.
2. **Failure**: a manifest exists with `status: failed`.

Everything else is a console row that pages nobody.

Deadlines are declared in `components.yaml` and read from there. They follow the trading
calendar (§4.12), so a holiday raises no page. The number of pages is a metric with a
ceiling, and exceeding it is a defect here, never a reason to add a suppression (§11.1).

The heartbeat is not a third condition. It answers whether the alerting path itself is
alive.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import ValidationError

from crucible.calendar import (
    TRADING_DAYS_PER_WEEK,
    assert_trading_day,
    next_trading_day,
    previous_trading_day,
    resolve_trading_day,
)
from crucible.champion import ChampionPointer, ChampionUnusableError
from crucible.components import (
    NYSE_TZ,
    Component,
    Deadline,
    load_registry,
    scheduled_components,
)
from crucible.dispatch_argv import dispatch_target_trading_day, flag_value
from crucible.documents import (
    load_store_document,
    read_listed_document,
    read_manifests_under,
    read_store_document,
)
from crucible.keys import (
    ALERTS_ROOT,
    DISPATCH_ROOT,
    MIGRATIONS_ROOT,
    RUNS_ROOT,
    TRADER_SHADOW_BOOKS_PREFIX,
    arena_cycle_key,
    champion_key,
    dispatch_exit_key,
    dispatch_key,
    dispatch_prefix,
    is_manifest_key,
    manifest_key,
    parse_bus_key,
    parse_dispatch_key,
    parse_manifest_key,
    parse_migration_key,
    shadow_books_key,
    slot_bench_key,
)
from crucible.manifest import manifest_prefix
from crucible.models import (
    DISPATCH_EXIT_CLASS_RECLAIMED,
    ArenaCycleDocument,
    DispatchExitDocument,
    DispatchRecordDocument,
)
from crucible.release_history import UNDECLARED, ReleaseInForce
from crucible.required import require_env
from crucible.slots import SLOTS, is_control_arm, owed_slot_manifests
from crucible.slots.cycle import MIN_ACTIVE_ARMS_FINDING_METRIC
from crucible.store import Store
from crucible.synthetic import (
    SYNTHETIC_SUBJECT_PREFIX,
    args_synthetic_marker,
    manifest_synthetic_marker,
    synthetic_routing_active,
)
from crucible.weekly import ARC_JOB, failed_stage_job

__all__ = [
    "ALERT_BUS_SCHEMA_VERSION",
    "CATCH_UP_TRADING_DAYS",
    "CAUSE_MATCHERS",
    "CEILING_WINDOW_TRADING_DAYS",
    "DISPATCH_ABSENCE_HORIZON",
    "InstanceReading",
    "IndistinguishableInvocation",
    "indistinguishable_invocation_findings",
    "indistinguishable_invocation_metric",
    "on_demand_graded_jobs",
    "MUTED_TOPIC_VAR",
    "muted_topic",
    "MUTED_TOPIC_ARN_VAR",
    "PAGES_PER_MONTH_CEILING",
    "PAGES_TOPIC_VAR",
    "pages_topic",
    "PAGES_TOPIC_ARN_VAR",
    "NON_OPERATOR_DESTINATIONS",
    "PAGE_CONDITIONS",
    "PENDING_CONFIRMATION",
    "SUBSCRIBERS_METRIC",
    "SESSION_SERVED_METRIC",
    "BACK_OFFICE_FAIL_METRICS",
    "BACK_OFFICE_JOB",
    "EXCEPTION_OVERDUE_METRIC",
    "EXCEPTION_SCORE_METRIC",
    "ORDER_BOOK_JOB",
    "ORDER_BOOK_METRIC",
    "ORDER_BOOK_REQUIRED_FROM",
    "OVERDUE_LOOKBACK_TRADING_DAYS",
    "TRADER_RECONCILE_JOB",
    "SHADOW_BOOKS_DEADLINE",
    "SHADOW_BOOKS_JOB",
    "SWEEP_JOB",
    "TRADER_SESSION_JOB",
    "Page",
    "PageGroup",
    "SubscriberReading",
    "StoreAccessError",
    "TopicUnresolvedError",
    "bus_key",
    "bus_row",
    "cause_key",
    "ceiling_metric",
    "MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS",
    "days_to_evaluate",
    "dedup_key",
    "emit",
    "evaluate_absence",
    "evaluate_dispatch_absence",
    "evaluate_failure",
    "failure_page",
    "evaluate_held_session",
    "evaluate_order_book",
    "evaluate_back_office_breaks",
    "evaluate_min_active_arms",
    "evaluate_served_champion",
    "evaluate_shadow_books_absence",
    "group_pages",
    "shadow_books_due_at",
    "heartbeat",
    "incident_id",
    "incident_key",
    "pages_in_range",
    "pages_in_window",
    "pages_topic_subscribers",
    "page_failed_run",
    "parse_now_override",
    "send",
    "sweep",
    "topic_arn",
]

#: Exhaustive. A third member is a design change.
PageCondition = Literal["absence", "failure"]
PAGE_CONDITIONS: tuple[str, ...] = ("absence", "failure")


@dataclass(frozen=True)
class Page:
    """One page. ``run_id`` is None only for an absence page, because there was no run."""

    condition: PageCondition
    job: str
    trading_day: dt.date
    reason: str
    run_id: str | None = None

    #: What the run declared itself to be when it was synthetic: a replay, a fault injection, or
    #: both (`crucible.synthetic`). Taken from the invocation, never guessed from a name.
    synthetic: str | None = None

    def __post_init__(self) -> None:
        if self.condition not in PAGE_CONDITIONS:
            raise ValueError(
                f"{self.condition!r} is not a page condition. There are exactly two "
                f"({PAGE_CONDITIONS}); a third is a design change, not a config value."
            )
        if not self.reason.strip():
            raise ValueError(
                f"a {self.condition} page for {self.job} on {self.trading_day} carries "
                "no reason. A page an operator cannot act on is noise with an alarm "
                "attached."
            )
        if self.condition == "failure" and self.run_id is None:
            raise ValueError(
                "a failure page must carry the run_id of the failed run — the manifest "
                "exists, so its correlation identity does. Only an ABSENCE page "
                "legitimately has none."
            )


def dedup_key(condition: str, subject: str, trading_day: dt.date) -> str:
    """One key per condition, incident subject and trading day (§4.6).

    ``subject`` is the cause the members share (:func:`incident_key`), never one member's job:
    that would change with the membership, and one incident would page again.
    """
    return f"{condition}:{subject}:{trading_day.isoformat()}"


@dataclass(frozen=True)
class PageGroup:
    """One page, N members, one cause (§9.3). The unit that is delivered and that is counted
    against the ceiling.
    """

    cause_key: str
    members: tuple[Page, ...]

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("a page group with no members is not a page")

    @property
    def condition(self) -> str:
        return self.members[0].condition

    @property
    def trading_day(self) -> dt.date:
        return self.members[0].trading_day

    @property
    def severity(self) -> str:
        """Both conditions are incidents. Anything less is a console row (§4.6)."""
        return "error"

    @property
    def synthetic(self) -> str | None:
        """The synthetic descriptors this incident's members carry, joined, or None.

        :func:`cause_key` keeps synthetic and real pages apart, so a group is never a mixture.
        """
        markers = sorted({m.synthetic for m in self.members if m.synthetic})
        return "; ".join(markers) if markers else None

    def render(self) -> str:
        jobs = ", ".join(sorted({m.job for m in self.members}))
        # The banner leads, so that a reader sees it before anything is cut off.
        banner = f"SYNTHETIC ({self.synthetic}) " if self.synthetic else ""
        head = (
            f"[crucible-v2] {banner}{self.condition.upper()} on "
            f"{self.trading_day.isoformat()} "
            f"({len(self.members)} member{'s' if len(self.members) > 1 else ''}): {jobs}"
        )
        lines = [head, f"cause: {self.cause_key}"]
        if self.synthetic:
            lines.append(
                "synthetic: this run declared itself "
                f"{self.synthetic} on its own invocation — it is a deliberate exercise, "
                "not an observed production failure. Nothing about the live system is "
                "known to be wrong from this page alone."
            )
        for m in sorted(self.members, key=lambda x: x.job):
            run = f" run_id={m.run_id}" if m.run_id else ""
            lines.append(f"  - {m.job}:{run} {m.reason}")
        return "\n".join(lines)


# ── The causal grouping key ───────────────────────────────────────────────
#
# Ordered: the first matcher whose substring is in the reason claims the page. A reason that
# matches nothing groups on its own job, because one page for unrelated failures would hide
# all but one of them.
CAUSE_MATCHERS: tuple[tuple[str, str], ...] = (
    ("data_source_unavailable", "data source"),
    ("data_source_unavailable", "yfinance"),
    ("data_source_unavailable", "fred"),
    ("router_unavailable", "router"),
    ("router_unavailable", "provider_5xx"),
    ("router_unavailable", "provider_timeout"),
    ("spot_interruption", "spot_interruption"),
    ("stale_release_pointer", "StaleReleasePointerError"),
    ("s3_unavailable", "s3_throttling"),
)


def cause_key(page: Page) -> str:
    """The key N members share when they failed for one reason.

    An absence groups on the trading day alone: every missing manifest of one day asks for
    the same action. A synthetic page has a prefix on its subject, so that an exercise and a
    real failure are never one incident.
    """
    prefix = SYNTHETIC_SUBJECT_PREFIX if page.synthetic else ""
    if page.condition == "absence":
        return f"{prefix}absence:{page.trading_day.isoformat()}"
    haystack = page.reason.lower()
    if page.job == BACK_OFFICE_JOB:
        # A failed read of secondary evidence must not change the cause.
        haystack = haystack.split("\n    queue evidence unavailable:", 1)[0]
    for key, needle in CAUSE_MATCHERS:
        if needle.lower() in haystack:
            return f"{prefix}{key}:{page.trading_day.isoformat()}"
    # A weekly arc that failed because of a stage is that stage's incident, not a second one.
    # Keyed on the stage's job, the arc's page joins the stage's group.
    subject = page.job
    if page.job == ARC_JOB:
        subject = failed_stage_job(page.reason) or subject
    return f"{prefix}{subject}:{page.trading_day.isoformat()}"


def group_pages(pages: Sequence[Page]) -> list[PageGroup]:
    """Collapse pages onto their shared causes, deterministically ordered."""
    buckets: dict[str, list[Page]] = {}
    for page in pages:
        buckets.setdefault(cause_key(page), []).append(page)
    return [
        PageGroup(cause_key=key, members=tuple(sorted(buckets[key], key=lambda p: p.job)))
        for key in sorted(buckets)
    ]


# ── Incident identity ─────────────────────────────────────────────────────
#
# One incident, not one observation of it: the sweep runs nightly and sees a persistent
# fault every time. The dedup key, the bus key and the ceiling metric derive from this.

#: One store-key segment. Narrow, because a `/`, a `:` or a second date would break the key.
INCIDENT_ID_RE = re.compile(r"[A-Za-z0-9_.]+")


def _incident_subject(group: PageGroup) -> str:
    """The cause half of ``group.cause_key``: what the incident is about, without the trading
    day.
    """
    subject, separator, _day = group.cause_key.rpartition(":")
    return subject if separator else group.cause_key


def incident_key(group: PageGroup) -> str:
    """The stable identity of one incident (§4.6, §2 row 6): the same across sweeps and when
    members come and go.
    """
    return dedup_key(group.condition, _incident_subject(group), group.trading_day)


def incident_id(group: PageGroup) -> str:
    """:func:`incident_key` as one store-key segment, without the trading day, which the bus key
    already carries.

    Raises on an unexpected subject. Rewriting it could merge two incidents into one row.
    """
    subject = _incident_subject(group)
    if not INCIDENT_ID_RE.fullmatch(subject):
        raise ValueError(
            f"{subject!r} is not usable as an incident id segment (expected "
            f"{INCIDENT_ID_RE.pattern}). Sanitising it would risk mapping two distinct "
            "causes onto one bus row, which would hide one of them entirely."
        )
    return f"{group.condition}.{subject}"


# ── The days a sweep is answerable for ────────────────────────────────────

#: The sweep's own registry row. Its manifests tell on which days the sweep ran.
SWEEP_JOB = "alerts.sweep"

#: The job whose manifest is the info heartbeat's console surface (`-I10593`).
HEARTBEAT_JOB = "heartbeat"

#: How far back a sweep looks again: one trading week. A longer gap means that the sweep
#: itself was down, which the heartbeat reports (§9.3).
CATCH_UP_TRADING_DAYS = TRADING_DAYS_PER_WEEK

#: The hour :func:`parse_now_override` anchors an override to: when the real sweep fires.
_OVERRIDE_ANCHOR_HOUR_ET = 21


def parse_now_override(raw: str, *, actual_now: dt.datetime | None = None) -> dt.datetime:
    """``--now`` on `crucible alerts.sweep`: evaluate at another instant than the real clock.

    The sweep's windows and the gate's live grading window both end at the real clock, so a
    fault could not be exercised for real without being graded. This lets an operator sweep a
    past trading day (`alpha-engine-config-I10125`).

    ``raw`` is a trading day, resolved to :data:`_OVERRIDE_ANCHOR_HOUR_ET` in New York that
    day. A malformed day, a day without a session and a future instant all raise
    :class:`ValueError`. ``actual_now`` is for tests.
    """
    try:
        day = dt.date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"--now must be YYYY-MM-DD (a trading day); got {raw!r} ({exc})") from exc
    assert_trading_day(day, context=f"alerts.sweep --now {raw}")
    moment = dt.datetime.combine(day, dt.time(_OVERRIDE_ANCHOR_HOUR_ET, 0), tzinfo=NYSE_TZ)
    moment_utc = moment.astimezone(dt.UTC)
    now = (actual_now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    if moment_utc > now:
        raise ValueError(
            f"--now {raw} resolves to {moment_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}, which is "
            f"in the future (now is {now.strftime('%Y-%m-%dT%H:%M:%SZ')}). A sweep cannot "
            "evaluate a day that has not happened — that would page for something that "
            "has not occurred, not replay something that has."
        )
    return moment_utc


def days_to_evaluate(
    store: Store,
    moment: dt.datetime,
    *,
    window_trading_days: int = CATCH_UP_TRADING_DAYS,
) -> list[dt.date]:
    """Today's trading day, plus every day in the window since the sweep's first run in it,
    whether or not the sweep ran on them.

    A pass over a day is a reading at one instant, not a verdict: a late manifest, or a
    deadline that had not arrived yet, is only visible to a later pass
    (`alpha-engine-config-I9960`). Days before the first observed run are left out, because
    no sweep was there to watch them.

    This cannot page twice: the day gives the same :func:`incident_key`, and :func:`emit`
    records another observation of the open incident.
    """
    today = resolve_trading_day(moment)
    candidates: list[dt.date] = []
    day = today
    for _ in range(window_trading_days):
        day = previous_trading_day(day)
        candidates.append(day)
    # Any manifest of that day counts, whatever its discriminator. Manifests only: a job may
    # file other evidence under the same prefix.
    ran = {
        d
        for d in candidates
        if any(
            is_manifest_key(k) for k in store.list_keys(manifest_prefix(SWEEP_JOB, d.isoformat()))
        )
    }
    if not ran:
        # A cold start, or a sweep that was down for longer than the window, which is the
        # heartbeat's finding.
        return [today]
    # Not only the missed days: a deadline on the next calendar day is always still ahead when
    # the sweep looks at its own trading day.
    first_seen = min(ran)
    return sorted({today, *(d for d in candidates if d >= first_seen)})


class StoreAccessError(RuntimeError):
    """One or more manifest prefixes could not be listed at all.

    That says something about our access and nothing about the job, so it is neither an
    absence nor a page. It is raised, and the sweep's own `failed` manifest carries it.
    """


@dataclass(frozen=True)
class _KeysRead:
    """A prefix listing, or the reason it could not be taken. Never both."""

    keys: tuple[str, ...] | None
    problem: str | None


def _list_manifest_keys(store: Store, prefix: str) -> _KeysRead:
    """List the store keys under ``prefix``, capturing a read failure instead of raising."""
    try:
        keys = tuple(store.list_keys(prefix))
    except Exception as exc:
        return _KeysRead(
            None,
            f"listing {prefix!r} could not be read: {type(exc).__name__}: {exc}. That is a "
            "statement about our access, not about the job being watched",
        )
    return _KeysRead(keys, None)


def _arc_declared_members(
    store: Store, trading_day: dt.date, access_faults: list[str] | None
) -> frozenset[str] | None:
    """The jobs that the arc which ran for ``trading_day`` declared, or ``None`` without
    evidence.

    A job that joined the arc after that day was never going to start then, so today's
    registry must not grade it (`alpha-engine-config-I10711`). An `ok` arc records every stage
    it planned as an input, so its inputs are its declared set.

    A missing, failed or malformed arc manifest gives ``None``, and the member is graded
    against the current registry: when unsure, page. A read that raises is an access fault, as
    in :func:`evaluate_absence`.
    """
    key = manifest_key(ARC_JOB, trading_day.isoformat())
    read = read_store_document(store, key)
    if read.access_problem:
        problem = str(read.problem)
        if access_faults is None:
            raise StoreAccessError(problem)
        access_faults.append(problem)
        return None
    document = read.document
    if document is None or document.get("status") != "ok":
        return None
    inputs = document.get("inputs")
    if not isinstance(inputs, list):
        return None
    members: set[str] = set()
    for entry in inputs:
        parsed = parse_manifest_key(entry.get("key", "")) if isinstance(entry, dict) else None
        if parsed is None:
            # A partial set could leave out a member it merely failed to parse.
            return None
        members.add(parsed[0])
    return frozenset(members)


def _absence_subject(
    name: str, trading_day: dt.date, missing_slots: Sequence[str], delivered: set[str | None]
) -> str:
    """What an absence page says is missing: the whole job, or the owed slots. The delivered
    slots are named too.
    """
    prefix = manifest_prefix(name, trading_day.isoformat())
    if not missing_slots:
        return f"no manifest under {prefix}"
    present = sorted(d for d in delivered if d is not None)
    return (
        f"no manifest for slot(s) {', '.join(missing_slots)} under {prefix} "
        f"(delivered: {', '.join(present) or 'none'})"
    )


# ── The two page conditions ───────────────────────────────────────────────


def evaluate_absence(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    watched_by: str = SWEEP_JOB,
    access_faults: list[str] | None = None,
    release_history: ReleaseInForce | None = None,
) -> list[Page]:
    """Page for every scheduled job whose manifest is missing past its deadline.

    Deadlines come from `components.yaml` and move with the trading calendar. Only past
    deadlines are evaluated, over every day of :func:`days_to_evaluate`.

    ``watched_by`` selects the rows by the registry's `absence_watched_by`: the sweep takes
    the default, and :func:`heartbeat` watches the sweep itself.

    ``release_history`` tells which release was in force at a deadline and what it declared
    (:mod:`crucible.release_history`). It defaults to the store's own pointer history; a
    backend without one grades every row against the current registry.

    ``access_faults``: with a list, prefixes that could not be read are collected there and
    the evaluation goes on, so that the caller can page what it found and then raise. With
    ``None`` the first one raises :class:`StoreAccessError`.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = scheduled_components(registry)
    pages: list[Page] = []
    history: ReleaseInForce | None = None
    for trading_day in days_to_evaluate(store, moment):
        # Read at most once, and only when an arc row is due.
        arc_declared: frozenset[str] | None = None
        arc_read = False
        for name, component in sorted(reg.items()):
            if component.absence_watched_by != watched_by:
                continue
            assert component.deadline is not None  # Component.__post_init__ guarantees it
            # Which days first, then by when: a weekly row is not late on a Tuesday.
            if not component.deadline.applies_on(trading_day):
                continue
            due = component.deadline.due_at(trading_day)
            if moment < due:
                continue
            # An arc member is due only if the arc that ran that day declared it.
            if component.dispatch == "arc":
                if not arc_read:
                    arc_declared = _arc_declared_members(store, trading_day, access_faults)
                    arc_read = True
                if arc_declared is not None and name not in arc_declared:
                    continue
            # A listing and not one key, because a job with a discriminator writes several manifests
            # per day. Manifests only: other evidence under the prefix must not hide an absence. A
            # prefix that cannot be listed gives no page and is carried out to the caller.
            prefix = manifest_prefix(name, trading_day.isoformat())
            read = _list_manifest_keys(store, prefix)
            if read.problem is not None:
                if access_faults is None:
                    raise StoreAccessError(read.problem)
                access_faults.append(read.problem)
                continue
            delivered = {parsed[2] for parsed in map(parse_manifest_key, read.keys or ()) if parsed}
            # A job that owes one manifest per slot is absent for each slot without its own,
            # whatever the other slots delivered (`alpha-engine-config-I12054`). One page names them
            # all.
            owed = owed_slot_manifests(name)
            missing_slots: list[str] = []
            if owed is None:
                if delivered:
                    continue
            else:
                missing_slots = sorted(owed - delivered)
                if not missing_slots:
                    continue
            # Due only if the release in force at the deadline declared the row
            # (`alpha-engine-config-I10718`). Checked last, so that a job that delivered costs no
            # read.
            if component.dispatch in ("scheduler", "github-actions", "box-timer"):
                if history is None:
                    history = release_history or ReleaseInForce.for_store(store)
                declaration = history.declaration(name, due)
                if declaration.access_problem:
                    if access_faults is None:
                        raise StoreAccessError(declaration.detail)
                    if declaration.detail not in access_faults:
                        access_faults.append(declaration.detail)
                if declaration.verdict == UNDECLARED:
                    continue
            pages.append(
                Page(
                    condition="absence",
                    job=name,
                    trading_day=trading_day,
                    reason=(
                        _absence_subject(name, trading_day, missing_slots, delivered) + "; due "
                        f"{component.deadline.describe(trading_day)} "
                        f"({due.strftime('%Y-%m-%dT%H:%M:%SZ')}), now "
                        f"{moment.strftime('%Y-%m-%dT%H:%M:%SZ')}"
                    ),
                )
            )
    return pages


#: How long a dispatch that has not recorded its own end may take before its missing
#: manifest pages. The slowest run measured over all dispatchable jobs took about five
#: hours; this is 1.5 times that (`alpha-engine-config-I11032`).
#:
#: It does not delay the usual page: a box writes an exit record when it ends, and such a
#: dispatch is graded on the next sweep (:func:`_dispatch_has_ended`). This only governs a
#: box that recorded no end, because it still runs or died too hard.
DISPATCH_ABSENCE_HORIZON = dt.timedelta(hours=8)


@dataclass(frozen=True)
class InstanceReading:
    """What `ec2:DescribeInstances` said about one instance.

    `known` is False when EC2 no longer knows the instance, which is not the same as an
    instance without a recorded reason (`alpha-engine-config-I11049`).
    """

    known: bool
    reason: str | None


def _default_describe_instance_state_reason(instance_id: str) -> InstanceReading:
    """`ec2:DescribeInstances`'s `StateReason.Message` for ``instance_id``. The only place in
    this module that touches EC2.

    Only useful as a last resort: EC2 forgets a terminated instance after about an hour, long
    before this detector pages.
    """
    import boto3  # noqa: PLC0415 - lazy on purpose

    ec2 = boto3.client("ec2")
    response = ec2.describe_instances(InstanceIds=[instance_id])
    for reservation in response.get("Reservations", ()):
        for instance in reservation.get("Instances", ()):
            message = instance.get("StateReason", {}).get("Message")
            return InstanceReading(True, message or None)
    return InstanceReading(False, None)


#: The log group a dispatched box ships its console to, for when no exit record names it. The
#: stream is the instance id.
BOX_LOG_GROUP_TEMPLATE = "/crucible/{job}"


def _default_read_box_log_tail(job: str, instance_id: str) -> str | None:
    """The tail of the box's CloudWatch stream, or ``None`` if there is none.

    The fallback for when there is no exit record (`alpha-engine-config-I11050`).
    """
    import boto3  # noqa: PLC0415 - lazy on purpose

    logs = boto3.client("logs")
    response = logs.get_log_events(
        logGroupName=BOX_LOG_GROUP_TEMPLATE.format(job=job),
        logStreamName=instance_id,
        limit=_BOX_LOG_TAIL_EVENTS,
        startFromHead=False,
    )
    lines = [event.get("message", "").rstrip() for event in response.get("events", ())]
    text = "\n".join(line for line in lines if line)
    return text or None


#: How many trailing console events are read. The last few dozen hold the traceback.
_BOX_LOG_TAIL_EVENTS = 60


#: `ec2:DescribeInstances`' own `StateReason.Message` for a reclaimed spot box, which is
#: dispatched again and not investigated.
_SPOT_RECLAMATION_MARKER = "Server.SpotInstanceTermination"


def _read_dispatch_exit_record(store: Store, job: str, dispatch_id: str) -> Any:
    """The dispatch's own exit record as a :class:`crucible.models.DispatchExitDocument`, a
    ``str`` saying why the record could not be used, or ``None`` when there is none.
    """
    key = dispatch_exit_key(job, dispatch_id)
    # Most often absent. Unreadable is different: it is a defect in the writer.
    read = read_store_document(store, key)
    if read.absent:
        return None
    if read.problem is not None or read.document is None:
        return f"the exit record {key} could not be read: {read.problem}"
    try:
        return DispatchExitDocument.model_validate(read.document)
    except ValidationError as exc:
        return f"the exit record {key} does not conform ({exc})"


def _exit_record_classification(record: Any, successor_present: bool | None) -> str:
    """An absence page's cause sentence, built from the box's own account."""
    detail = (
        f"the box recorded its own exit: {record.exit_class} (code {record.exit_code}), "
        f"manifest_written={str(record.manifest_written).lower()}"
    )
    if record.last_error_line:
        detail += f'; last error line: "{record.last_error_line}"'
    if record.log_group and record.log_stream:
        detail += f"; full console {record.log_group} :: {record.log_stream}"
    if record.exit_class == "ok" and not record.manifest_written:
        # Reported here, where a person sees it. A refusal inside the dying box would lose the
        # record (`alpha-engine-config-I11050`).
        detail += (
            " — THE JOB EXITED 0 AND NO MANIFEST IS AT THE KEY IT OWED"
            f"{f' ({record.expected_manifest_key})' if record.expected_manifest_key else ''}"
            ": repo rule 1 ('manifest or it did not happen') is broken by a run that "
            "believes it succeeded, so treat the work as NOT DONE and find what "
            "swallowed the write — this is not a dispatch failure"
        )
        return detail
    if record.exit_class == DISPATCH_EXIT_CLASS_RECLAIMED:
        if not record.redispatch_expected:
            detail += (
                " — reclaimed with the attempt ladder exhausted; this dispatch is "
                "genuinely over and the work did not happen"
            )
        elif successor_present is True:
            detail += (
                f" — reclaimed and re-dispatched as {record.next_attempt_dispatch_id}; "
                "grade the successor, not this record"
            )
        elif successor_present is False:
            # A reclaimed attempt writes no manifest on the promise that the dispatcher launches the
            # job again. This says when that did not happen (`alpha-engine-config-I11051`).
            detail += (
                f" — RECLAIMED AND THE RE-DISPATCH WAS NOT KEPT: this attempt declared "
                f"a successor ({record.next_attempt_dispatch_id}) and no dispatch record "
                "for it exists. The manifest suppression was made on that promise, so "
                "the work did not happen and nothing else says so; re-dispatch it"
            )
        else:
            detail += (
                " — reclaimed; the successor could not be looked up, so whether the "
                "re-dispatch was kept is unknown"
            )
    return detail


def _classify_dispatch_absence(
    store: Store,
    job: str,
    dispatch_id: str,
    instance_id: str,
    describe_instance_state_reason: Callable[[str], InstanceReading],
    read_box_log_tail: Callable[[str, str], str | None],
    successor_present: bool | None = None,
) -> str:
    """The text of an absence page that says how the dispatched instance ended.

    Text on the existing absence page, not a third condition (§4.6). It asks, in this order:
    the exit record the box wrote (`crucible.dispatch_exit`), its CloudWatch stream, and
    `ec2:DescribeInstances` (`alpha-engine-config-I11049`, `-I11050`).

    Never raises. A deliberate swallow (`crucible/AGENTS.md` rule 5): the failure mode is "a
    source could not be read", the page itself still fires, and this text records it.
    """
    record = _read_dispatch_exit_record(store, job, dispatch_id)
    if isinstance(record, DispatchExitDocument):
        return _exit_record_classification(record, successor_present)
    unreadable_exit_record = record if isinstance(record, str) else None

    try:
        tail = read_box_log_tail(job, instance_id)
    except Exception as exc:  # noqa: BLE001 - see docstring
        tail = None
        log_problem: str | None = f"its CloudWatch stream could not be read ({exc!r})"
    else:
        log_problem = None
    if tail:
        from crucible.dispatch_exit import last_error_line  # noqa: PLC0415 - import cycle

        named = last_error_line(tail)
        said = f'last error line: "{named}"' if named else "no line in it names an error"
        prefix = (
            "no exit record (the box died before its trap, or is running an older "
            "release); its CloudWatch stream "
            f"{BOX_LOG_GROUP_TEMPLATE.format(job=job)} :: {instance_id} says: {said}"
        )
        return f"{unreadable_exit_record}; {prefix}" if unreadable_exit_record else prefix

    try:
        reading = describe_instance_state_reason(instance_id)
    except Exception as exc:  # noqa: BLE001 - see docstring
        ec2_text = (
            f"termination cause unknown ({instance_id}): ec2:DescribeInstances failed "
            f"({exc!r}); classify by hand"
        )
    else:
        if reading.reason and _SPOT_RECLAMATION_MARKER in reading.reason:
            ec2_text = (
                f"reclaimed by AWS ({reading.reason}) — re-dispatch is the fix, not investigation"
            )
        elif reading.reason:
            ec2_text = f"instance state reason: {reading.reason} — investigate the box directly"
        elif reading.known:
            ec2_text = (
                f"EC2 knows {instance_id} and recorded no state reason — it is still "
                "running, or it terminated with nothing recorded"
            )
        else:
            # The usual case: EC2 forgets a terminated instance before this page can fire.
            ec2_text = (
                f"EC2 no longer knows {instance_id} (an instance is purged from "
                "DescribeInstances roughly an hour after termination, and this page "
                "cannot fire before 3h) — EC2 cannot classify a page this old"
            )
    missing = [
        "no exit record",
        log_problem or "no CloudWatch stream",
    ]
    if unreadable_exit_record:
        missing[0] = unreadable_exit_record
    return (
        f"{'; '.join(missing)}; {ec2_text}. NOTHING recorded this box's exit: it died "
        "before reaching its trap — a boot failure or a hard reclaim — which is the one "
        "case the EC2 API and the spot-interruption event are worth consulting"
    )


@dataclass(frozen=True)
class _ClearingVerdict:
    """Whether a dispatch's own manifest is at the key, and if not, why not.

    Only `cleared` silences a dispatch. A manifest of another run and one that cannot be read
    both page, each with its own text.
    """

    cleared: bool
    detail: str
    listing_problem: str | None = None


def _manifest_clears_dispatch(
    store: Store, prefix: str, dispatched_at: dt.datetime
) -> _ClearingVerdict:
    """Does a manifest under ``prefix`` belong to the dispatch made at ``dispatched_at``?

    That a manifest exists is not enough: a job without a discriminator reuses its key, so an
    earlier run's success would hide a dispatch that died (`alpha-engine-config-I10981`).

    A manifest that names this dispatch's id clears it. Otherwise a run that started before
    the dispatch cannot be its own. A manifest without a readable `started` clears nothing and
    pages.
    """
    read = read_manifests_under(store, prefix)
    if read.listing_problem is not None:
        return _ClearingVerdict(
            False, "the manifest prefix could not be listed", read.listing_problem
        )
    if not read.documents and not read.faults:
        return _ClearingVerdict(False, "no manifest")
    stale: list[str] = []
    unreadable: list[str] = [f"{key} ({why})" for key, why in sorted(read.faults.items())]
    for key, document in read.documents:
        started = _parse_dispatch_time(document.get("started"))
        if started is None:
            unreadable.append(
                f"{key} (started {document.get('started')!r} is absent or unparseable)"
            )
            continue
        if started >= dispatched_at:
            return _ClearingVerdict(True, f"{key} was written by this dispatch")
        stale.append(
            f"{key} (run_id {document.get('run_id', '<none>')}, status "
            f"{document.get('status', '<none>')}, started "
            f"{started.strftime('%Y-%m-%dT%H:%M:%SZ')})"
        )
    if unreadable:
        return _ClearingVerdict(
            False,
            "a manifest exists but could not be aged against this dispatch — "
            + "; ".join(unreadable)
            + " — an unreadable manifest is not a clear",
        )
    return _ClearingVerdict(
        False,
        "the only manifest(s) here PREDATE this dispatch and were written by an "
        "earlier run — " + "; ".join(stale),
    )


#: How `crucible.migrate` stamps `migration_run_id` at the start of a run: the only time a
#: `NON_JOB_HANDLERS` record carries.
_MIGRATION_RUN_ID_FORMAT = "%Y%m%dT%H%M%S%fZ"


def _parse_migration_run_id(run_id: str) -> dt.datetime | None:
    """``run_id`` as the UTC instant it encodes, or ``None`` for another shape, such as the ULID
    `migrate.history` files under the same root.
    """
    try:
        return dt.datetime.strptime(run_id, _MIGRATION_RUN_ID_FORMAT).replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def _migration_clears_dispatch(store: Store, dispatched_at: dt.datetime) -> _ClearingVerdict:
    """Does any migration record under :data:`crucible.keys.MIGRATIONS_ROOT` postdate
    ``dispatched_at``?

    A `crucible.cli.NON_JOB_HANDLERS` member writes no run manifest, only such a record, under
    a trading day the box takes from its own clock. So the whole root is listed
    (`alpha-engine-config-I11022`).

    The record names no job, so one of these handlers can clear a dispatch of another.
    """
    listed = _list_manifest_keys(store, MIGRATIONS_ROOT)
    if listed.problem is not None:
        return _ClearingVerdict(False, "the migrations prefix could not be listed", listed.problem)
    for key in sorted(listed.keys or ()):
        parsed = parse_migration_key(key)
        if parsed is None:
            continue
        _trading_day, run_id = parsed
        written_at = _parse_migration_run_id(run_id)
        if written_at is None:
            continue
        if written_at >= dispatched_at:
            return _ClearingVerdict(True, f"{key} was written after this dispatch")
    return _ClearingVerdict(False, "no migration record newer than this dispatch")


@dataclass(frozen=True)
class IndistinguishableInvocation:
    """One manifest key that cannot tell N invocations of a job apart."""

    job: str
    trading_day: str
    key: str
    run_id: str


def indistinguishable_invocation_findings(
    store: Store,
    *,
    days: Sequence[dt.date],
    registry: dict[str, Component] | None = None,
) -> list[IndistinguishableInvocation]:
    """Every manifest key in the window that several runs of one job overwrote.

    A job without a ``discriminator`` that runs twice on one trading day keeps only its last
    manifest (`alpha-engine-config-I10967`). The jobs checked are every active row whose
    `dispatch` is `null`: nothing bounds how often those run.

    A prefix that cannot be listed raises :class:`StoreAccessError`; no data is not a pass.
    """
    reg = registry if registry is not None else load_registry()
    findings: list[IndistinguishableInvocation] = []
    for name, component in sorted(reg.items()):
        if component.lifecycle != "ACTIVE" or component.dispatch is not None:
            continue
        for day in days:
            read = read_manifests_under(store, manifest_prefix(name, day.isoformat()))
            if read.listing_problem is not None:
                raise StoreAccessError(read.listing_problem)
            if read.faults:
                raise StoreAccessError(
                    f"manifests under {manifest_prefix(name, day.isoformat())!r} could not "
                    f"be read: {sorted(read.faults)}. A key that cannot be read cannot be "
                    "graded, and grading it as 'not overwritten' would be no data rendered "
                    "as green"
                )
            for key, document in read.documents:
                parsed = parse_manifest_key(key)
                if parsed is None or parsed[2] is not None:
                    continue
                findings.append(
                    IndistinguishableInvocation(
                        job=name,
                        trading_day=day.isoformat(),
                        key=key,
                        run_id=str(document.get("run_id", "<none>")),
                    )
                )
    return findings


def indistinguishable_invocation_metric(
    findings: Sequence[IndistinguishableInvocation],
    *,
    graded_jobs: Sequence[str],
    now: dt.datetime,
) -> dict[str, Any]:
    """A MetricRecord over :func:`indistinguishable_invocation_findings`.

    `unmeasurable`, because an overwritten key says that the record cannot answer, not that
    something went wrong. Not a page: the condition stands until the job gets a discriminator.
    """
    jobs = sorted({f.job for f in findings})
    if findings:
        status = "unmeasurable"
        excerpt = ", ".join(f"{f.key} (run_id {f.run_id})" for f in findings[:5])
        status_reason = (
            f"{len(findings)} undiscriminated manifest key(s) across {len(jobs)} "
            f"on-demand job(s) {jobs}: each holds only its LAST invocation for that "
            f"trading day, so how many runs wrote it is unknowable from the store. "
            f"Keys: {excerpt}"
        )
    else:
        status = "OK"
        status_reason = (
            f"{len(graded_jobs)} on-demand job(s) graded; every manifest key in the "
            "window distinguishes the invocation that wrote it"
        )
    return {
        "name": "indistinguishable_invocations",
        "module": "crucible.alerts",
        "metric_type": "operational",
        "value": float(len(findings)),
        "unit": "manifest_keys",
        "n_floor": 0,
        "n_samples": len(graded_jobs),
        "status": status,
        "status_reason": status_reason,
        "source_path": "runs/{job}/{trading_day}/run.json",
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def on_demand_graded_jobs(registry: dict[str, Component] | None = None) -> list[str]:
    """The jobs :func:`indistinguishable_invocation_findings` checks, for the metric's
    ``n_samples``.
    """
    reg = registry if registry is not None else load_registry()
    return sorted(
        name
        for name, component in reg.items()
        if component.lifecycle == "ACTIVE" and component.dispatch is None
    )


def evaluate_dispatch_absence(
    store: Store,
    *,
    now: dt.datetime | None = None,
    horizon: dt.timedelta = DISPATCH_ABSENCE_HORIZON,
    access_faults: list[str] | None = None,
    describe_instance_state_reason: Callable[[str], InstanceReading] | None = None,
    read_box_log_tail: Callable[[str, str], str | None] | None = None,
) -> list[Page]:
    """Page for every on-demand dispatch whose manifest never appeared.

    The absence condition for jobs without a schedule or a deadline
    (`alpha-engine-config-I10134`). The dispatcher records each request at
    `crucible.keys.dispatch_key` before it starts a box. This finds the trading day each run
    binds to and pages when that dispatch's own manifest (:func:`_manifest_clears_dispatch`)
    is not there past ``horizon``, or as soon as the box has recorded its end
    (:func:`_dispatch_has_ended`).

    Records older than :data:`CATCH_UP_TRADING_DAYS` are not graded, because they are never
    removed. Pages group with the scheduled absences of the same trading day.

    The page says why the box ended (:func:`_classify_dispatch_absence`) and, for one part of
    a `--gap`, how many of the other parts landed (:func:`_gap_fanout_detail`).

    ``access_faults`` works as in :func:`evaluate_absence`. ``describe_instance_state_reason``
    and ``read_box_log_tail`` are for tests.
    """
    # `crucible.cli` imports this module through `crucible.gate`.
    from crucible.cli import NON_JOB_HANDLERS  # noqa: PLC0415 - avoids an import cycle

    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    oldest_graded_day = resolve_trading_day(moment)
    for _ in range(CATCH_UP_TRADING_DAYS):
        oldest_graded_day = previous_trading_day(oldest_graded_day)
    pages: list[Page] = []
    listed = _list_manifest_keys(store, DISPATCH_ROOT)
    if listed.problem is not None:
        if access_faults is None:
            raise StoreAccessError(listed.problem)
        access_faults.append(listed.problem)
        return pages
    for key in sorted(listed.keys or ()):
        parsed = parse_dispatch_key(key)
        if parsed is None:
            continue
        job, dispatch_id = parsed
        read = read_listed_document(store, key)
        if read.problem is not None or read.document is None:
            problem = f"dispatch record {key!r} is unreadable: {read.problem}"
            if access_faults is None:
                raise StoreAccessError(problem)
            access_faults.append(problem)
            continue
        # Refuses only a field of the wrong type.
        try:
            dispatch = DispatchRecordDocument.model_validate(read.document)
        except ValidationError as exc:
            problem = f"dispatch record {key!r} does not conform: {exc}"
            if access_faults is None:
                raise StoreAccessError(problem) from exc
            access_faults.append(problem)
            continue
        args = dispatch.args
        # There is no manifest to read `run_mode` from, so the recorded arguments must tell.
        synthetic = args_synthetic_marker(args)
        dispatched_at = _parse_dispatch_time(dispatch.dispatched_at_utc)
        if dispatched_at is None:
            pages.append(
                Page(
                    condition="absence",
                    job=job,
                    trading_day=resolve_trading_day(moment),
                    reason=(
                        f"dispatch record {key} carries an unreadable "
                        f"dispatched_at_utc ({dispatch.dispatched_at_utc!r}); it "
                        "cannot be graded against the absence horizon and is treated as "
                        "one — a record this module cannot age is a record it cannot "
                        "clear"
                    ),
                    synthetic=synthetic,
                )
            )
            continue
        if moment - dispatched_at < horizon and not _dispatch_has_ended(store, job, dispatch_id):
            continue
        # The same window as the other inputs; a dispatch record is never removed.
        if resolve_trading_day(dispatched_at) < oldest_graded_day:
            continue
        trading_day = _dispatch_target_trading_day(job, args, dispatched_at)
        if job in NON_JOB_HANDLERS:
            prefix = MIGRATIONS_ROOT
            verdict = _migration_clears_dispatch(store, dispatched_at)
        else:
            prefix = manifest_prefix(job, trading_day.isoformat())
            verdict = _manifest_clears_dispatch(store, prefix, dispatched_at)
        if verdict.listing_problem is not None:
            if access_faults is None:
                raise StoreAccessError(verdict.listing_problem)
            access_faults.append(verdict.listing_problem)
            continue
        if verdict.cleared:
            continue
        instance_id = dispatch.instance_id or "unknown"
        if instance_id == "unknown":
            classification = "no instance_id recorded — investigate the box directly"
        else:
            classification = _classify_dispatch_absence(
                store,
                job,
                dispatch_id,
                instance_id,
                describe_instance_state_reason or _default_describe_instance_state_reason,
                read_box_log_tail or _default_read_box_log_tail,
                _successor_dispatch_present(store, job, dispatch_id),
            )
        fanout = _gap_fanout_detail(store, job, args, dispatched_at, moment, horizon)
        pages.append(
            Page(
                condition="absence",
                job=job,
                trading_day=trading_day,
                reason=(
                    f"dispatched {dispatched_at.strftime('%Y-%m-%dT%H:%M:%SZ')} "
                    f"(instance {instance_id}, args {args!r}, dispatch record {key}); "
                    f"{verdict.detail} under {prefix} after "
                    f"{horizon.total_seconds() / 3600:.0f}h, now "
                    f"{moment.strftime('%Y-%m-%dT%H:%M:%SZ')}; {classification}"
                    f"{fanout}"
                ),
                synthetic=synthetic,
            )
        )
    return pages


def _dispatch_has_ended(store: Store, job: str, dispatch_id: str) -> bool:
    """Has this dispatch's box recorded its own end?

    The box writes its exit record after the job and its manifest are done, so with one the
    run is over and not slow (`alpha-engine-config-I11032`). An absent or unreadable record
    does not count as an end, because the box may still be running.
    """
    return isinstance(_read_dispatch_exit_record(store, job, dispatch_id), DispatchExitDocument)


def _successor_dispatch_present(store: Store, job: str, dispatch_id: str) -> bool | None:
    """Does a re-dispatch record for ``dispatch_id`` exist?

    A reclaimed attempt writes no manifest because the dispatcher will launch
    `{prior}-r{n}`; this checks that it did (`alpha-engine-config-I11051`). ``None`` when the
    store could not be asked.
    """
    for n in range(2, MAX_DISPATCH_ATTEMPTS + 1):
        try:
            store.get_bytes(dispatch_key(job, f"{dispatch_id}-r{n}"))
        except KeyError:
            continue
        except Exception:  # noqa: BLE001 - see docstring: unanswerable, not negative
            return None
        return True
    return False


def _gap_fanout_detail(
    store: Store,
    job: str,
    args: Any,
    dispatched_at: dt.datetime,
    moment: dt.datetime,
    horizon: dt.timedelta,
) -> str:
    """`— chunk N of M for gap X`, or "" when this dispatch is not one of a set.

    A `--gap` is healed in parts, each its own dispatch, so a page about one box should say
    how the set stands (`alpha-engine-config-I11051`). Also "" when the store cannot be
    listed: the page does not depend on this.
    """
    gap = _flag_value(args, "--gap")
    if not gap:
        return ""
    window = dispatched_at - _GAP_FANOUT_WINDOW
    siblings: list[tuple[str, dt.datetime, str]] = []
    try:
        keys = sorted(store.list_keys(dispatch_prefix(job)))
    except Exception:  # noqa: BLE001 - enrichment; the page fires either way
        return ""
    for key in keys:
        parsed = parse_dispatch_key(key)
        if parsed is None:
            continue
        read = read_listed_document(store, key)
        if read.problem is not None or read.document is None:
            # Not this sentence's business; `evaluate_dispatch_absence` pages on it.
            continue
        document = read.document
        sibling_args = document.get("args")
        if _flag_value(sibling_args, "--gap") != gap:
            continue
        at = _parse_dispatch_time(document.get("dispatched_at_utc"))
        if at is None or at < window or at > dispatched_at + _GAP_FANOUT_WINDOW:
            continue
        siblings.append((key, at, sibling_args or ""))
    if len(siblings) < 2:
        return ""
    landed = 0
    for _key, at, sibling_args in siblings:
        day = _dispatch_target_trading_day(job, sibling_args, at)
        if _manifest_clears_dispatch(store, manifest_prefix(job, day.isoformat()), at).cleared:
            landed += 1
    return (
        f"; this dispatch is one of {len(siblings)} chunks fanned out for gap {gap!r} "
        f"and {landed} of them have a manifest from this fan-out — the layer is "
        "INCONSISTENT across this chunk's boundary while the chunks around it are "
        "healed"
    )


#: How far either side of a dispatch another part of the same `--gap` still belongs to the
#: same set. They go out within minutes.
_GAP_FANOUT_WINDOW = dt.timedelta(days=1)

#: `crucible.runner.MAX_ATTEMPTS`, restated to avoid an import cycle.
#: `tests/test_cli_and_alerts.py` holds the two equal.
MAX_DISPATCH_ATTEMPTS = 2


#: The names this module's callers and tests use for what lives in `crucible.dispatch_argv`.
_dispatch_target_trading_day = dispatch_target_trading_day
_flag_value = flag_value


def _parse_dispatch_time(raw: Any) -> dt.datetime | None:
    """`dispatched_at_utc` as a timezone-aware datetime, or ``None``. Never raises: one bad
    record becomes a page and does not stop the sweep.
    """
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return dt.datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def evaluate_failure(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page for every manifest written with `status: failed`, over :func:`days_to_evaluate`.

    The page's reason is the manifest's own, word for word. A manifest that does not parse or
    validate is a failure page too.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    pages: list[Page] = []
    for trading_day in days_to_evaluate(store, moment):
        for name, component in sorted(reg.items()):
            if component.lifecycle != "ACTIVE":
                continue
            # Every manifest under the prefix, because a job with a discriminator writes several.
            # One that is not a JSON object is a fault, not an exception.
            listed = read_manifests_under(store, manifest_prefix(name, trading_day.isoformat()))
            if listed.listing_problem is not None:
                # As in :func:`evaluate_absence`: carried out, and raised after the pages went out.
                if access_faults is None:
                    raise StoreAccessError(listed.listing_problem)
                access_faults.append(listed.listing_problem)
                continue
            for key, problem in sorted(listed.faults.items()):
                pages.append(
                    Page(
                        condition="failure",
                        job=name,
                        trading_day=trading_day,
                        reason=f"manifest at {key} is unreadable: {problem}",
                        run_id=_UNPARSEABLE_RUN_ID,
                        # Unreadable, so nothing declared it synthetic; treat it as real.
                        synthetic=None,
                    )
                )
            for _key, manifest in listed.documents:
                page = failure_page(name, trading_day, manifest)
                if page is not None:
                    pages.append(page)
    return pages


def failure_page(job: str, trading_day: dt.date, manifest: Mapping[str, object]) -> Page | None:
    """The failure page for one manifest, or None when it did not fail.

    Shared by the sweep and by :func:`page_failed_run`, so that both give one incident
    identity.
    """
    if manifest.get("status") != "failed":
        return None
    return Page(
        condition="failure",
        job=job,
        trading_day=trading_day,
        reason=str(manifest.get("reason") or "(the manifest recorded no reason)"),
        run_id=str(manifest.get("run_id") or _UNPARSEABLE_RUN_ID),
        synthetic=manifest_synthetic_marker(manifest),
    )


def page_failed_run(
    store: Store,
    *,
    job: str,
    trading_day: dt.date,
    discriminator: str | None,
    transport: Callable[..., object] | None = None,
    now: dt.datetime | None = None,
) -> list[str]:
    """Page one failed run at once, through the sweep's own page, grouping and bus.

    For a job whose failure cannot wait for the nightly sweep, such as `serve.daily`
    (`alpha-engine-config-I16157`). Not a third condition; the sweep later advances the same
    bus row. Returns the bus keys written or advanced, ``[]`` when the manifest is absent or
    did not fail.
    """
    key = manifest_key(job, trading_day.isoformat(), discriminator=discriminator)
    if not store.exists(key):
        return []
    read = read_listed_document(store, key)
    if read.document is None:
        page: Page | None = Page(
            condition="failure",
            job=job,
            trading_day=trading_day,
            reason=f"manifest at {key} is unreadable: {read.problem}",
            run_id=_UNPARSEABLE_RUN_ID,
            synthetic=None,
        )
    else:
        page = failure_page(job, trading_day, read.document)
    if page is None:
        return []
    return emit(store, group_pages([page]), sweep_run_id=None, transport=transport, now=now)


#: The run id of a failure page whose manifest does not parse and so has none to give.
_UNPARSEABLE_RUN_ID = "0" * 26


#: How far back :func:`evaluate_min_active_arms` looks for the first day of a below-floor
#: streak. That day anchors the incident, so a standing state pages once and not every week.
#: Bounded, so that a slot that stays below its floor pages again about once a quarter
#: (`alpha-engine-config-I10636`).
MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS = 60


def _read_arena_cycle(store: Store, slot: str, day: dt.date) -> dict[str, Any] | None:
    """The `arena_cycle` document for ``slot`` on ``day``, or None if absent.

    One that cannot be read or does not validate comes back as `{"__unreadable__": ...}`, so
    that the caller can go on past it.
    """
    key = arena_cycle_key(slot, day.isoformat())
    if not store.exists(key):
        return None
    read = read_listed_document(store, key)
    if read.document is None:
        return {"__unreadable__": read.problem}
    try:
        ArenaCycleDocument.model_validate(read.document)
    except ValidationError as exc:
        return {"__unreadable__": f"{key} does not conform to arena_cycle: {exc}"}
    return read.document


def _latest_arena_cycle(
    store: Store, slot: str, today: dt.date, *, access_faults: list[str] | None
) -> tuple[dt.date, Mapping[str, object]] | None:
    """``slot``'s most recent graded cycle, or None when there is none in the window, which
    :func:`evaluate_absence` covers. An unreadable one goes to ``access_faults``.
    """
    day = today
    for _ in range(MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS):
        cycle = _read_arena_cycle(store, slot, day)
        if cycle is None:
            day = previous_trading_day(day)
            continue
        if "__unreadable__" not in cycle:
            return day, cycle
        _record_fault(str(cycle["__unreadable__"]), access_faults)
        return None
    return None


def _record_fault(problem: str, access_faults: list[str] | None) -> None:
    if access_faults is None:
        raise StoreAccessError(problem)
    if problem not in access_faults:
        access_faults.append(problem)


def evaluate_min_active_arms(
    store: Store,
    *,
    now: dt.datetime | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page once per slot that stands below its floor of active arms (§10.1).

    Uses the failure condition (§4.6 admits two): such a slot cannot produce a comparison.
    The page's job is `slots.{slot}`, and its trading day is the first day of the streak; see
    :data:`MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS`. Only the latest cycle is evaluated.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    today = resolve_trading_day(moment)
    pages: list[Page] = []
    for slot in sorted(SLOTS):
        found = _latest_arena_cycle(store, slot, today, access_faults=access_faults)
        if found is None:
            continue
        latest_day, latest = found
        finding = cast(Mapping[str, object] | None, latest.get(MIN_ACTIVE_ARMS_FINDING_METRIC))
        if not finding or finding.get("status") != "BELOW_FLOOR":
            continue

        grade_manifest_key = manifest_key(
            "experiment.grade", latest_day.isoformat(), discriminator=slot
        )
        grade_manifest = read_store_document(store, grade_manifest_key)
        if grade_manifest.document is None:
            if grade_manifest.problem is not None and not grade_manifest.access_problem:
                run_id = _UNPARSEABLE_RUN_ID
            else:
                problem = grade_manifest.problem or f"{grade_manifest_key} is absent"
                if access_faults is None:
                    raise StoreAccessError(problem)
                access_faults.append(problem)
                continue
        else:
            manifest_run_id = grade_manifest.document.get("run_id")
            if (
                not isinstance(manifest_run_id, str)
                or re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", manifest_run_id) is None
            ):
                problem = f"{grade_manifest_key} has no valid ULID run_id"
                if access_faults is None:
                    raise StoreAccessError(problem)
                access_faults.append(problem)
                continue
            run_id = manifest_run_id

        # Walk back to the first day of the below-floor streak. Most trading days have no cycle and
        # are skipped; only a cycle that was read ends the streak.
        anchor = latest_day
        probe = previous_trading_day(anchor)
        steps = 0
        while steps < MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS:
            prior = _read_arena_cycle(store, slot, probe)
            if prior is None:
                probe = previous_trading_day(probe)
                steps += 1
                continue
            if "__unreadable__" in prior:
                break
            prior_finding = prior.get(MIN_ACTIVE_ARMS_FINDING_METRIC)
            if not prior_finding or prior_finding.get("status") != "BELOW_FLOOR":
                break
            anchor = probe
            probe = previous_trading_day(probe)
            steps += 1

        pages.append(
            Page(
                condition="failure",
                job=f"slots.{slot}",
                trading_day=anchor,
                reason=(
                    f"slot {slot!r}: {finding.get('reason') or 'below its min_active_arms floor'} "
                    f"(latest reading {latest_day.isoformat()})"
                ),
                run_id=run_id,
            )
        )
    return pages


def _input_keys(manifest: Mapping[str, object]) -> set[object]:
    inputs = cast(Sequence[object], manifest.get("inputs") or ())
    return {cast(Mapping[str, object], i).get("key") for i in inputs if isinstance(i, Mapping)}


def _served_champion_resolution(
    slot: str, cycle_day: str, decision: Mapping[str, object], chosen: str
) -> str:
    """The command that ends the mismatch; `promote` alone writes only a decided move."""
    promote = f"crucible promote --run-mode live --slot {slot} --date {cycle_day}"
    seat = f"`{promote} --reason <why> --revert-to"
    if is_control_arm(SLOTS[slot], chosen):
        return (
            "the cycle had no score for the served arm (retired, or not in the register), and "
            f"the control it fell back on may not serve. Seat an arm that may: {seat} <arm>`."
        )
    settle = (
        f"`{promote}`"
        if decision.get("status") == "decided" and decision.get("moved")
        else f"{seat} {chosen}`"
    )
    return f"to serve the cycle's arm: {settle}. To keep another arm on purpose: {seat} <arm>`."


def evaluate_served_champion(
    store: Store,
    *,
    now: dt.datetime | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page a slot whose pointer serves another arm than its latest cycle chose.

    The trader follows the pointer, so it would trade an arm that the weekly run did not
    pick, while every run involved is `ok`. Uses the failure condition, like
    :func:`evaluate_min_active_arms`.

    Silent when the difference is a recorded choice (`promote` held the pointer, an operator
    reverted, or the pointer is newer than the cycle), when there is no pointer, and until
    `promote` finished `ok` on that cycle.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    today = resolve_trading_day(moment)
    pages: list[Page] = []
    for slot in sorted(SLOTS):
        found = _latest_arena_cycle(store, slot, today, access_faults=access_faults)
        if found is None:
            continue
        cycle_day = found[0].isoformat()
        decision = cast(Mapping[str, object], found[1]["decision"])
        chosen = decision.get("champion")
        if not isinstance(chosen, str):
            continue
        promote = read_store_document(store, manifest_key("promote", cycle_day, discriminator=slot))
        stored = read_store_document(store, champion_key(slot))
        problem = promote.problem or stored.problem
        if problem is not None:
            _record_fault(problem, access_faults)
            continue
        if promote.document is None or promote.document.get("status") != "ok":
            continue
        if stored.document is None:
            continue
        try:
            pointer = ChampionPointer.from_dict(stored.document)
        except ChampionUnusableError as exc:
            _record_fault(f"slot {slot}: {exc}", access_faults)
            continue
        if pointer.slot != slot:
            _record_fault(f"{champion_key(slot)} names slot {pointer.slot!r}", access_faults)
            continue
        recorded_choice = (
            pointer.as_of > cycle_day
            or (pointer.as_of == cycle_day and pointer.promotion_source == "operator_bootstrap")
            or slot_bench_key(slot) in _input_keys(promote.document)
        )
        if pointer.arm_id == chosen or recorded_choice:
            continue
        pages.append(
            Page(
                condition="failure",
                job=f"champions.{slot}",
                trading_day=found[0],
                reason=(
                    f"slot {slot!r} serves {pointer.arm_id} (pointer as of {pointer.as_of}), but "
                    f"its cycle of {cycle_day} is {decision.get('status')} on {chosen}: the trader "
                    "follows an arm the weekly run did not pick\n"
                    "    Auto-fix: none before the next weekly run.\n"
                    "    Resolution: "
                    + _served_champion_resolution(slot, cycle_day, decision, chosen)
                ),
                run_id=str(promote.document.get("run_id") or _UNPARSEABLE_RUN_ID),
            )
        )
    return pages


#: The trader's session job, and the metric that says whether it served the day. Stated here
#: because the trader depends on this package and not the reverse.
TRADER_SESSION_JOB = "trader.session"
SESSION_SERVED_METRIC = "trader_session_served"


def _session_served(manifest: Mapping[str, object]) -> tuple[bool, str] | None:
    """``(served, status_reason)`` from the session's served metric, or None without one. A
    value that is no number reads as not served.
    """
    rows = manifest.get("metrics")
    if not isinstance(rows, list):
        return None
    for row in cast("list[object]", rows):
        if not isinstance(row, dict):
            continue
        fields = cast("dict[str, object]", row)
        if fields.get("name") != SESSION_SERVED_METRIC:
            continue
        value = fields.get("value")
        served = isinstance(value, int | float) and not isinstance(value, bool) and value != 0
        return served, str(fields.get("status_reason") or "held")
    return None


def evaluate_held_session(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page for a trading day on which the trader held (`alpha-engine-config-I13057`).

    A held session is `ok` with `trader_session_served = 0`, so neither condition sees it.
    Uses the failure condition, like :func:`evaluate_min_active_arms`, with the trader's own
    reason.

    A day pages only when none of its `ok` manifests served. An `ok` manifest without the
    metric pages too, because the trader always records it. Failed and unreadable manifests
    are left to :func:`evaluate_failure`.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    component = reg.get(TRADER_SESSION_JOB)
    if component is None or component.lifecycle != "ACTIVE":
        return []
    pages: list[Page] = []
    for trading_day in days_to_evaluate(store, moment):
        listed = read_manifests_under(
            store, manifest_prefix(TRADER_SESSION_JOB, trading_day.isoformat())
        )
        if listed.listing_problem is not None:
            # Not collected: `evaluate_failure` lists the same prefix and reports it.
            if access_faults is None:
                raise StoreAccessError(listed.listing_problem)
            continue
        # Keyed by synthetic marker (None is production), so that a replay never clears a real day.
        served: set[str | None] = set()
        unserved: dict[str | None, list[tuple[str, str]]] = {}
        for _key, manifest in listed.documents:
            if manifest.get("status") != "ok":
                continue
            marker = manifest_synthetic_marker(manifest)
            reading = _session_served(manifest)
            if reading is not None and reading[0]:
                served.add(marker)
                continue
            why = (
                f"the ok manifest records no {SESSION_SERVED_METRIC} metric"
                if reading is None
                else reading[1]
            )
            run_id = str(manifest.get("run_id") or _UNPARSEABLE_RUN_ID)
            unserved.setdefault(marker, []).append((run_id, why))
        for synthetic, held in unserved.items():
            if synthetic in served:
                continue
            run_id, why = held[-1]
            pages.append(
                Page(
                    condition="failure",
                    job=TRADER_SESSION_JOB,
                    trading_day=trading_day,
                    reason=(
                        f"session not served ({SESSION_SERVED_METRIC}=0): {why}\n"
                        "    Auto-fix: none. The next scheduled session (10:45 ET, next "
                        "trading day) re-resolves the contract, but nothing re-serves "
                        "this day.\n"
                        "    Resolution: publish what the hold names (champion pointer, "
                        "feed or construction input) and confirm the next trader.session "
                        f"manifest records {SESSION_SERVED_METRIC}=1."
                    ),
                    run_id=run_id,
                    synthetic=synthetic,
                )
            )
    return pages


#: The label a missing order book pages under, and the metric that says whether it was
#: written. Not a job name: sharing `trader.session` would merge two different incidents.
ORDER_BOOK_JOB = "trader.order_book"
ORDER_BOOK_METRIC = "trader_order_book_written"
#: The first trading day whose served session owes an order book.
ORDER_BOOK_REQUIRED_FROM = dt.date(2026, 11, 4)


def _order_book_reading(manifest: Mapping[str, object]) -> tuple[bool, str]:
    """``(written, reason)`` from a served session's order-book row. Without a row it was not
    written, because every trader release records one.
    """
    rows = manifest.get("metrics")
    for row in cast("list[object]", rows) if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        fields = cast("dict[str, object]", row)
        if fields.get("name") != ORDER_BOOK_METRIC:
            continue
        if fields.get("status") == "OK":
            return True, ""
        return False, str(fields.get("status_reason") or fields.get("status") or "FAIL")
    return False, f"the served session's ok manifest records no {ORDER_BOOK_METRIC} row"


def evaluate_order_book(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page when a served session's order book was not written (`alpha-engine-config-I13334`).

    A failed write never stops the session, so the manifest is `ok` and neither condition
    sees it. Uses the failure condition, like :func:`evaluate_held_session`. Only an `ok`
    manifest that served owes a book, and a replay never clears a production day.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    component = reg.get(TRADER_SESSION_JOB)
    if component is None or component.lifecycle != "ACTIVE":
        return []
    pages: list[Page] = []
    for trading_day in days_to_evaluate(store, moment):
        if trading_day < ORDER_BOOK_REQUIRED_FROM:
            continue
        listed = read_manifests_under(
            store, manifest_prefix(TRADER_SESSION_JOB, trading_day.isoformat())
        )
        if listed.listing_problem is not None:
            # Not collected: `evaluate_failure` lists the same prefix and reports it.
            if access_faults is None:
                raise StoreAccessError(listed.listing_problem)
            continue
        written: set[str | None] = set()
        missing: dict[str | None, list[tuple[str, str]]] = {}
        for _key, manifest in listed.documents:
            if manifest.get("status") != "ok":
                continue
            served = _session_served(manifest)
            if served is None or not served[0]:
                continue
            marker = manifest_synthetic_marker(manifest)
            ok, why = _order_book_reading(manifest)
            if ok:
                written.add(marker)
                continue
            run_id = str(manifest.get("run_id") or _UNPARSEABLE_RUN_ID)
            missing.setdefault(marker, []).append((run_id, why))
        for synthetic, failures in missing.items():
            if synthetic in written:
                continue
            run_id, why = failures[-1]
            pages.append(
                Page(
                    condition="failure",
                    job=ORDER_BOOK_JOB,
                    trading_day=trading_day,
                    reason=(
                        f"order book not kept ({ORDER_BOOK_METRIC}): {why}\n"
                        "    Auto-fix: none. The orders went out; only the record of "
                        "the book that explains them is missing.\n"
                        "    Resolution: fix what the reason names (often the trader "
                        "identity's write grant on trader/order_books/) and confirm the "
                        f"next {TRADER_SESSION_JOB} manifest records {ORDER_BOOK_METRIC} "
                        "at OK."
                    ),
                    run_id=run_id,
                    synthetic=synthetic,
                )
            )
    return pages


#: The job whose manifest carries the back office's control readings.
TRADER_RECONCILE_JOB = "trader.reconcile"
#: The label a back-office break pages under. Not a job name: sharing `trader.reconcile`
#: would merge "the broker disagrees" with "the books do not tie".
BACK_OFFICE_JOB = "trader.back_office"
#: FAIL while any queue item is older than the back office's age limit.
EXCEPTION_OVERDUE_METRIC = "exception_queue_overdue"
#: The older row with the same reading: WATCH while an item is overdue. Read only when the
#: dedicated row is absent.
EXCEPTION_SCORE_METRIC = "exception_score_filed"
#: Every back-office row whose FAIL must page (`alpha-engine-config-I13129`, `-I13598`): the
#: steps report and never raise. The broker rows are not here, because a broker break fails
#: the reconcile run itself.
BACK_OFFICE_FAIL_METRICS: tuple[str, ...] = (
    EXCEPTION_OVERDUE_METRIC,
    EXCEPTION_SCORE_METRIC,
    "exception_records_filed",
    "exception_proposals_filed",
    "exception_rule_clears_filed",
    "ledger_book_of_record",
    "benchmark_closes_capture",
    "performance_statement",
    "month_end_close",
    "month_rebuild",
    "books_worm_retention",
)
#: How far back to look for the latest reading, and the longest gap without a reading that a
#: failing streak may span.
OVERDUE_LOOKBACK_TRADING_DAYS = 20


def _overdue_reading(manifest: Mapping[str, object]) -> tuple[bool, str] | None:
    """``(failing, reason)`` from a reconcile manifest, or None when it records
    none of the back-office rows (nothing filed them, or an older trader)."""
    rows = manifest.get("metrics")
    if not isinstance(rows, list):
        return None
    by_name: dict[str, dict[str, object]] = {}
    for row in cast("list[object]", rows):
        if isinstance(row, dict):
            fields = cast("dict[str, object]", row)
            by_name.setdefault(str(fields.get("name")), fields)
    read = False
    failing: list[str] = []
    for name in BACK_OFFICE_FAIL_METRICS:
        row = by_name.get(name)
        if row is not None:
            read = True
            if row.get("status") == "FAIL":
                failing.append(f"{name}: {row.get('status_reason') or 'FAIL'}")
    score = by_name.get(EXCEPTION_SCORE_METRIC)
    if EXCEPTION_OVERDUE_METRIC not in by_name and score is not None:
        if score.get("status") in ("OK", "WATCH"):
            read = True
        if score.get("status") == "WATCH":
            failing.append(f"{EXCEPTION_SCORE_METRIC}: {score.get('status_reason') or 'WATCH'}")
    if not read:
        return None
    return bool(failing), " | ".join(failing)


def _complete_overdue_reason(store: Store, manifest: Mapping[str, object], reason: str) -> str:
    """Add the names the producer's headline left out past its fifth item.

    They come from the dated score, which must match this reading's day, time, count and
    visible items. When it does not, the incident says that the list is incomplete and why.
    """
    raw_rows = manifest.get("metrics")
    if not isinstance(raw_rows, list):
        return reason
    rows = [
        cast("dict[str, object]", r) for r in cast("list[object]", raw_rows) if isinstance(r, dict)
    ]
    row = next((r for r in rows if r.get("name") == EXCEPTION_OVERDUE_METRIC), None)
    if row is None:
        row = next(
            (
                r
                for r in rows
                if r.get("name") == EXCEPTION_SCORE_METRIC and r.get("status") == "WATCH"
            ),
            None,
        )
    if row is None:
        return reason
    detail = str(row.get("status_reason") or "")
    count_match = _OVERDUE_COUNT.search(detail)
    visible = set(_OVERDUE_ITEM.findall(detail))
    if count_match is None or int(count_match.group(1)) <= len(visible):
        return reason
    count = int(count_match.group(1))

    def unavailable(problem: str) -> str:
        return f"{reason}\n    Queue evidence unavailable: {problem}"

    key = f"trader/exception_scores/{manifest.get('trading_day')}.json"
    if row.get("source_path") != key:
        return unavailable("source_path does not name this session's dated score")
    read = read_store_document(store, key)
    if read.document is None:
        # The failure stands without this evidence; the incident records why it is missing.
        return unavailable(read.problem or f"{key} is absent")
    doc = cast("dict[str, object]", read.document)
    if (
        doc.get("schema_version") != "exception_score.v1"
        or doc.get("trading_day") != manifest.get("trading_day")
        or not isinstance(row.get("last_updated_utc"), str)
        or doc.get("generated_at") != row.get("last_updated_utc")
    ):
        return unavailable(f"{key} does not match the manifest reading")
    queue = doc.get("queue")
    totals = doc.get("totals")
    if not isinstance(queue, list) or not isinstance(totals, dict):
        return unavailable(f"{key} has no valid queue and totals")
    named: list[str] = []
    identities: set[tuple[str, str]] = set()
    for raw in cast("list[object]", queue):
        if not isinstance(raw, dict):
            return unavailable(f"{key} has a malformed queue item")
        item = cast("dict[str, object]", raw)
        if item.get("overdue") is False:
            continue
        pid, day, age = (
            item.get("proposal_id"),
            item.get("trading_day"),
            item.get("age_trading_days"),
        )
        if (
            item.get("overdue") is not True
            or not isinstance(pid, str)
            or re.fullmatch(r"[^\s;:,()]+", pid) is None
            or not isinstance(day, str)
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) is None
            or type(age) is not int
            or age < 0
        ):
            return unavailable(f"{key} has a malformed overdue identity")
        try:
            dt.date.fromisoformat(day)
        except ValueError:
            return unavailable(f"{key} has an invalid overdue trading day")
        identity = (pid, day)
        if identity in identities:
            return unavailable(f"{key} repeats an overdue identity")
        identities.add(identity)
        named.append(f"{pid} ({day}, {age} trading days)")
    if (
        len(named) != count
        or cast("dict[str, object]", totals).get("overdue") != count
        or not visible <= identities
    ):
        return unavailable(f"{key} disagrees with the manifest's overdue members")
    return f"{reason}; full overdue queue: {'; '.join(named)}"


def _latest_overdue_reading(
    store: Store,
    trading_day: dt.date,
    access_faults: list[str] | None,
    *,
    with_members: bool = False,
) -> tuple[bool, str, str, str | None] | None:
    """The day's latest reading as ``(overdue, reason, run_id, synthetic)``, or None. A failed
    reconcile counts too: it still filed the queue it read.
    """
    listed = read_manifests_under(
        store, manifest_prefix(TRADER_RECONCILE_JOB, trading_day.isoformat())
    )
    if listed.listing_problem is not None:
        if access_faults is None:
            raise StoreAccessError(listed.listing_problem)
        if listed.listing_problem not in access_faults:
            access_faults.append(listed.listing_problem)
        return None
    best: tuple[bool, str, str, str | None] | None = None
    best_manifest: Mapping[str, object] | None = None
    for _key, manifest in listed.documents:
        reading = _overdue_reading(manifest)
        if reading is None:
            continue
        run_id = str(manifest.get("run_id") or _UNPARSEABLE_RUN_ID)
        if best is None or run_id > best[2]:
            best = (reading[0], reading[1], run_id, manifest_synthetic_marker(manifest))
            best_manifest = manifest
    if best is not None and best[0] and with_members and best_manifest is not None:
        return best[0], _complete_overdue_reason(store, best_manifest, best[1]), best[2], best[3]
    return best


def evaluate_back_office_breaks(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page a back-office break: an overdue queue item, or a failed ledger or month-rebuild check
    (`alpha-engine-config-I13129`).

    `trader.reconcile` reports these as metric rows and does not fail on them;
    :data:`BACK_OFFICE_FAIL_METRICS` lists the ones that page. Uses the failure condition,
    like :func:`evaluate_held_session`.

    One incident per failing streak: only the latest reading counts, and the page's trading
    day is the first day of the streak. A day without a reading is skipped.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    component = reg.get(TRADER_RECONCILE_JOB)
    if component is None or component.lifecycle != "ACTIVE":
        return []
    day = resolve_trading_day(moment)
    faults_before = len(access_faults) if access_faults is not None else 0

    def unlistable() -> bool:
        # One fault ends the walk; what lies beyond an unread day is unknown.
        return access_faults is not None and len(access_faults) > faults_before

    latest: tuple[bool, str, str, str | None] | None = None
    latest_day = day
    for _ in range(OVERDUE_LOOKBACK_TRADING_DAYS):
        latest = _latest_overdue_reading(store, day, access_faults, with_members=True)
        if unlistable():
            return []
        if latest is not None:
            latest_day = day
            break
        day = previous_trading_day(day)
    if latest is None or not latest[0]:
        return []
    _, reason, run_id, synthetic = latest
    anchor = latest_day
    probe = previous_trading_day(anchor)
    # The bound is on a gap without readings, never on the length of the streak: otherwise a
    # long streak would get a new first day, and a new incident, on every sweep.
    gap = 0
    while gap < OVERDUE_LOOKBACK_TRADING_DAYS:
        prior = _latest_overdue_reading(store, probe, access_faults)
        if unlistable():
            break
        if prior is None:
            gap += 1
        else:
            if not prior[0]:
                break
            anchor = probe
            gap = 0
        probe = previous_trading_day(probe)
    return [
        Page(
            condition="failure",
            job=BACK_OFFICE_JOB,
            trading_day=anchor,
            reason=(
                f"back-office break: {reason} (latest reading {latest_day.isoformat()})\n"
                "    Auto-fix: none. Nothing clears a break but a decision or a fix.\n"
                "    Resolution: an overdue item needs agree or correct on the back-office "
                "review page (a deferral keeps it queued); a ledger or rebuild failure "
                "needs its cause found in that day's trader/ledger/ documents. Confirm "
                f"the next {TRADER_RECONCILE_JOB} manifest has no back-office row at FAIL."
            ),
            run_id=run_id,
            synthetic=synthetic,
        )
    ]


#: The label an absent shadow book pages under. The producer is not a runner job and writes
#: no manifest (`alpha-engine-config-I12353`).
SHADOW_BOOKS_JOB = "trader.shadow_books"

#: When `trader/shadow_books/{d}.json` must exist: 2.5 hours after the open of the second
#: session after ``d`` (:func:`shadow_books_due_at`). The producer runs at 11:00 New York
#: time on that session, with a 30-minute start timeout.
SHADOW_BOOKS_DEADLINE = Deadline(anchor="next_open_plus", cadence="daily", offset_hours=2.5)


def shadow_books_due_at(trading_day: dt.date) -> dt.datetime:
    """The UTC instant by which ``trading_day``'s shadow book must be filed."""
    assert_trading_day(trading_day, context="shadow books deadline")
    return SHADOW_BOOKS_DEADLINE.due_at(next_trading_day(trading_day))


def evaluate_shadow_books_absence(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    access_faults: list[str] | None = None,
) -> list[Page]:
    """Page absence for a missing shadow book (`alpha-engine-config-I12353`).

    The producer writes no manifest, so :func:`evaluate_absence` cannot see it. Checked for
    every day of :func:`days_to_evaluate` whose deadline has passed, but not before the first
    book ever filed, and only while `trader.session` is active. A listing that raises is an
    access fault.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    component = reg.get(TRADER_SESSION_JOB)
    if component is None or component.lifecycle != "ACTIVE":
        return []
    due_days = [d for d in days_to_evaluate(store, moment) if moment >= shadow_books_due_at(d)]
    if not due_days:
        return []
    read = _list_manifest_keys(store, TRADER_SHADOW_BOOKS_PREFIX)
    if read.problem is not None:
        if access_faults is None:
            raise StoreAccessError(read.problem)
        access_faults.append(read.problem)
        return []
    filed: set[dt.date] = set()
    for key in read.keys or ():
        stem = key.removeprefix(TRADER_SHADOW_BOOKS_PREFIX)
        if stem == key or not stem.endswith(".json"):
            continue
        try:
            filed.add(dt.date.fromisoformat(stem[: -len(".json")]))
        except ValueError:
            continue
    if not filed:
        return []
    first_filed = min(filed)
    pages: list[Page] = []
    for trading_day in due_days:
        if trading_day < first_filed or trading_day in filed:
            continue
        due = shadow_books_due_at(trading_day)
        written_on = next_trading_day(next_trading_day(trading_day))
        pages.append(
            Page(
                condition="absence",
                job=SHADOW_BOOKS_JOB,
                trading_day=trading_day,
                reason=(
                    f"no {shadow_books_key(trading_day.isoformat())}; the trader files it at "
                    f"11:00 ET on {written_on.isoformat()} (the second session after "
                    f"{trading_day.isoformat()}), due "
                    f"{SHADOW_BOOKS_DEADLINE.describe(next_trading_day(trading_day))} "
                    f"({due.strftime('%Y-%m-%dT%H:%M:%SZ')}), now "
                    f"{moment.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
                    "    Auto-fix: none. The next morning's run binds to the next closed "
                    "session only, and it reads an absent previous document as a first "
                    "session, so every arm's book RE-INCEPTS there instead of advancing.\n"
                    "    Resolution: read the box journal for "
                    "alpha-engine-trader-shadow-books.service on "
                    f"{written_on.isoformat()}, fix the cause before the next 11:00 ET run, "
                    "and record the break against shadow_books_cover_every_active_arm."
                ),
            )
        )
    return pages


# ── The bus, the transport, and the ceiling ───────────────────────────────


def bus_key(group: PageGroup) -> str:
    """`alerts/{trading_day}/{incident_id}.json` (§9.3): one row per incident, not one per
    observation. It lives here because it depends on :func:`incident_id`.
    """
    return f"alerts/{group.trading_day.isoformat()}/{incident_id(group)}.json"


def bus_row(
    group: PageGroup,
    *,
    alert_id: str | None,
    sent: bool,
    destination: str,
    first_observed_utc: str,
    last_observed_utc: str,
    observations: int = 1,
) -> dict[str, Any]:
    """The machine-readable row. §7.3: a human-only alert is invisible.

    ``sent`` records what happened on the transport, not what was intended. ``observations``
    is how many sweeps have seen this incident open.
    """
    return {
        "schema_version": ALERT_BUS_SCHEMA_VERSION,
        "alert_id": alert_id,
        "alert_id_is_run_id": _alert_id_joins_to_a_manifest(group, alert_id),
        "condition": group.condition,
        "cause_key": group.cause_key,
        # The machine-readable half of the banner.
        "synthetic": group.synthetic,
        "trading_day": group.trading_day.isoformat(),
        "dedup_key": incident_key(group),
        "incident_key": incident_key(group),
        # `members` and `rendered` record the page that went out and are never rewritten;
        # `members_now` is the latest observation.
        "members": _members(group),
        "members_now": _members(group),
        "sent": sent,
        "destination": destination,
        "first_observed_utc": first_observed_utc,
        "last_observed_utc": last_observed_utc,
        "observations": observations,
        "rendered": group.render(),
    }


def _members(group: PageGroup) -> list[dict[str, Any]]:
    return [
        {"job": m.job, "run_id": m.run_id, "reason": m.reason, "synthetic": m.synthetic}
        for m in sorted(group.members, key=lambda x: x.job)
    ]


def _alert_id_joins_to_a_manifest(group: PageGroup, alert_id: str | None) -> bool:
    """Does ``alert_id`` join to a run manifest's `run_id`?

    An absence has no run, the all-zeros sentinel is no run id, and the id must be one that a
    member carries.
    """
    if alert_id is None or group.condition != "failure":
        return False
    if alert_id == _UNPARSEABLE_RUN_ID:
        return False
    return any(member.run_id == alert_id for member in group.members)


#: v2 is one row per incident, with `incident_key` and the observation fields.
ALERT_BUS_SCHEMA_VERSION = "alert_bus.v2"

#: §11 risk 2, §2 row 6. Exceeding it is a defect in this module, never a reason to add a
#: suppression.
PAGES_PER_MONTH_CEILING = 2

#: The ceiling's window in trading days: four trading weeks.
CEILING_WINDOW_TRADING_DAYS = 20

#: The environment variables carrying the two topic names; the `*_ARN_VAR` pair below carries
#: their ARNs. The muted topic takes the old system's alerts (§11 risk 5). Muted at the
#: destination, because a producer that stops emitting looks like one that died.
MUTED_TOPIC_VAR = "CRUCIBLE_MUTED_TOPIC"
PAGES_TOPIC_VAR = "CRUCIBLE_PAGES_TOPIC"


#: What both topic resolvers below refuse to do. A constant and not a wrapper function,
#: because `tests/test_workflow_required_env.py` reads the variable names at the call sites.
_REFUSING_TO_GUESS_A_TOPIC = (
    "guess a topic name rather than publishing a page to a topic nobody is watching"
)


def muted_topic() -> str:
    """The muted topic's name, read from the environment.

    Raises when empty: a page sent to the wrong topic is as silent as one never sent.
    """
    return require_env(MUTED_TOPIC_VAR, refusing_to=_REFUSING_TO_GUESS_A_TOPIC)


#: The topic v2 pages go to, created by the `crucible-v2` stack.
def pages_topic() -> str:
    """The v2 pages topic's NAME, read from the environment. See
    :func:`muted_topic` for why it is not a literal and why it raises."""
    return require_env(PAGES_TOPIC_VAR, refusing_to=_REFUSING_TO_GUESS_A_TOPIC)


#: The topic ARNs, read from the environment and never composed here (principle 8).
PAGES_TOPIC_ARN_VAR = "CRUCIBLE_PAGES_TOPIC_ARN"
MUTED_TOPIC_ARN_VAR = "CRUCIBLE_MUTED_TOPIC_ARN"


class TopicUnresolvedError(RuntimeError):
    """The SNS half of a page has no topic it is allowed to publish to.

    Raised instead of using `krepis.alerts`' default topic, on which this role has no grant:
    Telegram would succeed and nobody would notice that SNS did not.
    """


def topic_arn(*, legacy: bool = False) -> str | None:
    """The SNS topic ARN this process publishes to. The one place it is resolved.

    Returns ``None`` when unset, which :func:`_krepis_publish` refuses at a real send, so that
    tests with their own transport need no AWS configuration. A set value that is not an ARN
    raises at once.
    """
    variable = MUTED_TOPIC_ARN_VAR if legacy else PAGES_TOPIC_ARN_VAR
    expected_name = muted_topic() if legacy else pages_topic()
    raw = os.environ.get(variable, "").strip()
    if not raw:
        return None
    if not raw.startswith("arn:aws:sns:"):
        raise TopicUnresolvedError(
            f"{variable}={raw!r} is not an SNS topic ARN. `krepis.alerts` returns an "
            "explicit topic value verbatim, so a bare topic NAME reaches SNS as one and "
            "is refused with InvalidParameter."
        )
    if raw.rsplit(":", 1)[-1] != expected_name:
        raise TopicUnresolvedError(
            f"{variable}={raw!r} names topic {raw.rsplit(':', 1)[-1]!r}, not "
            f"{expected_name!r}. The v2 RuntimeRole is granted sns:Publish on "
            f"{pages_topic()} and {muted_topic()} only; publishing anywhere else is an "
            "AccessDenied that Telegram's success would hide."
        )
    return raw


def send(
    group: PageGroup,
    *,
    alert_id: str | None,
    legacy: bool = False,
    transport: Callable[..., Any] | None = None,
    dedup_key: str | None = None,
) -> tuple[bool, str]:
    """Deliver one page group through `krepis.alerts`. Returns ``(sent, destination)``.

    A delivery failure raises. ``legacy=True`` sends to the muted topic. ``transport`` is for
    tests. ``alert_id`` is the row's correlation id and not the dedup identity, because it
    changes with every observation.
    """
    publish = transport if transport is not None else _krepis_publish
    result = publish(
        group.render(),
        severity=group.severity,
        # Subscribers filter on `source`, so it must say synthetic too.
        source=(
            f"crucible-v2/synthetic/{group.condition}"
            if group.synthetic
            else f"crucible-v2/{group.condition}"
        ),
        dedup_key=dedup_key or incident_key(group),
        dedup_window_min=None,
        sns_topic_arn=topic_arn(legacy=legacy),
        raise_on_total_failure=True,
    )
    return _transport_outcome(result, legacy=legacy)


#: What `_transport_outcome` records when the transport named no destination: withheld by
#: dedup or mute, sent to the muted topic, or sent to the pages topic without Telegram.
DESTINATION_SUPPRESSED = "suppressed"
DESTINATION_MUTED = "muted"
DESTINATION_SNS_ONLY = "sns_only"

#: Destinations that no person on the real channel hears. `sns_only` is not one of them: the
#: pages topic is a real channel.
NON_OPERATOR_DESTINATIONS: frozenset[str] = frozenset({DESTINATION_SUPPRESSED, DESTINATION_MUTED})


def _transport_outcome(result: Any, *, legacy: bool) -> tuple[bool, str]:
    """What the transport actually did, never what was asked of it.

    krepis' `any_ok` is also True for a dedup-suppressed and for a muted publish, so both are
    subtracted here.

    ``dedup_skipped`` and ``muted`` default to False. FAILURE MODE SWALLOWED: a test double
    that suppresses a send without setting either is recorded as delivered. RECORDING SURFACE:
    the bus row's `sent` field, and `tests/test_alerts_grouping.py`, which drives the real
    flags.
    """
    if not hasattr(result, "any_ok"):
        raise TypeError(
            f"{type(result).__name__} carries no `any_ok`; a transport result that "
            "cannot say whether the page was delivered cannot be recorded as delivered. "
            "`krepis.alerts.PublishResult` is the contract."
        )
    suppressed = bool(getattr(result, "dedup_skipped", False)) or bool(
        getattr(result, "muted", False)
    )
    sent = bool(result.any_ok) and not suppressed
    # krepis' own name first; it is None when Telegram was not reached.
    destination = (
        getattr(result, "telegram_destination", None)
        or getattr(result, "destination", None)
        or (
            DESTINATION_SUPPRESSED
            if suppressed
            else DESTINATION_MUTED
            if legacy
            else DESTINATION_SNS_ONLY
        )
    )
    return sent, str(destination)


def _krepis_publish(*args: Any, **kwargs: Any) -> Any:
    """The real transport, imported at call time to keep an SNS client off the import path.

    Refuses a publish without a topic; see :class:`TopicUnresolvedError`.
    """
    if kwargs.get("sns_topic_arn") is None:
        raise TopicUnresolvedError(
            f"{PAGES_TOPIC_ARN_VAR} (or {MUTED_TOPIC_ARN_VAR} for the legacy path) is "
            f"unset, so this page has no topic. Set it to the `crucible-v2` stack's "
            f"PagesTopicArn output. Falling through would publish to "
            f"the v1 fleet topic, where this role has no grant."
        )
    from krepis.alerts import publish  # noqa: PLC0415

    return publish(*args, **kwargs)


def emit(
    store: Store,
    groups: Sequence[PageGroup],
    *,
    sweep_run_id: str | None,
    legacy: bool = False,
    transport: Callable[..., Any] | None = None,
    now: dt.datetime | None = None,
) -> list[str]:
    """Send each incident once and write its bus row. Returns the bus keys.

    The row is written after the send and records its real outcome.

    An incident whose row already exists is not sent again: its `observations` and
    `last_observed_utc` advance instead (§2 row 6). The one exception is a back-office
    incident that gains a member (:func:`_back_office_gain`), which sends an update and writes
    no second row. Decided from this store and not from the transport's own dedup marker,
    which these artifacts do not show.

    ``sweep_run_id`` may be None for an observer without a run of its own.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    stamp = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    keys: list[str] = []
    for gp in groups:
        key = bus_key(gp)
        if store.exists(key):
            update_key = _back_office_gain(store, key, gp)
            if update_key is not None:
                route_legacy = legacy or (
                    bool(gp.synthetic) and synthetic_routing_active(on=moment)
                )
                send(
                    gp,
                    alert_id=_alert_id_for(gp, sweep_run_id),
                    legacy=route_legacy,
                    transport=transport,
                    dedup_key=update_key,
                )
            _record_reobservation(store, key, gp, stamp)
            keys.append(key)
            continue
        alert_id = _alert_id_for(gp, sweep_run_id)
        # A deliberate exercise goes to the muted topic and wakes nobody
        # (`alpha-engine-config-I10366`). Only the delivery changes: the bus row is written as for a
        # real page. In force from a date; see `crucible.synthetic.SYNTHETIC_ROUTING_ACTIVE_FROM`.
        route_legacy = legacy or (bool(gp.synthetic) and synthetic_routing_active(on=moment))
        sent, destination = send(gp, alert_id=alert_id, legacy=route_legacy, transport=transport)
        row = bus_row(
            gp,
            alert_id=alert_id,
            sent=sent,
            destination=destination,
            first_observed_utc=stamp,
            last_observed_utc=stamp,
        )
        store.put_bytes(key, _dump_row(row))
        keys.append(key)
    return keys


def _alert_id_for(group: PageGroup, sweep_run_id: str | None) -> str | None:
    """The correlation id the row carries: the failed run's id, or else the sweep's. Never the
    all-zeros sentinel, which joins to nothing.
    """
    first = group.members[0]
    if group.condition == "failure" and first.run_id and first.run_id != _UNPARSEABLE_RUN_ID:
        return first.run_id
    return sweep_run_id


def _record_reobservation(store: Store, key: str, group: PageGroup, stamp: str) -> None:
    """Advance an open incident's row instead of paging for it again.

    `sent`, `destination`, `alert_id` and `members` describe the first delivery and stay.
    For a back-office incident, `rendered` becomes the current observation, captioned as such,
    and `rendered_initial` keeps the original text.

    The write is conditional. A lost race raises
    :class:`crucible.store.PointerConflictError` and is not retried.
    """
    expected = store.etag(key)
    # The strict reader: this row is about to be replaced.
    row = load_store_document(store, key)
    row["observations"] = int(row["observations"]) + 1
    row["last_observed_utc"] = stamp
    _remember_back_office_members(row, group)
    row["members_now"] = _members(group)
    if (
        "rendered_initial" in row
        or any(member.job == BACK_OFFICE_JOB for member in group.members)
        or any(member["job"] == BACK_OFFICE_JOB for member in row["members"])
    ):
        # The console shows `rendered`, so the current observation must be there.
        row.setdefault("rendered_initial", row["rendered"])
        row["rendered"] = "Current observation (not a delivery receipt):\n" + group.render()
    store.compare_and_swap(key, expected, _dump_row(row))


#: One overdue queue item as the producer names it:
#: ``<proposal_id> (<trading_day>, <age> trading days)``. The age is not part of its
#: identity, because it grows every day.
_OVERDUE_ITEM = re.compile(r"([^\s;:,()]+) \((\d{4}-\d{2}-\d{2}), \d+ trading days\)")
#: The overdue count, in the wording of the dedicated row or of the older one.
_OVERDUE_COUNT = re.compile(r"(\d+) (?:back-office queue items|overdue)\b")


def _back_office_facts(members: Iterable[tuple[str, str]]) -> tuple[frozenset[str], int]:
    """What a standing back-office incident is about, from its members' ``(job, reason)``: the
    failing steps, the named overdue items and the overdue count. Ages and dates are left out,
    so an unchanged queue gives the same facts every day.
    """
    facts: set[str] = set()
    count = 0
    for job, reason in members:
        if job != BACK_OFFICE_JOB:
            continue
        headline = reason.split("\n", 1)[0].removeprefix("back-office break: ")
        for segment in headline.split(" | "):
            step, _, detail = segment.partition(": ")
            facts.add(f"step:{step}")
            facts.update(f"item:{item}@{day}" for item, day in _OVERDUE_ITEM.findall(detail))
            if step in (EXCEPTION_OVERDUE_METRIC, EXCEPTION_SCORE_METRIC):
                found = _OVERDUE_COUNT.search(detail)
                if found is not None:
                    count = max(count, int(found.group(1)))
    return frozenset(facts), count


def _back_office_snapshot(
    members: list[dict[str, object]],
) -> tuple[frozenset[str], int, bool]:
    facts, count = _back_office_facts((str(m["job"]), str(m["reason"])) for m in members)
    incomplete = any(
        m["job"] == BACK_OFFICE_JOB and "Queue evidence unavailable:" in str(m["reason"])
        for m in members
    )
    return facts, count, incomplete


def _remember_back_office_members(row: dict[str, object], group: PageGroup) -> None:
    """Keep the last complete membership apart from the current observation.

    Only a memory for dedup, never a claim that these items are still overdue. Without it, a
    reading that comes back complete after a failed one would look like a gain.
    """
    prior = cast("list[dict[str, object]]", row["members_now"])
    current = cast("list[dict[str, object]]", _members(group))
    for members in (prior, current):
        facts, count, incomplete = _back_office_snapshot(members)
        if facts and not incomplete:
            row["back_office_last_complete"] = {"facts": sorted(facts), "count": count}


def _previous_back_office_facts(row: Mapping[str, object]) -> tuple[frozenset[str], int]:
    previous = cast("list[dict[str, object]]", row["members_now"])
    facts, count, incomplete = _back_office_snapshot(previous)
    if not incomplete:
        return facts, count
    saved = row.get("back_office_last_complete")
    if saved is None:
        # Rows from before this memory existed: use what the original delivery named.
        old, old_count, _ = _back_office_snapshot(cast("list[dict[str, object]]", row["members"]))
    else:
        if not isinstance(saved, dict):
            raise ValueError("back_office_last_complete is not an object")
        record = cast("dict[str, object]", saved)
        raw_facts, old_count = record.get("facts"), record.get("count")
        if (
            not isinstance(raw_facts, list)
            or not all(isinstance(f, str) for f in cast("list[object]", raw_facts))
            or type(old_count) is not int
            or old_count < 0
        ):
            raise ValueError("back_office_last_complete has invalid facts or count")
        old = frozenset(cast("list[str]", raw_facts))
    # Steps come from the latest observation; only items and their count need the last complete
    # reading.
    return facts | frozenset(f for f in old if f.startswith("item:")), max(count, old_count)


def _back_office_gain(store: Store, key: str, group: PageGroup) -> str | None:
    """The update key when a standing back-office incident gained a member, else None
    (`alpha-engine-config-I13598`).

    A gain is a newly failing step, a newly named item or a larger count. It updates the
    incident and never opens a second one. The transport dedups on the facts, so the same
    facts are not sent twice.
    """
    now_facts, now_count = _back_office_facts((m.job, m.reason) for m in group.members)
    if not now_facts:
        return None
    row = load_store_document(store, key)
    was_facts, was_count = _previous_back_office_facts(row)
    if now_facts <= was_facts and now_count <= was_count:
        return None
    fingerprint = hashlib.sha256(
        json.dumps([sorted(now_facts), now_count]).encode("utf-8")
    ).hexdigest()[:16]
    return f"{incident_key(group)}:update:{fingerprint}"


def _dump_row(row: dict[str, Any]) -> bytes:
    return json.dumps(row, indent=2, sort_keys=True).encode("utf-8")


def pages_in_window(
    store: Store,
    *,
    now: dt.datetime | None = None,
    window_trading_days: int = CEILING_WINDOW_TRADING_DAYS,
    exclude_synthetic: bool | None = None,
) -> int:
    """How many incidents were paged over the trailing window, counted from the bus.

    Groups and not members (§9.3), and incidents and not observations. The counting is
    :func:`pages_in_range`; this only picks the days. ``exclude_synthetic`` defaults to
    :func:`crucible.synthetic.synthetic_routing_active` at ``now``.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    end = resolve_trading_day(moment)
    start = end
    # The window includes `end`, so the walk back takes one step fewer.
    for _ in range(window_trading_days - 1):
        start = previous_trading_day(start)
    if exclude_synthetic is None:
        exclude_synthetic = synthetic_routing_active(on=moment)
    return len(pages_in_range(store, start=start, end=end, exclude_synthetic=exclude_synthetic))


def pages_in_range(
    store: Store,
    *,
    start: dt.date,
    end: dt.date,
    exclude_synthetic: bool | None = None,
) -> list[str]:
    """Every bus row keyed on a day in ``start..end``, both ends included.

    The one implementation, shared with `crucible.gate`, so that the gate and the metric
    cannot give different counts.

    ``exclude_synthetic`` drops the rows a deliberate exercise wrote, by the row's own
    `synthetic` field (`alpha-engine-config-I10366`). It defaults to
    :func:`crucible.synthetic.synthetic_routing_active` for today. A row that cannot be read,
    or lacks the field, is counted: treat it as real.
    """
    if exclude_synthetic is None:
        exclude_synthetic = synthetic_routing_active()
    keys: list[str] = []
    for key in store.list_keys(ALERTS_ROOT):
        parsed = parse_bus_key(key)
        if parsed is None:
            continue
        try:
            day = dt.date.fromisoformat(parsed[0])
        except ValueError:
            continue
        if not (start <= day <= end):
            continue
        if exclude_synthetic and _row_is_synthetic(store, key):
            continue
        keys.append(key)
    return sorted(keys)


def _row_is_synthetic(store: Store, key: str) -> bool:
    """Did a deliberate exercise write this bus row? Anything not clearly synthetic is real."""
    read = read_listed_document(store, key)
    document = read.document
    if not isinstance(document, dict):
        return False
    return bool(document.get("synthetic"))


def ceiling_metric(count: int, *, now: dt.datetime) -> dict[str, Any]:
    """Pages per window as a MetricRecord with its ceiling as the baseline; BREACH above it."""
    breach = count > PAGES_PER_MONTH_CEILING
    return {
        "name": "pages_per_20_trading_days",
        "module": "crucible.alerts",
        "metric_type": "operational",
        "value": float(count),
        "unit": "pages",
        "n_floor": 0,
        "status": "BREACH" if breach else "OK",
        "status_reason": (
            f"{count} incident(s) paged in the trailing {CEILING_WINDOW_TRADING_DAYS} "
            f"trading days against a ceiling of {PAGES_PER_MONTH_CEILING}. "
            + (
                "Exceeding the ceiling is a defect in crucible.alerts, never a reason to "
                "add a suppression."
                if breach
                else "Within the declared ceiling."
            )
        ),
        "source_path": "alerts/{trading_day}/{alert_id}.json",
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_trading_days": CEILING_WINDOW_TRADING_DAYS,
    }


#: The heartbeat's reading of who would receive a page (`alpha-engine-config-I10024`).
SUBSCRIBERS_METRIC = "pages_topic_confirmed_subscribers"

#: What SNS returns as `SubscriptionArn` for a subscription nobody has confirmed.
PENDING_CONFIRMATION = "PendingConfirmation"

#: Protocols read by a machine. Every other one (email, sms, https) is read by a person.
_MACHINE_PROTOCOLS = frozenset({"lambda", "sqs", "firehose", "application"})


@dataclass(frozen=True)
class SubscriberReading:
    """Who is subscribed to the pages topic, by protocol, as SNS reports it. No addresses are
    kept.
    """

    topic: str
    confirmed_human_legs: tuple[str, ...]
    pending_legs: tuple[str, ...]
    lambda_legs: int

    @property
    def met(self) -> bool:
        """At least one confirmed human subscription and the machine one. Either alone would not
        show that the other had died.
        """
        return bool(self.confirmed_human_legs) and self.lambda_legs >= 1

    def metric(self, *, now: dt.datetime) -> dict[str, Any]:
        if self.met:
            reason = (
                f"{len(self.confirmed_human_legs)} confirmed human leg(s) "
                f"({', '.join(self.confirmed_human_legs)}) and {self.lambda_legs} lambda "
                f"leg(s) on {pages_topic()}."
            )
        else:
            missing = []
            if not self.confirmed_human_legs:
                missing.append(
                    "no CONFIRMED human leg"
                    + (
                        f" ({', '.join(self.pending_legs)} still {PENDING_CONFIRMATION})"
                        if self.pending_legs
                        else " (none subscribed)"
                    )
                )
            if self.lambda_legs < 1:
                missing.append("no lambda leg (the Telegram backstop forwarder is not subscribed)")
            reason = (
                f"{pages_topic()}: " + "; ".join(missing) + ". A page published here reaches "
                "nobody who can act on it. Subscribe and confirm the leg; never soften this row."
            )
        return _subscribers_metric(
            value=float(len(self.confirmed_human_legs)),
            status="OK" if self.met else "FAIL",
            reason=reason,
            now=now,
        )


def _subscribers_metric(
    *, value: float, status: str, reason: str, now: dt.datetime
) -> dict[str, Any]:
    return {
        "name": SUBSCRIBERS_METRIC,
        "module": "crucible.alerts",
        "metric_type": "operational",
        "value": value,
        "unit": "confirmed_human_legs",
        "n_floor": 0,
        "status": status,
        "status_reason": reason,
        "source_path": f"sns:ListSubscriptionsByTopic on ${PAGES_TOPIC_ARN_VAR}",
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _subscribers_unmeasurable(reason: str, *, now: dt.datetime) -> dict[str, Any]:
    """The row when the list could not be read. `unmeasurable`, never `OK`
    and never a zero: no data about subscribers is not "no subscribers"."""
    return _subscribers_metric(value=0.0, status="unmeasurable", reason=reason, now=now)


def _default_sns() -> Any:
    """An SNS client, constructed lazily — same reason as `crucible.cost.default_client`."""
    import boto3  # noqa: PLC0415 - lazy on purpose

    return boto3.client("sns")


def pages_topic_subscribers(topic: str, *, sns: Any) -> SubscriberReading:
    """Read every subscription on ``topic`` and sort it by kind.

    Raises whatever the client raises. The caller records that as an access fault; it is never
    read as "no subscribers".
    """
    confirmed: list[str] = []
    pending: list[str] = []
    lambdas = 0
    token: str | None = None
    while True:
        request: dict[str, Any] = {"TopicArn": topic}
        if token:
            request["NextToken"] = token
        response = sns.list_subscriptions_by_topic(**request)
        for sub in response.get("Subscriptions", []):
            protocol = str(sub.get("Protocol", "")).lower()
            arn = str(sub.get("SubscriptionArn", ""))
            if protocol in _MACHINE_PROTOCOLS:
                if arn.startswith("arn:aws:sns:"):
                    lambdas += 1
                continue
            if arn == PENDING_CONFIRMATION or not arn.startswith("arn:aws:sns:"):
                pending.append(protocol)
            else:
                confirmed.append(protocol)
        token = response.get("NextToken")
        if not token:
            break
    return SubscriberReading(
        topic=topic,
        confirmed_human_legs=tuple(sorted(confirmed)),
        pending_legs=tuple(sorted(pending)),
        lambda_legs=lambdas,
    )


def heartbeat(
    store: Store,
    *,
    now: dt.datetime | None = None,
    transport: Callable[..., Any] | None = None,
    run_id: str | None = None,
    dry_run: bool = False,
    sns: Any | None = None,
    s3: Any | None = None,
) -> dict[str, Any]:
    """Emit proof that the alerting path itself ran, and return its summary.

    It tells "nothing was wrong this week" from "the thing that notices was dead". It uses the
    same transport as a page, because another channel would prove only itself. The `info` form
    goes to the console and SNS, the `error` form also to the operator chat
    (`alpha-engine-config-I10593`).

    It also evaluates absence for the rows that declare it as their watcher in
    `components.yaml`, which is the sweep: a sweep that never ran cannot report itself.

    ``run_id`` goes onto any bus row it writes. ``dry_run=True`` computes the same summary and
    sends nothing and writes nothing.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    trading_day = resolve_trading_day(moment)
    access_faults: list[str] = []
    watched = evaluate_absence(
        store, now=moment, watched_by="heartbeat", access_faults=access_faults
    )
    if dry_run:
        bus_keys: list[str] = []
    else:
        bus_keys = emit(
            store,
            group_pages(watched),
            sweep_run_id=run_id,
            transport=transport,
            now=moment,
        )
    # After `emit`, so that a page raised by this run is in the count it reports.
    pages = pages_in_window(store, now=moment)
    runs_ok, runs_failed, spend = _week_summary(store, trading_day)
    unwatched = sorted({page.job for page in watched})
    # Who would receive the page. Read-only, so it runs under `dry_run` too. Without a topic the
    # row reads `unmeasurable`; a denied listing is an access fault, raised after the send.
    topic = topic_arn()
    if topic is None:
        subscribers = _subscribers_unmeasurable(
            f"{PAGES_TOPIC_ARN_VAR} is unset, so there is no topic whose subscriptions "
            "could be listed. Not a reading of zero subscribers.",
            now=moment,
        )
    else:
        try:
            subscribers = pages_topic_subscribers(
                topic, sns=sns if sns is not None else _default_sns()
            ).metric(now=moment)
        except Exception as exc:  # noqa: BLE001 - re-raised via access_faults below
            access_faults.append(
                f"sns:ListSubscriptionsByTopic on {topic}: {type(exc).__name__}: {exc}"
            )
            subscribers = _subscribers_unmeasurable(
                f"sns:ListSubscriptionsByTopic on {topic} raised {type(exc).__name__}: {exc}. "
                "A statement about this identity's grant, not about who is subscribed.",
                now=moment,
            )
    # The two spend ledgers must agree (`alpha-engine-config-I9986`). A mismatch fails this run
    # after the send.
    week_manifests, _unreadable = _week_manifests(store, trading_day)
    cost_reconciliation = _week_cost_reconciliation(
        week_manifests, now=moment, s3=s3, access_faults=access_faults
    )
    summary = {
        "trading_day": trading_day.isoformat(),
        "runs_ok": runs_ok,
        "runs_failed": runs_failed,
        "cost_usd": round(spend, 4),
        "pages_in_window": pages,
        "watched_absences": unwatched,
        "bus_keys": bus_keys,
        "metric": ceiling_metric(pages, now=moment),
        "subscribers": subscribers,
        "cost_reconciliation": cost_reconciliation,
    }
    message = (
        f"[crucible-v2] alive {trading_day.isoformat()}: {runs_ok} run(s) ok, "
        f"{runs_failed} failed, ${spend:.2f}, {pages} incident(s) paged in the trailing "
        f"{CEILING_WINDOW_TRADING_DAYS} trading days "
        f"(ceiling {PAGES_PER_MONTH_CEILING})."
    )
    if unwatched:
        message += (
            " ABSENT, and watched by nothing else: "
            + ", ".join(unwatched)
            + ". The alerting path did not run; neither page condition was evaluated "
            "on the day(s) named in the bus row."
        )
    nobody_listening = subscribers["status"] == "FAIL"
    if nobody_listening:
        # Said here for a person; the row on the manifest is for the console.
        message += " " + str(subscribers["status_reason"])
    ledgers_diverged = cost_reconciliation["status"] == "FAIL"
    if ledgers_diverged:
        message += " " + str(cost_reconciliation["status_reason"])
    if not dry_run:
        from krepis.alerts import (  # noqa: PLC0415 - lazy on purpose
            DESTINATION_CONSOLE_ONLY,
            DESTINATION_OPERATOR_CHAT,
        )

        from crucible.morning import store_uri  # noqa: PLC0415 - avoids a cycle

        severity = "error" if (unwatched or nobody_listening or ledgers_diverged) else "info"
        surface = f"{store_uri(store)}/{manifest_key(HEARTBEAT_JOB, trading_day.isoformat())}"
        publish = transport if transport is not None else _krepis_publish
        publish(
            message,
            severity=severity,
            source="crucible-v2/heartbeat",
            # An `error` is a real finding and reaches the operator chat.
            destination=DESTINATION_OPERATOR_CHAT
            if severity == "error"
            else DESTINATION_CONSOLE_ONLY,
            console_artifact=surface,
            dedup_key=f"heartbeat:{trading_day.isoformat()}",
            dedup_window_min=None,
            sns_topic_arn=topic_arn(),
            raise_on_total_failure=True,
        )
    # After the send: the proof of life goes out first, then the run fails.
    _raise_on_access_faults(access_faults)
    if ledgers_diverged:
        # Diverged ledgers fail the run, also after the send.
        from crucible.llm import CostSinkReconciliationError  # noqa: PLC0415 - lazy

        raise CostSinkReconciliationError(str(cost_reconciliation["status_reason"]))
    # Always carried, so that a dry run prints exactly what would have been sent.
    summary["message"] = message
    return summary


def _week_summary(store: Store, trading_day: dt.date) -> tuple[int, int, float]:
    """Runs ok, runs failed and spend over the trailing trading week, from its manifests."""
    documents, unreadable = _week_manifests(store, trading_day)
    ok = sum(1 for m in documents if m.get("status") == "ok")
    failed = unreadable + sum(1 for m in documents if m.get("status") != "ok")
    spend = sum(float(m.get("cost_usd", 0.0)) for m in documents)
    return ok, failed, spend


def _week_manifests(store: Store, trading_day: dt.date) -> tuple[list[dict[str, Any]], int]:
    """Every readable manifest of the trailing trading week, and the count of unreadable ones.

    Shared by :func:`_week_summary` and the cost reconciliation, so both see the same runs.
    """
    days = {trading_day}
    day = trading_day
    for _ in range(TRADING_DAYS_PER_WEEK - 1):
        day = previous_trading_day(day)
        days.add(day)
    documents: list[dict[str, Any]] = []
    unreadable = 0
    for key in store.list_keys(RUNS_ROOT):
        parsed = parse_manifest_key(key)
        if parsed is None:
            continue
        _job, trading_day_str, _discriminator = parsed
        try:
            if dt.date.fromisoformat(trading_day_str) not in days:
                continue
        except ValueError:
            # Counted as failed, never skipped, or the summary would look healthier than the store.
            unreadable += 1
            continue
        read = read_listed_document(store, key)
        if read.problem is not None or read.document is None:
            # Counted as failed as well: an unreadable manifest is the run most likely to be broken.
            unreadable += 1
            continue
        documents.append(read.document)
    return documents, unreadable


def _week_cost_reconciliation(
    manifests: list[dict[str, Any]],
    *,
    now: dt.datetime,
    s3: Any,
    access_faults: list[str],
) -> dict[str, Any]:
    """The week's manifest-vs-sink reconciliation row (`alpha-engine-config-I9986`).

    The sink's location comes from the environment variables `krepis.cost_sink` reads. Neither
    set: `unmeasurable`. One set, or a sink that cannot be read: also an access fault, so the
    run fails after the heartbeat is sent.
    """
    from krepis.cost_sink import BUCKET_ENV_VAR, PREFIX_ENV_VAR  # noqa: PLC0415 - lazy

    from crucible.llm import reconcile_manifests_cost, reconciliation_unmeasurable

    bucket = os.environ.get(BUCKET_ENV_VAR, "").strip()
    prefix = os.environ.get(PREFIX_ENV_VAR, "").strip()
    if not bucket and not prefix:
        return reconciliation_unmeasurable(
            f"{BUCKET_ENV_VAR} and {PREFIX_ENV_VAR} are unset, so there is no fleet "
            "cost sink to reconcile the manifest ledger against. Not a reading that the "
            "ledgers agree.",
            now=now,
        )
    if bool(bucket) != bool(prefix):
        access_faults.append(
            f"exactly one of {BUCKET_ENV_VAR} / {PREFIX_ENV_VAR} is set; "
            "krepis.cost_sink refuses this half-configured state (I5206)"
        )
        return reconciliation_unmeasurable(
            f"exactly one of {BUCKET_ENV_VAR} / {PREFIX_ENV_VAR} is set — the sink is "
            "half-configured and cannot be read.",
            now=now,
        )
    try:
        return reconcile_manifests_cost(
            manifests, bucket=bucket, prefix=prefix, s3_client=s3, now=now
        )
    except Exception as exc:  # noqa: BLE001 - re-raised via access_faults below
        access_faults.append(
            f"cost-sink read under s3://{bucket}/{prefix}: {type(exc).__name__}: {exc}"
        )
        return reconciliation_unmeasurable(
            f"reading s3://{bucket}/{prefix} raised {type(exc).__name__}: {exc}. A statement "
            "about this identity's grant or the sink's contents, not about the ledgers agreeing.",
            now=now,
        )


def _raise_on_access_faults(faults: Sequence[str]) -> None:
    """Raise if any prefix could not be listed. Called after emitting."""
    if faults:
        raise StoreAccessError(
            f"{len(faults)} manifest prefix(es) could not be listed, so ABSENCE was "
            "not evaluated for them. This is not an absence: " + " | ".join(sorted(faults))
        )


def sweep(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    transport: Callable[..., Any] | None = None,
    sweep_run_id: str,
    dry_run: bool = False,
    describe_instance_state_reason: Callable[[str], InstanceReading] | None = None,
    read_box_log_tail: Callable[[str, str], str | None] | None = None,
) -> dict[str, Any]:
    """Evaluate both conditions, group by cause, page once per group.

    ``dry_run=True`` evaluates and groups as a real sweep does, and sends and writes nothing:
    `pages_emitted` is 0, while `incidents_open` and `members` are real counts.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    access_faults: list[str] = []
    pages = (
        evaluate_absence(store, now=moment, registry=registry, access_faults=access_faults)
        + evaluate_dispatch_absence(
            store,
            now=moment,
            access_faults=access_faults,
            describe_instance_state_reason=describe_instance_state_reason,
            read_box_log_tail=read_box_log_tail,
        )
        + evaluate_failure(store, now=moment, registry=registry, access_faults=access_faults)
        + evaluate_min_active_arms(store, now=moment, access_faults=access_faults)
        + evaluate_served_champion(store, now=moment, access_faults=access_faults)
        + evaluate_held_session(store, now=moment, registry=registry, access_faults=access_faults)
        + evaluate_order_book(store, now=moment, registry=registry, access_faults=access_faults)
        + evaluate_back_office_breaks(
            store, now=moment, registry=registry, access_faults=access_faults
        )
        + evaluate_shadow_books_absence(
            store, now=moment, registry=registry, access_faults=access_faults
        )
    )
    groups = group_pages(pages)
    if dry_run:
        _raise_on_access_faults(access_faults)
        count = pages_in_window(store, now=moment)
        return {
            "pages_emitted": 0,
            "incidents_open": len(groups),
            "members": len(pages),
            "bus_keys": [],
            "metric": ceiling_metric(count, now=moment),
        }
    # Read before emitting: `pages_emitted` counts what this run sent, not what it saw.
    already_open = {bus_key(gp) for gp in groups if store.exists(bus_key(gp))}
    keys = emit(store, groups, sweep_run_id=sweep_run_id, transport=transport, now=moment)
    # After `emit`: page what was seen first, then fail for what could not be read.
    _raise_on_access_faults(access_faults)
    count = pages_in_window(store, now=moment)
    return {
        "pages_emitted": len([k for k in keys if k not in already_open]),
        "incidents_open": len(groups),
        "members": len(pages),
        "bus_keys": keys,
        "metric": ceiling_metric(count, now=moment),
    }
