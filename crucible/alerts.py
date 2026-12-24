"""Two page conditions, one heartbeat, and nothing else.

Normative source: plan §4.6, §9.3.

    1. **Absence** — a scheduled job's manifest does not exist by its deadline.
    2. **Failure** — a manifest exists with `status: failed`.

That is the exhaustive list. Everything else is a row on a page nobody is
paged to. The v1 system carried 185 alert rules and 153 alarms and still
missed three consecutive Saturday failures, because the signal was buried in
the ones that fire for nothing.

**The deadline table is declarative and lives in `components.yaml`**, ≈6 rows
rather than 185, and it is read from there rather than restated here — a
contract restated in two places has already drifted.

**Deadlines are trading-calendar-relative** (§4.12): "present by *T* after the
close of trading day *d*". A Monday holiday therefore raises no page, and
nobody has to mute anything to get that.

**Alert count is itself a metric with a ceiling.** Exceeding it is a defect in
this module, never a reason to add a suppression — and this repository carries
no suppression collection at all (§11.1).

**The heartbeat is not a third page condition.** It is the answer to "is the
alerting path itself alive": a component emitting nothing is unobserved, not
healthy, and that includes the thing whose job is to notice silence.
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

#: Exhaustive. Adding a third member is a design change, and it is visible in
#: a diff as one — which is the point of writing it down as a closed set
#: rather than as prose in a runbook.
PageCondition = Literal["absence", "failure"]
PAGE_CONDITIONS: tuple[str, ...] = ("absence", "failure")


@dataclass(frozen=True)
class Page:
    """One page. Carries its correlation identity, or it is unactionable.

    ``run_id`` is None only for an ABSENCE page — there was no run, so there
    is no id. That is the one legitimate case, and it is why the field is
    optional rather than why it is often missing.
    """

    condition: PageCondition
    job: str
    trading_day: dt.date
    reason: str
    run_id: str | None = None

    #: Non-None when the RUN this page is about declared itself synthetic —
    #: a replay, a fault-injection, or both (`crucible.synthetic`). It is the
    #: descriptor, not a flag, because "replay" and "fault-injected:
    #: chaos_probe" call for different amounts of not-worrying. Derived from
    #: what the invocation declared, never from recognising a sentinel
    #: ticker or a job name — see `crucible/synthetic.py`.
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
    """One key per (condition, incident SUBJECT, trading day). §4.6.

    Not per attempt and not per condition-instance: a job that fails, is
    retried by the declared transient class and fails again is ONE incident,
    and paging twice for it is how a two-page-per-month ceiling is blown by a
    single bad Saturday.

    ``subject`` is what the incident is ABOUT — the cause its members share
    (:func:`incident_key` supplies it from the group's own cause key), never
    one member's job. The defect this parameter's name records: the key was
    built from ``group.members[0].job``, the alphabetically-first member, so
    it CHANGED as membership changed. One absent Friday artifact observed by
    three consecutive nightly sweeps produced two different keys — the
    forever-dedup window never engaged, and one incident paged three times
    against a ceiling of two a month.
    """
    return f"{condition}:{subject}:{trading_day.isoformat()}"


@dataclass(frozen=True)
class PageGroup:
    """One page, N members, one cause.

    §9.3: "five arms failing on one data outage is one page naming five
    members". The group is the unit that is delivered and the unit that is
    counted against the ceiling — counting members instead would make one
    outage look like five incidents and would blow a two-page-a-month target
    on a single bad Saturday.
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
        """Both conditions are incident-tier.

        There is no warning tier here: a condition that does not warrant a
        push is a console row, and §4.6 says everything that is not one of
        the two conditions IS a console row. A third severity would be a
        third page condition wearing a different field name.
        """
        return "error"

    @property
    def synthetic(self) -> str | None:
        """The synthetic descriptor this incident's members share, or None.

        `cause_key` carries `SYNTHETIC_SUBJECT_PREFIX`, so a group is either
        wholly synthetic or wholly real and this can never be a mixture. The
        distinct member descriptors are joined rather than taking the first:
        an incident whose members are one replay and one fault-injection
        should say both.
        """
        markers = sorted({m.synthetic for m in self.members if m.synthetic})
        return "; ".join(markers) if markers else None

    def render(self) -> str:
        jobs = ", ".join(sorted({m.job for m in self.members}))
        # The banner leads. A reader who is going to decide "this is an
        # exercise, go back to sleep" must be able to decide it from the
        # first six characters of the notification, before any subject line
        # is truncated by a transport — measured 2026-09-09, when a
        # deliberately-induced `data.weekly` replay paged `operator_chat` in
        # a form byte-identical to a real production data outage.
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
# What "one cause" means, stated as data rather than as prose in a runbook.
# Exhaustive and ordered: the first matcher whose substring appears in the
# reason claims the page. A reason matching nothing groups on the job itself,
# which degrades to one page per job — the pre-grouping behaviour — rather
# than to one page for everything, because collapsing unrelated failures into
# a single page would hide N-1 of them.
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

    An ABSENCE page groups on the deadline it missed, not on a reason: every
    absent manifest for one trading day is the same operator action — go and
    find out why nothing ran — and paging separately for six of them on a
    morning when the scheduler was down is the noise that buries the signal.

    A SYNTHETIC page (`crucible.synthetic`) carries
    :data:`~crucible.synthetic.SYNTHETIC_SUBJECT_PREFIX` on its subject, so a
    deliberate probe and a real failure on the same trading day, for the same
    cause, are two incidents with two dedup keys and two bus rows. Grouping
    them would produce a page banner-marked SYNTHETIC that also carried a real
    production failure as a member — an incident an operator has just been
    taught to skim past.
    """
    prefix = SYNTHETIC_SUBJECT_PREFIX if page.synthetic else ""
    if page.condition == "absence":
        return f"{prefix}absence:{page.trading_day.isoformat()}"
    haystack = page.reason.lower()
    if page.job == BACK_OFFICE_JOB:
        # Secondary evidence diagnostics do not change the primary break
        # cause; otherwise a temporary read fault re-keys an unchanged queue.
        haystack = haystack.split("\n    queue evidence unavailable:", 1)[0]
    for key, needle in CAUSE_MATCHERS:
        if needle.lower() in haystack:
            return f"{prefix}{key}:{page.trading_day.isoformat()}"
    # The weekly ARC failing because one of its stages failed is that stage's
    # incident, not a second one. The stage files its own failed manifest and
    # the arc files another whose reason names it (`ArcStageFailed: weekly arc
    # stage experiment.grade[s] raised for …`), and grading them on their own
    # job names put two rows on the bus for one cause: measured on
    # 2026-09-04 (data.weekly), 2026-09-18 (experiment.run[r]) and 2026-10-02
    # (experiment.grade[s]). Keyed on the STAGE's job, the arc's page joins
    # the stage's group as a second member. The arc's reason embeds the
    # stage's own error text, so a stage failure a CAUSE_MATCHER claims is
    # claimed identically above and never reaches this line.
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
# One INCIDENT, not one observation of it. The sweep runs nightly; a wrongness
# that persists is observed by every sweep until it clears, and §2 row 6
# ("alerts only when wrong") means a persistent, unchanged wrongness is ONE
# alert. Everything downstream — the transport dedup key, the bus key, and
# therefore the ceiling metric — is derived from this identity rather than
# from the observation that happened to notice it.

#: A store-key segment. Deliberately narrow: an incident id becomes a path
#: component, and a subject carrying `/`, `:` or a date would either break
#: the key or smuggle a second date past
#: :meth:`Store.assert_keys_bind_to_trading_days`.
INCIDENT_ID_RE = re.compile(r"[A-Za-z0-9_.]+")


def _incident_subject(group: PageGroup) -> str:
    """The cause half of ``group.cause_key`` — what the incident is about.

    :func:`cause_key` renders ``"{subject}:{trading_day}"``. The trading day
    is carried separately by every consumer here, so it is split off rather
    than repeated. A cause key with no separator at all (a hand-built group
    in a test) is its own subject; that is a defined answer rather than a
    raise, because the subject is only ever an identity component and a
    hand-built one is still stable.
    """
    subject, separator, _day = group.cause_key.rpartition(":")
    return subject if separator else group.cause_key


def incident_key(group: PageGroup) -> str:
    """The stable identity of one incident. §4.6, §2 row 6.

    Stable across SWEEPS — the same absence seen on Friday, Saturday and
    Sunday nights yields one key — and stable across MEMBERSHIP changes,
    because it is derived from the shared cause rather than from whichever
    member happens to sort first. Those are the two properties the previous
    key lacked, and between them they are why one absent artifact could page
    three times.
    """
    return dedup_key(group.condition, _incident_subject(group), group.trading_day)


def incident_id(group: PageGroup) -> str:
    """:func:`incident_key` as ONE store-key segment.

    The trading day is dropped because the bus key already carries it, and a
    second date inside the segment would be a second date in the key.

    Raises rather than sanitising an unexpected subject: silently rewriting
    two distinct subjects into one id would merge two incidents into one bus
    row, which is the failure this whole identity exists to prevent.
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

#: The name of the sweep's own registry row. Used to read the sweep's own
#: manifests — which is how the sweep knows which days it did not run.
SWEEP_JOB = "alerts.sweep"

#: The job whose manifest is the info heartbeat's console surface (`-I10593`).
HEARTBEAT_JOB = "heartbeat"

#: How far back a sweep looks for days it did not run. One trading week.
#:
#: Both page conditions used to evaluate ONLY ``resolve_trading_day(now)``, so
#: a failed or absent artifact on a day the sweep did not run was never paged
#: once the trading day advanced past it — a permanent blind spot, not a
#: delayed page. A gap longer than a week is the sweep itself being down,
#: which is the heartbeat's row to raise (§9.3), not something a longer
#: window here would fix.
CATCH_UP_TRADING_DAYS = TRADING_DAYS_PER_WEEK

#: The clock hour :func:`parse_now_override` anchors an override to. Matches
#: the real sweep's own firing cadence (`track_c.sweep_handler`'s docstring:
#: "the sweep fires every calendar day at 21:00 ET") so an overridden sweep
#: evaluates the same catch-up window a natural sweep at that close would
#: have seen — not some other hour of the same day that happens to see a
#: different set of deadlines as already due.
_OVERRIDE_ANCHOR_HOUR_ET = 21


def parse_now_override(raw: str, *, actual_now: dt.datetime | None = None) -> dt.datetime:
    """``--now`` on `crucible alerts.sweep`: an OPERATOR OVERRIDE of the
    instant :func:`sweep` evaluates against, in place of the real wall clock.

    `alpha-engine-config-I10125`. Both page conditions' catch-up window
    (:func:`days_to_evaluate`) and :func:`pages_in_window`'s ceiling window
    are anchored to wall-clock ``now`` by construction — which makes them
    structurally coincident with `crucible.gate._clause_pages_within_ceiling`'s
    own live grading window, itself anchored to the real wall clock. A fault
    injected on a day close enough to `now` for a real sweep to observe it is,
    by construction, also inside the window that clause is currently grading.
    This lets an operator sweep a HISTORICAL trading day for real — proving
    the alerting path end to end — without landing inside a window that is
    live-graded right now.

    ``raw`` is a trading day (``YYYY-MM-DD``), not an arbitrary timestamp:
    rule 3 (`crucible/AGENTS.md`) refuses an explicitly passed non-trading
    day rather than silently resolving it, same as `run_job`'s own
    ``trading_day`` — and an override is exactly that, an explicit day
    handed in by an operator, not a value this function resolves. Malformed
    input and a non-trading day both raise :class:`ValueError`
    (:class:`crucible.calendar.NonTradingDayKeyError` is one) — no silent
    clamping to the nearest session.

    Resolved to that day's close at :data:`_OVERRIDE_ANCHOR_HOUR_ET` ET
    (`crucible.components.NYSE_TZ`) and converted to UTC, so the evaluated
    catch-up window matches what a natural sweep at that close would have
    seen — not some other hour of the same day.

    **Refuses a future override.** ``actual_now`` is the real wall clock
    (injectable for tests; defaults to ``dt.datetime.now(dt.UTC)``) — the
    resolved moment must not be later than it. A future override would let a
    sweep page for a trading day that has not happened yet, which is not a
    historical replay of anything.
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
    """Today's trading day, plus every day in the window since the sweep's
    first observed run — whether or not it ran on them.

    The sweep writes its own ``run.json`` like every other job, so the day it
    first existed is readable from the store rather than inferred. Everything
    at or after that day is re-evaluated on every pass, because a pass over
    day *d* is a reading taken at one instant and not a verdict on *d*: a
    manifest written after it, and a deadline that had not yet arrived when
    it looked, are both facts about *d* that the pass could not have seen.
    Restricting this to the days the sweep MISSED made those facts
    permanently invisible (alpha-engine-config-I9960; see the body).

    **Bounded below by the sweep's own first observed run in the window.**
    The sweep was not blind on a day before it existed; claiming otherwise
    would make a cold start report a week of absences it was never there to
    watch, and a first run that BREACHES the ceiling is a false reading of
    the one metric §11 risk 2 holds this module to.

    Re-paging is impossible by construction, not by luck: a caught-up day
    resolves to the same :func:`incident_key` the missed sweep would have
    produced, and :func:`emit` records a second observation of an open
    incident rather than sending again.
    """
    today = resolve_trading_day(moment)
    candidates: list[dt.date] = []
    day = today
    for _ in range(window_trading_days):
        day = previous_trading_day(day)
        candidates.append(day)
    # `alerts.sweep` now discriminates its own manifest by `calendar_date`
    # (alpha-engine-config-I9781), so a trading day can carry several — this
    # only needs to know whether ANY exist, hence a prefix listing rather
    # than an exact-key check.
    # `is_manifest_key`, not `any(...)` over the raw listing: a manifest prefix
    # is a namespace and a job may file its own evidence beside its manifest
    # (`report.morning` writes `message.txt` there). Counting a non-manifest
    # object as "the sweep ran" would delete a real missed day from the backlog
    # (alpha-engine-config-I9900).
    ran = {
        d
        for d in candidates
        if any(
            is_manifest_key(k) for k in store.list_keys(manifest_prefix(SWEEP_JOB, d.isoformat()))
        )
    }
    if not ran:
        # No evidence the sweep ran on any day in the window: either it is a
        # cold start or the sweep has been down for longer than the window,
        # and the second is the heartbeat's finding (§9.3) rather than a
        # backlog this run should invent.
        return [today]
    # EVERY candidate at or after the first observed run — not only the ones
    # the sweep missed. "The sweep ran on day d" is not "day d was fully
    # evaluated": both conditions are evaluated against `moment`, and a row
    # whose deadline is anchored `next_calendar_day_at` is ALWAYS still in
    # the future when the 21:00 ET sweep looks at its own trading day. Those
    # rows were therefore never absence-checked by any sweep, ever — the day
    # they came due was the one day the old set excluded, precisely because
    # the sweep had run on it (alpha-engine-config-I9960).
    #
    # MEASURED 2026-09-04: `report.morning`'s 13:00Z occurrence for trading
    # day 2026-09-03 did not deliver; `runs/report.morning/2026-09-03/` was
    # empty and `runs/alerts.sweep/2026-09-03/2026-09-04/run.json` existed,
    # so the missed report was structurally unreachable by every future
    # sweep. `data.weekly` (`next_calendar_day_at 09:00`) carries the same
    # shape. This is the class, not the instance: any fact about day d that
    # becomes true after the sweep's own pass over d — a late manifest, a
    # deadline that had not yet arrived — was invisible forever.
    #
    # Re-paging is still impossible by construction: a re-evaluated day
    # resolves to the same :func:`incident_key`, and :func:`emit` records a
    # second observation of an open incident rather than sending again.
    first_seen = min(ran)
    return sorted({today, *(d for d in candidates if d >= first_seen)})


class StoreAccessError(RuntimeError):
    """One or more manifest prefixes could not be LISTED at all.

    Distinct from "listed, and nothing was there", which is an absence page.
    A listing that fails is a statement about our access, not about the
    system being measured — the same distinction
    :func:`crucible.gate._list_store_keys` draws, mirrored here rather than
    collapsed: an absence page raised on a permissions error would name a job
    that may well have delivered, and an operator who acts on it twice stops
    reading the third one.

    It is raised, never returned as a page: §4.6 admits exactly two page
    conditions, and "we could not tell" is neither. The sweep's own manifest
    is where it lands, `status: failed` with this as the reason, which the
    FAILURE condition then pages on — one surface, the declared one.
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
    """The jobs the arc that RAN for ``trading_day`` declared, or ``None``
    when the store holds no evidence of that declaration.

    `alpha-engine-config-I10711`: `promote` joined the arc on 2026-09-13, a
    day AFTER the arc for 2026-09-11 had run under a registry that declared
    it on-demand, and the sweep graded that day against the CURRENT registry
    — an absence page for a stage no dispatcher in force that day was ever
    going to start. The arc's manifest is the dispatcher's own record: an
    `ok` arc completed every stage it planned (`crucible.weekly.run_arc`
    raises on the first that does not) and records each one as an input, so
    its input jobs ARE its declared set.

    Returns ``None`` — grade the member against the current registry, as
    before — for every shape that is not that evidence: no arc manifest (not
    run yet, or its own absence page), a `failed` arc (its inputs are the
    stages that finished, not the ones planned), an unparseable one, or one
    with no well-formed `inputs` list. Failing toward the page is the rule-5
    direction; a narrowing that guessed would be a suppression.

    A read that RAISES is an access fault, handled exactly as
    :func:`evaluate_absence` handles an unlistable prefix: raised when the
    caller collects none, otherwise carried out while the member is still
    graded. Not a swallow — the recording surface is the sweep's own
    `failed` manifest, which the FAILURE condition pages on.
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
            # One malformed input means the declared set cannot be read
            # whole; a partial set would narrow a member it merely failed to
            # parse. Grade against the current registry instead.
            return None
        members.add(parsed[0])
    return frozenset(members)


def _absence_subject(
    name: str, trading_day: dt.date, missing_slots: Sequence[str], delivered: set[str | None]
) -> str:
    """What an ABSENCE page says is missing: the whole job, or the owed slots.

    A per-slot reason names the delivered slots too, so "S never fired" and
    "nothing fired" read differently on the page that carries them.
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

    ``release_history``: which release was in force at a deadline, and what
    it declared (:mod:`crucible.release_history`). Defaults to the store's
    own pointer history; a backend with none grades every row against the
    current registry.

    Reads the deadline table from `components.yaml` through
    :mod:`crucible.components` — never a second copy — and resolves each
    deadline against the trading calendar, so a market holiday moves the
    deadline rather than producing a page that has to be dismissed.

    **Only past deadlines are evaluated.** A job whose deadline is still in
    the future is not absent, it is not due; reporting it would make the
    absence condition fire every time the sweep ran early.

    **Only the rows this watcher owns are evaluated, by declaration.**
    ``watched_by`` is matched against the registry's `absence_watched_by`, so
    the split is read from the file rather than being a name embedded in this
    function. The sweep passes the default and therefore never evaluates
    `alerts.sweep` itself; :func:`heartbeat` passes ``"heartbeat"`` and
    evaluates exactly that row, which is what makes the registry's declared
    watcher a real one rather than a claim.

    **Every day the sweep is answerable for**, not only today's — see
    :func:`days_to_evaluate`. A missed sweep day used to be a permanent
    blind spot; it is now a caught-up page carrying the day it belongs to.

    ``access_faults``: pass a list to collect "could not ask" problems and
    keep evaluating; leave it ``None`` and the first one raises
    :class:`StoreAccessError`. A caller that pages (:func:`sweep`,
    :func:`heartbeat`) passes the list, so one unreadable prefix cannot
    withhold the pages the same pass already found, and then raises once it
    has emitted them. A caller that only wants the reading gets the loud
    default.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = scheduled_components(registry)
    pages: list[Page] = []
    history: ReleaseInForce | None = None
    for trading_day in days_to_evaluate(store, moment):
        # The arc's own record of what it declared for this day, read at most
        # once and only when an arc row is due (`_arc_declared_members`).
        arc_declared: frozenset[str] | None = None
        arc_read = False
        for name, component in sorted(reg.items()):
            if component.absence_watched_by != watched_by:
                continue
            assert component.deadline is not None  # Component.__post_init__ guarantees it
            # WHICH DAYS FIRST, then "by when". A weekly row is not late on a
            # Tuesday, it is not due — and grading it as though it were is
            # what put seven weekly rows on the 2026-09-08 ABSENCE page as
            # members, on a day none of them was ever going to write. The
            # cadence is read from the registry (`deadline.cadence`), never
            # inferred from the prose `schedule` string.
            if not component.deadline.applies_on(trading_day):
                continue
            due = component.deadline.due_at(trading_day)
            if moment < due:
                continue
            # WHICH DECLARATION. An arc member is due on a day only if the arc
            # that ran that day declared it (alpha-engine-config-I10711):
            # `promote` joined the arc a day after the 2026-09-11 arc ran, and
            # grading that day against today's registry paged a stage no
            # dispatcher in force was ever going to start. No evidence of the
            # arc's declaration leaves the current registry in charge.
            if component.dispatch == "arc":
                if not arc_read:
                    arc_declared = _arc_declared_members(store, trading_day, access_faults)
                    arc_read = True
                if arc_declared is not None and name not in arc_declared:
                    continue
            # A prefix listing, not an exact-key check: a job that carries a
            # discriminator (experiment.run/grade by slot, alerts.sweep by
            # calendar_date) writes ANY number of manifests under this
            # trading day, and absence means none of them exist — not that
            # the one bare key is missing (alpha-engine-config-I9781).
            # Narrowed to MANIFEST keys: a job's own evidence filed beside its
            # manifest (`report.morning`'s `message.txt`) is not a manifest,
            # and letting it satisfy this check would suppress a real absence
            # page for the one job that files evidence (alpha-engine-config-I9900).
            #
            # Guarded, and the guard is the point (alpha-engine-config-I9960):
            # a listing that RAISES used to abort the whole pass, so one
            # unreadable prefix withheld every real page the same run had
            # already found. The access problem is now carried out to the
            # caller — which pages what it found, then fails loudly naming
            # every prefix it could not read — while a prefix we could not
            # ask about produces no page, because we did not observe an
            # absence there.
            prefix = manifest_prefix(name, trading_day.isoformat())
            read = _list_manifest_keys(store, prefix)
            if read.problem is not None:
                if access_faults is None:
                    raise StoreAccessError(read.problem)
                access_faults.append(read.problem)
                continue
            delivered = {parsed[2] for parsed in map(parse_manifest_key, read.keys or ()) if parsed}
            # WHICH SLOTS (alpha-engine-config-I12054). A job that owes one
            # manifest per slot — `serve.daily`, one schedule per slot under
            # one job name — is absent for every owed slot with no manifest of
            # its own, whatever the other slots delivered. Before this, M's
            # manifest cleared a day on which `serve-daily-s` never fired and
            # the S link the daily shadow books read went unpaged. The owed
            # set is the job's own declaration (`owed_slot_manifests`), so one
            # page per job and day still names every missing slot.
            owed = owed_slot_manifests(name)
            missing_slots: list[str] = []
            if owed is None:
                if delivered:
                    continue
            else:
                missing_slots = sorted(owed - delivered)
                if not missing_slots:
                    continue
            # WHICH RELEASE. A `scheduler` / `github-actions` row is due on a
            # day only if the release in force at its deadline declared it
            # (alpha-engine-config-I10718): `gate.close` paged for 2026-09-03
            # though its starter was declared 2026-09-06. Consulted only once
            # the manifest is known missing, so a delivering row costs no
            # read. Anything short of a readable declaration grades the row
            # against the current registry, as before.
            # `box-timer` too (alpha-engine-config-I12353): the trader's
            # session row gained its starter on 2026-10-17, and a day before
            # the release declaring it was in force is graded as UNDECLARED
            # rather than paged after the fact.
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


#: How long a dispatch that has NOT recorded its own end is given to land a
#: manifest before its absence pages. `alpha-engine-config-I10134` stated it
#: at three hours, measured on `data.heal` alone. `alpha-engine-config-I11032`
#: re-set it from a measurement over every dispatchable job, because once
#: `alpha-engine-config-I10981` made a manifest clear only ITS OWN dispatch,
#: this number became the thing that decides.
#:
#: **Measured 2026-09-24**, read-only over all live `runs/_dispatch/` records.
#: Each record was paired with the first manifest at its target key whose
#: `started` is at or after the dispatch, within 45 minutes of it (boot).
#: Records a LATER run cleared were excluded, because they time the next
#: dispatch and not this one. Dispatch to `finished`, per job:
#:
#: * `experiment.backfill`: n=8, p50 0.08h, **max 5.09h** (the 2026-09-17
#:   01:57Z replay chunk of M `residual_momentum`: 3 min boot, 5.04h run).
#:   It is the slowest dispatchable job and it exceeds the old 3h, so a
#:   healthy chunk still running when a sweep read it more than three hours
#:   after its dispatch paged. The issue named this case.
#: * `data.heal`: n=16, p50 1.80h, max 1.94h (seven-month EDGAR re-heals).
#: * every other job (`weekly`, `experiment.run/grade`, `promote`,
#:   `iac.conformance`, `alerts.sweep`, `data.daily/weekly`, `fault.probe`,
#:   `heartbeat`, `migrate.history`): max 0.74h, almost all of it boot. The
#:   live `weekly` arc runs every stage in-process, and both of its 2026-09
#:   live firings finished inside 4 minutes of starting.
#:
#: Eight hours is the slowest measured legitimate run with about 1.5x
#: headroom, for a slow box or a longer backfill chunk. It is ONE number and
#: not a per-job table. The measurement answers that argument: every job
#: except one sits under 2h, and a table of eleven rows where ten would say
#: "2h" is the second per-job table §4.6 argues against.
#:
#: **A wider horizon does not delay the pages that matter**, because it is no
#: longer the only end condition. A box writes its exit record
#: (`crucible.keys.dispatch_exit_key`) from its EXIT trap, so a dispatch
#: that has one has ENDED, and it is graded on the first sweep after that
#: whatever its age (:func:`_dispatch_has_ended`). That is the real end
#: condition `nous-ergon-ops/scripts/lib/crucible_manifest_wait.sh` uses
#: (termination, not a clock). It reads the store and needs no
#: `ec2:DescribeInstances`, which purges a terminated box in about an hour.
#: The horizon now governs only a box that recorded no end: one still
#: running, or one that died too hard to run its trap (a spot reclaim, a
#: kernel panic). A dispatch past it with no manifest still pages, and the
#: page still names the horizon.
DISPATCH_ABSENCE_HORIZON = dt.timedelta(hours=8)


@dataclass(frozen=True)
class InstanceReading:
    """What `ec2:DescribeInstances` actually said about one instance.

    **Two facts, not one** (`alpha-engine-config-I11049`). The old return
    type was `str | None`, and `None` meant BOTH "EC2 described the instance
    and recorded no reason" and "EC2 does not know this instance any more".
    Those are different findings with different remediations, and folding
    them produced the sentence every page on 2026-09-18 ended with — *no
    termination reason available … investigate the box directly* — for six
    instances EC2 had simply purged. `known` is the discriminator, and it is
    a field rather than a sentinel string so a caller cannot read past it.
    """

    known: bool
    reason: str | None


def _default_describe_instance_state_reason(instance_id: str) -> InstanceReading:
    """`ec2:DescribeInstances`'s `StateReason.Message` for ``instance_id``.

    Constructed lazily — same reason as `_default_sns` — and this is the ONLY
    place in this module that touches EC2.

    **It is the LAST rung of the ladder now, and cannot be the first.**
    Measured 2026-09-18 under `ne-admin`: all six instances named by that
    night's pages returned `{"Reservations": []}` — not AccessDenied, not
    throttled, simply gone. EC2 keeps a terminated instance visible for about
    an hour; :data:`DISPATCH_ABSENCE_HORIZON` is eight, and the sweep is
    daily on top of that, so `Server.SpotInstanceTermination` — the marker
    the classifier was built on — is unreachable for every page this detector
    can fire. The transport is the defect, not the horizon
    (`alpha-engine-config-I11032` set the horizon from a runtime measurement,
    not to chase this window): the durable evidence is the exit record and
    the CloudWatch stream, and both are read before this.
    """
    import boto3  # noqa: PLC0415 - lazy on purpose

    ec2 = boto3.client("ec2")
    response = ec2.describe_instances(InstanceIds=[instance_id])
    for reservation in response.get("Reservations", ()):
        for instance in reservation.get("Instances", ()):
            message = instance.get("StateReason", {}).get("Message")
            return InstanceReading(True, message or None)
    return InstanceReading(False, None)


#: The log group a dispatched box ships its console to; the stream is the
#: instance id. Both are stated in the exit record, and this is the shape to
#: fall back to when there is no exit record to read them from.
BOX_LOG_GROUP_TEMPLATE = "/crucible/{job}"


def _default_read_box_log_tail(job: str, instance_id: str) -> str | None:
    """The tail of the box's CloudWatch stream, or ``None`` if there is none.

    `alpha-engine-config-I11050`'s second rung. Measured 2026-09-18: every
    one of the six instances named by that night's pages HAD a complete
    stream at `/crucible/{job}` :: `{instance_id}` stating the real outcome —
    `SpotInterruptionError: received signal 15`, `unrecognized arguments:
    --date 2026-09-17`, `ArmPredictionsContractError`, `ArcStageFailed …
    MissingArtifactError`. The page printed the instance id and told a human
    to go and read exactly this.

    It is the FALLBACK, never the mechanism: CloudWatch is a second system
    with its own retention and its own IAM, and the box is the only party
    that knows its exit code before the process ends. The exit record is read
    first.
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


#: How many trailing console events the CloudWatch fallback reads. The box
#: ships one event per console line; the last few dozen carry the traceback
#: and the wrapper's own `exited N`, and reading the whole stream would make
#: a sweep's cost a function of how noisy the failing box was.
_BOX_LOG_TAIL_EVENTS = 60


#: `ec2:DescribeInstances`' own `StateReason.Message` for a spot-reclaimed
#: box (measured 2026-09-07 on five of eleven backfill boxes, e.g.
#: `i-096d52ca7a0c2ff21` and `i-09e13a7f2cb51dd36` at 14:35:41Z, 17 minutes
#: into a ~2-hour job). A reclaimed box ships no log stream — it never
#: reaches its EXIT trap — and writes no manifest, so before this it read as
#: an unclassified absence identical to a box that never started or one that
#: died mid-run, though the remediation differs (re-dispatch vs. investigate).
_SPOT_RECLAMATION_MARKER = "Server.SpotInstanceTermination"


def _read_dispatch_exit_record(store: Store, job: str, dispatch_id: str) -> Any:
    """The dispatch's own terminal record, or ``None`` when there is none.

    Returns a validated :class:`crucible.models.DispatchExitDocument`, a
    ``str`` describing why the record could not be used, or ``None`` when the
    box wrote none. Three outcomes rather than two for the same reason
    :class:`_ClearingVerdict` has three: "there is no record" and "there is a
    record I cannot read" are different findings, and the second is a defect
    in the writer that must not read as the first.
    """
    key = dispatch_exit_key(job, dispatch_id)
    # `read_store_document`, never `json.loads(store.get_bytes(...))`: one
    # reader owns every read of stored JSON in this package
    # (`alpha-engine-config-I9931`), and it is what separates ABSENT — the
    # ordinary case here, since most dispatches predate this document — from
    # UNREADABLE, which is a defect in the writer.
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
        # `alpha-engine-config-I11050`, corrected 2026-09-18. The model used
        # to REFUSE to serialise this combination, on the reasoning that an
        # exit record must not excuse `crucible/AGENTS.md` rule 1. The effect
        # was the opposite: the writer raised inside the box's EXIT trap, its
        # `|| echo` landed in a console already shipped, and the fleet wrote
        # zero exit records for as long as the mechanism was live. Rule 1 is
        # enforced HERE instead, where it reaches a human, because a page is
        # a detection surface and a ValidationError inside a dying box is not.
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
            # `alpha-engine-config-I11051`. THE finding this ladder exists
            # for: the reclaimed path suppresses its manifest on the promise
            # that the dispatcher re-launches the job, and on 2026-09-15 that
            # promise was not kept for one of eight EDGAR re-heal chunks —
            # the re-dispatch raised `InvalidParameterValue: User data is
            # limited to 16384 bytes` — leaving seven months of sessions
            # un-re-healed with nothing saying so for three days.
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
    """The text folded into an absence page's ``reason`` naming WHICH kind of
    gone the dispatched instance is.

    Deliberately a **string**, not a new field or a third page condition:
    §4.6's two conditions stand, and this only adds words to the existing
    ABSENCE page.

    **A ladder over three sources, durable first**
    (`alpha-engine-config-I11049`/`-I11050`):

      1. the **exit record** the box wrote from its own EXIT trap
         (`crucible.dispatch_exit`) — authoritative, because the box is the
         only party that knows its exit code before the process ends, and
         durable, because it is an object in the store;
      2. the **CloudWatch stream** `/crucible/{job}` :: `{instance_id}` —
         present for every one of the six instances measured on 2026-09-18,
         and a second system with its own retention, so a fallback rather
         than the mechanism;
      3. `ec2:DescribeInstances` — which, measured the same day, knew none of
         those six instances. It keeps a terminated instance for ~1h and this
         detector cannot page before 3h, so it is LAST and its silence is
         reported as what it is.

    Never raises. Every rung's transport failure folds into text, because a
    classifier that can also silence the page it enriches is worse than no
    classifier at all (`crucible/AGENTS.md` rule 5: a deliberate swallow,
    recorded here — the failure mode swallowed is "a rung of the ladder could
    not be read", the primary deliverable (the page) still fires, and this
    text is the recording surface).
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
            # The production case, and the whole of `alpha-engine-config-
            # I11049`: EC2 purges a terminated instance after ~1h and this
            # page cannot fire before 3h. Saying "no reason available" made
            # that read as "the box died without saying why".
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
    """Whether a dispatch's own manifest is at the key — and if not, why not.

    THREE outcomes, never two. `cleared` is the only one that silences a
    dispatch; a manifest that exists but is not this dispatch's, and a
    manifest that cannot be read at all, are both reasons to page, with
    different text. Folding "unreadable" into "cleared" would reintroduce
    `alpha-engine-config-I10981` in a new shape — a clearing predicate that
    is satisfied by something other than evidence of this run.
    """

    cleared: bool
    detail: str
    listing_problem: str | None = None


def _manifest_clears_dispatch(
    store: Store, prefix: str, dispatched_at: dt.datetime
) -> _ClearingVerdict:
    """Does a manifest under ``prefix`` belong to the dispatch made at
    ``dispatched_at``?

    **The defect this replaces** (`alpha-engine-config-I10981`). The
    predicate was `any(is_manifest_key(k) for k in listed)` — pure key
    existence. A crucible manifest key is `runs/{job}/{trading_day}/run.json`
    and an undiscriminated job overwrites it, so on a RE-DISPATCH of a range
    that was healed before, an earlier run's `status: ok` manifest already
    occupies that exact key. Measured 2026-09-17: dispatch
    `441e55ef…` (`data.heal`, instance `i-02d1de19…`, 2026-09-15T01:20:57Z)
    wrote six feature objects and died ~4 minutes in, while
    `runs/data.heal/2026-01-30/run.json` still held the PRIOR heal's success
    (`run_id 01M2GPZ…`). `alerts/2026-01-30/` is empty and both the
    2026-09-15→16 and 2026-09-16→17 sweeps report `pages_emitted = 0.0`. And
    because nothing ever marks a dispatch record satisfied (this module's own
    docstring: "written once and never rewritten"), every FUTURE sweep skipped
    it too.

    **The rule is lifted, not invented** (`policy-shared-code`'s
    second-adoption trigger). `nous-ergon-ops/scripts/lib/crucible_manifest_wait.sh`
    already grades exactly this: it captures the run_id sitting at the key
    BEFORE dispatching and waits for a manifest whose run_id DIFFERS — "a
    manifest already sits at this key … this run is graded only on a manifest
    whose run_id DIFFERS from it". The identity-based semantics existed in
    the fleet; this detector was the one consumer still testing existence.

    **Time ordering, not a dispatch id, and why.** The strongest form is for
    the dispatcher to write its `dispatch_id` into the record and the runner
    to echo it into the manifest, then match on identity. That needs a
    producer change on both sides — the dispatcher lives in `nous-ergon-ops`
    and the echo in `crucible.runner` — so it is not this change. `started`
    is REQUIRED on every `run_manifest.v2` document, and a manifest whose run
    began before the dispatch was made cannot be that dispatch's, which is
    the whole of what the waiter's run_id comparison establishes. A manifest
    that carries a `dispatch_id` matching the record is honoured first, so
    the stronger form needs no change here when it lands.

    **`started` absent or unparseable does not clear.** The same posture
    `check_feature_layer_provenance` takes for UNREADABLE: a manifest we
    cannot age is a manifest we cannot use to clear anything, and it pages
    saying so.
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


#: `crucible.migrate.run_migrate_code_sha`/`run_migrate_arm_filed_on` stamp
#: `migration_run_id` from `dt.datetime.now(dt.UTC)` at the START of the run,
#: in this exact format — the one thing about a `NON_JOB_HANDLERS` record
#: that is time-ordered, since it carries no `started` field the way a
#: `run_manifest.v2` document does.
_MIGRATION_RUN_ID_FORMAT = "%Y%m%dT%H%M%S%fZ"


def _parse_migration_run_id(run_id: str) -> dt.datetime | None:
    """``run_id`` as the UTC instant it encodes, or ``None`` for a shape this
    does not recognise — e.g. `migrate.history`'s own `ctx.run_id` (a ULID),
    which shares :data:`crucible.keys.MIGRATIONS_ROOT` but is not a record
    from either non-job handler."""
    try:
        return dt.datetime.strptime(run_id, _MIGRATION_RUN_ID_FORMAT).replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def _migration_clears_dispatch(store: Store, dispatched_at: dt.datetime) -> _ClearingVerdict:
    """Does ANY migration record under :data:`crucible.keys.MIGRATIONS_ROOT`
    postdate ``dispatched_at``?

    `alpha-engine-config-I11022`'s residual finding, posted after the
    dispatch-script fix landed (`nous-ergon-ops-PR1322`):
    `evaluate_dispatch_absence` graded every dispatch against
    `manifest_prefix(job, trading_day)`, which a `crucible.cli.NON_JOB_HANDLERS`
    member (`migrate.code_sha`, `migrate.arm_filed_on`) never writes — same
    premise error as the waiter's, one repair layer over. Both handlers file
    their only durable record at `migrations/{trading_day}/{run_id}.json`,
    keyed by a `trading_day` the box resolves from ITS OWN CLOCK at run time
    (see the module comment above `run_migrate_arm_filed_on`), which this
    sweep cannot predict from the dispatch record alone — so this lists the
    whole root rather than guessing one day.

    **The rule is lifted, not invented** (`policy-shared-code`'s
    second-adoption trigger): identical identity rule to
    `nous-ergon-ops/scripts/lib/crucible_manifest_wait.sh`'s
    `crucible_wait_for_new_migration_record` — a record is this dispatch's
    evidence only if it postdates the dispatch, over the whole prefix rather
    than one key.

    **Not per-job, and that ambiguity is inherited, not introduced here.** A
    migration record carries no `job` field — both handlers write the
    identical document shape to the identical prefix — so a page for
    `migrate.code_sha` clears on evidence that `migrate.arm_filed_on`
    produced, and vice versa, exactly as the synchronous shell waiter would.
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
    """Every manifest key in the window that N runs of one job overwrite.

    **The class** (`alpha-engine-config-I10967`, re-scoped on its own
    measurement). `crucible.keys.manifest_key` writes
    `runs/{job}/{trading_day}/run.json` when a job passes no
    ``discriminator``, so a job invoked twice on one trading day records only
    its LAST invocation and every earlier run becomes indistinguishable from
    a run that never happened. Measured 2026-09-17:
    `runs/experiment.new/2026-09-11/run.json` carries SEVEN object versions
    at 00:23:41–00:24:29Z, matching seven arm-register appends second for
    second; the surviving version reads `rows_out: 1` and names one register.
    Six runs' lineage was overwritten by the seventh, and the appends did go
    through `run_job` — what defeated the record was the key, not a missing
    manifest.

    **Derived over the whole registry, never an enumerated list.** The domain
    is every ACTIVE row whose `dispatch` is `null`: a clock-started row is
    fired once per trading day by its cron or by the arc, so its single key
    is bounded by the thing that starts it, while nothing bounds how often an
    on-demand row is invoked. There is no allowlist of jobs exempt from this
    — a new on-demand row joins the domain the moment it is added to
    `components.yaml`, which is what `alpha-engine-config-I10969`'s bare
    `{"deploy"}` literal is the counter-example to.

    **`no data` is not a pass.** A prefix that cannot be listed raises
    through :class:`StoreAccessError`: a finding here is only honest over a
    window in which the store was fully readable, and an empty listing taken
    from a denial would report "nothing overwrites anything" about a store
    nobody could read.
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

    `unmeasurable`, not OK and not BREACH, and that is the whole point. A key
    N runs overwrite does not tell us that anything went wrong — it tells us
    the record cannot answer the question, which is its own state and is
    never folded into green (`observability-policy` §8.3; the status value is
    the arena's own lowercase spelling, forwarded by the manifest schema's
    closed `metricRecord.status` enum, exactly as
    `crucible.release_lock_sweep.release_lock_metric` uses it).

    It is deliberately NOT a page. The condition is standing rather than
    eventful — it holds for as long as those jobs pass no discriminator — and
    a nightly page for a condition nobody can clear tonight is how a channel
    gets muted. It renders on the console as `unmeasurable` every night until
    the producers are discriminated.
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
    """The domain of :func:`indistinguishable_invocation_findings`, derived.

    Exposed so the metric's ``n_samples`` is the number of rows really
    graded rather than a constant that keeps reading as coverage after the
    registry grows — a component emitting nothing is not healthy, it is
    unobserved.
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
    """Page for every ON-DEMAND dispatch whose manifest never appeared.

    `alpha-engine-config-I10134`. This is the third *input* to the absence
    condition, not a third page condition (§4.6's two conditions stand): a
    dispatch record older than :data:`DISPATCH_ABSENCE_HORIZON` with no
    manifest at its expected key is exactly the ABSENCE condition
    (:func:`evaluate_absence`) applied to a job `components.yaml` cannot
    grade at all, because an on-demand job (`data.heal`: `deadline: null`)
    carries no schedule and no deadline for that function to read.

    Every dispatch made by the v2 dispatcher writes a record at
    `runs/_dispatch/{job}/{dispatch_id}.json` before `RunInstances` returns
    (`crucible.keys.dispatch_key`) — job, args, instance id, requester,
    dispatch time. This function lists every one of them, resolves the
    trading day THAT DISPATCH'S RUN will bind to
    (:func:`_dispatch_target_trading_day`), and pages when no manifest THIS
    DISPATCH wrote is there past the horizon.

    **Identity, not existence** (`alpha-engine-config-I10981`). The clearing
    predicate used to be the mere existence of a manifest key, and an
    undiscriminated job's key is reused by every run for the same trading
    day — so a re-dispatch over a range that was healed before was cleared by
    the PREVIOUS run's `status: ok` manifest, and a chunk that died four
    minutes in was invisible at precisely the artifact anyone would check.
    :func:`_manifest_clears_dispatch` is the predicate now, and it has three
    outcomes rather than two: a manifest that predates the dispatch pages,
    and a manifest that cannot be read pages, because only evidence of THIS
    run is a clear.

    **Bounded by the same catch-up window as everything else.** A record
    older than :data:`CATCH_UP_TRADING_DAYS` trading days is not graded: a
    dispatch record is written once and never rewritten, so an unbounded scan
    grows for the life of the store and one dispatch that genuinely never
    landed is re-evaluated every night forever. The manifest is the durable
    record; this is the sweep's short-lived proof-of-request.

    A dispatch inside the horizon is not yet due and is silently skipped —
    the same "only past deadlines are evaluated" rule :func:`evaluate_absence`
    states for scheduled jobs, so a box mid-run does not page for being slow.
    **Unless the box has recorded its own end** (`alpha-engine-config-I11032`,
    :func:`_dispatch_has_ended`): a dispatch with an exit record is not
    mid-run, so it is graded at once whatever its age.

    Grouped by :func:`cause_key` exactly like a scheduled absence: an
    on-demand dispatch that never lands and a scheduled job absent on the
    same trading day share `cause_key` `"absence:{trading_day}"`, so an
    operator reading one incident sees both — the point of §9.3's "one page
    naming every member", not two pages for one bad day.

    ``access_faults``: the same split :func:`evaluate_absence` uses — pass a
    list to keep evaluating past an unreadable prefix and let the caller
    raise after paging what it found; leave it ``None`` for the loud default.

    **The page says WHY, from evidence that still exists**
    (`alpha-engine-config-I10149` part B, repaired by `-I11049`/`-I11050`).
    `_classify_dispatch_absence` walks a three-rung ladder — the box's own
    exit record, then its CloudWatch stream, then `ec2:DescribeInstances` —
    so the page names the exit code and the failing line instead of ending
    "investigate the box directly". The EC2 rung is LAST because it is the
    one that cannot answer: measured 2026-09-18, all six instances named by
    that night's pages were already purged from `DescribeInstances`, which
    keeps a terminated instance for ~1h against this detector's 3h horizon.

    This is text added to the existing ABSENCE condition, never a third
    condition (§4.6's two stand), and it never suppresses the page: a failure
    on any rung folds into the reason rather than swallowing the page itself.
    ``describe_instance_state_reason`` and ``read_box_log_tail`` are the
    injection points for tests — leave them ``None`` for the real
    `ec2:DescribeInstances` / `logs:GetLogEvents` calls.

    **And the page grades the SET when there is one**
    (`alpha-engine-config-I11051`): a dispatch carrying `--gap` is one chunk
    of a fan-out, and :func:`_gap_fanout_detail` says how many of its
    siblings landed, so seven of eight healing stops being indistinguishable
    from eight of eight.
    """
    # `crucible.cli` imports `crucible.gate`, which imports this module — a
    # module-level import here would cycle (`alpha-engine-config-I11022`
    # residual finding). Same handler-shape source of truth the dispatch
    # script and its lockstep guard already read.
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
        # `alpha-engine-config-I9847` (wave 2): validated through
        # `DispatchRecordDocument` rather than indexed straight off the raw
        # dict — see that model's docstring. `extra="allow"` and every field
        # optional/defaulted means this only ever refuses a field present
        # with the WRONG TYPE (e.g. `args` written as a list); that used to
        # reach `args_synthetic_marker`/`_parse_dispatch_time` unnamed.
        try:
            dispatch = DispatchRecordDocument.model_validate(read.document)
        except ValidationError as exc:
            problem = f"dispatch record {key!r} does not conform: {exc}"
            if access_faults is None:
                raise StoreAccessError(problem) from exc
            access_faults.append(problem)
            continue
        args = dispatch.args
        # The dispatch record's argv is the operator statement one layer
        # above the manifest, and it is all there is: an absence page exists
        # precisely because no manifest was written to read `run_mode` off.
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
        # The same window that bounds the other two inputs (`days_to_evaluate`),
        # applied to the one input that had no bound at all. A dispatch record
        # is written once and never rewritten, so without this the set of things
        # the sweep grades grows for the life of the store and a single dispatch
        # that genuinely never landed is re-evaluated every night forever. The
        # manifest is the durable record; a dispatch record is the sweep's
        # short-lived proof-of-request, and it is answerable for it over exactly
        # the window it is answerable for everything else.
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

    `alpha-engine-config-I11032`. The exit record is written from the box's
    EXIT trap, after the job and its manifest write have both returned, so
    its presence means the run is over, not slow. That is the end condition
    the horizon only approximates. A dispatch that has one is graded on the
    first sweep after it, and :data:`DISPATCH_ABSENCE_HORIZON` governs only a
    box that recorded no end.

    Only a record that validates counts. An absent record means "no end
    recorded" and the horizon applies, as it did before. An unreadable or
    non-conforming one is a defect in the writer, and it is NOT treated as an
    end: the horizon still applies, and once the dispatch is due
    :func:`_classify_dispatch_absence` names the defect in the page. Treating
    it as an end would grade a box that may still be running.
    """
    return isinstance(_read_dispatch_exit_record(store, job, dispatch_id), DispatchExitDocument)


def _successor_dispatch_present(store: Store, job: str, dispatch_id: str) -> bool | None:
    """Does a re-dispatch record for ``dispatch_id`` exist?

    `alpha-engine-config-I11051`. A reclaimed attempt is re-launched by the
    dispatcher under `{prior}-r{n}`, and the reclaimed attempt writes NO
    manifest on the ground that the successor will. Nothing checked that the
    successor happened, so an unkept promise looked exactly like a kept one:
    measured 2026-09-15, one of eight EDGAR re-heal chunks was reclaimed, its
    re-dispatch raised inside the dispatcher Lambda, and ~7 months of
    sessions went un-re-healed for three days with no surface saying so.

    ``None`` when the store could not be asked — an unanswerable question is
    reported as unanswered, never as "no successor", which would page a kept
    re-dispatch as a broken one.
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
    """ " — chunk N of M for gap X", or "" when this dispatch is not one of a set.

    `alpha-engine-config-I11051` deliverable 4: **grade the layer, not the
    dispatch.** A `--gap` is healed by fanning it out over chunks, and seven
    of eight succeeding was indistinguishable from eight of eight on every
    surface — each chunk is its own dispatch, and a page about one box says
    nothing about the set it belongs to.

    Rendered into the EXISTING absence page rather than emitted as a new
    condition: §4.6's two conditions stand, and the page that already fires
    for the missing chunk is the right carrier for the sentence saying the
    layer is now inconsistent across that boundary.

    Silent (``""``) for anything that is not a gap fan-out, and silent when
    the store cannot be listed — the page itself is not conditional on this
    enrichment succeeding.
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
            # An unreadable sibling is not a hole in the fan-out and is not
            # this sentence's business — `evaluate_dispatch_absence` pages on
            # it in its own right, from the same read, one loop up.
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


#: How far either side of a dispatch a sibling chunk of the same `--gap` is
#: taken to belong to the same fan-out. A gap is fanned out in one burst (the
#: eight EDGAR chunks on 2026-09-15 went out over 55 seconds); a day is
#: generous headroom for a slow dispatcher without folding a LATER, separate
#: heal of the same gap into the same set.
_GAP_FANOUT_WINDOW = dt.timedelta(days=1)

#: `crucible.runner.MAX_ATTEMPTS`, restated to avoid an import cycle
#: (`crucible.runner` imports this module). The lockstep is asserted by
#: `tests/test_cli_and_alerts.py`, never left to two constants agreeing.
MAX_DISPATCH_ATTEMPTS = 2


#: `alpha-engine-config-I11050`: lifted to `crucible.dispatch_argv` on its
#: second adoption (`policy-shared-code`) — `crucible.dispatch_exit` needs the
#: SAME answer to "which manifest does this dispatch bind to" when the run
#: left no breadcrumb, and a second private copy of this derivation is exactly
#: what `alpha-engine-config-I11048` cost. Re-bound here under the private
#: names this module's callers and tests already use.
_dispatch_target_trading_day = dispatch_target_trading_day
_flag_value = flag_value


def _parse_dispatch_time(raw: Any) -> dt.datetime | None:
    """`dispatched_at_utc` as a timezone-aware datetime, or ``None`` if it
    is not one — never a raise here, since a corrupt field is exactly the
    "cannot be graded" case :func:`evaluate_dispatch_absence` folds into a
    page rather than aborting the whole sweep for one bad record."""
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
    """Page for every manifest written with `status: failed`.

    The page's reason is the manifest's `reason` VERBATIM. Re-deriving a
    cause here would let the page and the artifact disagree, and an operator
    reading two accounts of one failure has to work out which is authoritative
    before doing anything about it.

    A manifest that will not parse or will not validate is itself a failure
    page: an unreadable manifest is indistinguishable from a lie, and reading
    past it would drop the very run most likely to be broken.

    **Every day the sweep is answerable for**, not only today's — see
    :func:`days_to_evaluate`. A `status: failed` manifest written on a day
    the sweep did not run used to go unpaged forever once the trading day
    advanced past it.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    pages: list[Page] = []
    for trading_day in days_to_evaluate(store, moment):
        for name, component in sorted(reg.items()):
            if component.lifecycle != "ACTIVE":
                continue
            # A job that carries a discriminator (experiment.run/grade by
            # slot, alerts.sweep by calendar_date) can have written several
            # manifests under this trading day; each is its own writer and
            # each is checked, rather than the single bare key that used to
            # be the only place a failure could be recorded — and the only
            # one four colliding writers could share (alpha-engine-config-I9781).
            # One guarded prefix reader (`crucible.documents`), never a listing
            # parsed key by key: it keeps manifests only — `report.morning`'s
            # delivered `message.txt` is filed under its own manifest prefix
            # by design and used to page a FAILURE for a job that succeeded,
            # every night (alpha-engine-config-I9900) — and it turns a manifest
            # whose body is an array or a string into a fault instead of an
            # `AttributeError` out of the sweep (alpha-engine-config-I9931).
            listed = read_manifests_under(store, manifest_prefix(name, trading_day.isoformat()))
            if listed.listing_problem is not None:
                # Same split as the absence condition (I9960): a prefix we
                # could not LIST tells us nothing about whether a manifest
                # there says `failed`, and it must not abort the rows we can
                # still read. Carried out; raised by the caller after it has
                # paged what it observed.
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
                        # No marker: the document could not be read, so
                        # nothing declared this run synthetic. Erring toward
                        # "real" is the safe direction — the alternative is a
                        # corrupt manifest that pages with a "go back to
                        # sleep" banner on it.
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

    The ONE construction of a failure page, shared by the sweep
    (:func:`evaluate_failure`) and the at-once page a money-path job files
    on its own failure (:func:`page_failed_run`), so both derive the same
    incident identity and :func:`emit` sends it once.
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
    """Page one failed run AT ONCE, through the sweep's own page, grouping and bus.

    `alpha-engine-config-I16157`. The sweep runs at 21:00 ET, so a
    `serve.daily` that fails at 22:15 ET -- no feed for the next session --
    used to page about 23 hours later, after that session had traded without
    it. The serving job calls this on its own failure. It is not a third page
    condition: it is the FAILURE condition, evaluated for one manifest when
    that manifest is written instead of at the next sweep, and the sweep's
    later observation of the same incident advances the same bus row rather
    than sending again (:func:`emit`).

    Returns the bus keys written or advanced; ``[]`` when the manifest is
    absent or did not fail.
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


#: A failure page needs a run_id (Page.__post_init__), and a manifest that
#: will not parse has none to give. This sentinel is that fact stated, rather
#: than the check relaxed: relaxing it would let every failure page ship
#: without correlation identity, to accommodate the rarest case.
_UNPARSEABLE_RUN_ID = "0" * 26


#: `alpha-engine-config-I10636`: the bound on how far back
#: :func:`evaluate_min_active_arms` walks to find the INCIDENT's anchor day.
#: `min_active_arms` is a standing per-slot state, not a per-trading-day
#: event like absence/failure — the arena grades weekly, so a fresh
#: `trading_day` every cycle would page every week for an unchanged reading,
#: which is exactly what the issue this exists for measured against the S
#: slot. Anchoring the page's `trading_day` at the EARLIEST cycle in this
#: window that already read BELOW_FLOOR gives it the same `incident_key`
#: every later sweep would derive, so :func:`emit` advances the existing bus
#: row instead of sending again (the same "re-paging is impossible by
#: construction" property :func:`days_to_evaluate` documents for the other
#: two conditions). Bounded, not unbounded, so a slot stranded below its
#: floor for a year does not go permanently silent — it re-anchors, and
#: re-pages, on a roughly quarterly cadence instead.
MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS = 60


def _read_arena_cycle(store: Store, slot: str, day: dt.date) -> dict[str, Any] | None:
    """The `arena_cycle` document for ``slot`` on ``day``, or None if absent.

    A present-but-unreadable document is surfaced through ``read_listed_document``'s
    fault, not silently treated as absent — see :func:`evaluate_min_active_arms`.

    `alpha-engine-config-I9847` (wave 2): the document is validated through
    `crucible.models.ArenaCycleDocument` before being handed back — the same
    model `crucible.arena_io.read_arena_cycle` validates its own caller
    through — rather than trusted as a raw dict. This function's return
    shape is UNCHANGED (still the plain dict `evaluate_min_active_arms`
    already dict-indexes, per that model's own docstring on why manifest-
    and-arena-cycle consumers keep reading dicts): a cycle that fails the
    model is folded into the SAME `{"__unreadable__": ...}` sentinel a
    parse failure already used, rather than raising, because this reader
    must keep evaluating past one bad cycle the way it already does past an
    unreadable one.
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
    """``slot``'s most recent graded cycle, or None when it has none to judge.

    No cycle in the window is not a finding here: an absent scheduled job pages
    through :func:`evaluate_absence`. An unreadable one goes to ``access_faults``.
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
    """§10.1 / `alpha-engine-config-I10636`: page once per slot for a standing
    below-floor state — never once per trading day it persists.

    Reuses the FAILURE condition rather than adding a third (§4.6 admits
    exactly two): a slot below `min_active_arms` has failed to do the one
    thing an arena cycle exists to do — produce a comparison — and `job`
    names the slot (`slots.{slot}`) rather than a `components.yaml` row,
    since the finding binds to a slot, not to one scheduled job's run.

    Evaluates only the MOST RECENT `arena_cycle` per slot; the finding is a
    snapshot of current standing, not a per-day series to replay. See
    :data:`MIN_ACTIVE_ARMS_LOOKBACK_TRADING_DAYS` for why the emitted page's
    `trading_day` is the incident's anchor day rather than today's.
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

        # The incident's anchor: walk backward from the latest below-floor
        # cycle to the EARLIEST one in an unbroken below-floor streak, bounded
        # by the same lookback. The arena grades weekly (§4.4), so most
        # trading days in between carry no cycle artifact at all — those are
        # SKIPPED, not treated as a break, or the walk would stop on the very
        # first non-cycle day and anchor at `latest_day` every time, which is
        # the re-page-every-week defect this function exists to close. Only a
        # cycle that actually READ (OK, or unreadable) ends the streak.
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

    The trader follows the pointer, so this is a book traded on an arm the weekly
    run did not pick: a cycle graded again after `promote`, a pointer written past
    it, or a seated arm the register retired. Each run involved can be `ok`, so
    neither condition saw it. Reuses the FAILURE condition, like
    :func:`evaluate_min_active_arms`.

    Silent when the difference is a recorded choice (`promote` held the pointer for
    a bench, an operator revert dated the cycle day, a pointer newer than the cycle),
    when no pointer exists (the held session pages), and until `promote` finished
    `ok` on that cycle: a failed or missing `promote` pages by itself.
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


#: `alpha-engine-config-I13057`: the job whose HELD session pages, and the
#: metric that says whether it served. Stated here, not imported from
#: `crucible_trader`: the trader depends on this package, never the reverse.
TRADER_SESSION_JOB = "trader.session"
SESSION_SERVED_METRIC = "trader_session_served"


def _session_served(manifest: Mapping[str, object]) -> tuple[bool, str] | None:
    """``(served, status_reason)`` from the session's served metric, or None
    when the manifest records no such metric. A non-numeric value is read as
    not served: a flag nobody can read has not said the day was served."""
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
    """`alpha-engine-config-I13057`: page for a trading day the trader HELD.

    `crucible_trader.daily_session` records a held session (no champion, feed
    or construction input for the day) as `status: ok` with
    `trader_session_served = 0`, deliberately: a hold is not a failed run.
    That left the one shape neither condition saw. The manifest exists, so
    there is no ABSENCE; it is `ok`, so there is no FAILURE. The 2026-10-06
    hold ("no champion pointer for slot 's'") was found by a person reading
    manifests (nous-ergon-ops#1998).

    Reuses the FAILURE condition rather than adding a third (§4.6 admits
    exactly two), as :func:`evaluate_min_active_arms` does: a trading day the
    trader did not serve is a day the job failed to do the one thing it
    exists to do. The page carries the trader's own hold reason verbatim.

    A day pages only when NO `ok` manifest for it served: a re-run that
    served clears an earlier hold. A `failed` manifest is left to
    :func:`evaluate_failure`, which already pages it, and an unreadable one
    likewise. An `ok` manifest with no served metric pages too: every `ok`
    path in the trader records it, so its absence is a contract break that
    would otherwise blind this rule.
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
            # Not appended: `evaluate_failure` lists this same prefix in the
            # same sweep and carries the identical problem out through
            # `access_faults`, so the sweep still exits non-zero naming it.
            if access_faults is None:
                raise StoreAccessError(listed.listing_problem)
            continue
        # Keyed by synthetic marker (None = production), so a synthetic
        # replay's served session never clears a held production day and a
        # production page never carries a synthetic marker (Codex finding
        # 85448a6184b9fea4): each population is judged on its own manifests.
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


#: `alpha-engine-config-I13334`: the label a missing or failed order book
#: pages under, and the trader row that says whether it was written
#: (crucible-trader `crucible_trader.order_book`). NOT a runner job, like
#: :data:`BACK_OFFICE_JOB`: a page under `trader.session` itself would share an
#: incident with that job's FAILURE or HELD page on the same day, and "the
#: session did not run" and "the session ran but its book was not kept" are
#: different things to go and do.
ORDER_BOOK_JOB = "trader.order_book"
ORDER_BOOK_METRIC = "trader_order_book_written"
#: The first trading day whose served session owes an order book: the trader
#: began writing it (and the row) on the 2026-11-05 morning session, which
#: binds to 2026-11-04. A day before this has no book by design, and grading
#: it would page every served session the trader ran before the book existed.
ORDER_BOOK_REQUIRED_FROM = dt.date(2026, 11, 4)


def _order_book_reading(manifest: Mapping[str, object]) -> tuple[bool, str]:
    """``(written, reason)`` from a served session's order-book row. An absent
    row is not written: every trader release since the book existed records
    it, so its absence is a pin that lost the book, not a book that was kept."""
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
    """`alpha-engine-config-I13334`: page when a served session's order book
    was not written.

    `crucible_trader.order_book.record_order_book` never raises into the
    session, by design (a no-trade day is worse than a missing record), so a
    failed write is an `ok` manifest with `trader_order_book_written` at FAIL.
    Neither condition saw it: the manifest exists (no ABSENCE) and is `ok` (no
    FAILURE). 2026-11-04's book failed on `AccessDenied` and paged nobody.

    Reuses the FAILURE condition rather than adding a third (§4.6 admits
    exactly two), as :func:`evaluate_held_session` does. Only an `ok` manifest
    that SERVED owes a book: a failed manifest pages through
    :func:`evaluate_failure`, a held one through :func:`evaluate_held_session`,
    and no manifest through the ABSENCE condition. A day pages only when no
    served `ok` manifest for it wrote the book, judged per synthetic marker so
    a replay never clears a production day.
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
            # Not appended: `evaluate_failure` lists this same prefix in the
            # same sweep and carries the identical problem out.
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


#: `alpha-engine-config-I13129`: the job whose manifest carries the back
#: office's control readings, the label their page goes out under, and the
#: metric rows that say a control failed. Stated here, not imported from
#: `crucible_trader`, for the reason `TRADER_SESSION_JOB` gives.
TRADER_RECONCILE_JOB = "trader.reconcile"
#: NOT a runner job: a label, like :data:`SHADOW_BOOKS_JOB`. A page under
#: `trader.reconcile` itself would share an incident with that job's FAILURE
#: page on the same day, and "the broker disagrees" and "the books did not
#: tie, or a person has not decided yet" are different things to go and do.
BACK_OFFICE_JOB = "trader.back_office"
#: The dedicated row (crucible-trader step 5e): FAIL while any queue item is
#: older than the back office's age limit (3 trading days).
EXCEPTION_OVERDUE_METRIC = "exception_queue_overdue"
#: The row every trader release that files a score carries: WATCH exactly
#: while an item is overdue (crucible-trader `file_exception_score`). Read
#: only when the dedicated row is absent, so a trader PINNED before that row
#: existed still pages.
EXCEPTION_SCORE_METRIC = "exception_score_filed"
#: Every row a back-office step (crucible-trader steps 5b-5h) files, whose
#: FAIL is a back-office break that must not stay silent (I13129: "each check
#: raises a break when it fails rather than staying silent"; I13598: an
#: unfiled score paged nobody for three days). Each step reports a row and
#: none raises. `ledger_book_of_record` (step 5d) is FAIL when the ledger did
#: not post or a 1h check broke: roll-forward, completeness, break aging,
#: period lock, the daily rebuild. `month_rebuild` (5g) is FAIL when a
#: published close, statement or fee bill does not rebuild from raw. Its WATCH
#: (a gap booked to suspense) is not here: that gap is a queue item, and ages
#: there. The broker rows the same manifest carries (steps 3-5a) are NOT here:
#: a broker break fails the reconcile run itself and pages under its job, and
#: "the broker disagrees" is a different thing to go and do (see
#: :data:`BACK_OFFICE_JOB`).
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
#: How far back the sweep looks for the latest reading, and the longest run of
#: days with no reading the walk back to a failing streak's first day crosses.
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
    """Recover names omitted by the producer's five-item headline limit.

    The dated score must match this reading's day, timestamp, count and
    visible identities. Missing/unreadable/mismatched evidence never erases
    the manifest's failure: the incident records the cause of incompleteness.
    Historical readings only anchor the streak and need no score read.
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
        # A secondary evidence read failed; the primary manifest failure
        # survives and this incident explicitly records the read's cause.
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
    """The day's reading from its LATEST reconcile run that carries one, as
    ``(overdue, reason, run_id, synthetic)``; None when no run of the day does.
    Any manifest status counts: a reconcile that failed on the broker still
    filed the queue it read, and that failure pages on its own."""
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
    """`alpha-engine-config-I13129`: a back-office break pages: a queue item
    older than the age limit (3 trading days), or a failed ledger or
    month-rebuild check.

    `trader.reconcile` scores the reviewer's queue (step 5e), checks the
    ledger (5d: roll-forward, completeness, break aging, period lock, daily
    rebuild) and rebuilds a published month from raw (5g). Each reports a
    metric row and none raises, by design, so the reconcile verdict stays
    the broker's. That left failed steps silent: the manifest exists (no
    ABSENCE) and its status says nothing about them (no FAILURE). The rows
    paged nobody; :data:`BACK_OFFICE_FAIL_METRICS` lists which now do.

    Reuses the FAILURE condition rather than adding a third (§4.6 admits
    exactly two), as :func:`evaluate_held_session` does: books that do not
    tie, or a queue the back office cannot clear inside its own limit, is the
    back office failing at the one thing it exists to do. It never reads or
    changes the reconcile verdict.

    **One incident per failing streak, not one per day.** Only the latest
    reading counts, and the page's trading day is the FIRST day of the
    unbroken run of failing readings ending there, like
    :func:`evaluate_min_active_arms`. A standing backlog is one bus row and
    one page against the two-a-month ceiling, re-observed by every sweep
    until it clears; a day with no reading is skipped, never a break, because
    its absence is the reconcile's own ABSENCE page.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    component = reg.get(TRADER_RECONCILE_JOB)
    if component is None or component.lifecycle != "ACTIVE":
        return []
    day = resolve_trading_day(moment)
    faults_before = len(access_faults) if access_faults is not None else 0

    def unlistable() -> bool:
        # One fault ends the walk: what lies beyond an unread day is unknown,
        # and twenty copies of the same denial would bury the one that matters.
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
    # The bound is on a GAP of days with no reading, never on the streak's
    # length: a streak longer than the bound would otherwise re-anchor one day
    # later on every sweep and re-key its incident (Codex finding
    # 1f3925eff99ee3cb). Every failing reading resets the gap, so the walk
    # follows an unbroken streak to its first day, and it still ends once the
    # store holds no reading for the bound's span (before the first reading).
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


#: `alpha-engine-config-I12353` gap 2: the subject an absent shadow book pages
#: under. NOT a runner job and never a `components.yaml` row:
#: `crucible_trader.shadow_books_daily` writes no manifest, which is exactly
#: why nothing watched it (`crucible.models.TRADER_JOB_VALUES` says so of this
#: producer). The name only labels the page member.
SHADOW_BOOKS_JOB = "trader.shadow_books"

#: When `trader/shadow_books/{d}.json` must exist, as a :class:`Deadline`
#: resolved against the session AFTER ``d`` — so the instant is "2.5h after the
#: open of the SECOND session after d" (:func:`shadow_books_due_at`). Stated
#: in the deadline vocabulary `components.yaml` uses rather than as a bare
#: clock, so a weekend or an NYSE holiday moves it instead of paging.
#:
#: Why the second session: the producer binds to the LAST CLOSED session ``T``
#: and advances the session before it (fills at close, held through the
#: successor), and the executor box runs it at 11:00 New York time
#: (crucible-executor `alpha-engine-trader-shadow-books.timer`,
#: `TimeoutStartSec=30min`). Measured read-only 2026-11-02 over every
#: `trader/shadow_books/*.json` in the v2 store: 18 of 18 books for d landed
#: at 15:00-15:01Z on the second session after d (2026-10-01 -> 10-05,
#: 2026-10-28 -> 10-30). 12:00 ET is the timer plus its 30-minute start
#: timeout plus 30 minutes; the 21:00 ET sweep grades it the same evening.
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
    """`alpha-engine-config-I12353` gap 2: page ABSENCE for a missing shadow book.

    `crucible_trader.shadow_books_daily` is not a runner job, so it has no
    manifest and no `components.yaml` row, and :func:`evaluate_absence` cannot
    see it. A unit that died before writing `trader/shadow_books/{d}.json`
    (the 2026-10-15 shadow-books unit failed in the venv build) paged nobody,
    and the phase-4 clause that reads the books only notices days later.

    Reuses the ABSENCE condition (§4.6 admits exactly two): an artifact owed by
    a deadline does not exist. The fleet freshness registry was the other
    route, and it is not taken: its Lambda has no read on the v2 bucket, so
    that route needs an IAM widening.

    **Which days.** Every day :func:`days_to_evaluate` yields whose deadline
    (:func:`shadow_books_due_at`) has passed. A day still before it is not
    due. Weekends and NYSE holidays are never trading days, so they owe no
    book, and the deadline walks the trading calendar past them.

    **Bounded below by the producer's first observed book**, the rule
    :func:`days_to_evaluate` applies to the sweep: a day before any book was
    ever filed is a producer that had not started, not one that missed. A
    store with no book at all is the phase-4 clause
    `shadow_books_cover_every_active_arm`'s finding, not a page per day.

    Only while `trader.session` is ACTIVE: the books are the trader's, and a
    retired trader owes none. A listing that raises is an access fault,
    carried out the way :func:`evaluate_absence` carries one.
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
    """`alerts/{trading_day}/{incident_id}.json` (§9.3).

    Stays here rather than in `crucible.keys` (alpha-engine-config-I9807
    class sweep): the key is a function of `incident_id(group)`, this
    module's own derived identity for a `PageGroup` — moving `bus_key` alone
    would either duplicate that derivation in `crucible.keys` or make the
    generic key module import alert-domain logic, which is backwards.

    **One row per INCIDENT, not per observation.** §9.3 writes the shape as
    `alerts/{date}/{run_id}.json`; keying on the observation's id meant the
    nightly sweep wrote a fresh row for the same unchanged absence every
    night — three rows, three transport sends and three counts against a
    two-a-month ceiling for one absent artifact. The delta is deliberate and
    it costs nothing a reader needs: `alert_id` and every member's `run_id`
    are fields ON the row, so the join to the manifest §9.3 asks for is
    intact, while the key is now the thing the ceiling should be counting.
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

    ``sent`` records what actually happened on the transport, not what was
    intended. A row claiming delivery for a page that never left is worse
    than no row: the response plane would read it as handled.

    ``observations`` is how many sweeps have seen this incident still open.
    It is what makes one row per incident lossless: "absent since Friday,
    seen by three sweeps" is strictly more information than three rows that
    each look like a separate incident.
    """
    return {
        "schema_version": ALERT_BUS_SCHEMA_VERSION,
        "alert_id": alert_id,
        "alert_id_is_run_id": _alert_id_joins_to_a_manifest(group, alert_id),
        "condition": group.condition,
        "cause_key": group.cause_key,
        # Machine-readable half of the banner. Every downstream reader — the
        # console, `crucible.gate`'s page clauses, the response plane — can
        # now tell a deliberate exercise from an observed failure WITHOUT
        # recognising a sentinel ticker or a job name, which is the only form
        # of that test that survives the next fault being induced differently.
        "synthetic": group.synthetic,
        "trading_day": group.trading_day.isoformat(),
        "dedup_key": incident_key(group),
        "incident_key": incident_key(group),
        # `members` and `rendered` are a record of the page that WENT OUT and
        # are never rewritten; `members_now` is the latest observation. An
        # incident that grows from three arms to five is one incident, and
        # both facts are worth keeping — but not in one field, where a reader
        # could not tell which vintage they were holding.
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
    """Does ``alert_id`` actually join to a run manifest's `run_id`?

    §9.3 says the response plane reads this bus, so this is the field that
    decides whether a machine reader goes looking for a manifest. It was
    wrong in both directions at once: `bus_row` computed it as
    ``alert_id != _sweep_alert_id_marker(alert_id)`` where that helper was
    the IDENTITY function, so it was always False even for a real run id;
    and :func:`emit` then overwrote it with ``condition == "failure"``, which
    is True for a failure page whose manifest would not parse and whose
    "run id" is therefore the all-zeros sentinel joining to nothing.

    Computed once, here, from the only three facts that decide it: an
    absence has no run, a sentinel is not a run id, and the id must be one
    the group's own members carry.
    """
    if alert_id is None or group.condition != "failure":
        return False
    if alert_id == _UNPARSEABLE_RUN_ID:
        return False
    return any(member.run_id == alert_id for member in group.members)


#: Bumped from `alert_bus.v1` with the incident-keyed row: the key shape
#: changed and `first_observed_utc`, `last_observed_utc`, `observations` and
#: `incident_key` are new. A consumer pinned to v1 should see a version it
#: does not know rather than a v1-shaped row that means something else.
ALERT_BUS_SCHEMA_VERSION = "alert_bus.v2"

#: §11 risk 2 / §2 row 6: pages per month is a metric with a CEILING.
#: Exceeding it is a defect in this module — never a reason to add a
#: suppression, and this repository carries no suppression collection at all.
PAGES_PER_MONTH_CEILING = 2

#: Trading days in the window the ceiling is measured over (§4.12: every
#: window is trading days). Four trading weeks.
CEILING_WINDOW_TRADING_DAYS = 20

#: Where anything belonging to the SUPERSEDED v1 system is routed during the
#: three-week overlap (§11 risk 5). Muting at the destination rather than at
#: the producer: a mute implemented by not emitting is indistinguishable from
#: a producer that died.
#:
#: A topic NAME, and named as one. It was previously passed straight into
#: `krepis.alerts.publish(sns_topic_arn=...)`, whose resolver returns an
#: explicit value VERBATIM — so the legacy path would have handed SNS a bare
#: name where an ARN is required and taken an `InvalidParameter`. Resolved
#: through :func:`topic_arn` now, like every other topic.
#: The environment variables carrying the two topic NAMES. Distinct from the
#: `*_ARN_VAR` pair below, which carry the full ARNs the stack exports: the
#: name is what a grading assertion matches on, the ARN is what SNS is handed.
MUTED_TOPIC_VAR = "CRUCIBLE_MUTED_TOPIC"
PAGES_TOPIC_VAR = "CRUCIBLE_PAGES_TOPIC"


#: What both topic resolvers below refuse to do. Shared as a constant rather
#: than through a `_required_name(variable)` wrapper: a wrapper takes the
#: variable NAME as a parameter, which makes the required set underivable from
#: the call site, and deriving it is the whole mechanism
#: `tests/test_workflow_required_env.py` uses to catch the next extraction
#: (`alpha-engine-config-I10156`).
_REFUSING_TO_GUESS_A_TOPIC = (
    "guess a topic name rather than publishing a page to a topic nobody is watching"
)


def muted_topic() -> str:
    """The muted topic's NAME, read from the environment.

    Was a literal until Brian's 2026-09-07 ruling made the account and every
    role and topic name it reaches unpublishable in this now-public tree
    (`alpha-engine-config-I10156`). RAISES on an empty value rather than
    falling back: a page sent nowhere and a page sent to the wrong topic are
    both silent, so neither may be what an unset variable produces.
    """
    return require_env(MUTED_TOPIC_VAR, refusing_to=_REFUSING_TO_GUESS_A_TOPIC)


#: The topic v2 pages go to. Created, tagged and exported by the `crucible-v2`
#: CloudFormation stack, and the ONLY topic besides :func:`muted_topic` the
#: v2 RuntimeRole is granted `sns:Publish` on.
def pages_topic() -> str:
    """The v2 pages topic's NAME, read from the environment. See
    :func:`muted_topic` for why it is not a literal and why it raises."""
    return require_env(PAGES_TOPIC_VAR, refusing_to=_REFUSING_TO_GUESS_A_TOPIC)


#: The declared adapter's inputs (principle 8): the topic ARN is read from
#: the environment, never composed from a literal here and never left to a
#: provider default. `CRUCIBLE_PAGES_TOPIC_ARN` carries the `crucible-v2`
#: stack's `PagesTopicArn` output; a `crucible.config` setting for it is the
#: right long-term home and is tracked on alpha-engine-config-I9757.
PAGES_TOPIC_ARN_VAR = "CRUCIBLE_PAGES_TOPIC_ARN"
MUTED_TOPIC_ARN_VAR = "CRUCIBLE_MUTED_TOPIC_ARN"


class TopicUnresolvedError(RuntimeError):
    """The SNS half of a page has no topic it is allowed to publish to.

    Raised rather than falling through to `krepis.alerts`' own default. That
    default is the v1 fleet topic, which the v2 RuntimeRole is NOT granted
    — so every page's SNS half would have been `AccessDenied` on the day the
    stack was applied, while Telegram succeeded, `any_ok` stayed True and
    nothing failed loudly. A page delivered on one of its two channels, with
    no surface saying so, is the shape of failure this module exists to
    remove from everything else.
    """


def topic_arn(*, legacy: bool = False) -> str | None:
    """The SNS topic ARN this process publishes to. ONE resolution point.

    Principle 8: no topic ARN, account id or region is composed at a call
    site. The value comes from the environment — an output of the stack that
    grants the publish, so the grant and the target cannot drift apart — and
    this function is the whole adapter.

    Returns ``None`` when unset, which :func:`_krepis_publish` turns into a
    :class:`TopicUnresolvedError` at the point of a REAL send. The check is
    there rather than here so that an injected transport (the fault-injection
    suite, every unit test) needs no AWS configuration to exercise the
    grouping and bus logic, while nothing can ever reach SNS without a topic
    this deployment was actually granted.

    A value that is set but is not an ARN raises immediately: that is the
    exact defect the legacy path carried, and it is a configuration error
    everywhere, not only on the send path.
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

    **Delivery failure RAISES.** An alert that could not be sent and was
    logged instead is an outage nobody hears about, and the send path is the
    last place a silent swallow belongs. `krepis.alerts.publish` already
    raises when the alert reached nothing at all; this passes
    ``raise_on_total_failure=True`` explicitly rather than relying on the
    default, so a change to that default cannot quietly turn this into a
    logging call.

    ``legacy=True`` routes to the muted topic — the v1 system's alerts during
    the overlap. It is a parameter rather than a separate function so the
    routing decision appears at the call site in a diff.

    ``transport`` is injectable for the fault-injection suite, which asserts
    "exactly one page" against a captured transport. It defaults to the real
    one; a test double is never the default.

    ``alert_id`` is the row's correlation identity, carried here so the call
    site reads as one act. The dedup identity is deliberately NOT it: an id
    that changes per observation is exactly what stopped krepis' forever
    window from ever engaging.
    """
    publish = transport if transport is not None else _krepis_publish
    result = publish(
        group.render(),
        severity=group.severity,
        # The transport's `source` is what a subscriber filters and routes
        # on, so the synthetic-ness has to be IN it and not only in the body.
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


#: What `_transport_outcome` records as the destination when the transport
#: named none. Each is a STATE of the send, not a channel an operator reads:
#: `suppressed` is a page krepis withheld (dedup or mute), `muted` is the v1
#: overlap topic the phase-0 quieting routes to, and `sns_only` is a real
#: publish to the pages topic whose Telegram leg was not reached.
DESTINATION_SUPPRESSED = "suppressed"
DESTINATION_MUTED = "muted"
DESTINATION_SNS_ONLY = "sns_only"

#: Destinations that are NOT the operator-facing paging channel, named here
#: rather than restated by each reader. A row carrying one of these is a page
#: that either never left or left down the muted v1 overlap path — in both
#: cases nobody on the real channel heard it, which is precisely what a gate
#: clause asking "does this condition route to the real channel" must refuse
#: to count. `sns_only` is deliberately NOT in this set: the pages topic IS a
#: real channel, and a publish to it that skipped Telegram is a delivery on
#: one declared leg, not a non-delivery.
NON_OPERATOR_DESTINATIONS: frozenset[str] = frozenset({DESTINATION_SUPPRESSED, DESTINATION_MUTED})


def _transport_outcome(result: Any, *, legacy: bool) -> tuple[bool, str]:
    """What the transport ACTUALLY did — never what was asked of it.

    `PublishResult.any_ok` is True on a DEDUP-SUPPRESSED and on a MUTED
    publish, by krepis' own documented contract: the alert is "logically in
    the operator's hands" by virtue of an earlier send. That is a reasonable
    thing for a Bash caller's `|| echo failed` to want and a false thing to
    write into `sent`, whose docstring says it records what happened on the
    transport and whose reader is the response plane. Both suppression flags
    are subtracted here.

    There is no optimistic default left. `sent` used to be
    ``bool(getattr(result, "any_ok", True))`` — a transport whose result did
    not answer the question was recorded as having delivered.

    ``dedup_skipped`` and ``muted`` are read with ``False`` defaults, and
    that is the one accommodation: they are fields of krepis'
    `PublishResult` (defaulting to False there) and a test double that omits
    them is asserting no suppression occurred. FAILURE MODE SWALLOWED: a
    double that suppresses a send without setting either flag would still be
    recorded as delivered. RECORDING SURFACE: the bus row's `sent` field,
    and `tests/test_alerts_grouping.py::TestDeliveryHonesty`, which drives
    the real flags. Closing it fully needs `tests/conftest.py`'s
    `CapturingTransport` to set `dedup_skipped` on its own dedup branch —
    named in the PR body, not this agent's file to change.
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
    # krepis names it `telegram_destination` and leaves it None when the
    # Telegram leg was not reached; the previous `getattr(result,
    # "destination", ...)` read an attribute `PublishResult` has never had,
    # so every real bus row recorded the literal default rather than a
    # destination. Both names are read, in the order of authority.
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
    """The real transport, imported at call time.

    Lazy because `crucible --help`, the tests and every laptop run import
    this module, and none of them should pull an SNS client onto the import
    path.

    Refuses a publish with no topic. `krepis.alerts._resolve_sns_topic_arn`
    composes the v1 fleet topic when it is handed None, and the v2
    RuntimeRole holds no grant on that topic — the publish would be
    AccessDenied, Telegram would succeed, `any_ok` would be True, and the
    only symptom would be an SNS subscriber that never heard from v2.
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
    """Send each INCIDENT once and write its bus row. Returns the bus keys.

    The bus row is written **after** the send and records the send's real
    outcome. Writing it first would produce a durable claim about something
    that had not happened yet, and the response plane reads the bus.

    **An incident whose row already exists is not sent again.** §2 row 6 is
    "alerts only when wrong", and a persistent, unchanged wrongness is one
    wrongness: the nightly sweep re-observing Friday's missing artifact on
    Saturday and again on Sunday is one incident, not three. The suppression
    is not silence — the existing row's `observations` and
    `last_observed_utc` advance, so "still open, seen by three sweeps" is
    readable from the artifact, and the incident is counted once against the
    ceiling instead of once per sweep execution. The one exception is a
    back-office incident that GAINS a member (:func:`_back_office_gain`): the
    gain is sent as an update to the same incident, and no second row is
    written.

    Suppressing HERE rather than relying on the transport's dedup marker is
    deliberate: the marker lives in another bucket and its absence is
    invisible from these artifacts, while this store is the thing principle 1
    says the account must be reconstructible from. The transport's own
    `dedup_key` is still passed, as a second line.

    ``sweep_run_id`` may be None for an observer that has no run of its own;
    the row then records `alert_id: null` rather than a fabricated id.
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
        # `alpha-engine-config-I10366`, Brian's 2026-09-09 ruling (b): a
        # DELIBERATE exercise does not wake a human. It is the same
        # `legacy=True` path the v1 overlap already uses — the muted topic is
        # env-declared (`CRUCIBLE_MUTED_TOPIC_ARN`), the v2 RuntimeRole is
        # already granted `sns:Publish` on it, and it carries zero
        # subscriptions, so the message is a durable record with no delivery.
        #
        # This is a DELIVERY decision and nothing else (observability-policy
        # §7.2a). Below this line the bus row is written exactly as it is for
        # a real page, with `synthetic` and the real `destination` on it; the
        # console reads that row; the ceiling metric and the gate can still
        # count every synthetic page there has ever been. Nothing is dropped
        # and no suppression collection exists.
        #
        # Dated, not flagged: see `crucible.synthetic
        # .SYNTHETIC_ROUTING_ACTIVE_FROM` for the four phase-2 clauses this
        # must not move before 2026-09-20 and why a label would not have
        # guaranteed it.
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
    """The correlation id the row carries.

    A failure group's is the failed run's id — that is the join §9.3 wants.
    The all-zeros sentinel is explicitly NOT used: it joins to nothing, and a
    row whose `alert_id` is a plausible-looking id that resolves to no
    manifest costs a reader more than a row that names the sweep that saw it.
    """
    first = group.members[0]
    if group.condition == "failure" and first.run_id and first.run_id != _UNPARSEABLE_RUN_ID:
        return first.run_id
    return sweep_run_id


def _record_reobservation(store: Store, key: str, group: PageGroup, stamp: str) -> None:
    """Advance an open incident's row instead of paging for it again.

    `sent`, `destination`, `alert_id` and `members` describe the first
    delivery and are left alone. `members_now`, `observations` and
    `last_observed_utc` are the current picture. For back-office incidents,
    the console-bound `rendered` becomes an explicitly captioned observation;
    `rendered_initial` preserves the original delivery text. Other jobs keep
    their existing rendered-message behavior.

    Conditional on the row's version. This is one key written by more than
    one execution — the fleet's last-writer-wins class — and a blind
    overwrite here would let a concurrent sweep drop an observation. A lost
    conditional write RAISES (:class:`crucible.store.PointerConflictError`)
    rather than retrying: two sweeps racing on one incident is itself a fact
    an operator should see.
    """
    expected = store.etag(key)
    # The STRICT face of the one reader: this is a writer about to swap a row
    # it has just read, and a bus row that is not an object is a reason to
    # stop the sweep with the cause named, never a fault row to publish.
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
        # The console binds to rendered, not members_now. Preserve the
        # original delivery text while making every later observation
        # visible, explicitly distinguished from a delivery receipt.
        row.setdefault("rendered_initial", row["rendered"])
        row["rendered"] = "Current observation (not a delivery receipt):\n" + group.render()
    store.compare_and_swap(key, expected, _dump_row(row))


#: One overdue queue item as the producer names it in a reason:
#: ``<proposal_id> (<trading_day>, <age> trading days)``. The age is left out
#: of the identity on purpose: it grows every trading day for the same item.
_OVERDUE_ITEM = re.compile(r"([^\s;:,()]+) \((\d{4}-\d{2}-\d{2}), \d+ trading days\)")
#: The overdue count: the dedicated row's ``<n> back-office queue items`` or
#: the legacy score row's ``<n> overdue``.
_OVERDUE_COUNT = re.compile(r"(\d+) (?:back-office queue items|overdue)\b")


def _back_office_facts(members: Iterable[tuple[str, str]]) -> tuple[frozenset[str], int]:
    """What a standing back-office incident is ABOUT, from its members'
    ``(job, reason)``: the failing steps, the named overdue items, and the
    overdue count. Dates, ages and wording that change for the same backlog
    every trading day are not facts, so re-reading an unchanged queue on a
    later day reads the same facts."""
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

    This optional, additive bus field is only dedup memory, never a claim
    that its members are still overdue. Older rows bootstrap from members_now.
    An incomplete evidence read remains visible there, without making the
    subsequent restoration of the same identities look like a gain.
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
        # Pre-upgrade rows have no extra memory; their original delivery
        # still records identities that must not be reported as new again.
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
    # Steps still come from the latest observation. Only unavailable queue
    # identities and their count need the last complete reading.
    return facts | frozenset(f for f in old if f.startswith("item:")), max(count, old_count)


def _back_office_gain(store: Store, key: str, group: PageGroup) -> str | None:
    """`alpha-engine-config-I13598`: the update key when a standing back-office
    incident GAINED a member since the last sweep (a newly failing step, a
    newly named overdue item, or a larger overdue count), else None.

    One incident per streak stays the rule; a gain is a visible update to it,
    never a second incident, and the transport dedups the update on the facts
    it carries, so a later sweep that reads the same facts sends nothing."""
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
    """How many INCIDENTS were paged over the trailing window.

    Three properties, and the ceiling means nothing without all three:

    * **Groups, not members** — five arms failing on one data outage is one
      page (§9.3), and counting members would read a single bad Saturday as
      five incidents against a two-a-month target.
    * **Incidents, not observations** — one bus row per incident, advanced
      rather than re-created by each later sweep that still sees it. The row
      shape used to be per-observation, so this number counted SWEEP CADENCE:
      one absent Friday artifact read as 1 on Friday night, 2 on Saturday and
      3 — a BREACH — on Sunday, without anything new having gone wrong.
    * **Counted from the bus**, not from an in-process counter, so it is
      reconstructible from artifacts by someone who was not here (principle
      1).

    The counting itself is :func:`pages_in_range`; this function only decides
    which trading days the trailing window covers.

    ``exclude_synthetic`` defaults to
    :func:`crucible.synthetic.synthetic_routing_active` evaluated at ``now``,
    so the `pages_per_20_trading_days` metric and
    `crucible.gate._clause_pages_within_ceiling` move together on the same day
    under the same rule. Two readings of one ceiling that could disagree is
    the second-contract defect `pages_in_range` was extracted to end.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    end = resolve_trading_day(moment)
    start = end
    # `window_trading_days` days INCLUSIVE of `end`, so the walk back takes
    # one step fewer than the count: `pages_in_range` is closed on both ends
    # (see its docstring for why one boundary rule, not two).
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
    """Every bus row keyed on a day in ``start..end``, INCLUSIVE of both ends.

    **The one implementation of "pages over a span".** `crucible.gate`'s
    phase-2 ceiling clause grades the same bus against the same ceiling; when
    it carried its own copy the two disagreed at the first day of the window
    (`start <= day` here against `start < day` there), so the gate and the
    `pages_per_20_trading_days` metric could report different counts for the
    same bus. A second copy of a reading is a second contract.

    Closed on both ends because that is what every caller means by "over the
    window": `pages_in_window` subtracts one from its walk-back to keep
    counting exactly ``window_trading_days`` sessions, and the gate passes the
    first and last day of its window as written.

    Keys are parsed through :func:`crucible.keys.parse_bus_key`, never by
    positional index or an arity restated as an integer.

    ``exclude_synthetic`` drops the rows a DELIBERATE exercise wrote — Brian's
    2026-09-09 ruling (`alpha-engine-config-I10366` (b)): a chaos probe must
    not spend a production alert budget of two pages a month. It defaults to
    :func:`crucible.synthetic.synthetic_routing_active` for today, which is
    False until :data:`crucible.synthetic.SYNTHETIC_ROUTING_ACTIVE_FROM`; pass
    it explicitly to grade a store either way.

    **The test is the row's own `synthetic` field** — the one
    `crucible.synthetic` derives from `run_mode` and
    `fault_capability_class` on the invocation — never a second derivation
    here from a job name, a reason string or a destination. A second
    derivation is a second contract, and this one would be the contract that
    decides whether an incident counts.

    FAILURE MODE SWALLOWED: none. A row that cannot be read, is not an object,
    or carries no `synthetic` field is **counted**, exactly as it is today.
    Erring toward "this was real" is the only safe direction for a ceiling —
    the alternative is an unreadable row quietly leaving the alert budget.
    RECORDING SURFACE: the returned key list itself (the clause names its
    evidence keys), and the row is a durable artifact either way.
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
    """Did a DELIBERATE exercise write this bus row?

    Read from the row, tolerantly, in the direction that keeps a page in the
    ceiling: anything this cannot positively establish as synthetic is real.
    See :func:`pages_in_range` for why that direction and not the other.
    """
    read = read_listed_document(store, key)
    document = read.document
    if not isinstance(document, dict):
        return False
    return bool(document.get("synthetic"))


def ceiling_metric(count: int, *, now: dt.datetime) -> dict[str, Any]:
    """Pages-per-window as a MetricRecord with its ceiling as the baseline.

    `status` is BREACH rather than a soft word when the ceiling is exceeded:
    §11 risk 2 sets the target at two pages a month, and a number over target
    that renders as "watch" is a target nobody is held to.
    """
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


#: The heartbeat's reading of who would actually receive a page
#: (alpha-engine-config-I10024). Filed on `runs/heartbeat/{day}/run.json`.
SUBSCRIBERS_METRIC = "pages_topic_confirmed_subscribers"

#: The literal SNS returns as `SubscriptionArn` for a leg nobody has confirmed.
#: Not a real ARN, and the only way the API says "pending".
PENDING_CONFIRMATION = "PendingConfirmation"

#: A Lambda leg is a machine reader (the Telegram backstop forwarder), not a
#: human one. Everything else — email, sms, https — is a leg a person reads.
_MACHINE_PROTOCOLS = frozenset({"lambda", "sqs", "firehose", "application"})


@dataclass(frozen=True)
class SubscriberReading:
    """Who is subscribed to the pages topic, by leg, as SNS reports it.

    ``confirmed_human_legs`` and ``pending_legs`` hold PROTOCOL names so the
    metric can say "email pending" rather than a count a reader has to go
    and resolve. No endpoint addresses are kept: an email address is not a
    fact a manifest needs.
    """

    topic: str
    confirmed_human_legs: tuple[str, ...]
    pending_legs: tuple[str, ...]
    lambda_legs: int

    @property
    def met(self) -> bool:
        """At least one confirmed human leg AND the machine leg.

        Both, deliberately. The Lambda leg alone proves a page reaches a
        forwarder; the human leg alone proves it reaches a person only while
        the forwarder is the thing that noticed the forwarder died.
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
    """Read every subscription on ``topic`` and sort it into legs.

    Raises whatever the client raises. A denied `ListSubscriptionsByTopic` is
    a fact about OUR grant, and the caller (:func:`heartbeat`) records it as
    an access fault and fails the run after the heartbeat message is sent —
    the same shape as an unlistable manifest prefix (I9960). It is never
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

    Not a third page condition. It is the number that distinguishes "nothing
    was wrong this week" from "the thing that notices was dead this week", and
    its ABSENCE is what surfaces — to the operator, because the machine that
    would notice is the machine that would be dead.

    It is delivered on the same transport as a page ON PURPOSE. A heartbeat
    carried by a healthy second channel would prove that channel alive and say
    nothing about the one the pages use — which is the failure it exists to
    detect, dressed as its own detector. Since `alpha-engine-config-I10593`
    (Brian, 2026-09-29) the `info` form skips krepis' Telegram leg for the
    console (this run's manifest); it still publishes to the pages SNS topic,
    and the `error` form still reaches the operator chat.

    **And it evaluates the rows that declare IT as their watcher.**
    `components.yaml` gives `alerts.sweep` `absence_watched_by: heartbeat` —
    the one row the sweep cannot honestly watch, because a sweep that never
    ran cannot report itself missing. That declaration was a claim and not a
    mechanism: this function read the sweep's manifests nowhere, so the row
    rendered as covered while a sweep that stopped running was noticed by
    nobody. It now runs the same absence condition over its own rows, through
    the same :func:`evaluate_absence` — one implementation, selected by the
    declared watcher — and a finding is a real page with a real bus row,
    counted against the same ceiling. A dead sweep is an incident, not a
    footnote in an info-severity message.

    ``run_id`` is this heartbeat's own run id, carried onto any bus row it
    writes. Absent, the row records `alert_id: null`: an absence page has no
    run to join to anyway, and inventing an id would be worse than saying
    there is none.

    ``dry_run=True`` evaluates the same watched-absence condition and
    computes the same summary, but never calls :func:`emit` (no bus row, no
    page for a genuine watched absence) and never calls the final `publish`
    below (no heartbeat message sent at all) — alpha-engine-config-I9922
    R2-1: a dry-run heartbeat that still messaged the real channel would be a
    worse defect than the store-write bug this closes, since a message send
    is not something the store guard (`crucible.store.read_only`) can see or
    refuse.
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
    # After emit, so a sweep-absence raised by THIS run is inside the number
    # the same run reports. A count taken first would publish a heartbeat
    # whose own finding was missing from its own metric.
    pages = pages_in_window(store, now=moment)
    runs_ok, runs_failed, spend = _week_summary(store, trading_day)
    unwatched = sorted({page.job for page in watched})
    # Who would receive the page this heartbeat is about to send
    # (alpha-engine-config-I10024). Read-only, so it runs under `dry_run`
    # too. With no topic configured there is nothing to list: the row reads
    # `unmeasurable` naming the variable, and on a real box the publish
    # below refuses for the same reason. A DENIED list is recorded as an
    # access fault and raised after the heartbeat is sent — the reading's
    # absence must never look like a confirmed subscriber.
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
    # The two spend ledgers this week's runs wrote must agree
    # (`alpha-engine-config-I9986` deliverable 2). Read-only against the
    # sink, so it runs under `dry_run` too; a mismatch FAILS this run after
    # the proof of life is sent (below), because "the ledgers diverged" is a
    # failed run and not a footnote.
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
        # Said on the channel that still works (the Lambda leg forwards to
        # Telegram even when the human leg is gone), because the row on the
        # manifest is read by a console and this is read by a person.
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
            # `alpha-engine-config-I10593`, Brian's ruling 2026-09-29: the
            # `info` proof of life goes to the console (this run's manifest)
            # and SNS, not Telegram. The `error` form still reaches the
            # operator chat, because each of its causes is a real finding.
            destination=DESTINATION_OPERATOR_CHAT
            if severity == "error"
            else DESTINATION_CONSOLE_ONLY,
            console_artifact=surface,
            dedup_key=f"heartbeat:{trading_day.isoformat()}",
            dedup_window_min=None,
            sns_topic_arn=topic_arn(),
            raise_on_total_failure=True,
        )
    # After the heartbeat has been SENT: a pass that could not list a prefix
    # still owes the operator the proof that the alerting path is alive, and
    # then fails loudly naming what it could not read (I9960).
    _raise_on_access_faults(access_faults)
    if ledgers_diverged:
        # alpha-engine-config-I9986: "a discrepancy is a failed run, not a
        # note". After the send, like an access fault: the operator still
        # gets the proof of life, and then the manifest reads `failed` with
        # the divergence as its reason and the failure condition pages.
        from crucible.llm import CostSinkReconciliationError  # noqa: PLC0415 - lazy

        raise CostSinkReconciliationError(str(cost_reconciliation["status_reason"]))
    # Always carried, not only under `dry_run`: the caller's own print (under
    # `--dry-run`, `heartbeat_handler`) needs the exact text that either was,
    # or would have been, sent — one string, not two call sites composing it
    # differently.
    summary["message"] = message
    return summary


def _week_summary(store: Store, trading_day: dt.date) -> tuple[int, int, float]:
    """Runs ok, runs failed and spend over the trailing trading week.

    Reads the manifests, not a rollup. A rollup would be a second place the
    same facts live, and the week's manifests are already the durable record
    the console renders from.
    """
    documents, unreadable = _week_manifests(store, trading_day)
    ok = sum(1 for m in documents if m.get("status") == "ok")
    failed = unreadable + sum(1 for m in documents if m.get("status") != "ok")
    spend = sum(float(m.get("cost_usd", 0.0)) for m in documents)
    return ok, failed, spend


def _week_manifests(store: Store, trading_day: dt.date) -> tuple[list[dict[str, Any]], int]:
    """Every readable manifest of the trailing trading week, and the count of
    keys under a manifest prefix that could not be read as one.

    The one walk both :func:`_week_summary` and the cost reconciliation
    (`alpha-engine-config-I9986`) share, so the runs the heartbeat counts and
    the runs it reconciles are the same set by construction.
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
            # A trading-day segment that fails ISO parsing means this key
            # was never written by crucible.keys.manifest_key — but it still
            # sits under a real job/day prefix and still cost something, so
            # counting it failed (matching the manifest-read failure below)
            # keeps this summary from reading healthier than reality the
            # worse the store gets; a silent `continue` here would have done
            # exactly that.
            unreadable += 1
            continue
        read = read_listed_document(store, key)
        if read.problem is not None or read.document is None:
            # Counted as failed, never skipped: an unreadable manifest is the
            # run most likely to be broken, and dropping it from the summary
            # would make the heartbeat read healthier the worse things got.
            # Through the one guarded reader, so an array-bodied manifest is
            # counted here rather than raising `AttributeError` two lines
            # down (alpha-engine-config-I9931).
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

    The sink's location arrives from the environment under the names
    `krepis.cost_sink` itself reads (`BUCKET_ENV_VAR`, `PREFIX_ENV_VAR`) —
    never a literal here (this tree is public). Neither set: `unmeasurable`
    naming both variables, which is the laptop and the pre-I9972 box.
    Exactly one set: the half-configured state `krepis.cost_sink.
    default_sink_from_env` refuses (I5206) — recorded as an access fault so
    the run fails after the heartbeat is sent, and `unmeasurable` on the
    row. Both set: the reconciliation runs; a denied or unreadable sink is an
    access fault the same way.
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

    The whole alerting pass, in one function, so "what does the alerter do"
    has one answer and the fault-injection suite has one thing to call.

    ``dry_run=True`` evaluates and groups exactly as a real sweep would —
    both conditions are pure reads — but never calls :func:`emit`: no page is
    sent and no bus row is written (alpha-engine-config-I9922 R2-1).
    `pages_emitted` and `bus_keys` read as `0`/`()` on this path (nothing was
    emitted, by definition); `incidents_open` and `members` are the real
    counts, since both come from evaluating and reading the bus, not from
    writing to it.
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
    # Read before emitting: `pages_emitted` is what this run actually SENT,
    # not how many incidents it saw. A run that re-observed three open
    # incidents and paged for none of them reporting "3 pages emitted" is the
    # same false claim the bus rows used to make, one layer up.
    already_open = {bus_key(gp) for gp in groups if store.exists(bus_key(gp))}
    keys = emit(store, groups, sweep_run_id=sweep_run_id, transport=transport, now=moment)
    # AFTER emit, deliberately. Everything this pass could observe has now
    # been paged; what it could not observe is a failure of this job, and it
    # exits non-zero through `run_job`'s `try/finally` with the prefixes
    # named in its own manifest (alpha-engine-config-I9960).
    _raise_on_access_faults(access_faults)
    count = pages_in_window(store, now=moment)
    return {
        "pages_emitted": len([k for k in keys if k not in already_open]),
        "incidents_open": len(groups),
        "members": len(pages),
        "bus_keys": keys,
        "metric": ceiling_metric(count, now=moment),
    }
