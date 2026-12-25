"""Build the console page's data, then render it.

:func:`build_page` produces a plain dict that a test can assert on and an agent can read,
and :func:`render_html` turns that into the page and computes no numbers of its own.
"""

from __future__ import annotations

import datetime as dt
import html
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TypedDict, cast, get_args

from krepis.metrics import StatusLiteral
from pydantic import ValidationError

from crucible.calendar import previous_trading_day, resolve_trading_day
from crucible.components import Component, load_registry
from crucible.console.classify import STATES, Classification, classify
from crucible.documents import (
    DocumentRead,
    read_listed_document,
    read_manifests_under,
    read_store_document,
)
from crucible.gate import LADDER_KEY, LADDER_SCHEMA_VERSION, LADDER_STATES, PHASES
from crucible.gate import validate_ladder_document as _validate_ladder_document
from crucible.keys import (
    CONSOLE_JSON_KEY,
    CONSOLE_KEY,
    RUNS_ROOT,
    attribution_key,
    champion_key,
    is_manifest_key,
    parse_manifest_key,
    runs_prefix,
)
from crucible.manifest import manifest_prefix
from crucible.models import ChampionPointerDocument
from crucible.slots import SLOTS, dispatchable_slots
from crucible.store import Store
from crucible.weekly import ARC_SLOT_JOBS

__all__ = [
    "ATTRIBUTION_STATUSES",
    "classify_registry",
    "CONSOLE_KEY",
    "LADDER_KEY",
    "ConsolePage",
    "STATUS_COLORS",
    "build_page",
    "render_html",
    "write_page",
]

#: The phase whose work introduced the closed status vocabulary guarded below. Derived so
#: that the message cannot go stale (`alpha-engine-config-I9839`).
_C14_PHASE = next(p for p in PHASES if p.id == "phase1")


class _ManifestMetric(TypedDict, total=False):
    status: str


class _RunManifest(TypedDict, total=False):
    """The run-manifest fields this page reads, as `run_manifest` declares them."""

    status: str
    cost_usd: float
    attempts: list[object] | None
    metrics: list[_ManifestMetric]


def _run_manifest(document: Mapping[str, object]) -> _RunManifest:
    # JSON boundary: the reader guarantees an object and nothing more. The fields are unchecked,
    # and a malformed one fails where it is used.
    return cast("_RunManifest", document)


class ComponentRow(TypedDict):
    """One row of the page's component table (:func:`_row`)."""

    component: str
    state: str
    reason: str
    lifecycle: str
    schedule: str | None
    deadline: str | None
    absence_watched_by: str
    console_surface: str
    log_location: str
    run_id: str | None
    trading_day: str | None
    cost_usd: float | None
    attempts: int | None


class _PhaseLadderRow(TypedDict):
    """The `phase_ladder.v1` row fields this page renders."""

    phase: str
    title: str
    state: str
    detail: str
    tracker: str
    tracker_url: str
    clauses_met: int | None
    clauses_total: int | None
    read_on: str | None


class _PhaseLadder(TypedDict, total=False):
    """The `phase_ladder.v1` fields this page renders."""

    trading_day: str
    current_phase: str
    phases_total: int
    phases_met: int
    unmeasured: int
    out_of_order: list[str]
    phases: list[_PhaseLadderRow]


@dataclass
class ConsolePage:
    """Everything the page shows, as data.

    ``unreported`` is §8.4's transparency-gap count, whose objective is zero: components
    classified `UNREPORTED` *and* every single metric, on any row, whose own status is
    `UNREPORTED`.
    """

    trading_day: str
    generated_utc: str
    rows: list[ComponentRow] = field(default_factory=list)
    #: Every artifact this page tried to read and could not, as `{"key": ..., "fault": ...}`. One
    #: unreadable artifact must never stop the page (`alpha-engine-config-I9900`).
    unreadable: list[dict[str, str]] = field(default_factory=list)
    #: The plan §6 phase ladder as READ from `gates/ladder.json`, never computed here: this
    #: process lacks the environment the gates are measured in (`alpha-engine-config-I10575`).
    #: Empty when it is unreadable, invalid or older than this page's trading day.
    phase_ladder: dict[str, object] = field(default_factory=dict)
    #: Why ``phase_ladder`` is empty, naming the key and the cause; None when the ladder read.
    phase_ladder_fault: str | None = None
    attribution: list[dict[str, object]] = field(default_factory=list)
    #: The champion pointer document per slot, or None when none was written OR it could not be
    #: read. ``champion_faults`` says which.
    champions: dict[str, dict[str, object] | None] = field(default_factory=dict)
    #: `{slot: fault}` for every pointer that is present and could not be read. Not a field inside
    #: the pointer, whose shape is the trader's contract (`alpha-engine-config-I9931`).
    champion_faults: dict[str, str] = field(default_factory=dict)
    deploys: list[dict[str, object]] = field(default_factory=list)
    week_cost_usd: float = 0.0
    unreported: int = 0
    population: int = 0

    def to_json(self) -> bytes:
        return json.dumps(self.__dict__, indent=2, sort_keys=True).encode("utf-8")


#: The ONE guarded reader every JSON read below goes through. An unguarded one once kept the
#: board and the ladder from being published for seven hours (`alpha-engine-config-I9900`).
_read = read_store_document


def _fault(read: DocumentRead, key: str) -> str | None:
    """``read``'s fault as a sentence naming ``key``, or None when it read.

    An ABSENT artifact is not a fault; the page renders absence as an answer.
    """
    if read.problem is None:
        return None
    return f"{read.problem}" if key in read.problem else f"{key}: {read.problem}"


@dataclass(frozen=True)
class ManifestRead:
    """The representative manifest for one component, or why there is none.

    ``manifest`` and ``problem`` are never both set. Both None means the component filed
    nothing for this trading day.
    """

    manifest: _RunManifest | None
    problem: str | None
    #: `{key: fault}` for every key under the prefix that could not be read. Keyed by STORE KEY so
    #: that the page can deduplicate against the week-cost roll-up, which reaches the same objects.
    faults: dict[str, str] = field(default_factory=dict)


def _read_representative_manifest(store: Store, job: str, trading_day: str) -> ManifestRead:
    """One manifest to classify ``job`` for ``trading_day`` by, from however many its writers
    produced.

    Used for every job except :data:`crucible.weekly.ARC_SLOT_JOBS`, which get one row per
    writer (:func:`_read_manifests_by_slot`).

    A `failed` manifest wins over an `ok` one, because a component is DEGRADED the moment one
    writer failed. Otherwise the last key in order is used, which is deterministic and says
    nothing about recency.

    A job may file other evidence beside its manifest, so the listing is narrowed by
    :func:`crucible.keys.is_manifest_key` first (`alpha-engine-config-I9900`). An unreadable
    manifest becomes this row's `problem`, and so does a key that vanished after it was listed.
    """
    listed = read_manifests_under(store, manifest_prefix(job, trading_day))
    if listed.listing_problem is not None:
        # "Could not ask" is not "no manifests" (`alpha-engine-config-I9960`).
        return ManifestRead(None, listed.listing_problem, {})
    candidates = [_run_manifest(document) for _key, document in listed.documents]
    faults = dict(listed.faults)
    if faults:
        # Reported even when a readable sibling exists: one corrupt writer is not a healthy
        # component.
        return ManifestRead(None, "; ".join(faults[k] for k in sorted(faults)), faults)
    if not candidates:
        return ManifestRead(None, None)
    for manifest in candidates:
        if manifest.get("status") == "failed":
            return ManifestRead(manifest, None)
    return ManifestRead(candidates[-1], None)


def _has_history(store: Store, job: str) -> bool:
    """Whether this component has ever produced a manifest: the difference between MISSED and
    NEVER_RAN.
    """
    # Every trading day, so not `manifest_prefix(job, trading_day)`.
    prefix = runs_prefix(job)
    for key in store.list_keys(prefix):
        # The predicate checks the root and the arity too (`alpha-engine-config-I9900`).
        if is_manifest_key(key):
            return True
    return False


def _discriminated_slots() -> list[str]:
    """The slots :data:`crucible.weekly.ARC_SLOT_JOBS` expand into, in `SLOTS` order.

    The same expression `crucible.weekly.arc_stages` uses, so the console's rows and the arc's
    stages cannot disagree (`alpha-engine-config-I9818`).
    """
    return [slot for slot in SLOTS if slot in dispatchable_slots()]


def _read_manifests_by_slot(
    store: Store, job: str, trading_day: str, slots: list[str]
) -> dict[str, ManifestRead]:
    """One :class:`ManifestRead` per ``slot``, never collapsed across slots: a healthy slot must
    not hide a failed one (`alpha-engine-config-I9818`).

    The worst-status rule applies WITHIN one slot only. The prefix is listed ONCE and then
    split.
    """
    listed = read_manifests_under(store, manifest_prefix(job, trading_day))
    if listed.listing_problem is not None:
        return {slot: ManifestRead(None, listed.listing_problem, {}) for slot in slots}
    docs_by_slot: dict[str, list[_RunManifest]] = {slot: [] for slot in slots}
    faults_by_slot: dict[str, dict[str, str]] = {slot: {} for slot in slots}
    for key, document in listed.documents:
        parsed = parse_manifest_key(key)
        assert parsed is not None  # `read_manifests_under` already filtered to manifest keys
        _, _, discriminator = parsed
        if discriminator in docs_by_slot:
            docs_by_slot[discriminator].append(_run_manifest(document))
        # A discriminator outside `slots` belongs to no row here.
    for key, fault in listed.faults.items():
        parsed = parse_manifest_key(key)
        assert parsed is not None
        _, _, discriminator = parsed
        if discriminator in faults_by_slot:
            faults_by_slot[discriminator][key] = fault
    reads: dict[str, ManifestRead] = {}
    for slot in slots:
        faults = faults_by_slot[slot]
        if faults:
            reads[slot] = ManifestRead(None, "; ".join(faults[k] for k in sorted(faults)), faults)
            continue
        candidates = docs_by_slot[slot]
        if not candidates:
            reads[slot] = ManifestRead(None, None)
            continue
        failed = next((m for m in candidates if m.get("status") == "failed"), None)
        reads[slot] = ManifestRead(failed if failed is not None else candidates[-1], None)
    return reads


def _has_history_by_slot(store: Store, job: str, slots: list[str]) -> dict[str, bool]:
    """Whether each slot in ``slots`` has EVER produced a manifest for ``job``, from one listing.

    Per slot, because a slot that never ran must not read MISSED when a sibling has history.
    """
    found = dict.fromkeys(slots, False)
    for key in store.list_keys(runs_prefix(job)):
        parsed = parse_manifest_key(key)
        if parsed is not None and parsed[2] in found:
            found[parsed[2]] = True
    return found


def classify_registry(
    store: Store,
    registry: dict[str, Component],
    *,
    now: dt.datetime,
    trading_day: dt.date,
    faults: dict[str, str] | None = None,
    skip: frozenset[str] = frozenset(),
) -> tuple[dict[str, Classification], dict[str, _RunManifest | None]]:
    """Classify every registry row once, and hand back the manifests too.

    Shared by the console page and the declared board, so the two cannot classify a component
    differently. Returns `(classifications, manifests)`, both covering every row not in
    ``skip``. A component with no manifest is present with `None`, never absent.

    ``skip`` names rows the caller classifies itself (`build_page` passes `ARC_SLOT_JOBS`).
    ``faults``, when given, is filled with `{store key: fault}` for every manifest that existed
    and could not be read; the classification's reason carries the fault for every caller.
    """
    classifications: dict[str, Classification] = {}
    manifests: dict[str, _RunManifest | None] = {}
    for name, component in sorted(registry.items()):
        if name in skip:
            continue
        read = _read_representative_manifest(store, name, trading_day.isoformat())
        manifests[name] = read.manifest
        if faults is not None:
            faults.update(read.faults)
        classifications[name] = classify(
            component,
            read.manifest,
            now=now,
            # An unreadable manifest still counts as history: something ran.
            history=read.manifest is not None
            or read.problem is not None
            or _has_history(store, name),
            unreadable=read.problem,
        )
    return classifications, manifests


def _read_ladder(store: Store, trading_day: dt.date) -> tuple[dict[str, object], str | None]:
    """`gates/ladder.json` as the gate publisher wrote it, or why it is unusable.

    `crucible gate --publish` is its one producer (`alpha-engine-config-I10575`). Four outcomes
    give an UNREPORTED panel instead of a ladder: **absent**, **unreadable**, **invalid**
    against `phase_ladder.v1`, and **stale**, dated EARLIER than this page's trading day.

    A ladder dated later is a current ladder on a replayed page, and is rendered. Nothing here
    evaluates a gate again.
    """
    read = _read(store, LADDER_KEY)
    if read.absent:
        return {}, (
            f"{LADDER_KEY} is absent — no gate publisher has written a ladder. "
            "`crucible gate.close` (or `crucible gate --publish`) is its one producer; "
            "the console reads it and never computes it."
        )
    if read.problem is not None or read.document is None:
        return {}, _fault(read, LADDER_KEY) or str(read.problem)
    document = read.document
    try:
        _validate_ladder_document(document)
    except ValueError as exc:
        # Not a swallow: the panel and the page's JSON carry the validator's own sentence.
        return {}, f"{LADDER_KEY} does not validate against {LADDER_SCHEMA_VERSION}: {exc}"
    published_day = document.get("trading_day")
    if not isinstance(published_day, str) or published_day < trading_day.isoformat():
        return {}, (
            f"{LADDER_KEY} is stale: it was built for trading day {published_day!r}, "
            f"before this page's {trading_day.isoformat()}. A reading from an earlier "
            "day rendered as this day's is the false-green this panel refuses."
        )
    return document, None


def build_page(
    store: Store,
    *,
    now: dt.datetime | None = None,
    registry: dict[str, Component] | None = None,
    run_days: int = 5,
) -> ConsolePage:
    """Assemble the page from the store. Reads artifacts; computes no state.

    ``run_days`` counts TRADING days (§4.12).
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    reg = registry if registry is not None else load_registry()
    trading_day = resolve_trading_day(moment)

    days = [trading_day]
    for _ in range(run_days - 1):
        days.append(previous_trading_day(days[-1]))
    day_set = {d.isoformat() for d in days}

    rows: list[ComponentRow] = []
    metric_gap = 0
    unreadable: list[dict[str, str]] = []
    manifest_faults: dict[str, str] = {}
    # `ARC_SLOT_JOBS` are classified below, one row per writer.
    classifications, manifests = classify_registry(
        store, reg, now=moment, trading_day=trading_day, faults=manifest_faults, skip=ARC_SLOT_JOBS
    )
    slot_order = _discriminated_slots()
    row_components: dict[str, Component] = {}
    for name, component in sorted(reg.items()):
        if name in ARC_SLOT_JOBS:
            slot_reads = _read_manifests_by_slot(store, name, trading_day.isoformat(), slot_order)
            history_by_slot = _has_history_by_slot(store, name, slot_order)
            for slot in slot_order:
                row_name = f"{name}[{slot}]"
                read = slot_reads[slot]
                manifests[row_name] = read.manifest
                manifest_faults.update(read.faults)
                row_components[row_name] = replace(component, name=row_name)
                classifications[row_name] = classify(
                    row_components[row_name],
                    read.manifest,
                    now=moment,
                    # An unreadable manifest still counts as history. History is scoped to THIS
                    # slot, or a sibling's would make an empty slot read MISSED instead of
                    # NEVER_RAN.
                    history=read.manifest is not None
                    or read.problem is not None
                    or history_by_slot[slot],
                    unreadable=read.problem,
                )
        else:
            row_components[name] = component

    unreadable.extend(
        {"key": key, "fault": fault} for key, fault in sorted(manifest_faults.items())
    )
    for row_name, component in sorted(row_components.items()):
        manifest = manifests[row_name]
        classification = classifications[row_name]
        rows.append(_row(component, classification, manifest))
        # Counts each UNREPORTED metric directly, because a component can be HEALTHY or DEGRADED and
        # still carry a metric that went blind.
        metric_gap += sum(
            1 for m in (manifest or {}).get("metrics", []) if m.get("status") == "UNREPORTED"
        )

    week_cost = 0.0
    deploys: list[dict[str, object]] = []
    for key in store.list_keys(RUNS_ROOT):
        parsed = parse_manifest_key(key)
        if parsed is None:
            continue
        job, trading_day_str, _discriminator = parsed
        if trading_day_str not in day_set:
            continue
        # This key came from a listing, so "gone by now" is a race to record, not an absence.
        read = read_listed_document(store, key)
        if read.problem is not None or read.document is None:
            # An unreadable manifest in the window is a hole in the week's cost, so it is named
            # instead of reading as $0. Deduplicated, because the pass above reaches the same
            # object.
            if key not in manifest_faults:
                # `read.problem` is set on every listed read that gave no document.
                unreadable.append({"key": key, "fault": _fault(read, key) or str(read.problem)})
            continue
        manifest = read.document
        cost = manifest.get("cost_usd", 0.0)
        if isinstance(cost, bool) or not isinstance(cost, int | float):
            unreadable.append(
                {"key": key, "fault": f"cost_usd is {type(cost).__name__}, not a number ({cost!r})"}
            )
        else:
            week_cost += float(cost)
        if job == "deploy":
            deploys.append(
                {
                    "trading_day": manifest.get("trading_day"),
                    "status": manifest.get("status"),
                    "release_sha": manifest.get("release_sha"),
                    "reason": manifest.get("reason"),
                    "run_id": manifest.get("run_id"),
                }
            )

    attribution_key_ = attribution_key(trading_day.isoformat())
    attribution_read = _read(store, attribution_key_)
    attribution_fault = _fault(attribution_read, attribution_key_)
    if attribution_fault is not None:
        unreadable.append({"key": attribution_key_, "fault": attribution_fault})
    attribution_rows = _attribution_rows(attribution_read, attribution_key_, unreadable)
    champions, champion_faults = _champions(store, unreadable)
    ladder, ladder_fault = _read_ladder(store, trading_day)

    return ConsolePage(
        trading_day=trading_day.isoformat(),
        generated_utc=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        rows=rows,
        attribution=attribution_rows,
        champions=champions,
        champion_faults=champion_faults,
        deploys=sorted(deploys, key=lambda d: str(d.get("trading_day"))),
        week_cost_usd=round(week_cost, 4),
        phase_ladder=ladder,
        phase_ladder_fault=ladder_fault,
        unreadable=unreadable,
        unreported=sum(1 for r in rows if r["state"] == "UNREPORTED") + metric_gap,
        population=len(rows),
    )


def _row(
    component: Component,
    classification: Classification,
    manifest: _RunManifest | None,
) -> ComponentRow:
    return {
        "component": component.name,
        "state": classification.state,
        "reason": classification.reason,
        "lifecycle": component.lifecycle,
        "schedule": component.schedule,
        "deadline": component.deadline.describe() if component.deadline else None,
        "absence_watched_by": component.absence_watched_by,
        "console_surface": component.console_surface,
        "log_location": component.log_location,
        "run_id": classification.run_id,
        "trading_day": classification.trading_day,
        "cost_usd": (manifest or {}).get("cost_usd"),
        "attempts": len((manifest or {}).get("attempts", []) or []) or None,
    }


def _attribution_rows(
    read: DocumentRead, key: str, unreadable: list[dict[str, str]]
) -> list[dict[str, object]]:
    """The attribution table's rows, or an empty table plus a named fault. `rows` must be a list."""
    if read.absent:
        return []
    problem = read.require("rows", list)
    if problem is not None:
        if not any(entry["key"] == key for entry in unreadable):
            unreadable.append({"key": key, "fault": problem})
        return []
    assert read.document is not None  # `require` returned None, so it read
    return list(read.document["rows"])


def _champions(
    store: Store, unreadable: list[dict[str, str]]
) -> tuple[dict[str, dict[str, object] | None], dict[str, str]]:
    """``(pointer per slot, fault per unreadable slot)``.

    A pointer that is present and unreadable is recorded in ``unreadable`` AND in the faults. It
    must not render as an absent one, which would say the slot has never promoted when the
    trader's read surface is broken (`alpha-engine-config-I9931`).
    """
    out: dict[str, dict[str, object] | None] = {}
    faults: dict[str, str] = {}
    for slot in ("u", "r", "m", "s"):
        key = champion_key(slot)
        read = _read(store, key)
        fault = _fault(read, key)
        if fault is None and read.document is not None:
            # A document that parses but does not conform is reported as unreadable and never
            # raised, so the other slots still render.
            try:
                ChampionPointerDocument.model_validate(read.document)
            except ValidationError as exc:
                fault = f"{key} does not conform to a champion pointer: {exc}"
        if fault is not None:
            unreadable.append({"key": key, "fault": fault})
            faults[slot] = fault
            out[slot] = None
            continue
        out[slot] = read.document if read.document else None
    return out, faults


#: `STATUS_COLORS` is the single source of every status color. The stylesheet's `.s-*` rules
#: are generated FROM it, and `_state_class` raises for a status that is not a key here, so an
#: unmeasured row can never render like a healthy one (`alpha-engine-config-I9757`).
_GREEN = "#1a7f37"
_GRAY = "#6e7781"
_AMBER = "#9a6700"
_RED = "#cf222e"
_PURPLE = "#8250df"

#: Every status an attribution row can carry: `krepis.metrics.StatusLiteral` plus the two the
#: report adds.
ATTRIBUTION_STATUSES: tuple[str, ...] = ("OK", "BREACH", *get_args(StatusLiteral))

STATUS_COLORS: dict[str, str] = {
    # The fourteen component states (`crucible.console.classify.STATES`).
    "HEALTHY": _GREEN,
    "RUNNING": _GRAY,
    "ARMED": _GRAY,
    "DEGRADED": _AMBER,
    "FAILED": _RED,
    "STALLED": _RED,
    "MISSED": _RED,
    "ABSENT": _RED,
    "UNREPORTED": _RED,
    "UNREGISTERED": _RED,
    "NEVER_RAN": _RED,
    "DISABLED": _PURPLE,
    "DEPRECATED": _PURPLE,
    "RETIRED": _PURPLE,
    # `crucible.drift.Band.status()`.
    "WATCH": _AMBER,
    # The phase ladder's states (`crucible.gate.LADDER_STATES`). `UNMEASURED` and `UNMEASURABLE`
    # are RED, not gray: a gate nobody read is unobserved. `OUT_OF_ORDER` is PURPLE because the
    # ladder itself is violated, which red would hide among ordinary unmet clauses.
    "MET": _GREEN,
    "UNMET": _AMBER,
    "UNMEASURED": _RED,
    "UNMEASURABLE": _RED,
    "OUT_OF_ORDER": _PURPLE,
    # The attribution table's own statuses. "Not measured" is as loud as "measured and bad".
    "OK": _GREEN,
    "GREEN": _GREEN,
    "RED": _RED,
    "BREACH": _RED,
    "N/A-NOT-RUN": _RED,
    "N/A-NOT-IMPL": _RED,
    "N/A-LOW-N": _RED,
    "N/A-MISSING-INPUT": _RED,
}

# Completeness guard at import time: every declared state and status has a color.
_missing = (set(STATES) | set(ATTRIBUTION_STATUSES) | set(LADDER_STATES)) - set(STATUS_COLORS)
assert not _missing, (
    f"STATUS_COLORS is missing a rule for {sorted(_missing)} — every status in "
    "classify.STATES or ATTRIBUTION_STATUSES must have a color before it can render "
    f"({_C14_PHASE.tracker}, C14)."
)

_STYLE = (
    """
:root { color-scheme: light dark; --fg:#111; --bg:#fff; --muted:#666; --line:#ddd; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8e8e8; --bg:#111; --muted:#999; --line:#333; }
}
body { font: 14px/1.5 ui-sans-serif, system-ui, sans-serif; color: var(--fg);
       background: var(--bg); margin: 0; padding: 24px; }
h1 { font-size: 20px; margin: 0 0 4px; }
h2 { font-size: 15px; margin: 28px 0 8px; }
.sub { color: var(--muted); margin: 0 0 16px; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { font-weight: 600; white-space: nowrap; }
code { font: 12px ui-monospace, monospace; }
.reason { color: var(--muted); max-width: 60ch; }
.state { font-weight: 600; white-space: nowrap; }
"""
    + "\n".join(f".s-{name} {{ color: {color}; }}" for name, color in STATUS_COLORS.items())
    + """
.gap { font-weight: 600; }
.gap-zero { color: #1a7f37; } .gap-nonzero { color: #cf222e; }
.empty { color: var(--muted); font-style: italic; }
"""
)


def _e(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _state_class(status: object) -> str:
    """The `s-{status}` class for a status, refusing one with no color."""
    if status not in STATUS_COLORS:
        raise KeyError(
            f"status {status!r} has no entry in STATUS_COLORS, so it has no "
            "stylesheet rule — register a color for it before it can render "
            f"({_C14_PHASE.tracker}, C14)."
        )
    return f"s-{_e(status)}"


def render_html(page: ConsolePage) -> str:
    """One page, no JavaScript, no polling.

    The transparency-gap count is at the top and red whenever it is non-zero.
    """
    gap_class = "gap-zero" if page.unreported == 0 else "gap-nonzero"
    unreadable_class = "gap-zero" if not page.unreadable else "gap-nonzero"
    parts = [
        "<title>Crucible v2</title>",
        f"<style>{_STYLE}</style>",
        "<h1>Crucible v2</h1>",
        f'<p class="sub">Trading day <code>{_e(page.trading_day)}</code> · generated '
        f"<code>{_e(page.generated_utc)}</code> · week cost "
        f"<code>${page.week_cost_usd:.2f}</code> · population {page.population} · "
        f'transparency gap <span class="gap {gap_class}">{page.unreported}</span> '
        f'(objective 0) · unreadable artifacts <span class="gap {unreadable_class}">'
        f"{len(page.unreadable)}</span></p>",
        *_unreadable_section(page),
        *_ladder_section(page),
        "<h2>Components</h2>",
        '<div class="wrap"><table><thead><tr>'
        "<th>Component</th><th>State</th><th>Schedule</th><th>Deadline</th>"
        "<th>Absence watched by</th><th>Run</th><th>Cost</th><th>Why</th>"
        "</tr></thead><tbody>",
    ]
    for row in page.rows:
        cost = "" if row["cost_usd"] is None else f"${float(row['cost_usd']):.4f}"
        attempts = f" ({row['attempts']}x)" if (row["attempts"] or 1) > 1 else ""
        parts.append(
            "<tr>"
            f"<td><code>{_e(row['component'])}</code></td>"
            f'<td class="state {_state_class(row["state"])}">{_e(row["state"])}</td>'
            f"<td>{_e(row['schedule'])}</td>"
            f"<td>{_e(row['deadline'])}</td>"
            f"<td><code>{_e(row['absence_watched_by'])}</code></td>"
            f"<td><code>{_e(row['run_id'])}</code>{attempts}</td>"
            f"<td>{_e(cost)}</td>"
            f'<td class="reason">{_e(row["reason"])}</td>'
            "</tr>"
        )
    parts.append("</tbody></table></div>")

    parts.append("<h2>Attribution</h2>")
    if page.attribution:
        parts.append(
            '<div class="wrap"><table><thead><tr><th>Row</th><th>Value</th>'
            "<th>Status</th><th>Why</th></tr></thead><tbody>"
        )
        for row in page.attribution:
            parts.append(
                "<tr>"
                f"<td><code>{_e(row.get('name'))}</code></td>"
                f"<td>{_e(row.get('value'))} {_e(row.get('unit'))}</td>"
                f'<td class="state {_state_class(row.get("status"))}">{_e(row.get("status"))}</td>'
                f'<td class="reason">{_e(row.get("status_reason"))}</td>'
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    else:
        # Unreadable is NOT absent: "crucible report has not written it" would name the wrong
        # remedy.
        fault = next(
            (e for e in page.unreadable if str(e.get("key", "")).startswith("report/")), None
        )
        if fault is not None:
            parts.append(
                f'<p class="reason {_state_class("UNREPORTED")}">The attribution artifact '
                f"<code>{_e(fault.get('key'))}</code> exists and could not be read: "
                f"{_e(fault.get('fault'))}. This is a corrupt artifact, not an absent one.</p>"
            )
        else:
            parts.append(
                '<p class="empty">No attribution artifact for this trading day. This is an '
                "absence, not five rows of zero — <code>crucible report</code> has not "
                "written <code>report/{trading_day}/attribution.json</code>.</p>"
            )

    parts.append("<h2>Champions</h2>")
    parts.append(
        '<div class="wrap"><table><thead><tr><th>Slot</th><th>Champion</th>'
        "<th>Since</th></tr></thead><tbody>"
    )
    for slot, champ in sorted(page.champions.items()):
        if slot in page.champion_faults:
            parts.append(
                f"<tr><td><code>{_e(slot)}</code></td>"
                f'<td class="state {_state_class("UNREPORTED")}" colspan="2">unreadable: '
                f"{_e(page.champion_faults[slot])}</td></tr>"
            )
        elif champ:
            parts.append(
                f"<tr><td><code>{_e(slot)}</code></td>"
                f"<td><code>{_e(champ.get('arm_id'))}</code></td>"
                f"<td>{_e(champ.get('promoted_trading_day'))}</td></tr>"
            )
        else:
            parts.append(
                f"<tr><td><code>{_e(slot)}</code></td>"
                '<td class="empty" colspan="2">no pointer written</td></tr>'
            )
    parts.append("</tbody></table></div>")

    parts.append("<h2>Deploys</h2>")
    if page.deploys:
        parts.append(
            '<div class="wrap"><table><thead><tr><th>Trading day</th><th>Status</th>'
            "<th>Release</th><th>Why</th></tr></thead><tbody>"
        )
        for dep in page.deploys:
            state = "HEALTHY" if dep.get("status") == "ok" else "FAILED"
            parts.append(
                f"<tr><td>{_e(dep.get('trading_day'))}</td>"
                f'<td class="state {_state_class(state)}">{_e(dep.get("status"))}</td>'
                f"<td><code>{_e(str(dep.get('release_sha'))[:12])}</code></td>"
                f'<td class="reason">{_e(dep.get("reason"))}</td></tr>'
            )
        parts.append("</tbody></table></div>")
    else:
        parts.append('<p class="empty">No deploy manifests in the window.</p>')

    return "\n".join(parts)


def _unreadable_section(page: ConsolePage) -> list[str]:
    """Every artifact this page could not read, at the TOP, because it says how far the rest can be
    trusted. Omitted when empty; the header already shows the zero.
    """
    if not page.unreadable:
        return []
    parts = [
        "<h2>Unreadable artifacts</h2>",
        '<p class="sub">Read and could not be parsed. Every row below that depends on one '
        "of these keys is UNREPORTED, not green, and the page renders regardless — one "
        "unreadable artifact publishing no page at all is the defect this section "
        "exists to have prevented.</p>",
        '<div class="wrap"><table><thead><tr><th>Key</th><th>Fault</th></tr></thead><tbody>',
    ]
    for entry in page.unreadable:
        parts.append(
            "<tr>"
            f"<td><code>{_e(entry.get('key'))}</code></td>"
            f'<td class="reason {_state_class("UNREPORTED")}">{_e(entry.get("fault"))}</td>'
            "</tr>"
        )
    parts.append("</tbody></table></div>")
    return parts


def _ladder_section(page: ConsolePage) -> list[str]:
    """The phase ladder, above Components: which phase the rebuild is on, and whether anything is
    graded out of order.
    """
    # JSON boundary: `_read_ladder` held this document to phase_ladder.v1, or left it empty.
    ladder = cast("_PhaseLadder", page.phase_ladder)
    if not ladder:
        # UNREPORTED in the page's own red with the cause, never a recomputed ladder.
        cause = page.phase_ladder_fault or (
            f"<code>{_e(LADDER_KEY)}</code> was not read for this page."
        )
        return [
            "<h2>Phase ladder</h2>",
            '<p class="sub">'
            f'<span class="state {_state_class("UNREPORTED")}">UNREPORTED</span> · '
            "the console reads <code>{key}</code> and never computes it; its one "
            "producer is <code>crucible gate.close</code> / "
            "<code>crucible gate --publish</code></p>".format(key=_e(LADDER_KEY)),
            f'<p class="reason {_state_class("UNREPORTED")}">{_e(cause)}</p>',
        ]
    out_of_order = ladder.get("out_of_order") or []
    parts = [
        "<h2>Phase ladder</h2>",
        f'<p class="sub">At <code>{_e(ladder.get("current_phase"))}</code> · '
        f"{_e(ladder.get('phases_met'))}/{_e(ladder.get('phases_total'))} gates met · "
        f'<span class="gap {"gap-zero" if not ladder.get("unmeasured") else "gap-nonzero"}">'
        f"{_e(ladder.get('unmeasured'))} unmeasured</span> · "
        f'<span class="gap {"gap-zero" if not out_of_order else "gap-nonzero"}">'
        f"{len(out_of_order)} out of order</span></p>",
        '<div class="wrap"><table><thead><tr><th>Phase</th><th>State</th>'
        "<th>Clauses</th><th>Last read</th><th>Tracker</th><th>Why</th>"
        "</tr></thead><tbody>",
    ]
    for row in ladder.get("phases", []):
        met, total = row.get("clauses_met"), row.get("clauses_total")
        # `never measured`, not `0/0`: an unread gate is not one that met nothing.
        clauses = "never measured" if total is None else f"{met}/{total}"
        read_on = row.get("read_on") or "never"
        parts.append(
            "<tr>"
            f"<td><code>{_e(row.get('phase'))}</code> {_e(row.get('title'))}</td>"
            f'<td class="state {_state_class(row.get("state"))}">{_e(row.get("state"))}</td>'
            f"<td>{_e(clauses)}</td>"
            f"<td>{_e(read_on)}</td>"
            f'<td><a href="{_e(row.get("tracker_url"))}"><code>'
            f"{_e(row.get('tracker'))}</code></a></td>"
            f'<td class="reason">{_e(row.get("detail"))}</td>'
            "</tr>"
        )
    parts.append("</tbody></table></div>")
    return parts


def write_page(store: Store, page: ConsolePage) -> tuple[str, ...]:
    """Write the HTML and the JSON. Returns the keys.

    `console-policy` requires every view to serve the JSON an agent reads. `gates/ladder.json`
    is NOT written here: `crucible gate --publish` is its one producer
    (`alpha-engine-config-I10575`).
    """
    store.put_bytes(CONSOLE_KEY, render_html(page).encode("utf-8"))
    store.put_bytes(CONSOLE_JSON_KEY, page.to_json())
    return CONSOLE_KEY, CONSOLE_JSON_KEY
