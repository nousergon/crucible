"""The board: every row declared, and red, before the thing it measures exists
(`alpha-engine-config-I9837`).

A board built from what already reports can only show the parts that report. Here the rows
are declared first, so the gap between what was promised and what is measured is a rendered
number.

**Rows are derived from declarations, never hand-listed.** :func:`build_board` reads:

* `crucible/board.yaml`: the plan §2 objectives and the cutover predicates.
* :data:`crucible.gate.PHASES` and :data:`crucible.gate.GATES`: the §6 ladder.
* `crucible/components.yaml`: the observability registry.
* :data:`crucible.schedule.MILESTONES`: the plan §6.1 milestones (informational; never a
  page condition or a gate input).

A row whose source declaration disappears raises, because a board must not shrink quietly.

**The board reads; it never runs.** It renders from artifacts already in the store, never
does a phase's work in order to grade it, and a missing artifact makes a row `UNMEASURED`
with the key named.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast

import yaml
from pydantic import ValidationError

from crucible.bench import BENCHABLE_SLOTS, SlotBenchError, read_slot_bench
from crucible.calendar import resolve_trading_day
from crucible.components import Component, load_registry
from crucible.console.classify import STATES as COMPONENT_STATES
from crucible.console.classify import Classification, not_yet_due
from crucible.documents import DocumentRead, read_store_document
from crucible.features.depth import (
    FEATURES_PREFIX,
    check_feature_layer_completeness,
    check_feature_layer_depth,
    check_feature_layer_provenance,
)
from crucible.gate import LADDER_STATES, STANDING_SLOS, GateResult, Ladder, Phase, PhaseRow
from crucible.keys import ALERTS_ROOT, champion_key, reopen_record_key, slot_bench_key
from crucible.models import BoardCurrentDocument, BoardDeclarationRow
from crucible.store import Store


class _IssueRead(Protocol):
    """The tracker fields the board consumes, independent of its adapter."""

    problem: str | None
    closed: bool


__all__ = [
    "BOARD_CONSOLE_STATE",
    "BOARD_SCHEMA_VERSION",
    "BOARD_STATES",
    "COMPONENT_BOARD_STATE",
    "DECLARATION_PATH",
    "GREY_STATES",
    "LADDER_BOARD_STATE",
    "RED_STATES",
    "SOURCES",
    "STANDING_SLO_DECLARATIONS",
    "Board",
    "BoardRow",
    "Declaration",
    "Declarations",
    "HumanTouchReading",
    "RowDelta",
    "board_delta",
    "board_payload",
    "pointer_may_move",
    "render_board_html",
    "build_board",
    "load_declarations",
    "read_acceptance",
    "READERS",
    "READER_ARTIFACTS",
    "read_declaration",
]

BOARD_SCHEMA_VERSION = "board.v1"

DECLARATION_PATH = Path(__file__).parent / "board.yaml"

#: Where a day's board is filed, and the pointer the console reads. Keyed by
#: trading day like everything else (§4.12).

#: The declarations a row can come from. Closed: a new source is a change to this line.
#:
#: Kept apart because each answers a different question. `schedule` is a dated reflection of a
#: phase's reading and may disagree with it. `producer` grades whether anything still WRITES
#: the artifacts, where the others grade what the artifacts say (`alpha-engine-config-I10508`).
#: `standing` holds readings with no phase consequence, which must neither turn a phase red nor
#: hide behind a green one.
SOURCES: tuple[str, ...] = (
    "objective",
    "phase",
    "schedule",
    "standing",
    "producer",
    "component",
    "cutover",
)

#: The board's closed state vocabulary. "Not built yet", "built and failing" and "cannot be
#: measured" must look different, or the reader learns to discount red.
#:
#: * `MET`           read, and at target.
#: * `UNMET`         read, and below target.
#: * `UNMEASURED`    built, but no reading for the current day. Red.
#: * `UNMEASURABLE`  a read was attempted and could not complete (no credential, absent
#:                     artifact, missing field). Red, and never folded into `UNMET`.
#: * `OUT_OF_ORDER`  a later phase graded while an earlier phase's gate is unmet.
#: * `PLANNED`       declared, not built. Grey. DECLARED, never inferred from an absent
#:                     artifact: "nobody built it" and "it broke" want opposite responses.
#: * `DECLARED_OFF`  deliberately not measured (`DISABLED`, `DEPRECATED`, `RETIRED`). Grey.
BOARD_STATES: tuple[str, ...] = (
    "MET",
    "UNMET",
    "UNMEASURED",
    "UNMEASURABLE",
    "OUT_OF_ORDER",
    "PLANNED",
    "DECLARED_OFF",
)

#: The RED states. Named, rather than "everything but MET", so a grey state cannot drift into
#: the red count by omission.
RED_STATES: frozenset[str] = frozenset({"UNMET", "UNMEASURED", "UNMEASURABLE", "OUT_OF_ORDER"})

#: Declared, not measured. Counted separately and never as progress.
GREY_STATES: frozenset[str] = frozenset({"PLANNED", "DECLARED_OFF"})

#: How a board state renders on the fleet console, in the vocabulary `crucible.console.classify`
#: uses, so board rows and component rows share one colour scheme.
BOARD_CONSOLE_STATE: dict[str, str] = {
    "MET": "HEALTHY",
    "UNMET": "DEGRADED",
    "UNMEASURED": "UNREPORTED",
    # FAILED, not UNREPORTED: a read that was attempted and could not complete is a fault in our
    # access, not a row nobody has read.
    "UNMEASURABLE": "FAILED",
    "OUT_OF_ORDER": "FAILED",
    "PLANNED": "ARMED",
    "DECLARED_OFF": "DISABLED",
}

#: `crucible.gate.LADDER_STATES` -> board states. An identity map, written out so it is checked
#: as total: a new ladder state cannot reach the board without a declared rendering.
LADDER_BOARD_STATE: dict[str, str] = {
    "MET": "MET",
    "UNMET": "UNMET",
    "UNMEASURED": "UNMEASURED",
    "UNMEASURABLE": "UNMEASURABLE",
    "OUT_OF_ORDER": "OUT_OF_ORDER",
}

#: `crucible.console.classify.STATES` -> board states. Total.
#:
#: `MISSED`, `ARMED` and `RUNNING` map to `UNMEASURED`: none of them is a reading for today.
#: `ABSENT` maps to `UNMET` because it IS a reading: a declared component is not there.
COMPONENT_BOARD_STATE: dict[str, str] = {
    "HEALTHY": "MET",
    "RUNNING": "UNMEASURED",
    "DEGRADED": "UNMET",
    "FAILED": "UNMET",
    "STALLED": "UNMET",
    "MISSED": "UNMEASURED",
    "NEVER_RAN": "UNMEASURED",
    "DISABLED": "DECLARED_OFF",
    "DEPRECATED": "DECLARED_OFF",
    "RETIRED": "DECLARED_OFF",
    "ABSENT": "UNMET",
    "UNREGISTERED": "UNMEASURABLE",
    "UNREPORTED": "UNMEASURED",
    "ARMED": "UNMEASURED",
}


def _check_total(
    name: str,
    domain: Iterable[str],
    mapping: dict[str, str],
    codomain: Iterable[str],
) -> None:
    """Refuse a mapping that is not total, in either direction, over a non-empty domain.

    A function rather than an `assert`, which `python -O` compiles out. It checks a non-empty
    domain (or every other check is vacuous), domain ⊆ keys (every state has a rendering),
    keys ⊆ domain (no rendering for a state that no longer exists) and values ⊆ codomain.
    """
    states, targets = set(domain), set(codomain)
    if not states:
        raise ValueError(
            f"{name} was checked against an EMPTY domain, which makes every assertion "
            "about it vacuously true. A guard that passes over nothing is not a guard."
        )
    missing = states - set(mapping)
    if missing:
        raise ValueError(
            f"{name} is missing {sorted(missing)} — every source state must declare how "
            "it renders on the board before it can reach a surface."
        )
    orphaned = set(mapping) - states
    if orphaned:
        raise ValueError(
            f"{name} maps {sorted(orphaned)}, which are not source states. A rendering "
            "for a state that no longer exists is how a renamed state ends up unrendered."
        )
    stray = set(mapping.values()) - targets
    if stray:
        raise ValueError(
            f"{name} maps to {sorted(stray)}, which are outside its declared codomain "
            f"{sorted(targets)}."
        )


_check_total("BOARD_CONSOLE_STATE", BOARD_STATES, BOARD_CONSOLE_STATE, COMPONENT_STATES)
_check_total("LADDER_BOARD_STATE", LADDER_STATES, LADDER_BOARD_STATE, BOARD_STATES)
_check_total("COMPONENT_BOARD_STATE", COMPONENT_STATES, COMPONENT_BOARD_STATE, BOARD_STATES)


def _check_partition(states: Iterable[str], red: Iterable[str], grey: Iterable[str]) -> None:
    """Refuse a board-state vocabulary that is not exactly red ∪ grey ∪ {MET}.

    A function, not an import-time `if`, so a test can show it firing.
    """
    if set(red) | set(grey) | {"MET"} != set(states):
        raise ValueError(
            "every board state must be red, grey, or MET. A state in none of the three "
            "is one nobody has decided how to count, and it will be counted as progress."
        )


_check_partition(BOARD_STATES, RED_STATES, GREY_STATES)


# ── Declarations ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Declaration:
    """One declared row, before anything has been read for it.

    ``reader`` is `None` exactly when the row is `PLANNED`. It is a declaration, because an
    absent artifact would otherwise look the same as a producer that broke.

    ``artifact`` names the key a reader resolves, and is asserted equal to the key the registered
    reader derives. It is stated even for a `PLANNED` row, so the reader sees which artifact
    nobody writes yet.
    """

    id: str
    source: str
    title: str
    surface: str
    reader: str | None
    artifact: str
    means_when_red: str
    section: str = ""
    clause_class: str = ""
    planned_because: str = ""

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"{self.id}: source {self.source!r} not in {SOURCES}")
        if not self.artifact.strip():
            raise ValueError(
                f"{self.id} names no artifact. Every row names the thing it reads or is "
                "waiting for — a red row a reader has to ask an agent about is not "
                "actionable, which is the whole objection to the surface this replaces."
            )
        if self.reader is not None and self.reader not in READERS:
            raise ValueError(
                f"{self.id}: reader {self.reader!r} is not registered in board.READERS "
                f"({sorted(READERS)}). A declaration naming a reader that does not exist "
                "would render UNMEASURABLE forever for a reason about US, not about the "
                "objective."
            )
        if self.reader is None and not self.planned_because.strip():
            raise ValueError(
                f"{self.id} is PLANNED with no `planned_because`. A grey row with no "
                "stated reason is indistinguishable from one somebody forgot to wire, "
                "and grey rows are the ones nobody chases."
            )
        if self.reader is not None and self.planned_because.strip():
            raise ValueError(
                f"{self.id} declares both a reader and `planned_because` — it cannot be "
                "both measured and not built."
            )
        if not self.means_when_red.strip():
            raise ValueError(f"{self.id} declares no `means_when_red`")


@dataclass(frozen=True)
class Declarations:
    """`board.yaml`, parsed. Two of the board's four sources."""

    objectives: dict[str, Declaration]
    cutover: dict[str, Declaration]

    @property
    def all(self) -> dict[str, Declaration]:
        return {**self.objectives, **self.cutover}


def _declaration(row_id: str, source: str, body: dict[str, object]) -> Declaration:
    """Validate one raw YAML body through `crucible.models.BoardDeclarationRow`.

    Unknown and missing fields keep this module's own error wording; every other validation error
    is re-raised with the row id prefixed. Cross-field rules live in `Declaration.__post_init__`.
    """
    try:
        row = BoardDeclarationRow.model_validate(body)
    except ValidationError as exc:
        errors = exc.errors()
        unknown = sorted(e["loc"][0] for e in errors if e["type"] == "extra_forbidden")
        if unknown:
            raise ValueError(
                f"{row_id}: unknown field(s) {unknown}. The declaration schema is "
                "closed — a typo'd key would otherwise be silently ignored, which on a "
                "board means a row measuring nothing while looking configured."
            ) from exc
        missing = sorted(e["loc"][0] for e in errors if e["type"] == "missing")
        if missing:
            raise ValueError(f"{row_id}: missing required field(s) {missing}") from exc
        raise ValueError(f"{row_id}: {exc}") from exc
    return Declaration(
        id=row_id,
        source=source,
        title=row.statement.strip(),
        surface=row.surface,
        reader=row.reader,
        artifact=row.artifact.strip(),
        means_when_red=row.means_when_red,
        section=row.section,
        clause_class=row.clause_class,
        planned_because=row.planned_because,
    )


@lru_cache(maxsize=1)
def load_declarations(path: Path | None = None) -> Declarations:
    loaded: object = yaml.safe_load((path or DECLARATION_PATH).read_text())
    if not isinstance(loaded, dict):
        raise ValueError("board.yaml is not an object")
    document = cast("dict[str, object]", loaded)
    if document.get("version") != 1:
        raise ValueError(f"board.yaml version {document.get('version')!r} is not 1")
    raw_objectives: object = document.get("objectives")
    raw_cutover: object = document.get("cutover")
    if raw_objectives is None:
        raw_objectives = dict[str, object]()
    if raw_cutover is None:
        raw_cutover = dict[str, object]()
    if not isinstance(raw_objectives, dict) or not isinstance(raw_cutover, dict):
        raise ValueError("board.yaml objectives and cutover must be objects")
    objectives = {
        row_id: _declaration(row_id, "objective", body)
        for row_id, body in cast("dict[str, dict[str, object]]", raw_objectives).items()
    }
    cutover = {
        row_id: _declaration(row_id, "cutover", body)
        for row_id, body in cast("dict[str, dict[str, object]]", raw_cutover).items()
    }
    if not objectives:
        raise ValueError("board.yaml declares no objectives — the board would be blind")
    if not cutover:
        raise ValueError(
            "board.yaml declares no cutover predicates. The v1 -> v2 cutover is four "
            "individually readable facts; inferring it from a phase state is how a "
            "milestone gets declared from a merge."
        )
    overlap = set(objectives) & set(cutover)
    if overlap:
        raise ValueError(f"row id(s) {sorted(overlap)} declared in two sections")
    return Declarations(objectives=objectives, cutover=cutover)


# ── Reading ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reading:
    """What the store said about one declared row. ``state`` is a board state, and ``detail`` says
    how it knows.
    """

    state: str
    detail: str
    last_read: str | None = None


def _fetch(
    store: Store, key: str, trading_day: str
) -> tuple[dict[str, object] | None, Reading | None]:
    """Read one day-keyed JSON document. Returns `(document, None)` or `(None, reading)`.

    Every failure is a different red:

    * key absent: `UNMEASURED`, key named.
    * key unreadable, or not a JSON object: `UNMEASURABLE`, reason named. A credential failure
      must not look like an unmet objective (`alpha-engine-config-I9828`).
    * the document's own day disagrees with the board's: `UNMEASURED`, both days named, so a
      stale document cannot read as current.
    """
    try:
        present = store.exists(key)
    except Exception as exc:  # noqa: BLE001 - the error IS the reading
        return None, Reading(
            "UNMEASURABLE",
            f"could not establish whether {key} exists: {type(exc).__name__}: {exc}. This "
            "is not the same as the objective being unmet — it is a statement about our "
            "access, and it must never be counted as one about the system.",
        )
    if not present:
        return None, Reading(
            "UNMEASURED", f"no artifact at {key} — nothing has filed a reading for this day"
        )
    # A present but unreadable object is UNMEASURABLE with the reason named, never an exception
    # out of the board.
    read = read_store_document(store, key)
    if read.problem is not None or read.document is None:
        return None, Reading("UNMEASURABLE", read.problem or f"{key} read as absent mid-read")
    document = read.document
    stamped = document.get("trading_day")
    if stamped is not None and stamped != trading_day:
        return None, Reading(
            "UNMEASURED",
            f"{key} carries trading_day {stamped!r}, not {trading_day!r}. A document about "
            "another day is not a reading for this one, however recently it was written.",
            last_read=str(stamped),
        )
    return document, None


def _provenance(document: dict[str, object]) -> str | None:
    for field_name in ("generated_utc", "generated_at", "trading_day"):
        value = document.get(field_name)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _read_attribution(store: Store, trading_day: str) -> Reading:
    """Plan §2 row 5: the five-row attribution table, read from the report card.

    The key and the vocabulary come from `crucible.report`, which writes it. MET needs the
    declared number of rows, no `N/A-*` row, no row with a null `value`, and no row read `RED`
    (`alpha-engine-config-I10417`). `crucible.report.attribution_grade` is the single reducer.
    """
    from crucible.report import ROWS, attribution_grade, attribution_key  # noqa: PLC0415

    key = attribution_key(trading_day)
    document, failure = _fetch(store, key, trading_day)
    if failure is not None:
        return failure
    assert document is not None
    rows = document.get("rows")
    if not isinstance(rows, list):
        return Reading(
            "UNMEASURABLE",
            f"{key} carries no `rows` list — the document exists and does not answer the "
            "question, which is not the same as answering it 'no'.",
            last_read=_provenance(document),
        )
    rows = cast("list[dict[str, object]]", rows)
    provenance = _provenance(document)
    if len(rows) != len(ROWS):
        return Reading(
            "UNMET",
            f"{key} grades {len(rows)} of {len(ROWS)} declared layer(s)",
            last_read=provenance,
        )
    blind = [_row_name(r) for r in rows if _row_measured_nothing(r)]
    if blind:
        return Reading(
            "UNMET",
            f"{key} grades all {len(rows)} layers and {len(blind)} of them measured "
            f"nothing ({', '.join(blind)}). A row that measured nothing is not evidence "
            "of health, whatever the table's own row count says.",
            last_read=provenance,
        )
    grade, grade_reason = attribution_grade(rows)
    if grade != "GREEN":
        return Reading(
            "UNMET",
            f"{key} grades all {len(rows)} layers, each with a measured value, and the "
            f"table's own grade is {grade} ({grade_reason}) — a red or unverified member "
            "must never be reported as a complete, healthy table.",
            last_read=provenance,
        )
    return Reading(
        "MET",
        f"{key} grades all {len(rows)} declared layers, each with a measured value, "
        f"grade {grade} ({grade_reason})",
        provenance,
    )


def read_acceptance(store: Store, trading_day: str) -> tuple[dict[str, object] | None, str]:
    """The §2 acceptance reading for ``trading_day``, or `None` and why not.

    Goes through :func:`_fetch`, so the page and the morning message give the same reason for an
    absent artifact, an unreadable one and a credential failure.
    """
    from crucible.keys import acceptance_reading_key  # noqa: PLC0415 - avoids a cycle

    key = acceptance_reading_key(trading_day)
    document, failure = _fetch(store, key, trading_day)
    if failure is not None:
        return None, failure.detail
    return document, ""


def _row_name(row: object) -> str:
    return str(cast("dict[str, object]", row).get("name", "?")) if isinstance(row, dict) else "?"


def _row_measured_nothing(row: object) -> bool:
    """Whether one attribution row carries no measurement: an `N/A-*` status, a null value whatever
    the status says, or a row that is not a dict.
    """
    if not isinstance(row, dict):
        return True
    row = cast("dict[str, object]", row)
    if str(row.get("status", "")).startswith("N/A"):
        return True
    return row.get("value") is None


#: The registered readers, by the name a declaration uses.
#:
#: A reader takes `(store, trading_day)`, returns a `Reading`, and derives its key from the
#: module that OWNS the artifact, never from a literal in `board.yaml`. An objective with no
#: producer is `PLANNED`, not given a reader: that red would be about the key, not the
#: objective.
READERS: dict[str, Callable[[Store, str], Reading]] = {
    "attribution_table_is_complete": _read_attribution,
}

#: The key each reader resolves, as a template, for the person reading the board. A test asserts
#: each entry against the key the reader really derives.
READER_ARTIFACTS: dict[str, str] = {
    "attribution_table_is_complete": "report/{trading_day}/attribution.json",
}


def read_declaration(store: Store, declaration: Declaration, trading_day: str) -> Reading:
    """Resolve one declared row against the store. Reads; never runs."""
    if declaration.reader is None:
        return Reading("PLANNED", declaration.planned_because.strip())
    return READERS[declaration.reader](store, trading_day)


# ── Rows and the board ────────────────────────────────────────────────────


@dataclass(frozen=True)
class BoardRow:
    """One row, named by a stable id.

    The id is `<source>:<declared id>` and is a PUBLIC CONTRACT: the console addresses rows by it
    and the digest reports deltas by it, so a renamed row looks like one that vanished.
    """

    id: str
    source: str
    title: str
    state: str
    detail: str
    surface: str
    artifact: str
    means_when_red: str
    section: str = ""
    last_read: str | None = None
    #: The gate clauses behind this row, each `{name, met, requirement, detail}`. `None` means
    #: this render was given no gate reading; `()` means the gate was read and declares no
    #: clauses. A consumer must not print "0/0 clauses met" over the first.
    #:
    #: On the row rather than only in `detail`, so `crucible.morning` can print the unmet clause
    #: names without parsing a sentence.
    clauses: tuple[dict[str, object], ...] | None = None
    #: `EarliestSatisfiableSetback.to_dict()` when this render's `earliest_satisfiable` moved
    #: backward against the previous one, else `None`. Structured, so a page condition can read
    #: it.
    setback: dict[str, object] | None = None
    #: The classifier state behind a `component:*` row, or `None`. `state` folds `RUNNING`,
    #: `ARMED`, `MISSED` and `NEVER_RAN` onto `UNMEASURED`; a board-to-board comparison has to
    #: tell "not yet due" from "no reading".
    component_state: str | None = None

    def __post_init__(self) -> None:
        if self.state not in BOARD_STATES:
            raise ValueError(f"{self.id}: {self.state!r} is not a board state")
        if self.component_state is not None and self.component_state not in COMPONENT_STATES:
            raise ValueError(
                f"{self.id}: component_state {self.component_state!r} is not a classifier state"
            )
        if not self.detail.strip():
            raise ValueError(f"{self.id} carries no detail — a dot that cannot say how")
        if not self.artifact.strip():
            raise ValueError(
                f"{self.id} names no artifact. Every row names the thing it reads — an "
                "S3 key, a log location or a registry path — so a red row is "
                "actionable without asking an agent what it means."
            )

    @property
    def console_state(self) -> str:
        return BOARD_CONSOLE_STATE[self.state]

    @property
    def red(self) -> bool:
        return self.state in RED_STATES

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "source": self.source,
            "section": self.section,
            "title": self.title,
            "state": self.state,
            "console_state": self.console_state,
            "detail": self.detail,
            "surface": self.surface,
            "artifact": self.artifact,
            "means_when_red": self.means_when_red,
            "last_read": self.last_read,
            # `null` for "no reading was taken", `[]` for "read, no clauses".
            "clauses": None if self.clauses is None else [dict(c) for c in self.clauses],
            "setback": self.setback,
            "component_state": self.component_state,
        }


def _autonomy_s3_client() -> object:
    """An S3 client for the CloudTrail archive read. Lazy, so importing this module needs neither an
    AWS SDK nor a credential chain.
    """
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no inline types

    return cast("object", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class HumanTouchReading:
    """The standing monthly human-touch count (`alpha-engine-config-I10416`).

    ``measured`` is `False` exactly when the count could not be read, so a `0` on the board is
    always a real zero.
    """

    month: str
    count: int
    actions: tuple[dict[str, object], ...]
    detail: str
    measured: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "month": self.month,
            "count": self.count,
            "measured": self.measured,
            "detail": self.detail,
            "actions": [dict(a) for a in self.actions],
        }


def _read_human_touch_count(render_day: dt.date, *, cfn: object | None = None) -> HumanTouchReading:
    """The month-to-date human-touch count, read once per render.

    Uses the phase-2 gate clause's own reader (`crucible.autonomy.count_operator_actions`) over a
    different window. It only reads and names the calls; the caller renders a non-zero count as a
    finding.
    """
    from crucible.autonomy import (  # noqa: PLC0415 - heavy import, one call site
        ArchiveMissingError,
        StackUnmeasurableError,
        configured_day_cache,
        count_operator_actions,
        trailing_calendar_month,
    )
    from crucible.config import settings  # noqa: PLC0415 - one call site

    month_start, month_end = trailing_calendar_month(render_day)
    month_label = month_start.strftime("%Y-%m")
    cfg = settings()
    if not cfg.cloudtrail_archive:
        return HumanTouchReading(
            month_label,
            0,
            (),
            "no CloudTrail archive is configured (CRUCIBLE_CLOUDTRAIL_ARCHIVE is unset). "
            "Reporting 0 would make 'no trail' and 'no human touched it' the same answer.",
            measured=False,
        )
    bucket = cfg.cloudtrail_archive.removeprefix("s3://").partition("/")[0]
    prefix = cfg.cloudtrail_archive.removeprefix("s3://").partition("/")[2]
    try:
        s3 = _autonomy_s3_client()
        counted = count_operator_actions(
            s3,
            bucket=bucket,
            prefix=prefix,
            start=month_start,
            end=month_end,
            cfn=cfn,
            reserved=frozenset(cfg.autonomy_reserved_events),
            # Closed days come from the board's own day cache when CRUCIBLE_CLOUDTRAIL_DAY_CACHE is
            # set. The machine allowlist and `reserved` still apply to every record, cached or not.
            cache=configured_day_cache(s3),
        )
    except (ArchiveMissingError, StackUnmeasurableError) as exc:
        return HumanTouchReading(month_label, 0, (), f"{type(exc).__name__}: {exc}", measured=False)
    except Exception as exc:  # noqa: BLE001 - the failure IS the reading; see gate.py's
        # own `_clause_zero_human_mutating_calls`: a credential or network failure must not take the
        # whole board down.
        return HumanTouchReading(
            month_label,
            0,
            (),
            f"the CloudTrail archive could not be read: {type(exc).__name__}: {exc}. That "
            "is a statement about our access, not about the system being measured.",
            measured=False,
        )
    detail = (
        f"{counted.count} human mutating call(s) over {month_start.isoformat()}.."
        f"{month_end.isoformat()}, {counted.records_scanned} records in "
        f"{counted.objects_read} archive objects"
    )
    return HumanTouchReading(
        month_label,
        counted.count,
        tuple(a.to_dict() for a in counted.actions),
        detail,
        measured=True,
    )


@dataclass
class Board:
    """Every declared row, in every source, with its reading."""

    trading_day: str
    generated_at: str
    rows: list[BoardRow] = field(default_factory=list)

    @property
    def red(self) -> list[BoardRow]:
        return [r for r in self.rows if r.red]

    @property
    def grey(self) -> list[BoardRow]:
        return [r for r in self.rows if r.state in GREY_STATES]

    @property
    def met(self) -> list[BoardRow]:
        return [r for r in self.rows if r.state == "MET"]

    def counts(self) -> dict[str, int]:
        """Every state, including the zeroes: a state missing from the counts looks the same as one
        the producer can no longer compute.
        """
        return {state: sum(1 for r in self.rows if r.state == state) for state in BOARD_STATES}

    #: The standing monthly reading. `None` only when `build_board` was handed none.
    human_touch: HumanTouchReading | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": BOARD_SCHEMA_VERSION,
            "trading_day": self.trading_day,
            "generated_at": self.generated_at,
            "counts": self.counts(),
            # The headline is what is red, not how many are green.
            "red_count": len(self.red),
            "row_count": len(self.rows),
            "rows": [r.to_dict() for r in self.rows],
            # `None` means nothing asked for the reading; `measured: false` inside the dict means it
            # was asked for and could not be read.
            "human_touch_count": None if self.human_touch is None else self.human_touch.to_dict(),
        }


def build_board(
    store: Store,
    *,
    now: dt.datetime | None = None,
    trading_day: dt.date | None = None,
    registry: dict[str, Component] | None = None,
    classifications: dict[str, Classification] | None = None,
    ladder: Ladder | None = None,
    declarations: Declarations | None = None,
    readings: dict[str, GateResult] | None = None,
    tracker_reader: Callable[[str, int], _IssueRead] | None = None,
    human_touch: HumanTouchReading | None = None,
) -> Board:
    """Assemble every declared row and read each one. Reads; never runs.

    ``classifications`` and ``ladder`` come from the modules that own them
    (`crucible.console.render`, `crucible.gate.build_ladder`), so two surfaces cannot disagree.
    `None` for either does not skip its rows: they appear `UNMEASURED` with the reason.

    ``readings`` is the `{gate: GateResult}` the caller already evaluated, passed on so each
    phase row can carry its clause list without evaluating a gate again. `None` leaves every
    phase row's `clauses` `None`.

    ``tracker_reader`` is the tracker adapter's `read_issue` unless a caller substitutes one. It
    is the one outbound call that is not to the store, and it never raises: without a credential
    the phase-exit rows (:func:`_closing_rows`) read `UNMEASURABLE`.

    ``human_touch`` defaults to :func:`_read_human_touch_count` over the render's month. The one
    read feeds the `human_touch_count` field and the standing autonomy row
    (:func:`_standing_rows`).
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    # The RUN's trading day when the caller has one, never the wall clock: a replay filed under
    # today's date would disagree with the manifest beside it.
    day = (trading_day or resolve_trading_day(moment)).isoformat()
    decl = declarations if declarations is not None else load_declarations()
    reg = registry if registry is not None else load_registry()

    rows: list[BoardRow] = []

    for row_id, declaration in decl.objectives.items():
        rows.append(_declared_row(store, f"objective:{row_id}", declaration, day))

    rows.extend(_phase_rows(ladder, day, readings or {}))
    rows.extend(_earliest_satisfiable_rows(store, day, readings or {}))
    rows.extend(_closing_rows(store, tracker_reader))
    rows.append(_gate_readings_fresh_row(store, day))
    rows.extend(_schedule_rows(ladder, day))

    for name in sorted(reg):
        rows.append(_component_row(reg[name], (classifications or {}).get(name)))

    rows.append(_feature_layer_depth_row(store))
    rows.append(_feature_layer_completeness_row(store))
    rows.append(_feature_layer_provenance_row(store))

    touch = human_touch if human_touch is not None else _read_human_touch_count(moment.date())
    rows.extend(_standing_rows(store, day, touch))
    rows.extend(_slot_bench_rows(store))

    for row_id, declaration in decl.cutover.items():
        rows.append(_declared_row(store, f"cutover:{row_id}", declaration, day))

    return Board(
        trading_day=day,
        generated_at=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        rows=rows,
        human_touch=touch,
    )


def _declared_row(
    store: Store, row_id: str, declaration: Declaration, trading_day: str
) -> BoardRow:
    reading = read_declaration(store, declaration, trading_day)
    return BoardRow(
        id=row_id,
        source=declaration.source,
        section=declaration.section,
        title=declaration.title,
        state=reading.state,
        detail=reading.detail,
        surface=declaration.surface,
        # The template with the day substituted, so the reader can copy the key.
        artifact=declaration.artifact.replace("{trading_day}", trading_day),
        means_when_red=declaration.means_when_red,
        last_read=reading.last_read,
    )


def _clause_views(reading: GateResult | None) -> tuple[dict[str, object], ...] | None:
    """One gate's clauses as plain dicts, or `None` when nothing was read. Plain dicts, because they
    travel onto `board/{day}/board.json` and out to the page and the morning report.
    """
    if reading is None:
        return None
    return tuple(
        {
            "name": clause.name,
            "met": bool(clause.met),
            "requirement": clause.requirement,
            "detail": clause.detail,
        }
        for clause in reading.clauses
    )


def _phase_rows(
    ladder: Ladder | None,
    trading_day: str,
    readings: dict[str, GateResult] | None = None,
) -> list[BoardRow]:
    """One row per §6 phase, from `gate.PHASES` — never from a second list."""
    from crucible.gate import PHASES, gate_key  # noqa: PLC0415 - avoids a module import cycle

    supplied = readings or {}

    def artifact(phase: Phase) -> str:
        # Never fall back to `phase.id`: `gate_key` is keyed by the registered gate name, so that
        # key is one no producer will ever write.
        if phase.gate is None:
            return "(no gate is registered for this phase)"
        return gate_key(phase.gate, trading_day)

    def means_when_red(phase: Phase) -> str:
        if phase.gate is None:
            return (
                f"no clause list is registered for phase {phase.number}, so its gate "
                f"cannot be read at all — it is not unmet, it does not exist. Tracker: "
                f"{phase.tracker} ({phase.tracker_url})."
            )
        return (
            f"phase {phase.number}'s exit gate is not met. Tracker: "
            f"{phase.tracker} ({phase.tracker_url})."
        )

    if ladder is None:
        return [
            BoardRow(
                id=f"phase:{phase.id}",
                source="phase",
                section=f"§6 phase {phase.number}",
                title=phase.title,
                state="UNMEASURED",
                detail=(
                    "no ladder was supplied to this render, so no gate was read. This "
                    "is a statement about the producer, not about the phase."
                ),
                surface="crucible/board",
                artifact=artifact(phase),
                means_when_red=means_when_red(phase),
            )
            for phase in PHASES
        ]

    by_id = {row.phase.id: row for row in ladder.rows}
    missing = {phase.id for phase in PHASES} - set(by_id)
    if missing:
        raise ValueError(
            f"the ladder is missing phase row(s) {sorted(missing)} declared in "
            "gate.PHASES. A board that silently drops a declared row is the defect "
            "this board exists to make impossible."
        )
    rows: list[BoardRow] = []
    for phase in PHASES:
        ladder_row = by_id[phase.id]
        rows.append(
            BoardRow(
                id=f"phase:{phase.id}",
                source="phase",
                section=f"§6 phase {phase.number}",
                title=phase.title,
                state=LADDER_BOARD_STATE[ladder_row.state],
                detail=_ladder_detail(ladder_row),
                surface="crucible/board",
                artifact=artifact(phase),
                means_when_red=means_when_red(phase),
                last_read=ladder_row.read_on,
                clauses=_clause_views(supplied.get(phase.gate) if phase.gate else None),
            )
        )
        if ladder_row.latched_by is not None:
            rows.append(_regression_row(phase, ladder_row))
    return rows


def _regression_row(phase: Phase, ladder_row: PhaseRow) -> BoardRow:
    """A LATCHED phase's live clauses, as their own row.

    A phase latched by its closing record reads `MET` for good
    (`crucible.gate.read_phase_latch`), which would hide a regression. So its clauses are still
    read every render, and this row is `MET` while every one holds and red when one does not. It
    clears when the clause reads met again or the phase is explicitly reopened
    (`crucible.keys.reopen_record_key`).
    """
    latch = ladder_row.latched_by or {}
    key = str(latch.get("key"))
    exit_line = (
        f"phase {phase.number} exited {latch.get('clauses_met')}/"
        f"{latch.get('clauses_total')} on {latch.get('trading_day')} ({key})"
    )
    if ladder_row.regressions:
        state = "UNMET"
        detail = (
            f"REGRESSED: {', '.join(ladder_row.regressions)} — {exit_line}, and today's "
            f"reading has {ladder_row.clauses_met}/{ladder_row.clauses_total} clauses met. "
            "The phase stays latched MET; this row stays red until the clause holds again "
            "or the phase is reopened."
        )
        if ladder_row.regressions_unmeasurable:
            also = ", ".join(ladder_row.regressions_unmeasurable)
            detail = f"{detail} Also unmeasurable: {also}."
    elif ladder_row.regressions_unmeasurable:
        state = "UNMEASURABLE"
        detail = (
            f"could not read {', '.join(ladder_row.regressions_unmeasurable)} — {exit_line}; "
            "whether it has regressed is unknown, which is a fault in our access."
        )
    else:
        state = "MET"
        standing = "standing clause" if ladder_row.held_at_exit else "clause"
        detail = f"no regression — {exit_line}, and every {standing} still reads met today."
    if ladder_row.held_at_exit:
        # One-time exit evidence (`crucible.gate.EXIT_ANCHORED_CLAUSES`) is graded from the closing
        # record, and the row says so.
        detail = (
            f"{detail} Graded from the closing record, not today's window (one-time exit "
            f"evidence, met at the exit): {', '.join(ladder_row.held_at_exit)}."
        )
    return BoardRow(
        id=f"phase:{phase.id}:regression",
        source="phase",
        section=f"§6 phase {phase.number}",
        title=f"{phase.title} — still holds after exit",
        state=state,
        detail=detail,
        surface="crucible/board",
        artifact=key,
        means_when_red=(
            f"phase {phase.number} exited and stays latched, but a clause its exit "
            "depended on no longer reads met. Fix the regression, or — if the exit itself "
            f"was wrong — file a reopen record at {reopen_record_key(phase.id)} "
            f"(phase, reason, ruled_by, filed_utc). Tracker: {phase.tracker} "
            f"({phase.tracker_url})."
        ),
        last_read=ladder_row.read_on,
    )


def _earliest_satisfiable_rows(
    store: Store,
    trading_day: str,
    readings: dict[str, GateResult] | None,
) -> list[BoardRow]:
    """One row per phase with a registered gate: the earliest day it can next read MET, and the
    clause that sets that floor (`alpha-engine-config-I10494`). A render that took no reading is
    a red `UNMEASURED` row, not an absent one.

    The comparison with the previous render lives here rather than in `crucible.gate.evaluate`,
    which only reads clauses.
    """
    from crucible.calendar import previous_trading_day  # noqa: PLC0415 - avoids an import cycle
    from crucible.gate import (  # noqa: PLC0415 - avoids a module import cycle
        PHASES,
        detect_earliest_satisfiable_setback,
        gate_key,
        last_system_change_provenance,
    )

    supplied = readings or {}
    rows: list[BoardRow] = []

    # The setback's cause is a walk of the CloudTrail archive (`crucible.gate._last_system_change`),
    # measured at 320 s for one call. So it is read only once a setback is found, and at most once
    # per render (`alpha-engine-config-I11448`).
    provenance: list[str | None] = []

    def _setback_cause() -> str | None:
        if not provenance:
            provenance.append(last_system_change_provenance(store))
        return provenance[0]

    for phase in PHASES:
        if phase.gate is None:
            continue
        row_id = f"phase:{phase.id}:earliest-satisfiable"
        artifact = gate_key(phase.gate, trading_day)
        reading = supplied.get(phase.gate)
        if reading is None:
            rows.append(
                BoardRow(
                    id=row_id,
                    source="phase",
                    section=f"§6 phase {phase.number}",
                    title=f"{phase.title} — earliest satisfiable",
                    state="UNMEASURED",
                    detail=(
                        "no gate reading was taken this render, so no dated-clause "
                        "projection exists either. This is a statement about the "
                        "producer, not about the phase."
                    ),
                    surface="crucible/board",
                    artifact=artifact,
                    means_when_red=(
                        f"phase {phase.number}'s exit date cannot be read because its "
                        f"gate was not read this render. Tracker: {phase.tracker} "
                        f"({phase.tracker_url})."
                    ),
                )
            )
            continue

        earliest = reading.earliest_satisfiable
        clause_name = reading.earliest_satisfiable_clause

        # Read the PREVIOUS trading day's own gate artifact, never re-evaluated. A missing or
        # unreadable one is ordinary (the first render of a gate) and means there is nothing to
        # compare against.
        setback = None
        try:
            prev_day = previous_trading_day(dt.date.fromisoformat(trading_day))
        except Exception:  # noqa: BLE001 - a calendar that cannot resolve one day back is not
            # a fault THIS row exists to report; the row still renders its
            # own reading, simply with nothing to compare it against.
            prev_day = None
        if prev_day is not None:
            previous_read = read_store_document(store, gate_key(phase.gate, prev_day.isoformat()))
            if previous_read.document is not None:
                setback = detect_earliest_satisfiable_setback(previous_read.document, reading)
                if setback is not None:
                    setback = replace(setback, cause=_setback_cause())

        if earliest is None:
            state = "MET" if reading.met else "PLANNED"
            detail = (
                f"phase {phase.number} already meets its exit gate"
                if reading.met
                else f"phase {phase.number} is unmet, but no unmet clause could derive an "
                "earliest-satisfiable date this render"
            )
            means_when_red = (
                f"phase {phase.number}'s exit gate is unmet with no derivable date. "
                f"Tracker: {phase.tracker} ({phase.tracker_url})."
            )
        else:
            state = "UNMET"
            detail = (
                f"phase {phase.number} exits no earlier than {earliest.isoformat()} "
                f"(set by {clause_name})"
            )
            means_when_red = (
                f"phase {phase.number} cannot exit before {earliest.isoformat()}; the "
                f"{clause_name} clause is setting the floor. Tracker: {phase.tracker} "
                f"({phase.tracker_url})."
            )
        if setback is not None:
            detail = (
                f"{detail}. SETBACK: moved from {setback.previous_date.isoformat()} to "
                f"{setback.current_date.isoformat()} ({setback.clause}); cause: {setback.cause}"
            )
        rows.append(
            BoardRow(
                id=row_id,
                source="phase",
                section=f"§6 phase {phase.number}",
                title=f"{phase.title} — earliest satisfiable",
                state=state,
                detail=detail,
                surface="crucible/board",
                artifact=artifact,
                means_when_red=means_when_red,
                setback=None if setback is None else setback.to_dict(),
            )
        )
    return rows


def _gate_readings_fresh_row(store: Store, trading_day: str) -> BoardRow:
    """Is the dated gate reading of every registered gate still current
    (`alpha-engine-config-I10508`)?

    An old gate reading looks exactly like a current one except for a date in its key, so a
    publisher that stops is silent without this row. Every answer but "all fresh" is red:

    * a gate with no reading at all: `UNMEASURED`.
    * a gate whose newest reading predates the previous trading day: `UNMET`.
    * a listing that could not be read, or a calendar that cannot resolve one day back:
      `UNMEASURABLE`.

    Yesterday's reading is admitted because the publisher runs at 23:00 UTC and the board renders
    at 21:30 UTC, so the newest reading at render time is normally yesterday's.
    """
    from crucible.calendar import previous_trading_day  # noqa: PLC0415 - avoids an import cycle
    from crucible.gate import GATES, gate_prefix, last_read  # noqa: PLC0415 - same cycle

    row_id = "producer:gate-readings-fresh"
    section = "producers"
    title = "dated gate readings are current"
    # The PREFIX this row lists, because an artifact cell must be a key a reader can paste. The
    # per-gate keys are in `detail`.
    artifact = f"crucible/{gate_prefix(sorted(GATES)[0]).split('/')[0]}/"
    means_when_red = (
        "no scheduled run is publishing the dated gate readings, so every surface "
        "reading them -- the board's earliest-satisfiable rows most of all -- is "
        "rendering a stale measurement with a fresh-looking date beside it. The "
        "producer is the `gate-publish` job of crucible's .github/workflows/"
        "gate-close.yml; check its last run, and that the crucible-v2 stack has "
        "been applied so the role it assumes exists."
    )

    def row(state: str, detail: str, last: str | None = None) -> BoardRow:
        return BoardRow(
            id=row_id,
            source="producer",
            section=section,
            title=title,
            state=state,
            detail=detail,
            surface="crucible/board",
            artifact=artifact,
            means_when_red=means_when_red,
            last_read=last,
        )

    try:
        floor = previous_trading_day(dt.date.fromisoformat(trading_day)).isoformat()
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed: see below
        # UNMEASURABLE, not a pass: without the previous trading day this row cannot say what "one
        # trading day old" means.
        return row(
            "UNMEASURABLE",
            f"the trading calendar could not resolve the day before {trading_day} "
            f"({type(exc).__name__}: {exc}), so this row cannot say what one trading "
            "day of staleness is.",
        )

    stale: list[str] = []
    absent: list[str] = []
    unreadable: list[str] = []
    newest: list[str] = []
    for gate in sorted(GATES):
        day, access_problem = last_read(store, gate)
        if access_problem:
            unreadable.append(gate)
            continue
        if day is None:
            absent.append(f"{gate} ({gate_prefix(gate)})")
            continue
        newest.append(day)
        if day < floor:
            stale.append(f"{gate} last read {day}")

    # Order matters. An access failure outranks every fact about the producer, because under it we
    # do not know the producer's state; absence outranks staleness.
    if unreadable:
        return row(
            "UNMEASURABLE",
            f"the readings of {', '.join(unreadable)} could not be listed, so their "
            "freshness is unknown. This is a fault in our access to the store, not a "
            "statement about the publisher.",
        )
    if absent:
        return row(
            "UNMEASURED",
            f"no dated reading has ever been filed for {', '.join(absent)}. The "
            "publisher has never run for these gates, or their artifacts were lost.",
        )
    if stale:
        return row(
            "UNMET",
            f"the newest dated reading is older than the previous trading day "
            f"({floor}) for: {'; '.join(stale)}. The publisher has stopped.",
            last=min(newest) if newest else None,
        )
    return row(
        "MET",
        f"every one of the {len(GATES)} registered gates has a dated reading no older "
        f"than {floor}.",
        last=min(newest) if newest else None,
    )


def _closing_rows(
    store: Store, tracker_reader: Callable[[str, int], _IssueRead] | None
) -> list[BoardRow]:
    """One row per phase: do the tracker and the store agree that it exited
    (`alpha-engine-config-I9967`)?

    Compares the durable `gates/{phase}/closing.json` with the open or closed state of the
    phase's issue. An issue CLOSED with no closing record is `UNMET` until somebody files the
    record or reopens the issue.

    A record that justifies the exit is proof on its own, so it reads `MET` even when the tracker
    cannot be read. Without one, an unreadable tracker is `UNMEASURABLE`.
    """
    from crucible.gate import (  # noqa: PLC0415 - avoids a module import cycle
        PHASES,
        TRACKER_REPO,
        closing_reading_refusals,
        tracker_adapter,
    )
    from crucible.keys import closing_record_key  # noqa: PLC0415 - symmetry with the above

    def read_issue(repo: str, issue: int) -> _IssueRead:
        # Never raises: an access fault is its own fact (`IssueRead.access_problem`), rendered
        # UNMEASURABLE below.
        return cast("_IssueRead", tracker_adapter(repo).read_issue(issue))

    reader = tracker_reader if tracker_reader is not None else read_issue
    return [
        _closing_row(
            phase,
            closing_record_key(phase.id),
            read_store_document(store, closing_record_key(phase.id)),
            reader(TRACKER_REPO, phase.issue),
            closing_reading_refusals,
        )
        for phase in PHASES
    ]


def _closing_row(
    phase: Phase,
    key: str,
    record: DocumentRead,
    issue: _IssueRead,
    refusals: Callable[..., list[str]],
) -> BoardRow:
    """The reading for one phase's exit record. Four inputs, one closed state."""
    means_when_red = (
        f"{phase.tracker} and `{key}` disagree about whether phase {phase.number} has "
        f"exited. The gate is the instrument; the issue state is a human's claim about "
        f"it. Reconcile by filing the record (`crucible gate.close --run-mode live "
        f"--store <uri>`, which files it only on a MET reading) or by "
        f"reopening {phase.tracker}. Never by editing this row. Tracker: "
        f"{phase.tracker_url}."
    )

    def row(state: str, detail: str) -> BoardRow:
        return BoardRow(
            id=f"phase:{phase.id}:closing",
            source="phase",
            section=f"§6 phase {phase.number}",
            title=f"{phase.title} — exit is recorded, not asserted",
            state=state,
            detail=detail,
            surface="crucible/board",
            artifact=key,
            means_when_red=means_when_red,
        )

    if record.problem is not None:
        return row("UNMEASURABLE", f"the closing record could not be read: {record.problem}")
    document = record.document or {}
    problems = [] if record.absent else refusals(document, phase_id=phase.id)
    if issue.problem is not None and (record.absent or problems):
        # Nothing in the store proves the exit and the issue cannot be asked.
        return row("UNMEASURABLE", f"the tracker could not be read: {issue.problem}")
    if record.absent:
        if issue.closed:
            return row(
                "UNMET",
                f"{phase.tracker} is CLOSED and there is no closing record at {key}. The "
                "backlog asserts a completion no instrument supports — this is the exact "
                "state that closed phase 1 on 2026-09-02 with its gate reading 1 of 6.",
            )
        return row(
            "PLANNED",
            f"{phase.tracker} is open and no closing record has been filed. That is the "
            "expected state of a phase that has not exited; the record is written by the "
            "first live `crucible gate` reading that reads MET.",
        )
    if problems:
        return row(
            "UNMET",
            f"the closing record at {key} does not justify an exit: {'; '.join(problems)}",
        )
    if issue.problem is not None:
        tracker = f"The tracker could not be read, which does not change this: {issue.problem}"
    elif issue.closed:
        tracker = f"{phase.tracker} is closed."
    else:
        tracker = (
            f"{phase.tracker} is still open. Closing a phase issue is Brian's authority "
            "and no machine does it."
        )
    return row(
        "MET",
        f"{key} records the reading that justifies the exit: "
        f"{document.get('clauses_met')}/{document.get('clauses_total')} clauses met on "
        f"trading day {document.get('trading_day')}, at commit {document.get('commit')}. "
        f"{tracker}",
    )


def _ladder_detail(ladder_row: PhaseRow) -> str:
    """The ladder's own words, or a statement that it gave none. The fallback exists because
    `BoardRow.__post_init__` rejects an empty detail, which would take the whole board down.
    """
    if ladder_row.detail.strip():
        return ladder_row.detail
    return (
        f"the ladder placed this phase {ladder_row.state} (gate {ladder_row.gate_state}) "
        "and supplied no detail — the state is usable, the reason is missing"
    )


def _schedule_rows(ladder: Ladder | None, trading_day: str) -> list[BoardRow]:
    """One row per plan §6.1 milestone (`alpha-engine-config-I9914`), quoting the ladder reading of
    the phase it names. It never evaluates the phase's clauses again.

    * ``MET``: the named phase's ladder row reads `MET`.
    * ``UNMET``: the milestone's anchor has passed and the phase has not read `MET`. The detail
      begins with `OVERDUE`, which `morning.py` repeats.
    * ``PLANNED``: the anchor is still ahead.

    A phase missing from the ladder, or no ladder at all, renders `UNMEASURED`.
    """
    from crucible.gate import PHASES, gate_key  # noqa: PLC0415 - avoids a module import cycle
    from crucible.schedule import MILESTONES

    phases_by_id = {phase.id: phase for phase in PHASES}
    by_id = {row.phase.id: row for row in ladder.rows} if ladder is not None else {}
    today = dt.date.fromisoformat(trading_day)

    rows: list[BoardRow] = []
    for milestone in MILESTONES:
        phase = phases_by_id.get(milestone.phase_id)
        if phase is None:
            raise ValueError(
                f"schedule milestone {milestone.id!r} names phase {milestone.phase_id!r}, "
                "which is not in crucible.gate.PHASES. A milestone naming a phase that "
                "does not exist would render forever with no way to ever read MET."
            )
        phase_row = by_id.get(milestone.phase_id)
        due = milestone.trading_day.isoformat()

        if phase_row is None:
            state: str | None = "UNMEASURED"
            quote = f"{phase.id} UNMEASURED — no ladder was supplied to this render"
        elif phase_row.gate_state == "UNMEASURED":
            # No reading exists yet, so nothing can be overdue: UNMEASURED whatever the date.
            state = "UNMEASURED"
            quote = f"waiting on {phase.id}, which has no reading"
        else:
            quote = (
                f"{phase.id} {phase_row.clauses_met}/{phase_row.clauses_total}"
                if phase_row.clauses_total
                else f"{phase.id} {phase_row.gate_state}"
            )
            # `exited`, not `gate_state == "MET"`: a latched phase met its milestone whatever
            # today's live reading says.
            state = "MET" if phase_row.exited else None

        if state is None:
            # Strictly past the anchor: the anchor day is the session the milestone measures.
            state = "UNMET" if today > milestone.trading_day else "PLANNED"

        plan_date = milestone.plan_date.isoformat()
        if state == "MET":
            detail = f"met — due {due} (plan {plan_date}), reads: {quote}"
        elif state == "UNMET":
            detail = f"OVERDUE since {due} (plan {plan_date}) — reads: {quote}"
        elif state == "UNMEASURED":
            detail = f"due {due} (plan {plan_date}) — {quote}"
        else:  # PLANNED
            detail = f"due {due} (plan {plan_date}), waiting on {quote}"

        rows.append(
            BoardRow(
                id=f"schedule:{milestone.id}",
                source="schedule",
                section="§6.1 schedule",
                title=milestone.what,
                state=state,
                detail=detail,
                surface="crucible/board",
                artifact=gate_key(phase.gate, trading_day)
                if phase.gate
                else (f"(no gate is registered for {phase.id} yet)"),
                means_when_red=(
                    f"the plan's {due} milestone — {milestone.what} — is not met. "
                    f"Tracker: {phase.tracker} ({phase.tracker_url})."
                ),
                last_read=phase_row.read_on if phase_row is not None else None,
            )
        )
    return rows


def _slot_bench_rows(store: Store) -> list[BoardRow]:
    """One grey `DECLARED_OFF` row per filed slot bench, `cutover:slot_m_bench`
    (`alpha-engine-config-I12024`).

    A bench is a decision, so it is grey, and the row exists only while one is filed. A record
    that cannot be honoured is red: `UNMEASURABLE` when it does not read as a bench, `UNMET` when
    it benches an arm the pointer no longer names.
    """
    rows: list[BoardRow] = []
    for slot in BENCHABLE_SLOTS:
        key = slot_bench_key(slot)
        try:
            bench = read_slot_bench(store, slot)
        except (PermissionError, SlotBenchError) as exc:
            state, detail = (
                "UNMEASURABLE",
                f"{key} is filed and cannot be read as a bench: {exc}. Every reader that "
                "serves the book refuses it too, so the slot is neither benched nor served "
                "until it is re-filed.",
            )
        else:
            if bench is None:
                continue
            pointer = read_store_document(store, champion_key(slot))
            named = (pointer.document or {}).get("arm_id")
            if named != bench.champion_at_bench:
                state, detail = (
                    "UNMET",
                    f"{key} benches {bench.champion_at_bench!r} but {champion_key(slot)} "
                    f"names {named!r}"
                    f"{' (' + pointer.problem + ')' if pointer.problem else ''}. The S "
                    "slot's construction refuses a bench ruled on another arm, so no book "
                    "is built until the bench or the pointer is put back in agreement.",
                )
            else:
                state = "DECLARED_OFF"
                evidence = "; ".join(str(e) for e in bench.document["evidence"])
                detail = f"{bench.describe()} Evidence: {evidence}."
        rows.append(
            BoardRow(
                # Under `cutover`, not a source of its own: every source in `SOURCES` must
                # contribute a row on every render.
                id=f"cutover:slot_{slot}_bench",
                source="cutover",
                section="phase 4 — cutover",
                title=(
                    f"slot {slot.upper()} temporarily benched at zero weight by ruling "
                    "(returns when a rebuilt arm passes the gate)"
                ),
                state=state,
                detail=detail,
                surface="crucible board",
                artifact=key,
                means_when_red=(
                    "a bench record is filed and does not validate, or names a champion the "
                    "pointer no longer names — the S slot's construction refuses to serve "
                    "either way, so no book is built until the record is re-filed"
                ),
            )
        )
    return rows


def _feature_layer_depth_row(store: Store) -> BoardRow:
    """Red when the live `feature_version()` names a prefix that is absent or shallower than another
    version's (`alpha-engine-config-I10498`).

    It compares two listings, not a job's output, so it is registered here and not in
    `components.yaml`. A listing failure is `UNMEASURABLE`, never raised.
    """
    try:
        reading = check_feature_layer_depth(store)
    except Exception as exc:  # noqa: BLE001 - the failure IS the reading
        state, detail, last_read = (
            "UNMEASURABLE",
            f"could not list {FEATURES_PREFIX!r} to compare feature layer version "
            f"depths: {type(exc).__name__}: {exc}. This is a statement about our access, "
            "not about whether the live feature layer is orphaned.",
            None,
        )
    else:
        state = "UNMET" if reading.state == "RED" else "MET"
        detail = reading.detail
        last_read = reading.live_version

    return BoardRow(
        id="component:feature_layer_depth",
        source="component",
        section="§10 component 4 — feature registry",
        title=(
            "the live feature_version() catalog prefix is at least as deep as every "
            "other version present in the store"
        ),
        state=state,
        detail=detail,
        surface="crucible board",
        artifact=f"{FEATURES_PREFIX}<version>/*.parquet (listed, not one key)",
        means_when_red=(
            "a catalog edit moved the content-addressed feature_version() hash and left "
            "a deeper backfill unreachable at its old prefix, or the live version's "
            "prefix does not exist at all — every consumer resolves feature_version() "
            "first, so the layer looks done on the tracker while the code sees a "
            "handful of sessions"
        ),
        last_read=last_read,
    )


def _feature_layer_completeness_row(store: Store) -> BoardRow:
    """Red when a catalogue column is null on half or more rows of a sampled session of the live
    version, past that column's declared source boundary (`alpha-engine-config-I10693`).

    The depth row counts objects and cannot see this. The boundaries matter: without them the row
    stays red on early sessions no heal can fill, and hides real holes behind them
    (`alpha-engine-config-I10721`). A read failure is `UNMEASURABLE`.
    """
    try:
        reading = check_feature_layer_completeness(store)
    except Exception as exc:  # noqa: BLE001 - the failure IS the reading
        state, detail, last_read = (
            "UNMEASURABLE",
            f"could not read the live feature layer's most recent session to grade "
            f"column completeness: {type(exc).__name__}: {exc}. This is a statement "
            "about our access, not about whether a catalogue column is dead.",
            None,
        )
    else:
        state = "UNMET" if reading.state == "RED" else "MET"
        detail = reading.detail
        last_read = reading.session

    return BoardRow(
        id="component:feature_layer_completeness",
        source="component",
        section="§10 component 4 — feature registry",
        title=(
            "no catalogue column is null on half or more rows of any sampled session of "
            "the live feature layer, past its declared source boundary"
        ),
        state=state,
        detail=detail,
        surface="crucible board",
        artifact=f"{FEATURES_PREFIX}<version>/<most recent session>.parquet (per-column nulls)",
        means_when_red=(
            "a catalogue column measured nothing for most of the universe on a session "
            "AT OR AFTER the first session its source can cover — a column that looks "
            "computed and is dead, invisible to the depth row because depth counts "
            "objects, never contents. A band before a declared source boundary "
            "(`crucible.features.boundaries`) is named in the detail and does not "
            "redden this row: grading the two the same made this row permanently red "
            "for an unfixable reason, and a 92-session hole sat inside that red unseen"
        ),
        last_read=last_read,
    )


def _feature_layer_provenance_row(store: Store) -> BoardRow:
    """Red when the live feature layer was not compiled end to end by the production point-in-time
    source (`alpha-engine-config-I10733`).

    Sessions compiled from another source look complete by depth and can carry unmeasured
    columns. `data/{day}/coverage.json` records the source of each. A read failure is
    `UNMEASURABLE`.
    """
    try:
        reading = check_feature_layer_provenance(store)
    except Exception as exc:  # noqa: BLE001 - the failure IS the reading
        state, detail = (
            "UNMEASURABLE",
            f"could not read the live feature layer's per-session coverage records to "
            f"grade point-in-time provenance: {type(exc).__name__}: {exc}. This is a "
            "statement about our access, not about which source compiled the layer.",
        )
    else:
        state = "UNMET" if reading.state == "RED" else "MET"
        detail = reading.detail

    return BoardRow(
        id="component:feature_layer_provenance",
        source="component",
        section="§10 component 4 — feature registry",
        title=(
            "every session of the live feature layer was compiled by the production "
            "point-in-time source"
        ),
        state=state,
        detail=detail,
        surface="crucible board",
        artifact="data/<session>/coverage.json (point_in_time.source)",
        means_when_red=(
            "part of the live feature layer was compiled from a different, shallower "
            "point-in-time source — a well-formed parquet with plausible columns that "
            "is only wrong relative to its neighbours, which is exactly what the depth "
            "and completeness rows structurally cannot see"
        ),
    )


#: The standing SLO rows, keyed by the `crucible.gate` clause each renders, with what a `Clause`
#: does not carry: a title, a fallback artifact for when the clause names no key, and what red
#: means. Checked against `crucible.gate.STANDING_SLOS` at import, so the two cannot drift.
STANDING_SLO_DECLARATIONS: dict[str, dict[str, str]] = {
    "aws_account_within_ceiling": {
        "title": "whole-account AWS cost remains visible beside the component gate",
        "artifact": "expenses/latest.json",
        "means_when_red": (
            "whole-account AWS cost exceeds the unchanged $70/month reference ceiling; "
            "this standing SLO includes other systems and does not block Crucible phase 4."
        ),
    },
    "live_saturdays_first_attempt_ok": {
        "title": "the live weekly Saturday runs `ok` on its first attempt",
        "artifact": "runs/weekly/<saturday>/run.json",
        "means_when_red": (
            "the most recent LIVE weekly Saturday did not read `status: ok` on its first "
            "attempt — it was rerun, it failed, or it never ran. This no longer gates any "
            "phase (Brian's ruling 2026-09-13); it is the standing measure of whether the "
            "weekly path runs unattended, and a red here is a real regression in exactly "
            "the property the rebuild exists to produce."
        ),
    },
    "pages_within_ceiling": {
        "title": "paged incidents stay within the standing ceiling",
        "artifact": ALERTS_ROOT,
        "means_when_red": (
            "more paged incidents were filed over the window than the ceiling allows, or "
            "the alert bus could not be listed. This no longer gates any phase (Brian's "
            "ruling 2026-09-13); it is the standing measure of whether the paging channel "
            "is signal, and a red here means the next real page is arriving into noise."
        ),
    },
}


def _standing_state(*, met: bool, unmeasurable: bool) -> str:
    """The state rule for every standing row. `UNMEASURABLE` outranks `MET`: a zero nobody could
    verify is not a clean reading.
    """
    if unmeasurable:
        return "UNMEASURABLE"
    return "MET" if met else "UNMET"


def _standing_rows(store: Store, trading_day: str, touch: HumanTouchReading) -> list[BoardRow]:
    """The standing SLO rows: measured every render, gating nothing.

    Three calendar-floored readings that left phase 2's exit gate and are still measured (see
    `crucible.gate._phase2`). Two come from `crucible.gate.standing_slo_clauses` over phase 2's
    window. The third is the `HumanTouchReading` this render already took, so the page never
    shows two answers to one question.

    Never raises: a read failure renders `UNMEASURABLE`.
    """
    from crucible.gate import standing_slo_clauses  # noqa: PLC0415 - heavy, one call site

    rows = [
        BoardRow(
            id="standing:human_touch_count",
            source="standing",
            section="standing SLO — unattended operation",
            title="no human mutating call reaches the v2 system",
            # Non-zero is UNMET; an unreadable archive is UNMEASURABLE, never green.
            state=_standing_state(met=touch.count == 0, unmeasurable=not touch.measured),
            detail=f"{touch.month}: {touch.detail}",
            surface="crucible board",
            # Named generically, never as the archive's URI: this page is published.
            artifact="the CloudTrail S3 archive named by CRUCIBLE_CLOUDTRAIL_ARCHIVE",
            means_when_red=(
                "a human made a mutating call against the v2 system this calendar month, "
                "or the CloudTrail archive could not be read at all. This no longer gates "
                "any phase (Brian's ruling 2026-09-13); it is the standing measure of "
                "whether the system is actually running unattended, and every touch it "
                "names is a tracked gap rather than a fact to hide."
            ),
        )
    ]
    for clause in standing_slo_clauses(store, trading_day=dt.date.fromisoformat(trading_day)):
        declaration = STANDING_SLO_DECLARATIONS[clause.name]
        rows.append(
            BoardRow(
                id=f"standing:{clause.name}",
                source="standing",
                section="standing SLO — unattended operation",
                title=declaration["title"],
                state=_standing_state(met=clause.met, unmeasurable=clause.unmeasurable),
                detail=clause.detail,
                surface="crucible board",
                artifact=", ".join(sorted(clause.evidence)) or declaration["artifact"],
                means_when_red=declaration["means_when_red"],
                clauses=(clause.to_dict(),),
            )
        )
    return rows


def _check_standing_declarations(declared: Iterable[str]) -> None:
    """Refuse a declaration table that is not exactly `gate.STANDING_SLOS`. A function, so a test
    can show it firing (see :func:`_check_total`).
    """
    if set(declared) != set(STANDING_SLO_DECLARATIONS):
        raise ValueError(
            f"crucible.gate.STANDING_SLOS is {sorted(set(declared))} but this module "
            f"declares rows for {sorted(STANDING_SLO_DECLARATIONS)}. An SLO with no "
            "declaration renders nowhere, and a declaration with no SLO is a row "
            "measuring nothing while looking configured."
        )


_check_standing_declarations(STANDING_SLOS)


def _component_row(component: Component, classification: Classification | None) -> BoardRow:
    if classification is None:
        state, detail = (
            "UNMEASURED",
            "no classification was supplied to this render, so this component was not "
            "read. A component nobody read is unobserved, not healthy.",
        )
        day = None
    else:
        state = COMPONENT_BOARD_STATE[classification.state]
        detail = f"{classification.state}: {classification.reason}"
        day = classification.trading_day
    return BoardRow(
        id=f"component:{component.name}",
        source="component",
        section="§9.2 registry",
        title=component.description,
        state=state,
        detail=detail,
        surface=component.console_surface,
        artifact=component.log_location,
        means_when_red=(
            f"{component.name} is not reporting healthy. Its absence is watched by "
            f"{component.absence_watched_by}; alerts reach {component.alert_channel}."
        ),
        last_read=day,
        component_state=None if classification is None else classification.state,
    )


def board_payload(board: Board) -> bytes:
    """The one producer for `board/current.json` and every dated board key.

    Validated through `BoardCurrentDocument` before it is serialised, because the next render
    reads this document back as `previous` (`alpha-engine-config-I10697`).
    """
    body = board.to_dict()
    BoardCurrentDocument.model_validate(body)
    return json.dumps(body, indent=2, sort_keys=True).encode() + b"\n"


# ── The digest: deltas, not absolute state ────────────────────────────────


@dataclass(frozen=True)
class RowDelta:
    """One row that changed between two boards. ``was`` is `None` for a row that APPEARED and
    ``now`` is `None` for one that VANISHED; a vanished row means a declaration disappeared.
    """

    id: str
    was: str | None
    now: str | None

    @property
    def kind(self) -> str:
        if self.was is None:
            return "appeared"
        if self.now is None:
            return "vanished"
        if self.now == "MET":
            return "earned"
        if self.was == "MET":
            return "lost"
        return "moved"

    def describe(self) -> str:
        if self.was is None:
            return f"{self.id}: APPEARED as {self.now}"
        if self.now is None:
            return (
                f"{self.id}: VANISHED (was {self.was}) — a declared row stopped being "
                "declared, which is a change to the plan, not to the system"
            )
        return f"{self.id}: {self.was} -> {self.now}"


def board_delta(previous: dict[str, object] | None, current: Board) -> list[RowDelta]:
    """What changed since the last board: the part worth reading daily when most rows are `PLANNED`.

    A `previous` of `None` (the first run) yields no deltas. `previous` is validated through
    `BoardCurrentDocument` first, so a malformed document raises a named error here.
    """
    if previous is None:
        return []
    doc = BoardCurrentDocument.model_validate(previous)
    before = {row.id: row.state for row in doc.rows}
    after = {row.id: row.state for row in current.rows}
    # A component row that is RUNNING or ARMED in EITHER board is schedule phase, not a move;
    # otherwise a mid-arc board would report every component as a regression.
    before_component = {row.id: row.component_state for row in doc.rows}
    after_component = {row.id: row.component_state for row in current.rows}
    deltas = [
        RowDelta(row_id, before.get(row_id), after.get(row_id))
        for row_id in sorted(set(before) | set(after))
        if before.get(row_id) != after.get(row_id)
        and not not_yet_due(before_component.get(row_id), after_component.get(row_id))
    ]
    return deltas


# ── The page ──────────────────────────────────────────────────────────────

#: Every state gets its own colour. `UNMEASURABLE` is the loudest: it is the only state about us
#: rather than about the system.
_SWATCH: dict[str, str] = {
    "MET": "#1a7f37",
    "UNMET": "#bf8700",
    "UNMEASURED": "#cf222e",
    "UNMEASURABLE": "#8250df",
    "OUT_OF_ORDER": "#a40e26",
    "PLANNED": "#6e7781",
    "DECLARED_OFF": "#8c959f",
}

_check_total("_SWATCH", BOARD_STATES, {k: k for k in _SWATCH}, BOARD_STATES)


def render_board_html(
    board: Board,
    deltas: list[RowDelta] | None = None,
    *,
    acceptance: dict[str, object] | None = None,
    acceptance_note: str = "",
) -> str:
    """One page, every declared row, grouped by source, led by the RED count.

    This page is the detailed artifact and the Telegram report points to it, so everything the
    message truncates is here in full (`alpha-engine-config-I9921`).

    ``acceptance`` is the `report/acceptance/{day}.json` document when one could be read, and
    ``acceptance_note`` says why not when it could not. The section is never omitted, or a
    missing artifact would look like a broken producer.
    """
    counts = board.counts()
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>crucible v2 — the declared board</title>",
        "<style>",
        "body{font:14px/1.5 system-ui,sans-serif;margin:2rem;max-width:70rem}",
        "table{border-collapse:collapse;width:100%;margin:0 0 2rem}",
        "th,td{text-align:left;padding:.4rem .6rem;border-bottom:1px solid #d0d7de;"
        "vertical-align:top}",
        "th{font-weight:600;background:#f6f8fa}",
        ".s{font-weight:700;white-space:nowrap}",
        ".k{font-family:ui-monospace,monospace;font-size:12px;color:#57606a}",
        ".d{color:#57606a}",
        "ul.c{margin:.4rem 0 0;padding-left:1.1rem}",
        "ul.c li{margin:.15rem 0}",
        ".met{color:#1a7f37;font-weight:700}",
        ".unmet{color:#cf222e;font-weight:700}",
        "</style></head><body>",
        "<h1>crucible v2 — the declared board</h1>",
        f"<p><strong>{len(board.red)} of {len(board.rows)} rows red.</strong> "
        f"{len(board.grey)} declared and not built; {len(board.met)} met. "
        f"Trading day {_esc(board.trading_day)}, rendered {_esc(board.generated_at)}.</p>",
        "<p class='d'>Every row below was declared before the thing it measures "
        "existed. Red is the correct day-one reading; what matters is which rows "
        "move, and in which direction. <strong>UNMEASURABLE</strong> is not a "
        "weaker UNMET — it means the reading could not be taken at all, which is "
        "a statement about our access rather than about the system.</p>",
        "<p>"
        + " · ".join(
            f"<span class='s' style='color:{_SWATCH[state]}'>{state}</span> {counts[state]}"
            for state in BOARD_STATES
        )
        + "</p>",
    ]

    if deltas:
        parts.append("<h2>Since the last board</h2><ul>")
        parts.extend(f"<li>{_esc(delta.describe())}</li>" for delta in deltas)
        parts.append("</ul>")
    elif deltas is not None:
        parts.append("<h2>Since the last board</h2><p class='d'>No row changed state.</p>")

    parts.extend(_acceptance_section(acceptance, acceptance_note))

    for source in SOURCES:
        rows = [r for r in board.rows if r.source == source]
        if not rows:
            continue
        parts.append(f"<h2>{_esc(source)} ({len(rows)})</h2>")
        parts.append(
            "<table><tr><th>state</th><th>row</th><th>how it knows</th>"
            # `last read`, not `generated at`. The cell under it renders
            # `BoardRow.last_read` — when this ROW's reading was taken — which
            # is a different fact from when the artifact behind it was
            # generated, and a header naming the wrong one makes every stamp
            # in the column a misquotation.
            "<th>store key</th><th>last read</th><th>what red means</th></tr>"
        )
        for row in rows:
            parts.append(
                f"<tr><td class='s' style='color:{_SWATCH[row.state]}'>{row.state}</td>"
                f"<td>{_esc(row.title)}<br><span class='k'>{_esc(row.id)}</span></td>"
                f"<td class='d'>{_esc(row.detail)}{_clause_list_html(row)}</td>"
                f"<td class='k'>{_esc(row.artifact)}</td>"
                # `last_read` is the row's OWN provenance stamp and is
                # rendered as "never read" rather than blank when absent: an
                # empty cell reads as a formatting gap, and this is the field
                # that says whether the reading beside it is from today.
                f"<td class='k'>{_esc(row.last_read) if row.last_read else 'never read'}</td>"
                f"<td class='d'>{_esc(row.means_when_red)}</td></tr>"
            )
        parts.append("</table>")

    parts.append("</body></html>")
    return "".join(parts)


def _clause_list_html(row: BoardRow) -> str:
    """One row's gate clauses, each with its state and reason. `None`, `()` and a populated list
    render differently, so an unread gate does not look like a gate with no conditions.
    """
    if row.clauses is None:
        # Only phase rows ever carry a clause list.
        if row.source != "phase":
            return ""
        return (
            "<br><span class='d'>no gate reading was supplied to this render, so no "
            "clause states are shown — a statement about the producer, not the phase.</span>"
        )
    if not row.clauses:
        return "<br><span class='d'>this gate declares no clauses, so it measured nothing.</span>"
    met = sum(1 for c in row.clauses if c["met"])
    items = "".join(
        f"<li><span class='{'met' if c['met'] else 'unmet'}'>"
        f"{'MET' if c['met'] else 'UNMET'}</span> <span class='k'>{_esc(c['name'])}</span> — "
        f"{_esc(c['detail'])}<br><span class='d'>requires: {_esc(c['requirement'])}</span></li>"
        for c in row.clauses
    )
    return (
        f"<br><span class='d'>{met}/{len(row.clauses)} clauses met</span><ul class='c'>{items}</ul>"
    )


def _acceptance_section(acceptance: dict[str, object] | None, note: str) -> list[str]:
    """§12 rule 3's one progress figure, and the clauses behind it. Never omitted: when the artifact
    cannot be read the section says so.

    Whether a document is a complete reading is decided by
    `crucible.keys.parse_acceptance_reading`, which `crucible.morning` uses too, so the page and
    the message cannot disagree.
    """
    from crucible.keys import (  # noqa: PLC0415 - avoids a cycle
        ACCEPTANCE_REQUIRED_FIELDS,
        parse_acceptance_reading,
    )

    parts = ["<h2>acceptance (plan §2 — the only progress figure, §12 rule 3)</h2>"]
    if acceptance is None:
        parts.append(
            f"<p class='d'>No acceptance reading on this store: {_esc(note)}. "
            "The count is a property of the repository (<span class='k'>"
            "tests/acceptance/ratchet.json</span>) until a producer republishes it; "
            "reading it out of whichever checkout rendered this page would be a "
            "fabricated provenance rather than a missing one.</p>"
        )
        return parts
    reading = parse_acceptance_reading(acceptance)
    if reading is None:
        parts.append(
            "<p class='d'>The acceptance artifact is present and does not carry "
            f"{' / '.join(ACCEPTANCE_REQUIRED_FIELDS)} in the shape the producer contract "
            "declares, so it answers a different question than the one asked. Rendering "
            "part of it would look exactly like a measurement.</p>"
        )
        return parts
    parts.append(
        f"<p><strong>{reading.met} met / {reading.unmet} unmet / "
        f"{reading.unmeasurable} unmeasurable</strong> of {reading.total} clauses, at commit "
        f"<span class='k'>{_esc(reading.commit)}</span>, measured "
        f"{_esc(reading.measured_at or 'at an unrecorded time')}.</p>"
    )
    for named, label in (
        (reading.unmet_clauses, "unmet"),
        (reading.unmeasurable_clauses, "unmeasurable"),
    ):
        if not named:
            parts.append(
                f"<p class='d'>The artifact names no {label} clause ids, so this page "
                f"cannot list which {label} clauses they are — only how many.</p>"
            )
            continue
        parts.append(f"<p class='d'>{label} clauses:</p><ul class='c'>")
        parts.extend(f"<li><span class='k'>{_esc(cid)}</span></li>" for cid in named)
        parts.append("</ul>")
    return parts


def _esc(value: object) -> str:
    import html  # noqa: PLC0415 - one call site, kept local to the renderer

    return html.escape("" if value is None else str(value))


def pointer_may_move(previous: dict[str, object] | None, board: Board) -> tuple[bool, str]:
    """Whether `board/current.json` may be repointed at this board.

    A replay must not move the pointer to an older board. The dated key is always written; only
    the pointer is guarded. An unreadable incumbent (`previous is None`) does not license a move:
    "I could not read it" is not "it is older". A document that was read is validated through
    `BoardCurrentDocument`, so a malformed one raises a named error.
    """
    if previous is None:
        return True, "no incumbent pointer"
    doc = BoardCurrentDocument.model_validate(previous)
    incumbent = doc.trading_day
    if incumbent > board.trading_day:
        return False, (
            f"the incumbent board/current.json is for {incumbent}, which is later than "
            f"this board's {board.trading_day}. A replay does not repoint the pointer — "
            "the dated board was still written."
        )
    return True, f"incumbent is {incumbent}, this board is {board.trading_day}"
