"""The fully-declared board — every row red before the thing it measures exists.

Normative source: `alpha-engine-config-I9837`, on Brian's ruling of
2026-09-02: *"should we gauge the crucible v2 buildout against a fully red
console that already contains everything we plan to measure in the system?"*

**A board assembled from what already reports can only show you the parts that
report.** That is not a limitation of a particular implementation, it is what
the shape does. The v2 buildout is therefore gauged against a board whose rows
are declared FIRST — one per plan §2 objective, one per §6 phase gate, one per
`components.yaml` component, one per cutover predicate — so the gap between
what was promised and what is measurable is a rendered number from day one
rather than something a reader has to notice is missing.

The failure this exists to prevent has a date. `alpha-engine-config-I9757`
closed 2026-09-02T01:31Z, the moment its build PRs merged, with zero replay
Saturdays run and its own gate reading 1 of 5. Nothing rendered the gap, so
nothing objected. A row reading `UNMEASURED — 0 of 5 replay Saturdays` since
the first commit could not have been closed by accident.

**Rows are derived from five declarations, never hand-listed.** A hand-kept
board drifts from what the plan promises, which is the same failure one level
up. :func:`build_board` reads:

* `crucible/board.yaml` — the plan §2 objective table and the cutover
  predicates.
* :data:`crucible.gate.PHASES` and :data:`crucible.gate.GATES` — the §6 ladder.
* `crucible/components.yaml` — the observability registry.
* :data:`crucible.schedule.MILESTONES` — the plan §6.1 milestone table
  (`alpha-engine-config-I9914`). Informational: a milestone row is never a
  page condition and never a gate input (§6.1: "weeks are sequencing, not
  commitments"); it renders the SAME ladder reading `crucible.gate` already
  produced for its phase, dated against the calendar the plan committed to.

A row whose source declaration disappears raises. A board that shrinks quietly
is the same defect as a green row over no data, wearing a different face.

**`a gate reads; it never runs` extends to the whole board.** :func:`build_board`
renders from artifacts already in the store. It must not execute a phase's
work in order to grade it, and a missing artifact makes a row `UNMEASURED`
with the key named — never `MET`, never absent from the board.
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

#: The six declarations a row can come from. Closed: a seventh source is a
#: design change visible in a diff, not a new dict key someone adds. `schedule`
#: was added deliberately on `alpha-engine-config-I9914` — the plan §6.1
#: milestone table — rather than folded into `phase`, because a milestone is
#: a DATED reflection of a phase's ladder reading, not the reading itself, and
#: the two must be able to disagree (a milestone can be UNMET past its date
#: while the phase it names is later read MET) without one silently standing
#: in for the other.
#:
#: `producer` was added on `alpha-engine-config-I10508`, by the same argument
#: one layer further out. Every other source grades WHAT THE ARTIFACTS SAY; a
#: `producer` row grades whether anything is still WRITING them. Folding it
#: into `phase` would have made "phase 2 is unmet" and "nobody has published a
#: phase-2 reading since Tuesday" the same kind of statement, and they call for
#: opposite actions: the first is the system falling short, the second is the
#: instrument being dark. `I10508` exists because the second was invisible.
#: `standing` was added on 2026-09-13, the same deliberate way `schedule` was.
#: Brian's ruling that day took three calendar-floored readings off phase 2's
#: exit gate (`crucible.gate._phase2`) and said they keep being measured with
#: no phase consequence. A reading with no phase consequence cannot live under
#: `phase`: a `phase` row answers "may this phase exit", and folding an SLO
#: into it would either drag the phase red for something that no longer gates
#: it, or hide the SLO behind a phase that is green. They are different
#: questions and they get different sources.
SOURCES: tuple[str, ...] = (
    "objective",
    "phase",
    "schedule",
    "standing",
    "producer",
    "component",
    "cutover",
)

#: The board's closed state vocabulary. Total, with no fall-through.
#:
#: **Uniform red is noise.** If "not built yet", "built and failing" and
#: "cannot be measured" render identically, the board desensitises exactly as
#: the acceptance gate did — measured 2026-09-02, seven Dependabot PRs sat
#: UNSTABLE on one by-design red check, and merging any of them required a
#: human to decide, per PR, that a red check did not count. A board that
#: teaches its reader to discount red has cost more than it delivers.
#:
#: * `MET`           — read, and at target.
#: * `UNMET`         — read, and below target. A real result, not a failure.
#: * `UNMEASURED`    — built, never read, or no reading for the current day.
#:                     Red. This is the state that closed I9757.
#: * `UNMEASURABLE`  — a read was attempted and could not complete: no
#:                     credential, an absent artifact, a document missing the
#:                     field. Red, never green, and never silently folded into
#:                     `UNMET` — "it says no" and "I could not ask" are
#:                     different facts, and the second one is about us.
#: * `OUT_OF_ORDER`  — an invariant breach: a later phase graded while an
#:                     earlier phase's gate is unmet (Brian's ruling of
#:                     2026-09-02, phase 0 gates phase 2).
#: * `PLANNED`       — declared, not built. The expected state on day one.
#:                     Grey and counted separately, and DECLARED rather than
#:                     inferred from an absent artifact: "nobody built it" and
#:                     "it broke" want opposite responses.
#: * `DECLARED_OFF`  — deliberately not measured (a `DISABLED`, `DEPRECATED`
#:                     or `RETIRED` registry row). Grey. Rendering a decision
#:                     as a defect is how a board trains people to ignore it.
BOARD_STATES: tuple[str, ...] = (
    "MET",
    "UNMET",
    "UNMEASURED",
    "UNMEASURABLE",
    "OUT_OF_ORDER",
    "PLANNED",
    "DECLARED_OFF",
)

#: The states that are RED. Named as a set rather than "everything but MET"
#: because the grey states must never drift into the red count by omission.
RED_STATES: frozenset[str] = frozenset({"UNMET", "UNMEASURED", "UNMEASURABLE", "OUT_OF_ORDER"})

#: Declared, not measured. Counted separately and never as progress.
GREY_STATES: frozenset[str] = frozenset({"PLANNED", "DECLARED_OFF"})

#: How a board state renders on the fleet console, in `observability-policy`
#: §8.3's vocabulary — the SAME vocabulary `crucible.console.classify` uses,
#: so a board row and a component row can sit on one surface without two
#: colour schemes.
BOARD_CONSOLE_STATE: dict[str, str] = {
    "MET": "HEALTHY",
    "UNMET": "DEGRADED",
    "UNMEASURED": "UNREPORTED",
    # FAILED, not UNREPORTED. `UNMEASURED` and `UNMEASURABLE` are different
    # facts and this board argues that harder than it argues anything else —
    # so collapsing them onto one console state would lose the distinction on
    # the FLEET surface, which is the surface actually opened. `UNREPORTED` is
    # "nobody has read this"; a read that was ATTEMPTED and could not complete
    # is a fault in our access, and §8.3's word for a fault is FAILED.
    "UNMEASURABLE": "FAILED",
    "OUT_OF_ORDER": "FAILED",
    "PLANNED": "ARMED",
    "DECLARED_OFF": "DISABLED",
}

#: `crucible.gate.LADDER_STATES` -> board states. An identity map today, and
#: written out anyway: the point of the map is that it is TOTAL and checked,
#: so a fifth ladder state cannot reach the board with no declared rendering.
#: Extending the ladder's vocabulary rather than duplicating it is deliberate
#: — a second state enum is a contract restated in two places, and this
#: repository has already watched one of those drift.
LADDER_BOARD_STATE: dict[str, str] = {
    "MET": "MET",
    "UNMET": "UNMET",
    "UNMEASURED": "UNMEASURED",
    # Added when the ladder gained the state (`alpha-engine-config-I9869`
    # round 3, finding 4) — the board already had this word (`BOARD_STATES`
    # above), the ladder did not, and this map's job is precisely to refuse
    # a ladder state with no declared board rendering.
    "UNMEASURABLE": "UNMEASURABLE",
    "OUT_OF_ORDER": "OUT_OF_ORDER",
}

#: `crucible.console.classify.STATES` -> board states. Total over all
#: fourteen.
#:
#: Two mappings are worth arguing rather than reading past:
#:
#: * `MISSED` maps to `UNMEASURED`, not `UNMET`: a schedule that fired with
#:   no run produced no reading, and "we did not measure" is not "we measured
#:   and it fell short". `ABSENT` stays `UNMET` because it IS a reading — a
#:   declared component established as not present.
#: * `ARMED` (on-demand, silence carries no claim of a recent run) maps to
#:   `UNMEASURED`, not to a grey state. Silence carrying no claim IS the
#:   definition of unmeasured; treating "we never ask" as acceptable is how a
#:   component ends up unobserved and reported as fine.
#: * `RUNNING` maps to `UNMEASURED` too. The deadline has not passed, so
#:   there is no reading for today — which is a true statement about today,
#:   and the row goes green the moment the manifest lands.
COMPONENT_BOARD_STATE: dict[str, str] = {
    "HEALTHY": "MET",
    "RUNNING": "UNMEASURED",
    "DEGRADED": "UNMET",
    "FAILED": "UNMET",
    "STALLED": "UNMET",
    # `MISSED` is "its schedule fired and no run started" — no reading was
    # taken at all, which is this board's definition of UNMEASURED, not of a
    # measured shortfall. `ABSENT` below stays UNMET on purpose and the
    # difference is worth stating: ABSENT is a positive finding that a
    # DECLARED thing is not there, which is itself a reading.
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
    """Refuse a mapping that is not total, in EITHER direction, over a non-empty domain.

    A plain function rather than a module-level `assert`, for the reason
    `crucible.gate._check_ladder_console_coverage` gives: `assert` is compiled
    out under `python -O`, which makes it the one guard construct guaranteed
    absent in an optimized interpreter, and this is the guard that stops a
    state reaching a surface with no declared rendering
    (`alpha-engine-config-I9826`).

    Three checks, and the first two were each missing once:

    * **non-empty domain** — an empty domain makes every other assertion
      vacuously true. A guard that passes over nothing is the failure this
      repository grades other systems on, so it is refused rather than trusted
      to be impossible.
    * **domain ⊆ keys** — every source state has a rendering.
    * **keys ⊆ domain** — no rendering exists for a state that no longer
      exists. Dead data today; a renamed state tomorrow, still mapped under
      its old name, silently unrendered under the new one.
    * **values ⊆ codomain** — a mapping total over its inputs can still land
      on a state nothing renders.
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

    A function, not a bare import-time `if`, for the same reason as
    `_check_total`: a guard that only runs at import can never be shown
    firing by a test, and a guard nobody has made fail is a guard nobody
    knows works (`tests/test_board.py` calls it with a state in none of the
    three).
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

    ``reader`` is `None` exactly when the row is `PLANNED`. That is the whole
    encoding of "declared, not built", and it is a declaration rather than an
    inference on purpose: an absent artifact would otherwise be
    indistinguishable from a producer that broke.

    ``artifact`` names the key a reader resolves, for the READER OF THE BOARD.
    It is asserted equal to the key the registered reader actually derives, so
    it cannot drift into decoration — and it is stated even for a `PLANNED`
    row, because "here is the objective and here is the artifact nobody writes
    yet" is actionable and a bare grey dot is not.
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
    """`alpha-engine-config-I10045` row 11: the raw YAML body is validated
    once, whole, through `crucible.models.BoardDeclarationRow` — replacing
    the previous hand-rolled `known`/`missing` set-difference checks. The
    two error MESSAGES those checks produced are preserved exactly
    (`tests/test_board.py::test_an_unknown_yaml_field_is_refused` matches
    "unknown field" literally), by translating pydantic's `extra_forbidden`/
    `missing` error kinds back into them; every other validation error is
    re-raised with the row id prefixed. `crucible.board.Declaration`'s own
    `__post_init__` still enforces every cross-field rule, unchanged.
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
    """What the store said about one declared row.

    ``state`` is already a board state. ``detail`` says how it knows, because
    a dot that cannot say how it knows is not trustworthy
    (`crucible.console.classify.Classification`, same posture).
    """

    state: str
    detail: str
    last_read: str | None = None


def _fetch(
    store: Store, key: str, trading_day: str
) -> tuple[dict[str, object] | None, Reading | None]:
    """Read one day-keyed JSON document. Returns `(document, None)` or `(None, reading)`.

    Every failure mode is a DIFFERENT red, and three of them are about us
    rather than about the system:

    * key absent           -> `UNMEASURED`, key named.
    * key unreadable       -> `UNMEASURABLE`, error named. A credential failure
      and an unmet objective reported identically is
      `alpha-engine-config-I9828`, whose cost clause has been unreadable in CI
      for its whole life for exactly this reason.
    * not a JSON object    -> `UNMEASURABLE`, type named.
    * document's own day disagrees with the board's -> `UNMEASURED`, both days
      named. The key is day-scoped so this should be impossible; it is checked
      anyway, because "the artifact says it is about a different day" is the
      one thing that would make a stale document read as a current reading,
      and `crucible.gate.last_read` already records that a freshly written
      artifact full of never-measured content otherwise looks entirely fresh.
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
    # The one guarded reader: present-and-unreadable (corrupt, wrong shape,
    # denied) is UNMEASURABLE with the reason named, never an exception out of
    # the board (alpha-engine-config-I9900, -I9931).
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
    """Plan §2 row 5 — the five-row attribution table, read from the report card.

    Key AND vocabulary from `crucible.report`, which is the module that WRITES
    it. Not restated here — the first version of this reader filtered on
    ``status == "UNREPORTED"``, a token `report.py` never emits: attribution
    rows are statused by `krepis.metrics.derive_status`, whose
    not-measured vocabulary is the `N/A-*` family, and `report.py:278` itself
    filters on ``startswith("N/A")``. So a table of five blank rows read MET,
    with a detail asserting "with a value each" over five nulls — the exact
    failure the previous paragraph of this docstring claimed to prevent, and
    the exact bug class of a test that fabricates the keys its code invented.

    MET therefore requires FOUR things: the declared number of rows, no row in
    the `N/A-*` family, no row whose `value` is null, and — `alpha-engine-
    config-I10417` — no row read `RED`. The fourth is the fix for the exact
    class the issue names: a row that measured something and read RED used to
    count as "measured" here with nothing looking at WHAT it measured, so a
    single red layer never kept this reader from reading MET — the "a
    weighted tile scored RED was silently excluded from the headline grade"
    defect, reproduced with the polarity flipped (included in the count,
    excluded from the verdict). `crucible.report.attribution_grade` is the
    single reducer for this now (`alpha-engine-config-I10417`); this reader
    calls it rather than re-deriving a second opinion about the same rows.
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

    Routed through :func:`_fetch` so an absent artifact, an unreadable one and
    a credential failure are three different sentences on the page rather
    than one silent gap — the same distinction `crucible.morning` makes for
    the same artifact, made once here so the page and the message cannot
    disagree about what they could read.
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
    """Whether one attribution row carries no measurement.

    Two conditions, because either alone is beatable. `report.py` writes the
    `N/A-*` status family through `krepis.metrics.derive_status` for a row it
    could not measure — but a row can also carry a measured-looking status and
    a null value, and a null value is not a measurement whatever the status
    says. A malformed row (not a dict at all) counts as blind: a row this
    reader cannot parse has not been shown to measure anything.
    """
    if not isinstance(row, dict):
        return True
    row = cast("dict[str, object]", row)
    if str(row.get("status", "")).startswith("N/A"):
        return True
    return row.get("value") is None


#: The registered readers, by the name a declaration uses.
#:
#: A reader takes `(store, trading_day)` and returns a `Reading`. It derives
#: its own key from the module that OWNS the artifact — never from a literal
#: in `board.yaml`, which is what the first draft of this board did for
#: fourteen keys, eight of them wrong.
#:
#: The registry is deliberately small. Most §2 objectives have no producer at
#: all yet, and those rows are `PLANNED` with the artifact they are waiting for
#: named. Inventing a reader for an artifact nobody writes would produce a red
#: about the KEY rather than about the objective, indistinguishable from the
#: gap this board exists to show.
READERS: dict[str, Callable[[Store, str], Reading]] = {
    "attribution_table_is_complete": _read_attribution,
}

#: What key each reader resolves, as a template, for the board's reader.
#: `test_every_declared_artifact_matches_the_key_its_reader_uses` asserts each
#: entry against the key the reader really derives for a sample trading day,
#: so the human-facing string cannot drift away from the code.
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
    """One row. Declared before it could be read, and named by a stable id.

    The id scheme is `<source>:<declared id>` and is a PUBLIC CONTRACT from
    the first commit — the console addresses rows by it, the digest reports
    deltas by it, and a renamed row is indistinguishable from a vanished one
    plus a new one to anything downstream.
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
    #: The gate clauses behind this row, each `{name, met, requirement,
    #: detail}` — or `None` when this row has no clause list to show.
    #:
    #: `None` and `()` are DIFFERENT facts and are kept apart deliberately.
    #: `None` is "this render was given no gate reading for this row", which
    #: is a statement about the producer; `()` is "the gate was read and
    #: declares no clauses", which is `crucible.gate`'s own UNMEASURED case.
    #: A consumer that could not tell them apart would render "0/0 clauses
    #: met" over a render that never took a reading — the fabricated
    #: measurement this whole board exists to make impossible.
    #:
    #: Carried on the ROW rather than left in the free-text `detail` because
    #: `crucible.morning` has to print the unmet clause NAMES
    #: (`alpha-engine-config-I9921`), and the alternative is parsing them back
    #: out of an English sentence — a contract restated as a regex, which is
    #: the bug class this repository has already paid for twice.
    clauses: tuple[dict[str, object], ...] | None = None
    #: `alpha-engine-config-I10494` deliverable 3: the recorded comparison
    #: when THIS render's `earliest_satisfiable` moved backward against the
    #: previous one — `crucible.gate.EarliestSatisfiableSetback.to_dict()`,
    #: or `None` on every ordinary render (no setback this render, or this
    #: row carries no earliest-satisfiable date at all). Recorded here as a
    #: STRUCTURED field rather than folded into `detail` alone, so a future
    #: page condition (deliberately not wired yet — see the PR body) reads it
    #: rather than parsing an English sentence back out.
    setback: dict[str, object] | None = None
    #: `alpha-engine-config-I10872`: the classifier state behind a
    #: `component:*` row (`crucible.console.classify.STATES`), or `None` on
    #: every other row. `state` collapses `RUNNING`, `ARMED`, `MISSED` and
    #: `NEVER_RAN` onto one `UNMEASURED`; a board-to-board comparison has to
    #: tell "not yet due" from "no reading" without parsing `detail`.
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
            # See the field's own comment: collapsing the two would let a
            # consumer print 0/0 over a render that measured nothing.
            "clauses": None if self.clauses is None else [dict(c) for c in self.clauses],
            "setback": self.setback,
            "component_state": self.component_state,
        }


def _autonomy_s3_client() -> object:
    """An S3 client for the CloudTrail archive read.

    A separate lazy constructor from `crucible.gate._s3_client`, not a call
    to it: that name is private to `crucible.gate`, and importing a private
    name across modules is the same "restated contract" `crucible.keys`'
    docstring warns about, for a two-line lazy `boto3.client` call that costs
    nothing to keep local. Both exist so importing this module never requires
    an AWS SDK or a credential chain.
    """
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no inline types

    return cast("object", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class HumanTouchReading:
    """`alpha-engine-config-I10416`: the standing monthly human-touch count.

    A property, not a gate that passed once (plan §6 row 2 measures a single
    window; principle 3 asks about the loop). ``measured`` is `False` exactly
    when the count could not be read — no archive configured, or a read
    failure — so a `0` on the board is always a real zero, never a stand-in
    for "we could not check" (principle 7).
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


def _read_human_touch_count(store: Store, render_day: dt.date) -> HumanTouchReading:
    """The trailing-calendar-month human-touch count, read once per render.

    `alpha-engine-config-I10416`: generalises the SAME archive reader the
    phase-2 gate clause uses (`crucible.autonomy.count_operator_actions`,
    called by `crucible.gate._clause_zero_human_mutating_calls`) over a
    different window — month-to-date rather than "since last change" — never
    a second implementation of the archive walk, the machine-principal
    allowlist or the reserved-action exclusion.

    A non-zero month is a FINDING here, never a gate quietly re-passed: this
    function only reads and names the calls; the caller (`build_board`)
    renders whatever it returns without softening a non-zero count.
    """
    from crucible.autonomy import (  # noqa: PLC0415 - heavy import, one call site
        ArchiveMissingError,
        configured_day_cache,
        count_operator_actions,
        trailing_calendar_month,
    )
    from crucible.config import settings  # noqa: PLC0415 - one call site
    from crucible.infrastructure import (  # noqa: PLC0415 - one call site
        InfrastructureUnreadableError,
        read_access,
    )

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
        access = read_access(store)
        s3 = _autonomy_s3_client()
        counted = count_operator_actions(
            s3,
            bucket=bucket,
            prefix=prefix,
            start=month_start,
            end=month_end,
            machines=access.machines,
            reserved=frozenset(cfg.autonomy_reserved_events),
            # alpha-engine-config-I11792: month-to-date re-read every closed
            # day of the month on every render. Closed days come from the
            # board's own day cache when CRUCIBLE_CLOUDTRAIL_DAY_CACHE is set;
            # the machine allowlist and `reserved` above are still applied to
            # every record, cached or not.
            cache=configured_day_cache(s3),
        )
    except (ArchiveMissingError, InfrastructureUnreadableError) as exc:
        return HumanTouchReading(month_label, 0, (), f"{type(exc).__name__}: {exc}", measured=False)
    except Exception as exc:  # noqa: BLE001 - the failure IS the reading; see gate.py's
        # own `_clause_zero_human_mutating_calls`, which this mirrors: a
        # credential or network failure must not take the whole board render
        # down, and the honest answer is "we could not check", not a raise
        # that leaves the board unrendered for a reason that has nothing to
        # do with the system being measured.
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
        f"{counted.objects_read} archive objects; {access.provenance()}"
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
        """Every state, including the zeroes.

        Zeroes are emitted on purpose: a state missing from the counts reads
        as "not applicable" and is indistinguishable from a state the producer
        stopped being able to compute.
        """
        return {state: sum(1 for r in self.rows if r.state == state) for state in BOARD_STATES}

    #: `alpha-engine-config-I10416`: standing monthly, not a gate read once.
    #: `None` only when `build_board` was never handed one — see that
    #: function's own docstring; a caller that ran the read always gets a
    #: `HumanTouchReading`, `measured` or not.
    human_touch: HumanTouchReading | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": BOARD_SCHEMA_VERSION,
            "trading_day": self.trading_day,
            "generated_at": self.generated_at,
            "counts": self.counts(),
            # The headline. Not "how many are green" — a board that leads with
            # its green count on day one leads with zero and gets closed.
            "red_count": len(self.red),
            "row_count": len(self.rows),
            "rows": [r.to_dict() for r in self.rows],
            # `alpha-engine-config-I10416`: a STANDING number, not a gate that
            # passed once. `None` renders as a genuinely absent reading
            # (nothing asked this render to read it) — distinct from
            # `measured: false` inside the dict, which is "asked, and could
            # not".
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

    ``classifications`` and ``ladder`` are supplied by the caller rather than
    computed here, because both are already produced by modules that own them
    (`crucible.console.render`, `crucible.gate.build_ladder`) and a second
    computation of either would put two surfaces out of step. Passing `None`
    for either is not "skip it": those rows still appear, `UNMEASURED`, with
    the reason stated.

    ``readings`` is the same argument one level further in: the
    `{gate: GateResult}` the caller ALREADY evaluated for `build_ladder`,
    handed on so each phase row can carry its clause list
    (:attr:`BoardRow.clauses`, `alpha-engine-config-I9921`) without this
    function evaluating a single gate itself. Re-reading them here would
    double every store read the clause set makes — the defect
    `alpha-engine-config-I9826` fixed in `gate_handler` — and would break
    "a gate reads; it never runs" the moment the two evaluations disagreed.
    `None` leaves every phase row's `clauses` `None`, which renders as "this
    build took no reading" rather than as an empty clause list.

    ``tracker_reader`` is the tracker adapter's `read_issue` unless a caller
    substitutes one — the ONE outbound call this render makes that is not to
    the store, and the only injectable seam in this function, because the
    phase-exit rows (:func:`_closing_rows`) grade the tracker's own
    open/closed state against the closing records in the store. It never
    raises: with no credential granted every one of those rows reads
    `UNMEASURABLE` carrying the command that grants it.

    ``human_touch`` is `alpha-engine-config-I10416`'s standing monthly
    reading — computed HERE, by default, over the render's own wall-clock
    month (:func:`_read_human_touch_count`), the same "self-load unless a
    caller substitutes one" shape :attr:`registry`/:attr:`declarations`
    already use, so every EXISTING caller of `build_board` gets
    `human_touch_count` on its board without a call-site change. It never
    raises: an unset archive or a read failure renders as `measured: false`
    with the reason named. Since 2026-09-13 it feeds TWO surfaces from the one
    read — the `human_touch_count` payload field and the standing autonomy ROW
    (:func:`_standing_rows`) — because Brian's ruling that day left the board
    as the only place the number is read at all, and a payload field no page
    renders is not a measurement anyone sees.
    """
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    # The RUN's trading day when the caller has one, never the wall clock.
    # `crucible board --trading-day 2026-08-28` re-rendering under today's
    # date would file the board at a key that disagrees with the manifest
    # beside it, and §4.12 makes the trading day THE key — a replay that
    # landed under the wrong one is indistinguishable from a duplicate.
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

    touch = (
        human_touch if human_touch is not None else _read_human_touch_count(store, moment.date())
    )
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
        # The template with the day substituted where there is one to
        # substitute. A literal `{trading_day}` left on the surface is the
        # fleet's documented placeholder gotcha: a key nobody can copy, and
        # indistinguishable from one that was never written.
        artifact=declaration.artifact.replace("{trading_day}", trading_day),
        means_when_red=declaration.means_when_red,
        last_read=reading.last_read,
    )


def _clause_views(reading: GateResult | None) -> tuple[dict[str, object], ...] | None:
    """One gate's clauses as plain dicts, or `None` when nothing was read.

    Plain dicts rather than `Clause` objects because this travels onto
    `board/{day}/board.json` and out to two consumers — the page and the
    morning report — and a surface that could only be read by importing
    `crucible.gate` is a contract only this repository can consume.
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
        # `phase.gate or phase.id` FABRICATES a key for every unregistered
        # phase: `gate_key` is keyed by the REGISTERED gate name, so
        # `gates/phase2/…` is a path no producer will ever write. Copying it
        # yields nothing, which is indistinguishable from a gate that ran and
        # produced nothing — the exact confusion this board exists to remove.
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

    A phase latched by its closing record reads `MET` on the ladder for good
    (`crucible.gate.read_phase_latch`) — the answer to phases decaying after
    they exited. The cost of that answer would be a regression nobody sees,
    so the latched phase's clauses are still read every render and this row
    carries them: `MET` while every one still holds, red the moment one does
    not. Declared for every latched phase, so "no regression" is a green row
    rather than an absent one. It clears only when the clause reads met again
    or the phase is explicitly reopened (`crucible.keys.reopen_record_key`).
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
        # One-time exit evidence (`crucible.gate.EXIT_ANCHORED_CLAUSES`) is
        # graded from the closing record, and the row says so rather than
        # implying today's window read it.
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
    """One row per §6 phase carrying a registered gate: the earliest day it
    can next read MET, and the clause setting that floor.

    `alpha-engine-config-I10494` deliverables 2 and 3. Declared for every
    registered-gate phase — never only phase 2 — so a render that took no
    reading is a red `UNMEASURED` row rather than an absent one, the same
    "fully declared" rule `_phase_rows` follows.

    **The setback comparison lives here, not in `crucible.gate`.** `evaluate`
    reads clauses; it does not compare two renders, and giving it a second
    store read (the previous day's own artifact) to do so would be a second,
    narrower contract living inside the function every caller trusts to only
    read what it was handed. This function already has the store and the
    trading day, so the comparison is one more read beside the ones
    `_closing_rows` already makes.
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

    # `alpha-engine-config-I11448`: the setback's CAUSE is a walk of the
    # CloudTrail archive (`crucible.gate._last_system_change`), measured
    # 2026-09-23 at 320 s for one call — and it was taken for every phase with
    # a previous-day artifact, before knowing whether there was a setback at
    # all, then thrown away on every day without one. Six of those put the
    # render past its 25-minute timeout. So the cause is read only once a
    # setback is found, and at most once per render: it names the last system
    # change, which is one fact about the system, not one per phase.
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

        # The setback comparison: read the PREVIOUS trading day's own gate
        # artifact, verbatim, never re-evaluated (`crucible.gate.
        # detect_earliest_satisfiable_setback`'s own contract). A missing or
        # unreadable previous artifact is the ordinary case on the first
        # render of a gate, or after a store outage, and reads as "nothing to
        # compare against" — never a fault of its own.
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
    """Is the dated gate reading of every registered gate still current?

    `alpha-engine-config-I10508`'s second deliverable, and the reason it is a
    row rather than a note. `I10492` made `crucible gate` read-only unless
    `--publish` is passed, and nothing in the automated path passed it, so
    `gates/{gate}/{trading_day}/gate.json` stopped being refreshed while
    remaining perfectly readable. **An old gate reading is indistinguishable
    from a current one** -- the only thing separating them is a date in a key
    nobody compares -- so the gap was silent for as long as nobody thought to
    compare it.

    Adding a scheduled publisher without this row would RELOCATE that gap
    rather than close it: a publisher that silently stops recreates exactly
    the same condition, and nothing would say so. `principles.md` §2.7 --
    a component emitting nothing is unobserved, not healthy, and *no data* is
    never rendered green.

    **Every not-fresh answer is RED, including every way of not knowing.**
    The states this row can take are exhaustive and none of them is MET
    unless every registered gate has a reading dated today or yesterday:

    * a gate with NO reading at all -> `UNMEASURED` (the producer has never
      run, or its artifacts were lost);
    * a gate whose newest reading predates the previous trading day ->
      `UNMET` (the producer has stopped);
    * a listing that could not be READ -> `UNMEASURABLE` (a store access
      failure, which is a fault in our access and not a fact about the
      producer -- the distinction this board argues hardest for);
    * a trading calendar that cannot resolve one day back -> `UNMEASURABLE`,
      because without it this row cannot say what "one trading day" means and
      must not guess.

    **The cadence is one trading day, and yesterday is admitted.** The
    publisher is the `gate-publish` job of `gate-close.yml`, cronned 23:00
    UTC, and the board renders at 21:30 UTC -- so on any given render the
    newest reading is normally YESTERDAY's, published after the previous
    board. Requiring today's would make this row red on every ordinary day,
    which is how a row gets ignored. Two trading days of silence is a real
    stop and reads red.
    """
    from crucible.calendar import previous_trading_day  # noqa: PLC0415 - avoids an import cycle
    from crucible.gate import GATES, gate_prefix, last_read  # noqa: PLC0415 - same cycle

    row_id = "producer:gate-readings-fresh"
    section = "producers"
    title = "dated gate readings are current"
    # The PREFIX this row lists, not a templated key: a board artifact cell is
    # a store key a reader can paste, and an unsubstituted `{gate}` placeholder
    # in it is the defect `test_no_row_leaves_an_unsubstituted_placeholder`
    # exists to catch. The per-gate keys are named in `detail` instead, where
    # they are concrete.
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
        # UNMEASURABLE, not a pass. Without the previous trading day this row
        # cannot say what "one trading day old" means, and a freshness check
        # that cannot resolve its own window must say so rather than pick the
        # answer that happens to be green.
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

    # Order matters: an access failure is a fault in OUR access and outranks
    # every fact about the producer, because under it we do not KNOW the
    # producer's state. Absence outranks staleness for the same reason -- a
    # gate with no reading at all is a stronger statement than one with an
    # old one.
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
    """One row per §6 phase: do the tracker and the store agree it exited?

    `alpha-engine-config-I9967` deliverable 2's teeth. The phase rows above
    read the GATE; these rows read the two records of a phase's EXIT — the
    durable `gates/{phase}/closing.json` this repository writes, and the
    open/closed state of the phase issue a human sets — and render every way
    they can disagree.

    The state that matters, and the one that has already happened: a phase
    issue CLOSED with no closing record beside it. That is
    `alpha-engine-config-I9757` exactly, and it renders `UNMET` here on every
    daily board until somebody either files the record or reopens the issue.

    An unreadable tracker is `UNMEASURABLE`, never green and never quietly
    `PLANNED`: until the credential is granted this row's detail carries the
    operator command that grants it, which is the detector standing behind
    that grant (`pull-request-policy` §4.2 form 3).
    """
    from crucible.gate import (  # noqa: PLC0415 - avoids a module import cycle
        PHASES,
        TRACKER_REPO,
        closing_reading_refusals,
        tracker_adapter,
    )
    from crucible.keys import closing_record_key  # noqa: PLC0415 - symmetry with the above

    def read_issue(repo: str, issue: int) -> _IssueRead:
        # The lib adapter's lenient face: never raises, and an access fault
        # is its own third fact (`IssueRead.access_problem`), rendered
        # UNMEASURABLE below rather than as a met-or-unmet verdict.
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
        f"it. Reconcile by filing the record (`crucible gate --gate {phase.id} "
        f"--run-mode live --store <uri>`, which posts the reading to the issue) or by "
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
    if issue.problem is not None:
        # The tracker half is unreadable, so this row CANNOT be graded — even
        # when the record is present, because "filed and the issue is closed"
        # and "filed and the issue is still open" are different rows and this
        # render cannot tell them apart. UNMEASURABLE, with the remedy.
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
    document = record.document or {}
    problems = refusals(document, phase_id=phase.id)
    if problems:
        return row(
            "UNMET",
            f"the closing record at {key} does not justify an exit: {'; '.join(problems)}",
        )
    if issue.closed:
        return row(
            "MET",
            f"{phase.tracker} is closed and {key} records the reading that justified it: "
            f"{document.get('clauses_met')}/{document.get('clauses_total')} clauses met on "
            f"trading day {document.get('trading_day')}, at commit {document.get('commit')}.",
        )
    return row(
        "MET",
        f"{key} records a MET reading on trading day {document.get('trading_day')} and it "
        f"has been posted to {phase.tracker}, which is still open. Closing a phase issue "
        "is Brian's authority and no machine does it.",
    )


def _ladder_detail(ladder_row: PhaseRow) -> str:
    """The ladder's own words, or a statement of what it could not say.

    `PhaseRow.detail` is required to be populated by `build_ladder`; the
    fallback exists so an empty one renders as a named gap rather than as a
    row with a blank explanation, which `BoardRow.__post_init__` would reject
    outright and take the whole board down over one row.
    """
    if ladder_row.detail.strip():
        return ladder_row.detail
    return (
        f"the ladder placed this phase {ladder_row.state} (gate {ladder_row.gate_state}) "
        "and supplied no detail — the state is usable, the reason is missing"
    )


def _schedule_rows(ladder: Ladder | None, trading_day: str) -> list[BoardRow]:
    """One row per plan §6.1 milestone (`alpha-engine-config-I9914`).

    Each row quotes the ladder reading of the phase the milestone names —
    never a second evaluation of that phase's clauses. Closed three-way state:

    * ``MET``     — the named phase's ladder row already reads `MET`, on or
                    before the milestone's own trading-day anchor.
    * ``UNMET``   — the trading day being rendered is on or past the
                    milestone's anchor and the phase has not read `MET`. The
                    row's own detail begins with `OVERDUE` (`morning.py`
                    repeats that word as the first word of its line for the
                    same row).
    * ``PLANNED`` — the anchor is still ahead. There is no reader to register
                    for a schedule row (`Declaration.reader`, `board.yaml`'s
                    contract) because a milestone is never read from the
                    store on its own account; the row still names the date
                    and the phase/clause it is waiting on, which is the same
                    information `planned_because` carries for a declared row.

    A milestone naming a phase absent from the supplied ladder — or no ladder
    at all — renders `UNMEASURED`, exactly like `_phase_rows` does for the
    same absence: a row this build could not read is red for a reason about
    the RENDER, never silently promoted to `PLANNED` or `MET`.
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
            # The ladder read this phase, but the reading itself is
            # UNMEASURED (no registered gate yet) — a breach can only be
            # derived from a reading that exists, so this renders UNMEASURED
            # regardless of the date, never a date-driven UNMET.
            state = "UNMEASURED"
            quote = f"waiting on {phase.id}, which has no reading"
        else:
            quote = (
                f"{phase.id} {phase_row.clauses_met}/{phase_row.clauses_total}"
                if phase_row.clauses_total
                else f"{phase.id} {phase_row.gate_state}"
            )
            # `exited`, not `gate_state == "MET"`: a phase latched by its
            # closing record met its milestone, whatever today's live reading.
            state = "MET" if phase_row.exited else None

        if state is None:
            # Strictly PAST the anchor: the anchor day itself is the session
            # the milestone measures (rule 3), so the milestone is not yet
            # overdue on that day — only once a later trading day is reached.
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
    """`alpha-engine-config-I12024`: one grey `DECLARED_OFF` row per ruled slot bench,
    `cutover:slot_m_bench`.

    "M temporarily benched at zero weight until a rebuilt arm passes the gate
    (ruled 2026-10-18 …)". A decision, so
    grey and never red: rendering a ruling as a defect is how a board trains
    its reader to ignore it (the `DECLARED_OFF` note above). The row exists
    only while a bench is FILED — a slot nobody benched has nothing to
    declare, and inventing a row for it would be a claim nobody ruled.

    A record that is filed and cannot be honoured is the opposite of a
    decision, and red: `UNMEASURABLE` when it does not read as a bench,
    `UNMET` when it benches an arm the pointer no longer names. The readers
    that serve the book (`crucible.slots.strategy.resolve_session`) refuse
    both loudly too.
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
                # `cutover`, not a new `slot` source: the bench is a phase-4
                # cutover ruling, and every source in `SOURCES` must contribute
                # a row on every render — a source that appears only while a
                # bench is filed would read as unwired the rest of the time.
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
    """`alpha-engine-config-I10498` deliverable 2: red when the live
    `feature_version()` names a prefix shallower than another version's, or
    absent entirely. Not sourced from `components.yaml` — this compares two
    facts already visible to `store.list_keys`, never the output of a job —
    so it is registered directly here rather than through the component
    registry, the same way `_declared_row` covers a plan objective with no
    registry row of its own.

    Reads; never runs, and never raises out of the render: a listing failure
    (a denied credential, an unreachable store) is a statement about OUR
    access and renders `UNMEASURABLE`, distinct from `UNMET` — a real
    comparison that came back shallow or absent.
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
    """`alpha-engine-config-I10693`: red when a catalogue column is null on
    half or more rows of a sampled session of the live version, past that
    column's declared source boundary — the completeness gap
    `_feature_layer_depth_row` cannot see, since depth counts objects,
    never contents. Sibling row, same posture: a read failure renders
    `UNMEASURABLE`, never folded into a false green.

    Measured 2026-09-13 (`alpha-engine-config-I10688`): the depth row read
    GREEN over `features/v6df3c0a27b70` while
    `residual_momentum_252d_skip21d_ratio` was null for 903 of 903 tickers on
    all 536 sessions the layer held. This row is what would have caught it.

    Measured 2026-09-17 (`alpha-engine-config-I10721`): this row was UNMET
    naming session 2022-01-03, a head-of-history band no heal can repair,
    while 92 sessions of dead fundamentals sat inside the same reading. A red
    that cannot go green carries no information, and the hole surviving three
    days is the proof. Declared source boundaries are what separate the two.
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
    """`alpha-engine-config-I10733`: red when the live feature layer was not
    compiled end to end by the production point-in-time source. Third sibling
    of the depth and completeness rows, same posture: a read failure renders
    `UNMEASURABLE`, never folded into a false green.

    Measured 2026-09-17: `features/v553618c991dd` held 1,180 sessions, 92 of
    which (2025-07-09..2025-11-14) were compiled by `v1-snapshots` while every
    neighbour used `edgar-filing-date` — a heal chunk that booted a release
    predating the EDGAR switch. Those 92 sessions carry 11 unmeasured columns
    and four null attractiveness pillars each. `data/{day}/coverage.json`
    recorded the source correctly for every one of them from the moment they
    were written; nothing read it. This row is what reads it.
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


#: The standing SLO rows, keyed by the `crucible.gate` clause name each one
#: renders — and the DECLARATION each row needs that a `Clause` does not
#: carry: a title a reader can scan, a fallback artifact for the render where
#: the clause names no key (a clean `pages_within_ceiling` has no incidents to
#: cite, and a row with no artifact is refused by `BoardRow.__post_init__`),
#: and what red means.
#:
#: Keyed by clause name and checked against `crucible.gate.STANDING_SLOS` at
#: import, so a clause added to or removed from that tuple is a loud failure
#: here rather than a row that silently stops rendering.
# Cost boundary: Brian ruling 2026-10-05, alpha-engine-config-I12022.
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
    """One state rule for every standing row, in ONE place.

    `UNMEASURABLE` outranks `MET`: a zero nobody could verify is never a clean
    reading (principle 7). Written once rather than at each row, because the
    two rows that would otherwise each carry this conditional are exactly the
    place a "0 is fine" would be reintroduced on one of them only.
    """
    if unmeasurable:
        return "UNMEASURABLE"
    return "MET" if met else "UNMET"


def _standing_rows(store: Store, trading_day: str, touch: HumanTouchReading) -> list[BoardRow]:
    """The standing SLO rows — measured every render, gating nothing.

    Brian's ruling of 2026-09-13 took three calendar-floored readings off
    phase 2's exit gate and kept every one of them as a standing reading (see
    `crucible.gate._phase2` for the ruling verbatim). This function is where
    "kept" is made true: a removal that left them unrendered would be the
    deletion the ruling explicitly did not ask for, and the three numbers
    would stop being read the day the phase closed.

    Two of the three come from `crucible.gate.standing_slo_clauses`, evaluated
    over phase 2's own window. The third — the autonomy reading — is the
    `HumanTouchReading` this render already took
    (`alpha-engine-config-I10416`), never a second walk of the same CloudTrail
    archive: one archive, one number, two windows would be two answers to one
    question on one page.

    Reads; never runs, and never raises: `standing_slo_clauses` returns
    contained clauses, and a read failure renders `UNMEASURABLE` — red, and
    distinct from a clean `UNMET`.
    """
    from crucible.gate import standing_slo_clauses  # noqa: PLC0415 - heavy, one call site

    rows = [
        BoardRow(
            id="standing:human_touch_count",
            source="standing",
            section="standing SLO — unattended operation",
            title="no human mutating call reaches the v2 system",
            # A non-zero count is UNMET and an unreadable archive is
            # UNMEASURABLE; a zero we could not verify is NEVER green. That is
            # the whole reason `HumanTouchReading.measured` exists.
            state=_standing_state(met=touch.count == 0, unmeasurable=not touch.measured),
            detail=f"{touch.month}: {touch.detail}",
            surface="crucible board",
            # Named generically, never as the archive's URI: this page is
            # published, and the bucket is an infrastructure identifier this
            # tree does not carry (`crucible/AGENTS.md`, Visibility).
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
    """Refuse a declaration table that is not exactly `gate.STANDING_SLOS`.

    A function rather than an import-time `assert`, for the reason
    :func:`_check_total` gives: `assert` is compiled out under `python -O`,
    and `tests/test_board_standing_slos.py` calls this with a mismatched set
    so the guard itself is known to fire.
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
    """`board/current.json` and every dated board key — one producer for
    both. Validated through `BoardCurrentDocument` before it is serialised
    (`alpha-engine-config-I10697`): the document this writes is exactly the
    one `_read_previous_board` hands back to the next render as `previous`,
    so a shape this producer could not itself construct through the model
    must never reach a store key that a later render treats as trustworthy.
    """
    body = board.to_dict()
    BoardCurrentDocument.model_validate(body)
    return json.dumps(body, indent=2, sort_keys=True).encode() + b"\n"


# ── The digest: deltas, not absolute state ────────────────────────────────


@dataclass(frozen=True)
class RowDelta:
    """One row that changed between two boards.

    ``was`` is `None` for a row that APPEARED and ``now`` is `None` for one
    that VANISHED. Both are reported, and a vanished row is a finding rather
    than a quiet omission: the row set is derived from declarations, so a row
    disappearing means a declaration disappeared.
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
    """What changed since the last board.

    **The digest reports deltas, not absolute state.** A board reading almost
    entirely `PLANNED` for weeks is correct, and is also the thing people stop
    opening; the delta is the part that stays worth reading. The absolute
    board is one click away and does not need to be retold daily.

    A `previous` of `None` — the first ever run — yields no deltas rather than
    a full board's worth of `appeared` rows, which would be noise on the one
    day the board itself is the news.

    `previous` is validated through `BoardCurrentDocument`
    (`alpha-engine-config-I10697`) before anything is read off it: a row
    missing `state` or carrying an unknown field now raises a named
    `pydantic.ValidationError` here, at the boundary, rather than a bare
    `KeyError` inside the dict comprehension below.
    """
    if previous is None:
        return []
    doc = BoardCurrentDocument.model_validate(previous)
    before = {row.id: row.state for row in doc.rows}
    after = {row.id: row.state for row in current.rows}
    # `alpha-engine-config-I10872`: a component row that is RUNNING or ARMED in
    # EITHER board is schedule phase, not a move. A board rendered at 21:30Z
    # reads most components RUNNING; against one rendered after the arc, every
    # one of them would otherwise be reported as a regression.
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

#: Every state gets its own colour. Uniform red is the failure mode named on
#: the issue: if "not built yet", "built and failing" and "cannot be measured"
#: render identically, the reader stops distinguishing them and then stops
#: looking. `UNMEASURABLE` is deliberately the loudest thing on the page —
#: it is the only state that is about US rather than about the system.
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
    """One page, every declared row, grouped by source.

    The headline is the RED count, not the green one. A board that leads with
    "3 of 40 met" on day one leads with a number that looks like failure and
    is in fact the plan; a board that leads with what is not yet measurable
    leads with the thing that can be acted on.

    **This page is the detailed artifact; the Telegram report is a pointer to
    it** (`alpha-engine-config-I9921`, Brian 2026-09-03: *"I don't find the
    report detailed enough"*). Everything the message has to truncate to fit
    4096 characters is here in full — every row's store key and last-read
    stamp, every phase's per-clause state and reason, the acceptance clause
    list, and the §6.1 schedule.

    ``acceptance`` is the `report/acceptance/{day}.json` document
    (`crucible.keys.acceptance_reading_key`) when one could be read, and
    ``acceptance_note`` says why not when it could not. Both, never one: a
    page that simply omitted the section when the artifact was missing would
    render identically to one whose producer broke, and §12 rule 3's only
    progress figure is the last number this page may go quiet about.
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
    """One row's gate clauses, each with its own state and reason.

    Three renderings, because `None`, `()` and a populated list are three
    different facts (:attr:`BoardRow.clauses`) and a page that showed nothing
    for the first two would make an unread gate look like a gate with no
    conditions.
    """
    if row.clauses is None:
        # Only phase rows ever carry a clause list; saying "no reading" under
        # every objective and component row would be noise, not honesty.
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
    """§12 rule 3's one progress figure, and the clauses behind it.

    Never omitted. When the artifact cannot be read the section states that
    in the words the reader needs — an absent section and a broken producer
    look identical, and this is the one number the plan calls progress.

    **The completeness rule is not stated here.** It is
    `crucible.keys.parse_acceptance_reading`, which `crucible.morning` reads
    the same artifact through, so this page and the message that links to it
    cannot disagree about whether a document is a reading. They did: the
    adversarial review on `alpha-engine-config-I9921` fed ONE document to both
    and got `acceptance count: not on any artifact` in the message beside
    `21 met / 2 unmet / 1 unmeasurable ... at commit UNKNOWN` on the page,
    because this reader required only the three integers and rendered an
    absent `commit` as the literal `UNKNOWN`. A commit is what makes the
    count reproducible (plan §6 rule 2); `UNKNOWN` in its place is a figure
    nobody can check, printed under a link that says it does not exist.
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

    **A replay must not clobber the pointer with an older board.** Measured on
    this branch before the guard existed: `crucible board --date 2026-09-01`
    then `--date 2026-08-28` left `current.json` reading 2026-08-28, and that
    key is what the fleet-console adapter reads
    (`alpha-engine-config-I9800`) and what the workflow's summary step
    downloads. The dated key is always written; only the POINTER is guarded,
    for the same reason `crucible.release` guards its release pointer rather
    than its releases.

    An unreadable incumbent does NOT license a move. "I could not read what is
    there" is not "what is there is older", and on a pointer those two want
    opposite actions. "Unreadable" is `previous is None` — `_read_previous_board`
    already collapsed a missing key and a failed read to that one value, and
    both are handled above. Once `previous` is an actual dict it was read
    successfully, and `alpha-engine-config-I10697` routes it through
    `BoardCurrentDocument` before anything is indexed off it: a document
    missing `trading_day` (or carrying an unknown field) now raises a named
    `pydantic.ValidationError` here, replacing the hand-rolled
    `isinstance`/truthiness check this migration retires everywhere else.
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
