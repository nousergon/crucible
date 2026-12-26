"""The observability registry, read as data.

Normative source: plan §9.2, §4.6, §4.12.

`components.yaml` is the declaration; this module is the only reader. It
exists so the deadline table has exactly one parser: §4.6's absence condition
resolves a deadline against the trading calendar, and a deadline expressed as
English prose would need that parse written twice — once in the alerter and
once in whatever reads the file next — which is the contract-restated-twice
shape that has already drifted elsewhere in the fleet.

**Deadlines are structured, and the sentence is rendered from the structure.**
The YAML carries an anchor and an offset; :meth:`Deadline.describe` produces
"3h after the close of trading day 2026-08-28". The prose is therefore a
projection of the data rather than a second copy of it, and the two cannot
disagree.

**Three anchors, exhaustively.** Adding one is a design change visible in a
diff, for the same reason the two page conditions are a closed set. The third,
`next_open_plus`, was that change (alpha-engine-config-I12353): `trader.session`
binds its manifest to trading day d but RUNS on the next session's morning, so
neither "after d's close" nor "the calendar day after d" can say when it is
late on a Friday or before a holiday.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import yaml

from crucible.calendar import assert_trading_day, is_week_final_trading_day, next_trading_day
from crucible.models import ComponentsDocument

__all__ = [
    "ANCHORS",
    "CADENCES",
    "Cadence",
    "Component",
    "DISPATCHES",
    "DISPATCH_VERIFIERS",
    "Deadline",
    "LIFECYCLES",
    "NYSE_TZ",
    "REGISTRY_PATH",
    "load_registry",
    "scheduled_components",
]

REGISTRY_PATH = Path(__file__).parent / "components.yaml"

NYSE_TZ = ZoneInfo("America/New_York")

#: The regular NYSE close. Half-day sessions close at 13:00 ET; the deadline
#: table anchors on the *regular* close on purpose — a deadline that moved
#: three hours earlier on a half day would page for an artifact that was
#: never late, and the half-day list is not a thing an operator carries in
#: their head at 3am.
REGULAR_CLOSE = dt.time(16, 0)

#: The regular NYSE open, the base of a `next_open_plus` deadline. Every
#: session opens at 09:30 ET, half days included, so this one has no
#: half-day caveat.
REGULAR_OPEN = dt.time(9, 30)

#: `date.weekday()` of the Saturday the weekly work runs on.
SATURDAY = 5

#: Exhaustive. `close_plus` is "T hours after the close of trading day d";
#: `next_calendar_day_at` is "HH:MM ET on the calendar day after trading day
#: d" — which for a Friday d is the Saturday the weekly work runs on, and
#: for a weekly row is that Saturday in a holiday week too;
#: `next_open_plus` is "T hours after the open of the first SESSION after
#: trading day d" — which for a Friday d is Monday's open, or Tuesday's when
#: Monday is a holiday. It is read from the trading calendar
#: (:func:`crucible.calendar.next_trading_day`), never from a weekday number,
#: and it exists for the one shape the other two cannot state: a job that
#: binds to d and runs the next session's morning (`trader.session`,
#: alpha-engine-config-I12353). Under `close_plus` its Friday deadline would
#: fall on a weekend it was never going to run in.
Anchor = Literal["close_plus", "next_calendar_day_at", "next_open_plus"]
ANCHORS: tuple[str, ...] = ("close_plus", "next_calendar_day_at", "next_open_plus")

#: The anchors whose `offset_hours` is the required field.
OFFSET_ANCHORS: tuple[str, ...] = ("close_plus", "next_open_plus")

#: §8.3 of observability-policy: DISABLED and RETIRED are DECLARED, never
#: inferred. A job inferred to be retired because it stopped producing is
#: indistinguishable from one that broke.
LIFECYCLES: tuple[str, ...] = ("ACTIVE", "DISABLED", "RETIRED")

#: WHO starts a scheduled job. Exhaustive, and declared per row rather than
#: inferred from the schedule string: `arc` means the weekly driver runs it as
#: a stage (`crucible.weekly`), `scheduler` means it has an EventBridge
#: schedule of its own, `github-actions` means a cron in this repository's own
#: `.github/workflows/` starts it. Before this field existed, six rows said
#: "weekly, Saturday" and exactly one of them was dispatched by anything — the
#: other five were declared, deadlined, watched for absence, and started by
#: nobody. A schedule string is a description; this is the wiring.
#:
#: `github-actions` was added 2026-09-02 (alpha-engine-config-I9878) because
#: `board` declared `scheduler` while a GitHub Actions cron actually started
#: it — a value that named the wrong starter, which is the same blindness one
#: layer up. It is a real value and not a hole: every `github-actions` row
#: must have a matching cron in `.github/workflows/`, and every scheduled
#: workflow must map to such a row, asserted in BOTH directions by
#: `nous-ergon-ops/tests/crossrepo/test_crucible_dispatch_lockstep.py`. A
#: value verified in only one direction would be a suppression wearing a
#: field name.
#:
#: `box-timer` was added 2026-10-17 (alpha-engine-config-I12353): the
#: trader's jobs are started by systemd timers on the executor box
#: (`nousergon/crucible-executor` `infrastructure/systemd/`), which is none of
#: the other three. While `trader.session` had no value to declare it sat at
#: `dispatch: null`, so no deadline was allowed and a unit that died before
#: writing its manifest paged nobody. A `box-timer` row names its timer in
#: `dispatch_unit`, so the cross-repo pairing has a declared name to check.
#:
#: Each value is declared together with the tests that verify its wiring. The
#: cross-repository identifiers are resolved by nous-ergon-ops; Crucible's
#: guard resolves the tests that live here and checks every identifier's shape.
DISPATCH_VERIFIERS: dict[str, tuple[str, ...]] = {
    "arc": ("tests/test_weekly.py::TestDerivation::test_the_arc_is_every_row_that_declares_it",),
    "scheduler": (
        "nous-ergon-ops/tests/crossrepo/test_crucible_dispatch_lockstep.py::"
        "test_every_declared_schedulable_job_is_actually_scheduled",
    ),
    "github-actions": (
        "nous-ergon-ops/tests/crossrepo/test_crucible_dispatch_lockstep.py::"
        "test_every_scheduled_workflow_is_named_by_a_registry_row",
    ),
    "box-timer": (
        "tests/test_trader_session_deadline.py::TestTheRowIsScheduled::"
        "test_it_names_the_box_timer_that_starts_it",
        "tests/test_trader_reconcile_deadline.py::TestTheRowIsScheduled::"
        "test_it_names_the_box_timer_that_starts_it",
    ),
}
DISPATCHES: tuple[str, ...] = tuple(DISPATCH_VERIFIERS)

#: WHICH trading days a deadline is due on. Exhaustive, and a machine field
#: rather than a reading of the prose `schedule` string. `daily` is every
#: trading day; `weekly` is the last session of each calendar week — the day
#: a weekly job's manifest binds to (Friday, or Thursday when Friday is a
#: holiday), never a weekday literal.
#:
#: It exists because its absence was a measured false-alarm generator: with
#: only an anchor and a time, :func:`crucible.alerts.evaluate_absence` graded
#: every scheduled row on every trading day, so the eight rows reading
#: `schedule: weekly, Saturday` paged ABSENCE on the four weekdays they were
#: never going to run. The 2026-09-08 page carried twenty-two members and
#: seven of them were that. A cadence that lives only in prose is a cadence
#: nothing enforces.
CADENCES: tuple[str, ...] = ("daily", "weekly")
Cadence = Literal["daily", "weekly"]


@dataclass(frozen=True)
class Deadline:
    """When a scheduled job's manifest must exist, relative to a session.

    Resolved, never approximated: :meth:`due_at` returns an aware UTC instant
    for a given trading day, so "is it late" is a comparison rather than a
    judgement.
    """

    anchor: Anchor
    #: See :data:`CADENCES`. No default: a deadline that does not say which
    #: days it is due on is the defect this field repairs, and a default
    #: would let an omission read as a declaration.
    cadence: Cadence
    offset_hours: float | None = None
    at: dt.time | None = None

    def __post_init__(self) -> None:
        if self.cadence not in CADENCES:
            raise ValueError(
                f"{self.cadence!r} is not a deadline cadence. There are exactly "
                f"{CADENCES}; a third is a design change, not a config value."
            )
        if self.anchor not in ANCHORS:
            raise ValueError(
                f"{self.anchor!r} is not a deadline anchor. There are exactly "
                f"{ANCHORS}; a third is a design change, not a config value."
            )
        if self.anchor in OFFSET_ANCHORS and self.offset_hours is None:
            raise ValueError(f"a {self.anchor} deadline needs offset_hours")
        if self.anchor == "next_calendar_day_at" and self.at is None:
            raise ValueError("a next_calendar_day_at deadline needs `at`")

    def applies_on(self, trading_day: dt.date) -> bool:
        """Is this row due on ``trading_day`` at all?

        Asked BEFORE :meth:`due_at`, and separately from it: "by when" and
        "on which days" are two questions, and collapsing them is what let a
        weekly row be graded — and paged — on a Tuesday.

        A `weekly` row is due on the last session of each calendar week,
        because that is the trading day its manifest binds to. Read from the
        calendar (:func:`crucible.calendar.is_week_final_trading_day`), never
        from a weekday number, so a short holiday week moves the due day
        instead of losing it.
        """
        assert_trading_day(trading_day, context=f"deadline cadence {self.cadence}")
        if self.cadence == "daily":
            return True
        return is_week_final_trading_day(trading_day)

    def due_at(self, trading_day: dt.date) -> dt.datetime:
        """The UTC instant by which trading day ``trading_day``'s manifest
        must exist.

        ``trading_day`` is asserted to be a session first. Resolving a
        deadline against a non-session would produce a plausible instant for
        a day the market never opened, and the page that followed would be
        for an artifact nothing was ever going to write.
        """
        assert_trading_day(trading_day, context=f"deadline anchor {self.anchor}")
        if self.anchor == "close_plus":
            assert self.offset_hours is not None  # narrowed by __post_init__
            base = dt.datetime.combine(trading_day, REGULAR_CLOSE, tzinfo=NYSE_TZ)
            return (base + dt.timedelta(hours=float(self.offset_hours))).astimezone(dt.UTC)
        if self.anchor == "next_open_plus":
            # The next SESSION, from the calendar: a Friday d resolves to
            # Monday's open, and a Monday holiday moves it to Tuesday's, so a
            # weekend or a holiday raises no page without anyone muting it.
            session = next_trading_day(trading_day)
            assert self.offset_hours is not None  # narrowed by __post_init__
            base = dt.datetime.combine(session, REGULAR_OPEN, tzinfo=NYSE_TZ)
            return (base + dt.timedelta(hours=float(self.offset_hours))).astimezone(dt.UTC)
        # next_calendar_day_at. Calendar, deliberately: this is a wall-clock
        # scheduling quantity, which is one of §4.12's exhaustive exceptions.
        assert self.at is not None  # narrowed by __post_init__
        return dt.datetime.combine(
            self._calendar_day_after(trading_day), self.at, tzinfo=NYSE_TZ
        ).astimezone(dt.UTC)

    def _calendar_day_after(self, trading_day: dt.date) -> dt.date:
        """The wall-clock day a `next_calendar_day_at` row runs on.

        Daily: the next calendar day. Weekly: the Saturday that ends the
        week, which is when the weekly work is scheduled. For a Friday d the
        two agree. In a week whose Friday is a holiday the week's final
        session is Thursday, and "the day after" would be the holiday Friday,
        a day nothing runs on: 2026-12-24's twelve weekly rows paged on the
        evening of 12-25 for a run due on 12-26. A weekly row's final
        session is always Monday to Friday, so this is one to five days on.
        """
        if self.cadence == "daily":
            return trading_day + dt.timedelta(days=1)
        return trading_day + dt.timedelta(days=SATURDAY - trading_day.weekday())

    def describe(self, trading_day: dt.date | None = None) -> str:
        """The operator-facing sentence, rendered FROM the structure.

        Not stored beside it: a sentence stored beside the data it describes
        is a second declaration, and the fleet has measured what happens to
        those.
        """
        day = trading_day.isoformat() if trading_day else "d"
        # The cadence is part of the sentence, not a separate fact an operator
        # has to go and look up: "absent, and it was due weekly" and "absent,
        # and it was due every day" call for different next actions.
        every = "every trading day" if self.cadence == "daily" else "each week's final session"
        if self.anchor == "close_plus":
            hours = self.offset_hours
            rendered = f"{hours:g}h"
            return f"{rendered} after the close of trading day {day} ({every})"
        if self.anchor == "next_open_plus":
            rendered = f"{self.offset_hours:g}h"
            return (
                f"{rendered} after the open of the first session after trading day {day} ({every})"
            )
        assert self.at is not None
        when = "calendar day" if self.cadence == "daily" else "Saturday"
        return f"{self.at.strftime('%H:%M')} ET the {when} after trading day {day} ({every})"

    @classmethod
    def from_yaml(cls, raw: Mapping[str, object] | None) -> Deadline | None:
        if raw is None:
            return None
        at = cast("str | None", raw.get("at"))
        if "cadence" not in raw:
            # `raw["cadence"]`'s own KeyError would name the key and nothing
            # else. A deadline row that predates this field is the exact state
            # the field exists to make unrepresentable, so it says so.
            raise ValueError(
                "a deadline row declares no `cadence`. Every deadline says which "
                f"trading days it is due on — one of {CADENCES} — because a row "
                "that only says 'by when' is graded on every trading day, which is "
                "how eight weekly rows came to page ABSENCE four times a week."
            )
        return cls(
            anchor=cast("Anchor", raw["anchor"]),
            cadence=cast("Cadence", raw["cadence"]),
            offset_hours=cast("float | None", raw.get("offset_hours")),
            at=dt.time.fromisoformat(at) if at else None,
        )


@dataclass(frozen=True)
class Component:
    """One registry row. Every field is required, including the null ones.

    A component with no row is unobserved, not healthy; a row with an
    *omitted* signal class is indistinguishable from a forgotten one, which
    is why `signals` carries all five with explicit nulls.
    """

    name: str
    description: str
    lifecycle: str
    signals: dict[str, str | None]
    log_location: str
    log_retention_days: int | Literal["forever"]
    alert_channel: str
    console_surface: str
    artifact_retention: str
    schedule: str | None
    deadline: Deadline | None
    #: `arc` | `scheduler` for a scheduled row, `None` for an on-demand one.
    #: Required of every scheduled row IN THE FILE — enforced by
    #: :func:`load_registry`, not by `__post_init__`, because the YAML is the
    #: declaration surface and the dataclass is a value object a test may
    #: construct for one narrow purpose.
    #: The cross-repo half of this contract — that every `scheduler` row has a
    #: real `AWS::Scheduler::Schedule`, no `arc` row has one, and every
    #: `github-actions` row has a real cron in `.github/workflows/` (and every
    #: scheduled workflow has such a row) — is asserted in `nous-ergon-ops`
    #: against the CloudFormation template and this repo's workflows, because
    #: that is where the other half of each pair lives.
    dispatch: str | None = None
    #: WHICH workflow file starts a `github-actions` row — the basename only,
    #: e.g. `board.yml`. Required on exactly those rows and forbidden on every
    #: other, enforced by :func:`load_registry`.
    #:
    #: It exists because the link has to be something a workflow DECLARES.
    #: The first version of the cross-repo guard matched `crucible <job>` in
    #: each step's `run:` body, and an adversarial review defeated it by
    #: commenting the command out: the board rendered nothing and the guard
    #: read green. `tests/test_workflow_triggers.py` already records the
    #: general result, from five rounds against a different guard — any
    #: predicate over a `run:` body is a partial shell parser, and a partial
    #: shell parser is a denylist of the syntax someone thought of. So the
    #: workflow is named here, in the file whose whole job is declaring
    #: wiring, and the naming is checked BOTH ways: no row may name a
    #: workflow that does not exist or carries no cron, and no workflow
    #: carrying a cron may go unnamed.
    #:
    #: What this proves and what it does not: that the declared starter
    #: EXISTS, exactly as the `scheduler` half proves an
    #: `AWS::Scheduler::Schedule` exists with this job in its `Target.Input`.
    #: Neither half proves the started thing does its work — no structural
    #: artifact in either system encodes that. That is `absence_watched_by`'s
    #: question, and it is answered by the missing artifact rather than by
    #: reading a schedule or a workflow.
    dispatch_workflow: str | None = None
    #: WHICH systemd timer starts a `box-timer` row, e.g.
    #: `alpha-engine-trader-session.timer`, the basename of a unit in
    #: `nousergon/crucible-executor` `infrastructure/systemd/`. Required on
    #: exactly those rows and forbidden on every other, the same rule as
    #: `dispatch_workflow` and for the same reason: a starter has to be a
    #: name something can check (alpha-engine-config-I12353).
    dispatch_unit: str | None = None
    #: WHO would notice this row's absence. Almost always `alerts.sweep`.
    #: The two exceptions are the sweep itself (a sweep that never ran
    #: cannot report itself missing) and the heartbeat, whose watcher is
    #: `operator` — because if the alerting path is dead, so is any machine
    #: watcher living inside it. Declared per row so the exception is
    #: visible in the file rather than being a name embedded in the
    #: alerter, and so a row can never end up watching itself.
    #:
    #: REQUIRED IN THE FILE (`alpha-engine-config-I10970`). The default here
    #: is `dispatch`'s precedent and nothing more: the YAML is the declaration
    #: surface and `crucible.models.ComponentRow` refuses a row that omits the
    #: key, while this dataclass stays a value object a test may construct for
    #: one narrow purpose. Until I10970 the default lived on BOTH, `holdout`
    #: omitted the key, and the board and the console rendered a coverage
    #: claim the file never made.
    absence_watched_by: str = "alerts.sweep"

    @property
    def scheduled(self) -> bool:
        return self.schedule is not None

    def __post_init__(self) -> None:
        if self.dispatch is not None and self.dispatch not in DISPATCHES:
            raise ValueError(f"{self.name}: dispatch {self.dispatch!r} not in {DISPATCHES}")
        if (self.dispatch == "github-actions") != (self.dispatch_workflow is not None):
            raise ValueError(
                f"{self.name}: dispatch_workflow is required on a `github-actions` row "
                f"and forbidden on any other, and this row has dispatch "
                f"{self.dispatch!r} with dispatch_workflow {self.dispatch_workflow!r}. "
                "A `github-actions` row naming no workflow could not be verified "
                "against anything, and a name on a row nothing reads it for is a "
                "second declaration that can drift."
            )
        if (self.dispatch == "box-timer") != (self.dispatch_unit is not None):
            raise ValueError(
                f"{self.name}: dispatch_unit is required on a `box-timer` row and "
                f"forbidden on any other, and this row has dispatch {self.dispatch!r} "
                f"with dispatch_unit {self.dispatch_unit!r}. A `box-timer` row naming "
                "no timer could not be checked against the box's units."
            )
        if self.dispatch_unit is not None and not self.dispatch_unit.endswith(".timer"):
            raise ValueError(
                f"{self.name}: dispatch_unit {self.dispatch_unit!r} is not a systemd "
                "timer basename (`<name>.timer`). The row names the thing that STARTS "
                "the job, and on the box that is the timer, not its service."
            )
        if self.lifecycle not in LIFECYCLES:
            raise ValueError(f"{self.name}: lifecycle {self.lifecycle!r} not in {LIFECYCLES}")
        if self.scheduled and self.deadline is None:
            raise ValueError(
                f"{self.name} is scheduled but declares no deadline — its absence could "
                "never page, which is the blindness §4.6 exists to remove."
            )
        if self.absence_watched_by == self.name:
            raise ValueError(
                f"{self.name} declares itself its own absence watcher. A component "
                "that never ran cannot report itself missing, so this row would be "
                "unwatched while reading as covered."
            )
        if not self.scheduled and self.deadline is not None:
            raise ValueError(
                f"{self.name} is on-demand but declares a deadline; its absence is not a "
                "fact about the system and the deadline would page for nothing."
            )


@lru_cache(maxsize=1)
def load_registry(path: str | None = None) -> dict[str, Component]:
    """Parse `components.yaml` into :class:`Component` rows.

    Cached on the path: the file ships inside the package and does not change
    within a process. A missing file raises rather than yielding an empty
    registry — an empty registry would make every absence check vacuously
    pass, which is the loudest possible way to be silently blind.
    """
    target = Path(path) if path else REGISTRY_PATH
    if not target.is_file():
        raise FileNotFoundError(
            f"the observability registry is missing at {target}. An empty registry "
            "makes every absence check vacuously pass; that is a broken build, not a "
            "degraded run."
        )
    # THE TYPED BOUNDARY (`alpha-engine-config-I9847`). The document is
    # validated whole, once, before any field is read — so a malformed row
    # surfaces HERE, naming the row and the field, instead of as a `KeyError`
    # several functions away that reads in a log like the reader itself being
    # broken. `ComponentsDocument` also forbids what it does not declare: a
    # row carrying `consol_surface:` used to be a field somebody wrote and
    # nothing performed, in the one file whose whole purpose is declaring
    # what is observed.
    #
    # `_assert_dispatch_declared` used to live here and is now
    # `ComponentRow._a_scheduled_row_names_who_starts_it`. It MOVED, not
    # diluted: its message still names the incident it prevents. It had to
    # move, because it read `row["schedule"]` itself — a check that raises
    # `KeyError` on the malformed input it exists to catch is the same defect
    # it was written against.
    document = ComponentsDocument.model_validate(yaml.safe_load(target.read_text(encoding="utf-8")))
    return {
        name: Component(
            name=name,
            description=row.description,
            lifecycle=row.lifecycle,
            signals=row.signals.model_dump(),
            log_location=row.log_location,
            log_retention_days=row.log_retention_days,
            alert_channel=row.alert_channel,
            console_surface=row.console_surface,
            artifact_retention=row.artifact_retention,
            schedule=row.schedule,
            dispatch=row.dispatch,
            dispatch_workflow=row.dispatch_workflow,
            dispatch_unit=row.dispatch_unit,
            absence_watched_by=row.absence_watched_by,
            # `mode="json"` so `at` arrives as the ISO string `from_yaml`
            # parses — the model has already turned it into a `dt.time`, and
            # handing that to `dt.time.fromisoformat` would raise.
            deadline=Deadline.from_yaml(
                row.deadline.model_dump(mode="json") if row.deadline else None
            ),
        )
        for name, row in document.components.items()
    }


def scheduled_components(registry: dict[str, Component] | None = None) -> dict[str, Component]:
    """The rows whose absence is a fact about the system.

    `DISABLED` and `RETIRED` rows are excluded here — that is the one place
    the declaration is honoured, and it is honoured by reading the declared
    field rather than by inferring anything from silence.
    """
    reg = registry if registry is not None else load_registry()
    return {name: c for name, c in reg.items() if c.scheduled and c.lifecycle == "ACTIVE"}
