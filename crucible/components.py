"""The observability registry, read as data (plan §9.2, §4.6, §4.12).

`components.yaml` is the declaration and this module is its only reader, so the deadline table
has exactly one parser.

**Deadlines are structured, and the sentence is rendered from the structure**
(:meth:`Deadline.describe`), so the two cannot disagree. There are three anchors; adding one is a
design change (:data:`ANCHORS`).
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

#: The regular NYSE close. Deadlines anchor on it even on half days: moving three hours earlier
#: would page for an artifact that was never late.
REGULAR_CLOSE = dt.time(16, 0)

#: The regular NYSE open, the base of a `next_open_plus` deadline. Half days open at 09:30 ET too.
REGULAR_OPEN = dt.time(9, 30)

#: Exhaustive.
#:
#: * `close_plus`: T hours after the close of trading day d.
#: * `next_calendar_day_at`: HH:MM ET on the calendar day after d (for a Friday, the Saturday the
#:   weekly work runs on).
#: * `next_open_plus`: T hours after the open of the first SESSION after d, read from the trading
#:   calendar. For a job that binds to d and runs the next session's morning (`trader.session`),
#:   whose Friday deadline must not fall on a weekend.
Anchor = Literal["close_plus", "next_calendar_day_at", "next_open_plus"]
ANCHORS: tuple[str, ...] = ("close_plus", "next_calendar_day_at", "next_open_plus")

#: The anchors whose `offset_hours` is the required field.
OFFSET_ANCHORS: tuple[str, ...] = ("close_plus", "next_open_plus")

#: DISABLED and RETIRED are DECLARED, never inferred: a job that stopped producing looks the same as
#: one that broke.
LIFECYCLES: tuple[str, ...] = ("ACTIVE", "DISABLED", "RETIRED")

#: WHO starts a scheduled job, declared per row because a schedule string is only a description.
#:
#: * `arc`: the weekly driver runs it as a stage (`crucible.weekly`).
#: * `scheduler`: it has an EventBridge schedule of its own.
#: * `github-actions`: a cron in this repository's `.github/workflows/` starts it.
#: * `box-timer`: a systemd timer on the executor box starts it, named in `dispatch_unit`.
#:
#: Each value lists the tests that verify its wiring, in both directions: every row has a real
#: starter and every starter has a row. nous-ergon-ops resolves the cross-repository names; this
#: repository's guard resolves its own tests and checks every identifier's shape.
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

#: WHICH trading days a deadline is due on. Exhaustive, and a machine field rather than a reading of
#: the prose `schedule`. `daily` is every trading day; `weekly` is the last session of each calendar
#: week, the day a weekly job's manifest binds to. Without it, weekly rows paged ABSENCE on four
#: weekdays they were never going to run.
CADENCES: tuple[str, ...] = ("daily", "weekly")
Cadence = Literal["daily", "weekly"]


@dataclass(frozen=True)
class Deadline:
    """When a scheduled job's manifest must exist, relative to a session. :meth:`due_at` returns an
    aware UTC instant, so "is it late" is a comparison.
    """

    anchor: Anchor
    #: See :data:`CADENCES`. No default: an omission must not read as a declaration.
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
        """Is this row due on ``trading_day`` at all? Ask BEFORE :meth:`due_at`: "on which days" and
        "by when" are two questions.

        A `weekly` row is due on the last session of the calendar week, read from the calendar,
        so a short holiday week moves the due day instead of losing it.
        """
        assert_trading_day(trading_day, context=f"deadline cadence {self.cadence}")
        if self.cadence == "daily":
            return True
        return is_week_final_trading_day(trading_day)

    def due_at(self, trading_day: dt.date) -> dt.datetime:
        """The UTC instant by which trading day ``trading_day``'s manifest must exist.

        ``trading_day`` is asserted to be a session first; otherwise this would return a
        plausible instant for an artifact nothing was going to write.
        """
        assert_trading_day(trading_day, context=f"deadline anchor {self.anchor}")
        if self.anchor == "close_plus":
            assert self.offset_hours is not None  # narrowed by __post_init__
            base = dt.datetime.combine(trading_day, REGULAR_CLOSE, tzinfo=NYSE_TZ)
            return (base + dt.timedelta(hours=float(self.offset_hours))).astimezone(dt.UTC)
        if self.anchor == "next_open_plus":
            # The next SESSION, from the calendar, so a weekend or a holiday raises no page.
            session = next_trading_day(trading_day)
            assert self.offset_hours is not None  # narrowed by __post_init__
            base = dt.datetime.combine(session, REGULAR_OPEN, tzinfo=NYSE_TZ)
            return (base + dt.timedelta(hours=float(self.offset_hours))).astimezone(dt.UTC)
        # next_calendar_day_at. A wall-clock quantity, one of §4.12's exceptions.
        assert self.at is not None  # narrowed by __post_init__
        base = dt.datetime.combine(trading_day + dt.timedelta(days=1), self.at, tzinfo=NYSE_TZ)
        return base.astimezone(dt.UTC)

    def describe(self, trading_day: dt.date | None = None) -> str:
        """The operator-facing sentence, rendered FROM the structure and never stored beside it."""
        day = trading_day.isoformat() if trading_day else "d"
        # In the sentence because "it was due weekly" and "it was due every day" call for different
        # next actions.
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
        return f"{self.at.strftime('%H:%M')} ET the calendar day after trading day {day} ({every})"

    @classmethod
    def from_yaml(cls, raw: Mapping[str, object] | None) -> Deadline | None:
        if raw is None:
            return None
        at = cast("str | None", raw.get("at"))
        if "cadence" not in raw:
            # A bare KeyError would name the key and not the reason, so this says why it is
            # required.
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
    """One registry row. Every field is required, including the null ones: an *omitted* signal class
    looks the same as a forgotten one, so `signals` carries all five with explicit nulls.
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
    #: One of :data:`DISPATCH_VERIFIERS` for a scheduled row, `None` for an on-demand one. Required
    #: of every scheduled row in the FILE by :func:`load_registry`, not by `__post_init__`, because
    #: a test may construct this value object for one narrow purpose.
    dispatch: str | None = None
    #: WHICH workflow file starts a `github-actions` row: the basename, e.g. `board.yml`. Required
    #: on exactly those rows and forbidden on every other (:func:`load_registry`).
    #:
    #: Declared, because inferring it from a workflow's `run:` text can be defeated by commenting
    #: the command out. Checked both ways: every named workflow exists and has a cron, and every
    #: workflow with a cron is named. This proves the starter EXISTS; whether the work is done is
    #: `absence_watched_by`'s question.
    dispatch_workflow: str | None = None
    #: WHICH systemd timer starts a `box-timer` row: the basename of the unit, e.g.
    #: `alpha-engine-trader-session.timer`. Required on exactly those rows, as `dispatch_workflow`
    #: is.
    dispatch_unit: str | None = None
    #: WHO would notice this row's absence. Almost always `alerts.sweep`. The exceptions are the
    #: sweep itself and the heartbeat, whose watcher is `operator`: a dead alerting path cannot
    #: report itself.
    #:
    #: REQUIRED IN THE FILE: `crucible.models.ComponentRow` refuses a row that omits it. The default
    #: here is only for tests that construct this value object.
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
    """Parse `components.yaml` into :class:`Component` rows. Cached on the path.

    A missing file raises: an empty registry would make every absence check pass over nothing.
    """
    target = Path(path) if path else REGISTRY_PATH
    if not target.is_file():
        raise FileNotFoundError(
            f"the observability registry is missing at {target}. An empty registry "
            "makes every absence check vacuously pass; that is a broken build, not a "
            "degraded run."
        )
    # The document is validated whole before any field is read, so a malformed row fails HERE,
    # naming the row and the field, and an undeclared field is refused.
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
            # `mode="json"` so `at` arrives as the ISO string `from_yaml` parses.
            deadline=Deadline.from_yaml(
                row.deadline.model_dump(mode="json") if row.deadline else None
            ),
        )
        for name, row in document.components.items()
    }


def scheduled_components(registry: dict[str, Component] | None = None) -> dict[str, Component]:
    """The rows whose absence is a fact about the system. `DISABLED` and `RETIRED` rows are excluded
    here, by reading the declared field.
    """
    reg = registry if registry is not None else load_registry()
    return {name: c for name, c in reg.items() if c.scheduled and c.lifecycle == "ACTIVE"}
