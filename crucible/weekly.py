"""The weekly arc: one declared sequence, derived from the registry (plan §4.1, §4.6, §9.2).

**The sequence is DERIVED, never listed.** A `components.yaml` row joins the arc by declaring
`dispatch: arc`, and its position is its own deadline. A hand-written stage list goes stale in
the direction of running fewer jobs.

**Every stage runs through `crucible.cli.main`**, with the argv an operator would type. A
parallel path could be healthy while the real one is broken.

**A failed stage fails the arc, immediately.** The later stages read what the failed one was
supposed to write, and running them anyway would produce a well-formed report with nothing in it.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass

from crucible.calendar import is_trading_day
from crucible.components import NYSE_TZ, Component, load_registry
from crucible.slots import SLOTS, dispatchable_slots

__all__ = [
    "ARC_JOB",
    "ArcStageFailed",
    "arc_trading_day",
    "resumable_stages",
    "ARC_SLOT_JOBS",
    "ARCTIC_LIBRARY_JOBS",
    "SELECT_NEWEST_VERDICT_JOBS",
    "Stage",
    "arc_stages",
    "PREFLIGHT_REFUSED_EXIT_CODE",
    "assert_arc_champions_producible",
    "failed_stage_job",
    "preflight",
    "run_arc",
]

#: The exit code of `crucible weekly --preflight` when the arc WOULD refuse before stage 1. Distinct
#: from 0 (would run), 2 (`cli.USAGE_EXIT_CODE`) and 1 (the store or recipe tree could not be read),
#: so a probe never reads "could not look" as "fine".
PREFLIGHT_REFUSED_EXIT_CODE = 3

#: The job name the arc files its manifest under. That manifest records every completed stage as an
#: input, which `crucible.alerts.evaluate_absence` reads to grade an arc member.
ARC_JOB = "weekly"

#: The arc jobs that run once per slot. `tests/test_weekly.py` derives the same set from the CLI's
#: `--slot` requirement, so a new slot-scoped job cannot join the arc and silently run for one slot.
ARC_SLOT_JOBS: frozenset[str] = frozenset(
    {"experiment.register", "experiment.run", "experiment.grade", "promote"}
)

#: The arc jobs that read ArcticDB directly and so accept `--arctic-library`
#: (`crucible.track_a._source`). `data.daily` is not an arc stage today but takes the same flag.
ARCTIC_LIBRARY_JOBS: frozenset[str] = frozenset({"data.daily", "data.weekly"})

#: The arc jobs that take `--select-newest-verdict` instead of a positional target. The arc has no
#: operator holding a specific verdict, so `explain` picks the newest one deterministically.
SELECT_NEWEST_VERDICT_JOBS: frozenset[str] = frozenset({"explain"})


@dataclass(frozen=True)
class Stage:
    """One invocation of the arc: a job, its slot if it has one, its argv."""

    job: str
    slot: str | None
    due_at: dt.datetime

    def argv(
        self,
        *,
        trading_day: dt.date,
        store: str | None,
        run_mode: str,
        dry_run: bool = False,
        arctic_library: str | None = None,
    ) -> list[str]:
        """The exact argv an operator would type for this stage.

        Each stage re-enters `crucible.cli.main` and shares no `args` object with the arc, so
        whatever the arc was told must be on this argv.

        ``run_mode`` is therefore always emitted: a stage that fell back to `$CRUCIBLE_RUN_MODE`
        could file LIVE manifests under a replay arc. ``dry_run=True`` appends `--dry-run`.
        ``arctic_library`` appends `--arctic-library <name>` for a stage in `ARCTIC_LIBRARY_JOBS`
        only; without it a stage reads the production library.
        """
        argv = [self.job, "--date", trading_day.isoformat(), "--run-mode", run_mode]
        if store:
            argv += ["--store", store]
        if self.slot:
            argv += ["--slot", self.slot]
        if arctic_library and self.job in ARCTIC_LIBRARY_JOBS:
            argv += ["--arctic-library", arctic_library]
        if self.job in SELECT_NEWEST_VERDICT_JOBS:
            argv.append("--select-newest-verdict")
        if dry_run:
            argv.append("--dry-run")
        return argv

    @property
    def label(self) -> str:
        return f"{self.job}[{self.slot}]" if self.slot else self.job


def arc_trading_day(now: dt.datetime | None = None) -> dt.date:
    """The trading day the weekly arc owed at ``now`` binds to (`alpha-engine-config-I13712`).

    The last NYSE session on or before the Friday that precedes the most recent Saturday on or
    before ``now``'s exchange date: Friday normally, Thursday in a week whose Friday is a
    holiday.

    Not `resolve_trading_day`: the schedule also fires Sunday to Friday as a retry, and each of
    those must resume the SAME week.

    ``now`` naive is read as NYSE local time, as `resolve_trading_day` does.
    """
    moment = now if now is not None else dt.datetime.now(dt.UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=NYSE_TZ)
    today = moment.astimezone(NYSE_TZ).date()
    # Saturday is weekday 5; this many days back reaches the latest Saturday.
    saturday = today - dt.timedelta(days=(today.weekday() - 5) % 7)
    day = saturday - dt.timedelta(days=1)
    for _ in range(14):
        if is_trading_day(day):
            return day
        day -= dt.timedelta(days=1)
    raise ValueError(
        f"no NYSE session in the two weeks before {saturday.isoformat()}; the calendar "
        "is broken, and guessing a trading day for the arc would bind it to a week "
        "that never traded."
    )


def _arc_rows(registry: dict[str, Component]) -> list[Component]:
    rows = [c for c in registry.values() if c.dispatch == "arc" and c.lifecycle == "ACTIVE"]
    if not rows:
        raise ValueError(
            "no component declares `dispatch: arc`, so the weekly arc would run "
            "nothing and report `ok`. An empty sequence is a broken registry, not "
            "a quiet week."
        )
    return rows


def arc_stages(trading_day: dt.date, registry: dict[str, Component] | None = None) -> list[Stage]:
    """The arc for ``trading_day``, ordered by `(deadline, job name)`. The deadline table is the
    dependency order, so the arc's shape is declared once; the name is a deterministic tie-break.

    A slot-scoped job expands into one stage per DISPATCHABLE slot
    (`crucible.slots.dispatchable_slots`) in `SLOTS` order (u, r, m, s), which is the data
    dependency. A slot whose entry points do not exist yet is not a stage.
    """
    registry = registry or load_registry()
    slots = [slot for slot in SLOTS if slot in dispatchable_slots()]
    stages: list[Stage] = []
    for row in sorted(_arc_rows(registry), key=lambda c: (c.deadline.due_at(trading_day), c.name)):
        due = row.deadline.due_at(trading_day)
        if row.name in ARC_SLOT_JOBS:
            stages.extend(Stage(row.name, slot, due) for slot in slots)
        else:
            stages.append(Stage(row.name, None, due))
    return stages


def assert_arc_champions_producible(
    trading_day: dt.date, stages: list[Stage], *, store: str | None
) -> None:
    """Raise if any slot the arc dispatches has a champion pointer naming an arm the release in
    force cannot produce. See `crucible.slots.producibility`.

    The slots are read off ``stages``, so a slot added to the arc is checked the day it joins.
    The store is opened read-only, and the recipe tree is the one `experiment.run` will read. An
    unreadable pointer or recipe tree raises here and is never reported as producible.
    """
    from crucible.config import settings as resolve_settings  # noqa: PLC0415 - light, one site
    from crucible.slots.producibility import (  # noqa: PLC0415 - avoids a cycle
        assert_champions_producible,
    )
    from crucible.store import open_store  # noqa: PLC0415 - avoids a cycle

    dispatched = [slot for slot in SLOTS if any(stage.slot == slot for stage in stages)]
    if not dispatched:
        return
    assert_champions_producible(
        open_store(store, dry_run=True),
        dispatched,
        strategy_dir=resolve_settings(store_uri=store).strategy_dir,
        trading_day=trading_day.isoformat(),
        context=f"weekly arc for {trading_day.isoformat()} refused before stage 1",
    )


def preflight(
    trading_day: dt.date,
    *,
    store: str | None,
    registry: dict[str, Component] | None = None,
) -> dict[str, object]:
    """Would the arc for ``trading_day`` refuse before stage 1? Answer without running it
    (`alpha-engine-config-I12863`).

    Lets a probe ask before a box is launched and paid for. It calls the arc's own
    :func:`arc_stages` and :func:`assert_arc_champions_producible`, so it cannot pass where
    `run_arc` would refuse. Nothing is written, and a store or recipe tree that cannot be read
    RAISES.
    """
    from crucible.documents import load_store_document  # noqa: PLC0415 - avoids a cycle
    from crucible.keys import champion_key  # noqa: PLC0415 - avoids a cycle
    from crucible.slots.producibility import (  # noqa: PLC0415 - avoids a cycle
        UnproducibleChampionError,
    )
    from crucible.store import open_store  # noqa: PLC0415 - avoids a cycle

    stages = arc_stages(trading_day, registry)
    slots = [slot for slot in SLOTS if any(stage.slot == slot for stage in stages)]
    # What each dispatched slot's pointer names, or None. "No pointer" PASSES the refusal, so a
    # probe aimed at the wrong store root reads every slot as producible; reporting the pointers
    # lets the caller tell the two apart.
    reader = open_store(store, dry_run=True)
    pointers: dict[str, object] = {
        slot: (
            load_store_document(reader, champion_key(slot)).get("arm_id")
            if reader.exists(champion_key(slot))
            else None
        )
        for slot in slots
    }
    verdict: dict[str, object] = {
        "check": "assert_arc_champions_producible",
        "trading_day": trading_day.isoformat(),
        "slots": slots,
        "pointers": pointers,
        "stages": len(stages),
    }
    try:
        assert_arc_champions_producible(trading_day, stages, store=store)
    except UnproducibleChampionError as exc:
        return {**verdict, "verdict": "refused", "reason": str(exc)}
    return {**verdict, "verdict": "producible", "reason": None}


def _stage_ok(store: object, stage: Stage, trading_day: str, run_mode: str) -> bool:
    """Whether ``stage``'s own manifest for ``trading_day`` is a valid `ok` filed under
    ``run_mode``.

    Anything else reads as NOT done, so the stage runs. A replay arc never resumes over a live
    stage, or the other way round.
    """
    from crucible.manifest import read_manifest  # noqa: PLC0415 - avoids a cycle

    try:
        document = read_manifest(store, stage.job, trading_day, discriminator=stage.slot)
    except Exception:  # noqa: BLE001 - every unreadable shape means "not done"; see docstring
        return False
    return document.get("status") == "ok" and document.get("run_mode") == run_mode


def resumable_stages(
    trading_day: dt.date, stages: Sequence[Stage], *, store: object, run_mode: str
) -> list[Stage]:
    """The leading stages whose own manifests already read `ok` for ``trading_day``
    (`alpha-engine-config-I13712`).

    A PREFIX, never a set: once one stage runs again, every stage after it runs again too,
    because each reads what the ones before it wrote.
    """
    day = trading_day.isoformat()
    done: list[Stage] = []
    for stage in stages:
        if not _stage_ok(store, stage, day, run_mode):
            break
        done.append(stage)
    return done


class ArcStageFailed(RuntimeError):
    """A stage exited non-zero. Carries which one, so the arc's manifest `reason` names a job.

    ``stage`` failed and ``completed`` ran before it, in order. The failure path files
    `weekly/{day}/summary.json` from them, so a failed week is a row on the console.
    """

    def __init__(
        self, message: str, *, stage: Stage | None = None, completed: Sequence[Stage] = ()
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.completed: tuple[Stage, ...] = tuple(completed)


#: The shape both `ArcStageFailed` messages in :func:`run_arc` start with, read back by
#: :func:`failed_stage_job`. `tests/test_weekly.py` round-trips a real failure through it.
_ARC_STAGE_FAILED_RE = re.compile(
    r"\bweekly arc stage (?P<job>[A-Za-z0-9_.]+)(?:\[[^\]]+\])? (?:raised|exited) "
)


def failed_stage_job(reason: str) -> str | None:
    """The JOB of the arc stage an :class:`ArcStageFailed` reason names, or None if it names none.

    ``experiment.grade[s]`` reads back as ``experiment.grade``, the name the stage's own failure
    page is filed under. :func:`crucible.alerts.cause_key` uses it so one failed stage, which
    writes a manifest of its own and one through the arc, counts as one incident.
    """
    match = _ARC_STAGE_FAILED_RE.search(reason)
    return match.group("job") if match else None


def run_arc(
    trading_day: dt.date,
    *,
    store: str | None,
    run_mode: str,
    registry: dict[str, Component] | None = None,
    main: object | None = None,
    dry_run: bool = False,
    arctic_library: str | None = None,
    resumed: Sequence[Stage] = (),
) -> list[Stage]:
    """Run every stage for ``trading_day``. Raises on the first failure.

    Returns every stage that is complete for the day, in order: ``resumed`` first, then the
    stages this call ran.

    ``resumed`` is a prefix of the arc (:func:`resumable_stages`) that already filed `ok` and is
    not run again. Anything other than a prefix raises before stage 1.

    ``run_mode``, ``dry_run`` and ``arctic_library`` go onto every stage's argv
    (:meth:`Stage.argv`). ``arctic_library`` has no CLI flag on the arc; only the integration
    tests pass it.

    ``main`` is injectable for tests only and defaults to `crucible.cli.main`, imported lazily
    because `cli` imports this module's handler.

    **Before stage 1, every dispatched slot's champion pointer must name an arm the release can
    produce** (:func:`assert_arc_champions_producible`), under `dry_run` too: a pointer that
    cannot produce is certain to fail the arc later.
    """
    if main is None:
        from crucible.cli import main as cli_main  # noqa: PLC0415 - cycle; see docstring

        main = cli_main
    stages = arc_stages(trading_day, registry)
    if list(resumed) != stages[: len(resumed)]:
        raise ValueError(
            f"resumed stages {[s.label for s in resumed]} are not a prefix of the "
            f"weekly arc for {trading_day.isoformat()}; refusing to skip a stage "
            "whose successors would then run over an input nobody rewrote."
        )
    assert_arc_champions_producible(trading_day, stages, store=store)
    ran: list[Stage] = list(resumed)
    for stage in stages[len(resumed) :]:
        try:
            code = main(  # type: ignore[operator]
                stage.argv(
                    trading_day=trading_day,
                    store=store,
                    run_mode=run_mode,
                    dry_run=dry_run,
                    arctic_library=arctic_library,
                )
            )
        except BaseException as exc:  # noqa: BLE001 - re-raised on the next line
            # Re-raised, chained to the original, so the arc's own manifest reason names the stage
            # and not only the underlying error.
            raise ArcStageFailed(
                f"weekly arc stage {stage.label} raised for {trading_day.isoformat()}: "
                f"{type(exc).__name__}: {exc}",
                stage=stage,
                completed=ran,
            ) from exc
        if code != 0:
            raise ArcStageFailed(
                f"weekly arc stage {stage.label} exited {code} for {trading_day.isoformat()}; "
                "the stages after it read what it was to write, so the arc stops here "
                "rather than producing a report card over an absent input.",
                stage=stage,
                completed=ran,
            )
        ran.append(stage)
    return ran
