"""Track-A CLI handlers: the data, feature, U/R, ledger and explain jobs (plan §4.1).

`crucible/cli.py` owns the arguments and the dispatch table. Every handler here goes
through `crucible.runner.run_job`, which is what guarantees a manifest when a job fails.
Configuration comes from `crucible.config.settings`, which records where each value came
from so that `explain` can report it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Callable
from typing import Any

from crucible.alerts import page_failed_run
from crucible.backfill import run_backfill
from crucible.calendar import is_trading_day, resolve_trading_day
from crucible.components import NYSE_TZ
from crucible.config import Settings
from crucible.config import settings as resolve_settings
from crucible.daily_chain import already_ok, daily_chain_lock, run_serve_chain
from crucible.data import (
    ArcticPriceSource,
    PriceSource,
    point_in_time,
    run_daily,
    run_heal,
    run_weekly,
)
from crucible.data.point_in_time import PointInTimeSource
from crucible.data.universe import DeclaredUniverse, load_declared_universe, universe_from_argv
from crucible.explain import explain as explain_lineage
from crucible.explain import render as render_lineage
from crucible.explain import select_newest_settled_verdict
from crucible.gate import PHASES
from crucible.keys import arm_register_key, calendar_day_discriminator
from crucible.manifest import manifest_key
from crucible.registration import load_registrable_recipes
from crucible.runner import RunContext, invocation_discriminator, run_job
from crucible.slots import arm_name as name_component
from crucible.slots import daily_servers, dispatchable_slots, history_producer
from crucible.slots.arms import (
    ForeignRecipeSchemaError,
    read_register,
    register_arms,
    write_register,
)
from crucible.slots.inputs import SlotUnservableError
from crucible.store import Store

__all__ = ["HANDLERS", "add_track_a_arguments"]

#: Derived from the slot modules, so the arc, the phase-1 gate and this table cannot disagree
#: about which slots the CLI can run. `tests/test_weekly.py` pins it.
_SLOT_MODULES = dispatchable_slots()

#: The phase in which M and S arrive, derived so that `_slot_module`'s message cannot go
#: stale (`alpha-engine-config-I9839`).
_ALL_SLOTS_PHASE = next(p for p in PHASES if p.id == "phase3")


def _now() -> dt.datetime:
    """The wall clock, timezone-aware. A thin, monkeypatchable seam — the only
    clock `_today` reads."""
    return dt.datetime.now(dt.UTC)


def _today() -> dt.date:
    """The NYSE calendar date at this instant, never the box's local date.

    The boxes run on UTC and `data.daily` fires at 21:15 ET, which is already the next day in
    UTC. By that date every Friday firing would look like a holiday, and the guard below would
    file an `ok` no-op in place of the session's compile (`alpha-engine-config-I11581`).
    """
    now = _now()
    if now.tzinfo is None:
        # A naive instant has no date on the exchange's calendar.
        raise ValueError("_today needs a timezone-aware instant; got a naive datetime")
    return now.astimezone(NYSE_TZ).date()


def _settings(args: argparse.Namespace) -> Any:
    # Threaded here once, so every handler gets a store that writes nothing under `--dry-run`
    # (`alpha-engine-config-I9922`).
    return resolve_settings(
        store_uri=getattr(args, "store", None),
        strategy_dir=getattr(args, "strategy_dir", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )


def _source(args: argparse.Namespace, config: Any) -> PriceSource:
    """The price source named on the command line.

    `arctic` is the only production source. An unavailable source raises and never falls back,
    because the run would then report something other than what it measured.

    `--arctic-library` is for the integration tier only. Without it the production `universe`
    library is read (`alpha-engine-config-I10457`).
    """
    name = getattr(args, "source", None) or "arctic"
    if name == "arctic":
        return ArcticPriceSource(
            config.arctic_bucket, library=getattr(args, "arctic_library", None) or None
        )
    raise SystemExit(
        f"--source {name!r} is not a registered price source. The registered source is "
        "`arctic`; a test supplies its own `PriceSource` by calling the job function "
        "directly, which is the same code path."
    )


def _point_in_time_source(config: Any) -> PointInTimeSource:
    """The fundamentals / sector / 13F source every feature compile reads.

    It reads the same data bucket as the price source, READ-ONLY. An unset bucket refuses by
    name (`alpha-engine-config-I10721`).
    """
    from crucible.config import store_from_uri  # noqa: PLC0415 - one call site
    from crucible.store import read_only  # noqa: PLC0415 - one call site

    if not config.arctic_bucket:
        raise SystemExit(
            "the point-in-time source reads the data bucket named by CRUCIBLE_ARCTIC_BUCKET, "
            "which is unset; the feature layer's fundamentals, sector and 13F columns have "
            "no other source and are never zero-filled"
        )
    reader = read_only(
        store_from_uri(f"s3://{config.arctic_bucket}"),
        reason="point-in-time inputs are read from the data bucket, never written",
    )
    # The declared production class, which `check_feature_layer_provenance` also grades against
    # (`alpha-engine-config-I10978`).
    source_class = point_in_time.PRODUCTION_FUNDAMENTALS_SOURCE_CLASS
    return source_class(reader, label=config.arctic_bucket)


def _declared_universe(
    args: argparse.Namespace, config: Settings, *, expected_date: str | None = None
) -> DeclaredUniverse | None:
    """The denominator of the coverage ratio, with its provenance.

    `--symbols`, then `CRUCIBLE_UNIVERSE_URI`, then `None`, on which `run_daily`/`run_weekly`
    raise `UndeclaredUniverseError`. A malformed document raises here and never degrades to
    "whatever the source has".

    `data.weekly` passes ``expected_date``: a pointer from the environment must then be dated
    the week being graded (`StaleUniversePointerError`, `nous-ergon-ops-I2018`). An explicit
    `--symbols` carries no week.
    """
    raw = getattr(args, "symbols", None)
    if raw:
        return universe_from_argv(raw)
    if config.universe_uri:
        return load_declared_universe(
            config.universe_uri,
            origin=config.origins["universe_uri"],
            expected_date=expected_date,
        )
    return None


def _expected_symbols(declared: DeclaredUniverse | None, ctx: Any) -> list[str] | None:
    """Record the universe beside the run, then hand its symbols to the job.

    Called inside the job body so that the store copy belongs to the run's `outputs[]`.
    """
    if declared is None:
        return None
    declared.record(ctx)
    return list(declared.symbols)


# -- data -------------------------------------------------------------------


def handle_data_daily(args: argparse.Namespace) -> int:
    """`data.daily`, under the daily-chain lease, then optionally the serve chain.

    The lease stops two starters of one session (the collection's completion event and the
    21:15 ET backstop) from both deciding it is not done (`alpha-engine-config-I12020`).

    ``--then-serve`` then runs `serve.daily --skip-if-ok` for M, U and S in order, but only
    once this day's manifest reads `ok`. After a failed compile the serve jobs' own backstops
    run, and each fails loud on its own manifest.
    """
    today = _today()
    config = _settings(args)
    store = config.store()
    dry_run = bool(getattr(args, "dry_run", False))
    with _daily_chain_lease(store, "data.daily", args):
        code = _data_daily_body(args, config, store, today)
    if not getattr(args, "then_serve", False):
        return code
    day = args.trading_day.isoformat()
    if not already_ok(store, "data.daily", day):
        print(
            f"--then-serve: data.daily for {day} is not `ok`, so the serve chain is left "
            "to the serve-daily backstops; nothing was served from an absent compile."
        )
        return code
    codes = run_serve_chain(
        args.trading_day,
        store=getattr(args, "store", None),
        run_mode=getattr(args, "run_mode", None),
        dry_run=dry_run,
    )
    print(json.dumps({"serve_chain": codes}, indent=2))
    failed = sorted(slot for slot, slot_code in codes.items() if slot_code != 0)
    if failed:
        print(
            f"--then-serve: serve.daily failed for slot(s) {failed} on {day}; "
            "each filed its own manifest."
        )
        return 1
    return code


def _daily_chain_lease(store: Any, job: str, args: argparse.Namespace) -> Any:
    """The daily-chain lease (`crucible.daily_chain.daily_chain_lock`).

    Taken on a dry run too, so that a rehearsal reports the same keys as the real run.
    """
    label = f"{job}[{args.slot}]" if getattr(args, "slot", None) else job
    return daily_chain_lock(store, job=label, trading_day=args.trading_day.isoformat())


def _already_ok_noop(job: str, canonical: str) -> tuple[Callable[[Any], None], str]:
    """`--skip-if-ok` found the day done: the body of its `ok` no-op manifest.

    The caller files it under a discriminator led by the calendar day, so it cannot overwrite
    the manifest it found and still clears its own dispatch. The `run_job` call stays at the
    call site, where the manifest-contract scan can read the job name.
    """
    detail = (
        f"{canonical} already reads `ok`; --skip-if-ok leaves it as it is. This firing "
        "had nothing to do, which is a complete result (rule 2)."
    )

    def _noop(ctx: Any) -> None:
        ctx.record_metric(
            {
                "name": f"{job}.already_ok_noop",
                "module": "crucible.track_a",
                "metric_type": "gauge",
                "value": 1.0,
                "unit": "count",
                "n_floor": 0,
                "status": "OK",
                "status_reason": detail,
                "source_path": canonical,
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    return _noop, detail


def _data_daily_body(args: argparse.Namespace, config: Any, store: Any, today: dt.date) -> int:
    day = args.trading_day.isoformat()
    skip_if_ok = bool(getattr(args, "skip_if_ok", False))
    # Checked INSIDE the lease, so the answer cannot change before it is acted on. Only the
    # canonical key counts: a no-op's manifest does not show that the day was compiled.
    if skip_if_ok and already_ok(store, "data.daily", day):
        noop, detail = _already_ok_noop("data.daily", manifest_key("data.daily", day))
        ctx = run_job(
            "data.daily",
            noop,
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            dry_run=bool(getattr(args, "dry_run", False)),
            discriminator=calendar_day_discriminator(today, suffix="already-ok"),
        )
        print(json.dumps({"run_id": ctx.run_id, "outputs": [], "detail": detail}, indent=2))
        return 0
    # The schedule fires every weekday, holidays included. `--date` then resolves to the last
    # session, and compiling it again would overwrite its good manifest
    # (`alpha-engine-config-I9781`). So a holiday firing files its own `ok` manifest instead,
    # discriminated by the calendar date, because a silent `return 0` would look like a job that
    # stopped working.
    #
    # An explicit `--date` is a deliberate replay and is honoured on a holiday. `--skip-if-ok`
    # replaces this guard: it protects a good manifest on any firing, and a late firing after
    # midnight on Friday still owes Friday's compile.
    if not skip_if_ok and getattr(args, "date", None) is None and not is_trading_day(today):
        detail = (
            f"{today.isoformat()} is not an NYSE trading day; the schedule fired on a "
            f"holiday. Nothing to compile for trading_day {args.trading_day.isoformat()}."
        )
        # No `--dry-run` branch: the capturing store records this manifest instead of writing it.

        def _holiday_noop(ctx: Any) -> None:
            ctx.record_metric(
                {
                    "name": "data.daily.holiday_noop",
                    "module": "crucible.track_a",
                    "metric_type": "gauge",
                    "value": 1.0,
                    "unit": "count",
                    "n_floor": 0,
                    "status": "OK",
                    "status_reason": detail,
                    "source_path": manifest_key("data.daily", args.trading_day.isoformat()),
                    "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
            )

        ctx = run_job(
            "data.daily",
            _holiday_noop,
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            dry_run=bool(getattr(args, "dry_run", False)),
            discriminator=today.isoformat(),
        )
        print(json.dumps({"run_id": ctx.run_id, "outputs": [], "detail": detail}, indent=2))
        return 0
    source = _source(args, config)
    point_in_time = _point_in_time_source(config)
    declared = _declared_universe(args, config)
    # NO `--dry-run` branch (`alpha-engine-config-I11012`): a rehearsal runs the real compile
    # with real reads, where a missing column or a refused grant shows up, and only the writes
    # are recorded instead of performed.
    ctx = run_job(
        "data.daily",
        lambda c: run_daily(
            c,
            source=source,
            point_in_time=point_in_time,
            expected_symbols=_expected_symbols(declared, c),
            rewrite_fitted_day=bool(getattr(args, "rewrite_fitted_day", False)),
        ),
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    print(json.dumps({"run_id": ctx.run_id, "outputs": [o["key"] for o in ctx.outputs]}, indent=2))
    return 0


def handle_data_weekly(args: argparse.Namespace) -> int:
    config = _settings(args)
    # FIRST, before any source is opened: another repository writes the pointer on its own
    # schedule, and one not dated this run's trading day is refused
    # (`alpha-engine-config-I13065`).
    declared = _declared_universe(args, config, expected_date=args.trading_day.isoformat())
    store = config.store()
    source = _source(args, config)
    point_in_time = _point_in_time_source(config)
    # NO `--dry-run` branch, for `data.daily`'s reason (`alpha-engine-config-I11079`).
    ctx = run_job(
        "data.weekly",
        lambda c: run_weekly(
            c,
            source=source,
            point_in_time=point_in_time,
            expected_symbols=_expected_symbols(declared, c),
        ),
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    print(json.dumps({"run_id": ctx.run_id, "outputs": [o["key"] for o in ctx.outputs]}, indent=2))
    return 0


def handle_data_heal(args: argparse.Namespace) -> int:
    config = _settings(args)
    store = config.store()
    source = _source(args, config)
    point_in_time = _point_in_time_source(config)
    start = dt.date.fromisoformat(args.from_date)
    end = dt.date.fromisoformat(args.to_date)
    declared = _declared_universe(args, config)
    dry_run = bool(getattr(args, "dry_run", False))
    # NO early return under `--dry-run` (`alpha-engine-config-I11079`). `crucible.data.heal`
    # decides how much of the range a rehearsal compiles.
    result: dict[str, Any] = {}
    ctx = run_job(
        "data.heal",
        lambda c: result.update(
            run_heal(
                c,
                source=source,
                point_in_time=point_in_time,
                start=start,
                end=end,
                gap=args.gap,
                i_am_in_region=getattr(args, "i_am_in_region", False),
                expected_symbols=_expected_symbols(declared, c),
                rehearsal=dry_run,
            )
        ),
        store=store,
        trading_day=end,
        dry_run=dry_run,
        # One manifest per INVOCATION: nothing bounds how often an on-demand job runs on one day
        # (`alpha-engine-config-I11033`).
        discriminator=invocation_discriminator,
    )
    report: dict[str, Any] = {"run_id": ctx.run_id, "outputs": [o["key"] for o in ctx.outputs]}
    if dry_run:
        report["in_region_verdict"] = result.get("in_region_verdict")
        report["not_rehearsed"] = result.get("not_rehearsed", [])
    print(json.dumps(report, indent=2))
    return 0


# -- experiments ------------------------------------------------------------


def _slot_module(slot: str) -> Any:
    try:
        return _SLOT_MODULES[slot]
    except KeyError as exc:
        raise SystemExit(
            f"slot {slot!r} is not implemented in track A. U, R, M and S are here "
            f"(`crucible.slots.dispatchable_slots()` reads {sorted(_SLOT_MODULES)} live); "
            f"a slot beyond those four arrives with track B ({_ALL_SLOTS_PHASE.tracker}). "
            "A handler that returned 0 for an unimplemented slot would be "
            "indistinguishable from a cycle that ran and had nothing to do."
        ) from exc


def _recipes_for_registration(slot: str, *, config: Any, store: Any) -> list[Any]:
    """The slot's loaded recipes, in the shape `register_arms` reads.

    `crucible.registration.load_registrable_recipes` is shared with `experiment.register` and
    the gate clause, so the three agree about what is registrable. U and R recipes are
    `ArmSpec`s; M and S recipes come wrapped with their own id, the hash of their own spec.
    Deriving an id here would give one arm two identities.

    Refusals are PRINTED, because `experiment.new` is an operator command.
    `experiment.register` records them on its manifest.
    """
    load = load_registrable_recipes(slot, strategy_dir=config.strategy_dir, store=store)
    if load.refusals:
        print(
            json.dumps(
                {
                    "refused": [
                        {"arm": r.arm, "unresolvable": list(r.unresolvable)} for r in load.refusals
                    ]
                },
                indent=2,
            )
        )
    return list(load.specs)


def handle_experiment_new(args: argparse.Namespace) -> int:
    """Register the slot's recipes, appending only what is new.

    ``--dry-run`` reports what would be added and writes nothing, not even a manifest.

    M and S recipes are not `ArmSpec`s, so each slot uses its own loader
    (`_recipes_for_registration`), and refused arms are reported. The
    `ForeignRecipeSchemaError` handler below is a backstop for a future slot whose recipe
    schema has no loader yet.
    """
    config = _settings(args)
    store = config.store()
    try:
        specs = _recipes_for_registration(args.slot, config=config, store=store)
    except ForeignRecipeSchemaError as exc:
        raise SystemExit(
            f"{exc} U, R, M and S are all here; a slot beyond those four arrives with "
            f"track B ({_ALL_SLOTS_PHASE.tracker}), which is when its recipes gain a "
            "register writer. Registering nothing and exiting 0 would be "
            "indistinguishable from a slot whose arms were all already present."
        ) from exc
    arm = getattr(args, "arm", None)
    if arm:
        # `name_component` takes a bare name or a registered id. This command PRINTS the ids, so
        # both must work.
        selector = name_component(arm)
        specs = [s for s in specs if s.name == selector]
        if not specs:
            raise KeyError(
                f"no arm named {selector!r} in slot {args.slot!r}; registering nothing and "
                "exiting 0 would look exactly like registering it"
            )
    register = read_register(store, args.slot)
    before = set(register.all_arms())
    # The trading day this run binds to, as `run_job` resolves it. Each new `registered` event is
    # dated with it, never with the recipe's own `registered_at`
    # (`alpha-engine-config-I10948`).
    filed_on = (args.trading_day or resolve_trading_day()).isoformat()
    register, _ = register_arms(register, specs, filed_on=filed_on)
    added = sorted(set(register.all_arms()) - before)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "would_register": added,
                    "already_present": sorted(before),
                    "filed_on": filed_on,
                },
                indent=2,
            )
        )
        return 0

    def job(ctx: Any) -> None:
        payload = write_register(store, args.slot, register)
        ctx.record_output(arm_register_key(args.slot), payload, schema_version="arm_register.v1")
        ctx.record_rows(rows_in=len(specs), rows_out=len(added))
        ctx.record_metric(
            _arms_appended_metric(slot=args.slot, added=added, filed_on=filed_on, now=ctx.started)
        )
        print(
            json.dumps(
                {"registered": added, "already_present": sorted(before), "filed_on": filed_on},
                indent=2,
            )
        )

    ctx = run_job(
        "experiment.new",
        job,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        # One manifest per INVOCATION: an operator registers one arm at a time, and with the slot
        # alone each run overwrote the last (`alpha-engine-config-I10948`). Led by the CALENDAR day,
        # so "what changed the store today" can be answered (`alpha-engine-config-I10999`, see
        # `crucible.keys.calendar_day_discriminator`). No absence check reads this job's key.
        discriminator=lambda ctx: calendar_day_discriminator(
            ctx.calendar_date, suffix=f"{args.slot}-{ctx.run_id}"
        ),
    )
    return 0 if ctx else 0


#: The metric both registration jobs file naming WHICH arms they appended and on which trading
#: day. `rows_out` only counts them (`alpha-engine-config-I10948`).
ARMS_APPENDED_METRIC = "arms_appended"


def _arms_appended_metric(*, slot: str, added: list[str], filed_on: str, now: dt.datetime) -> dict:
    """The `arms_appended` MetricRecord for one registration run.

    `filed_on` is its own field, so a reader comparing the register with the manifest does not
    have to parse a sentence.
    """
    return {
        "name": ARMS_APPENDED_METRIC,
        "module": "crucible.track_a",
        "metric_type": "provenance",
        "value": float(len(added)),
        "unit": "arms",
        "n_floor": 0,
        "status": "OK",
        "status_reason": (
            f"slot {slot}: {len(added)} arm(s) appended to the register on trading day "
            f"{filed_on}: {', '.join(added) if added else '(none)'}"
        ),
        "source_path": arm_register_key(slot),
        "last_updated_utc": now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # Structured provenance a reader keys off without parsing prose.
        "arms_appended": list(added),
        "filed_on": filed_on,
    }


#: Filed by `experiment.register` on every run. Four numbers, because "registered 0" (a quiet
#: week) and "read 0" (a broken release) look the same as one count.
REGISTER_COVERAGE_METRIC = "arm_recipes_registered"


def handle_experiment_register(args: argparse.Namespace) -> int:
    """Register every recipe the release in force declares and the slot's register lacks
    (`alpha-engine-config-I10927`).

    The deliberate act is pinning the release; what it declares is derived from that pin.
    `experiment.new --arm` stays the way to register one arm by hand.

    **A registration is never a promotion.** It appends `registered` events to
    `arms/{slot}/register.jsonl` and touches no pointer. It makes an arm SCORED.

    Running it again appends nothing, and the run reports `registered` against
    `already_present`.

    **A refusal is recorded and does not fail the stage.** An arm whose inputs no producer can
    resolve is recorded as a rejection and an `unservable` MetricRecord, and its siblings still
    register. An unreadable tree or a malformed recipe still raises.

    **A slot where NOTHING registers is a state, not a failure.** This is the one deviation
    from raise-by-default (AGENTS.md rule 5):

    (a) It swallows `SlotUnservableError`. S refuses every recipe until it has cycled, which
    needs an M champion, and raising would stop the whole Saturday arc behind this stage.
    (b) The stage's deliverable, "register what the release declares and report the rest",
    survives, and other slots are unaffected.
    (c) It is recorded on this run's manifest (rejections, the `unservable` record,
    `rows_out=0`) and by `gate._clause_every_recipe_registered`, which excuses S only while
    the M champion pointer is absent (`alpha-engine-config-I11512`).
    """
    config = _settings(args)
    store = config.store()
    try:
        load = load_registrable_recipes(args.slot, strategy_dir=config.strategy_dir, store=store)
    except SlotUnservableError as unservable:
        return _register_nothing_registrable(args, store, unservable)
    register = read_register(store, args.slot)
    before = set(register.all_arms())
    # The run's trading day, not the recipe's `registered_at`: see `handle_experiment_new`.
    filed_on = (args.trading_day or resolve_trading_day()).isoformat()
    register, _ = register_arms(register, list(load.specs), filed_on=filed_on)
    added = sorted(set(register.all_arms()) - before)
    already_present = sorted(spec.arm_id for spec in load.specs if spec.arm_id in before)
    refused = [
        {"arm": r.arm, "unresolvable": list(r.unresolvable), "reason": r.reason}
        for r in load.refusals
    ]
    report = {
        "slot": args.slot,
        "read": load.n_read,
        "registered": added,
        "already_present": already_present,
        "refused": refused,
        # Registered, but cannot produce until a declared producer lands
        # (`alpha-engine-config-I11030`).
        "waiting": [dependency.describe() for dependency in load.waiting],
        "filed_on": filed_on,
    }
    if args.dry_run:
        print(json.dumps({**report, "registered": [], "would_register": added}, indent=2))
        return 0

    def job(ctx: Any) -> None:
        # FIRST, before the write that can raise, so a failed run still carries its refusals.
        for metric in load.refusal_metrics:
            ctx.record_metric(metric)
        for refusal in load.refusals:
            ctx.record_rejected(
                _refusal_reason(args.slot, refusal),
                1,
            )
        payload = write_register(store, args.slot, register)
        ctx.record_output(arm_register_key(args.slot), payload, schema_version="arm_register.v1")
        ctx.record_rows(rows_in=load.n_read, rows_out=len(added))
        ctx.record_metric(
            _arms_appended_metric(slot=args.slot, added=added, filed_on=filed_on, now=ctx.started)
        )
        ctx.record_metric(
            {
                "name": REGISTER_COVERAGE_METRIC,
                "module": "crucible.track_a",
                "metric_type": "coverage",
                "value": float(len(added)),
                "unit": "arms",
                "n_floor": 0,
                "status": "OK",
                "status_reason": (
                    f"slot {args.slot}: {load.n_read} recipe(s) read from the release in "
                    f"force, {len(added)} registered, {len(already_present)} already "
                    f"present, {len(load.refusals)} refused at registration"
                ),
                "source_path": arm_register_key(args.slot),
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        print(json.dumps(report, indent=2))

    run_job(
        "experiment.register",
        job,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        # Four slots share one job name and one trading day (`alpha-engine-config-I9781`).
        discriminator=args.slot,
    )
    return 0


def _refusals_from(unservable: SlotUnservableError) -> list[str]:
    """One rejection string per refused arm, read from the STRUCTURED field.

    `args[0]` is the formatted message, and iterating a str yields one rejection per character.
    """
    return [
        f"{refusal.arm}: {refusal.reason}" for refusal in getattr(unservable, "refusals", ())
    ] or [str(unservable)]


def _register_nothing_registrable(
    args: argparse.Namespace, store: Any, unservable: SlotUnservableError
) -> int:
    """The `SlotUnservableError` branch of :func:`handle_experiment_register`, whose docstring
    says why it files an `ok` manifest instead of raising.
    """
    # `SlotUnservableError` is raised with a tuple of strings or with one string, and iterating a
    # string yields characters, so the shape is normalised here.
    refusals = _refusals_from(unservable)
    reason = str(unservable)
    report = {
        "slot": args.slot,
        "read": len(refusals),
        "registered": [],
        "already_present": [],
        "refused": refusals,
        "nothing_registrable": True,
    }
    if args.dry_run:
        print(json.dumps({**report, "would_register": []}, indent=2))
        return 0

    def job(ctx: Any) -> None:
        for refusal in refusals:
            ctx.record_rejected(f"{args.slot}: {refusal}"[:200], 1)
        ctx.record_rows(rows_in=len(refusals), rows_out=0)
        ctx.record_metric(
            {
                "name": REGISTER_COVERAGE_METRIC,
                "module": "crucible.track_a",
                "metric_type": "coverage",
                "value": 0.0,
                "unit": "arms",
                "n_floor": 0,
                # Not `OK`: a slot that registers nothing must not read like one with nothing left
                # to do.
                "status": "unservable",
                "status_reason": (
                    f"slot {args.slot}: no recipe is registrable outside a cycle, so this "
                    f"stage registered nothing and did not fail the arc. {reason}"
                )[:800],
                "source_path": arm_register_key(args.slot),
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        print(json.dumps(report, indent=2))

    run_job(
        "experiment.register",
        job,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        discriminator=args.slot,
    )
    return 0


def _refusal_reason(slot: str, refusal: Any) -> str:
    """The rejection string, fitted at the call site.

    `RunContext.record_rejected` RAISES over 200 characters (`alpha-engine-config-I10484`), so
    the arm and its unresolvable inputs come first.
    """
    detail = f"{slot}:{refusal.arm} unresolvable inputs {sorted(refusal.unresolvable)}"
    return detail[:200]


def handle_experiment_run(args: argparse.Namespace) -> int:
    config = _settings(args)
    store = config.store()
    module = _slot_module(getattr(args, "slot", None) or "r")
    # NO `--dry-run` branch (`alpha-engine-config-I11012`): the store records the writes, so the
    # body below runs for real and `crucible.cli.main` prints the keys it would have written.
    ctx = run_job(
        "experiment.run",
        lambda c: module.produce(c, settings=config, arm_name=getattr(args, "arm", None)),
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        # Passed so that the run says it wrote nothing; the store decides that, not this flag.
        dry_run=bool(getattr(args, "dry_run", False)),
        # Four slots share one job name and one trading day (`alpha-engine-config-I9781`).
        discriminator=args.slot,
    )
    print(json.dumps({"run_id": ctx.run_id, "outputs": [o["key"] for o in ctx.outputs]}, indent=2))
    return 0


def handle_serve_daily(args: argparse.Namespace) -> int:
    """`serve.daily --slot {m,u,s}`: one slot's daily output for one session.

    The body is the slot module's own ``serve_daily``. M scores its champion from the fit of
    record and publishes the predictions feed (`alpha-engine-config-I12047`), U publishes its
    champion's cut, and S records every live challenger's construction inputs from those two
    (`alpha-engine-config-I12021`).
    """
    servers = daily_servers()
    if args.slot not in servers:
        raise SystemExit(
            f"slot {args.slot!r} has no daily serving entry point; "
            f"`crucible.slots.daily_servers()` reads {sorted(servers)} live. Exiting 0 here "
            "would read as a feed that was published."
        )
    config = _settings(args)
    store = config.store()
    today = _today()
    # The lease `data.daily` holds, so M, U and S never write at the same time, and
    # `--skip-if-ok` is decided inside it (`alpha-engine-config-I12020`).
    with _daily_chain_lease(store, "serve.daily", args):
        return _serve_daily_body(args, config, store, today, servers)


def _serve_daily_body(
    args: argparse.Namespace, config: Any, store: Any, today: dt.date, servers: dict[str, Any]
) -> int:
    day = args.trading_day.isoformat()
    skip_if_ok = bool(getattr(args, "skip_if_ok", False))
    if skip_if_ok and already_ok(store, "serve.daily", day, discriminator=args.slot):
        noop, detail = _already_ok_noop(
            "serve.daily", manifest_key("serve.daily", day, discriminator=args.slot)
        )
        ctx = run_job(
            "serve.daily",
            noop,
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            dry_run=bool(getattr(args, "dry_run", False)),
            discriminator=f"{args.slot}.{today.isoformat()}-already-ok",
        )
        print(json.dumps({"run_id": ctx.run_id, "outputs": [], "detail": detail}, indent=2))
        return 0
    if not skip_if_ok and getattr(args, "date", None) is None and not is_trading_day(today):
        # `data.daily`'s holiday guard, for the same reason.
        detail = (
            f"{today.isoformat()} is not an NYSE trading day; the schedule fired on a "
            f"holiday. No feed is owed beyond {args.trading_day.isoformat()}'s."
        )

        def _holiday_noop(ctx: Any) -> None:
            ctx.record_metric(
                {
                    "name": "serve.daily.holiday_noop",
                    "module": "crucible.track_a",
                    "metric_type": "gauge",
                    "value": 1.0,
                    "unit": "count",
                    "n_floor": 0,
                    "status": "OK",
                    "status_reason": detail,
                    "source_path": manifest_key(
                        "serve.daily", args.trading_day.isoformat(), discriminator=args.slot
                    ),
                    "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
            )

        ctx = run_job(
            "serve.daily",
            _holiday_noop,
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            dry_run=bool(getattr(args, "dry_run", False)),
            discriminator=f"{args.slot}.{today.isoformat()}",
        )
        print(json.dumps({"run_id": ctx.run_id, "outputs": [], "detail": detail}, indent=2))
        return 0
    module = servers[args.slot]
    result: dict[str, Any] = {}
    try:
        ctx = run_job(
            "serve.daily",
            lambda c: result.update(module.serve_daily(c, settings=config)),
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            dry_run=bool(getattr(args, "dry_run", False)),
            discriminator=args.slot,
        )
    except Exception:
        if not getattr(args, "dry_run", False):
            _page_serve_failure_now(store, args.trading_day, args.slot)
        raise
    print(
        json.dumps(
            {
                "run_id": ctx.run_id,
                "champion": result.get("champion"),
                "outputs": [o["key"] for o in ctx.outputs],
            },
            indent=2,
        )
    )
    return 0


def _page_serve_failure_now(store: Store, trading_day: dt.date, slot: str) -> None:
    """Page a failed `serve.daily` the moment its manifest is written.

    The 21:00 ET sweep would page it about 23 hours later (`alpha-engine-config-I16157`).
    :func:`crucible.alerts.page_failed_run` files the sweep's own page, so it is not sent twice.

    One bounded swallow (repo rule 5): (a) a page that could not be sent here (b) leaves the
    run's own failure, which the caller re-raises, and the sweep, which still pages it;
    (c) the reason is printed on the box console.
    """
    try:
        page_failed_run(store, job="serve.daily", trading_day=trading_day, discriminator=slot)
    except Exception as exc:  # noqa: BLE001 - see (a)-(c) above
        print(
            f"serve.daily --slot {slot}: the at-once failure page was not sent "
            f"({type(exc).__name__}: {exc}); the 21:00 ET alerts.sweep still pages it",
            file=sys.stderr,
        )


def handle_experiment_backfill(args: argparse.Namespace) -> int:
    """`experiment.backfill`: one arm's history over a session range
    (`alpha-engine-config-I10696`).

    :func:`crucible.backfill.run_backfill` does the work, handed the slot's own per-session
    history producer, which is `experiment.run`'s fitting path without the serving half
    (`alpha-engine-config-I11005`). There must never be a second fitting path.

    The manifest is keyed to ``--to`` and discriminated by `{slot}.{arm}`.
    """
    config = _settings(args)
    store = config.store()
    module = _slot_module(args.slot)
    # The dry run resolves it with the same call. `produce_history`, not `produce`, keeps a
    # backfill out of the serving path (`alpha-engine-config-I11005`).
    produce = history_producer(module)
    start = dt.date.fromisoformat(args.from_date)
    end = dt.date.fromisoformat(args.to_date)
    specs = _recipes_for_registration(args.slot, config=config, store=store)
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        # The job's own checks, in the job's order, so a rehearsal refuses what the job refuses. The
        # body below then runs against a store that records its writes.
        from crucible.backfill import (  # noqa: PLC0415 - one call site
            arm_id_for,
            sessions_in_range,
        )

        sessions = sessions_in_range(start, end)
        # RAISES as the job does: whether the arm is registered is the same on every host.
        arm_id = arm_id_for(specs, slot=args.slot, arm=name_component(args.arm))
        print(
            f"experiment.backfill --slot {args.slot} --arm {args.arm} ({arm_id}) will "
            f"rehearse {len(sessions)} session(s) {start}..{end} through "
            f"{module.__name__}.produce_history, which does not enter the serving path. "
            "Every read is real; every write is recorded, not performed. The in-region "
            "guard is REPORTED rather than raised — it is a property of the host, and a "
            "laptop rehearsal of a range that will be dispatched in region is the normal "
            "case."
        )
    result: dict[str, Any] = {}
    ctx = run_job(
        "experiment.backfill",
        lambda c: result.update(
            run_backfill(
                c,
                produce=produce,
                specs=specs,
                settings=config,
                slot=args.slot,
                arm=name_component(args.arm),
                start=start,
                end=end,
                force=bool(getattr(args, "force", False)),
                i_am_in_region=bool(getattr(args, "i_am_in_region", False)),
                rehearsal=dry_run,
            )
        ),
        store=store,
        trading_day=end,
        run_mode=getattr(args, "run_mode", None),
        dry_run=dry_run,
        # Many arms share one job name and one `--to` session (`alpha-engine-config-I9781`).
        discriminator=f"{args.slot}.{name_component(args.arm)}",
    )
    print(
        json.dumps(
            {
                "run_id": ctx.run_id,
                "arm_id": result.get("arm_id"),
                "produced": len(result.get("produced", [])),
                "already_present": len(result.get("already_present", [])),
                "refused": result.get("refused", []),
                "in_region_verdict": result.get("in_region_verdict"),
            },
            indent=2,
        )
    )
    return 0


def handle_experiment_grade(args: argparse.Namespace) -> int:
    config = _settings(args)
    store = config.store()
    module = _slot_module(args.slot)
    # NO `--dry-run` branch, as for `experiment.run`: it must answer whether a replay would
    # rewrite that day's `arena_cycle.json`, which only this job writes
    # (`alpha-engine-config-I10721`).
    result: dict[str, Any] = {}

    def job(ctx: Any) -> None:
        result.update(module.grade(ctx, settings=config))

    ctx = run_job(
        "experiment.grade",
        job,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        # Passed so that the run says it wrote nothing; the store decides that, not this flag.
        dry_run=bool(getattr(args, "dry_run", False)),
        # Four slots share one job name and one trading day (`alpha-engine-config-I9781`).
        discriminator=args.slot,
    )
    print(
        json.dumps(
            {
                "run_id": ctx.run_id,
                "arena_cycle_key": result.get("arena_cycle_key"),
                "pointer": result.get("pointer", {}).get("status"),
                "champion": result.get("pointer", {}).get("champion"),
                "scored_arms": result.get("scored_arms"),
                "settled_dates": result.get("settled_dates"),
                "controls": result.get("controls"),
                "trial_rows_appended": result.get("trial_rows_appended"),
            },
            indent=2,
        )
    )
    return 0


# -- transparency ----------------------------------------------------------


def _lineage_keys(node: Any) -> list[str]:
    """Every key the walk touched, root first, depth-first, de-duplicated."""
    out: list[str] = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current.key not in out:
            out.append(current.key)
        stack.extend(reversed(current.parents))
    return out


def handle_explain(args: argparse.Namespace) -> int:
    """The lineage walk (plan §10.8).

    It writes no artifact, but records every key it WALKED as an input:
    `crucible.gate._clause_explain_walks_a_verdict` looks for a manifest of this job whose
    inputs include a `verdict.json`.

    **`--verify-chain`** (`alpha-engine-config-I10625`) is checked after the walk is printed
    and recorded. A broken chain is not a failure of the walk, which is what shows the break,
    so it makes the command exit non-zero and leaves the manifest `ok`.

    **`--select-newest-verdict`** (`alpha-engine-config-I10858`) is the scheduled arc stage's
    own flag, because a stage names no target. It cannot be combined with a `target`. With no
    verdict in the store it raises inside `job()`, so a `failed` manifest is still filed.
    """
    config = _settings(args)
    store = config.store()
    select_newest = bool(getattr(args, "select_newest_verdict", False))
    target = args.target
    if select_newest and target:
        raise SystemExit("--select-newest-verdict and an explicit target are mutually exclusive")
    if not select_newest and not target:
        raise SystemExit(
            "explain requires a target (RUN_ID|VERDICT_KEY) or --select-newest-verdict"
        )
    captured: dict[str, Any] = {}

    def job(ctx: Any) -> None:
        walk_target = select_newest_settled_verdict(store) if select_newest else target
        if select_newest:
            print(f"selected newest settled verdict: {walk_target}")
        lineage = explain_lineage(store, walk_target)
        captured["lineage"] = lineage
        for key in _lineage_keys(lineage):
            if store.exists(key):
                ctx.record_input(key, store.get_bytes(key))
        print(render_lineage(lineage))

    run_job(
        "explain",
        job,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if getattr(args, "verify_chain", False):
        _verify_chain_or_refuse(captured["lineage"])
    return 0


def _verify_chain_or_refuse(lineage: Any) -> None:
    """`--verify-chain`'s check.

    `lineage.chain` is `None` when the walk never crossed the money path, which is not an
    error. Otherwise `raise_if_broken()` raises `MoneyPathChainError` on a broken chain.
    """
    chain = lineage.chain
    if chain is not None:
        chain.raise_if_broken()


def handle_experiment_retire(args: argparse.Namespace) -> int:
    """`experiment.retire`: retire one arm on a named operator ruling.

    :func:`crucible.retire.retire_arm` does the work, and every refusal raises before anything
    is written. The manifest is discriminated by `{slot}.{arm}`.
    """
    from crucible.retire import retire_arm  # noqa: PLC0415 - one call site

    config = _settings(args)
    store = config.store()
    dry_run = bool(getattr(args, "dry_run", False))
    retired_date = (args.trading_day or resolve_trading_day()).isoformat()
    result: dict[str, object] = {}

    def job(ctx: RunContext) -> None:
        outcome = retire_arm(
            store,
            slot=args.slot,
            arm=args.arm,
            ruling=args.ruling,
            reason=" ".join(args.reason),
            retired_date=retired_date,
            write=not dry_run,
        )
        result.update(outcome.to_dict())
        if not dry_run:
            if outcome.register_written:
                ctx.record_output(
                    arm_register_key(args.slot),
                    store.get_bytes(arm_register_key(args.slot)),
                    schema_version="arm_register.v1",
                )
            ctx.record_output(outcome.log_key, store.get_bytes(outcome.log_key))
        ctx.record_rows(rows_in=1, rows_out=1)

    ctx = run_job(
        "experiment.retire",
        job,
        store=store,
        trading_day=args.trading_day,
        run_mode=getattr(args, "run_mode", None),
        dry_run=dry_run,
        discriminator=f"{args.slot}.{name_component(args.arm)}",
    )
    print(json.dumps({"run_id": ctx.run_id, "dry_run": dry_run, **result}, indent=2))
    return 0


HANDLERS = {
    "data.daily": handle_data_daily,
    "data.weekly": handle_data_weekly,
    "data.heal": handle_data_heal,
    "experiment.new": handle_experiment_new,
    "experiment.register": handle_experiment_register,
    "experiment.run": handle_experiment_run,
    "experiment.backfill": handle_experiment_backfill,
    "experiment.retire": handle_experiment_retire,
    "experiment.grade": handle_experiment_grade,
    "serve.daily": handle_serve_daily,
    "explain": handle_explain,
}


def add_track_a_arguments(name: str, sub: argparse.ArgumentParser) -> None:
    """Track-A-only flags for one subcommand."""
    if name == "experiment.retire":
        sub.add_argument(
            "--ruling",
            required=True,
            help=(
                "Where the retirement was decided: the tracker issue or decision that ruled it. "
                "Required: a retirement nobody can trace to a decision is refused."
            ),
        )
        sub.add_argument(
            "--reason",
            nargs="+",
            required=True,
            help="Why the arm leaves the arena. Several words are joined with spaces.",
        )
    if name in ("data.daily", "serve.daily"):
        # Opt-in, in the dispatch's own argv, because a day has several starters. Without it an
        # operator's deliberate rerun of an `ok` day is never skipped
        # (`alpha-engine-config-I12020`).
        sub.add_argument(
            "--skip-if-ok",
            dest="skip_if_ok",
            action="store_true",
            help=(
                "If this job's canonical manifest for the trading day (and slot) "
                "already reads `ok`, file an `ok` no-op manifest of its own and write "
                "nothing else. A `failed` or absent manifest is re-run. Decided under "
                "the daily-chain lease, so two starters cannot both decide it is not done."
            ),
        )
    if name == "data.daily":
        sub.add_argument(
            "--then-serve",
            dest="then_serve",
            action="store_true",
            help=(
                "Once this trading day's data.daily manifest reads `ok`, run "
                "`serve.daily --skip-if-ok` for slots m, u and s, one at a time, in "
                "this process. Nothing is served when the compile did not succeed."
            ),
        )
    if name in ("data.daily", "data.weekly", "data.heal"):
        sub.add_argument(
            "--source",
            default="arctic",
            help="Price source. `arctic` is the only production source; it never falls back.",
        )
        # alpha-engine-config-I10457: the dedicated-library override.
        sub.add_argument(
            "--arctic-library",
            dest="arctic_library",
            default=None,
            help=(
                "Dedicated ArcticDB library name to read instead of the production "
                "`universe` library. ADDITIVE: absent, behaviour is unchanged "
                "production. Never set outside the integration test tier, which "
                "resolves it from CRUCIBLE_INTEGRATION_ARCTIC_LIBRARY via "
                "crucible.required.require_env — that is the only caller that "
                "declares this flag."
            ),
        )
        sub.add_argument(
            "--symbols",
            help=(
                "Comma-separated expected universe. This is the DENOMINATOR of the "
                "coverage ratio, and `run_daily`/`run_weekly` refuse to run without one "
                "— a ratio computed over whatever arrived always reads 1.0, and the "
                "coverage floor cannot fire with no denominator to measure it against. "
                "Absent, the universe is read from the document CRUCIBLE_UNIVERSE_URI "
                "names (a membership document or a pointer to one; see "
                "crucible.data.universe), and a copy is written beside the run under "
                # Historical citation, not a phase pointer: alpha-engine-config-I9757
                # defect #2 is where this specific gap was first found. Kept in this
                # comment rather than the --help text per alpha-engine-config-I9839.
                "universe/declared/. Neither given: the job refuses."
            ),
        )
    if name == "data.heal":
        sub.add_argument("--from", dest="from_date", required=True, metavar="YYYY-MM-DD")
        sub.add_argument("--to", dest="to_date", required=True, metavar="YYYY-MM-DD")
        sub.add_argument(
            "--i-am-in-region",
            action="store_true",
            help=(
                "Override the in-region guard. The ONLY override — there is no "
                "environment variable and no config key, because the failure mode is an "
                "operator in a hurry."
            ),
        )
    if name == "experiment.backfill":
        sub.add_argument("--from", dest="from_date", required=True, metavar="YYYY-MM-DD")
        sub.add_argument("--to", dest="to_date", required=True, metavar="YYYY-MM-DD")
        sub.add_argument(
            "--force",
            action="store_true",
            help=(
                "Reproduce a session whose three artifacts already exist. Without it "
                "an already-produced session is skipped and reported as such, which is "
                "what makes an interrupted backfill resumable by rerunning it."
            ),
        )
        sub.add_argument(
            "--i-am-in-region",
            action="store_true",
            help=(
                "Override the in-region guard. The ONLY override — same rule and same "
                "reason as `data.heal`: the failure mode is an operator in a hurry."
            ),
        )
    if name in (
        "experiment.new",
        "experiment.register",
        "experiment.run",
        "experiment.backfill",
        "experiment.grade",
    ):
        sub.add_argument(
            "--strategy-dir",
            help=(
                "Checkout of alpha-engine-config/strategy/. Absent, arms are read from "
                "the strategy tree synced into the store."
            ),
        )
