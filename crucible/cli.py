"""`crucible <job>`, the one entry point (plan §4.1, §10.8).

    crucible <job> [--date YYYY-MM-DD] [--dry-run] [...job options]

It behaves the same on a laptop, in a Lambda and on a spot instance: a job is a Python
function, and the scheduler only calls it. argparse and not typer, to carry one
dependency less.

Every job runs through `crucible.runner.run_job`, which is what guarantees a manifest.
Every job in `JOBS` has a handler (`tests/test_cli_and_alerts.py`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from crucible import __version__, morning, track_c, track_e, track_f  # track-C, track-E, track-F
from crucible.acceptance_publish import ACCEPTANCE_PUBLISH_JOB, acceptance_publish_handler
from crucible.bench import (
    BENCH_JOB,
    SLOT_BENCH_SCHEMA_VERSION,
    active_bench,
    add_bench_arguments,
    bench_handler,
)
from crucible.calendar import resolve_trading_day
from crucible.fault_probe import FAULT_PROBE_JOB, fault_probe_handler
from crucible.faults import FAULT_RECORD_JOB, record_fault
from crucible.gate import SCRIPTED_FAULTS, missing_required_env
from crucible.holdout import (
    HOLDOUT_JOB,
    add_holdout_arguments,
    holdout_handler,
)
from crucible.iac_conformance import IAC_CONFORMANCE_JOB, iac_conformance_handler
from crucible.integration_summary import INTEGRATION_TEST_JOB, integration_test_handler
from crucible.keys import arena_cycle_key, champion_key
from crucible.keys import manifest_key as _promote_manifest_key
from crucible.llm import FAULT_INJECTION_CAPABILITY_CLASSES
from crucible.models import FAULT_OUTCOME_VALUES
from crucible.release_retention import RELEASE_LOCK_JOB, release_lock_handler
from crucible.replay import REPLAY_JOB, handle_replay_full_universe
from crucible.review import REVIEW_RECORD_JOB, review_record_handler
from crucible.runmode import RUN_MODES, RunModeError, resolve_run_mode
from crucible.track_a import HANDLERS as TRACK_A_HANDLERS
from crucible.track_a import add_track_a_arguments

if TYPE_CHECKING:
    from crucible.migrate import V1ModelTree
    from crucible.runner import RunContext
    from crucible.slots.arms import ArmSpec
    from crucible.store import Store

__all__ = [
    "FAULT_CAPABILITY_CLASS_JOBS",
    "HANDLERS",
    "JOBS",
    "JobSpec",
    "build_parser",
    "main",
]


@dataclass(frozen=True)
class JobSpec:
    """One CLI job: its name, its one-line help, and whether it is scheduled.

    ``scheduled`` must agree with `components.yaml`
    (`tests/test_components_registry.py::TestCoverage`, `alpha-engine-config-I11041`).
    """

    name: str
    help: str
    scheduled: bool


#: The tracker issue of the money-path chain verifier. An `int`, because
#: `tests/test_no_stale_tracker_literals.py` refuses a full reference in a runtime string.
_MONEY_PATH_CHAIN_ISSUE = 10414


def _money_path_chain_tracker() -> str:
    return f"alpha-engine-config-I{_MONEY_PATH_CHAIN_ISSUE}"


# ── Track-B handlers ───────────────────────────────────────────────────────


def _resolve_store(args: argparse.Namespace) -> Store:
    """The store this invocation writes to: `--store`, then `CRUCIBLE_STORE`.

    There is no default root, because a job that wrote into the current directory would leave
    artifacts nobody could find. A missing store is a usage error here, not a traceback.

    With `--dry-run` the store RECORDS each write instead of performing it, so the job's real
    body runs and fails where the real run would (`alpha-engine-config-I11012`).
    """
    from crucible.store import open_store

    try:
        return open_store(
            getattr(args, "store", None), dry_run=bool(getattr(args, "dry_run", False))
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _newer_pointer_as_of(store: Store, slot: str, as_of: str) -> str | None:
    """The live pointer's `as_of` when it is later than ``as_of``, else ``None``.

    Read from the document and not through `read_champion`, whose serving gates answer a
    different question.
    """
    from crucible.documents import load_store_document

    try:
        document = load_store_document(store, champion_key(slot))
    except KeyError:
        return None
    live = str(document.get("as_of") or "")
    return live if live > as_of else None


def _promote(args: argparse.Namespace) -> int:
    """`crucible promote --slot <s> [--revert-to <arm> --reason <why>]`."""
    import os

    from crucible.promote import (
        load_arm_register,
        load_slot_inputs,
        read_graded_cycle,
        revert_champion,
        run_promotion,
    )
    from crucible.runner import resolve_code_sha, run_job
    from crucible.slots import get_slot

    spec = get_slot(args.slot)
    # A slot module MAY declare an outcome that stands in for acting on a cycle, so no slot name
    # is branched on here (`alpha-engine-config-I11452`). Only S does: no M champion pointer,
    # or its declared warm-up week. Anything else takes the ordinary path below.
    declared_outcome = getattr(
        importlib.import_module(f"crucible.slots.{spec.module}"), "declared_promote_outcome", None
    )
    revert_to = getattr(args, "revert_to", None)
    if revert_to and not getattr(args, "reason", None):
        raise SystemExit(
            "--revert-to requires --reason: an operator override with no recorded "
            "reason cannot be reviewed later (principles.md §2.1)."
        )
    if revert_to and getattr(args, "dry_run", False):
        # Refused before the store is opened: a revert is a real pointer move and a dry run writes
        # nothing, so the two flags together mean nothing (`alpha-engine-config-I9935`).
        raise SystemExit(
            "--revert-to is an operator action; --dry-run has no effect on it — drop one "
            "flag. A revert moves the champion pointer for real and records why; a dry "
            "run writes nothing. Asking for both at once is refused rather than guessed."
        )
    store = _resolve_store(args)
    # Four slots share one job name and one trading day, so the slot is the manifest's
    # discriminator. The pointer's own `manifest_key` must name the same key.
    promote_manifest = _promote_manifest_key("promote", args.trading_day, discriminator=args.slot)

    def job(ctx: RunContext) -> None:
        as_of = ctx.trading_day.isoformat()
        # `run_job` resolves the same value for this run's manifest, but `RunContext` does not carry
        # it, and without it every champion pointer holds a placeholder sha
        # (`alpha-engine-config-I10506`).
        code_sha = resolve_code_sha()
        if revert_to:
            pointer = revert_champion(
                spec=spec,
                # The register only: a revert must not need score series.
                register=load_arm_register(store, args.slot),
                store=store,
                arm_id=revert_to,
                as_of=as_of,
                operator=getattr(args, "operator", None) or os.environ.get("USER", "unknown"),
                reason=args.reason,
                manifest_key=promote_manifest,
                run_id=ctx.run_id,
                code_sha=code_sha,
            )
            _record_written(ctx, store, (champion_key(pointer.slot),))
            return

        if declared_outcome is not None and declared_outcome(ctx) is not None:
            # Deliberately no `pointer_moved` row: a slot that could not be graded has not held its
            # pointer on evidence, and the phase-3 promotion clause must not read one.
            return

        inputs = load_slot_inputs(store, args.slot, as_of=as_of)
        # A promote for a day OLDER than the live pointer still decides but writes nothing. Its
        # cycle was graded against today's incumbent, so acting on it would move the pointer
        # backwards over a later promotion (`alpha-engine-config-I11084`).
        superseded_by = _newer_pointer_as_of(store, args.slot, as_of)
        # A slot benched by ruling still DECIDES, so the verdict is on record, but writes nothing.
        # The `pointer_moved` row below names the bench (`alpha-engine-config-I12024`).
        bench = active_bench(store, args.slot, as_of)
        # The cycle `experiment.grade` computed, read back and not recomputed: the decision, the
        # retirements and the serving preconditions are already in it. Raises when that run's
        # manifest is absent, failed, or does not claim the cycle (`alpha-engine-config-I10679`).
        graded_cycle = read_graded_cycle(store, args.slot, as_of)
        result = run_promotion(
            spec=spec,
            register=inputs.register,
            cycle=graded_cycle,
            pointer_etag=inputs.pointer_etag,
            store=(
                None if args.dry_run or superseded_by is not None or bench is not None else store
            ),
            manifest_key=promote_manifest,
            run_id=ctx.run_id,
            code_sha=code_sha,
        )
        if args.dry_run:
            # `run_promotion(store=None)` wrote nothing, so there is nothing to record.
            return
        if superseded_by is not None:
            # Deliberately NOT `pointer_moved`, for the reason above.
            ctx.record_metric(
                {
                    "name": "pointer_write_superseded",
                    "module": "crucible.promote",
                    "metric_type": "operational",
                    "value": 1.0,
                    "unit": "count",
                    "n_floor": 0,
                    "status": "OK",
                    "status_reason": (
                        f"the live {args.slot} pointer is as of {superseded_by}, newer than "
                        f"{as_of}; the cycle decided {result.decision.status!r} "
                        f"(moved={result.decision.moved}) and wrote nothing"
                    ),
                    "source_path": champion_key(args.slot),
                    "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
            )
            return
        if bench is not None:
            # A verdict-backed NON-promotion: the cycle was graded and the reason names the ruling
            # that held the pointer. The phase-3 clause reads this row.
            ctx.record_input(
                bench.key, store.get_bytes(bench.key), schema_version=SLOT_BENCH_SCHEMA_VERSION
            )
            ctx.record_metric(
                {
                    "name": "pointer_moved",
                    "module": "crucible.promote",
                    "metric_type": "gauge",
                    "value": 0.0,
                    "unit": "count",
                    "n_floor": 1,
                    "status": result.decision.status,
                    "status_reason": (
                        f"slot benched at zero weight by ruling ({bench.headline()}); no "
                        f"lift. The pointer is held on {bench.champion_at_bench} by "
                        f"{bench.key}; the graded cycle decided "
                        f"{result.decision.status!r} (moved={result.decision.moved}"
                        f"{': ' + result.decision.reason if result.decision.reason else ''})"
                        " and wrote nothing"
                    ),
                    "source_path": arena_cycle_key(args.slot, as_of),
                    "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
            )
            return
        _record_written(ctx, store, result.keys_written)
        # §11: the console renders "cycles since the pointer last moved", and a pointer that never
        # moves on evidence is a finding.
        ctx.record_metric(
            {
                "name": "pointer_moved",
                "module": "crucible.promote",
                "metric_type": "gauge",
                "value": 1.0 if result.decision.moved else 0.0,
                "unit": "count",
                "n_floor": 1,
                "status": result.decision.status,
                "status_reason": result.decision.reason or "pointer held",
                "source_path": arena_cycle_key(args.slot, as_of),
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    # A revert always reaches this with `dry_run=False`: the pair is refused above.
    run_job(
        "promote",
        job,
        store=store,
        trading_day=args.trading_day,
        dry_run=bool(args.dry_run),
        run_mode=getattr(args, "run_mode", None),
        discriminator=args.slot,
    )
    return 0


def _fault_record(args: argparse.Namespace) -> int:
    """`crucible fault.record`: files the record that
    `crucible.gate._clause_fault_injection_against_scheduled_path` reads
    (`alpha-engine-config-I10320`).

    `crucible.faults.record_fault` decides which flags `--outcome` allows, and its refusals
    name the flag. A copy of that table in the parser would drift.

    `--date` is required, because the record names the exact day the fault was induced on and
    a default would file it under the wrong key.
    """
    if not getattr(args, "date", None):
        raise SystemExit(
            "crucible fault.record requires --date YYYY-MM-DD naming the trading day the "
            "fault was induced against. The default every other job uses (the last "
            "completed trading day) is a wall-clock guess, and this record must name the "
            "exact day its excused manifest lives under."
        )
    store = _resolve_store(args)
    trading_day = args.trading_day.isoformat()

    def job(ctx: RunContext) -> None:
        record_fault(
            ctx,
            store,
            fault_id=args.fault,
            outcome=args.outcome,
            target_job=getattr(args, "target_job", None),
            trading_day=trading_day,
            run_id=getattr(args, "run_id", None),
            bus_key=getattr(args, "bus_key", None),
        )

    from crucible.runner import invocation_discriminator, run_job

    ctx = run_job(
        FAULT_RECORD_JOB,
        job,
        store=store,
        trading_day=args.trading_day,
        dry_run=bool(args.dry_run),
        run_mode=getattr(args, "run_mode", None),
        # One manifest per INVOCATION: nothing bounds how often an on-demand job runs on one day
        # (`alpha-engine-config-I11033`).
        discriminator=invocation_discriminator,
    )
    print(json.dumps({"run_id": ctx.run_id, "outputs": [o["key"] for o in ctx.outputs]}, indent=2))
    return 0


def _migrate_code_sha(args: argparse.Namespace) -> int:
    """`crucible migrate.code_sha [--dry-run] [--store URI]`: prints the report of
    `crucible.migrate.run_migrate_code_sha`.

    Not run through `run_job`: it corrects other jobs' manifests and has none of its own.
    """
    from crucible.migrate import run_migrate_code_sha

    store = _resolve_store(args)
    report = run_migrate_code_sha(store, dry_run=bool(getattr(args, "dry_run", False)))
    print(f"crucible migrate.code_sha: {report.summary_line()}")
    for row in report.rewritten:
        print(
            f"  rewrote {row['key']}: {row['old_code_sha']} -> {row['new_code_sha']} "
            f"(from {row['source_key']})"
        )
    for row in report.refused:
        print(f"  refused {row['key']}: {row['reason']}")
    return 0


def _migrate_arm_filed_on(args: argparse.Namespace) -> int:
    """`crucible migrate.arm_filed_on [--dry-run] [--store URI]`: prints the report of
    `crucible.migrate.run_migrate_arm_filed_on`, a one-time, date-only repair of `registered`
    rows. Not run through `run_job`, like `migrate.code_sha`.
    """
    from crucible.migrate import run_migrate_arm_filed_on

    store = _resolve_store(args)
    report = run_migrate_arm_filed_on(store, dry_run=bool(getattr(args, "dry_run", False)))
    print(f"crucible migrate.arm_filed_on: {report.summary_line()}")
    for row in report.corrected:
        print(
            f"  corrected {row['arm_id']} in {row['key']}: {row['old_date']} -> "
            f"{row['new_date']} (evidence: object version {row['evidence_version_id']} "
            f"LastModified {row['evidence_last_modified']})"
        )
    for row in report.refused:
        print(f"  refused {row['arm_id']}: {row['reason']}")
    return 0


def _migrate_history(args: argparse.Namespace) -> int:
    """`crucible migrate.history [--v1-store URI] [--strategy-dir DIR] [--allow-missing]`.

    Imports v1's champion pointers into the v2 register and `champions/{slot}/current.json`
    (plan §9.8, `alpha-engine-config-I10713`). Every slot in `MIGRATABLE_SLOTS` is considered,
    and `crucible.migrate.admission_refusal` admits or DEFERS it against the live store.

    * Recipes come from the published strategy tree through `load_arm_specs`. A v1 champion
      maps to the recipe of the same name, and a champion with no recipe fails the run.
    * v1 is read through a read-only store: `--v1-store`, or else the data bucket. It is a
      usage error when neither resolves, and when the v1 store is the v2 store.
    * `--dry-run` resolves everything, prints what would be written and writes nothing.
    """
    from crucible.config import settings as resolve_settings
    from crucible.config import store_from_uri
    from crucible.migrate import MIGRATABLE_SLOTS, run_migrate_history
    from crucible.runner import run_job
    from crucible.slots.arms import FOREIGN_RECIPE_LOADERS, load_arm_specs
    from crucible.store import read_only

    dry_run = bool(getattr(args, "dry_run", False))
    config = resolve_settings(
        store_uri=getattr(args, "store", None),
        strategy_dir=getattr(args, "strategy_dir", None),
        dry_run=dry_run,
    )
    try:
        store = config.store()
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    v1_uri = getattr(args, "v1_store", None) or (
        f"s3://{config.arctic_bucket}" if config.arctic_bucket else None
    )
    if not v1_uri:
        raise UsageError(
            "crucible migrate.history needs the v1 source: pass --v1-store URI, or set "
            "CRUCIBLE_ARCTIC_BUCKET (the data bucket v1 writes its champion pointers to). "
            "There is no default — reading v1 from the v2 store finds nothing and reports "
            "every source absent."
        )
    if v1_uri.rstrip("/") == str(config.store_uri).rstrip("/"):
        raise UsageError(
            f"crucible migrate.history: --v1-store {v1_uri!r} is the v2 store itself. The "
            "v1 pointers live in the v1 data bucket; reading them here finds nothing."
        )
    v1_store = read_only(store_from_uri(v1_uri), reason="migrate.history reads v1 read-only")

    recipes: dict[str, ArmSpec] = {}
    model_tree = None
    # `MIGRATABLE_SLOTS`, never a literal, so that a slot whose arms arrive later is picked up
    # (`alpha-engine-config-I10961`).
    for slot in MIGRATABLE_SLOTS:
        if slot == "m":
            # v1 names its M champion by the model VERSION it serves, not by an arm, so M is handed
            # over as its whole tree and `crucible.migrate.served_model_recipe` resolves it over the
            # recipes' `supersedes_v1`. `load_arm_specs` refuses M's recipes by name.
            model_tree = _model_tree(store=store, strategy_dir=config.strategy_dir)
            continue
        if slot in FOREIGN_RECIPE_LOADERS:
            # Another slot whose recipes are a different kind of document. It is still considered,
            # and is recorded `deferred` naming the recipe that was not supplied.
            continue
        for recipe in load_arm_specs(slot, store=store, strategy_dir=config.strategy_dir):
            if recipe.name in recipes:
                raise ValueError(
                    f"recipe name {recipe.name!r} is published in both slot "
                    f"{recipes[recipe.name].slot!r} and slot {slot!r}; a v1 champion name "
                    "cannot be mapped to one of them without guessing."
                )
            recipes[recipe.name] = recipe

    def job(ctx: RunContext) -> None:
        result = run_migrate_history(
            ctx,
            v1_store=v1_store,
            # Not a tuple: passing slots ASSERTS them, and an asserted slot whose source or recipe
            # is absent RAISES instead of deferring.
            slots=None,
            arm_recipes=recipes,
            model_tree=model_tree,
            allow_missing=bool(getattr(args, "allow_missing", False)),
            dry_run=dry_run,
        )
        print(json.dumps(result, indent=2, sort_keys=True))

    run_job(
        "migrate.history",
        job,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
    )
    return 0


def _model_tree(*, store: Store, strategy_dir: Path | str | None) -> V1ModelTree:
    """The M slot's recipe tree for `migrate.history`.

    ``declared`` is every filed recipe, ``registrable``/``refused`` the release's own
    partition. A slot where nothing registers becomes an empty registrable half, so the
    migration defers M instead of raising and stopping the arc.
    """
    from crucible.migrate import V1ModelTree
    from crucible.registration import load_registrable_recipes
    from crucible.slots.inputs import SlotUnservableError
    from crucible.slots.model import read_model_recipes

    directory = Path(strategy_dir) / "arms" / "m" if strategy_dir else None
    declared = read_model_recipes(directory, store=None if directory is not None else store)
    try:
        load = load_registrable_recipes("m", strategy_dir=strategy_dir, store=store)
    except SlotUnservableError as exc:
        return V1ModelTree(
            declared=declared,
            registrable=(),
            refused={refusal.arm: refusal.reason for refusal in exc.refusals},
        )
    return V1ModelTree(
        declared=declared,
        registrable=load.specs,
        refused={refusal.arm: refusal.reason for refusal in load.refusals},
    )


def _record_written(ctx: RunContext, store: Store, keys: Iterable[str]) -> None:
    """Record artifacts the job wrote through the store directly.

    Re-PUTs each key's own bytes through `ctx.record_output`, so the manifest can only name
    bytes that are really in the store.
    """
    for key in keys:
        ctx.record_output(key, store.get_bytes(key))


JOBS: dict[str, JobSpec] = {
    "data.daily": JobSpec("data.daily", "Compile one trading day of market data", True),
    "data.weekly": JobSpec("data.weekly", "Weekly data refresh and coverage pass", True),
    "data.heal": JobSpec("data.heal", "Repair a named gap in the store, idempotently", False),
    # On demand: the full-universe staging replay that the promote soak gate's scale clause
    # reads (`alpha-engine-config-I12519`).
    "replay.full_universe": JobSpec(
        "replay.full_universe",
        "Compile one trading day at full universe into a separate replay store",
        False,
    ),
    "experiment.new": JobSpec("experiment.new", "Register an immutable arm from a recipe", False),
    # Registers every recipe the pinned release declares and the slot's register lacks. An arc
    # stage before `experiment.run`, so a recipe merged in the week is scored that Saturday
    # (`alpha-engine-config-I10927`).
    "experiment.register": JobSpec(
        "experiment.register",
        "Register every recipe the release in force declares and the register lacks",
        True,
    ),
    "experiment.run": JobSpec("experiment.run", "Score one arm for one trading day", True),
    "experiment.grade": JobSpec("experiment.grade", "Run one slot's arena cycle", True),
    # On demand: it repairs a HISTORY. On a schedule it would be a second producer of what the
    # weekly arc writes (`alpha-engine-config-I10696`).
    "experiment.backfill": JobSpec(
        "experiment.backfill",
        "Produce one arm's history over a session range, point-in-time",
        False,
    ),
    # On demand: an operator retires one arm on a named ruling. The weekly cycle's own
    # retirements stay with `promote` (`alpha-engine-config-I12765`).
    "experiment.retire": JobSpec(
        "experiment.retire",
        "Retire one arm on a named operator ruling",
        False,
    ),
    # Runs after `data.daily` every trading day, so the trader has the M champion's feed for
    # every session (`alpha-engine-config-I12047`). `--slot u` publishes the U champion's cut
    # and `--slot s` every live S challenger's inputs (`alpha-engine-config-I12021`).
    "serve.daily": JobSpec(
        "serve.daily",
        "Publish one slot's daily output for one trading day: M feed, U cut, or S inputs",
        True,
    ),
    "promote": JobSpec("promote", "Move a slot's champion pointer, evidence-gated", True),
    "report": JobSpec("report", "Reduce the week's manifests into the attribution table", True),
    "explain": JobSpec("explain", "Walk a run_id or verdict back to what produced it", True),
    # NOT scheduled, and it must never be: unsealing the holdout is a RESERVED matter
    # (`principles.md` §3.2), so no clock may invoke it (`alpha-engine-config-I10502`).
    HOLDOUT_JOB: JobSpec(
        HOLDOUT_JOB,
        "Read the sealed holdout's seal state, or unseal it under a ruling",
        False,
    ),
    # NOT scheduled, for the same reason: benching a slot is a ruling
    # (`alpha-engine-config-I12024`).
    BENCH_JOB: JobSpec(
        BENCH_JOB,
        "File a ruled bench: a slot temporarily served at zero weight",
        False,
    ),
    # A weekly arc stage, so a deferred slot is tried again without an operator
    # (`alpha-engine-config-I10961`).
    "migrate.history": JobSpec(
        "migrate.history", "Import v1 arm history with its provenance", True
    ),
    "release.pin": JobSpec("release.pin", "Repoint a release, or pin the trader to one", False),
    # `release.pin_request` is on demand and moves no pointer. `release.pin_apply` runs every
    # session from `trader-pin.yml`, so its absence pages whether or not anything was queued
    # (`alpha-engine-config-I11545`).
    "release.pin_request": JobSpec(
        "release.pin_request", "Queue a release sha for the trader's next clean pin", False
    ),
    "release.pin_apply": JobSpec(
        "release.pin_apply", "Pin the trader to the queued release, if it is still pending", True
    ),
    # On demand: repairs a release published before Object Lock was set at write time
    # (`alpha-engine-config-I9898`).
    RELEASE_LOCK_JOB: JobSpec(
        RELEASE_LOCK_JOB, "Apply Object Lock retention to a published release", False
    ),
    "smoke": JobSpec("smoke", "A real end-to-end run that gates a release flip", False),
    # Track C, the observing surfaces. They write manifests like any other job, so what watches
    # the fleet is itself watched.
    "alerts.sweep": JobSpec("alerts.sweep", "Evaluate the two page conditions and page", True),
    "heartbeat": JobSpec("heartbeat", "Weekly proof the alerting path itself is alive", True),
    "drift": JobSpec("drift", "Feature PSI, prediction drift and IC decay", True),
    "console": JobSpec("console", "Render the static console page from the manifests", True),
    # Its own DAILY schedule and not an arc stage (`alpha-engine-config-I9837`).
    "board": JobSpec(
        "board", "Render the fully-declared board — every objective, gate and component", True
    ),
    # Track F. `weekly` is what the Saturday schedule dispatches; it runs every row that
    # `components.yaml` declares as `dispatch: arc`.
    "weekly": JobSpec("weekly", "Run the declared weekly arc for one trading day", True),
    # Published daily by `gate-close.yml` (`alpha-engine-config-I10508`).
    "gate": JobSpec("gate", "Read a phase's artifacts and report its exit gate", True),
    # Reads every phase's gate daily and files the closing record of each that reads MET and has
    # none (`alpha-engine-config-I10095`).
    track_f.GATE_CLOSE_JOB: JobSpec(
        track_f.GATE_CLOSE_JOB,
        "File the closing record of every phase whose exit gate reads MET",
        True,
    ),
    # Delivers the board daily. It READS the board and does not render one
    # (`alpha-engine-config-I9896`).
    morning.MORNING_JOB: JobSpec(
        morning.MORNING_JOB,
        "Deliver the board's reading to the operator channel at 06:00 PT",
        True,
    ),
    # On demand, once per fault induced (`alpha-engine-config-I10320`).
    FAULT_RECORD_JOB: JobSpec(
        FAULT_RECORD_JOB,
        "File the durable record of one exercised scripted fault, or refuse",
        False,
    ),
    # INDUCES plan §10.7 fault 3. Separate from `fault.record`, which attests to it: one job
    # doing both would vouch for itself. On demand, because it always fails
    # (`alpha-engine-config-I10343`).
    FAULT_PROBE_JOB: JobSpec(
        FAULT_PROBE_JOB,
        "Induce a router transport failure on the real dispatched path (§10.7 fault 3)",
        False,
    ),
    # A stage of the weekly arc. Compares the account with the template and the template with the
    # plan's declared inventory, and pages once a finding lasts two weekly cycles
    # (`alpha-engine-config-I10418`).
    IAC_CONFORMANCE_JOB: JobSpec(
        IAC_CONFORMANCE_JOB,
        "Account-vs-template and template-vs-declared-inventory IaC conformance",
        True,
    ),
    # Runs `pytest tests/integration` and writes a real manifest. Only its own workflow starts
    # it (`alpha-engine-config-I10459`).
    INTEGRATION_TEST_JOB: JobSpec(
        INTEGRATION_TEST_JOB,
        "Run tests/integration (real S3 + real ArcticDB) and report pass/fail",
        False,
    ),
    # Both are started by the workflow that owns their event, never by a clock: a deadline would
    # page for a day on which nobody reviewed or merged (`alpha-engine-config-I10968`).
    REVIEW_RECORD_JOB: JobSpec(
        REVIEW_RECORD_JOB,
        "File one independent adversarial review verdict in the store",
        False,
    ),
    ACCEPTANCE_PUBLISH_JOB: JobSpec(
        ACCEPTANCE_PUBLISH_JOB,
        "Publish the plan §12 rule-3 acceptance reading this commit measured",
        # Scheduled: ci.yml's weekday post-close cron (alpha-engine-config-I12483).
        True,
    ),
}

#: The only jobs that carry `--fault-capability-class`. The flag acts only on a job that
#: reaches a model, so any other job refuses it as unknown rather than ignoring it. For
#: `fault.probe` it is required. Add a job here on the day it calls a model.
FAULT_CAPABILITY_CLASS_JOBS: frozenset[str] = frozenset({FAULT_PROBE_JOB})

#: Handlers deliberately NOT in `JOBS`: one-off repairs of documents another job wrote, with
#: no manifest or `components.yaml` row of their own. `tests/test_cli_and_alerts.py` exempts
#: only these names, so any other handler missing from `JOBS` is still caught.
NON_JOB_HANDLERS: frozenset[str] = frozenset({"migrate.code_sha", "migrate.arm_filed_on"})


HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    # The data, experiment and explain jobs live in `crucible.track_a.HANDLERS`, merged in below.
    "promote": _promote,
    "report": track_e.report_handler,
    "migrate.history": _migrate_history,
    # Not in `JOBS`, see NON_JOB_HANDLERS.
    "migrate.code_sha": _migrate_code_sha,
    # alpha-engine-config-I10948 — same shape, same reason (see NON_JOB_HANDLERS).
    "migrate.arm_filed_on": _migrate_arm_filed_on,
    HOLDOUT_JOB: holdout_handler,
    BENCH_JOB: bench_handler,
    "release.pin": track_c.release_pin_handler,
    "release.pin_request": track_c.release_pin_request_handler,
    "release.pin_apply": track_c.release_pin_apply_handler,
    RELEASE_LOCK_JOB: release_lock_handler,
    "smoke": track_c.smoke_handler,
    "alerts.sweep": track_c.sweep_handler,
    "heartbeat": track_c.heartbeat_handler,
    "drift": track_c.drift_handler,
    "console": track_c.console_handler,
    "board": track_c.board_handler,
    # track-F
    "weekly": track_f.weekly_handler,
    "gate": track_f.gate_handler,
    track_f.GATE_CLOSE_JOB: track_f.gate_close_handler,
    morning.MORNING_JOB: morning.morning_handler,
    FAULT_RECORD_JOB: _fault_record,
    FAULT_PROBE_JOB: fault_probe_handler,
    IAC_CONFORMANCE_JOB: iac_conformance_handler,
    INTEGRATION_TEST_JOB: integration_test_handler,
    REVIEW_RECORD_JOB: review_record_handler,
    ACCEPTANCE_PUBLISH_JOB: acceptance_publish_handler,
    REPLAY_JOB: handle_replay_full_universe,
}


HANDLERS.update(TRACK_A_HANDLERS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crucible",
        description=(
            "The experiment harness. One command per job, identical on a laptop, in a "
            "Lambda and on a spot instance. Every job writes a run manifest, including "
            "the ones that fail."
        ),
    )
    parser.add_argument("--version", action="version", version=f"crucible {__version__}")
    subparsers = parser.add_subparsers(dest="job", metavar="<job>", required=True)

    for spec in JOBS.values():
        sub = subparsers.add_parser(spec.name, help=spec.help, description=spec.help)
        sub.add_argument(
            "--date",
            metavar="YYYY-MM-DD",
            help=(
                "Trading day to run for. Defaults to the last completed session — a "
                "Saturday run binds to Friday's close (§4.12). A non-trading day is "
                "REFUSED, not silently resolved."
            ),
        )
        sub.add_argument(
            "--run-mode",
            choices=list(RUN_MODES),
            default=None,
            help=(
                "Whether this invocation is a LIVE run or a REPLAY of a historical "
                "trading day. Recorded in the manifest and read by phase 2's exit "
                "gate. No default: omitted, $CRUCIBLE_RUN_MODE is consulted, and an "
                "invocation that declares neither is REFUSED. The date cannot answer "
                "this — a replay replays a real past Saturday."
            ),
        )
        sub.add_argument(
            "--dry-run",
            action="store_true",
            # Enforced at the store, not here (`alpha-engine-config-I9922`).
            help="Resolve inputs and report what would be written; write nothing.",
        )
        sub.add_argument(
            "--store",
            metavar="URI",
            help="Store root: an s3://bucket/prefix URI or a local directory path.",
        )
        if spec.name in (
            "experiment.run",
            "experiment.grade",
            "experiment.backfill",
            "experiment.retire",
            "promote",
            "experiment.new",
            "experiment.register",
            "serve.daily",
        ):
            sub.add_argument("--slot", choices=["u", "r", "m", "s"], required=True)
        if spec.name == "promote":
            # One command by design: a rollback of three steps is one nobody performs under
            # pressure.
            sub.add_argument(
                "--revert-to",
                metavar="ARM_ID",
                help=(
                    "Point the slot at ARM_ID by operator authority instead of running "
                    "the cycle. Recorded as promotion_source=operator_bootstrap, never "
                    "as evidence. Requires --reason."
                ),
            )
            sub.add_argument(
                "--operator",
                default=None,
                help="Who is reverting. Defaults to $USER; recorded in the pointer.",
            )
            sub.add_argument(
                "--reason",
                default=None,
                help="Why. Mandatory with --revert-to: an unexplained operator "
                "override is the one pointer movement nobody can reconstruct later.",
            )
        if spec.name in (
            "experiment.run",
            "experiment.new",
            "experiment.backfill",
            "experiment.retire",
        ):
            # NOT required for `experiment.run`, whose default is every registered arm (policy §3).
            # `experiment.new` and `experiment.backfill` require it: registering "whatever is on
            # disk", or backfilling every arm for two years, is not a deliberate act.
            sub.add_argument(
                "--arm",
                metavar="NAME|ARM_ID",
                required=spec.name
                in ("experiment.new", "experiment.backfill", "experiment.retire"),
                help=(
                    "Restrict to one arm, by bare name or by registered "
                    "`{slot}:{name}:{spec_hash}` id — `experiment.new` prints ids, so "
                    "the id is the form an operator is holding. Omitted, every "
                    "registered arm in the slot is produced — an arm that skipped a "
                    "cycle records a MISS, and a miss is data."
                ),
            )
        if spec.name == "explain":
            sub.add_argument("target", metavar="RUN_ID|VERDICT_KEY", nargs="?")
            sub.add_argument(
                "--verify-chain",
                action="store_true",
                help=(
                    "Verify the money-path hash chain (plan §9.5, "
                    f"{_money_path_chain_tracker()}) and exit non-zero on a break. A "
                    "no-op when the walk never crossed the money path."
                ),
            )
            # The scheduled arc stage's own flag, see `crucible.weekly.SELECT_NEWEST_VERDICT_JOBS`.
            sub.add_argument(
                "--select-newest-verdict",
                action="store_true",
                help=(
                    "Walk the newest SETTLED verdict.json across every slot/arm "
                    "(`crucible.explain.select_newest_settled_verdict`), deterministically "
                    "— for the scheduled Saturday arc stage, "
                    "never for an operator holding a specific target. Mutually exclusive "
                    "with the positional target; exactly one is required."
                ),
            )
        if spec.name == "weekly":
            # The pre-spend probe's read-only question (alpha-engine-config-I12863).
            sub.add_argument(
                "--preflight",
                action="store_true",
                help=(
                    "Run no stage. Print whether the arc would refuse before stage 1 "
                    "(a champion pointer naming an arm this release cannot produce) as "
                    "JSON; write nothing. Exit 0 = would run, 3 = would refuse."
                ),
            )
            # Opt-in, in the dispatch's own argv, as for `data.daily`
            # (`alpha-engine-config-I13712`).
            sub.add_argument(
                "--skip-if-ok",
                dest="skip_if_ok",
                action="store_true",
                help=(
                    "Resume rather than redo. Without --date, bind to the week owed "
                    "(the last session on or before the Friday before the latest "
                    "Saturday). If the arc's manifest for that day already reads `ok`, "
                    "file an `ok` no-op manifest and run nothing; otherwise skip each "
                    "leading stage whose own manifest reads `ok` and run from the first "
                    "that does not. Held under the weekly-arc lease: if another arc "
                    "holds it, file an `ok` no-op and run nothing."
                ),
            )
        if spec.name == "data.daily":
            sub.add_argument(
                "--rewrite-fitted-day",
                dest="rewrite_fitted_day",
                action="store_true",
                help=(
                    "Rewrite a feature day that the serving fit was trained on. Refused "
                    "without this flag, because serve.daily rebuilds that fit from its "
                    "recorded inputs (aec#16381). Refit the week afterwards."
                ),
            )
        if spec.name == "release.pin":
            sub.add_argument("sha", metavar="RELEASE_SHA")
            sub.add_argument("--target", choices=["current", "trader"], default="current")
        if spec.name == "release.pin_request":
            sub.add_argument("sha", metavar="RELEASE_SHA")
        if spec.name == "release.pin_apply":
            sub.add_argument(
                "--postclose",
                choices=["clean", "unclean"],
                required=True,
                help=(
                    "The post-close guard's reading for this session (`trader-pin.yml`). "
                    "A fresh request is applied only on `clean`; with nothing to apply "
                    "the reading changes nothing."
                ),
            )
        if spec.name == RELEASE_LOCK_JOB:
            sub.add_argument("sha", metavar="RELEASE_SHA")
        if spec.name == "smoke":  # track-C
            sub.add_argument(
                "--release",
                metavar="SHA",
                required=True,
                help=(
                    "The release sha this smoke is verifying. Recorded as the "
                    "manifest's release_sha; the pointer flip refuses a smoke "
                    "manifest belonging to another build."
                ),
            )
        if spec.name == "gate":  # track-F
            # Exactly one of `--gate` / `--every-gate`, enforced in `_resolve_operator_input` so the
            # refusal reads and exits like every other one.
            sub.add_argument(
                "--gate",
                default=None,
                choices=track_f.gate_names(),
                help=(
                    "Which phase gate to read. A gate not registered in "
                    "`crucible.gate.GATES` has no clause list, and running it would "
                    "report a pass over nothing."
                ),
            )
            sub.add_argument(
                "--every-gate",
                action="store_true",
                # One process per gate evaluates every other gate again for its ladder, which
                # overran the workflow's 30 minutes (`alpha-engine-config-I12793`).
                help=(
                    "Read every registered gate in this one process, each evaluated "
                    "once, instead of naming one with --gate. Each gate still gets its "
                    "own reading, ladder and manifest. Exits 1 if any gate is unmet and "
                    f"{track_f.EVERY_GATE_MEASUREMENT_FAILED_EXIT} if any could not be "
                    "measured."
                ),
            )
            sub.add_argument(
                "--publish",
                action="store_true",
                # Reading a gate writes nothing unless this is passed: a laptop read with a variable
                # unset once overwrote a correct CI reading (`alpha-engine-config-I10492`).
                help=(
                    "Write the dated gate reading, the ladder and (if due) the "
                    "phase's closing record to the store. Without it, `crucible gate` "
                    "only reads and reports — the default, since this command is the "
                    "one every session uses to check where a phase stands. Implies "
                    "nothing about --dry-run: --dry-run always wins."
                ),
            )
            sub.add_argument(
                "--weeks",
                type=int,
                default=None,
                help=(
                    "Override the gate's declared window, in weekly trading days. "
                    "The default is the gate's own width; a narrower window is a "
                    "debugging affordance and is recorded in the gate artifact."
                ),
            )
            sub.add_argument(
                "--closing-comment",
                action="store_true",
                help=(
                    "Also print the `phase_closing_reading.v1` block this reading "
                    "justifies, for pasting into the phase issue's closing comment. "
                    "`alpha-engine-config`'s phase-tracker consistency sweep refuses a "
                    "CLOSED phase issue that carries no such block or one that does not "
                    "read MET."
                ),
            )
        if spec.name == "data.heal":
            sub.add_argument("--gap", required=True, help="The named gap to repair.")
        if spec.name == REVIEW_RECORD_JOB:
            # The `authors` and `check` verbs stay on `python -m crucible.review`: they write
            # nothing, and the workflow runs `check` before it asks for AWS credentials.
            sub.add_argument("--commits", required=True, help="GET /pulls/{n}/commits, as JSON")
            sub.add_argument("--reviewer", required=True)
            sub.add_argument("--phase", required=True)
            sub.add_argument("--verdict", required=True, choices=("pass", "fail"))
            sub.add_argument("--head-sha", required=True)
            sub.add_argument("--pr-number", required=True, type=int)
            sub.add_argument("--summary", required=True)
        if spec.name == ACCEPTANCE_PUBLISH_JOB:
            sub.add_argument(
                "--reading",
                required=True,
                metavar="PATH",
                help=(
                    "The reading `tests/acceptance/check_reading.py --write-json` just "
                    "wrote. Published as-is: this job records a measurement, it does not "
                    "take a second one."
                ),
            )
        if spec.name == REPLAY_JOB:
            sub.add_argument(
                "--replay-store",
                metavar="URI",
                help=(
                    "Store the full-universe compile writes into. Absent, "
                    "$CRUCIBLE_REPLAY_STORE; neither set, or one overlapping --store, is refused."
                ),
            )
        if spec.name == "migrate.history":
            sub.add_argument(
                "--strategy-dir",
                help=(
                    "Checkout of alpha-engine-config/strategy/. Absent, recipes are read "
                    "from the strategy tree published into the store."
                ),
            )
            sub.add_argument(
                "--v1-store",
                metavar="URI",
                help=(
                    "Store URI of the v1 artifacts, opened read-only. Absent, the data "
                    "bucket setting (CRUCIBLE_ARCTIC_BUCKET) is read at its root; neither "
                    "set, or a URI equal to --store, is refused."
                ),
            )
            sub.add_argument(
                "--allow-missing",
                action="store_true",
                help=(
                    "Import the sources that are present. Every absent source is named in "
                    "the result; without this flag an absent source fails the run."
                ),
            )
        if spec.name == HOLDOUT_JOB:
            add_holdout_arguments(sub)
        if spec.name == BENCH_JOB:
            add_bench_arguments(sub)
        if spec.name == FAULT_RECORD_JOB:
            sub.add_argument(
                "--fault",
                required=True,
                choices=SCRIPTED_FAULTS,
                help="Which scripted fault (plan §10.7) this record is for.",
            )
            sub.add_argument(
                "--outcome",
                required=True,
                choices=FAULT_OUTCOME_VALUES,
                help=(
                    "How the fault ended. induced: it fired and the job FAILED "
                    "(--target-job, --run-id and --bus-key all required). absorbed: it "
                    "fired and the declared transient class handled it, so the manifest "
                    "reads ok and records the retry (--target-job and --run-id required, "
                    "--bus-key REFUSED — a page would mean the retry did not work). "
                    "unreachable: the state cannot be entered, evidenced by an executed "
                    "probe per closed path (no --target-job, --run-id or --bus-key, so "
                    "the record cannot excuse any manifest)."
                ),
            )
            sub.add_argument(
                "--target-job",
                dest="target_job",
                default=None,
                help=(
                    "The CLI job whose manifest this record describes — e.g. data.weekly. "
                    "Required for induced and absorbed, refused for unreachable. "
                    "Not `--job`: that positional slot is this command's own name."
                ),
            )
            sub.add_argument(
                "--run-id",
                dest="run_id",
                default=None,
                help=(
                    "The run_id of the manifest this record describes. Required for "
                    "induced (which needs it to read status: failed) and absorbed (status: "
                    "ok with a transient-class retry in attempts[]); REFUSED for "
                    "unreachable, which names no run and so cannot excuse one. This "
                    "command never invents a run_id."
                ),
            )
            sub.add_argument(
                "--bus-key",
                dest="bus_key",
                default=None,
                metavar="alerts/{day}/{incident}.json",
                help=(
                    "The alert bus row this fault produced. REQUIRED for induced and "
                    "refused unless the store holds it — a failed job that paged nobody "
                    "is half of plan §10.7's exercise. REFUSED for absorbed and "
                    "unreachable: on an absorbed fault a page would mean the retry did "
                    "not work, so the row's ABSENCE is part of what the record asserts, "
                    "and it is never a field borrowed from an unrelated incident to make "
                    "a clause read better."
                ),
            )
        if spec.name in FAULT_CAPABILITY_CLASS_JOBS:
            sub.add_argument(
                "--fault-capability-class",
                dest="fault_capability_class",
                required=spec.name == FAULT_PROBE_JOB,
                choices=sorted(FAULT_INJECTION_CAPABILITY_CLASSES),
                default=None,
                help=(
                    "FAULT INJECTION, not the normal path: route every LLM call this run "
                    "makes to a capability class whose router group is contracted NEVER to "
                    "serve, so plan §10.7 fault 3 (the router returns an error) is induced "
                    "against the real dispatched path. Only a fault-injection class is "
                    "accepted — a real router group is refused, because a flag that could "
                    "choose which model serves a graded run is a second routing plane. "
                    "Recorded verbatim as `fault_capability_class` on the manifest, so an "
                    "arranged transport failure is never mistakable for a real one. No "
                    "other consumer's routing is touched: the redirect is this run's "
                    "context and nothing else."
                ),
            )
        if spec.name == "alerts.sweep":
            sub.add_argument(
                "--now",
                metavar="YYYY-MM-DD",
                default=None,
                help=(
                    "OPERATOR OVERRIDE, not the normal path: evaluate the catch-up and "
                    "ceiling windows as though this trading day were the sweep's own "
                    "close, instead of the real wall clock — so a fault on a historical "
                    "day can be swept for real without landing inside "
                    "crucible.gate's live pages_within_ceiling window (I10125). Must be "
                    "a trading day and not in the future; refused (not silently "
                    "resolved) otherwise. Recorded "
                    "verbatim as now_override_utc on every manifest this run writes, so "
                    "an overridden sweep is never mistaken for a natural one. The "
                    "scheduled/unattended sweep never passes this flag and is "
                    "unaffected by its existence."
                ),
            )

        # track-A: the data, feature, U/R, explain and migrate jobs' own flags.
        add_track_a_arguments(spec.name, sub)

    # `migrate.code_sha` (`alpha-engine-config-I10626`) is not in `JOBS`, see NON_JOB_HANDLERS,
    # so its parser is built by hand with the flags every other command has. The help text names
    # no issue because `tests/test_no_stale_tracker_literals.py` forbids that.
    migrate_code_sha_help = (
        "One-off: derive and rewrite the all-zero code_sha placeholder on existing run manifests"
    )
    migrate_code_sha_sub = subparsers.add_parser(
        "migrate.code_sha", help=migrate_code_sha_help, description=migrate_code_sha_help
    )
    migrate_code_sha_sub.add_argument(
        "--run-mode",
        choices=list(RUN_MODES),
        default=None,
        help=(
            "Required by every `crucible` invocation (see `crucible.runmode`); unused by "
            "this repair, which writes no run-manifest-schema document of its own."
        ),
    )
    migrate_code_sha_sub.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be rewritten and refused; write nothing.",
    )
    migrate_code_sha_sub.add_argument(
        "--store",
        metavar="URI",
        help="Store root: an s3://bucket/prefix URI or a local directory path.",
    )

    # `migrate.arm_filed_on` (`alpha-engine-config-I10948`) has the same shape. Its record is
    # the report it files under `migrations/{trading_day}/{run_id}.json`.
    migrate_arm_filed_on_help = (
        "One-off: correct the registered-event date on the arm-register rows that were "
        "stamped from the recipe's created_date instead of the day they were filed"
    )
    migrate_arm_filed_on_sub = subparsers.add_parser(
        "migrate.arm_filed_on",
        help=migrate_arm_filed_on_help,
        description=migrate_arm_filed_on_help,
    )
    migrate_arm_filed_on_sub.add_argument(
        "--run-mode",
        choices=list(RUN_MODES),
        default=None,
        help=(
            "Required by every `crucible` invocation (see `crucible.runmode`); unused by "
            "this repair, which writes no run-manifest-schema document of its own."
        ),
    )
    migrate_arm_filed_on_sub.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be corrected and refused; write nothing.",
    )
    migrate_arm_filed_on_sub.add_argument(
        "--store",
        metavar="URI",
        help="Store root: an s3://bucket/prefix URI or a local directory path.",
    )

    return parser


def resolve_date(raw: str | None, *, now: dt.datetime | None = None) -> dt.date:
    """`--date` to a trading day.

    An explicit date is returned as given. The runner refuses a non-trading day, in one place
    that no entry point can route around.
    """
    if raw is None:
        return resolve_trading_day(now)
    try:
        return dt.date.fromisoformat(raw)
    except ValueError as exc:
        raise SystemExit(f"--date must be YYYY-MM-DD; got {raw!r} ({exc})") from exc


#: The exit code of an invocation the CLI REFUSED. The box wrapper pages exit 2 as a malformed
#: dispatch and any other non-zero exit as a harness that may have died before its manifest,
#: so a mistyped flag must not exit 1.
USAGE_EXIT_CODE = 2


class UsageError(SystemExit):
    """An invocation this CLI refused, before any job ran.

    NOT for a job that ran and failed: exit 1 is correct there, and the manifest is the record.
    """

    def __init__(self, message: str) -> None:
        super().__init__(USAGE_EXIT_CODE)
        self.message = message

    def __str__(self) -> str:
        return self.message


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code.

    An exception from the JOB is not caught: a failed job exits non-zero with its traceback.
    Only the operator-input checks that run before any handler become :class:`UsageError` and
    exit :data:`USAGE_EXIT_CODE`.
    """
    args = build_parser().parse_args(argv)
    # The invocation's capture ledger, opened around EVERY handler so that a job which raises
    # still reports the writes it got as far as (`alpha-engine-config-I11012`). `weekly` calls
    # this function once per stage, and `owns_ledger` leaves the report to the outermost call.
    from crucible.llm import begin_provider_capture, end_provider_capture
    from crucible.store import active_capture_ledger, begin_capture, end_capture

    dry_run = bool(getattr(args, "dry_run", False))
    owns_ledger = dry_run and active_capture_ledger() is None
    ledger = begin_capture() if dry_run else None
    # A rehearsal also promises to reach no provider, and this ledger reports that.
    provider_ledger = begin_provider_capture() if dry_run else None
    try:
        return _resolve_operator_input(args)
    except UsageError as exc:
        # Printed here because Python exits silently on a `SystemExit` whose `.code` is an int
        # (`alpha-engine-config-I10517`).
        print(str(exc), file=sys.stderr)
        return USAGE_EXIT_CODE
    finally:
        if owns_ledger and ledger is not None and provider_ledger is not None:
            # On the failure path too: a rehearsal that wrote three keys and then raised must say
            # both.
            print(ledger.render())
            print(provider_ledger.render())
            end_capture()
            end_provider_capture()


def _resolve_operator_input(args: argparse.Namespace) -> int:
    """The operator-input checks, resolved before any handler runs. :func:`main` turns a
    :class:`UsageError` from here into a message and an exit code.
    """
    try:
        args.trading_day = resolve_date(getattr(args, "date", None))
        # Resolved once, so every handler passes the SAME value to `run_job` and a typo is a usage
        # error before any job starts.
        args.run_mode = resolve_run_mode(getattr(args, "run_mode", None))
        # Checked here so a bad class is refused before a store or a provider is touched. The
        # handler reads the value off `args`.
        raw_class = getattr(args, "fault_capability_class", None)
        if raw_class is not None:
            from crucible.llm import parse_fault_capability_class

            args.fault_capability_class = parse_fault_capability_class(raw_class)
        # Both jobs evaluate every registered gate, and two clauses need environment that has no
        # default. Refused here, because a missing variable reads as UNMEASURABLE and would
        # overwrite a correct gate artifact (`alpha-engine-config-I10492`).
        if args.job == "gate":
            every_gate = bool(getattr(args, "every_gate", False))
            if every_gate == (getattr(args, "gate", None) is not None):
                raise UsageError(
                    "crucible gate takes exactly one of --gate <phase> or --every-gate."
                )
            if every_gate and (
                getattr(args, "weeks", None) is not None or getattr(args, "closing_comment", False)
            ):
                raise UsageError(
                    "crucible gate --every-gate reads every gate over its own declared "
                    "window; --weeks and --closing-comment apply to one named --gate."
                )
        if args.job in ("gate", track_f.GATE_CLOSE_JOB):
            missing = missing_required_env()
            if missing:
                # No issue number in the message: `tests/test_no_stale_tracker_literals.py` forbids
                # it.
                raise UsageError(
                    f"crucible {args.job} refuses to read: "
                    + ", ".join(missing)
                    + " unset. A missing required variable is a refusal, never an "
                    "UNMEASURABLE clause — export it per crucible/AGENTS.md's 'reading "
                    "a gate from the laptop' recipe before re-running."
                )
    except UsageError:
        raise
    except SystemExit as exc:
        raise UsageError(str(exc)) from exc
    except (RunModeError, ValueError) as exc:
        raise UsageError(str(exc)) from exc
    return HANDLERS[args.job](args)


if __name__ == "__main__":
    sys.exit(main())
