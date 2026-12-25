"""Track F's handlers: `crucible weekly`, `crucible gate` and `crucible gate.close`.

`weekly` RUNS the declared arc. `gate` READS what the arc produced and reports, clause by
clause, whether a phase may exit. Neither does the other's work: a gate that ran what it
grades could not tell a run made for the gate from a run made in production.

`gate.close` FILES the record of a phase's exit, `gates/{phase}/closing.json`, once, daily
and under its own identity (`alpha-engine-config-I10095`). The board detects a missing
record and cannot write one, because a surface that could satisfy the clauses it grades is
not a measurement. The gate-close identity in turn may write no gate reading.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from krepis.metrics import derive_status

from crucible import gate as gate_module
from crucible.components import NYSE_TZ
from crucible.daily_chain import DailyChainLockTimeout, already_ok, daily_chain_lock
from crucible.documents import (
    UnreadableDocumentError,
    load_document_bytes,
    load_store_document,
    load_store_jsonl,
    read_store_document,
)
from crucible.gate import (
    CLOSING_READING_SCHEMA_VERSION,
    GATES,
    LADDER_KEY,
    LADDER_SCHEMA_VERSION,
    PHASES,
    GateResult,
    Phase,
    build_ladder,
    closing_reading,
    evaluate,
    gate_key,
    gate_state_for,
    ladder_payload,
    phase_for_gate,
    render_closing_comment,
)
from crucible.keys import (
    WEEKLY_ARC_LOCK_KEY,
    calendar_day_discriminator,
    closing_record_key,
    manifest_key,
    weekly_summary_key,
)
from crucible.runmode import RUN_MODE_LIVE
from crucible.runner import RunContext, run_job
from crucible.store import ETAG_ABSENT, Store, open_store, read_only, resolve_store_uri
from crucible.weekly import (
    ARC_JOB,
    PREFLIGHT_REFUSED_EXIT_CODE,
    ArcStageFailed,
    Stage,
    arc_stages,
    arc_trading_day,
    preflight,
    resumable_stages,
    run_arc,
)
from crucible.weekly_notice import send_notice
from crucible.weekly_summary import ARC_FAILED, ARC_SUCCEEDED, WEEKLY_SUMMARY_SCHEMA, build_summary
from crucible.weekly_summary import encode as encode_summary

__all__ = [
    "CLOSE_OUTCOMES",
    "EVERY_GATE_MEASUREMENT_FAILED_EXIT",
    "GATE_CLOSE_JOB",
    "closing_record_line",
    "file_closing_record",
    "gate_close_handler",
    "gate_handler",
    "reading_commit",
    "weekly_handler",
]


def reading_commit() -> str:
    """The commit of the crucible tree taking a gate reading.

    ``$GITHUB_SHA``, then ``$CRUCIBLE_COMMIT`` (a box running an installed wheel), then
    ``git rev-parse HEAD`` where the package is imported from.

    RAISES when none answers. A later reader must be able to run the same clause definitions
    again, and a block that says ``"unknown"`` looks complete and cannot be checked.
    """
    for name in ("GITHUB_SHA", "CRUCIBLE_COMMIT"):
        value = (os.environ.get(name) or "").strip().lower()
        if value:
            return value
    root = Path(__file__).resolve().parent.parent
    # Fixed argv, no shell, no caller-supplied component.
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    value = completed.stdout.strip().lower()
    if completed.returncode == 0 and value:
        return value
    raise RuntimeError(
        "cannot determine the commit this reading was taken at: $GITHUB_SHA and "
        f"$CRUCIBLE_COMMIT are unset and `git -C {root} rev-parse HEAD` failed "
        f"({completed.stderr.strip() or 'no output'}). Set CRUCIBLE_COMMIT to the sha "
        "this build came from. A closing reading with no commit cannot be re-run "
        "against the clause definitions that produced it."
    )


def file_closing_record(
    ctx: RunContext,
    store: Store,
    reading: Any,
    *,
    store_uri: str,
) -> str | None:
    """File the ONE durable record of a phase's exit, or ``None`` if not due
    (`alpha-engine-config-I9967`).

    Three conditions, all facts:

    1. the gate reads `MET` (`gate_state_for`, as the ladder and the closing block use);
    2. the run is LIVE: a replay may read MET and does not exit a phase;
    3. nothing is filed yet: compare-and-swap against :data:`~crucible.store.ETAG_ABSENT`, so
       the first write wins. A phase exits once.

    A record that is present and unreadable raises and is never overwritten, because it is the
    only evidence of what was filed. Nothing is posted to the tracker: a tracker that is gone
    must not stop a phase from exiting.
    """
    if gate_state_for(reading) != "MET":
        return None
    if ctx.run_mode != RUN_MODE_LIVE:
        return None
    phase = phase_for_gate(reading.gate)
    key = closing_record_key(phase.id)
    filed = read_store_document(store, key)
    if filed.problem is not None:
        raise UnreadableDocumentError(
            f"{filed.problem}. A closing record that is present and unreadable is not an "
            "absent one, and this run will not overwrite it with a fresh reading — that "
            "would destroy the only evidence of what was filed when the phase exited."
        )
    if not filed.absent:
        return key
    document = closing_reading(reading, store_uri=store_uri, commit=reading_commit())
    ctx.record_output_cas(
        key,
        ETAG_ABSENT,
        json.dumps(document, indent=2, sort_keys=True).encode("utf-8"),
        schema_version=CLOSING_READING_SCHEMA_VERSION,
    )
    return key


def closing_record_line(store: Store, reading: Any) -> str:
    """The one line a `crucible gate` reader gets about the closing record.

    Always a line: printing only in the good case would teach readers that silence is normal.
    """
    phase = phase_for_gate(reading.gate)
    key = closing_record_key(phase.id)
    filed = read_store_document(store, key)
    if filed.document is not None:
        return (
            f"closing record filed at {key} — {phase.tracker} exited on trading day "
            f"{filed.document.get('trading_day')}, {filed.document.get('gate_state')} at "
            f"commit {filed.document.get('commit')}"
        )
    if filed.problem is not None:
        return f"closing record at {key} could not be read: {filed.problem}"
    if gate_state_for(reading) == "MET":
        # Names `gate.close`, the record's one writer. This command cannot file it.
        return (
            f"no closing record at {key}, and this gate reads MET. `crucible "
            f"{GATE_CLOSE_JOB} --run-mode {RUN_MODE_LIVE}` files it; gate-close.yml runs it daily."
        )
    return f"no closing record at {key} — {phase.tracker} has not exited"


def weekly_handler(args: argparse.Namespace) -> int:
    """`crucible weekly [--date YYYY-MM-DD]`: run the arc for one trading day.

    The arc's manifest records each stage's manifest as an INPUT, so `crucible explain` walks
    from the arc to the stage that failed, and `rows_out` is the number of stages completed.

    A stage failure propagates: the arc's `failed` manifest names the stage and the process
    exits non-zero. Before that the body files `weekly/{day}/summary.json`, marked `failed`,
    with the stages not run (`alpha-engine-config-I13055`).

    `--preflight` only asks whether the arc would refuse before stage 1. It prints the verdict
    as JSON, writes no manifest, and exits 0 or
    :data:`~crucible.weekly.PREFLIGHT_REFUSED_EXIT_CODE` (`alpha-engine-config-I12863`).
    """
    store_uri = getattr(args, "store", None)
    if getattr(args, "preflight", False):
        verdict = preflight(args.trading_day, store=store_uri)
        print(json.dumps(verdict, sort_keys=True))
        return 0 if verdict["verdict"] == "producible" else PREFLIGHT_REFUSED_EXIT_CODE
    dry_run = bool(getattr(args, "dry_run", False))
    store = open_store(store_uri, dry_run=dry_run)
    if not getattr(args, "skip_if_ok", False):
        return _run_weekly_arc(args, store, store_uri, dry_run=dry_run, resume=False)

    # The arc has several starters (Saturday, the weekday retries, a re-dispatch), so all but the
    # first must find the week done, and a rerun must RESUME. Without `--date` a retry binds to
    # the week it is retrying, never to last night's session (`alpha-engine-config-I13712`).
    if getattr(args, "date", None) is None:
        args.trading_day = arc_trading_day()
    day = args.trading_day.isoformat()
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(
                daily_chain_lock(
                    store,
                    job=ARC_JOB,
                    trading_day=day,
                    key=WEEKLY_ARC_LOCK_KEY,
                    wait=dt.timedelta(0),
                )
            )
        except DailyChainLockTimeout as exc:
            return _weekly_noop(args, store, dry_run=dry_run, suffix="arc-running", detail=str(exc))
        # Decided INSIDE the lease, so the answer cannot change before it is acted on. Only the
        # canonical key counts: a no-op's manifest proves nothing ran.
        if already_ok(store, ARC_JOB, day):
            return _weekly_noop(
                args,
                store,
                dry_run=dry_run,
                suffix="already-ok",
                detail=(
                    f"{manifest_key(ARC_JOB, day)} already reads `ok`; --skip-if-ok leaves it "
                    "as it is. This firing had nothing to do, which is a complete result."
                ),
            )
        return _run_weekly_arc(args, store, store_uri, dry_run=dry_run, resume=True)


def _weekly_noop(
    args: argparse.Namespace, store: Store, *, dry_run: bool, suffix: str, detail: str
) -> int:
    """`weekly --skip-if-ok` found nothing to do: file one `ok` no-op manifest.

    Filed under a discriminator led by the calendar day, so it cannot overwrite the arc's own
    manifest and still clears its own dispatch. ``suffix`` says why: the week is `already-ok`,
    or another starter holds the lease (`arc-running`) and will file the verdict.
    """

    def _noop(ctx: RunContext) -> None:
        ctx.record_metric(
            {
                "name": f"weekly.{suffix.replace('-', '_')}_noop",
                "module": "crucible.track_f",
                "metric_type": "gauge",
                "value": 1.0,
                "unit": "count",
                "n_floor": 0,
                "status": "OK",
                "status_reason": detail,
                "source_path": manifest_key(ARC_JOB, ctx.trading_day.isoformat()),
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    ctx = run_job(
        "weekly",
        _noop,
        store=store,
        trading_day=args.trading_day,
        transient_retry=False,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
        discriminator=calendar_day_discriminator(_exchange_today(), suffix=suffix),
    )
    print(json.dumps({"run_id": ctx.run_id, "outputs": [], "detail": detail}, indent=2))
    return 0


def _exchange_today() -> dt.date:
    """The NYSE calendar date now: the no-op's discriminator names the day it ran."""
    return dt.datetime.now(dt.UTC).astimezone(NYSE_TZ).date()


def _run_weekly_arc(
    args: argparse.Namespace,
    store: Store,
    store_uri: str | None,
    *,
    dry_run: bool,
    resume: bool,
) -> int:
    """Run the arc under `run_job`. With ``resume``, leading stages whose own manifests already
    read `ok` for the day are not run again (:func:`crucible.weekly.resumable_stages`), and the
    arc manifest records which were resumed.
    """
    resolved: list[dt.date] = []

    def body(ctx: RunContext) -> None:
        resolved.append(ctx.trading_day)
        planned = arc_stages(ctx.trading_day)
        resumed = (
            resumable_stages(ctx.trading_day, planned, store=store, run_mode=ctx.run_mode)
            if resume
            else []
        )
        # Each stage is a fresh `crucible.cli.main` call with no shared `args`, so `dry_run` and the
        # arc's resolved `run_mode` are passed on. A stage that resolved its own mode could disagree
        # with the arc about the same week.
        try:
            ran = run_arc(
                ctx.trading_day,
                store=store_uri,
                dry_run=dry_run,
                run_mode=ctx.run_mode,
                resumed=resumed,
            )
        except Exception as exc:
            # A failed arc files its summary too, then re-raises unchanged
            # (`alpha-engine-config-I13055`).
            _record_failed_weekly_summary(ctx, store, planned, exc)
            raise
        stage_docs: list[tuple[str, dict[str, object]]] = []
        for stage in ran:
            key = manifest_key(stage.job, ctx.trading_day.isoformat(), discriminator=stage.slot)
            payload = store.get_bytes(key)
            ctx.record_input(key, payload)
            stage_docs.append((key, load_document_bytes(key, payload)))
        _record_weekly_summary(ctx, store, stage_docs, arc_status=ARC_SUCCEEDED)
        ctx.record_rows(rows_in=len(planned), rows_out=len(ran))
        ctx.record_metric(
            {
                "name": "arc_stages_completed",
                "module": "crucible.weekly",
                "metric_type": "gauge",
                "value": float(len(ran)),
                "unit": "count",
                "n_floor": 1,
                "status": "OK" if len(ran) == len(planned) else "FAIL",
                "status_reason": f"{len(ran)} of {len(planned)} declared arc stages completed",
                "source_path": manifest_key("weekly", ctx.trading_day.isoformat()),
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        if resume:
            ctx.record_metric(_resume_metric(ctx, resumed, ran))

    # `transient_retry=False`: every stage has its own one-retry ladder (§11 risk 2), and an
    # arc-level retry would run every stage again because the last one met a 5xx.
    try:
        run_job(
            "weekly",
            body,
            store=store,
            trading_day=args.trading_day,
            transient_retry=False,
            dry_run=dry_run,
            run_mode=getattr(args, "run_mode", None),
        )
    finally:
        if resolved and not dry_run:
            _send_weekly_notice(store, resolved[-1])
    return 0


def _resume_metric(
    ctx: RunContext, resumed: Sequence[Stage], completed: Sequence[Stage]
) -> dict[str, object]:
    """Which stages a `--skip-if-ok` arc RESUMED (found `ok`, did not run) and
    which it ran (`alpha-engine-config-I13712`), in the arc's own manifest."""
    ran_here = [stage.label for stage in completed[len(resumed) :]]
    return {
        "name": "arc_stages_resumed",
        "module": "crucible.weekly",
        "metric_type": "gauge",
        "value": float(len(resumed)),
        "unit": "count",
        "n_floor": 0,
        "status": "OK",
        "status_reason": (
            f"resumed (already ok, not rerun): {[stage.label for stage in resumed] or 'none'}; "
            f"ran: {ran_here or 'none'}"
        ),
        "source_path": manifest_key("weekly", ctx.trading_day.isoformat()),
        "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _record_failed_weekly_summary(
    ctx: RunContext, store: Store, planned: list[Stage], exc: Exception
) -> None:
    """File the summary of an arc that failed part-way (`alpha-engine-config-I13055`).

    The completed stages come from :class:`ArcStageFailed`, never from the store, where an
    earlier run's `ok` manifest would read as a stage that ran. The failed stage is `failed`
    and every stage after it `not-run`. Any other exception means no stage ran.

    A failure to file is printed and swallowed HERE, deliberately: raising would replace the
    stage error that the arc's manifest must name.
    """
    day = ctx.trading_day.isoformat()
    try:
        completed = list(exc.completed) if isinstance(exc, ArcStageFailed) else []
        failed = exc.stage if isinstance(exc, ArcStageFailed) else None
        stage_docs: list[tuple[str, dict[str, object]]] = []
        for stage in completed:
            key = manifest_key(stage.job, day, discriminator=stage.slot)
            stage_docs.append((key, load_document_bytes(key, store.get_bytes(key))))
        failed_stage: tuple[str, dict[str, object] | None] | None = None
        if failed is not None:
            key = manifest_key(failed.job, day, discriminator=failed.slot)
            doc = load_document_bytes(key, store.get_bytes(key)) if store.exists(key) else None
            failed_stage = (key, doc)
        reached = {stage.label for stage in completed}
        if failed is not None:
            reached.add(failed.label)
        _record_weekly_summary(
            ctx,
            store,
            stage_docs,
            arc_status=ARC_FAILED,
            arc_reason=f"{type(exc).__name__}: {exc}",
            failed_stage=failed_stage,
            not_run=[
                manifest_key(stage.job, day, discriminator=stage.slot)
                for stage in planned
                if stage.label not in reached
            ],
        )
    except Exception as summary_exc:  # noqa: BLE001 - see docstring
        print(
            f"weekly summary NOT filed for failed arc {day}: "
            f"{type(summary_exc).__name__}: {summary_exc}",
            file=sys.stderr,
        )


def _record_weekly_summary(
    ctx: RunContext,
    store: Store,
    stage_docs: list[tuple[str, dict[str, object]]],
    *,
    arc_status: str,
    arc_reason: str | None = None,
    failed_stage: tuple[str, dict[str, object] | None] | None = None,
    not_run: list[str] | None = None,
) -> None:
    """File `weekly/{day}/summary.json` and the estimated compute cost metric."""
    day = ctx.trading_day.isoformat()
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = build_summary(
        trading_day=day,
        run_id=ctx.run_id,
        arc_started=started,
        arc_finished=now,
        stages=stage_docs,
        read=lambda key: load_store_document(store, key) if store.exists(key) else None,
        read_events=lambda key: list(load_store_jsonl(store, key)),
        generated_utc=now,
        arc_status=arc_status,
        arc_reason=arc_reason,
        failed_stage=failed_stage,
        not_run=not_run or [],
    )
    key = weekly_summary_key(day)
    ctx.record_output(key, encode_summary(summary), WEEKLY_SUMMARY_SCHEMA)
    compute = cast("dict[str, object]", summary["compute"])
    cost = compute.get("cost_usd")
    ctx.record_metric(
        {
            "name": "compute_cost_usd_estimated",
            "module": "crucible.weekly_summary",
            "metric_type": "gauge",
            "value": cost,
            "unit": "usd" if cost is not None else None,
            "n_floor": 1,
            "status": "OK" if cost is not None else "N/A-MISSING-INPUT",
            "status_reason": (
                f"estimated: {compute.get('instance_hours')} h of "
                f"{compute.get('instance_type')} at {compute.get('price_usd_per_hour')} USD/h "
                f"({compute.get('price_source')}); LLM cost is cost_usd"
                if cost is not None
                else str(compute.get("reason"))
            ),
            "source_path": key,
            "last_updated_utc": now,
        }
    )


def _send_weekly_notice(store: Store, trading_day: dt.date) -> None:
    """The arc's completion message (`crucible.weekly_notice`), sent on pass and on failure.

    A delivery failure is printed and swallowed HERE, deliberately: the outcome is the
    manifest and the exit code, and a Telegram outage must not change or mask it.
    """
    try:
        send_notice(store, trading_day.isoformat(), len(arc_stages(trading_day)))
    except Exception as exc:  # noqa: BLE001 - see docstring
        print(f"weekly notice NOT delivered: {type(exc).__name__}: {exc}", file=sys.stderr)


def gate_handler(args: argparse.Namespace) -> int:
    """`crucible gate --gate phase1 [--weeks N] [--date YYYY-MM-DD] [--publish]`.

    **The job succeeds when the MEASUREMENT succeeds; the PROCESS exits non-zero when the gate
    is not met.** Collapsing the two would make a store outage look like an unmet phase, or an
    unmet phase look like a broken run to be repeated until it passes.

    **It never files the closing record.** `crucible gate.close` is the one writer of
    `gates/{phase}/closing.json` (`alpha-engine-config-I10508`).

    **Without `--publish` it writes NOTHING**: no reading, no ladder and no manifest, and the
    store is resolved read-only. Everyone uses this command to READ where a phase stands. A
    laptop read could overwrite a correct CI reading (`alpha-engine-config-I10492`), and even
    its manifest counts as a human write against phase 2's `zero_human_mutating_calls`
    (`alpha-engine-config-I10576`). `--dry-run` overrides `--publish`.

    **`--every-gate`** reads every registered gate in one process, see :func:`_every_gate`.
    """
    if getattr(args, "every_gate", False):
        return _every_gate(args)
    return _read_gate(args, readings=None)


#: `--every-gate`'s exit code when a gate could not be MEASURED. Distinct from 1, "a gate read
#: UNMET", and from the usage-error 2.
EVERY_GATE_MEASUREMENT_FAILED_EXIT = 3


def _every_gate(args: argparse.Namespace) -> int:
    """`crucible gate --every-gate`: read and report every registered gate once
    (`alpha-engine-config-I12793`).

    One process per gate would evaluate every OTHER gate again for each ladder. Here each
    reading is handed to every later ladder. Each gate still runs as its own `run_job`, with
    its own reading, ladder and manifest.

    A gate that RAISES does not stop the others: its traceback is printed and the process
    exits :data:`EVERY_GATE_MEASUREMENT_FAILED_EXIT`. Otherwise it exits 1 if any gate read
    UNMET and 0 if every gate is MET. An empty registry is refused.
    """
    gates = gate_names()
    if not gates:
        print(
            "crucible.gate.GATES is empty, so --every-gate would publish nothing and exit "
            "0 -- which is indistinguishable from a healthy run. Refusing.",
            file=sys.stderr,
        )
        return EVERY_GATE_MEASUREMENT_FAILED_EXIT
    print(f"reading every registered gate: {' '.join(gates)}", flush=True)
    readings: dict[tuple[str, dt.date], GateResult] = {}
    unmet: list[str] = []
    failed: list[str] = []
    for name in gates:
        one = argparse.Namespace(**vars(args))
        one.gate = name
        one.every_gate = False
        try:
            code = _read_gate(one, readings=readings)
        except Exception:  # noqa: BLE001 - reported below; the other gates still publish
            traceback.print_exc()
            print(
                f"crucible gate --gate {name}: the reading raised (traceback above)",
                file=sys.stderr,
            )
            failed.append(name)
            continue
        sys.stdout.flush()
        if code != 0:
            unmet.append(name)
    if failed:
        print(f"gates that could not be measured: {' '.join(failed)}", file=sys.stderr)
        return EVERY_GATE_MEASUREMENT_FAILED_EXIT
    return 1 if unmet else 0


def _read_gate(
    args: argparse.Namespace,
    *,
    readings: dict[tuple[str, dt.date], GateResult] | None,
) -> int:
    """One gate's reading, ladder and manifest: :func:`gate_handler`'s body.

    ``readings`` is :func:`_every_gate`'s memo, keyed by gate and trading day, or ``None`` for
    the one-gate form. A ``--weeks`` override is never memoised: it is a different window.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    publish = bool(getattr(args, "publish", False)) and not dry_run
    store = open_store(getattr(args, "store", None), dry_run=dry_run)
    if not publish and not dry_run:
        # The BACKSTOP to the `if publish:` guards in `body` below: a write that got past them
        # raises here (`alpha-engine-config-I10576`).
        store = read_only(store, reason="crucible gate without --publish")
    # Only for the `--closing-comment` block below, which prints and writes nothing.
    store_uri = resolve_store_uri(getattr(args, "store", None))
    result: dict[str, Any] = {}

    def body(ctx: RunContext) -> None:
        weeks = getattr(args, "weeks", None)
        memo = readings if weeks is None else None
        reading = memo.get((args.gate, ctx.trading_day)) if memo is not None else None
        if reading is None:
            reading = evaluate(store, gate=args.gate, trading_day=ctx.trading_day, weeks=weeks)
            if memo is not None:
                memo[(args.gate, ctx.trading_day)] = reading
        result["reading"] = reading
        document = reading.to_dict()
        document["run_id"] = ctx.run_id
        payload = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
        key = gate_key(reading.gate, ctx.trading_day.isoformat())
        # The shared gate artifact is written only with `--publish`
        # (`alpha-engine-config-I10492`).
        if publish:
            ctx.record_output(key, payload)
        for clause in reading.clauses:
            for evidence in clause.evidence:
                # Guarded, because a clause may already read UNMEASURABLE over this very key.
                # Evidence this job cannot read is not recorded as an input; the reading itself
                # carries that fact (`alpha-engine-config-I9869`).
                read = gate_module._read_store_bytes(store, evidence)
                if read.problem is not None or read.absent or read.raw is None:
                    continue
                ctx.record_input(evidence, read.raw)
        # The phase LADDER, republished with every published reading: which phase the rebuild is on,
        # and whether any phase is graded ahead of an earlier one.
        supplied: dict[str, GateResult] = {reading.gate: reading}
        if memo is not None:
            # Every gate is evaluated once per process (`alpha-engine-config-I12793`).
            for other in gate_names():
                if (other, ctx.trading_day) not in memo:
                    memo[(other, ctx.trading_day)] = evaluate(
                        store, gate=other, trading_day=ctx.trading_day
                    )
                supplied.setdefault(other, memo[(other, ctx.trading_day)])
        ladder = build_ladder(
            store,
            trading_day=ctx.trading_day,
            now=ctx.started,
            readings=supplied,
        )
        if publish:
            ctx.record_output(
                LADDER_KEY, ladder_payload(ladder), schema_version=LADDER_SCHEMA_VERSION
            )
        result["ladder"] = ladder
        # THE CLOSING RECORD IS NOT FILED HERE (`alpha-engine-config-I10508`). The publishing
        # identity writes readings and the ladder and may never write `gates/*/closing.json`, the
        # mirror of `gate.close`. `gate-close.yml` runs `gate.close` right after publishing, for
        # every registered phase.
        ctx.record_rows(rows_in=len(reading.window), rows_out=len(reading.clauses))
        n_clauses = len(reading.clauses)
        met_count = sum(1 for c in reading.clauses if c.met)
        # `reading.met_ratio` is `None` for two reasons the metric must tell apart: no clauses are
        # registered, which `derive_status` reads from the count, or a clause could not be READ,
        # which `input_present=False` turns into `N/A-MISSING-INPUT`
        # (`alpha-engine-config-I9869`).
        if reading.met_ratio is None and n_clauses == 0:
            status = derive_status(value=None, n_samples=n_clauses, n_floor=1)
            status_reason = f"gate {reading.gate}: no clauses registered, nothing measured"
        elif reading.met_ratio is None:
            unmeasurable_names = [c.name for c in reading.clauses if c.unmeasurable]
            status = derive_status(value=None, n_samples=n_clauses, n_floor=1, input_present=False)
            status_reason = (
                f"gate {reading.gate}: {len(unmeasurable_names)} of {n_clauses} clauses "
                f"unmeasurable: {', '.join(unmeasurable_names)}"
            )
        else:
            status = "OK" if reading.met else "FAIL"
            status_reason = f"gate {reading.gate}: {met_count}/{n_clauses} clauses met"
        ctx.record_metric(
            {
                "name": "gate_clauses_met_ratio",
                "module": "crucible.gate",
                "metric_type": "gauge",
                "value": reading.met_ratio,
                "unit": "ratio",
                "n_floor": 1,
                "n_samples": n_clauses,
                "status": status,
                "status_reason": status_reason,
                "source_path": key,
                "last_updated_utc": ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    # A run that publishes nothing records nothing, see :func:`gate_handler`. `dry_run` implies
    # `publish is False`, so the two arguments never contradict each other.
    run_job(
        "gate",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        write_manifest=publish,
        run_mode=getattr(args, "run_mode", None),
    )
    reading = result["reading"]
    print(reading.render())
    print(result["ladder"].render())
    print(closing_record_line(store, reading))
    # Only when asked for: the block is a paste target. It prints for an UNMET gate too, and
    # `closing_reading_refusals` is what says it may not close (`alpha-engine-config-I9967`).
    if getattr(args, "closing_comment", False):
        print()
        print(
            render_closing_comment(
                closing_reading(reading, store_uri=store_uri, commit=reading_commit())
            )
        )
    return 0 if reading.met else 1


#: The job name, for `cli.py`. `tests/test_components_registry.py` holds it equal to the
#: `components.yaml` row and the manifest's `job` enum.
GATE_CLOSE_JOB = "gate.close"

#: What `gate.close` did about one phase, as a CLOSED vocabulary. Every registered phase gets
#: exactly one per run.
CLOSE_OUTCOMES: tuple[str, ...] = (
    "filed",
    "already_filed",
    "not_met",
    "unmeasurable",
    "replay",
    "would_file",
    "no_gate_registered",
)

#: The outcomes after which a durable record exists for the phase.
_RECORD_PRESENT = frozenset({"filed", "already_filed"})


def _close_one_phase(
    ctx: RunContext,
    store: Store,
    phase: Phase,
    *,
    store_uri: str,
    dry_run: bool,
) -> tuple[str, str]:
    """Read ``phase``'s gate and file its closing record if one is due.

    Returns ``(outcome, detail)``: one of :data:`CLOSE_OUTCOMES` and the sentence a reader
    needs. "Nothing was filed" has five causes that call for different actions.

    :func:`file_closing_record` stays the ONE writer and owns the filing rule. This function
    only names which of its facts applied.
    """
    if phase.gate is None:
        return (
            "no_gate_registered",
            f"{phase.tracker} has no registered gate, so there is no reading to file. "
            "It renders UNMEASURED on the ladder; a gate is written for it, never "
            "inferred.",
        )
    reading = evaluate(store, gate=phase.gate, trading_day=ctx.trading_day)
    state = gate_state_for(reading)
    key = closing_record_key(phase.id)
    if state == "UNMEASURABLE":
        names = ", ".join(c.name for c in reading.clauses if c.unmeasurable)
        return (
            "unmeasurable",
            f"gate {phase.gate} could not be read: {names}. An unreadable clause is not "
            "a phase falling short, and nothing is filed on one.",
        )
    if state != "MET":
        met = sum(1 for c in reading.clauses if c.met)
        return (
            "not_met",
            f"gate {phase.gate} reads {met}/{len(reading.clauses)} clauses met; "
            f"{phase.tracker} has not exited.",
        )
    if ctx.run_mode != RUN_MODE_LIVE:
        return (
            "replay",
            f"gate {phase.gate} reads MET on a {ctx.run_mode} of trading day "
            f"{ctx.trading_day.isoformat()}. A replay of a historical day does not exit "
            "a phase, so nothing is filed.",
        )
    if dry_run:
        return (
            "would_file",
            f"gate {phase.gate} reads MET. Re-run without --dry-run to file its "
            f"closing record at {key}; this run says only that one is due.",
        )
    already = read_store_document(store, key)
    # `already.problem` is NOT handled here: `file_closing_record` refuses a present but
    # unreadable record on the next line.
    file_closing_record(ctx, store, reading, store_uri=store_uri)
    if already.absent:
        return ("filed", f"closing record filed at {key}")
    return (
        "already_filed",
        f"closing record already at {key}; a phase exits once and this run left it "
        "exactly as it was.",
    )


def gate_close_handler(args: argparse.Namespace) -> int:
    """`crucible gate.close [--date YYYY-MM-DD]`: file every closing record due
    (`alpha-engine-config-I10095`).

    **It writes closing records and nothing else**, and its identity can write nothing else.

    **It exits 0 whenever the MEASUREMENT succeeded**: a phase that has not exited is not a
    failed run, and would otherwise page daily. A store outage or an unreadable record raises.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    store = open_store(getattr(args, "store", None), dry_run=dry_run)
    store_uri = resolve_store_uri(getattr(args, "store", None))
    lines: list[str] = []

    def body(ctx: RunContext) -> None:
        outcomes: dict[str, tuple[str, str]] = {}
        for phase in PHASES:
            outcomes[phase.id] = _close_one_phase(
                ctx, store, phase, store_uri=store_uri, dry_run=dry_run
            )
        now = ctx.started.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        source = manifest_key(GATE_CLOSE_JOB, ctx.trading_day.isoformat())
        filed = [p for p, (outcome, _) in outcomes.items() if outcome == "filed"]
        # Phases reading MET whose record is still absent AFTER this run. Zero on a live run by
        # construction; non-zero on a replay or a dry run.
        pending = ("replay", "would_file")
        unclosed = [p for p, (outcome, _) in outcomes.items() if outcome in pending]
        for phase in PHASES:
            outcome, detail = outcomes[phase.id]
            lines.append(f"{phase.id} ({phase.tracker}): {outcome} — {detail}")
            ctx.record_metric(
                {
                    "name": f"closing_record_state_{phase.id}",
                    "module": "crucible.track_f",
                    "metric_type": "gauge",
                    "value": 1.0 if outcome in _RECORD_PRESENT else 0.0,
                    "unit": "count",
                    "n_floor": 1,
                    "n_samples": 1,
                    "status": "OK",
                    "status_reason": f"{phase.tracker}: {outcome} — {detail}",
                    "source_path": closing_record_key(phase.id),
                    "last_updated_utc": now,
                }
            )
        ctx.record_metric(
            {
                "name": "closing_records_filed",
                "module": "crucible.track_f",
                "metric_type": "gauge",
                "value": float(len(filed)),
                "unit": "count",
                "n_floor": 1,
                "n_samples": len(PHASES),
                "status": "OK",
                "status_reason": (
                    f"{len(filed)} of {len(PHASES)} registered phases had a closing record "
                    f"filed by this run: "
                    + "; ".join(f"{p}={outcomes[p][0]}" for p in sorted(outcomes))
                ),
                "source_path": source,
                "last_updated_utc": now,
            }
        )
        ctx.record_metric(
            {
                "name": "phases_met_without_a_record",
                "module": "crucible.track_f",
                "metric_type": "gauge",
                "value": float(len(unclosed)),
                "unit": "count",
                "n_floor": 1,
                "n_samples": len(PHASES),
                "status": "OK" if not unclosed else "FAIL",
                "status_reason": (
                    "every phase reading MET has a closing record"
                    if not unclosed
                    else f"{sorted(unclosed)} read MET with no record filed: "
                    + "; ".join(f"{p}={outcomes[p][1]}" for p in sorted(unclosed))
                ),
                "source_path": source,
                "last_updated_utc": now,
            }
        )
        ctx.record_rows(rows_in=len(PHASES), rows_out=len(filed))

    # Safe to retry: the compare-and-swap makes a second attempt file nothing.
    run_job(
        GATE_CLOSE_JOB,
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
    )
    for line in lines:
        print(line)
    return 0


def gate_names() -> list[str]:
    """The registered gates, for the CLI's `--gate` choices."""
    return sorted(GATES)
