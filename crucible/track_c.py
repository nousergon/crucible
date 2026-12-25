"""Track C's job handlers: release, smoke, alerting, drift, console (plan §4.6, §4.7, §4.9,
§4.11).

Every one runs through `crucible.runner.run_job`, which is what guarantees a manifest. The
smoke job's manifest is what gates the release flip.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import Any
from zoneinfo import ZoneInfo

from crucible import alerts, daily_notice, release
from crucible.board import (
    BOARD_SCHEMA_VERSION,
    board_delta,
    board_payload,
    build_board,
    pointer_may_move,
    read_acceptance,
    render_board_html,
)
from crucible.calendar import previous_trading_day, resolve_trading_day
from crucible.components import NYSE_TZ, load_registry
from crucible.console.public import (
    PUBLIC_JSON_KEY,
    PUBLIC_KEY,
    build_public_page,
    write_public_page,
)
from crucible.console.render import (
    CONSOLE_JSON_KEY,
    CONSOLE_KEY,
    build_page,
    classify_registry,
    write_page,
)
from crucible.documents import load_document_bytes, read_store_document
from crucible.drift import drift_metrics
from crucible.drift_inputs import DRIFT_INPUT_SCHEMA_VERSION, compute_drift_inputs
from crucible.gate import (
    GATES,
    PHASES,
    build_ladder,
    evaluate,
)
from crucible.keys import (
    BOARD_CURRENT_KEY,
    BOARD_HTML_KEY,
    DRIFT_INPUTS,
    board_key,
    daily_notice_marker_key,
    drift_input_key,
    drift_metrics_key,
    manifest_key,
)
from crucible.manifest import RUN_MANIFEST_SCHEMA_VERSION
from crucible.release_lock_sweep import release_lock_findings, release_lock_metric
from crucible.runner import (
    RunContext,
    invocation_discriminator,
    run_job,
    spot_interruption_guard,
)
from crucible.store import ETAG_ABSENT, PointerConflictError, Store, open_store, sha256_hex

__all__ = [
    "console_handler",
    "drift_handler",
    "heartbeat_handler",
    "release_pin_apply_handler",
    "release_pin_handler",
    "release_pin_request_handler",
    "smoke_handler",
    "sweep_handler",
]

#: The live read paths the smoke exercises **in addition to** verifying the release under
#: test, as (label, key-or-prefix). They are observations counted into `smoke_ok`, not gates:
#: on a first deploy the pointer is unset and `runs/` is empty. What gates the flip is
#: :func:`_verify_release_artifacts`.
SMOKE_READS: tuple[tuple[str, str], ...] = (
    ("release pointer", release.POINTER_KEY),
    ("run manifests", "runs/"),
)


def _store(args: argparse.Namespace) -> Store:
    # Writes nothing under `--dry-run`, for every handler in this module
    # (`alpha-engine-config-I9922`).
    return open_store(getattr(args, "store", None), dry_run=bool(getattr(args, "dry_run", False)))


# ── release.pin ───────────────────────────────────────────────────────────


def _now() -> dt.datetime:
    """The pin's wall clock. One seam, so the off-market-hours refusal is
    verified by running the handler with a frozen clock (I10649 closes-when)."""
    return dt.datetime.now(dt.UTC)


def release_pin_handler(args: argparse.Namespace) -> int:
    """Repoint `releases/current`, or pin the trader (§4.11 rollback).

    `--target trader` goes through :func:`crucible.release.pin_trader`
    (`alpha-engine-config-I10649`): refused in market hours, and refused without a passing
    `trader.smoke` manifest for this sha. That manifest is recorded as this run's INPUT, so
    `crucible explain` walks from the pin to the smoke that certified it.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)
    target = args.target

    def body(ctx: RunContext) -> None:
        key = release.POINTER_KEY if target == "current" else release.TRADER_PIN_KEY
        # The pointer being MOVED, which for the trader is not `releases/current`.
        before, _ = release.read_pointer(store, key)
        evidence: release.TraderSmokeEvidence | None = None
        if target == "trader":
            now = _now()
            refusal = release.trader_pin_window_refusal(now)
            if refusal is not None:
                raise release.TraderPinRefusedError(
                    f"refusing to pin the trader to {args.sha}: {refusal}"
                )
            evidence = release.passing_trader_smoke(store, args.sha)
            ctx.record_input(
                evidence.manifest_key,
                store.get_bytes(evidence.manifest_key),
                schema_version=RUN_MANIFEST_SCHEMA_VERSION,
            )
        # A dry run never calls `release.pin()`, whose own internals write. For the trader it
        # answers after the window and the smoke evidence have been checked.
        if dry_run:
            print(
                f"release.pin --target {target}: {before or '(unset)'} would move to "
                f"{args.sha}" + (f" (gated on {evidence.run_id})" if evidence is not None else "")
            )
            return
        release.pin(store, args.sha, target=target, trader_smoke=evidence)
        ctx.record_output(key, store.get_bytes(key), schema_version=release.RELEASE_SCHEMA_VERSION)
        gated = (
            f" Gated on trader smoke {evidence.run_id} ({evidence.status}, "
            f"{evidence.manifest_key})."
            if evidence is not None
            else ""
        )
        ctx.record_metric(
            {
                "name": "release_pointer_moved",
                "module": "crucible.release",
                "metric_type": "operational",
                "value": 1.0,
                "unit": "pointer_moves",
                "n_floor": 0,
                "status": "OK",
                "status_reason": (
                    f"{target} moved from {before or '(unset)'} to {args.sha}.{gated}"
                ),
                "source_path": key,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    run_job(
        "release.pin",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
        # One manifest per INVOCATION: nothing bounds how often an on-demand job runs on one day
        # (`alpha-engine-config-I11033`).
        discriminator=invocation_discriminator,
    )
    return 0


# ── The queued trader pin (alpha-engine-config-I11545) ─────────────────────
#
# Anyone may queue a sha; the next clean evening after the close pins it. Both jobs are run
# by `.github/workflows/trader-pin.yml` under one identity:
#
# * `release.pin_request` writes the request and moves no pointer.
# * `release.pin_apply` runs every weekday and, when the request is still the one pending
#   change and the evening is clean, moves the pin through `release.pin_trader`: the same
#   window and smoke gate as `release.pin --target trader`.

#: The request's calendar day is a New York day, like the NYSE session.
_ET = ZoneInfo("America/New_York")


def _requester_from_environment() -> tuple[str, str | None]:
    """``(requested_by, run_url)`` from the invocation's own environment, never from a flag.

    `GITHUB_ACTOR` and the run's own ids in Actions, `$USER` and no run on a laptop. A request
    with no requester is refused.
    """
    requested_by = os.environ.get("GITHUB_ACTOR") or os.environ.get("USER") or ""
    if not requested_by.strip():
        raise ValueError(
            "release.pin_request: neither GITHUB_ACTOR nor USER is set, so the request "
            "would name no requester. A queued pin is an explicit act by somebody."
        )
    server = os.environ.get("GITHUB_SERVER_URL")
    repository = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    run_url = (
        f"{server}/{repository}/actions/runs/{run_id}" if server and repository and run_id else None
    )
    return requested_by.strip(), run_url


def release_pin_request_handler(args: argparse.Namespace) -> int:
    """Queue ``args.sha`` for the trader: write `trader/pin_request.json`.

    Checks that the sha is well formed and its wheel published, and records the pin it was
    asked FROM. Moves no pointer. If a human pins first, the request then reads `noop` or
    `stale`.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)

    def body(ctx: RunContext) -> None:
        requested_by, run_url = _requester_from_environment()
        document, payload = release.build_trader_pin_request(
            store, args.sha, requested_by=requested_by, requested_at=_now(), run_url=run_url
        )
        ctx.record_output(
            release.TRADER_PIN_REQUEST_KEY,
            payload,
            schema_version=release.TRADER_PIN_REQUEST_SCHEMA_VERSION,
        )
        ctx.record_metric(
            {
                "name": "trader_pin_requested",
                "module": "crucible.release",
                "metric_type": "operational",
                "value": 1.0,
                "unit": "requests",
                "n_floor": 0,
                "status": "OK",
                "status_reason": (
                    f"queued {document.sha} for the trader (from "
                    f"{document.from_sha or '(unset)'}), requested by {document.requested_by}"
                ),
                "source_path": release.TRADER_PIN_REQUEST_KEY,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        print(
            f"release.pin_request: {release.TRADER_PIN_REQUEST_KEY} -> {document.sha} "
            f"(from {document.from_sha or '(unset)'})"
        )

    run_job(
        "release.pin_request",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
        # On demand: one manifest per invocation (`alpha-engine-config-I11033`).
        discriminator=invocation_discriminator,
    )
    return 0


def _request_day_et(request: Any) -> dt.date:
    instant = dt.datetime.strptime(request.requested_at, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=dt.UTC
    )
    return instant.astimezone(_ET).date()


def release_pin_apply_handler(args: argparse.Namespace) -> int:
    """Apply the queued trader pin, if it is still the one pending change.

    `none` and `noop` are complete results (`ok`). `stale` RAISES: the pin was moved after the
    request, and applying it would undo that. `fresh` pins through
    :func:`crucible.release.pin_trader`, swapping against the pin version read in the same
    pass, and needs:

    * ``--postclose clean``: today's post-close pipeline finished cleanly. `unclean` raises
      only when there is a fresh request.
    * a passing `trader.smoke` for the sha. NO smoke yet is a wait (`ok`) on the first evening
      after the request and a failure on any later one. A FAILED smoke always raises.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)

    def body(ctx: RunContext) -> None:
        pending = release.pending_trader_pin(store)
        if pending.request_bytes is not None:
            ctx.record_input(
                release.TRADER_PIN_REQUEST_KEY,
                pending.request_bytes,
                schema_version=release.TRADER_PIN_REQUEST_SCHEMA_VERSION,
            )
        moved = 0.0
        status = "OK"
        outcome = pending.describe()
        if pending.state == "stale":
            raise release.TraderPinRefusedError(f"release.pin_apply: {outcome}")
        if pending.state == "fresh":
            assert pending.request is not None  # `fresh` always carries its request
            sha = pending.request.sha
            if args.postclose != "clean":
                raise release.TraderPinRefusedError(
                    f"release.pin_apply: {outcome}; not applied, because the guard read no "
                    "clean post-close for this session. The request stays queued and is "
                    "applied on the next clean evening."
                )
            evidence, failures = release.read_trader_smoke(store, sha)
            if evidence is None and failures:
                raise release.TraderPinRefusedError(
                    f"release.pin_apply: {outcome}; the trader smoke for {sha} FAILED: "
                    + " | ".join(failures)
                )
            if evidence is None:
                if _request_day_et(pending.request) < ctx.trading_day:
                    raise release.TraderPinRefusedError(
                        f"release.pin_apply: {outcome}; no `{release.TRADER_SMOKE_JOB}` "
                        f"manifest exists for {sha}, and the request predates session "
                        f"{ctx.trading_day.isoformat()}, whose midday smoke should have run it. "
                        "Check the executor box's trader-pin-smoke timer."
                    )
                outcome += (
                    f"; waiting: no `{release.TRADER_SMOKE_JOB}` manifest for {sha} yet (queued "
                    "after this session's smoke); the next session's smoke runs it"
                )
            elif dry_run:
                print(
                    f"release.pin_apply: trader pin {pending.pin_sha or '(unset)'} would move "
                    f"to {sha} (gated on {evidence.run_id})"
                )
                return
            elif (refusal := release.trader_pin_window_refusal(_now())) is not None:
                # GitHub can deliver the evening cron the next morning, inside the blackout. The pin
                # is refused and the request stays queued. The first deferral is a WATCH; a request
                # that already waited an evening raises, so a cron that is always late cannot pass
                # quietly.
                if _request_day_et(pending.request) < previous_trading_day(ctx.trading_day):
                    raise release.TraderPinRefusedError(
                        f"release.pin_apply: {outcome}; not applied again: {refusal}. The "
                        "request has already waited an evening; check the trader-pin "
                        "workflow's delivery time."
                    )
                status = "WATCH"
                outcome += (
                    f"; deferred to the next evening, not applied: {refusal}. The request "
                    "stays queued."
                )
            else:
                ctx.record_input(
                    evidence.manifest_key,
                    store.get_bytes(evidence.manifest_key),
                    schema_version=RUN_MANIFEST_SCHEMA_VERSION,
                )
                release.pin_trader(store, sha, now=_now(), expect=pending.pin_version)
                ctx.record_output(
                    release.TRADER_PIN_KEY,
                    store.get_bytes(release.TRADER_PIN_KEY),
                    schema_version=release.RELEASE_SCHEMA_VERSION,
                )
                moved = 1.0
                outcome = (
                    f"moved the trader pin from {pending.pin_sha or '(unset)'} to {sha}, as "
                    f"requested by {pending.request.requested_by} at "
                    f"{pending.request.requested_at}; gated on trader smoke {evidence.run_id} "
                    f"({evidence.manifest_key})"
                )
        print(f"release.pin_apply: {outcome}")
        ctx.record_metric(
            {
                "name": "trader_pin_moved",
                "module": "crucible.release",
                "metric_type": "operational",
                "value": moved,
                "unit": "pointer_moves",
                "n_floor": 0,
                "status": status,
                "status_reason": outcome,
                "source_path": release.TRADER_PIN_KEY,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    run_job(
        "release.pin_apply",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
    )
    return 0


# ── smoke ─────────────────────────────────────────────────────────────────


def _verify_release_artifacts(store: Store, sha: str, ctx: RunContext) -> list[str]:
    """Read and verify the artifacts for ``sha``. Every failure here RAISES.

    This is what gates the flip. It reads the release `deploy.yml` is about to promote out of
    the live store and checks it against `release.json`:

    * **the wheel or the record for this sha is missing**;
    * **the record describes a different build**, which would make a wrong rollback target;
    * **the bytes in the store are not the bytes that were built**: nothing downstream
      re-hashes, so the first symptom would be a failed install on a box.

    Returns the keys it read, for lineage and the `smoke_ok` count.
    """
    # The record is read BEFORE the wheel key, because only the record names the wheel's path (a
    # v2 record's differs). One resolver checks that it describes THIS sha
    # (`alpha-engine-config-I9932`).
    try:
        published = release.resolve_published_wheel(store, sha)
    except release.StaleReleasePointerError as exc:
        raise FileNotFoundError(
            f"smoke: the release under test is not published. "
            f"[{release.release_json_key(sha)!r}] absent for {sha}. Promoting a pointer "
            "at a prefix whose artifacts are not there is a stale pointer written "
            "deliberately; the deploy publishes before it smokes, so this means the "
            "publish did not land."
        ) from exc
    except release.ReleaseRecordMismatchError as exc:
        raise ValueError(
            f"smoke: {exc} Gating a promotion on a record belonging to another build is "
            "the gate failing open."
        ) from exc
    meta_k = published.record_key
    meta_bytes = published.record_bytes
    record = published.record
    wheel_k = published.wheel_key
    if not store.exists(wheel_k):
        raise FileNotFoundError(
            f"smoke: the release under test is not published. [{wheel_k!r}] absent "
            f"for {sha}. Promoting a pointer at a prefix whose artifacts are not there "
            "is a stale pointer written deliberately; the deploy publishes before it "
            "smokes, so this means the publish did not land."
        )
    wheel_bytes = store.get_bytes(wheel_k)
    digest = sha256_hex(wheel_bytes)
    if digest != record.wheel_sha256:
        raise ValueError(
            f"smoke: the wheel at {wheel_k} hashes to {digest}, but {meta_k} claims "
            f"{record.wheel_sha256}. The stored artifact is not the one that was built "
            "and tested; promoting it would install unverified bytes on every box that "
            "follows releases/current."
        )
    ctx.record_input(meta_k, meta_bytes, schema_version=release.RELEASE_SCHEMA_VERSION)
    ctx.record_input(wheel_k, wheel_bytes, schema_version=release.RELEASE_SCHEMA_VERSION)
    lock_k = _verify_release_wheelhouse(store, record, ctx)
    return [meta_k, wheel_k, lock_k]


def _verify_release_wheelhouse(store: Store, record: release.ReleaseRecord, ctx: RunContext) -> str:
    """The wheelhouse half of the gate (`alpha-engine-config-I10812`). Raises.

    A box installs a release offline from `releases/{sha}/wheelhouse/` and nothing else, so:

    * the record carries a wheelhouse;
    * every object it names exists in the store;
    * the lock in the store is the lock the record hashed, and the recorded wheels satisfy it;
    * THIS process was installed from that wheelhouse, or it grades a dependency set that no
      box installs.

    The wheels are not re-hashed here: `deploy.yml` installs every one with `--require-hashes`
    first. Returns the lock key, for lineage.
    """
    from crucible.runner import WHEELHOUSE_DIGEST_ENV  # noqa: PLC0415 - one call site
    from crucible.wheelhouse import (  # noqa: PLC0415 - one call site
        WheelhouseLockMismatchError,
        verify_against_lock,
    )

    try:
        manifest = release.require_wheelhouse(record)
    except release.ReleaseHasNoWheelhouseError as exc:
        raise ValueError(f"smoke: {exc}") from exc
    *wheel_keys, (lock_k, lock_sha256) = record.wheelhouse_keys
    missing = [key for key, _ in wheel_keys if not store.exists(key)]
    if missing or not store.exists(lock_k):
        raise FileNotFoundError(
            f"smoke: release {record.sha}'s wheelhouse is incomplete in the store — "
            f"{len(missing)} of {len(wheel_keys)} wheels absent"
            + ("" if store.exists(lock_k) else f", and no lock at {lock_k}")
            + f" (first: {(missing or [lock_k])[0]}). A box installing it would fail offline."
        )
    lock_bytes = store.get_bytes(lock_k)
    if sha256_hex(lock_bytes) != lock_sha256:
        raise ValueError(
            f"smoke: the lock at {lock_k} hashes to {sha256_hex(lock_bytes)}, but the release "
            f"record claims {lock_sha256}. The box's `--require-hashes` install would trust a "
            "lock the release never vouched for."
        )
    try:
        verify_against_lock(manifest["wheels"], lock_bytes.decode("utf-8"))
    except WheelhouseLockMismatchError as exc:
        raise ValueError(f"smoke: {exc}") from exc
    installed = os.environ.get(WHEELHOUSE_DIGEST_ENV, "")
    if installed != manifest["digest"]:
        raise ValueError(
            f"smoke: this process names wheelhouse {installed or '(none)'} in "
            f"${WHEELHOUSE_DIGEST_ENV}, but release {record.sha}'s wheelhouse is "
            f"{manifest['digest']}. The smoke must run from the offline install of the "
            "published wheelhouse, or it grades a dependency set no box installs."
        )
    ctx.record_input(lock_k, lock_bytes, schema_version=release.RELEASE_SCHEMA_VERSION)
    return lock_k


def smoke_handler(args: argparse.Namespace) -> int:
    """A real run against live S3 read paths. Its manifest gates the flip.

    It writes only its own manifest. ``--release`` is required and recorded as `release_sha`,
    because :func:`crucible.release.flip_on_smoke` refuses another build's manifest.

    `smoke_ok` is **counted**, not asserted: its value is how many read paths returned
    something, and its status whether all of them did. A gate whose metric is a literal `"OK"`
    looks the same as one that did nothing.
    """
    store = _store(args)

    def body(ctx: RunContext) -> None:
        read: list[str] = []
        degraded: list[str] = []

        # The gate proper. Raises on every failure.
        read += _verify_release_artifacts(store, args.release, ctx)

        for label, key in SMOKE_READS:
            if key.endswith("/"):
                # A listing, because a truncation bug hides in the paginated path.
                found = sum(1 for _ in store.list_keys(key))
                ctx.record_rows(rows_in=ctx.rows_in + found, rows_out=ctx.rows_out)
                if found:
                    read.append(key)
                else:
                    degraded.append(f"{label} ({key}) listed zero keys")
                continue
            if not store.exists(key):
                degraded.append(f"{label} ({key}) is unset")
                continue
            payload = store.get_bytes(key)
            ctx.record_input(key, payload, schema_version=release.RELEASE_SCHEMA_VERSION)
            read.append(key)
            if key == release.POINTER_KEY:
                # The SAME bytes recorded as lineage decide `pointed`: `deploy._flip` moves this
                # object concurrently, and a second fetch could read another sha.
                pointed = release.parse_release_pointer(key, load_document_bytes(key, payload)).sha
                # The POINTER's own shape is checked OUTSIDE the swallow below: a pointer that names
                # no sha is corrupt and raises. A missing or unreadable record for the pointed sha
                # means the same as a missing wheel, that the pointed build is broken.
                release.assert_sha(pointed)
                pointed_wheel_present = False
                try:
                    pointed_wheel_present = store.exists(
                        release.resolve_published_wheel(store, pointed).wheel_key
                    )
                except (release.StaleReleasePointerError, ValueError, TypeError):
                    # Exactly the three record conditions (absent, malformed, wrong sha), recorded
                    # below as `degraded`.
                    pointed_wheel_present = False
                if not pointed_wheel_present:
                    # Recorded, NOT raised: the only deliberate non-raise in the job. It swallows a
                    # stale `releases/current` whose wheel is gone. The smoke still passes because
                    # flipping the pointer to this verified build is the REMEDY. `smoke_ok` goes
                    # BREACH with this sentence.
                    degraded.append(
                        f"releases/current names {pointed}, whose wheel is absent; every "
                        "job resolving the pointer is broken until this flip lands"
                    )

        # The three release artifacts, plus the ambient paths.
        attempted = 3 + len(SMOKE_READS)
        # This process installs no optional extra, so it cannot prove them. `deploy.yml` installs
        # the published wheel with every extra, imports each, and passes the verified set on as
        # `$CRUCIBLE_SMOKED_EXTRAS`. Recorded here so that `crucible.deploy._flip` can refuse a
        # manifest that never proved the extras a box installs (`alpha-engine-config-I10069`).
        smoked_extras = sorted(
            extra.strip()
            for extra in os.environ.get("CRUCIBLE_SMOKED_EXTRAS", "").split(",")
            if extra.strip()
        )
        ctx.record_metric(
            {
                "name": "smoke_ok",
                "module": "crucible.track_c",
                "metric_type": "operational",
                "value": float(len(read)),
                "unit": "read_paths",
                "n_floor": 0,
                "status": "OK" if not degraded else "BREACH",
                "status_reason": (
                    f"{len(read)} of {attempted} live read paths returned data for "
                    f"release {args.release}; wheel and release.json verified "
                    f"byte-for-byte, wheelhouse complete and graded."
                    + (f" Degraded: {'; '.join(degraded)}." if degraded else "")
                ),
                # The key THIS run files under.
                "source_path": manifest_key(
                    ctx.job, ctx.trading_day.isoformat(), discriminator=ctx.discriminator
                ),
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "smoked_extras": smoked_extras,
            }
        )

    with spot_interruption_guard():
        run_job(
            "smoke",
            body,
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            release_sha=args.release,
            # One manifest per invocation (`alpha-engine-config-I11033`).
            discriminator=invocation_discriminator,
            # A retry would promote a build whose first attempt failed.
            transient_retry=False,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    return 0


# ── alerts.sweep ──────────────────────────────────────────────────────────


def sweep_handler(args: argparse.Namespace) -> int:
    """Evaluate both page conditions, group by cause, page once per group.

    ``--now`` (`alpha-engine-config-I10125`) is checked HERE, before `run_job`, so a bad
    override is a usage error and not a failed manifest. The schedule never passes it, and the
    sweep then uses the wall clock (`tests/test_alerts_now_override.py`).
    """
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)
    result: dict[str, Any] = {}
    now_raw = getattr(args, "now", None)
    now_override = None
    if now_raw:
        try:
            now_override = alerts.parse_now_override(now_raw)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    def body(ctx: RunContext) -> None:
        swept.append(ctx)
        # A dry run never calls `emit`, so `bus_keys` is empty and the loop below writes nothing.
        outcome = alerts.sweep(store, sweep_run_id=ctx.run_id, dry_run=dry_run, now=now_override)
        result.update(outcome)
        for key in outcome["bus_keys"]:
            ctx.record_output(
                key, store.get_bytes(key), schema_version=alerts.ALERT_BUS_SCHEMA_VERSION
            )
        ctx.record_metric(outcome["metric"])
        ctx.record_metric(
            {
                "name": "pages_emitted",
                "module": "crucible.alerts",
                "metric_type": "operational",
                "value": float(outcome["pages_emitted"]),
                "unit": "pages",
                "n_floor": 0,
                "status": "OK",
                "status_reason": (
                    f"{outcome['pages_emitted']} page group(s) covering "
                    f"{outcome['members']} condition instance(s)."
                ),
                "source_path": "alerts/{trading_day}/{alert_id}.json",
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        # Two read-only sweeps that ride on this job instead of having schedules of their own.
        # Both give console rows and never pages (plan §4.6).
        #
        # * A release object without its Object Lock (`alpha-engine-config-I9798`).
        # * A manifest KEY that several runs overwrite: an on-demand job with no discriminator keeps
        #   only its last run of a day (`alpha-engine-config-I10967`). Derived over the whole
        #   registry and recorded as `unmeasurable`, because the condition is standing.
        graded_jobs = alerts.on_demand_graded_jobs()
        # The same window as the two page conditions, from the same function.
        graded_days = alerts.days_to_evaluate(store, now_override or ctx.started)
        invocation_findings = alerts.indistinguishable_invocation_findings(store, days=graded_days)
        result["indistinguishable_invocations"] = [
            {
                "job": f.job,
                "trading_day": f.trading_day,
                "manifest": f.key,
                "run_id": f.run_id,
            }
            for f in invocation_findings
        ]
        ctx.record_metric(
            alerts.indistinguishable_invocation_metric(
                invocation_findings, graded_jobs=graded_jobs, now=ctx.started
            )
        )

        lock_findings = release_lock_findings(store)
        lock_metric = release_lock_metric(lock_findings, now=ctx.started)
        result["release_lock_findings"] = [
            {"key": f.key, "state": f.state, "detail": f.detail} for f in lock_findings
        ]
        ctx.record_metric(lock_metric)

    swept: list[RunContext] = []
    try:
        run_job(
            "alerts.sweep",
            body,
            store=store,
            trading_day=args.trading_day,
            run_mode=getattr(args, "run_mode", None),
            # Friday's, Saturday's and Sunday's sweeps share Friday's trading day, so the calendar
            # date is the discriminator. A callable, because the runner resolves it
            # (`alpha-engine-config-I9781`).
            discriminator=lambda ctx: ctx.calendar_date.isoformat(),
            dry_run=bool(getattr(args, "dry_run", False)),
            now_override=now_override,
        )
    finally:
        # After the run, because a retried body would send twice. A replay or a dry run sends
        # nothing.
        if swept and not dry_run and now_override is None:
            _send_daily_notice(store, swept[-1])
    print(json.dumps({k: v for k, v in result.items() if k != "metric"}, indent=2))
    return 0


def _send_daily_notice(store: Store, ctx: RunContext) -> None:
    """The daily v2 pipelines message (`crucible.daily_notice`), once per trading day.

    Only the firing whose New York date IS its trading day sends, so weekends and holidays
    send nothing. `calendar_date` is a UTC date, already the next day at 21:00 ET, and cannot
    answer that. The notice reports the PREVIOUS trading day.

    A delivery failure is printed and swallowed HERE, deliberately: a Telegram outage must not
    fail the one job that pages.
    """
    if ctx.started.astimezone(NYSE_TZ).date() != ctx.trading_day:
        return
    # Reserve the day BEFORE sending, create-only, so a rerun sends nothing. The marker stays if
    # delivery fails: a missed info message is cheaper than a duplicate.
    try:
        store.compare_and_swap(daily_notice_marker_key(ctx.trading_day), ETAG_ABSENT, b"{}\n")
    except PointerConflictError:
        return
    except Exception as exc:  # noqa: BLE001 - see docstring
        print(
            f"daily notice marker NOT created: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return
    day = previous_trading_day(ctx.trading_day).isoformat()
    try:
        daily_notice.send_notice(
            store,
            day,
            console_artifact=manifest_key(
                alerts.SWEEP_JOB,
                ctx.trading_day.isoformat(),
                discriminator=ctx.calendar_date.isoformat(),
            ),
        )
    except Exception as exc:  # noqa: BLE001 - see docstring
        print(f"daily notice NOT delivered: {type(exc).__name__}: {exc}", file=sys.stderr)


def heartbeat_handler(args: argparse.Namespace) -> int:
    """The weekly proof that the alerting path itself is alive."""
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)
    result: dict[str, Any] = {}

    def body(ctx: RunContext) -> None:
        # A dry run sends no message. The store guard cannot catch a send, which is not a store
        # write (`alpha-engine-config-I9922`).
        summary = alerts.heartbeat(store, dry_run=dry_run)
        result.update(summary)
        ctx.record_metric(summary["metric"])
        # Who would receive the page. FAIL when no confirmed human leg or no Lambda leg;
        # `unmeasurable` when the list could not be read (`alpha-engine-config-I10024`).
        ctx.record_metric(summary["subscribers"])
        # The week's manifest-vs-cost-sink reconciliation. `heartbeat` already raised on a FAIL
        # (`alpha-engine-config-I9986`).
        ctx.record_metric(summary["cost_reconciliation"])
        ctx.record_metric(
            {
                "name": "pages_last_28_trading_days",
                "module": "crucible.alerts",
                "metric_type": "operational",
                "value": float(summary["pages_in_window"]),
                "unit": "pages",
                "n_floor": 0,
                "status": "OK",
                "status_reason": (
                    f"{summary['runs_ok']} run(s) ok, {summary['runs_failed']} failed, "
                    f"${summary['cost_usd']:.2f} over the trailing trading week."
                ),
                "source_path": "alerts/{trading_day}/{alert_id}.json",
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "horizon_trading_days": alerts.CEILING_WINDOW_TRADING_DAYS,
            }
        )

    run_job(
        "heartbeat",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
    )
    if dry_run:
        print(result["message"])
    return 0


# ── drift ─────────────────────────────────────────────────────────────────


def drift_handler(args: argparse.Namespace) -> int:
    """Three drift MetricRecords per cycle, computed from the feature layer, the arms'
    cross-sections and their settled IC (`crucible.drift_inputs`).

    The inputs are computed here and filed as this job's outputs, so `crucible explain` walks
    a drift row back to what it was derived from.

    It raises when there is nothing to measure. A prediction or IC row whose history has not
    settled yet is `UNREPORTED` with its reason, and `drift_metrics` refuses a cycle in which
    all three are.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)

    def body(ctx: RunContext) -> None:
        day = ctx.trading_day.isoformat()
        computed = compute_drift_inputs(store, ctx.trading_day)
        for source in computed.sources:
            ctx.record_input(source, store.get_bytes(source))
        payloads = computed.as_dict()
        inputs = {name: drift_input_key(name, day) for name in DRIFT_INPUTS}
        for name, key in inputs.items():
            body_bytes = json.dumps(payloads[name], indent=2, sort_keys=True).encode("utf-8")
            if not dry_run:
                ctx.record_output(key, body_bytes, schema_version=DRIFT_INPUT_SCHEMA_VERSION)

        records = drift_metrics(
            trading_day=ctx.trading_day,
            feature_psi_by_name=computed.features["psi_by_feature"],
            prediction_psi=computed.predictions["psi"],
            ic_decay_by_horizon={int(h): v for h, v in computed.ic["decay_by_horizon"].items()},
            unmeasured_reasons=computed.unmeasured_reasons(),
            # Which comparison, cross-sectional or along-time, gave the worst feature's ratio
            # (`alpha-engine-config-I10071`).
            feature_method_by_name=computed.features.get("method_by_feature", {}),
        )
        for record in records:
            ctx.record_metric(record)
        payload = json.dumps(records, indent=2, sort_keys=True).encode("utf-8")
        # A dry run prints the three records instead of failing on the store guard.
        if dry_run:
            print(payload.decode("utf-8"))
        else:
            ctx.record_output(drift_metrics_key(day), payload, schema_version="metric_record.v1")

    run_job(
        "drift",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=bool(getattr(args, "dry_run", False)),
        run_mode=getattr(args, "run_mode", None),
    )
    return 0


# ── console ───────────────────────────────────────────────────────────────


def board_handler(args: argparse.Namespace) -> int:
    """Render the fully-declared board and file it. Reads; never runs
    (`alpha-engine-config-I9837`).

    The board's own red is NOT this job's exit status: almost every row starts red, and a daily
    failure nobody can act on gets a channel muted. The job fails when the MEASUREMENT fails.

    `--dry-run` writes neither the board, the pointer nor a manifest.
    """
    store = _store(args)
    dry_run = bool(getattr(args, "dry_run", False))

    def body(ctx: RunContext) -> None:
        moment = dt.datetime.now(dt.UTC)
        registry = load_registry()
        # The same day the run manifest is keyed by. The wall clock would file a replayed board
        # under today's key (§4.12).
        trading_day = args.trading_day or resolve_trading_day(moment)
        classifications, _ = classify_registry(store, registry, now=moment, trading_day=trading_day)
        # Evaluated ONCE and handed to both consumers, which halves the store reads and keeps one
        # page from holding two readings of the same gate (`alpha-engine-config-I9826`).
        readings = {
            phase.gate: evaluate(store, gate=phase.gate, trading_day=trading_day, registry=registry)
            for phase in PHASES
            if phase.gate is not None and phase.gate in GATES
        }
        ladder = build_ladder(
            store,
            trading_day=trading_day,
            registry=registry,
            now=moment,
            readings=readings,
        )
        board = build_board(
            store,
            now=moment,
            trading_day=trading_day,
            registry=registry,
            classifications=classifications,
            ladder=ladder,
            readings=readings,
        )
        acceptance, acceptance_note = read_acceptance(store, trading_day.isoformat())

        previous, previous_unreadable = _read_previous_board(store)

        payload = board_payload(board)
        may_move, pointer_reason = pointer_may_move(previous, board)
        # `--dry-run` must not move `board/current.json`, which the fleet console reads.
        if dry_run:
            may_move = False
            pointer_reason = "--dry-run: the pointer and the page are not written"
        # Compared only when this board replaces the previous one. A replay compared with a newer
        # board would publish false "regressions".
        deltas = board_delta(previous, board) if may_move else []
        # The dated board is ALWAYS written; the pointer is conditional, because a replay must not
        # replace the current board with an older one.
        written = [] if dry_run else [board_key(board.trading_day)]
        if may_move:
            written.append(BOARD_CURRENT_KEY)
        for key in written:
            store.put_bytes(key, payload)
            ctx.record_output(key, payload, schema_version=BOARD_SCHEMA_VERSION)
        # The page and the JSON, always together: `console-policy` requires every view to serve the
        # JSON that an agent reads.
        if may_move:
            page = render_board_html(
                board,
                deltas,
                acceptance=acceptance,
                acceptance_note=acceptance_note,
            ).encode("utf-8")
            store.put_bytes(BOARD_HTML_KEY, page)
            ctx.record_output(BOARD_HTML_KEY, page, schema_version=BOARD_SCHEMA_VERSION)

        counts = board.counts()
        ctx.record_metric(
            {
                "name": "board_rows_red",
                "module": "crucible.board",
                "metric_type": "operational",
                "value": float(len(board.red)),
                "unit": "rows",
                "n_floor": 0,
                # OK, not BREACH: red is the DECLARED starting state of every row.
                "status": "OK",
                "status_reason": (
                    f"{len(board.red)} of {len(board.rows)} row(s) red; "
                    f"{len(board.grey)} declared-not-built; {len(board.met)} met. "
                    "Red is the declared day-one state of a fully-declared board."
                ),
                "source_path": BOARD_CURRENT_KEY,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        ctx.record_metric(
            {
                "name": "board_rows_moved",
                "module": "crucible.board",
                "metric_type": "operational",
                "value": float(len(deltas)),
                "unit": "rows",
                "n_floor": 0,
                # BREACH only when the previous board could not be READ: "0 rows moved" would then
                # be a claim with no evidence, on the only surface that reports a VANISHED
                # declaration. A held pointer (a replay, a dry run) is deliberate. Either way the
                # reason says no comparison was made.
                "status": "OK" if previous_unreadable is None else "BREACH",
                # DELTAS, not absolute state, because a board that reads the same for weeks stops
                # being opened.
                "status_reason": (
                    f"the previous board could not be read ({previous_unreadable}), so no "
                    "comparison was possible. This is NOT a claim that nothing moved."
                    if previous_unreadable is not None
                    else f"no comparison was made: {pointer_reason}. This is NOT a claim "
                    "that nothing moved."
                    if not may_move
                    else "; ".join(d.describe() for d in deltas)
                    if deltas
                    else "no row changed state since the last board"
                ),
                "source_path": BOARD_CURRENT_KEY,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        # UNMEASURABLE is not UNMET: a row we could not READ says something about our access, not
        # about the system.
        ctx.record_metric(
            {
                "name": "board_rows_unmeasurable",
                "module": "crucible.board",
                "metric_type": "operational",
                "value": float(counts["UNMEASURABLE"]),
                "unit": "rows",
                "n_floor": 0,
                "status": "OK" if counts["UNMEASURABLE"] == 0 else "BREACH",
                "status_reason": (
                    f"{counts['UNMEASURABLE']} row(s) could not be read at all. Unlike "
                    "UNMET, this is a statement about our access rather than about the "
                    "system, and its objective is zero."
                ),
                "source_path": BOARD_CURRENT_KEY,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        # A plan §6.1 schedule row reading UNMET is a date already missed, so this is a BREACH,
        # unlike the other red rows (`alpha-engine-config-I9914`).
        schedule_rows = [r for r in board.rows if r.source == "schedule"]
        overdue = [r for r in schedule_rows if r.state == "UNMET"]
        ctx.record_metric(
            {
                "name": "schedule_milestones_overdue",
                "module": "crucible.board",
                "metric_type": "operational",
                "value": float(len(overdue)),
                "unit": "milestones",
                "n_floor": 0,
                "status": "OK" if not overdue else "BREACH",
                "status_reason": (
                    f"{len(overdue)} of {len(schedule_rows)} plan §6.1 milestone(s) are "
                    f"past their date without the phase they name reading MET: "
                    f"{', '.join(r.id for r in overdue)}"
                    if overdue
                    else f"no §6.1 milestone is overdue ({len(schedule_rows)} declared)"
                ),
                "source_path": BOARD_CURRENT_KEY,
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    run_job(
        "board",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=dry_run,
        run_mode=getattr(args, "run_mode", None),
    )
    return 0


def _read_previous_board(store: Store) -> tuple[dict[str, Any] | None, str | None]:
    """The last board filed. Returns `(document, unreadable_reason)`.

    "There is no previous board" and "there is one and I could not read it" are kept apart:
    the second must never be published as "no row changed state".
    """
    # absent → (None, None); unreadable or denied → (None, reason).
    read = read_store_document(store, BOARD_CURRENT_KEY)
    if read.absent:
        return None, None
    if read.problem is not None or read.document is None:
        return None, read.problem or f"{BOARD_CURRENT_KEY} read as absent mid-read"
    return read.document, None


def console_handler(args: argparse.Namespace) -> int:
    """Render the static page and its JSON from the manifests."""
    dry_run = bool(getattr(args, "dry_run", False))
    store = _store(args)

    def body(ctx: RunContext) -> None:
        page = build_page(store, now=dt.datetime.now(dt.UTC))
        # Each key `write_page` wrote gets ITS OWN schema version (`alpha-engine-config-I9825`).
        # `gates/ladder.json` is not here: `crucible gate --publish` writes it and this page only
        # reads it (`alpha-engine-config-I10575`).
        key_schema_versions = {
            CONSOLE_KEY: "console_page.v1",
            CONSOLE_JSON_KEY: "console_page.v1",
            PUBLIC_KEY: "public_page.v1",
            PUBLIC_JSON_KEY: "public_page.v1",
        }
        # The PUBLIC page is rendered by the same job from the same read of the store, so the two
        # pages cannot disagree (`alpha-engine-config-I10223`). They share no projection, see
        # `crucible.console.public`. A dry run prints the page's JSON.
        public = build_public_page(store, now=dt.datetime.now(dt.UTC))
        if dry_run:
            print(page.to_json().decode("utf-8"))
            print(public.to_json().decode("utf-8"))
        else:
            for key in (*write_page(store, page), *write_public_page(store, public)):
                ctx.record_output(
                    key, store.get_bytes(key), schema_version=key_schema_versions[key]
                )
        ctx.record_metric(
            {
                "name": "components_unreported",
                "module": "crucible.console",
                "metric_type": "operational",
                "value": float(page.unreported),
                "unit": "components",
                "n_floor": 0,
                # §8.4: the transparency-gap count's objective is ZERO.
                "status": "OK" if page.unreported == 0 else "BREACH",
                "status_reason": (
                    f"{page.unreported} of {page.population} component(s) render "
                    "UNREPORTED. The objective is zero (observability-policy §8.4)."
                ),
                "source_path": "console/index.json",
                "last_updated_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    run_job(
        "console",
        body,
        store=store,
        trading_day=args.trading_day,
        dry_run=bool(getattr(args, "dry_run", False)),
        run_mode=getattr(args, "run_mode", None),
    )
    return 0
