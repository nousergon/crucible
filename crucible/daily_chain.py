"""The daily chain: `data.daily`, then `serve.daily` m, u, s, one writer at a time
(`alpha-engine-config-I12020`).

These jobs run when their input LANDS: the collection's success event dispatches `data.daily
--skip-if-ok --then-serve`, and the fixed-time schedules are backstops. One session therefore has
several starters, which is safe only with two rules:

* **Never redo a day that is done** (:func:`already_ok`). With `--skip-if-ok`, a run whose day
  already has an `ok` manifest at its canonical key writes only a no-op manifest of its own,
  discriminated by the calendar day so it cannot overwrite the real one. A `failed` or absent
  manifest is NOT done.
* **One writer at a time** (:func:`daily_chain_lock`). Every `data.daily` and `serve.daily` run
  decides and writes inside one fleet-wide lease, so two runs cannot both read "not done yet".

:func:`run_serve_chain` re-enters `crucible.cli.main` once per slot, in the order the slots read
each other.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass

from crucible.documents import UnreadableDocumentError, load_store_document
from crucible.keys import DAILY_CHAIN_LOCK_KEY
from crucible.store import ETAG_ABSENT, PointerConflictError, Store

__all__ = [
    "DAILY_CHAIN_LOCK_SCHEMA_VERSION",
    "DAILY_CHAIN_SERVE_ORDER",
    "LOCK_LEASE",
    "LOCK_WAIT",
    "DailyChainLockLost",
    "DailyChainLockTimeout",
    "already_ok",
    "daily_chain_lock",
    "run_serve_chain",
]

#: The lease document's declared shape.
DAILY_CHAIN_LOCK_SCHEMA_VERSION = "daily_chain_lock.v1"

#: How long a lease lives without a heartbeat. The holder renews it every third of this, so a live
#: run never loses it and a dead box frees it within this bound. Measured runs take under 3 minutes.
LOCK_LEASE = dt.timedelta(minutes=15)

#: How long a run waits for the lease before it fails loud. Longer than :data:`LOCK_LEASE`, so a
#: dead holder's lease expires inside one wait, and long enough for a whole chain ahead of it.
LOCK_WAIT = dt.timedelta(minutes=40)

#: Seconds between attempts while the lease is held by someone else.
LOCK_POLL_S = 20.0

_RENEW_FRACTION = 3

#: The order `--then-serve` runs the slots in: S reads M's predictions and U's cut. Not taken from
#: `crucible.slots.daily_servers()`, whose order means nothing; :func:`run_serve_chain` asserts that
#: the two name the same slots.
DAILY_CHAIN_SERVE_ORDER: tuple[str, ...] = ("m", "u", "s")

_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class DailyChainLockTimeout(RuntimeError):
    """The lease stayed held by another run for the whole wait.

    Raised before `run_job`, so there is no manifest: the box exits non-zero, and
    `crucible.alerts.evaluate_dispatch_absence` grades the missing one. Never a skip, which would
    read as a day that was served.
    """


class DailyChainLockLost(RuntimeError):
    """The lease was taken over while this run held it, so another writer may have overlapped. Only
    possible if renewals stopped for a whole :data:`LOCK_LEASE`. Raised after the job body, so
    its manifest stands.
    """


def _utc(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).strftime(_FORMAT)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def default_holder(job: str) -> str:
    """A holder name an operator can find a box by: job, host, pid, nonce."""
    return f"{job}@{socket.gethostname()}:{os.getpid()}:{os.urandom(4).hex()}"


def _read_lease(
    store: Store, key: str = DAILY_CHAIN_LOCK_KEY
) -> tuple[str, dict[str, object] | None]:
    """``(token, document)`` at the lease key; ``(ETAG_ABSENT, None)`` if absent. A document that
    does not parse is ``{}``, which has no expiry and so counts as EXPIRED: a corrupt lease must
    not block every run forever.
    """
    token = store.etag(key)
    if token == ETAG_ABSENT:
        return token, None
    try:
        return token, load_store_document(store, key)
    except (KeyError, UnreadableDocumentError):
        return token, {}


def _is_free(document: dict[str, object] | None, now: dt.datetime) -> bool:
    if document is None or document.get("released_utc"):
        return True
    try:
        expires = dt.datetime.strptime(str(document["expires_utc"]), _FORMAT).replace(tzinfo=dt.UTC)
    except (KeyError, ValueError):
        return True
    return now >= expires


def _lease_body(
    *,
    holder: str,
    job: str,
    trading_day: str,
    acquired: dt.datetime,
    now: dt.datetime,
    lease: dt.timedelta,
) -> bytes:
    return json.dumps(
        {
            "schema_version": DAILY_CHAIN_LOCK_SCHEMA_VERSION,
            "holder": holder,
            "job": job,
            "trading_day": trading_day,
            "acquired_utc": _utc(acquired),
            "expires_utc": _utc(now + lease),
            "released_utc": None,
        },
        indent=2,
        sort_keys=True,
    ).encode("utf-8")


@contextlib.contextmanager
def daily_chain_lock(
    store: Store,
    *,
    job: str,
    trading_day: str,
    holder: str | None = None,
    lease: dt.timedelta = LOCK_LEASE,
    wait: dt.timedelta = LOCK_WAIT,
    poll_s: float = LOCK_POLL_S,
    clock: Callable[[], dt.datetime] = _now,
    sleep: Callable[[float], None] = time.sleep,
    key: str = DAILY_CHAIN_LOCK_KEY,
) -> Generator[str]:
    """Hold the fleet-wide daily-chain lease for the body of the ``with``. Yields the holder name.

    ``key`` names the lease. The weekly arc uses the same mechanism under its own key
    (`crucible.keys.WEEKLY_ARC_LOCK_KEY`), so a long arc never holds up a serve chain.

    Acquire is a compare-and-swap on the key's version: create it when absent, replace it when
    released or expired. One of two racing runs lands; the loser re-reads and waits.

    A daemon thread renews the lease every ``lease / 3``. Release is a compare-and-swap on the
    holder's own last version, so a run cannot release a lease somebody else now holds.
    """
    holder = holder or default_holder(job)
    deadline = clock() + wait
    acquired = clock()
    while True:
        token, document = _read_lease(store, key)
        now = clock()
        if _is_free(document, now):
            acquired = now
            body = _lease_body(
                holder=holder,
                job=job,
                trading_day=trading_day,
                acquired=acquired,
                now=now,
                lease=lease,
            )
            try:
                token = store.compare_and_swap(key, token, body)
            except PointerConflictError:
                continue
            break
        if now >= deadline:
            raise DailyChainLockTimeout(
                f"{job} for {trading_day} waited {wait} for the daily-chain lease "
                f"({key}) and it is still held by "
                f"{(document or {}).get('holder')!r} for {(document or {}).get('job')!r} "
                f"until {(document or {}).get('expires_utc')!r}. No manifest was written; "
                "re-dispatch once the holder has finished."
            )
        sleep(poll_s)

    @dataclass
    class _LeaseState:
        token: str
        lost: str | None

    state = _LeaseState(token=token, lost=None)
    guard = threading.Lock()
    stop = threading.Event()

    def _renew() -> None:
        while not stop.wait(lease.total_seconds() / _RENEW_FRACTION):
            with guard:
                if state.lost:
                    return
                body = _lease_body(
                    holder=holder,
                    job=job,
                    trading_day=trading_day,
                    acquired=acquired,
                    now=clock(),
                    lease=lease,
                )
                try:
                    state.token = store.compare_and_swap(key, state.token, body)
                except PointerConflictError as exc:
                    state.lost = str(exc)
                    print(f"daily-chain lease LOST by {holder}: {exc}", file=sys.stderr)
                    return
                except Exception as exc:  # noqa: BLE001 - reported, retried next beat
                    print(
                        f"daily-chain lease renewal by {holder} failed, retrying: {exc}",
                        file=sys.stderr,
                    )

    renewer = threading.Thread(target=_renew, name="daily-chain-lease", daemon=True)
    renewer.start()
    failed = False
    try:
        yield holder
    except BaseException:
        failed = True
        raise
    finally:
        stop.set()
        renewer.join()
        with guard:
            lost = state.lost
            if not lost:
                released = json.loads(
                    _lease_body(
                        holder=holder,
                        job=job,
                        trading_day=trading_day,
                        acquired=acquired,
                        now=clock(),
                        lease=lease,
                    )
                )
                released["released_utc"] = _utc(clock())
                try:
                    store.compare_and_swap(
                        key,
                        state.token,
                        json.dumps(released, indent=2, sort_keys=True).encode("utf-8"),
                    )
                except PointerConflictError as exc:
                    lost = str(exc)
        if lost and not failed:
            raise DailyChainLockLost(
                f"{job} for {trading_day} lost the daily-chain lease ({key}) "
                f"while it held it, so another writer may have overlapped it: {lost}"
            )


def already_ok(
    store: Store, job: str, trading_day: str, *, discriminator: str | None = None
) -> bool:
    """Whether ``job``'s canonical manifest for ``trading_day`` is a valid `ok`. Absent, `failed`,
    unreadable or non-conforming all read as NOT done, so the job runs: a rerun is safe, a wrong
    skip is not.
    """
    from crucible.manifest import read_manifest  # noqa: PLC0415 - manifest imports keys only

    try:
        document = read_manifest(store, job, trading_day, discriminator=discriminator)
    except Exception:  # noqa: BLE001 - every unreadable shape means "not done"; see docstring
        return False
    return document.get("status") == "ok"


def run_serve_chain(
    trading_day: dt.date,
    *,
    store: str | None,
    run_mode: str | None,
    dry_run: bool = False,
    main: Callable[[list[str]], int] | None = None,
    servers: Mapping[str, object] | None = None,
) -> dict[str, int]:
    """Run `serve.daily --skip-if-ok` for every slot, in :data:`DAILY_CHAIN_SERVE_ORDER`.

    Every slot runs even if an earlier one failed, and files its own manifest. Returns ``{slot:
    exit code}``; a stage that RAISED is recorded as 1 after its traceback is printed, and the
    caller turns any non-zero into its own.

    ``--date`` is passed explicitly, so a chain that straddles a session close cannot serve one
    day and compile another.
    """
    if main is None:
        from crucible.cli import main as cli_main  # noqa: PLC0415 - cli imports this module

        main = cli_main
    if servers is None:
        from crucible.slots import daily_servers  # noqa: PLC0415

        servers = daily_servers()
    if set(servers) != set(DAILY_CHAIN_SERVE_ORDER):
        raise RuntimeError(
            f"the daily chain serves {list(DAILY_CHAIN_SERVE_ORDER)} but "
            f"`crucible.slots.daily_servers()` reads {sorted(servers)}; declare the new "
            "slot's place in DAILY_CHAIN_SERVE_ORDER rather than leave it unserved."
        )
    codes: dict[str, int] = {}
    for slot in DAILY_CHAIN_SERVE_ORDER:
        argv = ["serve.daily", "--slot", slot, "--date", trading_day.isoformat(), "--skip-if-ok"]
        if run_mode:
            argv += ["--run-mode", run_mode]
        if store:
            argv += ["--store", store]
        if dry_run:
            argv.append("--dry-run")
        try:
            codes[slot] = int(main(argv))
        except SystemExit as exc:
            codes[slot] = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else 1
        except Exception:  # noqa: BLE001 - printed here, surfaced as the caller's exit
            import traceback  # noqa: PLC0415

            traceback.print_exc()
            codes[slot] = 1
    return codes
