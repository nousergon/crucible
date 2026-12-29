"""Read whether this session's post-close finished cleanly, for
`.github/workflows/trader-pin.yml` (alpha-engine-config-I11545).

    uv run python scripts/trader_pin_guard.py

Brian's ruling: a queued trader pin is applied by "the next clean post-close".
This script answers the "clean post-close" half and nothing else; whether
anything is queued, and what to do about it, is `crucible release.pin_apply`'s,
which takes this reading as `--postclose`.

**The session** is the last CLOSED NYSE session, `crucible.calendar.
resolve_trading_day` — the same resolution every crucible job uses. The cron
fires at 02:45 UTC Tuesday-Saturday (22:45 EDT / 21:45 EST the previous New
York evening) and GitHub delivers it up to ~5 hours late (`components.yaml`,
`gate.close`), so every run lands after midnight UTC and often after midnight
New York time, and still belongs to the previous evening: the NOMINAL day is
the New York date of the run, less one day before noon. When that nominal day
was not a session (an NYSE holiday), this prints `skip` and the workflow does
nothing, green — the job's absence deadline is trading-calendar relative, so a
holiday owes no manifest.

**The post-close** is the trader's own day-end reconcile, `trader.reconcile`,
which the trading box runs at 16:45 New York time on the PINNED release
(crucible-trader `scripts/trader_reconcile.sh`) and files as
`runs/trader.reconcile/{session}/run.json`. Until 2026-12 the guard read the
`ne-postclose-reconcile-pipeline` state machine instead; that pipeline still
carried v1's end-of-day steps, which fail on most days because v2 trades the
same account, so it SUCCEEDED on 2 of the 14 sessions to 2026-12-23 and no
queued pin could apply.

**Clean** means: that manifest exists, conforms to its declared run-manifest
schema, names this job and this session, was a `live` run (never a replay), and
its status is `ok`. A failed reconcile, none filed, or one that does not meet
every one of those is `unclean`.

Reads the store named by `STORE_URI` (the workflow's own variable): lists
exactly one key and reads it. Writes `session=` and `postclose=` (`clean` / `unclean` /
`skip`) to `$GITHUB_OUTPUT` when set.

Exit 0 for every READING, including `unclean`. A non-zero exit means the
reading could not be taken at all (unset variable, unreadable manifest, store
refused), and the workflow fails naming it — "could not ask" never reads as
"not clean".
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from crucible.calendar import is_trading_day, resolve_trading_day
from crucible.documents import read_listed_document
from crucible.keys import manifest_key
from crucible.manifest import ManifestValidationError, validate
from crucible.store import Store

ET = ZoneInfo("America/New_York")

#: Before this New York wall time the run is a late delivery of the PREVIOUS
#: evening's cron. The cron is 02:45 UTC Tuesday-Saturday (22:45 EDT / 21:45
#: EST the evening before), and the measured delivery tail is ~5 hours, so
#: every legitimate run lands between 21:45 and ~03:50 New York time; noon
#: splits that band from nothing.
NOMINAL_DAY_ROLLOVER_ET = dt.time(12, 0)

STORE_URI_VAR = "STORE_URI"

#: The trader's day-end reconcile, as crucible-trader files it.
RECONCILE_JOB = "trader.reconcile"


class UnreadableReconcileError(RuntimeError):
    """The reconcile manifest exists but could not be read as a document."""


@dataclass(frozen=True)
class Reading:
    session: dt.date | None
    postclose: str  # "clean" | "unclean" | "skip"
    detail: str


def nominal_day(now: dt.datetime) -> dt.date:
    """The New York date whose evening cron this run is, late delivery included."""
    local = now.astimezone(ET)
    if local.time() < NOMINAL_DAY_ROLLOVER_ET:
        return local.date() - dt.timedelta(days=1)
    return local.date()


def read(now: dt.datetime, store: Store) -> Reading:
    """The guard's reading at ``now`` from ``store``."""
    if now.tzinfo is None:
        raise ValueError(f"{now!r} is naive; the guard reads New York wall time")
    nominal = nominal_day(now)
    session = resolve_trading_day(now)
    if not is_trading_day(nominal) or session != nominal:
        return Reading(
            None,
            "skip",
            f"{nominal.isoformat()} was not an NYSE session (last closed session "
            f"{session.isoformat()}): nothing is due tonight",
        )
    key = manifest_key(RECONCILE_JOB, session.isoformat())
    # Presence by LISTING the exact key, never a HEAD: this identity's list
    # grant is prefix-conditioned, so a HEAD on an absent key is a 403, not a
    # 404 (the same reason `crucible.release` lists the pin keys). That is why
    # this reads through `read_listed_document`, not `read_store_document`.
    if key not in set(store.list_keys(key)):
        return Reading(
            session,
            "unclean",
            f"no clean post-close for {session.isoformat()}: no {RECONCILE_JOB} manifest filed",
        )
    found = read_listed_document(store, key)
    if found.problem is not None or found.document is None:
        # The problem text can carry raw store or parser output; it stays out
        # of the Actions log.
        raise UnreadableReconcileError(f"{key} is filed but could not be read as a document")
    return _judge(session, found.document)


def _judge(session: dt.date, manifest: dict[str, object]) -> Reading:
    """Clean only for a conforming, live, ok manifest of this job and session."""
    day = session.isoformat()
    try:
        validate(manifest)
    except ManifestValidationError:
        return Reading(
            session, "unclean", f"{RECONCILE_JOB} for {day} does not conform to its schema"
        )
    if manifest.get("job") != RECONCILE_JOB or manifest.get("trading_day") != day:
        return Reading(
            session, "unclean", f"the manifest filed for {day} is not {RECONCILE_JOB} for {day}"
        )
    if manifest.get("run_mode") != "live":
        return Reading(session, "unclean", f"{RECONCILE_JOB} for {day} was not a live run")
    # A validated manifest's status is one of the schema's own values.
    status = str(manifest.get("status"))
    if status == "ok":
        return Reading(session, "clean", f"{RECONCILE_JOB} for {day} is ok")
    return Reading(
        session, "unclean", f"no clean post-close for {day}: {RECONCILE_JOB} status {status}"
    )


def main(
    argv: list[str] | None = None, *, now: dt.datetime | None = None, store: Store | None = None
) -> int:
    if argv:
        print(f"usage: {sys.argv[0]} (takes no arguments; got {argv})", file=sys.stderr)
        return 2
    if store is None:
        uri = os.environ.get(STORE_URI_VAR, "").strip()
        if not uri:
            print(f"::error::{STORE_URI_VAR} is unset; the guard cannot read the reconcile")
            return 1
        from crucible.store import open_store  # noqa: PLC0415 - only the live path opens a store

        try:
            store = open_store(uri)
        except Exception as exc:  # noqa: BLE001 - reported by class only, never its text
            print(f"::error::the guard could not open the store ({type(exc).__name__})")
            return 1
    try:
        reading = read(now or dt.datetime.now(dt.UTC), store)
    except UnreadableReconcileError as exc:
        print(f"::error::{exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - reported by class only, never its text
        print(f"::error::the guard could not read the store ({type(exc).__name__})")
        return 1
    print(f"trader-pin guard: {reading.postclose}: {reading.detail}")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"session={reading.session.isoformat() if reading.session else ''}\n")
            handle.write(f"postclose={reading.postclose}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
