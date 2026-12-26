"""A past day of production, replayed with other code in an empty folder.

    python -m crucible.replay_gate --source URI --release SHA --folder DIR [--weekly]

Without `--weekly` it stands before every release and takes the newest served day.
With it, it is Friday's trial of Saturday's weekly run and takes the newest one.

The folder is seeded with what the jobs read but cannot make themselves. Then the
code under test runs that day's jobs as they ran in production: `data.daily` and,
with simulated fills, the trader's session; or `weekly`. Production is opened
read-only, and there is no broker. The verdict is :func:`judge`'s or
:func:`judge_weekly`'s; an exit code of 0 is not enough, because a session without
a feed, or with simulated fills off, also ends `ok`.

This says that a release starts, reads today's data shapes and trades a past
day. It does not say that the release is a good one.

The jobs' own output holds what a public log must not show, so it goes to
`replay.log` in the folder. The verdict names only checks and numbers. For the
rest, run the same command with read access to the store.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from crucible.config import store_from_uri
from crucible.documents import load_document_bytes
from crucible.explain import verify_money_path_chain
from crucible.keys import (
    EXPERIMENTS_ROOT,
    RUNS_ROOT,
    champion_key,
    cross_section_key,
    declared_universe_key,
    manifest_key,
    money_path_claim_key,
    predictions_key,
    runs_prefix,
)
from crucible.store import (
    READ_THROUGH_BEFORE_ENV,
    READ_THROUGH_URI_ENV,
    LocalStore,
    Store,
    read_only,
)
from crucible.weekly import ARC_JOB

SLOTS = ("u", "r", "m", "s")
#: Copied whole: what the jobs read but cannot make for themselves in an empty folder.
WHOLE = ("arms/", "strategy/current/", "scores/")
#: The jobs whose run records can carry a link of the money-path chain.
CHAINED = (
    "promote",
    "serve.daily",
    "experiment.run",
    "trader.session",
    "trader.reconcile",
    "migrate.history",
)
#: The first record of one of these for the replayed day (or later) ends the copied chain.
DAY_WRITERS = ("serve.daily", "experiment.run", "promote")
#: Unchanged code gave 0.99998 on 2026-12-24, and one feature with its sign flipped 0.949.
MIN_RANK_CORRELATION = 0.99
#: Of one arm's scores. The week of 2026-12-18 gave 0.964 or more: ownership filings that
#: arrived 40 minutes after production's own run are in the replay.
MIN_WEEKLY_RANK_CORRELATION = 0.9
#: A fraction that became a percentage is 100 times as wide; restated prices change it little.
MAX_SPREAD_RATIO = 2
#: Far above any order, so that no order is cut.
NO_CAP_USD = "1e12"
STEP_TIMEOUT_S = 20 * 60
WEEKLY_TIMEOUT_S = 3 * 60 * 60  # production needs 85 minutes; the sign-in lasts four hours
#: The trader's module is imported by its own scripts and does nothing under `-m`.
RUN_THE_SESSION = "from crucible_trader.daily_session import main; raise SystemExit(main())"
DAILY_STEPS = {
    "data.daily": ["-m", "crucible.cli", "data.daily", "--then-serve"],
    "trader.session": ["-c", RUN_THE_SESSION],
}
WEEKLY_STEPS = {ARC_JOB: ["-m", "crucible.cli", ARC_JOB]}


type Record = dict[str, Any]  # pyright: ignore[reportExplicitAny]  # each job's document has its own model


class ReplayRefusedError(RuntimeError):
    """No day can be replayed from this store, so nothing is known about the release."""


def _write(root: Path, key: str, content: bytes) -> None:
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _copy(source: Store, key: str, root: Path) -> None:
    """One document into the folder, as a plain file: nothing here can write to a store."""
    _write(root, key, source.get_bytes(key))


def _fetch[T](keys: Iterable[str], one: Callable[[str], T]) -> list[T]:
    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(one, keys))


def _document(store: Store, key: str) -> Record:
    return load_document_bytes(key, store.get_bytes(key))


def newest_served_day(source: Store) -> str:
    """The last day on which production's session served the day's own feed."""
    keys = [k for k in source.list_keys(runs_prefix("trader.session")) if k.count("/") == 3]
    for key in sorted((k for k in keys if k.endswith("/run.json")), reverse=True):
        day = key.split("/")[2]
        record = _document(source, key)
        if record["status"] == "ok" and _metric(record, "trader_session_served") == 1:
            if source.exists(predictions_key(day)):
                return day
    raise ReplayRefusedError("production has no served day")


def newest_weekly_day(source: Store) -> str:
    """The trading day of production's last weekly run that ended ok."""
    days = {k.split("/")[2] for k in source.list_keys(runs_prefix(ARC_JOB))}
    for day in sorted(days, reverse=True):
        if source.exists(manifest_key(ARC_JOB, day)):
            if _document(source, manifest_key(ARC_JOB, day))["status"] == "ok":
                return day
    raise ReplayRefusedError("production has no weekly run that ended ok")


def _chain_before(source: Store, day: str) -> list[tuple[str, Record]]:
    """The money-path records written before the replayed day's own, oldest first."""
    keys = [k for job in CHAINED for k in source.list_keys(runs_prefix(job))]
    runs = [k for k in keys if k.endswith("/run.json")]
    records = zip(runs, _fetch(runs, lambda key: _document(source, key)), strict=True)
    linked = [(key, record) for key, record in records if record.get("money_path_link")]
    linked.sort(key=lambda r: r[1]["money_path_link"]["index"])
    for position, (_, record) in enumerate(linked):
        if record["job"] in DAY_WRITERS and record["trading_day"] >= day:
            return linked[:position]
    return linked


def seed(source: Store, root: Path, day: str) -> None:
    """Give the empty folder ``root`` the state production had on the morning of ``day``."""
    chain = _chain_before(source, day)
    held = {key for key, _ in chain}
    for key in map(champion_key, SLOTS):
        # The champion may have moved since. That day's is the newest one with a held record.
        versions = source.versions(key)
        pointer = next((v for v in versions if json.loads(v)["manifest_key"] in held), None)
        if pointer is None:
            raise ReplayRefusedError(f"no champion of {day} is known: {key}")
        _write(root, key, pointer)
    keys = [*held]
    claims = [money_path_claim_key(r["money_path_link"]["index"]) for _, r in chain]
    keys += [claim for claim in claims if source.exists(claim)]  # older records have none
    keys += [k for prefix in WHOLE for k in source.list_keys(prefix)]
    _fetch(keys, lambda key: _copy(source, key, root))
    if verify_money_path_chain(LocalStore(root)).status != "ok":
        raise ReplayRefusedError("the copied money-path chain does not verify")


def run(
    folder: Path, day: str, *, source: str, universe: Path, release: str, weekly: bool = False
) -> dict[str, int]:
    """Run the day's jobs as production does; their exit codes."""
    env = os.environ | {
        "CRUCIBLE_STORE": str(folder / "store"),
        "CRUCIBLE_TRADER_STORE_URI": (folder / "store").resolve().as_uri(),
        READ_THROUGH_URI_ENV: source,
        READ_THROUGH_BEFORE_ENV: day,
        "CRUCIBLE_UNIVERSE_URI": str(universe),
        "CRUCIBLE_CODE_SHA": release,
        "CRUCIBLE_RELEASE_SHA": release,
        "CRUCIBLE_RUN_MODE": "replay",
        "NE_ENV": "staging",
        "CRUCIBLE_TRADER_SIMULATED_FILLS": "on",
        "CRUCIBLE_TRADER_MAX_ORDER_NOTIONAL_USD": NO_CAP_USD,
        "CRUCIBLE_TRADER_MAX_SESSION_NOTIONAL_USD": NO_CAP_USD,
        "CRUCIBLE_MORNING_TELEGRAM_DESTINATION": "console_only",
    }
    steps = WEEKLY_STEPS if weekly else DAILY_STEPS
    codes: dict[str, int] = {}
    with (folder / "replay.log").open("wb") as log:
        for name, step in steps.items():
            command = [sys.executable, *step, "--date", day, "--run-mode", "replay"]
            codes[name] = subprocess.run(
                command,
                env=env,
                stdout=log,
                stderr=log,
                timeout=WEEKLY_TIMEOUT_S if weekly else STEP_TIMEOUT_S,
                check=False,
            ).returncode
    return codes


def _metric(record: Record, name: str) -> float | None:
    return next((m["value"] for m in record["metrics"] if m["name"] == name), None)


def _rank_correlation(ours: dict[str, float], theirs: dict[str, float]) -> float:
    """0 when names are missing, or when the numbers have another size: orders depend on it."""
    names = sorted(ours.keys() & theirs.keys())
    if len(names) < 0.95 * len(theirs):
        return 0.0
    values = [np.array([side[n] for n in names]) for side in (ours, theirs)]
    spread, expected = (float(side.std()) for side in values)
    if not expected / MAX_SPREAD_RATIO <= spread <= expected * MAX_SPREAD_RATIO:
        return 0.0
    ranks = [np.argsort(np.argsort(side)) for side in values]
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


def judge(source: Store, target: Store, day: str) -> dict[str, bool]:
    """Each check of the replayed day and whether it holds."""
    keys = [k for k in target.list_keys(RUNS_ROOT) if f"/{day}/" in k and k.endswith("/run.json")]
    records = [_document(target, key) for key in keys]
    ran = {r["job"] for r in records}
    checks = {
        "every stage ran and ended ok": ran >= {"data.daily", "serve.daily", "trader.session"}
        and all(r["status"] == "ok" for r in records)
    }
    session = [r for r in records if r["job"] == "trader.session"]
    checks["the session served the replayed day"] = any(
        _metric(r, "trader_session_served") == 1 and r["trading_day"] == day for r in session
    )
    checks["at least one simulated fill"] = any(
        (_metric(r, "trader_session_simulated_fills") or 0) >= 1 for r in session
    )
    key = predictions_key(day)
    correlation = 0.0
    if target.exists(key):
        ours, theirs = (_document(s, key)["predicted_alpha"] for s in (target, source))
        correlation = _rank_correlation(ours, theirs)
    checks[f"rank correlation with production {correlation:.5f}"] = (
        correlation >= MIN_RANK_CORRELATION
    )
    return checks


def _scores(store: Store, key: str) -> dict[str, float]:
    if not store.exists(key):
        return {}
    ranks: list[Record] = _document(store, key)["ranks"]
    return {row["ticker"]: row["score"] for row in ranks if row["score"] is not None}


def judge_weekly(source: Store, target: Store, day: str) -> dict[str, bool]:
    """Each check of the replayed weekly run. No arm is named: the log is public."""
    record = manifest_key(ARC_JOB, day)
    ended_ok = target.exists(record) and _document(target, record)["status"] == "ok"
    arms = {k.split("/")[1].replace("~", ":") for k in source.list_keys(EXPERIMENTS_ROOT)}
    scored = [k for k in (cross_section_key(arm, day) for arm in arms) if source.exists(k)]
    pairs = _fetch(
        scored, lambda key: _rank_correlation(_scores(target, key), _scores(source, key))
    )
    held = sum(value >= MIN_WEEKLY_RANK_CORRELATION for value in pairs)
    lowest = min(pairs, default=0.0)
    return {
        "every stage ended ok": ended_ok,
        f"{held} of {len(pairs)} arms scored as in production, lowest rank correlation "
        f"{lowest:.5f}": 0 < held == len(pairs),
    }


def _replay(args: argparse.Namespace) -> int:
    source = read_only(store_from_uri(args.source), reason="a replay only reads production")
    day = (newest_weekly_day if args.weekly else newest_served_day)(source)
    seed(source, args.folder / "store", day)
    universe = args.folder / "universe.json"  # the names production declared that day
    declared = _document(source, declared_universe_key(day))
    universe.write_text(json.dumps({"tickers": declared["symbols"]}))
    codes = run(
        args.folder,
        day,
        source=args.source,
        universe=universe,
        release=args.release,
        weekly=args.weekly,
    )
    checks = {f"{job} exited 0": code == 0 for job, code in codes.items()}
    verdict = judge_weekly if args.weekly else judge
    checks |= verdict(source, LocalStore(args.folder / "store"), day)
    print(json.dumps({"release": args.release, "day": day, "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m crucible.replay_gate")
    parser.add_argument("--source", required=True, help="production's store; opened read-only")
    parser.add_argument("--release", required=True, help="the installed release's commit")
    parser.add_argument("--folder", type=Path, required=True, help="a folder that is not there yet")
    parser.add_argument("--weekly", action="store_true", help="replay the newest weekly run")
    args = parser.parse_args(argv)
    args.folder.mkdir(parents=True)
    try:
        return _replay(args)
    except ReplayRefusedError as exc:
        print(exc)
    except Exception as exc:  # noqa: BLE001 - the log is public, and a store's error names keys
        (args.folder / "error.log").write_text(traceback.format_exc())
        print(f"the replay itself failed: {type(exc).__name__}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
