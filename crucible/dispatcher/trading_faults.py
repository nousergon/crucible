"""Wake the fixer when an alert says today's trading is in trouble."""

import datetime as dt
import hashlib
from collections.abc import Mapping
from typing import TypedDict

from crucible.dispatcher.context import Context
from crucible.dispatcher.contract import TRADING_JOBS, TRADING_WAKE_ROOT
from crucible.dispatcher.fixer import MAX_DETAIL, wake_fixer

#: The words of an alert that make it a fault, and the fault's short name. First match wins.
SESSION_FAULTS = {
    "HELD": "session-held",
    "RUN RECORD UNREADABLE": "session-record-unreadable",
    "NO RUN RECORD": "session-no-run-record",
    "RUN FAILED": "session-run-failed",
    "NO ORDERS PLACED": "session-no-orders",
    "fill details unreadable": "session-fills-unreadable",
}
WATCHDOG_FAULTS = {
    "restarted by the watchdog": "session-restarted",
    "session held": "session-held",
    "out of restarts": "session-down",
    "not restarted": "session-not-restarted",
}
UNIT_FAULTS = {
    "trader-session": "session-failed",
    "trader-reconcile": "reconcile-failed",
    "trader-serve": "serve-failed",
}
#: How the fixer's own reports begin.
FIXER_REPORTS = ("Handled:", "Needs you:")
FAILED_CHECK_MARK = "\u274c"

#: Wakes per New York day, and how long a further fault joins the wake already at work.
WAKE_LIMIT = 3
FOLD_WINDOW = dt.timedelta(hours=2)
#: New York's winter offset. In summer it is a day behind only while no session runs.
NEW_YORK_OFFSET = dt.timedelta(hours=-5)


class Alert(TypedDict, total=False):
    """The parts of a `nousergon.alert.v1` event that say what happened."""

    occurred_at: str | None
    source: str | None
    alert_class: str | None
    body: str | None


def wake_for_trading_fault(context: Context, alert: Alert, sent_at: str) -> dict[str, object]:
    """Wake the fixer for a fault, or add the fault to the wake already at work.

    Each fault leaves a marker, woken or not: the fixer reads there what the day brought.
    """
    fault = trading_fault(alert)
    if fault is None or not context.settings.sf_watch_router_function:
        why = "not a trading fault" if fault is None else f"{fault}, no router here"
        print(f"alert not woken: {why}")
        return {"woken": False, "kind": fault}

    occurred = dt.datetime.fromisoformat(alert.get("occurred_at") or sent_at)
    day = (occurred.astimezone(dt.UTC) + NEW_YORK_OFFSET).date().isoformat()
    now = context.now()
    wakes = [item["LastModified"] for item in context.listed(f"{TRADING_WAKE_ROOT}{day}/wake-")]
    wake = len(wakes) < WAKE_LIMIT and all(now - earlier >= FOLD_WINDOW for earlier in wakes)
    identity = f"{day}|{fault}|{occurred.isoformat()}"
    dispatch_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    body = alert.get("body") or ""
    marker = {
        "schema": "trading_fault_wake.v1",
        "day": day,
        "kind": fault,
        "woke": wake,
        "dispatch_id": dispatch_id,
        "source": alert.get("source"),
        "alert_class": alert.get("alert_class"),
        "occurred_at": occurred.isoformat(),
        "head": body[:600],
    }
    name = f"{'wake' if wake else 'fold'}-{now:%H%M%S}-{fault.replace(':', '-')}.json"
    context.write_document(f"{TRADING_WAKE_ROOT}{day}/{name}", marker)
    if not wake:
        print(f"trading fault {fault} on {day}: folded ({len(wakes)} wake(s) today)")
        return {"woken": False, "kind": fault, "folded": True}
    wake_fixer(
        context,
        "trading",
        dispatch_id=dispatch_id,
        run_date=day,
        failed_state=fault,
        cause=f"{fault}: {_first_line(body)[:300]}",
        detail=body[:MAX_DETAIL],
    )
    print(f"trading fault {fault} on {day}: sf-watch woken ({dispatch_id})")
    return {"woken": True, "kind": fault, "day": day, "dispatch_id": dispatch_id}


def trading_fault(alert: Alert) -> str | None:
    """The fault an alert names, or nothing when it is news, a report or another job's page."""
    body, source = alert.get("body") or "", alert.get("source") or ""
    if body.lstrip().startswith(FIXER_REPORTS):
        return None
    if source.endswith("v2-market-alert"):
        return _failed_market_check(body)
    if source.endswith("v2-session-watchdog"):
        return _named_fault(_first_line(body), WATCHDOG_FAULTS)
    if alert.get("alert_class") == "executor_trader_unit_failed" or source.endswith(
        "trader_unit_failed.py"
    ):
        return _named_fault(_first_line(body), UNIT_FAULTS) or "trader-unit-failed"
    if source in ("crucible-v2/failure", "crucible-v2/absence"):
        job = next((job for job in TRADING_JOBS if job in body[:400]), None)
        return f"{source.rsplit('/', 1)[1]}:{job}" if job else None
    line = next((line for line in body.splitlines() if "v2 session " in line), "")
    return _named_fault(line, SESSION_FAULTS)


def _failed_market_check(body: str) -> str | None:
    failed = [line.lower() for line in body.splitlines() if line.startswith(FAILED_CHECK_MARK)]
    if not failed:
        return None
    return (
        "book-missing" if any("order book" in line for line in failed) else "session-check-failed"
    )


def _named_fault(text: str, faults: Mapping[str, str]) -> str | None:
    return next((fault for words, fault in faults.items() if words in text), None)


def _first_line(body: str) -> str:
    return body.split("\n", 1)[0]
