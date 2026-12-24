"""Wake the fixer when an alert says today's trading is in trouble."""

import datetime as dt
import hashlib
import re
from collections.abc import Mapping
from typing import TypedDict

from crucible.dispatcher.aws import ListedObject
from crucible.dispatcher.context import NEW_YORK_OFFSET, Context
from crucible.dispatcher.contract import SYSTEM, TRADING_JOBS, TRADING_WAKE_ROOT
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
#: The watchdog unit's words that a fault is over, and a pattern of the faults they end. A session
#: that runs may still place nothing: only an order ends a day without orders.
RECOVERIES = {
    "session running again": "session-(?!no-orders)",
    "order book available": "book-missing",
    "order sent": "session-no-orders",
}
#: How the fixer's own reports begin.
FIXER_REPORTS = ("Handled:", "Needs you:")
FAILED_CHECK_MARK = "\u274c"

#: Wakes per New York day, those for one fault, and how long a further alert joins the wake already
#: at work.
WAKE_LIMIT = 3
FAULT_LIMIT = 2
FOLD_WINDOW = dt.timedelta(hours=1)
#: How the names of a day's markers begin: a wake, numbered, and the end of a fault.
WAKE = "wake-"
CLEAR = "clear-"


class Alert(TypedDict, total=False):
    """The parts of a `nousergon.alert.v1` event that say what happened."""

    occurred_at: str | None
    source: str | None
    alert_class: str | None
    body: str | None
    delivery_tier: str | None
    channels: dict[str, bool | None] | None


def wake_for_trading_fault(context: Context, alert: Alert, sent_at: str) -> dict[str, object]:
    """Wake the fixer for a fault, or add the fault to the wake already at work.

    A fault that is back after the wait, with no word that it was over, wakes the fixer once more.
    After that, or when the day's wakes are used up, a person is told. Each fault leaves a marker,
    woken or not: the fixer reads there what the day brought.
    """
    fault, ended = trading_fault(alert), _ended_faults(alert)
    if (fault is None and ended is None) or not context.settings.sf_watch_router_function:
        why = f"{fault or ended}, no router here" if fault or ended else "not a trading fault"
        print(f"alert not woken: {why}")
        return {"woken": False, "kind": fault}

    occurred = dt.datetime.fromisoformat(alert.get("occurred_at") or sent_at)
    day = (occurred.astimezone(dt.UTC) + NEW_YORK_OFFSET).date().isoformat()
    now = context.now()
    folder = f"{TRADING_WAKE_ROOT}{day}/"
    if fault is None:
        context.write_document(f"{folder}{CLEAR}{now:%H%M%S%f}.json", {"day": day, "ended": ended})
        print(f"trading faults {ended} on {day}: over")
        return {"woken": False, "kind": None, "ended": ended}
    identity = f"{day}|{fault}|{occurred.isoformat()}"
    dispatch_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    body = alert.get("body") or ""
    marker = {
        "schema": "trading_fault_wake.v1",
        "day": day,
        "kind": fault,
        "woke": False,
        "dispatch_id": dispatch_id,
        "source": alert.get("source"),
        "alert_class": alert.get("alert_class"),
        "occurred_at": occurred.isoformat(),
        "head": body[:600],
    }
    earlier = context.listed(folder)
    wakes = [item for item in earlier if item["Key"].startswith(folder + WAKE)]
    waited = all(now - item["LastModified"] >= FOLD_WINDOW for item in wakes)
    spent = len(wakes) >= WAKE_LIMIT or _wakes_for(context, fault, folder, earlier) >= FAULT_LIMIT
    claim = f"{folder}{WAKE}{len(wakes) + 1}.json"
    # The claim takes the turn: of alerts that arrive together, one wakes the fixer.
    if spent or not waited or not context.created_document(claim, marker):
        name = fault.replace(":", "-")
        context.write_document(f"{folder}fold-{now:%H%M%S}-{name}.json", marker)
        print(f"trading fault {fault} on {day}: folded ({len(wakes)} wake(s) today)")
        unheard = spent and waited and not _reached_a_person(alert)
        if unheard and context.created_document(f"{folder}page-{name}.json", marker):
            _page(context, fault, day, body)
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
    # After the wake: one that failed must not count as a repair that did not hold.
    context.write_document(claim, marker | {"woke": True})
    print(f"trading fault {fault} on {day}: sf-watch woken ({dispatch_id})")
    return {"woken": True, "kind": fault, "day": day, "dispatch_id": dispatch_id}


def _wakes_for(context: Context, fault: str, folder: str, earlier: list[ListedObject]) -> int:
    """How often the fixer was woken for this fault today since the fault was last over."""
    wakes = 0
    for item in sorted(earlier, key=lambda item: item["LastModified"]):
        name = item["Key"].removeprefix(folder)
        if name.startswith(WAKE):
            marker = context.read_document(item["Key"])
            wakes += marker["kind"] == fault and marker["woke"] is True
        elif name.startswith(CLEAR):
            ended = str(context.read_document(item["Key"])["ended"])
            wakes = 0 if re.match(ended, fault) else wakes
    return wakes


def _reached_a_person(alert: Alert) -> bool:
    """Whether the alert itself went to the chat or the pages topic, not only to a record."""
    channels = alert.get("channels") or {}
    return alert.get("delivery_tier") != "tracked-only" and any(channels.values())


def _page(context: Context, fault: str, day: str, body: str) -> None:
    context.topics.publish(
        TopicArn=context.settings.pages_topic_arn,
        Subject=f"{SYSTEM} trading fault {fault} needs a person",
        Message=f"{fault} on {day}: the fixer is not woken for it again today.\n\n{body}",
    )
    print(f"trading fault {fault} on {day}: paged")


def _ended_faults(alert: Alert) -> str | None:
    """The pattern of the faults the watchdog's unit reports as over, or nothing."""
    if not (alert.get("source") or "").endswith("v2-session-watchdog"):
        return None
    return _named_fault(_first_line(alert.get("body") or ""), RECOVERIES)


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
