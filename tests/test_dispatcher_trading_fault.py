"""An alert that trading is in trouble wakes the fixer; every other alert leaves it alone."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from botocore.exceptions import ClientError

NOON = dt.datetime(2026, 12, 9, 17, 0, tzinfo=dt.UTC)
HELD = "*v2 session 2026-12-09: HELD, NO ORDERS PLACED*\nReason: the order book is missing"
UNRECEIVED = {"source": "x/trader_unit_failed.py", "delivery_tier": "tracked-only"}
WAKES = "crucible/runs/_dispatch/trading-wake/2026-12-09/"


def _alert(dispatcher, body: str, source: str = "crucible-trader/session", **facts) -> dict:
    now = dispatcher.aws.now.isoformat()
    detail = {"body": body, "source": source, "occurred_at": now, **facts}
    return dispatcher.send(
        {"detail-type": "nousergon.alert.v1", "time": "2026-12-09T17:00:01Z", "detail": detail}
    )


@pytest.fixture(autouse=True)
def _noon(dispatcher) -> None:
    dispatcher.aws.now = NOON


# One fault and one piece of news per sender. None: no fault.
@pytest.mark.parametrize(
    ("source", "body", "fault"),
    [
        ("crucible-trader/session", HELD, "session-held"),
        ("crucible-trader/session", "*v2 session X: NO RUN RECORD*", "session-no-run-record"),
        ("crucible-trader/session", "*v2 session X: 7/7 orders filled*\nnone HELD", None),
        ("fixer", "Handled: the v2 session HELD at the open", None),
        ("fixer", "Needs you: the v2 session HELD at the open", None),
        ("x/v2-market-alert", "*Market OPEN*\n\u274c No order book for today", "book-missing"),
        ("x/v2-market-alert", "*Market OPEN*\n\u274c Gateway down", "session-check-failed"),
        ("x/v2-market-alert", "*Market OPEN*\n\u2705 All good", None),
        ("x/v2-session-watchdog", "*restarted by the watchdog*", "session-restarted"),
        ("x/v2-session-watchdog", "*v2 trading session HELD: no orders*", "session-held"),
        ("x/v2-session-watchdog", "*v2 order book MISSING at 09:40 ET*", "book-missing"),
        ("x/v2-session-watchdog", "*v2 trading session start failed*", "session-not-restarted"),
        ("x/v2-session-watchdog", "*all is well*\nno session held", None),
        ("x/trader_unit_failed.py", "*FAILED: trader-session.service*", "session-failed"),
        ("x/trader_unit_failed.py", "*FAILED: trader-other.service*", "trader-unit-failed"),
        ("crucible-v2/failure", "FAILURE: serve.daily", "failure:serve.daily"),
        ("crucible-v2/failure", "FAILURE: data.daily", "failure:data.daily"),
        ("crucible-v2/absence", "ABSENCE: trader.reconcile", "absence:trader.reconcile"),
        ("crucible-v2/failure", "FAILURE: experiment.run", None),
        ("crucible-v2/synthetic/failure", "FAILURE: serve.daily", None),
    ],
)
def test_a_fault_is_missed_or_news_is_taken_for_one(
    dispatcher, source: str, body: str, fault: str | None
) -> None:
    answer = _alert(dispatcher, body, source)
    assert (answer["kind"], answer["woken"]) == (fault, fault is not None)
    assert len(dispatcher.aws.requests("invoke")) == (fault is not None)


def test_the_fixer_wakes_without_the_facts(dispatcher) -> None:
    _alert(dispatcher, HELD)
    [request] = dispatcher.aws.requests("invoke")
    facts = json.loads(request["Payload"])["payload"]
    assert facts["pipeline_name"] == "crucible-v2-trading"
    assert facts["run_date"] == "2026-12-09"
    assert facts["cause"] == f"session-held: {HELD.splitlines()[0]}"
    assert facts["failed_state_detail"] == HELD


def test_one_bad_morning_starts_a_fixer_per_alert(dispatcher) -> None:
    _alert(dispatcher, HELD)
    dispatcher.aws.now += dt.timedelta(hours=1, seconds=-1)
    assert _alert(dispatcher, "*v2 session X: RUN FAILED*")["folded"]
    assert len(dispatcher.aws.requests("invoke")) == 1
    [folded] = dispatcher.aws.keys(WAKES + "fold-")
    assert dispatcher.aws.document(folded)["kind"] == "session-run-failed"


def test_a_bad_day_starts_a_fixer_every_hour(dispatcher) -> None:
    for words in ("HELD", "NO RUN RECORD", "RUN FAILED", "NO ORDERS PLACED"):
        _alert(dispatcher, f"*v2 session X: {words}*", channels={"sns": None, "telegram": True})
        dispatcher.aws.now += dt.timedelta(hours=1)
    assert len(dispatcher.aws.requests("invoke")) == 3
    assert len(dispatcher.aws.keys(WAKES)) == 4
    # The chat had each of these alerts already.
    assert dispatcher.aws.requests("publish") == []


@pytest.mark.parametrize(
    ("faults", "pages"),
    [
        pytest.param(
            [("reconcile", 0), ("reconcile", 60), ("reconcile", 120), ("reconcile", 180)],
            [0, 0, 1, 1],
            id="the repair did not hold",
        ),
        pytest.param(
            [("session", 0), ("serve", 65), ("warmup", 375), ("reconcile", 434)],
            [0, 0, 0, 1],
            id="the day's wakes are used up",
        ),
        pytest.param(
            [("session", 0), ("session", 30), ("reconcile", 40)],
            [0, 0, 1],
            id="the fixer is at work on another fault",
        ),
    ],
)
def test_a_fault_reaches_nobody(dispatcher, faults: list, pages: list[int]) -> None:
    heard = []
    for unit, minute in faults:
        dispatcher.aws.now = NOON + dt.timedelta(minutes=minute)
        _alert(dispatcher, f"*FAILED: trader-{unit}.service*", **UNRECEIVED)
        heard.append(len(dispatcher.aws.requests("publish")))
    assert heard == pages


@pytest.mark.parametrize("refused", ["invoke", "publish"])
def test_lambdas_retry_drops_the_wake_or_the_page(dispatcher, refused: str) -> None:
    if refused == "publish":
        _alert(dispatcher, HELD)
    dispatcher.aws.refused = {refused}
    with pytest.raises(ClientError):
        _alert(dispatcher, "*FAILED: trader-serve.service*", **UNRECEIVED)
    dispatcher.aws.refused = set()
    _alert(dispatcher, "*FAILED: trader-serve.service*", **UNRECEIVED)
    assert len(dispatcher.aws.requests(refused)) == 2


def test_a_session_that_runs_and_orders_nothing_counts_as_repaired(dispatcher) -> None:
    running, order = "*v2 trading session running again*", "*BUY X: order sent* (not yet a fill)"
    woken = []
    for over in ("", "", running, order):
        _alert(dispatcher, over, "crucible-executor/v2-session-watchdog")
        dispatcher.aws.now += dt.timedelta(hours=1)
        woken.append(_alert(dispatcher, "*v2 session X: NO ORDERS PLACED*")["woken"])
    assert woken == [True, True, False, True]


def test_two_alerts_at_once_start_two_fixers(dispatcher, monkeypatch) -> None:
    _alert(dispatcher, HELD)
    # The second alert lists the day before the first one's marker is there.
    found = dispatcher.aws.list_objects_v2
    answers = iter([lambda _request: {}, found])
    monkeypatch.setattr(dispatcher.aws, "list_objects_v2", lambda r: next(answers)(r))
    assert _alert(dispatcher, "*v2 session X: RUN FAILED*")["folded"]
    assert len(dispatcher.aws.requests("invoke")) == 1


def test_an_alert_without_its_own_time_is_lost(dispatcher) -> None:
    assert _alert(dispatcher, HELD, occurred_at=None)["day"] == "2026-12-09"


def test_an_environment_without_a_router_tries_to_wake_one(dispatcher) -> None:
    dispatcher.use(SF_WATCH_ROUTER_FUNCTION="")
    assert _alert(dispatcher, HELD) == {"woken": False, "kind": "session-held"}
    assert dispatcher.aws.keys(WAKES) == []
