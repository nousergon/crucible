"""`crucible.replay_gate`: what must stop a release, although each job exits 0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from crucible.keys import champion_key, predictions_key
from crucible.replay_gate import ReplayRefusedError, judge, newest_served_day, seed
from crucible.store import LocalStore

DAY = "2026-12-23"
FEED = {f"N{i:03d}": i / 1000 for i in range(200)}


def _put(store: LocalStore, key: str, document: dict[str, Any]) -> None:
    store.put_bytes(key, json.dumps(document).encode())


def _record(store: LocalStore, job: str, day: str = DAY, **metrics: float) -> None:
    record = {
        "job": job,
        "status": "ok",
        "trading_day": day,
        "metrics": [{"name": n, "value": v} for n, v in metrics.items()],
    }
    _put(store, f"runs/{job}/{day}/run.json", record)


def _replayed(store: LocalStore, *, fills: float = 6, feed: dict[str, float] = FEED) -> None:
    for job in ("data.daily", "serve.daily"):
        _record(store, job)
    _record(store, "trader.session", trader_session_served=1, trader_session_simulated_fills=fills)
    _put(store, predictions_key(DAY), {"predicted_alpha": feed})


@pytest.fixture
def stores(tmp_path: Path) -> tuple[LocalStore, LocalStore]:
    source, target = LocalStore(tmp_path / "source"), LocalStore(tmp_path / "target")
    _replayed(source)
    return source, target


def test_a_day_replayed_as_production_ran_it_passes(stores: tuple[LocalStore, LocalStore]) -> None:
    source, target = stores
    _replayed(target)
    assert all(judge(source, target, DAY).values())


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"fills": 0}, "at least one simulated fill"),
        ({"feed": {n: -v for n, v in FEED.items()}}, "rank correlation with production -1.00000"),
        ({"feed": dict(list(FEED.items())[:100])}, "rank correlation with production 0.00000"),
    ],
    ids=["a session that bought nothing", "a flipped sign", "half of the names lost"],
)
def test_a_wrong_result_with_every_stage_ok_fails(
    stores: tuple[LocalStore, LocalStore], change: dict[str, Any], failed: str
) -> None:
    source, target = stores
    _replayed(target, **change)
    assert [name for name, held in judge(source, target, DAY).items() if not held] == [failed]


def test_an_empty_replay_fails_every_check(stores: tuple[LocalStore, LocalStore]) -> None:
    assert not any(judge(*stores, DAY).values())


def test_the_day_is_the_last_one_that_was_served(stores: tuple[LocalStore, LocalStore]) -> None:
    source, _ = stores
    _record(source, "trader.session", "2026-12-24", trader_session_served=0)
    assert newest_served_day(source) == DAY


def test_a_champion_that_moved_since_is_refused(stores: tuple[LocalStore, LocalStore]) -> None:
    source, _ = stores
    for slot in ("u", "r", "m", "s"):
        _put(source, champion_key(slot), {"manifest_key": "runs/promote/2026-12-25/u/run.json"})
    with pytest.raises(ReplayRefusedError, match="the champion moved"):
        seed(source, Path("not written"), DAY)
