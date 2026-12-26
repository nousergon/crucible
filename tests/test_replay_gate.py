"""`crucible.replay_gate`: what must stop a release, although each job exits 0."""

from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest

from crucible.keys import champion_key, cross_section_key, predictions_key
from crucible.replay_gate import (
    ReplayRefusedError,
    judge,
    judge_weekly,
    main,
    newest_served_day,
    newest_weekly_day,
    seed,
)
from crucible.store import LocalStore

DAY = "2026-12-23"
FEED = {f"N{i:03d}": i / 1000 for i in range(200)}


def _put(store: LocalStore, key: str, document: dict[str, Any]) -> None:
    store.put_bytes(key, json.dumps(document).encode())


def _record(
    store: LocalStore, job: str, day: str = DAY, status: str = "ok", **metrics: float
) -> None:
    record = {
        "job": job,
        "status": status,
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
        (
            {"feed": {n: 100 * v for n, v in FEED.items()}},
            "rank correlation with production 0.00000",
        ),
    ],
    ids=[
        "a session that bought nothing",
        "a flipped sign",
        "half of the names lost",
        "percentages for fractions",
    ],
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


def test_a_champion_chosen_later_is_replayed(
    stores: tuple[LocalStore, LocalStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = stores
    link = {"index": 0, "prev_run_id": None, "prev_sha256": None, "money_path_writes": []}
    before, after = "runs/promote/2026-12-18/u/run.json", "runs/promote/2026-12-24/u/run.json"
    record = {"job": "promote", "status": "ok", "trading_day": "2026-12-18"}
    _put(source, before, record | {"money_path_link": link})
    history = [json.dumps({"manifest_key": key}).encode() for key in (after, before)]
    monkeypatch.setattr(source, "versions", lambda _key: iter(history))
    with suppress(ReplayRefusedError):  # this one link is no complete chain
        seed(source, tmp_path / "seeded", DAY)
    assert (tmp_path / "seeded" / champion_key("u")).read_bytes() == history[1]

    monkeypatch.setattr(source, "versions", lambda _key: iter(history[:1]))
    with pytest.raises(ReplayRefusedError, match="no champion"):
        seed(source, tmp_path / "refused", DAY)


ARMS = ("m:one:aa", "u:two:bb")


def _weekly(store: LocalStore, status: str = "ok", **scores: dict[str, float]) -> None:
    _record(store, "weekly", status=status)
    for arm, feed in zip(ARMS, (scores.get("one", FEED), scores.get("two", FEED)), strict=True):
        ranks = [{"ticker": n, "score": v} for n, v in feed.items()]
        _put(store, cross_section_key(arm, DAY), {"ranks": ranks})


@pytest.mark.parametrize(
    ("change", "held"),
    [
        ({}, [True, True]),
        ({"status": "failed"}, [False, True]),
        ({"two": {}}, [True, False]),
        ({"one": {n: -v for n, v in FEED.items()}}, [True, False]),
    ],
    ids=["as in production", "a stage failed", "an arm without scores", "an arm fitted wrong"],
)
def test_a_weekly_run_is_judged_by_its_end_and_every_arm(
    stores: tuple[LocalStore, LocalStore], change: dict[str, Any], held: list[bool]
) -> None:
    source, target = stores
    _weekly(source)
    _weekly(target, **change)
    assert list(judge_weekly(source, target, DAY).values()) == held


def test_the_week_is_the_last_one_that_ended_ok(stores: tuple[LocalStore, LocalStore]) -> None:
    source, _ = stores
    _weekly(source)
    _record(source, "weekly", "2026-12-30", status="failed")
    assert newest_weekly_day(source) == DAY


def test_a_store_that_fails_ends_the_replay_without_naming_a_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(_: object) -> str:
        raise PermissionError("experiments/r:secret-arm/2026-12-18")

    monkeypatch.setattr("crucible.replay_gate.newest_served_day", denied)
    arguments = ["--source", str(tmp_path), "--release", "0" * 40, "--folder", str(tmp_path / "f")]
    assert main(arguments) == 1
    assert capsys.readouterr().out == "the replay itself failed: PermissionError\n"
