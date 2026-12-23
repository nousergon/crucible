"""A slot that serves an arm its own weekly cycle did not choose must page.

Every run behind such a book can be `ok`, so neither ABSENCE nor FAILURE saw it.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest

from crucible.alerts import StoreAccessError, evaluate_served_champion
from crucible.champion import read_champion
from crucible.cli import main
from crucible.keys import arena_cycle_key, champion_key, manifest_key
from crucible.store import LocalStore
from tests.support.bench import file_bench
from tests.support.servable import seed_arm_predictions
from tests.test_promote_cli import grade, seat, seeded

__all__ = ["seeded"]

CYCLE = dt.date(2026, 8, 28)
NOW = dt.datetime(2026, 8, 30, 1, 0, tzinfo=dt.UTC)
RUN_ID = "01KAFZ6Y8J7Q3S5T9V2W4X6Z8A"


def _store(
    root: Path,
    *,
    slot: str = "s",
    chosen: str | None = "s:new:x",
    status: str = "decided",
    served: str | None = "s:old:x",
    pointer_as_of: str = "2026-08-21",
    source: str = "evidence",
    promote: str | None = "ok",
) -> LocalStore:
    store = LocalStore(root)
    day = CYCLE.isoformat()

    def put(key: str, document: object) -> None:
        store.put_bytes(key, json.dumps(document).encode())

    put(
        arena_cycle_key(slot, day),
        {
            "schema_version": 1,
            "slot": slot,
            "slot_kind": "selection",
            "benchmark": "population",
            "as_of": day,
            "scored_arms": ["s:new:x"],
            "active_arms": ["s:new:x"],
            "decision": {
                "slot": slot,
                "as_of": day,
                "incumbent": "s:old:x",
                "champion": chosen,
                "moved": True,
                "status": status,
                "reason": "fixture",
                "comparisons": [],
                "ineligible": {},
            },
        },
    )
    if promote is not None:
        put(
            manifest_key("promote", day, discriminator=slot),
            {"run_id": RUN_ID, "status": promote},
        )
    if served is not None:
        put(
            champion_key(slot),
            {
                "schema_version": "champion_pointer.v1",
                "slot": slot,
                "arm_id": served,
                "as_of": pointer_as_of,
                "decided_at": "2026-08-22T12:00:00Z",
                "run_id": RUN_ID,
                "code_sha": "a" * 40,
                "promotion_source": source,
                "manifest_key": manifest_key("promote", pointer_as_of, discriminator=slot),
                "evidence": {},
                "attestation": None,
            },
        )
    return store


@pytest.mark.parametrize("status", ["decided", "held", "unmeasurable"])
def test_a_pointer_on_another_arm_than_the_cycle_chose_pages(tmp_path: Path, status: str) -> None:
    (page,) = evaluate_served_champion(_store(tmp_path, status=status), now=NOW)
    assert (page.job, page.trading_day, page.run_id) == ("champions.s", CYCLE, RUN_ID)
    assert "serves s:old:x" in page.reason
    assert "on s:new:x" in page.reason


@pytest.mark.parametrize(
    "case",
    [
        {"served": "s:new:x"},
        {"served": None},
        {"chosen": None},
        {"pointer_as_of": "2026-08-31"},
        {"pointer_as_of": "2026-08-28", "source": "operator_bootstrap"},
        {"promote": "failed"},
        {"promote": None},
    ],
    ids=lambda case: "-".join(f"{k}={v}" for k, v in case.items()),
)
def test_a_match_a_recorded_choice_or_another_page_stays_silent(
    tmp_path: Path, case: dict[str, Any]
) -> None:
    assert evaluate_served_champion(_store(tmp_path, **case), now=NOW) == []


def _overwrite_pointer(store: LocalStore, slot: str, fields: dict[str, object]) -> None:
    document = json.loads(store.get_bytes(champion_key(slot))) | fields
    store.put_bytes(champion_key(slot), json.dumps(document).encode())


@pytest.mark.parametrize("seated", ["champ", "chal"], ids=["decided", "held"])
def test_the_command_in_the_page_ends_the_mismatch(
    seeded: Any, monkeypatch: pytest.MonkeyPatch, seated: str
) -> None:
    store, register, ids, dates = seeded
    seat(store, ids, dates, arm=seated)
    grade(store, register, ids, dates)
    seed_arm_predictions(store, ids["chal"], CYCLE.isoformat())
    monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
    promote = ["promote", "--run-mode", "live", "--slot", "m", "--date", CYCLE.isoformat()]
    assert main(promote) == 0
    assert evaluate_served_champion(store, now=NOW) == []

    _overwrite_pointer(store, "m", {"arm_id": ids["laggard"]})
    (page,) = evaluate_served_champion(store, now=NOW)
    command = re.search(r"serve the cycle's arm: `crucible ([^`]+)`", page.reason)
    assert command is not None
    assert main(shlex.split(command[1].replace("<why>", "test"))) == 0
    assert read_champion(store, "m").arm_id == ids["chal"]
    assert evaluate_served_champion(store, now=NOW) == []


def test_a_cycle_that_fell_back_on_a_control_never_offers_the_control(tmp_path: Path) -> None:
    store = _store(tmp_path, chosen="s:control_null_s:x", status="held")
    (page,) = evaluate_served_champion(store, now=NOW)
    assert "--revert-to <arm>" in page.reason
    assert "--revert-to s:control" not in page.reason


def test_a_bench_that_held_the_pointer_stays_a_recorded_choice(
    seeded: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-filed bench no longer covers the cycle's day; the promote record still names it."""
    store, register, ids, dates = seeded
    seat(store, ids, dates)
    file_bench(store, ids["champ"], effective="2026-08-24")
    grade(store, register, ids, dates)
    monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
    promote = ["promote", "--run-mode", "live", "--slot", "m", "--date", CYCLE.isoformat()]
    assert main(promote) == 0
    file_bench(store, ids["champ"], effective="2026-08-31")
    assert evaluate_served_champion(store, now=NOW) == []


@pytest.mark.parametrize("fields", [{"schema_version": "other"}, {"slot": "m"}], ids=str)
def test_a_pointer_that_cannot_be_judged_is_a_fault_not_a_pass(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    store = _store(tmp_path)
    _overwrite_pointer(store, "s", fields)
    faults: list[str] = []
    assert evaluate_served_champion(store, now=NOW, access_faults=faults) == []
    assert len(faults) == 1
    with pytest.raises(StoreAccessError):
        evaluate_served_champion(store, now=NOW)
