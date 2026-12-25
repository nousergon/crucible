"""A backfill produces history; it does not serve.

`produce` writes shadows and then serves the champion's feed; `produce_history` only writes them.
If a backfill ran the serving half, no arm but the current champion could be backfilled. A
serving cycle whose champion produced nothing still refuses. The M half is in
`tests/test_experiment_backfill.py`.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest
from conftest import sessions_ending

from crucible.backfill import run_backfill
from crucible.champion import (
    CHAMPION_SCHEMA_VERSION,
    ChampionPointer,
    read_champion_etag,
    write_champion,
)
from crucible.config import Settings
from crucible.data import run_daily
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.keys import shadow_key, universe_members_key
from crucible.runner import run_job
from crucible.slots import dispatchable_slots, history_producer, universe
from crucible.slots.arms import load_arm_specs
from crucible.slots.cycle import MissingArtifactError
from crucible.store import LocalStore

#: A registered U arm that is not among this fixture's recipes, so the run does not produce it.
ABSENT_CHAMPION = "u:momentum_sleeve:2a5526115a4c"

#: Three, because `LAPTOP_SESSION_ALLOWANCE` refuses a larger range off EC2.
SESSION_COUNT = 3


@pytest.fixture
def settings(tmp_path, strategy_dir):
    return Settings(
        store_uri=str(tmp_path / "store"),
        arctic_bucket="unused-in-this-test",
        strategy_dir=strategy_dir,
        origins={"store_uri": "test", "strategy_dir": "test"},
    )


@pytest.fixture
def sessions(store, source, cycle_date):
    """A feature layer and a price panel for each session in the range."""
    days = sessions_ending(cycle_date, SESSION_COUNT)
    for day in days:
        run_job(
            "data.daily",
            lambda c: run_daily(
                c,
                point_in_time=UnavailablePointInTimeSource(
                    reason="synthetic fixture market carries no fundamentals"
                ),
                source=source,
                expected_symbols=source.symbols(),
            ),
            store=store,
            trading_day=day,
        )
    return days


def _seat_champion(store: LocalStore, *, arm_id: str, as_of: dt.date) -> None:
    """A usable U pointer naming ``arm_id``.

    `read_champion` needs an `ok` manifest for the producing run. U needs no attestation.
    """
    manifest = f"runs/promote/{as_of.isoformat()}/run.json"
    store.put_bytes(manifest, json.dumps({"status": "ok", "job": "promote"}).encode("utf-8"))
    write_champion(
        store,
        ChampionPointer(
            schema_version=CHAMPION_SCHEMA_VERSION,
            slot="u",
            arm_id=arm_id,
            as_of=as_of.isoformat(),
            decided_at=f"{as_of.isoformat()}T02:00:00Z",
            run_id="01JG0000000000000000000000",
            code_sha="a" * 40,
            promotion_source="operator_bootstrap",
            manifest_key=manifest,
            evidence={"status": "decided", "moved": True, "paired_dates": 40},
            attestation=None,
        ),
        expected=read_champion_etag(store, "u"),
    )


def _backfill(store, settings, *, arm: str, days: list[dt.date]) -> dict:
    result: dict = {}
    run_job(
        "experiment.backfill",
        lambda c: result.update(
            run_backfill(
                c,
                produce=history_producer(universe),
                specs=load_arm_specs("u", store=c.store, strategy_dir=settings.strategy_dir),
                settings=settings,
                slot="u",
                arm=arm,
                start=days[0],
                end=days[-1],
            )
        ),
        store=store,
        trading_day=days[-1],
        run_mode="replay",
        discriminator=f"u.{arm}",
    )
    return result


class TestANonChampionArmBackfillsAgainstASeatedChampion:
    """A backfill succeeds even when the champion pointer names an arm it did not produce."""

    def test_the_range_is_produced_although_the_champion_produced_nothing(
        self, store, settings, sessions
    ) -> None:
        _seat_champion(store, arm_id=ABSENT_CHAMPION, as_of=sessions[-1])
        result = _backfill(store, settings, arm="tech_score_gate", days=sessions)

        assert result["produced"] == [d.isoformat() for d in sessions], result
        arm_id = result["arm_id"]
        assert arm_id != ABSENT_CHAMPION
        for day in sessions:
            assert store.exists(shadow_key(arm_id, day.isoformat()))

    def test_the_manifest_is_ok_and_rejects_nothing(self, store, settings, sessions) -> None:
        from crucible.keys import manifest_key

        _seat_champion(store, arm_id=ABSENT_CHAMPION, as_of=sessions[-1])
        _backfill(store, settings, arm="tech_score_gate", days=sessions)
        document = json.loads(
            store.get_bytes(
                manifest_key("experiment.backfill", sessions[-1], discriminator="u.tech_score_gate")
            ).decode("utf-8")
        )
        assert document["status"] == "ok", document["reason"]
        assert document["rows_rejected"] == []

    def test_no_serving_feed_is_written_for_a_backfilled_session(
        self, store, settings, sessions
    ) -> None:
        """The champion here is a registered arm, so even a pointer that resolves must not republish
        its feed.
        """
        specs = {s.name: s.arm_id for s in load_arm_specs("u", strategy_dir=settings.strategy_dir)}
        _seat_champion(store, arm_id=specs["momentum_sleeve"], as_of=sessions[-1])
        _backfill(store, settings, arm="momentum_sleeve", days=sessions)
        for day in sessions:
            assert not store.exists(universe_members_key(day.isoformat()))


class TestTheServingCycleStillRefuses:
    """The serving check still holds on a serving cycle."""

    def test_a_serving_cycle_with_an_unproduced_champion_raises(
        self, store, settings, sessions
    ) -> None:
        _seat_champion(store, arm_id=ABSENT_CHAMPION, as_of=sessions[-1])
        with pytest.raises(MissingArtifactError) as excinfo:
            run_job(
                "experiment.run",
                lambda c: universe.produce(c, settings=settings),
                store=store,
                trading_day=sessions[-1],
                run_mode="replay",
                discriminator="u",
            )
        message = str(excinfo.value)
        # An operator reading only this line must be able to act on it.
        assert "slot 'u'" in message
        assert ABSENT_CHAMPION in message
        assert "produced no shadow this cycle" in message

    def test_a_serving_cycle_whose_champion_produced_still_writes_the_feed(
        self, store, settings, sessions
    ) -> None:
        """Checking only the refusal would miss a feed that silently stopped being written."""
        specs = {s.name: s.arm_id for s in load_arm_specs("u", strategy_dir=settings.strategy_dir)}
        _seat_champion(store, arm_id=specs["momentum_sleeve"], as_of=sessions[-1])
        served: dict = {}
        run_job(
            "experiment.run",
            lambda c: served.update(universe.produce(c, settings=settings)),
            store=store,
            trading_day=sessions[-1],
            run_mode="replay",
            discriminator="u",
        )
        assert served["champion"] == specs["momentum_sleeve"]
        assert served["feed_key"] == universe_members_key(sessions[-1].isoformat())
        assert store.exists(served["feed_key"])


class TestTheHistoryProducerIsResolvedAndNeverInferred:
    def test_every_dispatchable_slot_declares_one(self) -> None:
        """Without `produce_history`, a new slot's backfill would silently run the serving path."""
        for slot, module in dispatchable_slots().items():
            assert callable(history_producer(module)), slot

    def test_a_module_without_one_refuses_rather_than_falling_back(self) -> None:
        """The fallback is the defect wearing a resolver's clothes: it would
        restore the exact coupling this issue removed, silently."""
        import types

        module = types.ModuleType("crucible.slots.nothing")
        module.produce = lambda *a, **k: None  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError) as excinfo:
            history_producer(module)
        assert "produce_history" in str(excinfo.value)
        assert "serving path" in str(excinfo.value)

    def test_the_history_producer_is_not_the_serving_producer(self) -> None:
        """U, R and M each have a serving half a backfill must not enter. S is the exception, tested
        below.
        """
        for slot, module in dispatchable_slots().items():
            if slot == "s":
                continue
            assert history_producer(module) is not module.produce, slot

    def test_the_s_slot_declares_the_equality_rather_than_inheriting_it(self, monkeypatch) -> None:
        """S writes no champion feed, so its history path runs the body of its produce path.

        The one difference is the "no M champion" outcome, which only `produce` accepts: a
        backfill of history that cannot exist must fail.
        """
        from types import SimpleNamespace

        from crucible.slots import strategy

        seen: list[str] = []
        monkeypatch.setattr(
            strategy, "_produce_sessions", lambda ctx, **kwargs: seen.append("body") or {}
        )
        monkeypatch.setattr(
            strategy,
            "_registered_arms",
            lambda ctx, *, settings: (strategy.SlotStrategies(registered=(), refused=()), []),
        )
        monkeypatch.setattr(
            strategy,
            "declare_no_m_champion",
            lambda ctx, *, job: seen.append("declared?") or None,
        )
        ctx = SimpleNamespace(trading_day=dt.date(2026, 8, 28))
        strategy.produce(ctx, settings=None)
        assert seen == ["declared?", "body"]
        seen.clear()
        strategy.produce_history(ctx, settings=None)
        assert seen == ["body"]
