"""The weekly refits a stacked champion after one missed weekly (`alpha-engine-config-I16157`).

One missed weekly left the champion's fit of record past its cadence, every
daily serve after it failed and wrote no base predictions, and the next
weekly refused the stack as warming on exactly those sessions -- so it was
never refitted and the slot stayed wedged. The weekly now fills a short,
recent base gap itself, through the same per-session fit
`experiment.backfill` makes; a longer gap stays a refusal naming that job,
and a champion refused as warming fails the slot with that cause before the
feed publish can report the less useful one.

The real path throughout: a feature layer on disk, the real loader,
`crucible.runner.run_job` and a real manifest (the fixture is
`tests/test_experiment_backfill.py`'s).
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.keys import arm_predictions_key, cross_section_key, manifest_key, shadow_key
from crucible.runner import run_job
from crucible.slots.model import (
    BASE_GAP_FILL_CADENCES,
    BASE_GAP_FILLED_METRIC,
    SLOT,
    ChampionWarmingError,
    produce,
)
from tests.test_experiment_backfill import (
    RUN_DAY,
    SESSIONS,
    WARMUP_FROM,
    _backfill,
    _seeded_store,
    _Settings,
    _write_recipe,
)

RUN_INDEX = SESSIONS.index(RUN_DAY)
CADENCE = 5  # `_write_recipe`'s refit_cadence_trading_days


@pytest.fixture
def store(tmp_path):
    return _seeded_store(tmp_path / "store")


@pytest.fixture
def strategy(tmp_path):
    arms = tmp_path / "strategy" / "arms" / SLOT
    _write_recipe(arms, "base", features=["momentum_20d_zscore"])
    _write_recipe(arms, "stacked", features=["volatility_20d_ratio"], inputs=["predictions[base]"])
    return _Settings(tmp_path / "strategy")


def _weekly(store, settings, day=RUN_DAY):
    result: dict = {}
    run_job(
        "experiment.run",
        lambda c: result.update(produce(c, settings=settings)),
        store=store,
        trading_day=dt.date.fromisoformat(day),
        run_mode="replay",
        discriminator=SLOT,
    )
    return result


def _manifest(store, day=RUN_DAY):
    key = manifest_key("experiment.run", day, discriminator=SLOT)
    return json.loads(store.get_bytes(key).decode("utf-8"))


def _seat(store, arm_id: str, as_of: str) -> None:
    from crucible.champion import (
        CHAMPION_SCHEMA_VERSION,
        ChampionPointer,
        read_champion_etag,
        write_champion,
    )

    promote_manifest = f"runs/promote/{as_of}/run.json"
    store.put_bytes(promote_manifest, json.dumps({"status": "ok", "job": "promote"}).encode())
    write_champion(
        store,
        ChampionPointer(
            schema_version=CHAMPION_SCHEMA_VERSION,
            slot=SLOT,
            arm_id=arm_id,
            as_of=as_of,
            decided_at=f"{as_of}T02:00:00Z",
            run_id="01JG0000000000000000000000",
            code_sha="a" * 40,
            promotion_source="evidence",
            manifest_key=promote_manifest,
            evidence={"status": "decided", "moved": True, "paired_dates": 40},
            attestation=None,
        ),
        expected=read_champion_etag(store, SLOT),
    )


def test_a_recent_base_gap_is_filled_and_the_stack_is_refitted(store, strategy) -> None:
    """The issue's test: the base misses the 4 sessions after a skipped weekly;
    the next weekly produces them and then fits the stack."""
    gap = SESSIONS[RUN_INDEX - 4 : RUN_INDEX]
    _, history = _backfill(store, strategy, start=WARMUP_FROM, end=SESSIONS[RUN_INDEX - 5])
    base_id = history["arm_id"]
    assert not any(store.exists(arm_predictions_key(base_id, d)) for d in gap)

    result = _weekly(store, strategy)

    assert len(result["arms"]) == 2, result
    assert result["warming"] == []
    for day in gap:
        # The same three artifacts `experiment.backfill` writes for a session.
        assert store.exists(arm_predictions_key(base_id, day))
        assert store.exists(shadow_key(base_id, day))
        assert store.exists(cross_section_key(base_id, day))
    manifest = _manifest(store)
    assert manifest["status"] == "ok"
    filled = [m for m in manifest["metrics"] if m["name"] == BASE_GAP_FILLED_METRIC]
    assert [m["value"] for m in filled] == [4.0]
    assert gap[0] in filled[0]["status_reason"] and gap[-1] in filled[0]["status_reason"]


def test_a_filled_session_is_the_session_experiment_backfill_writes(
    store, strategy, tmp_path
) -> None:
    """Byte for byte: one fitting path, whichever job ran it."""
    gap_day = SESSIONS[RUN_INDEX - 1]
    _, history = _backfill(store, strategy, start=WARMUP_FROM, end=SESSIONS[RUN_INDEX - 2])
    base_id = history["arm_id"]
    _weekly(store, strategy)

    other = _seeded_store(tmp_path / "other")
    _backfill(other, strategy, start=WARMUP_FROM, end=gap_day)
    for key in (arm_predictions_key, shadow_key, cross_section_key):
        filled = json.loads(store.get_bytes(key(base_id, gap_day)))
        backfilled = json.loads(other.get_bytes(key(base_id, gap_day)))
        for volatile in ("run_id", "produced_at", "written_at", "code_sha"):
            filled.pop(volatile, None)
            backfilled.pop(volatile, None)
        assert filled == backfilled, key.__name__


def test_a_gap_past_the_bound_stays_a_refusal_naming_the_backfill(store, strategy) -> None:
    """A base still warming up, or an outage longer than two cadences, is a
    person's repair: nothing is filled and the refusal names the command."""
    bound = BASE_GAP_FILL_CADENCES * CADENCE
    _, history = _backfill(store, strategy, start=WARMUP_FROM, end=SESSIONS[RUN_INDEX - bound - 2])
    base_id = history["arm_id"]

    result = _weekly(store, strategy)

    assert result["arms"] == [base_id]
    [warming] = result["warming"]
    assert warming["arm"] == "stacked"
    assert "experiment.backfill --slot m --arm base" in warming["reason"]
    assert not store.exists(arm_predictions_key(base_id, SESSIONS[RUN_INDEX - 1]))
    assert not any(m["name"] == BASE_GAP_FILLED_METRIC for m in _manifest(store)["metrics"])


def test_a_warming_champion_fails_the_slot_naming_the_base_gap(store, strategy) -> None:
    """Ahead of the feed publish, whose error names only the missing
    cross-section; the page now carries the base, the sessions and the command."""
    bound = BASE_GAP_FILL_CADENCES * CADENCE
    _backfill(store, strategy, start=WARMUP_FROM, end=SESSIONS[RUN_INDEX - bound - 2])
    from crucible.slots.model import load_model_recipes

    recipes = load_model_recipes(strategy.strategy_dir / "arms" / SLOT).registered
    stacked_id = next(r.arm_id for r in recipes if r.name == "stacked")
    _seat(store, stacked_id, SESSIONS[RUN_INDEX - 1])

    with pytest.raises(ChampionWarmingError) as excinfo:
        _weekly(store, strategy)

    message = str(excinfo.value)
    assert stacked_id in message
    assert "refused as warming" in message
    assert "experiment.backfill --slot m --arm base" in message
    manifest = _manifest(store)
    assert manifest["status"] == "failed"
    assert "refused as warming" in manifest["reason"]


def test_a_warming_challenger_does_not_fail_the_slot(store, strategy) -> None:
    """Only the champion's warm-up costs the feed; a challenger's is a row."""
    bound = BASE_GAP_FILL_CADENCES * CADENCE
    _, history = _backfill(store, strategy, start=WARMUP_FROM, end=SESSIONS[RUN_INDEX - bound - 2])
    base_id = history["arm_id"]
    _backfill(store, strategy, start=RUN_DAY, end=RUN_DAY)  # the base produced this session
    _seat(store, base_id, SESSIONS[RUN_INDEX - 1])

    result = _weekly(store, strategy)

    assert [w["arm"] for w in result["warming"]] == ["stacked"]
    assert result["champion_feed"] is not None


def test_a_gap_on_every_base_of_a_two_base_stack_is_filled(tmp_path) -> None:
    """One missed weekly leaves a gap on EACH base; the panel names one base per
    refusal, so the weekly fills them in turn and then fits the stack."""
    store = _seeded_store(tmp_path / "store")
    arms = tmp_path / "strategy" / "arms" / SLOT
    _write_recipe(arms, "base", features=["momentum_20d_zscore"])
    _write_recipe(arms, "other", features=["volatility_20d_ratio"])
    _write_recipe(
        arms,
        "stacked",
        features=["volatility_20d_ratio"],
        inputs=["predictions[base]", "predictions[other]"],
    )
    strategy = _Settings(tmp_path / "strategy")
    gap = SESSIONS[RUN_INDEX - 7 : RUN_INDEX]
    ids = {}
    for arm in ("base", "other"):
        _, history = _backfill(
            store, strategy, arm=arm, start=WARMUP_FROM, end=SESSIONS[RUN_INDEX - 8]
        )
        ids[arm] = history["arm_id"]

    result = _weekly(store, strategy)

    assert len(result["arms"]) == 3, result
    for arm_id in ids.values():
        assert all(store.exists(arm_predictions_key(arm_id, d)) for d in gap)
    filled = [m for m in _manifest(store)["metrics"] if m["name"] == BASE_GAP_FILLED_METRIC]
    assert sorted(m["value"] for m in filled) == [7.0, 7.0]
