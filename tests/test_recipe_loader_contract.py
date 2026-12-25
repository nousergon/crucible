"""Every recipe under `strategy/arms/` loads through exactly one loader.

Each slot's recipe shape is offered to all three loaders, because a test of the right loader
alone would pass if a second one also accepted. These are fixtures: the real recipes are private
and are checked by the same loaders in their own repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from crucible.slots.arms import (
    FOREIGN_RECIPE_LOADERS,
    ForeignRecipeSchemaError,
    load_arm_specs,
)
from crucible.slots.model import load_model_recipes
from crucible.slots.strategy import load_strategy_recipes

#: The one loader that reads each `strategy/arms/{slot}/`.
#:
#: Kept out of the package: a production dict of these callables would make the M path look
#: reachable to `tests/test_slot_inputs_wiring.py`.
SLOT_LOADERS: dict[str, str] = {
    "u": "load_arm_specs",
    "r": "load_arm_specs",
    "m": "load_model_recipes",
    "s": "load_strategy_recipes",
}

#: The one feature column the M fixtures declare, passed as an explicit catalogue in place of the
#: live one.
_LAYER = ("mom_21d_ratio",)


def _arm_spec_recipe(*, slot: str, name: str, ranker: str) -> dict:
    """The U/R shape: `ranker`, `params`, `registered_at`, no `spec` block."""
    return {
        "name": name,
        "slot": slot,
        "ranker": ranker,
        "registered_at": "2026-06-01",
        "params": {"top_n": 8},
    }


def _model_recipe(name: str = "residual_momentum") -> dict:
    """The M shape: a hashed `spec` block, no `ranker` and no `params`."""
    return {
        "name": name,
        "slot": "m",
        "registered_at": "2026-06-01",
        "spec": {
            "features": list(_LAYER),
            "estimator": {"kind": "ridge", "alpha": 1.0},
            "label_horizon_trading_days": 21,
            "refit_cadence_trading_days": 5,
            "training_window": {"kind": "expanding", "min_trading_days": 504},
            "cpcv": {"n_groups": 6, "k_test": 2, "embargo_trading_days": 2},
        },
    }


def _strategy_recipe(name: str = "stock_registry") -> dict:
    """The S shape: an exit chain and a named cost model inside `spec`."""
    return {
        "name": name,
        "slot": "s",
        "spec": {
            "benchmark": "SPY",
            "cost_model": {
                "name": "flat_bps_v0",
                "placeholder": True,
                "params": {
                    "half_spread_bps": 2.5,
                    "commission_bps": 0.5,
                    "slippage_bps": 10.0,
                },
            },
            "walk_forward": {
                "test_window": 21,
                "min_train": 504,
                "purge": 21,
                "embargo": 2,
                "train_mode": "expanding",
            },
            "rules": [
                {
                    "rule_id": "position_loss_floor",
                    "params": {"position_loss_floor_pct": -0.15},
                }
            ],
        },
    }


def _recipe_for(slot: str) -> dict:
    if slot in ("u", "r"):
        return _arm_spec_recipe(slot=slot, name="momentum_sleeve", ranker="momentum_sleeve")
    if slot == "m":
        return _model_recipe()
    return _strategy_recipe()


def _write(root: Path, slot: str, payload: dict) -> Path:
    """`{root}/strategy/arms/{slot}/{name}.yaml`, returning the strategy root."""
    strategy = root / "strategy"
    directory = strategy / "arms" / slot
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{payload['name']}.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )
    return strategy


def _accepting_loaders(strategy: Path, slot: str) -> list[str]:
    """Which of the three loaders read `{strategy}/arms/{slot}/` without refusing.

    An empty result is not an acceptance: `load_strategy_recipes` can return `()` for documents
    it does not recognise.
    """
    arms = strategy / "arms" / slot
    accepted: list[str] = []
    candidates = (
        ("load_arm_specs", lambda: load_arm_specs(slot, strategy_dir=strategy)),
        ("load_model_recipes", lambda: load_model_recipes(arms, feature_columns=_LAYER)),
        ("load_strategy_recipes", lambda: load_strategy_recipes(arms)),
    )
    for label, call in candidates:
        try:
            result = call()
        except Exception:  # noqa: BLE001 - any refusal is a non-acceptance, whatever its class
            continue
        registered = getattr(result, "registered", result)
        if len(registered):
            accepted.append(label)
    return accepted


def _assert_exactly_one_loader(strategy: Path, slot: str, expected: str | None) -> None:
    """The contract as one callable, so the failure demonstrations run the same check as the real
    rows.
    """
    accepted = _accepting_loaders(strategy, slot)
    assert accepted == ([expected] if expected else []), (
        f"slot {slot!r}: `strategy/arms/{slot}/` is read by "
        f"{accepted or 'NO loader'}, not by exactly {[expected] if expected else []}. "
        "Two loaders accepting one directory is the I9961 defect — the recipe's "
        "meaning then depends on which caller got there first; zero means a directory "
        "with no declared reader, which registers nothing and reports nothing."
    )


@pytest.mark.parametrize("slot", sorted(SLOT_LOADERS))
def test_every_slots_recipe_is_read_by_exactly_one_loader(slot: str, tmp_path: Path) -> None:
    strategy = _write(tmp_path, slot, _recipe_for(slot))
    _assert_exactly_one_loader(strategy, slot, SLOT_LOADERS[slot])


def test_the_contract_goes_red_when_a_recipe_matches_no_loader(tmp_path: Path) -> None:
    """A recipe with only the shared fields, `name` and `slot`, is read by no loader and must
    fail.
    """
    strategy = _write(tmp_path, "m", {"name": "orphan", "slot": "m"})
    assert _accepting_loaders(strategy, "m") == []
    with pytest.raises(AssertionError, match="NO loader"):
        _assert_exactly_one_loader(strategy, "m", SLOT_LOADERS["m"])


def test_the_contract_goes_red_when_two_loaders_accept_one_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two accepting loaders must fail the contract.

    Each loader refuses keys it does not know, so no real document can be read by two. The hybrid
    below proves that, and the failure branch is then driven with a made-up acceptance list.
    """
    hybrid = {
        **_model_recipe(name="momentum_sleeve"),
        **_arm_spec_recipe(slot="u", name="momentum_sleeve", ranker="momentum_sleeve"),
    }
    hybrid["spec"] = _model_recipe()["spec"]

    # Every loader refuses the hybrid, because each finds a key it does not know.
    ambiguous = _write(tmp_path / "u-tree", "u", {**hybrid, "slot": "u"})
    accepted_u = _accepting_loaders(ambiguous, "u")
    assert accepted_u == [], f"expected every loader to refuse the hybrid; got {accepted_u}"
    with pytest.raises(AssertionError, match="NO loader"):
        _assert_exactly_one_loader(ambiguous, "u", SLOT_LOADERS["u"])

    # No real document reaches the two-loader branch, so patch what `_accepting_loaders` reports.
    import sys

    monkeypatch.setattr(
        sys.modules[__name__],
        "_accepting_loaders",
        lambda strategy, slot: ["load_arm_specs", "load_model_recipes"],
    )
    with pytest.raises(AssertionError, match="Two loaders accepting one directory"):
        _assert_exactly_one_loader(tmp_path, "u", SLOT_LOADERS["u"])


class TestTheForeignSlotRefusalNamesItsLoader:
    """Deliverable 1: `load_arm_specs` refuses M and S BY NAME."""

    def test_the_m_slot_refusal_names_the_loader_that_does_read_it(self, tmp_path: Path) -> None:
        strategy = _write(tmp_path, "m", _model_recipe())
        with pytest.raises(ForeignRecipeSchemaError) as exc:
            load_arm_specs("m", strategy_dir=strategy)
        assert "crucible.slots.model.load_model_recipes" in str(exc.value)

    def test_the_s_slot_refusal_names_the_loader_that_does_read_it(self, tmp_path: Path) -> None:
        strategy = _write(tmp_path, "s", _strategy_recipe())
        with pytest.raises(ForeignRecipeSchemaError) as exc:
            load_arm_specs("s", strategy_dir=strategy)
        assert "crucible.slots.strategy.load_strategy_recipes" in str(exc.value)

    def test_the_refusal_is_about_the_slot_not_about_what_is_on_disk(self, tmp_path: Path) -> None:
        """The refusal says "wrong loader" whether or not the directory exists, so nobody debugs the
        recipe.
        """
        with pytest.raises(ForeignRecipeSchemaError):
            load_arm_specs("m", strategy_dir=tmp_path / "does-not-exist")

    def test_the_refusal_is_not_extended_to_the_slots_this_loader_serves(
        self, tmp_path: Path
    ) -> None:
        """U and R still load."""
        assert set(FOREIGN_RECIPE_LOADERS) == {"m", "s"}
        strategy = _write(tmp_path, "u", _recipe_for("u"))
        (spec,) = load_arm_specs("u", strategy_dir=strategy)
        assert spec.slot == "u"
