"""`python -m crucible.strategy_check`: a tree the jobs cannot read fails, by name."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from crucible import strategy_check
from crucible.registration import RecipeLoad
from crucible.slots.arms import load_arm_specs
from crucible.slots.inputs import InputRefusal

LEDGER = ("dividend_entitlements", "dividend_waivers", "early_dividend_credits")
BANDS = "regime:\n  normal_at: -1\n  stressed_at: 0\n  crisis_at: 1\n"


def test_every_unreadable_missing_or_unread_file_is_named(
    strategy_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arms = strategy_dir / "arms" / "u"
    (arms / "copy.yaml").write_text((arms / "momentum_sleeve.yaml").read_text())
    (arms / "typo.yml").write_text("name: typo\n")
    (strategy_dir / "slots").mkdir()
    (strategy_dir / "slots" / "regime.yaml").write_text(BANDS)
    (strategy_dir / "slots" / "attribution.yaml").write_text("attribution: {}\n")

    assert strategy_check.main([str(strategy_dir)]) == 1

    assert [line.split(": ")[0] for line in capsys.readouterr().err.splitlines()] == [
        "arms/u",  # the copy names an arm that is not its file's name
        *("arms/r", "arms/m", "arms/s"),  # no recipes at all
        "holdout.json",
        *(f"ledger/{name}.json" for name in LEDGER),  # absent is unknown, never "none"
        *("slots/attribution.yaml", "slots/s.yaml", "v1_carryover.yaml"),
        "arms/u/typo.yml",  # not a file the tree holds
    ]


def test_only_the_named_refusals_pass(
    strategy_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second broken arm must not hide behind the known one."""

    def load(slot: str, **_: object) -> RecipeLoad:
        arms = load_arm_specs("u", strategy_dir=strategy_dir)
        refused = (InputRefusal(arm="known", reason="no producer", unresolvable=("x",)),)
        arms = [replace(arm, slot=slot) for arm in arms]
        return RecipeLoad(slot, tuple(arms), refused if slot == "m" else (), ())

    for slot in "rms":
        shutil.copytree(strategy_dir / "arms" / "u", strategy_dir / "arms" / slot)
    (strategy_dir / "arms" / "m" / "known.yaml").touch()

    monkeypatch.setattr(strategy_check, "load_registrable_recipes", load)
    monkeypatch.setattr(strategy_check, "_DOCUMENTS", {})

    assert strategy_check.main([str(strategy_dir), "--refused", "m/known"]) == 0
    assert strategy_check.main([str(strategy_dir)]) == 1
    assert "arms/m/known: no producer" in capsys.readouterr().err
    assert strategy_check.strategy_faults(strategy_dir, refused=["m/known", "s/gone"]) == [
        "arms/s/gone: was not refused"
    ]
