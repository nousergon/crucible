"""strategy#110: the S slot races its challengers at a corrected level."""

from __future__ import annotations

import dataclasses

import pytest
from nousergon_lib.arena.engine import ArenaConfigError, promotion_level

from crucible.slots import (
    EVIDENCE_ANYTIME_VALID,
    MULTIPLICITY_BONFERRONI,
    MULTIPLICITY_NONE,
    SLOTS,
)


def test_s_runs_each_challenger_at_alpha_over_the_number_racing() -> None:
    arena = SLOTS["s"].arena
    assert arena.promote_evidence == EVIDENCE_ANYTIME_VALID
    assert arena.multiplicity == MULTIPLICITY_BONFERRONI
    assert promotion_level(arena, 4) == pytest.approx(0.05 / 4)


@pytest.mark.parametrize("slot", ["u", "r", "m"])
def test_point_slots_keep_no_correction(slot: str) -> None:
    assert SLOTS[slot].arena.multiplicity == MULTIPLICITY_NONE


def test_a_correction_on_a_point_slot_is_refused() -> None:
    spec = dataclasses.replace(SLOTS["u"], multiplicity=MULTIPLICITY_BONFERRONI)
    with pytest.raises(ArenaConfigError):
        _ = spec.arena
