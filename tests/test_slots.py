"""The slot registry: four slots, one engine, one config each.

The config must be the library's `ArenaConfig`, not a local look-alike that would drift from it.
"""

from __future__ import annotations

import datetime as dt

import pytest
from conftest import sessions_ending
from nousergon_lib.arena.arms import derive_arm_id
from nousergon_lib.arena.engine import ArenaConfig, ArenaConfigError

from crucible.slots import (
    SLOTS,
    SlotSpec,
    arena_config_for,
    get_slot,
    is_control_arm,
    promotable_arms,
)


def _registered_id(slot: str, name: str) -> str:
    """The id this arm carries in the register, derived by the library so that it follows its
    format.
    """
    return derive_arm_id(slot, name, {"name": name})


class TestRegistry:
    def test_the_four_slots_are_registered(self) -> None:
        """U is its own slot with its own scoring path, separate from the selection producer."""
        assert set(SLOTS) == {"u", "r", "m", "s"}

    def test_an_unknown_slot_raises_rather_than_returning_none(self) -> None:
        with pytest.raises(KeyError, match="unknown slot"):
            get_slot("x")

    @pytest.mark.parametrize("slot", ["u", "r", "m", "s"])
    def test_every_slot_yields_a_library_arena_config(self, slot: str) -> None:
        """A look-alike class would pass every value test and diverge when the library adds a
        field.
        """
        assert isinstance(arena_config_for(slot), ArenaConfig)


class TestConfiguredValues:
    @pytest.mark.parametrize("slot", ["u", "r", "m", "s"])
    def test_the_ruled_parameters_are_carried(self, slot: str) -> None:
        cfg = arena_config_for(slot)
        assert cfg.cap == 5
        assert cfg.grace_weeks == 4
        assert cfg.min_active_arms == 3
        assert cfg.retired_trailing_cycles == 8

    @pytest.mark.parametrize("slot", ["s"])
    def test_the_promotion_bar_is_four_anytime_valid_weeks(self, slot: str) -> None:
        """A new arm needs 4 paired weeks (20 trading days) against the incumbent and a lead that
        the anytime-valid sequence supports. Slots with their own rule are tested below.
        """
        assert get_slot(slot).promote_min_weeks == 4
        assert arena_config_for(slot).promote_min_weeks == 4
        assert arena_config_for(slot).promote_evidence == "anytime_valid"

    def test_the_r_slot_ranks_on_ir_with_point_evidence_at_four_weeks(self) -> None:
        """R's widths are experimental, so it ranks on the information ratio, for which the library
        requires `point` evidence.
        """
        cfg = arena_config_for("r")
        assert cfg.promote_min_weeks == 4
        assert cfg.promote_evidence == "point"
        assert cfg.promote_statistic == "information_ratio"

    def test_the_u_slot_promotes_the_point_estimate_leader_at_two_weeks(self) -> None:
        """A universe cut is decided again each week and is cheap to reverse, so a point-estimate
        lead is enough. Requiring anytime-valid support promoted nothing.
        """
        assert arena_config_for("u").promote_min_weeks == 2
        assert arena_config_for("u").promote_evidence == "point"

    def test_the_m_slot_promotes_an_arm_that_beats_every_arm_at_two_weeks(self) -> None:
        """After at least two weeks, an arm that beats the champion and every other challenger is
        promoted. Arms are compared over the weeks they have in common.
        """
        assert get_slot("m").promote_min_weeks == 2
        assert arena_config_for("m").promote_min_weeks == 2
        assert arena_config_for("m").promote_evidence == "point"
        assert arena_config_for("m").promote_against == "every_arm"

    @pytest.mark.parametrize("slot", ["u", "r", "m"])
    def test_every_point_slot_promotes_against_every_arm(self, slot: str) -> None:
        """Every slot on `point` evidence compares against every arm."""
        assert arena_config_for(slot).promote_evidence == "point"
        assert arena_config_for(slot).promote_against == "every_arm"

    def test_no_point_slot_is_left_on_the_incumbent(self) -> None:
        """Derived, not listed: a slot that moves to `point` evidence without
        `every_arm` fails here, which is how R slipped through when it moved."""
        stragglers = [
            slot
            for slot in SLOTS
            if arena_config_for(slot).promote_evidence == "point"
            and arena_config_for(slot).promote_against != "every_arm"
        ]
        assert stragglers == []

    @pytest.mark.parametrize("slot", ["s"])
    def test_the_anytime_valid_slots_still_promote_against_the_incumbent(self, slot: str) -> None:
        """The library refuses `every_arm` together with `anytime_valid`."""
        assert arena_config_for(slot).promote_against == "incumbent"

    @pytest.mark.parametrize("slot", ["u", "r", "m", "s"])
    def test_the_declared_bar_is_the_one_the_library_decides_on(self, slot: str) -> None:
        """The value a slot declares must be the one the engine reads, not a local copy beside a
        library default.
        """
        spec = get_slot(slot)
        cfg = arena_config_for(slot)
        assert spec.promote_min_weeks == cfg.promote_min_weeks
        assert spec.promote_evidence == cfg.promote_evidence
        assert spec.promote_against == cfg.promote_against

    @pytest.mark.parametrize("slot", ["u", "r"])
    def test_a_selection_slot_is_never_benchmarked_against_spy(self, slot: str) -> None:
        """A selection stage is graded against the population it drew from. SPY can invert wins and
        losses. The library refuses SPY here, and crucible must not route around that.
        """
        assert arena_config_for(slot).benchmark == "population"

    def test_the_library_refuses_a_selection_slot_benchmarked_on_spy(self) -> None:
        with pytest.raises(ArenaConfigError, match="population|SPY"):
            ArenaConfig(slot="r", slot_kind="selection_producer", benchmark="SPY")

    def test_s_is_benchmarked_against_spy_and_that_is_correct(self) -> None:
        """S is a strategy slot, not a selection stage, so the population rule does not apply to
        it.
        """
        assert arena_config_for("s").benchmark == "SPY"


class TestControlArms:
    """A planted-edge arm and a pure-noise arm are graded beside the real arms every cycle. If they
    do not rank in the expected order, the grader is broken and the cycle's verdicts are void.
    """

    @pytest.mark.parametrize("slot", ["u", "r", "m", "s"])
    def test_every_slot_declares_a_planted_and_a_null_control(self, slot: str) -> None:
        controls = get_slot(slot).control_arms
        assert len(controls) == 2
        assert {c.kind for c in controls} == {"planted", "null"}
        assert all(c.control for c in controls)

    def test_control_arms_are_excluded_from_the_pointer(self) -> None:
        """The planted arm looks at next-period returns, so promoting it would put a look-ahead in
        production. Uses registered ids, because bare names never occur there.
        """
        spec = get_slot("r")
        controls = [_registered_id("r", c.arm_id) for c in spec.control_arms]
        real = [_registered_id("r", n) for n in ("arm_real_a", "arm_real_b")]
        assert all(":" in arm and len(arm.split(":")) == 3 for arm in controls + real)

        assert promotable_arms(spec, controls + real) == real

    def test_the_exclusion_matches_the_real_registered_id_not_the_literal(self) -> None:
        """`ControlArm.arm_id` is the bare name and the register holds the hashed id, so the
        exclusion must match on the name part.
        """
        spec = get_slot("m")
        literal = spec.control_arms[0].arm_id
        registered = _registered_id("m", literal)

        assert registered != literal
        assert registered.split(":")[1] == literal
        assert is_control_arm(spec, registered)
        assert is_control_arm(spec, literal)
        assert promotable_arms(spec, [registered]) == []

    def test_an_unparseable_arm_id_is_refused_not_reported_as_a_non_control(self) -> None:
        """Answering "not a control" for an unknown id shape could let the look-ahead arm reach the
        pointer.
        """
        spec = get_slot("m")
        for bad in ("m:control_planted_m", "m:control_planted_m:hash:extra", "m::hash"):
            with pytest.raises(ValueError, match="arm_id"):
                is_control_arm(spec, bad)

    def test_control_arms_do_not_consume_the_cap(self) -> None:
        """The cap of 5 is for competing arms. Counting the two controls would make it 3."""
        spec = get_slot("r")
        controls = [_registered_id("r", c.arm_id) for c in spec.control_arms]
        real = [_registered_id("r", f"arm_{i}") for i in range(5)]
        assert len(promotable_arms(spec, controls + real)) == spec.arena.cap

    def test_a_control_arm_cannot_be_registered_without_the_flag(self) -> None:
        """`control: true` is what excludes it. A control arm whose flag was
        forgotten is a look-ahead arm in the promotion pool."""
        from crucible.slots import ControlArm

        with pytest.raises(ValueError, match="control"):
            ControlArm(arm_id="c", kind="planted", control=False)

    def test_an_unknown_control_kind_is_refused(self) -> None:
        from crucible.slots import ControlArm

        with pytest.raises(ValueError, match="planted|null"):
            ControlArm(arm_id="c", kind="mostly_planted")


class TestIsControlArmIsRegisterBacked:
    """Given a register, the recorded control flag outranks the name match in both directions.

    A shared name must not exclude a real arm, and emptying `SlotSpec.control_arms` must not let
    a real control in.
    """

    def test_a_filed_non_control_recipe_whose_name_collides_with_a_control_is_not_excluded(
        self,
    ) -> None:
        from nousergon_lib.arena import ArmRegister

        from crucible.slots.arms import ArmSpec, register_arms

        spec = get_slot("m")
        collider_name = spec.control_arms[0].arm_id  # e.g. "control_planted_m"
        filed = ArmSpec(
            name=collider_name,
            slot="m",
            ranker="momentum_sleeve",
            params={"not": "a control, just a name collision"},
            registered_at="2026-09-01",
            control=False,
        )
        register, _ = register_arms(ArmRegister(), [filed], filed_on="2026-08-28")
        registered_id = filed.arm_id

        assert is_control_arm(spec, registered_id), (
            "sanity: the NAME-ONLY fallback (no register) still matches the colliding name"
        )
        assert not is_control_arm(spec, registered_id, register), (
            "the record says control=False; a name collision must not override it once "
            "the arm is registered"
        )

    def test_a_control_is_excluded_by_its_record_even_if_control_arms_is_emptied(self) -> None:
        import dataclasses

        from nousergon_lib.arena import ArmRegister

        from crucible.slots.arms import control_specs, register_arms

        spec = get_slot("m")
        controls = control_specs(spec)
        register, _ = register_arms(ArmRegister(), controls, filed_on="2026-08-28")
        emptied = dataclasses.replace(spec, control_arms=())

        for control in controls:
            assert is_control_arm(emptied, control.arm_id, register), (
                f"{control.arm_id} is control=True on its own record; emptying "
                "SlotSpec.control_arms must not un-exclude it"
            )
        # Without a register, only the name match is left, and an emptied `control_arms` misses the
        # control.
        assert not is_control_arm(emptied, controls[0].arm_id)


class TestControlArmsExcludedFromRetirementMath:
    """Controls are registered with the library's `control` flag, so they do not count when arms are
    retired.
    """

    def test_register_arms_carries_the_control_flag_onto_the_registered_record(
        self,
    ) -> None:
        """`register_arms` must forward `ArmSpec.control`, or every control registers as a real
        arm.
        """
        from nousergon_lib.arena import ArmRegister

        from crucible.slots.arms import control_specs, register_arms

        spec = get_slot("r")
        controls = control_specs(spec)
        register, _ = register_arms(ArmRegister(), controls, filed_on="2026-08-28")
        for control in controls:
            assert register.state(control.arm_id).record.control is True, (
                f"{control.arm_id} was registered with control=False; register_arms "
                "dropped ArmSpec.control on the way into ArmRegister.register()"
            )

    def test_a_controls_pairwise_win_does_not_count_toward_a_real_arms_retirement_cap(
        self,
    ) -> None:
        """`beaten` loses to 4 real arms, one short of the cap of 5, and to both controls. Counting
        the controls would make 6 losses and retire it.
        """
        from nousergon_lib.arena import ArmRegister, ArmSeries
        from nousergon_lib.arena.engine import run_cycle

        from crucible.slots.arms import CONTROL_REGISTERED_AT, ArmSpec, control_specs, register_arms

        spec = get_slot("r")
        assert spec.arena.cap == 5, "fixture assumes r's cap is 5 real beaters short one"

        real_names = ["beaten"] + [f"beater_{i}" for i in range(spec.arena.cap - 1)]
        real_specs = [
            ArmSpec(
                name=name,
                slot="r",
                ranker="momentum_sleeve",
                params={},
                registered_at=CONTROL_REGISTERED_AT,
            )
            for name in real_names
        ]
        controls = control_specs(spec)
        register, by_id = register_arms(ArmRegister(), real_specs + controls, filed_on="2026-08-28")
        control_by_kind = {c.control_kind: c.arm_id for c in controls}

        dates = [d.isoformat() for d in sessions_ending(dt.date(2026, 8, 28), 3)]
        beaten_id = real_specs[0].arm_id
        beater_ids = [s.arm_id for s in real_specs[1:]]

        series_by_arm = {
            beaten_id: ArmSeries(arm_id=beaten_id, scores=dict.fromkeys(dates, 0.0)),
            **{a: ArmSeries(arm_id=a, scores=dict.fromkeys(dates, 1.0)) for a in beater_ids},
            control_by_kind["planted"]: ArmSeries(
                arm_id=control_by_kind["planted"], scores=dict.fromkeys(dates, 2.0)
            ),
            control_by_kind["null"]: ArmSeries(
                arm_id=control_by_kind["null"], scores=dict.fromkeys(dates, 3.0)
            ),
        }

        cycle = run_cycle(
            config=spec.arena,
            as_of=dt.date(2026, 8, 28).isoformat(),
            register=register,
            series_by_arm=series_by_arm,
            incumbent=None,
        )

        verdict = next(v for v in cycle.retirements if v.arm_id == beaten_id)
        assert verdict.pairwise_losses == len(beater_ids), (
            f"expected {len(beater_ids)} real losses excluding both controls' wins, "
            f"got {verdict.pairwise_losses} — a control's win is being counted toward the cap"
        )
        assert not verdict.retire, (
            "beaten lost to only 4 real arms (cap is 5); it must not be retired unless "
            "a control's win is (incorrectly) counted toward the cap"
        )
        assert not any(v.arm_id in control_by_kind.values() for v in cycle.retirements), (
            "a control arm must never receive a retirement verdict at all (§10.1)"
        )


class TestSpecIntegrity:
    def test_a_slot_spec_is_frozen(self) -> None:
        """A mutable spec could differ between two readers in the same process."""
        spec = get_slot("r")
        with pytest.raises(Exception):  # noqa: B017 - dataclass raises FrozenInstanceError
            spec.cap = 1  # type: ignore[misc]

    def test_the_promotion_bar_is_immutable_and_validated_by_the_library(self) -> None:
        """`SlotSpec` declares `promote_min_weeks` and `promote_evidence`, and only the library
        checks them. A bad value is refused when `arena` is constructed.
        """
        spec = get_slot("r")
        with pytest.raises(Exception):  # noqa: B017 - dataclass raises FrozenInstanceError
            spec.promote_min_weeks = 1  # type: ignore[misc]
        with pytest.raises(Exception):  # noqa: B017 - dataclass raises FrozenInstanceError
            spec.promote_evidence = "point"  # type: ignore[misc]
        bad = SlotSpec(
            slot="r",
            slot_kind="selection_producer",
            benchmark="population",
            module="research",
            promote_min_weeks=0,
        )
        with pytest.raises(ArenaConfigError, match="promote_min_weeks"):
            _ = bad.arena
        bad_evidence = SlotSpec(
            slot="r",
            slot_kind="selection_producer",
            benchmark="population",
            module="research",
            promote_evidence="whenever",
        )
        with pytest.raises(ArenaConfigError, match="promote_evidence"):
            _ = bad_evidence.arena

    def test_the_library_refuses_promote_min_weeks_below_one(self) -> None:
        """`SlotSpec` does not repeat this check, so the library's `ArenaConfigError` is the only
        refusal.
        """
        with pytest.raises(ArenaConfigError, match="promote_min_weeks"):
            ArenaConfig(
                slot="r",
                slot_kind="selection_producer",
                benchmark="population",
                promote_min_weeks=0,
            )
