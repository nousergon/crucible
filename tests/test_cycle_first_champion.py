"""A slot with no champion wins its first one on evidence, in `experiment.grade`.

`crucible.slots.cycle.run_grade` puts the null control in as the baseline incumbent, so a real
arm must beat it. The baseline is exempt from the control veto, is recorded as a substitute, and
is never itself promoted.
"""

from __future__ import annotations

import json

from conftest import seed_data_daily, sessions_ending

from crucible.champion import (
    CHAMPION_SCHEMA_VERSION,
    ChampionPointer,
    read_champion_etag,
    write_champion,
)
from crucible.config import Settings
from crucible.keys import arena_cycle_key
from crucible.runner import run_job
from crucible.slots import get_slot, universe
from crucible.slots.arms import control_specs, load_arm_specs
from crucible.slots.cycle import (
    BASELINE_CONTROL_KIND,
    INCUMBENT_SOURCE_FIELD,
    baseline_control_arm,
)

HORIZON = 21
DECISION_DATES = 6


def _control_ids(slot: str) -> dict[str, str]:
    """Kind -> registered arm id, exactly as `run_grade` addresses them."""
    return {c.control_kind: c.arm_id for c in control_specs(get_slot(slot))}


class TestBaselineControlArm:
    """The baseline is chosen by the control's kind, not the register's `control` flag. Never the
    planted control: it ranks on realized forward returns, so beating it proves nothing.
    """

    def test_the_null_control_is_the_baseline(self) -> None:
        spec = get_slot("u")
        ids = _control_ids("u")
        series_by_arm = dict.fromkeys([ids["planted"], ids["null"], "u:real:0123456789ab"], None)
        assert baseline_control_arm(spec, series_by_arm) == ids["null"]

    def test_the_planted_control_is_never_the_baseline(self) -> None:
        spec = get_slot("u")
        ids = _control_ids("u")
        series_by_arm = dict.fromkeys([ids["planted"], "u:real:0123456789ab"], None)
        assert baseline_control_arm(spec, series_by_arm) is None

    def test_an_unscored_null_control_is_no_baseline(self) -> None:
        """Nothing scored yet means an empty slot, not an error; the engine states its own
        reason.
        """
        assert baseline_control_arm(get_slot("u"), {}) is None

    def test_the_baseline_kind_is_the_null_control(self) -> None:
        assert BASELINE_CONTROL_KIND == "null"


def _pointer(slot: str, arm_id: str, *, as_of: str) -> ChampionPointer:
    return ChampionPointer(
        schema_version=CHAMPION_SCHEMA_VERSION,
        slot=slot,
        arm_id=arm_id,
        as_of=as_of,
        decided_at=f"{as_of}T02:00:00Z",
        run_id="01JG0000000000000000000000",
        code_sha="a" * 40,
        promotion_source="evidence",
        manifest_key=f"runs/promote/{as_of}/run.json",
        evidence={"status": "decided", "moved": True, "paired_dates": 40},
        attestation=None,
    )


class TestRunGradeSubstitutesTheBaseline:
    """Produce a few U-slot decision days, grade with and without a seated champion, and check the
    cycle.
    """

    def _grade(self, store, source, strategy_dir, cycle_date, tmp_path, *, seed_champion: bool):
        settings = Settings(
            store_uri=str(tmp_path / "store"),
            arctic_bucket="unused-in-this-test",
            strategy_dir=strategy_dir,
            origins={"store_uri": "test", "strategy_dir": "test"},
        )
        sessions = sessions_ending(cycle_date, HORIZON + DECISION_DATES + 1)
        decision_days = sessions[:DECISION_DATES]

        seed_data_daily(store, source, [*decision_days, cycle_date])
        for day in decision_days:
            run_job(
                "experiment.run",
                lambda c: universe.produce(c, settings=settings),
                store=store,
                trading_day=day,
            )
        if seed_champion:
            seeded = load_arm_specs("u", strategy_dir=strategy_dir)[0].arm_id
            write_champion(
                store,
                _pointer("u", seeded, as_of=decision_days[-1].isoformat()),
                expected=read_champion_etag(store, "u"),
            )

        result: dict = {}

        def job(ctx):
            result.update(universe.grade(ctx, settings=settings))

        run_job("experiment.grade", job, store=store, trading_day=cycle_date)
        cycle = json.loads(store.get_bytes(arena_cycle_key("u", cycle_date.isoformat())))
        return result, cycle

    def test_a_cold_slot_grades_against_the_null_control_not_a_cold_start(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """With `incumbent=None` the library decides `bootstrap`, which promotion refuses."""
        result, cycle = self._grade(
            store, source, strategy_dir, cycle_date, tmp_path, seed_champion=False
        )
        null_control = _control_ids("u")["null"]
        assert cycle["decision"]["incumbent"] == null_control
        assert cycle["decision"]["status"] != "bootstrap"
        assert result["pointer"]["incumbent"] == null_control

    def test_the_cycle_records_that_the_incumbent_was_a_substituted_baseline(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """A reader can tell a slot graded against noise from one graded against a champion."""
        result, cycle = self._grade(
            store, source, strategy_dir, cycle_date, tmp_path, seed_champion=False
        )
        record = cycle[INCUMBENT_SOURCE_FIELD]
        assert record["source"] == "baseline_control"
        assert record["arm_id"] == _control_ids("u")["null"]
        assert record["baseline_control_kind"] == BASELINE_CONTROL_KIND
        assert record["reason"]
        assert result[INCUMBENT_SOURCE_FIELD] == record

    def test_the_baseline_is_exempt_from_the_control_veto(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """An ineligible incumbent would force the pointer to whatever ranked first. The planted
        control is never exempt.
        """
        _, cycle = self._grade(
            store, source, strategy_dir, cycle_date, tmp_path, seed_champion=False
        )
        ids = _control_ids("u")
        ineligible = cycle["decision"]["ineligible"]
        assert ids["null"] not in ineligible
        assert ids["planted"] in ineligible
        assert any(c["name"] == "not_a_control_arm" for c in ineligible[ids["planted"]])

    def test_the_baseline_is_never_itself_promoted(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """`moved` is false when the baseline wins, and it stays out of the promotable pool."""
        result, cycle = self._grade(
            store, source, strategy_dir, cycle_date, tmp_path, seed_champion=False
        )
        null_control = _control_ids("u")["null"]
        decision = cycle["decision"]
        if decision["champion"] == null_control:
            assert decision["moved"] is False, (
                "the baseline holding the pointer is a NON-promotion; a `moved` "
                "decision naming a control arm is a look-ahead one write away "
                "from the trader contract"
            )
        assert null_control not in result["promotable_arms"]
        assert null_control not in cycle["promotable_arms"]

    def test_a_seated_champion_is_still_the_incumbent_and_the_null_is_vetoed(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """The substitution applies only when the slot has no champion."""
        seeded = load_arm_specs("u", strategy_dir=strategy_dir)[0].arm_id
        _, cycle = self._grade(
            store, source, strategy_dir, cycle_date, tmp_path, seed_champion=True
        )
        ids = _control_ids("u")
        assert cycle["decision"]["incumbent"] == seeded
        assert cycle[INCUMBENT_SOURCE_FIELD]["source"] == "champion_pointer"
        assert cycle[INCUMBENT_SOURCE_FIELD]["baseline_control_kind"] is None
        assert ids["null"] in cycle["decision"]["ineligible"]
