"""Grading: arms are scored independently, the planted and null controls prove the grader measures
something, and a replay gives the same result.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest
from conftest import seed_data_daily, sessions_ending
from nousergon_lib.arena.window import ArmSeries, pair_on_common_window

from crucible.cli import main
from crucible.config import Settings
from crucible.data import run_daily
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.keys import arena_cycle_key, shadow_key, verdict_key
from crucible.runner import run_job
from crucible.slots import universe
from crucible.slots.cycle import MissingArtifactError
from crucible.slots.grading import (
    CONTROL_PLANTED_IC,
    CROSS_SECTION_MIN_NAMES,
    ForwardReturnWindow,
    GraderControlError,
    PopulationIntegrityError,
    RankICSkip,
    ScoredCrossSection,
    SelectionMissError,
    assert_controls_ordered,
    assert_label_control,
    control_selection,
    cross_section_key,
    cross_section_settled_key,
    forward_returns,
    produce_cross_section,
    reference_forward_returns,
    score_selection,
    settle_cross_section,
    spearman_ic,
    write_cross_section,
    write_cross_section_settled,
)

#: Enough dates that a 21-session horizon has settled for several of them by the cycle date.
DECISION_DATES = 6
HORIZON = 21


def _control_ids() -> dict[str, str]:
    """Kind -> the control's REGISTERED arm id, as the cycle addresses it."""
    from crucible.slots import get_slot
    from crucible.slots.arms import control_specs

    return {c.control_kind: c.arm_id for c in control_specs(get_slot("u"))}


def _settings(strategy_dir, store_root) -> Settings:
    return Settings(
        store_uri=str(store_root),
        arctic_bucket="unused-in-this-test",
        strategy_dir=strategy_dir,
        origins={"store_uri": "test", "strategy_dir": "test"},
    )


def _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path):
    """Compile the panel, produce shadows on several past dates, and return settings."""
    settings = _settings(strategy_dir, tmp_path / "store")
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
    return settings, decision_days


class TestScoreIsCountMatchedAgainstThePopulation:
    def test_alpha_is_the_selection_mean_minus_the_population_mean(self) -> None:
        returns = {"A": 0.10, "B": 0.05, "C": -0.05, "D": -0.10}
        score, detail = score_selection(("A", "B"), tuple(returns), returns)
        assert score == pytest.approx(0.075 - 0.0)
        assert detail["n_selected_settled"] == 2
        assert detail["n_population_settled"] == 4

    def test_an_unsettled_name_is_excluded_not_scored_as_flat(self) -> None:
        returns = {"A": 0.10, "B": 0.05, "C": -0.05}
        score, detail = score_selection(("A", "DELISTED"), tuple(returns), returns)
        assert detail["n_selected"] == 2
        assert detail["n_selected_settled"] == 1
        assert score == pytest.approx(0.10 - (0.10 + 0.05 - 0.05) / 3)

    def test_a_selection_with_nothing_settled_is_a_MISS_not_a_slot_failure(self) -> None:
        """An arm whose picks cannot be scored, against an intact population, is a miss for that arm
        only.
        """
        with pytest.raises(SelectionMissError) as exc:
            score_selection(("GONE",), ("A", "B", "C"), {"A": 0.1, "B": 0.2, "C": 0.0})
        assert "MISS" in str(exc.value)
        assert not isinstance(exc.value, PopulationIntegrityError)

    def test_an_unusable_population_is_compromised_inputs_not_a_miss(self) -> None:
        """Every arm is benchmarked against the population, so a broken one fails the whole run."""
        with pytest.raises(PopulationIntegrityError, match="not a benchmark"):
            score_selection(("A",), ("A",), {"A": 0.1})

    def test_the_population_is_judged_before_the_selection(self) -> None:
        """When both fail, a miss would hide broken inputs behind "this arm had nothing to say"."""
        with pytest.raises(PopulationIntegrityError):
            score_selection(("GONE",), ("A",), {"A": 0.1})

    def test_an_unsettled_horizon_raises_and_names_what_is_missing(
        self, source, cycle_date
    ) -> None:
        panel = source.load_panel(end=cycle_date, lookback_days=1200)
        with pytest.raises(ValueError, match="has not settled"):
            forward_returns(panel, start=cycle_date, horizon_trading_days=HORIZON)


class TestI9745NoCrossArmIntersection:
    def test_an_arm_with_no_shadow_does_not_null_another_arms_paired_figure(self) -> None:
        """Scoring only the dates every arm shares would let one arm with no shadow empty every
        other arm's figure.
        """
        champion = ArmSeries(
            arm_id="u:champion:aaa", scores={"2026-08-03": 0.01, "2026-08-04": 0.02}
        )
        challenger = ArmSeries(
            arm_id="u:challenger:bbb", scores={"2026-08-03": 0.03, "2026-08-04": 0.01}
        )
        starved = ArmSeries(arm_id="u:starved:ccc", scores={})

        window = pair_on_common_window(challenger, champion, min_dates=1)
        assert window.measurable
        assert window.n_dates == 2
        assert window.mean_diff == pytest.approx(0.005)

        # The starved arm is still supplied; its presence must not change the pair above.
        starved_window = pair_on_common_window(starved, champion, min_dates=1)
        assert not starved_window.measurable
        assert window.mean_diff == pytest.approx(0.005)

    def test_a_starved_arm_reaches_the_cycle_with_an_empty_series_not_a_zero(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        # Remove one arm's shadows entirely.
        from crucible.slots.arms import load_arm_specs

        specs = load_arm_specs("u", strategy_dir=strategy_dir)
        starved = specs[0]
        for day in decision_days:
            path = tmp_path / "store" / shadow_key(starved.arm_id, day.isoformat())
            path.unlink()

        result: dict = {}

        def job(ctx):
            result.update(universe.grade(ctx, settings=settings))

        run_job("experiment.grade", job, store=store, trading_day=cycle_date)

        cycle = json.loads(store.get_bytes(arena_cycle_key("u", cycle_date.isoformat())))
        ladders = {ladder["arm_id"]: ladder for ladder in cycle["ladders"]}
        assert starved.arm_id in ladders, "a starved arm is scored, not dropped"

        survivor_ids = {s.arm_id for s in specs if s.arm_id != starved.arm_id}
        verdicts = cycle["ranking"]["verdicts"]

        starved_pairs = [
            v for v in verdicts if starved.arm_id in (v["arm_a"], v["arm_b"]) and v["n_dates"] > 0
        ]
        assert not starved_pairs, (
            "the starved arm shares no dates with anything, so every pair it is in must "
            "be unmeasurable"
        )

        survivor_pairs = [
            v for v in verdicts if v["arm_a"] in survivor_ids and v["arm_b"] in survivor_ids
        ]
        assert survivor_pairs, "the surviving arms must still be compared with each other"
        # An arm with no shadow must not empty the pairs between arms that did produce.
        assert all(v["n_dates"] > 0 for v in survivor_pairs), (
            "every pair between two arms that both produced must keep its own window."
        )
        assert all(v["unmeasurable_reason"] is None for v in survivor_pairs)


class TestControlArms:
    def test_the_planted_control_outranks_the_null_control(self) -> None:
        returns = {f"T{i:03d}": (i - 50) / 500.0 for i in range(100)}
        planted = control_selection("planted", returns, top_n=10, seed=20260828)
        null = control_selection("null", returns, top_n=10, seed=20260828)
        planted_score, _ = score_selection(planted, tuple(returns), returns)
        null_score, _ = score_selection(null, tuple(returns), returns)
        assert planted_score > null_score, (
            f"the planted arm's signal is constructed with an IC of {CONTROL_PLANTED_IC} "
            "against the realized return; a grader that cannot see it cannot see a real "
            "edge either"
        )
        assert planted_score > 0

    def test_the_controls_are_seeded_so_a_replay_reproduces_them(self) -> None:
        returns = {f"T{i:03d}": (i - 50) / 500.0 for i in range(100)}
        first = control_selection("planted", returns, top_n=10, seed=42)
        second = control_selection("planted", returns, top_n=10, seed=42)
        assert first == second

    def test_a_broken_grader_voids_the_cycle_rather_than_publishing_it(self) -> None:
        """The negative result the control exists to be able to produce."""
        control_ids = _control_ids()
        planted, null = control_ids["planted"], control_ids["null"]
        inverted = {
            planted: ArmSeries(arm_id=planted, scores={"2026-08-03": -0.05}),
            null: ArmSeries(arm_id=null, scores={"2026-08-03": 0.05}),
        }
        with pytest.raises(GraderControlError, match="did not outrank"):
            assert_controls_ordered(control_ids, inverted, slot="u")

    def test_an_unscored_control_is_an_unverified_grader(self) -> None:
        control_ids = _control_ids()
        planted = control_ids["planted"]
        with pytest.raises(GraderControlError, match="were not scored this cycle"):
            assert_controls_ordered(
                control_ids,
                {planted: ArmSeries(arm_id=planted, scores={"2026-08-03": 0.05})},
                slot="u",
            )

    def test_a_control_never_takes_the_pointer(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, _ = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(universe.grade(c, settings=settings)),
            store=store,
            trading_day=cycle_date,
        )
        champion = result["pointer"]["champion"]
        assert champion not in set(_control_ids().values())
        ineligible = result["pointer"]["ineligible"]
        assert any("control" in str(v) for v in ineligible.values()), (
            "the refusal must appear in the cycle artifact, not only in code"
        )


class TestLabelControl:
    """The planted and null controls share the real arms' `returns`, so an error in
    :func:`forward_returns` moves both alike and their margin cannot show it. These tests check
    the labels themselves.
    """

    def test_the_two_label_constructions_agree_on_a_healthy_panel(self, source, cycle_date) -> None:
        """The control's positive case: it must not fire on a correct run, or
        it would be a gate nobody could leave switched on."""
        panel = source.load_panel(end=cycle_date, lookback_days=1200)
        start = sessions_ending(cycle_date, HORIZON + 2)[0]
        window = forward_returns(panel, start=start, horizon_trading_days=HORIZON)
        reference = reference_forward_returns(panel, start=start, horizon_trading_days=HORIZON)
        detail = assert_label_control(
            window, reference, slot="u", declared_horizon_trading_days=HORIZON
        )
        assert detail["n_names"] > 0
        assert detail["horizon_trading_days"] == HORIZON
        assert detail["max_relative_disagreement"] == pytest.approx(0.0, abs=1e-12)

    def test_a_horizon_that_is_not_the_declared_one_voids_the_cycle(
        self, source, cycle_date
    ) -> None:
        """Labels measured over 5 sessions must not be published by a cycle that declares 21."""
        panel = source.load_panel(end=cycle_date, lookback_days=1200)
        start = sessions_ending(cycle_date, HORIZON + 2)[0]
        short = forward_returns(panel, start=start, horizon_trading_days=5)
        reference = reference_forward_returns(panel, start=start, horizon_trading_days=HORIZON)
        with pytest.raises(GraderControlError, match="span 5 session"):
            assert_label_control(short, reference, slot="u", declared_horizon_trading_days=HORIZON)

    def test_a_corrupted_label_value_voids_the_cycle(self, source, cycle_date) -> None:
        """The session count is right but the numbers are wrong, which the control margin cannot
        see.
        """
        panel = source.load_panel(end=cycle_date, lookback_days=1200)
        start = sessions_ending(cycle_date, HORIZON + 2)[0]
        window = forward_returns(panel, start=start, horizon_trading_days=HORIZON)
        reference = reference_forward_returns(panel, start=start, horizon_trading_days=HORIZON)
        victim = sorted(window.returns)[0]
        corrupted = dict(window.returns)
        corrupted[victim] = corrupted[victim] + 0.01
        with pytest.raises(GraderControlError, match="disagree by"):
            assert_label_control(
                ForwardReturnWindow(
                    start=window.start,
                    end=window.end,
                    horizon_trading_days=window.horizon_trading_days,
                    returns=corrupted,
                ),
                reference,
                slot="u",
                declared_horizon_trading_days=HORIZON,
            )

    def test_a_name_present_in_only_one_construction_voids_the_cycle(self) -> None:
        """A silently dropped or silently invented ticker means the selection
        and its benchmark were drawn from different cross-sections."""
        window = ForwardReturnWindow(
            start="2026-07-01",
            end="2026-07-31",
            horizon_trading_days=21,
            returns={"A": 0.1, "B": 0.2},
        )
        with pytest.raises(GraderControlError, match="WHICH names settled"):
            assert_label_control(window, {"A": 0.1}, slot="u", declared_horizon_trading_days=21)

    def test_a_mutated_label_horizon_fails_the_whole_grade_run(
        self, store, source, strategy_dir, cycle_date, tmp_path, monkeypatch
    ) -> None:
        """Through the real cycle: a wrong horizon must fail the run, not publish verdicts claiming
        21 sessions.
        """
        settings, _ = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)

        from crucible.slots import cycle as cycle_module

        real = cycle_module.forward_returns

        def five_session_labels(panel, *, start, horizon_trading_days):
            return real(panel, start=start, horizon_trading_days=5)

        monkeypatch.setattr(cycle_module, "forward_returns", five_session_labels)
        with pytest.raises(GraderControlError, match="span 5 session"):
            run_job(
                "experiment.grade",
                lambda c: universe.grade(c, settings=settings),
                store=store,
                trading_day=cycle_date,
                transient_retry=False,
            )

    def test_a_verdict_states_the_horizon_THE_PANEL_actually_walked(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """Comparing with the constant passed in would pass for any implementation, so this counts
        the panel sessions between the anchor and the settle date the verdict names.
        """
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        run_job(
            "experiment.grade",
            lambda c: universe.grade(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        from crucible.slots.arms import load_arm_specs

        arm = load_arm_specs("u", strategy_dir=strategy_dir)[0]
        settled = decision_days[0].isoformat()
        verdict = json.loads(store.get_bytes(verdict_key(arm.arm_id, settled)))

        panel = source.load_panel(end=cycle_date, lookback_days=1200)
        sessions = sorted({str(d) for d in panel["trading_day"].unique()})
        walked = sessions.index(verdict["settled_on"]) - sessions.index(verdict["trading_day"])
        assert verdict["horizon_trading_days"] == walked, (
            "the horizon a verdict claims must be a property of the returns behind it"
        )
        assert walked == HORIZON


class TestOneBrokenArmDoesNotTakeTheSlotDown:
    """One arm whose picks are all delisted must not stop the cycle and verdicts of the healthy
    arms.
    """

    @staticmethod
    def _break_one_arm(store, tmp_path, strategy_dir, day, *, population=None):
        """Rewrite one arm's shadow so every name it picked is unscoreable."""
        from crucible.slots.arms import load_arm_specs

        specs = load_arm_specs("u", strategy_dir=strategy_dir)
        broken = specs[0]
        path = tmp_path / "store" / shadow_key(broken.arm_id, day.isoformat())
        shadow = json.loads(path.read_text())
        shadow["selection"] = ["DELISTED1", "DELISTED2"]
        if population is not None:
            shadow["population"] = population
        path.write_text(json.dumps(shadow, indent=2, sort_keys=True))
        return broken, specs

    def test_an_all_delisted_selection_is_a_miss_and_the_slot_still_grades(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        day = decision_days[0]
        broken, specs = self._break_one_arm(store, tmp_path, strategy_dir, day)

        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(universe.grade(c, settings=settings)),
            store=store,
            trading_day=cycle_date,
        )

        # Recorded as a miss, by arm and date: a silent gap would look the same as a genuine zero.
        assert result["misses"] == {broken.arm_id: [day.isoformat()]}
        assert day.isoformat() not in result["unsettled"].get(broken.arm_id, []), (
            "a miss is not an unsettled horizon; the two are separate events"
        )

        # ... and it is a miss for THAT ARM ON THAT DATE only.
        cycle = json.loads(store.get_bytes(arena_cycle_key("u", cycle_date.isoformat())))
        ladders = {ladder["arm_id"]: ladder for ladder in cycle["ladders"]}
        assert broken.arm_id in ladders, "a missing arm is still scored, not dropped"
        assert not store.exists(verdict_key(broken.arm_id, day.isoformat())), (
            "an unscoreable date must not get a verdict — scoring it as zero would "
            "credit a delisting as a flat month"
        )
        for other in specs[1:]:
            assert store.exists(verdict_key(other.arm_id, day.isoformat())), (
                "one arm's miss must not cost a healthy arm its verdict for the same "
                "date: that is the whole defect"
            )
        # The arm keeps its other dates. A miss costs one observation, not a series.
        assert store.exists(verdict_key(broken.arm_id, decision_days[1].isoformat()))

    def test_a_population_that_cannot_form_a_benchmark_still_fails_the_slot(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """Surviving one bad arm must not hide bad shared inputs: those fail the run."""
        from nousergon_lib.arena.engine import TrainingIntegrityError

        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        day = decision_days[0]
        self._break_one_arm(store, tmp_path, strategy_dir, day, population=["T000"])

        with pytest.raises(TrainingIntegrityError, match="compromised"):
            run_job(
                "experiment.grade",
                lambda c: universe.grade(c, settings=settings),
                store=store,
                trading_day=cycle_date,
                transient_retry=False,
            )


class TestReplayDeterminism:
    def test_grading_the_same_date_twice_reproduces_the_verdict(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        run_job(
            "experiment.grade",
            lambda c: universe.grade(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        first = store.get_bytes(arena_cycle_key("u", cycle_date.isoformat())).decode()
        first_verdicts = {
            k: store.get_bytes(k)
            for k in store.list_keys("experiments/")
            if k.endswith("verdict.json")
        }

        run_job(
            "experiment.grade",
            lambda c: universe.grade(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        second = store.get_bytes(arena_cycle_key("u", cycle_date.isoformat())).decode()
        second_verdicts = {
            k: store.get_bytes(k)
            for k in store.list_keys("experiments/")
            if k.endswith("verdict.json")
        }

        assert first_verdicts == second_verdicts, "a replayed verdict must be byte-identical"
        # Two runs of the same cycle also share `as_of`, because the artifact is keyed by it.
        assert (
            json.loads(first)["decision"]["champion"] == json.loads(second)["decision"]["champion"]
        )
        assert json.loads(first)["ladders"] == json.loads(second)["ladders"]


class TestDryRunReachesTheArenaCycleWrite:
    """`experiment.grade --dry-run` runs the real grade against a store that captures writes. It
    must show whether replaying a past day would rewrite that day's `arena_cycle.json`, which the
    gate reads to decide whether every arm was scored.
    """

    def test_a_dry_run_reaches_the_cycle_write_and_performs_none_of_it(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        from crucible.store import begin_capture, end_capture

        settings, _decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        before = sorted(store.list_keys())

        ledger = begin_capture()
        try:
            main(
                [
                    "experiment.grade",
                    "--slot",
                    "u",
                    "--date",
                    cycle_date.isoformat(),
                    "--store",
                    str(tmp_path / "store"),
                    "--strategy-dir",
                    str(strategy_dir),
                    "--run-mode",
                    "replay",
                    "--dry-run",
                ]
            )
        finally:
            end_capture()

        # Nothing new landed.
        assert sorted(store.list_keys()) == before
        # But the rehearsal reached the write: it names the past session's own arena cycle, so a
        # real replay would rewrite it.
        assert arena_cycle_key("u", cycle_date.isoformat()) in ledger.keys
        assert any(key.startswith("runs/experiment.grade/") for key in ledger.keys)

    def test_the_rehearsal_fails_where_the_run_fails(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        """With nothing seeded there is nothing to grade, so the dry run must raise as the real run
        would.
        """
        from crucible.store import begin_capture, end_capture

        ledger = begin_capture()
        try:
            with pytest.raises(MissingArtifactError):
                main(
                    [
                        "experiment.grade",
                        "--slot",
                        "u",
                        "--date",
                        cycle_date.isoformat(),
                        "--store",
                        str(tmp_path / "store"),
                        "--strategy-dir",
                        str(strategy_dir),
                        "--run-mode",
                        "replay",
                        "--dry-run",
                    ]
                )
        finally:
            end_capture()

        # The failed manifest goes through the ordinary write path and is captured, not skipped.
        assert any(key.startswith("runs/experiment.grade/") for key in ledger.keys)
        assert arena_cycle_key("u", cycle_date.isoformat()) not in ledger.keys


class TestKeysAndRefusals:
    def test_every_key_the_slot_writes_binds_to_a_trading_day(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, _ = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        run_job(
            "experiment.grade",
            lambda c: universe.grade(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        store.assert_keys_bind_to_trading_days()

    def test_a_missing_feature_layer_names_the_key_and_the_command(
        self, store, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings = _settings(strategy_dir, tmp_path / "store")
        with pytest.raises(MissingArtifactError) as excinfo:
            run_job(
                "experiment.run",
                lambda c: universe.produce(c, settings=settings),
                store=store,
                trading_day=cycle_date,
            )
        assert "features/" in str(excinfo.value)
        assert "crucible data.daily --date" in str(excinfo.value)

    def test_nothing_settled_fails_rather_than_publishing_an_empty_cycle(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings = _settings(strategy_dir, tmp_path / "store")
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
            trading_day=cycle_date,
        )
        run_job(
            "experiment.run",
            lambda c: universe.produce(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        with pytest.raises(MissingArtifactError, match="has settled"):
            run_job(
                "experiment.grade",
                lambda c: universe.grade(c, settings=settings),
                store=store,
                trading_day=cycle_date,
            )


class TestVerdictArtifacts:
    def test_a_verdict_carries_its_horizon_and_benchmark(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        run_job(
            "experiment.grade",
            lambda c: universe.grade(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        from crucible.slots.arms import load_arm_specs

        arm = load_arm_specs("u", strategy_dir=strategy_dir)[0]
        settled = decision_days[0].isoformat()
        verdict = json.loads(store.get_bytes(verdict_key(arm.arm_id, settled)))
        # The horizon is checked in
        # `TestLabelControl::test_a_verdict_states_the_horizon_THE_PANEL_actually_walked`.
        assert verdict["benchmark"] == "population", "never SPY for a selection slot"
        assert isinstance(verdict["score_ratio"], float)
        assert dt.date.fromisoformat(verdict["trading_day"]) == decision_days[0]


class TestSpearmanIC:
    """`spearman_ic`, the formula behind the rank-IC rows in `crucible.report`."""

    def _names(self, n: int) -> list[str]:
        return [f"T{i:02d}" for i in range(n)]

    def test_a_perfectly_agreeing_ranking_scores_plus_one(self) -> None:
        names = self._names(CROSS_SECTION_MIN_NAMES)
        score = {t: float(i) for i, t in enumerate(names)}
        realized = {t: float(i) * 0.01 for i, t in enumerate(names)}
        ic, n = spearman_ic(score, realized)
        assert ic == pytest.approx(1.0)
        assert n == len(names)

    def test_a_perfectly_inverted_ranking_scores_minus_one(self) -> None:
        names = self._names(CROSS_SECTION_MIN_NAMES)
        score = {t: float(i) for i, t in enumerate(names)}
        realized = {t: -float(i) * 0.01 for i, t in enumerate(names)}
        ic, n = spearman_ic(score, realized)
        assert ic == pytest.approx(-1.0)
        assert n == len(names)

    def test_below_the_names_floor_returns_too_few_names(self) -> None:
        names = self._names(CROSS_SECTION_MIN_NAMES - 1)
        score = {t: float(i) for i, t in enumerate(names)}
        realized = {t: float(i) for i, t in enumerate(names)}
        assert spearman_ic(score, realized) is RankICSkip.TOO_FEW_NAMES

    def test_only_the_paired_intersection_counts_toward_the_floor(self) -> None:
        """A ticker scored but not settled, or settled but not scored, does not count toward
        `CROSS_SECTION_MIN_NAMES`.
        """
        names = self._names(CROSS_SECTION_MIN_NAMES)
        score = {t: float(i) for i, t in enumerate(names)}
        realized = {t: float(i) for i, t in enumerate(names[:-1])}  # one short
        assert spearman_ic(score, realized) is RankICSkip.TOO_FEW_NAMES

    def test_tied_scores_are_degenerate_not_a_measured_zero(self) -> None:
        """A constant ranker's correlation is undefined; returning 0.0 would count a date that
        carried no information as an observation.
        """
        names = self._names(CROSS_SECTION_MIN_NAMES)
        score = dict.fromkeys(names, 1.0)
        realized = {t: float(i) for i, t in enumerate(names)}
        assert spearman_ic(score, realized) is RankICSkip.DEGENERATE

    def test_tied_realized_returns_are_also_degenerate(self) -> None:
        """The other side of the pairing: every realized return identical
        (e.g. a quiet cross-section) is equally undefined, not `0.0`."""
        names = self._names(CROSS_SECTION_MIN_NAMES)
        score = {t: float(i) for i, t in enumerate(names)}
        realized = dict.fromkeys(names, 0.01)
        assert spearman_ic(score, realized) is RankICSkip.DEGENERATE

    def test_a_random_shuffle_is_not_perfectly_correlated(self) -> None:
        names = self._names(8)
        score = {t: float(i) for i, t in enumerate(names)}
        shuffled_realized = list(range(8))
        shuffled_realized[0], shuffled_realized[-1] = (
            shuffled_realized[-1],
            shuffled_realized[0],
        )
        realized = {t: float(shuffled_realized[i]) for i, t in enumerate(names)}
        ic, _n = spearman_ic(score, realized)
        assert -1.0 < ic < 1.0


class TestScoredCrossSection:
    """`produce_cross_section` and `write_cross_section`, the produce-time half of `shadow.v2`."""

    def test_produce_ranks_the_whole_population_not_only_top_n(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        from crucible.features import DEFAULT_FEATURE_VERSION, read_features
        from crucible.keys import features_key
        from crucible.slots.arms import load_arm_specs

        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        day = decision_days[0]
        features = read_features(
            store.get_bytes(features_key(DEFAULT_FEATURE_VERSION, day.isoformat()))
        )
        arm = load_arm_specs("u", strategy_dir=strategy_dir)[0]
        top_n = int(arm.params.get("top_n", 10))

        cross_section = produce_cross_section(arm, features, day)

        assert len(cross_section.ranks) > top_n, (
            "shadow.v1's whole reason for existing was that the top-N selection is "
            "not enough to compute a rank correlation from"
        )
        assert cross_section.ranks[0][2] == 1, "rank 1 is the highest score"
        scores_desc = [score for _ticker, score, _rank in cross_section.ranks]
        assert scores_desc == sorted(scores_desc, reverse=True)

    def test_write_then_read_round_trips(self, store) -> None:
        cross_section = ScoredCrossSection(
            arm_id="r:x:1", trading_day="2026-08-28", ranks=(("AAA", 3.0, 1), ("BBB", 1.0, 2))
        )
        write_cross_section(store, cross_section)
        key = cross_section_key("r:x:1", "2026-08-28")
        assert store.exists(key)
        document = json.loads(store.get_bytes(key).decode("utf-8"))
        assert document["population_size"] == 2
        assert document["ranks"][0]["ticker"] == "AAA"


class TestSettleCrossSection:
    def test_settlement_joins_by_ticker_and_leaves_unsettled_names_null(self) -> None:
        document = ScoredCrossSection(
            arm_id="r:x:1",
            trading_day="2026-08-28",
            ranks=(("AAA", 3.0, 1), ("BBB", 2.0, 2), ("CCC", 1.0, 3)),
        ).to_dict()
        settled = settle_cross_section(
            document,
            returns={"AAA": 0.05, "CCC": -0.01},
            horizon_trading_days=21,
            settled_on="2026-09-28",
        )
        by_ticker = {r["ticker"]: r["realized_forward_return_ratio"] for r in settled["ranks"]}
        assert by_ticker == {"AAA": 0.05, "BBB": None, "CCC": -0.01}
        assert settled["n_settled"] == 2
        assert settled["population_size"] == 3
        assert settled["horizon_trading_days"] == 21
        assert settled["settled_on"] == "2026-09-28"

    def test_write_then_read_round_trips(self, store) -> None:
        document = settle_cross_section(
            ScoredCrossSection(
                arm_id="r:x:1", trading_day="2026-08-28", ranks=(("AAA", 3.0, 1),)
            ).to_dict(),
            returns={"AAA": 0.05},
            horizon_trading_days=21,
            settled_on="2026-09-28",
        )
        write_cross_section_settled(
            store, arm_id="r:x:1", trading_day="2026-08-28", document=document
        )
        key = cross_section_settled_key("r:x:1", "2026-08-28")
        assert store.exists(key)


class TestCycleWritesShadowV2:
    """`run_produce` writes `cross_section.json` beside `shadow.json`, and `run_grade` settles it
    beside `verdict.json` once its horizon settles.
    """

    def test_produce_writes_a_cross_section_for_every_shadow(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        from crucible.slots.arms import load_arm_specs

        for arm in load_arm_specs("u", strategy_dir=strategy_dir):
            for day in decision_days:
                assert store.exists(shadow_key(arm.arm_id, day.isoformat()))
                assert store.exists(cross_section_key(arm.arm_id, day.isoformat())), (
                    f"shadow.json exists for {arm.arm_id}/{day} with no cross_section.json "
                    "beside it — shadow.v2 is not actually being produced"
                )

    def test_grade_settles_the_cross_section_alongside_the_verdict(
        self, store, source, strategy_dir, cycle_date, tmp_path
    ) -> None:
        settings, decision_days = _seed_cycle(store, source, strategy_dir, cycle_date, tmp_path)
        run_job(
            "experiment.grade",
            lambda c: universe.grade(c, settings=settings),
            store=store,
            trading_day=cycle_date,
        )
        from crucible.slots.arms import load_arm_specs

        arm = load_arm_specs("u", strategy_dir=strategy_dir)[0]
        settled_anything = False
        for day in decision_days:
            verdict_exists = store.exists(verdict_key(arm.arm_id, day.isoformat()))
            settled_exists = store.exists(cross_section_settled_key(arm.arm_id, day.isoformat()))
            assert verdict_exists == settled_exists, (
                f"{day}: verdict.json and cross_section_settled.json must appear together — "
                "one settling without the other is exactly the drift shadow.v2 exists to "
                "prevent between what the row grades and what it reduces"
            )
            settled_anything = settled_anything or settled_exists
        assert settled_anything, "at least one decision date must have settled by cycle_date"

        settled_key = next(
            cross_section_settled_key(arm.arm_id, day.isoformat())
            for day in decision_days
            if store.exists(cross_section_settled_key(arm.arm_id, day.isoformat()))
        )
        document = json.loads(store.get_bytes(settled_key).decode("utf-8"))
        assert document["schema_version"] == "cross_section_settled.v2"
        assert document["n_settled"] >= 1
        assert document["population_size"] >= document["n_settled"]
