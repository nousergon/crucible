"""The pointer decision, the eligibility age and the retirement record.

Tests build synthetic series and assert on the library engine's own decision. crucible filters
nothing afterwards, so no test here may re-implement a statistic.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
from dataclasses import replace

import pytest
from nousergon_lib.arena import ArmRegister, ArmSeries, ServingPrecondition, TrainingStatus
from nousergon_lib.arena.engine import TrainingIntegrityError

from crucible.calendar import TRADING_DAYS_PER_WEEK, is_trading_day
from crucible.promote import (
    PROMOTION_SOURCES,
    PromotionRefused,
    age_held_leaders,
    paired_days_required,
    run_promotion,
)
from crucible.slots import get_slot, is_control_arm
from crucible.store import LocalStore
from tests.support.servable import m_recipe, seed_arm_predictions, seed_m_recipe

#: A real-shaped sha: `run_promotion` and `revert_champion` refuse a missing or all-zero one.
CODE_SHA = "a" * 40

# --- Synthetic trading-day series ---


def trading_days(n: int, end: dt.date = dt.date(2026, 8, 28)) -> list[str]:
    """``n`` NYSE sessions ending at ``end``, oldest first.

    Real sessions, because the paired-day walk refuses a series keyed on a Saturday.
    """
    out: list[str] = []
    day = end
    while len(out) < n:
        if is_trading_day(day):
            out.append(day.isoformat())
        day -= dt.timedelta(days=1)
    return list(reversed(out))


def series(arm_id: str, dates: list[str], value: float) -> ArmSeries:
    return ArmSeries(arm_id=arm_id, scores={d: value for d in dates})


def _control_vetoed(
    spec,
    series_by_arm: dict,
    register: ArmRegister,
    preconditions: dict | None,
    *,
    exempt: str | None = None,
):
    """Add a failed `not_a_control_arm` precondition to every control arm, as `run_grade` does.

    ``exempt`` is the null control standing in as the baseline for a slot with no champion. It
    must stay eligible, or the engine forces the pointer off it.
    """
    controls = {
        arm for arm in series_by_arm if arm != exempt and is_control_arm(spec, arm, register)
    }
    if not controls:
        return preconditions
    merged: dict[str, tuple] = {arm: tuple(checks) for arm, checks in (preconditions or {}).items()}
    for arm in sorted(controls):
        merged[arm] = merged.get(arm, ()) + (
            ServingPrecondition(
                name="not_a_control_arm",
                passed=False,
                reason=(
                    f"{arm} is a slot {spec.slot!r} control arm (§10.1): it is scored "
                    "every cycle to prove the grader ranks planted > real > null, and "
                    "it never serves. The planted control reads next-period returns by "
                    "construction, so promoting it would put a look-ahead arm on the "
                    "one contract the trader reads."
                ),
            ),
        )
    return merged


def _cycle_for(
    spec,
    as_of: str,
    register: ArmRegister,
    series_by_arm: dict,
    *,
    incumbent: str | None = None,
    baseline: str | None = None,
    preconditions: dict | None = None,
    training: dict | None = None,
):
    """One `ArenaCycle`, built by the same library call `experiment.grade` uses.

    `run_promotion` acts on a cycle it is given and computes none itself.
    """
    from nousergon_lib.arena.engine import run_cycle

    return run_cycle(
        config=spec.arena,
        as_of=as_of,
        register=register,
        series_by_arm=series_by_arm,
        incumbent=incumbent if baseline is None else baseline,
        preconditions=_control_vetoed(
            spec, series_by_arm, register, preconditions, exempt=baseline
        ),
        training=training,
    )


def narrow(spec, clip: float = 0.01):
    """The slot's own spec with a smaller declared difference clip.

    The confidence sequence's radius scales with the clip. A small one supports the lead at both
    19 and 20 paired dates, so only the age separates them.
    """
    return replace(spec, diff_clip=clip)


def register_with(
    slot: str,
    names: list[str],
    created: str,
    *,
    control_names: frozenset[str] = frozenset(),
) -> tuple[ArmRegister, dict[str, str]]:
    """Register ``names`` under ``slot``, as controls only if listed in ``control_names``.

    The register's own record decides what is a control, not the arm's name.
    """
    reg = ArmRegister()
    ids: dict[str, str] = {}
    for name in names:
        reg, record = reg.register(
            slot=slot,
            name=name,
            # An M arm uses the spec `seed_m_recipe` files, so its id matches the recipe that
            # seating reads.
            spec=m_recipe(name).spec if slot == "m" else {"name": name},
            created_date=created,
            filed_on=created,
            control=name in control_names,
        )
        ids[name] = record.arm_id
    return reg, ids


# --- The eligibility age, read off the engine's own decision ---


class TestEligibilityAgeIsTheEngines:
    def test_crucible_carries_no_age_rule_of_its_own(self) -> None:
        """Checks the source as well as behaviour: a second age rule that happens to agree today
        would diverge when a slot's config changes.
        """
        import crucible.promote as promote_module

        source = pathlib.Path(promote_module.__file__).read_text()
        assert not hasattr(promote_module, "apply_eligibility_age")
        body = source.split('"""', 2)[-1]
        assert "def apply_eligibility_age" not in body
        assert "TRADING_DAYS_PER_WEEK" in body, (
            "`paired_days_required` stays as the trading-day RENDERING of the "
            "library's week bar (§4.12 speaks in trading days) — only the "
            "decision moved"
        )

    def test_the_slots_carry_the_ruled_bars(self) -> None:
        """U and M promote on point evidence after 2 paired weeks, and R after 4, against every arm.
        S needs 4 weeks of anytime-valid evidence against the incumbent.
        """
        for slot in ("u", "m"):
            spec = get_slot(slot)
            assert (spec.promote_min_weeks, spec.promote_evidence, spec.promote_against) == (
                2,
                "point",
                "every_arm",
            )
            assert paired_days_required(spec) == 2 * TRADING_DAYS_PER_WEEK == 10
        for slot, evidence, against in (
            ("r", "point", "every_arm"),
            ("s", "anytime_valid", "incumbent"),
        ):
            spec = get_slot(slot)
            assert (spec.promote_min_weeks, spec.promote_evidence, spec.promote_against) == (
                4,
                evidence,
                against,
            )
            assert paired_days_required(spec) == 4 * TRADING_DAYS_PER_WEEK == 20

    def test_a_lead_below_the_bar_does_not_move_the_pointer(self) -> None:
        """Uses S, an `anytime_valid` slot."""
        spec = narrow(get_slot("s"))
        dates = trading_days(3 * TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("s", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=0.0, chal=0.01)
        assert decision.champion == ids["champ"]
        assert decision.moved is False
        assert "promote_min_weeks" in decision.reason, (
            "the ENGINE names the age bar in its own reason; crucible no longer "
            "rewrites a decision to say so"
        )
        assert age_held_leaders(spec, decision) == (), (
            "an `anytime_valid` slot reports an age-held LEADER only once the "
            "sequence supports the lead; at three paired weeks it does not, so the "
            "hold is on the evidence as much as on the age"
        )

    def test_a_supported_lead_at_the_bar_promotes(self) -> None:
        spec = narrow(get_slot("s"))
        dates = trading_days(4 * TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("s", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=0.0, chal=0.01)
        assert decision.champion == ids["chal"]
        assert decision.moved is True
        assert decision.status == "decided"
        assert age_held_leaders(spec, decision) == ()


class TestMSlotPromotesAnArmThatBeatsEveryArmAtTwoWeeks:
    """M promotes an arm that beats the champion and every other challenger over at least two weeks,
    each pair compared on the weeks they share.

    Below that age it holds, and names the leader on the point estimate.
    """

    def test_a_lead_below_the_bar_does_not_move_the_pointer(self) -> None:
        spec = get_slot("m")
        dates = trading_days(TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=0.0, chal=0.01)
        assert decision.champion == ids["champ"]
        assert decision.moved is False
        assert "promote_min_weeks" in decision.reason
        assert age_held_leaders(spec, decision) == (ids["chal"],), (
            "a `point` slot reports an age-held leader off the point-estimate "
            "mean_diff alone, with no confidence-sequence bound involved"
        )

    def test_a_lead_at_the_bar_promotes(self) -> None:
        spec = get_slot("m")
        dates = trading_days(2 * TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=0.0, chal=0.01)
        assert decision.champion == ids["chal"]
        assert decision.moved is True
        assert decision.status == "decided"
        assert age_held_leaders(spec, decision) == ()

    def _three_arm_cycle(self):
        """``b`` started two weeks after ``a`` and has the bigger lead over the champion (+0.035
        over 2 weeks against +0.030 over 4), but ``a`` beats ``b`` on the weeks they share (0.000
        vs -0.005).
        """
        spec = get_slot("m")
        dates = trading_days(4 * TRADING_DAYS_PER_WEEK)
        early, late = dates[: 2 * TRADING_DAYS_PER_WEEK], dates[2 * TRADING_DAYS_PER_WEEK :]
        reg, ids = register_with("m", ["champ", "a", "b"], dates[0])
        series_by_arm = {
            ids["champ"]: ArmSeries(
                ids["champ"], {**dict.fromkeys(early, 0.0), **dict.fromkeys(late, -0.04)}
            ),
            ids["a"]: ArmSeries(
                ids["a"], {**dict.fromkeys(early, 0.02), **dict.fromkeys(late, 0.0)}
            ),
            ids["b"]: ArmSeries(ids["b"], dict.fromkeys(late, -0.005)),
        }
        return spec, dates, reg, ids, series_by_arm

    def test_the_promoted_arm_beats_the_champion_and_every_other_challenger(self) -> None:
        spec, dates, reg, ids, series_by_arm = self._three_arm_cycle()
        cycle = _cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["champ"])
        assert cycle.decision.champion == ids["a"], (
            "the arm with the bigger lead over the champion on a SHORTER window "
            "must not win when the other challenger beats it head to head"
        )
        assert cycle.decision.status == "decided"
        assert "promote_against=every_arm" in cycle.decision.reason

    def test_the_bigger_lead_wins_under_the_old_rule(self) -> None:
        """The control: comparing with the incumbent alone promotes ``b`` on the same series, so the
        test above measures the rule and not the fixture.
        """
        spec, dates, reg, ids, series_by_arm = self._three_arm_cycle()
        old = replace(spec, promote_against="incumbent")
        cycle = _cycle_for(old, dates[-1], reg, series_by_arm, incumbent=ids["champ"])
        assert cycle.decision.champion == ids["b"]

    def test_every_head_to_head_is_on_the_cycle_record(self) -> None:
        """Every pair of arms is recorded, each on the weeks that pair shares."""
        spec, dates, reg, ids, series_by_arm = self._three_arm_cycle()
        cycle = _cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["champ"])
        (verdict,) = cycle.to_dict()["decision"]["rivals"]
        assert {verdict["arm_a"], verdict["arm_b"]} == {ids["a"], ids["b"]}
        assert verdict["winner"] == ids["a"]
        assert verdict["n_dates"] == 2 * TRADING_DAYS_PER_WEEK
        assert verdict["confidence_sequence"] is not None

    def test_the_behavioural_veto_still_outranks_the_head_to_head_winner(self) -> None:
        """§5.3 is unchanged: a vetoed arm never serves, and an arm that may
        not serve is not a rival either."""
        spec, dates, reg, ids, series_by_arm = self._three_arm_cycle()
        cycle = _cycle_for(
            spec,
            dates[-1],
            reg,
            series_by_arm,
            incumbent=ids["champ"],
            preconditions={
                ids["a"]: [ServingPrecondition("behavioural_veto", False, "n_high_confidence=0")]
            },
        )
        assert cycle.decision.champion == ids["b"]
        assert ids["a"] in cycle.decision.ineligible
        assert cycle.to_dict()["decision"]["rivals"] == []


class TestUSlotPromotesThePointEstimateLeaderAtTwoWeeks:
    """U promotes the point-estimate leader after 2 weeks.

    The lead is too small for the anytime-valid sequence to support, so only point evidence
    passes.
    """

    LEAD = 0.0005

    def test_two_paired_weeks_promotes_the_point_estimate_leader(self) -> None:
        spec = get_slot("u")
        dates = trading_days(2 * TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("u", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=0.0, chal=self.LEAD)
        comparison = next(c for c in decision.comparisons if c.challenger == ids["chal"])
        assert comparison.bound is not None and not comparison.bound.supported, (
            "the fixture must not be winnable on the anytime-valid sequence, or "
            "this test would pass under either evidence mode"
        )
        assert decision.champion == ids["chal"]
        assert decision.moved is True
        assert decision.status == "decided"
        assert "point" in decision.reason

    def test_one_paired_week_does_not_promote(self) -> None:
        spec = get_slot("u")
        dates = trading_days(TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("u", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=0.0, chal=self.LEAD)
        assert decision.champion == ids["champ"]
        assert decision.moved is False
        assert "promote_min_weeks" in decision.reason
        assert age_held_leaders(spec, decision) == (ids["chal"],)

    def test_a_point_estimate_LOSS_never_promotes(self) -> None:
        """`point` lowers the evidence bar; it does not remove it."""
        spec = get_slot("u")
        dates = trading_days(4 * TRADING_DAYS_PER_WEEK)
        reg, ids = register_with("u", ["champ", "chal"], dates[0])
        decision = _decide(spec, reg, ids, dates, champ=self.LEAD, chal=0.0)
        assert decision.champion == ids["champ"]
        assert decision.moved is False
        assert age_held_leaders(spec, decision) == ()


class TestPairedDaysAgreeWithTheEngineWeekBar:
    """The engine counts inclusive calendar weeks and crucible reports `paired_days_required` in
    sessions. Both must reach the bar on the same day, checked over real NYSE sessions.
    """

    def test_a_contiguous_run_of_five_sessions_is_exactly_one_week(self) -> None:
        from nousergon_lib.arena.window import span_weeks

        for weeks in range(1, 7):
            dates = trading_days(weeks * TRADING_DAYS_PER_WEEK)
            assert span_weeks(dates[0], dates[-1]) == weeks
            short = trading_days((weeks - 1) * TRADING_DAYS_PER_WEEK) if weeks > 1 else None
            if short is not None:
                assert span_weeks(short[0], short[-1]) == weeks - 1

    def test_every_slots_rendering_matches_its_configured_weeks(self) -> None:
        from nousergon_lib.arena.window import span_weeks

        for slot in ("u", "r", "m", "s"):
            spec = get_slot(slot)
            dates = trading_days(paired_days_required(spec))
            assert span_weeks(dates[0], dates[-1]) == spec.arena.promote_min_weeks


# --- The pointer moves in both directions ---


class TestPointerMovesBothDirections:
    def test_pointer_moves_to_the_challenger_then_back(self) -> None:
        spec = narrow(get_slot("m"))
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])

        forward = _decide(spec, reg, ids, dates, champ=0.0, chal=0.01, incumbent="champ")
        assert forward.champion == ids["chal"]
        assert forward.moved is True

        back = _decide(spec, reg, ids, dates, champ=0.01, chal=0.0, incumbent="chal")
        assert back.champion == ids["champ"], (
            "policy §5.2: no hysteresis, no cooldown — the pointer returns as soon "
            "as the cumulative window supports the other arm"
        )
        assert back.moved is True


# --- Serving preconditions ---


class TestServingPreconditions:
    def test_a_vetoed_arm_leading_the_ladder_does_not_serve(self) -> None:
        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        series_by_arm = {
            ids["champ"]: series(ids["champ"], dates, 0.0),
            ids["chal"]: series(ids["chal"], dates, 0.045),
        }
        cycle = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(
                spec,
                dates[-1],
                reg,
                series_by_arm,
                incumbent=ids["champ"],
                preconditions={
                    ids["chal"]: (
                        ServingPrecondition(
                            name="behavioural_veto",
                            passed=False,
                            reason="prediction spread collapsed",
                        ),
                    )
                },
            ),
        ).cycle
        assert cycle.decision.champion == ids["champ"]
        assert ids["chal"] in cycle.decision.ineligible


# --- Training integrity: a slot failure, never a miss ---


class TestTrainingIntegrity:
    """The training check raises where the cycle is computed: `run_grade` in production,
    `_cycle_for` here.
    """

    def test_one_unsound_fit_fails_the_whole_slot(self) -> None:
        spec = get_slot("m")
        dates = trading_days(25)
        reg, ids = register_with("m", ["a", "b"], dates[0])
        with pytest.raises(TrainingIntegrityError):
            _cycle_for(
                spec,
                dates[-1],
                reg,
                {
                    ids["a"]: series(ids["a"], dates, 0.01),
                    ids["b"]: series(ids["b"], dates, 0.0),
                },
                incumbent=ids["a"],
                training={
                    ids["a"]: TrainingStatus(ids["a"], True),
                    ids["b"]: TrainingStatus(ids["b"], False, "seven features hard-zeroed"),
                },
            )

    def test_an_unasserted_fit_is_as_fatal_as_a_failed_one(self) -> None:
        spec = get_slot("m")
        dates = trading_days(25)
        reg, ids = register_with("m", ["a", "b"], dates[0])
        with pytest.raises(TrainingIntegrityError):
            _cycle_for(
                spec,
                dates[-1],
                reg,
                {
                    ids["a"]: series(ids["a"], dates, 0.01),
                    ids["b"]: series(ids["b"], dates, 0.0),
                },
                incumbent=ids["a"],
                training={ids["a"]: TrainingStatus(ids["a"], True)},
            )


# --- Retirement: every active arm gets a verdict, survivors included ---


class TestRetirement:
    def test_never_retires_the_champion_and_never_below_the_floor(self) -> None:
        spec = get_slot("m")
        dates = trading_days(40)
        names = ["a", "b", "c"]
        reg, ids = register_with("m", names, dates[0])
        scores = {"a": 0.05, "b": 0.0, "c": -0.05}
        result = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(
                spec,
                dates[-1],
                reg,
                {ids[n]: series(ids[n], dates, scores[n]) for n in names},
                incumbent=ids["a"],
            ),
        )
        retired = [v for v in result.cycle.retirements if v.retire]
        assert retired == [], "policy §6.1: min_active_arms=3 — a three-arm pool can retire nobody"
        assert {v.arm_id for v in result.cycle.retirements} == set(ids.values()), (
            "policy §6.1: every ACTIVE arm receives a recorded verdict each cycle, "
            "survivors included — a retirement list containing only retirements "
            "cannot be audited"
        )
        assert all(v.reason for v in result.cycle.retirements)

    def test_retirement_events_are_appended_never_rewritten(self, tmp_path) -> None:
        spec = get_slot("m")
        dates = trading_days(40)
        names = ["a", "b", "c"]
        reg, ids = register_with("m", names, dates[0])
        store = LocalStore(tmp_path)
        series_by_arm = {
            ids[n]: series(ids[n], dates, v) for n, v in zip(names, (0.05, 0.0, -0.05), strict=True)
        }

        def _run(as_of: str):
            return run_promotion(
                spec=spec,
                register=reg,
                cycle=_cycle_for(spec, as_of, reg, series_by_arm, incumbent=ids["a"]),
                store=store,
            )

        _run(dates[-2])
        first = store.get_bytes("retirements/m/events.jsonl").decode()
        _run(dates[-1])
        second = store.get_bytes("retirements/m/events.jsonl").decode()
        assert second.startswith(first), "the retirement log is append-only"
        assert len(second.splitlines()) == 2 * len(names)


# --- The champion pointer artifact ---


class TestChampionPointer:
    def test_promotion_source_is_declared_and_closed(self) -> None:
        assert PROMOTION_SOURCES == ("evidence", "operator_bootstrap", "bootstrap")

    def test_the_pointer_records_its_evidence(self, tmp_path) -> None:
        from crucible.champion import champion_key

        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        seed_arm_predictions(store, ids["chal"], dates[-1])
        run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(
                spec,
                dates[-1],
                reg,
                {
                    ids["champ"]: series(ids["champ"], dates, 0.0),
                    ids["chal"]: series(ids["chal"], dates, 0.045),
                },
                incumbent=ids["champ"],
            ),
            store=store,
            manifest_key=f"runs/promote/{dates[-1]}/run.json",
            code_sha=CODE_SHA,
        )
        pointer = json.loads(store.get_bytes(champion_key("m")))
        assert pointer["arm_id"] == ids["chal"]
        assert pointer["promotion_source"] == "evidence"
        assert pointer["evidence"]["confidence_sequence"]["lower"] > 0
        assert pointer["evidence"]["paired_dates"] >= 20
        assert pointer["evidence"]["promote_against"] == "every_arm"

    def test_revert_records_the_operator_as_the_source(self, tmp_path) -> None:
        from crucible.champion import champion_key
        from crucible.promote import revert_champion

        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        seed_m_recipe(store, "champ")
        revert_champion(
            spec=spec,
            register=reg,
            store=store,
            arm_id=ids["champ"],
            as_of=dates[-1],
            operator="cipher813",
            reason="challenger degraded live",
            code_sha=CODE_SHA,
        )
        pointer = json.loads(store.get_bytes(champion_key("m")))
        assert pointer["arm_id"] == ids["champ"]
        assert pointer["promotion_source"] == "operator_bootstrap"
        assert pointer["evidence"]["operator"] == "cipher813"

    def test_revert_to_an_unregistered_arm_is_refused(self, tmp_path) -> None:
        from crucible.promote import revert_champion

        spec = get_slot("m")
        dates = trading_days(40)
        reg, _ = register_with("m", ["champ"], dates[0])
        with pytest.raises(PromotionRefused):
            revert_champion(
                spec=spec,
                register=reg,
                store=LocalStore(tmp_path),
                arm_id="m:ghost:deadbeef",
                as_of=dates[-1],
                operator="cipher813",
                reason="typo",
            )


class TestCodeShaIsRequiredNotDefaulted:
    """An all-zero placeholder passes the sha pattern and says nothing about what ran, so both
    writers refuse a missing `code_sha`.
    """

    def test_run_promotion_refuses_a_missing_code_sha(self, tmp_path) -> None:
        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        with pytest.raises(PromotionRefused, match="code_sha"):
            run_promotion(
                spec=spec,
                register=reg,
                cycle=_cycle_for(
                    spec,
                    dates[-1],
                    reg,
                    {
                        ids["champ"]: series(ids["champ"], dates, 0.0),
                        ids["chal"]: series(ids["chal"], dates, 0.045),
                    },
                    incumbent=ids["champ"],
                ),
                store=store,
                manifest_key=f"runs/promote/{dates[-1]}/run.json",
            )

    def test_run_promotion_refuses_the_placeholder_code_sha(self, tmp_path) -> None:
        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        with pytest.raises(PromotionRefused, match="code_sha"):
            run_promotion(
                spec=spec,
                register=reg,
                cycle=_cycle_for(
                    spec,
                    dates[-1],
                    reg,
                    {
                        ids["champ"]: series(ids["champ"], dates, 0.0),
                        ids["chal"]: series(ids["chal"], dates, 0.045),
                    },
                    incumbent=ids["champ"],
                ),
                store=store,
                manifest_key=f"runs/promote/{dates[-1]}/run.json",
                code_sha="0" * 40,
            )

    def test_revert_champion_refuses_a_missing_code_sha(self, tmp_path) -> None:
        from crucible.promote import revert_champion

        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        seed_m_recipe(store, "champ")
        with pytest.raises(PromotionRefused, match="code_sha"):
            revert_champion(
                spec=spec,
                register=reg,
                store=store,
                arm_id=ids["champ"],
                as_of=dates[-1],
                operator="cipher813",
                reason="challenger degraded live",
            )

    def test_a_promotion_that_never_moves_never_needs_a_code_sha(self, tmp_path) -> None:
        """Only the write refuses: a cycle that holds never uses the sha."""
        spec = narrow(get_slot("m"))
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        result = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(
                spec,
                dates[-1],
                reg,
                {
                    ids["champ"]: series(ids["champ"], dates, 0.01),
                    ids["chal"]: series(ids["chal"], dates, 0.0),
                },
                incumbent=ids["champ"],
            ),
            store=store,
            manifest_key=f"runs/promote/{dates[-1]}/run.json",
        )
        assert result.decision.moved is False


# --- Negative results reach the EXPERIMENTS feed ---


class TestExperimentsFeed:
    def test_a_held_pointer_appends_a_negative_result(self, tmp_path) -> None:
        spec = get_slot("m")
        dates = trading_days(40)
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        store = LocalStore(tmp_path)
        run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(
                spec,
                dates[-1],
                reg,
                {
                    ids["champ"]: series(ids["champ"], dates, 0.045),
                    ids["chal"]: series(ids["chal"], dates, 0.0),
                },
                incumbent=ids["champ"],
            ),
            store=store,
        )
        rows = [
            json.loads(line)
            for line in store.get_bytes(f"experiments/{dates[-1]}/events.jsonl")
            .decode()
            .splitlines()
        ]
        kinds = {r["kind"] for r in rows}
        assert "negative_result" in kinds, (
            "plan §9.1: a challenger that did not win is a recorded negative result, "
            "generated from the cycle rather than hand-written into a private doc"
        )


# --- Helper: one library pointer decision ---


def _decide(spec, register, ids, dates, *, champ, chal, incumbent="champ"):
    """One library pointer decision.

    ``champ`` and ``chal`` are the scores of the arms with those names, whichever is the
    incumbent, so a test writes a reversal by swapping the scores.
    """
    from nousergon_lib.arena.engine import decide_pointer

    return decide_pointer(
        config=spec.arena,
        as_of=dates[-1],
        incumbent=ids[incumbent],
        series_by_arm={
            ids["champ"]: series(ids["champ"], dates, champ),
            ids["chal"]: series(ids["chal"], dates, chal),
        },
    )


# --- A retirement reaches the register, not only the event log ---


def seed_register(store: LocalStore, slot: str, register: ArmRegister) -> None:
    """Write the register's event log where `load_slot_inputs` reads it, as production does."""
    from crucible.keys import arm_register_key

    store.put_bytes(
        arm_register_key(slot),
        b"".join(json.dumps(e, sort_keys=True).encode() + b"\n" for e in register.to_dicts()),
    )


def seed_series(store: LocalStore, slot: str, series_by_arm: dict) -> None:
    """Write every arm's score series where `load_slot_inputs` reads it.

    Retired arms are included: they are still scored, and the loader refuses a registered arm
    with no series.
    """
    from crucible.promote import arm_series_key

    for arm_id, arm_series in series_by_arm.items():
        store.put_bytes(
            arm_series_key(slot, arm_id),
            json.dumps({"arm_id": arm_id, "scores": arm_series.scores, "misses": []}).encode(),
        )


def four_arm_slot(store: LocalStore, dates: list[str]):
    """A slot with cap 2 and grace 1 where one arm loses to three, so the engine returns RETIRE."""
    spec = replace(get_slot("m"), cap=2, grace_weeks=1, min_active_arms=2, diff_clip=0.01)
    names = ["a", "b", "c", "loser"]
    reg, ids = register_with("m", names, dates[0])
    seed_register(store, "m", reg)
    scores = {"a": 0.05, "b": 0.04, "c": 0.03, "loser": -0.05}
    series_by_arm = {ids[n]: series(ids[n], dates, scores[n]) for n in names}
    seed_series(store, "m", series_by_arm)
    return spec, reg, ids, series_by_arm


class TestRetirementReachesTheRegister:
    """A retirement must be appended to the arm register, which the next cycle rebuilds from.
    Otherwise the arm stays active and is retired again every week.
    """

    def test_a_retired_arm_is_absent_from_active_arms_next_cycle(self, tmp_path) -> None:
        from crucible.promote import load_slot_inputs

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, series_by_arm = four_arm_slot(store, dates)

        result = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["a"]),
            store=store,
        )
        retired = {v.arm_id for v in result.cycle.retirements if v.retire}
        assert retired, "the fixture must actually produce a retirement to be a test of one"
        assert "arms/m/register.jsonl" in result.keys_written

        next_cycle = load_slot_inputs(store, "m").register
        for arm in retired:
            assert arm not in next_cycle.active_arms(), (
                "policy §6: a retirement the register never records is re-decided "
                "every cycle forever and removes the arm from nothing"
            )
            state = next_cycle.state(arm)
            assert state.retired_date == dates[-1], "§6.3: retired_date is a queryable fact"
            assert state.retired_reason

    def test_re_running_the_same_cycle_does_not_double_retire(self, tmp_path) -> None:
        """The runner retries by running the whole job again. A second `retired` event for one arm
        would make the register unloadable.
        """
        from crucible.promote import load_slot_inputs

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, series_by_arm = four_arm_slot(store, dates)
        args = dict(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["a"]),
            store=store,
        )
        run_promotion(**args)
        first = store.get_bytes("arms/m/register.jsonl").decode()
        run_promotion(**args)  # the re-entered pass, holding the SAME stale register
        second = store.get_bytes("arms/m/register.jsonl").decode()

        assert second == first, "a re-entered pass appends nothing it already appended"
        load_slot_inputs(store, "m")  # folds without raising

    def test_a_retired_arm_is_still_scored_for_its_trailing_window(self, tmp_path) -> None:
        """A retired arm leaves the active pool but is still measured, or a wrong retirement could
        not be seen.
        """
        from crucible.promote import load_slot_inputs

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, series_by_arm = four_arm_slot(store, dates)
        run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["a"]),
            store=store,
        )
        after = load_slot_inputs(store, "m").register
        retired = [a for a in after.all_arms() if not after.state(a).active]
        assert retired
        scored = after.scored_arms(dates[-1], spec.retired_trailing_cycles)
        assert set(retired) <= set(scored)


# --- A control arm never reaches `champions/{slot}/current.json` ---


class TestControlArmsNeverServe:
    """The planted control reads next-period returns by design, so it must never become champion,
    even with the best series in the slot.
    """

    def _slot_with_a_winning_control(self, dates: list[str]):
        """The planted control outscores both real arms, and the better real arm has a supported
        lead.

        Both are needed: otherwise the exclusion is never exercised, or the test passes because
        nobody was promoted.
        """
        spec = get_slot("m")
        control = spec.control_arms[0].arm_id  # control_planted_m
        reg, ids = register_with(
            "m", ["real_a", "real_b", control], dates[0], control_names=frozenset({control})
        )
        series_by_arm = {
            ids["real_a"]: series(ids["real_a"], dates, 0.0),
            ids["real_b"]: series(ids["real_b"], dates, 0.04),
            ids[control]: series(ids[control], dates, 0.045),
        }
        return spec, reg, ids, control, series_by_arm

    def test_the_promotion_path_never_writes_a_control_as_champion(self, tmp_path) -> None:
        from crucible.champion import champion_key

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, control, series_by_arm = self._slot_with_a_winning_control(dates)
        seed_register(store, "m", reg)
        seed_arm_predictions(store, ids["real_b"], dates[-1])

        result = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["real_a"]),
            store=store,
            code_sha=CODE_SHA,
        )

        assert result.decision.champion != ids[control]
        assert result.decision.champion == ids["real_b"], (
            "the control is barred from SERVING only; the best real arm still wins"
        )
        pointer = json.loads(store.get_bytes(champion_key("m")))
        assert pointer["arm_id"] == ids["real_b"]
        assert pointer["arm_id"] != ids[control]

    def test_the_control_is_vetoed_at_the_decision_and_the_reason_is_recorded(
        self, tmp_path
    ) -> None:
        """Excluded at the decision, so the artifact says why. A writer that silently declined would
        record a promotion that never happened.
        """
        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, control, series_by_arm = self._slot_with_a_winning_control(dates)
        seed_register(store, "m", reg)
        seed_arm_predictions(store, ids["real_b"], dates[-1])

        cycle = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["real_a"]),
            store=store,
            code_sha=CODE_SHA,
        ).cycle

        assert ids[control] in cycle.decision.ineligible
        vetoes = cycle.decision.ineligible[ids[control]]
        assert any(v.name == "not_a_control_arm" and not v.passed for v in vetoes)
        assert any("next-period returns" in v.reason for v in vetoes)

    def test_the_control_is_still_scored_and_laddered(self, tmp_path) -> None:
        """Barring a control from serving must not stop it being graded, which is its whole
        purpose.
        """
        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, control, series_by_arm = self._slot_with_a_winning_control(dates)
        seed_register(store, "m", reg)
        seed_arm_predictions(store, ids["real_b"], dates[-1])

        cycle = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["real_a"]),
            store=store,
            code_sha=CODE_SHA,
        ).cycle

        assert ids[control] in cycle.scored_arms
        assert ids[control] in {ladder.arm_id for ladder in cycle.ladders}

    def test_a_caller_supplied_precondition_is_kept_alongside_the_control_veto(
        self, tmp_path
    ) -> None:
        """Replacing the caller's checks with the control veto would hide any other failed gate."""
        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, control, series_by_arm = self._slot_with_a_winning_control(dates)
        seed_register(store, "m", reg)
        seed_arm_predictions(store, ids["real_b"], dates[-1])

        cycle = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(
                spec,
                dates[-1],
                reg,
                series_by_arm,
                incumbent=ids["real_a"],
                preconditions={
                    ids[control]: (
                        ServingPrecondition(
                            name="behavioural_veto", passed=False, reason="collapsed"
                        ),
                    )
                },
            ),
            store=store,
            code_sha=CODE_SHA,
        ).cycle

        names = {v.name for v in cycle.decision.ineligible[ids[control]]}
        assert names == {"behavioural_veto", "not_a_control_arm"}

    def test_the_writer_refuses_a_control_even_if_the_decision_names_one(self, tmp_path) -> None:
        """A second guard, on the write: it fails loudly if the exclusion at the decision is ever
        removed.
        """
        from crucible.promote import _write_pointer_if_moved
        from crucible.store import ETAG_ABSENT

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, control, series_by_arm = self._slot_with_a_winning_control(dates)
        seed_register(store, "m", reg)

        cycle = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["real_a"]),
        ).cycle
        forged = replace(
            cycle,
            decision=replace(cycle.decision, champion=ids[control], moved=True, status="decided"),
        )
        with pytest.raises(PromotionRefused, match="control arm"):
            _write_pointer_if_moved(
                store=store,
                spec=spec,
                cycle=forged,
                expected=ETAG_ABSENT,
                manifest_key=None,
                run_id=None,
                code_sha=None,
                attestation=None,
                now=None,
                register=reg,
            )


# --- `_write_pointer_if_moved` asks the register what is a control ---


class TestIsControlArmIsRegisterBackedAtPromoteCallSites:
    """A real arm whose name matches a control's must not be refused when it is registered with
    ``control=False``.
    """

    def _slot_with_a_filed_name_collision(self, dates: list[str]):
        """A real arm named like slot m's planted control, plus one real arm to compare it with."""
        spec = get_slot("m")
        collider_name = spec.control_arms[0].arm_id  # "control_planted_m"
        reg, ids = register_with("m", ["real_a", collider_name], dates[0])
        series_by_arm = {
            ids["real_a"]: series(ids["real_a"], dates, 0.0),
            ids[collider_name]: series(ids[collider_name], dates, 0.045),
        }
        return spec, reg, ids, collider_name, series_by_arm

    def test_write_pointer_if_moved_does_not_refuse_a_name_collision_as_champion(
        self, tmp_path
    ) -> None:
        """Matching on the name alone would raise `PromotionRefused` for a promotable arm."""
        from crucible.promote import _write_pointer_if_moved
        from crucible.store import ETAG_ABSENT

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec, reg, ids, collider_name, series_by_arm = self._slot_with_a_filed_name_collision(dates)
        collider_id = ids[collider_name]
        seed_register(store, "m", reg)
        seed_arm_predictions(store, collider_id, dates[-1])

        cycle = run_promotion(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["real_a"]),
        ).cycle
        forged = replace(
            cycle,
            decision=replace(cycle.decision, champion=collider_id, moved=True, status="decided"),
        )

        pointer = _write_pointer_if_moved(
            store=store,
            spec=spec,
            cycle=forged,
            expected=ETAG_ABSENT,
            manifest_key=None,
            run_id=None,
            code_sha=CODE_SHA,
            attestation=None,
            now=None,
            register=reg,
        )
        assert pointer is not None
        assert pointer.arm_id == collider_id


# --- Conditional pointer writes, and appends that survive a retry ---


class TestPointerWriteIsConditional:
    def test_a_cycle_decided_against_a_moved_pointer_fails_loudly(self, tmp_path) -> None:
        """If the pointer moved after it was read, writing would overwrite that change and retrying
        would publish a verdict on unrecorded inputs. The run fails instead.
        """
        from crucible.champion import ChampionPointer, read_champion_etag, write_champion
        from crucible.store import PointerConflictError

        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec = narrow(get_slot("m"))
        reg, ids = register_with("m", ["champ", "chal"], dates[0])
        seed_register(store, "m", reg)
        seed_arm_predictions(store, ids["chal"], dates[-1])
        stale = read_champion_etag(store, "m")

        # Another writer publishes between our read and our write.
        write_champion(
            store,
            ChampionPointer(
                slot="m",
                arm_id=ids["champ"],
                as_of=dates[-1],
                decided_at="2026-08-28T12:00:00Z",
                run_id="0" * 26,
                code_sha=CODE_SHA,
                promotion_source="operator_bootstrap",
                manifest_key=f"runs/promote/{dates[-1]}/run.json",
                evidence={"operator": "cipher813", "reason": "concurrent revert"},
            ),
            expected=read_champion_etag(store, "m"),
        )

        with pytest.raises(PointerConflictError):
            run_promotion(
                spec=spec,
                register=reg,
                cycle=_cycle_for(
                    spec,
                    dates[-1],
                    reg,
                    {
                        ids["champ"]: series(ids["champ"], dates, 0.0),
                        ids["chal"]: series(ids["chal"], dates, 0.01),
                    },
                    incumbent=ids["champ"],
                ),
                store=store,
                pointer_etag=stale,
                code_sha=CODE_SHA,
            )


class TestAppendIsIdempotent:
    """`run_job` retries by running the job body again, so a second append must not double the
    rows.
    """

    def test_re_entering_a_cycle_does_not_duplicate_its_events(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec = narrow(get_slot("m"))
        names = ["a", "b", "c"]
        reg, ids = register_with("m", names, dates[0])
        seed_register(store, "m", reg)
        series_by_arm = {
            ids[n]: series(ids[n], dates, v) for n, v in zip(names, (0.05, 0.0, -0.05), strict=True)
        }
        args = dict(
            spec=spec,
            register=reg,
            cycle=_cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=ids["a"]),
            store=store,
        )
        run_promotion(**args)
        first_retire = store.get_bytes("retirements/m/events.jsonl").decode().splitlines()
        first_exp = store.get_bytes(f"experiments/{dates[-1]}/events.jsonl").decode().splitlines()

        run_promotion(**args)  # the retry, same cycle, same as_of
        assert (
            store.get_bytes("retirements/m/events.jsonl").decode().splitlines() == first_retire
        ), "a re-entered pass must not double the retirement verdicts"
        assert (
            store.get_bytes(f"experiments/{dates[-1]}/events.jsonl").decode().splitlines()
            == first_exp
        ), "a re-entered pass must not double the EXPERIMENTS feed"

    def test_a_later_cycle_still_appends(self, tmp_path) -> None:
        """Idempotence must not become a write that never happens again: a
        DIFFERENT cycle's rows differ in `as_of` and are appended."""
        store = LocalStore(tmp_path)
        dates = trading_days(40)
        spec = narrow(get_slot("m"))
        names = ["a", "b", "c"]
        reg, ids = register_with("m", names, dates[0])
        seed_register(store, "m", reg)
        series_by_arm = {
            ids[n]: series(ids[n], dates, v) for n, v in zip(names, (0.05, 0.0, -0.05), strict=True)
        }

        def _run(as_of: str):
            return run_promotion(
                spec=spec,
                register=reg,
                cycle=_cycle_for(spec, as_of, reg, series_by_arm, incumbent=ids["a"]),
                store=store,
            )

        _run(dates[-2])
        _run(dates[-1])
        log = store.get_bytes("retirements/m/events.jsonl").decode().splitlines()
        assert len(log) == 2 * len(names)


class TestOneProducerPerKeyShape:
    """`promote` must use the key functions from `crucible/keys.py`. This checks identity, because
    two copies returning the same string today can still drift.
    """

    def test_the_register_key_has_a_single_producer(self) -> None:
        import crucible.keys as keys
        import crucible.promote as promote

        assert promote.arm_register_key is keys.arm_register_key
        assert promote.arm_register_key.__module__ == "crucible.keys"
        assert keys.arm_register_key("m") == "arms/m/register.jsonl"

    def test_promote_declares_no_key_shape_keys_already_owns(self) -> None:
        """The scan, not the instance: a second copy re-added under any name
        fails here rather than at the console."""
        import inspect

        import crucible.keys as keys
        import crucible.promote as promote

        def single_slot_arg(fn) -> bool:
            """True for a plain function taking only `slot`, the shape of a key producer.

            Classes are excluded first, because some of them have no signature.
            """
            return inspect.isfunction(fn) and set(inspect.signature(fn).parameters) == {"slot"}

        owned_values = {
            fn("m")
            for fn in vars(keys).values()
            if getattr(fn, "__module__", "") == "crucible.keys" and single_slot_arg(fn)
        }
        assert owned_values, "the scan found no slot-keyed producers; it is not reading keys.py"
        for name, fn in vars(promote).items():
            if getattr(fn, "__module__", "") != "crucible.promote":
                continue
            if not single_slot_arg(fn):
                continue
            assert fn("m") not in owned_values, (
                f"crucible.promote.{name} re-declares a key shape crucible.keys already "
                "produces; keys.py is the single producer (plan §4.12)"
            )


class TestArmSeriesKeyUsesTheSharedSeparator:
    """`arm_series_key` must translate the arm id with `arm_key_segment`, like the other arm
    keys.
    """

    def test_the_series_key_has_a_single_producer(self) -> None:
        import crucible.keys as keys
        import crucible.promote as promote

        assert promote.arm_series_key is keys.arm_series_key
        assert promote.arm_series_key.__module__ == "crucible.keys"

    def test_a_colon_bearing_arm_id_round_trips_through_every_arm_scoped_key(self) -> None:
        """All three keys share one segment, so changing the separator cannot orphan only
        `scores/`.
        """
        from crucible.keys import (
            arm_id_from_segment,
            arm_key_segment,
            arm_series_key,
            shadow_key,
            verdict_key,
        )

        arm_id = "m:momentum_sleeve:ab12cd"
        segment = arm_key_segment(arm_id)
        assert arm_id_from_segment(segment) == arm_id

        for key in (
            arm_series_key("m", arm_id),
            shadow_key(arm_id, "2026-08-28"),
            verdict_key(arm_id, "2026-08-28"),
        ):
            assert ":" not in key, f"a colon-bearing arm id leaked into {key!r}"
            assert segment in key, f"{key!r} does not route through arm_key_segment"


class TestAFirstChampionIsWonOnEvidence:
    """A slot with no champion wins its first by beating the null control.

    `run_grade` substitutes the null control as the incumbent, and `_cycle_for(baseline=...)`
    stands in for it here. With no scored null control, promotion is refused.
    """

    def _cold_slot(self, lead: float):
        """A U slot with two real arms, a registered null control and no champion."""
        spec = get_slot("u")
        dates = trading_days(40)
        reg, ids = register_with(
            "u",
            ["real_a", "real_b", "control_null_u"],
            dates[0],
            control_names=frozenset({"control_null_u"}),
        )
        series_by_arm = {
            ids["real_a"]: series(ids["real_a"], dates, 0.0),
            ids["real_b"]: series(ids["real_b"], dates, lead),
            ids["control_null_u"]: series(ids["control_null_u"], dates, 0.0),
        }
        return spec, dates, reg, ids, series_by_arm

    def test_a_cold_slot_wins_its_first_champion_on_evidence(self, tmp_path) -> None:
        """The decision is `decided`, the champion is a real arm, and `promotion_source` is
        `evidence`, the value the phase-3 clause accepts.
        """
        spec, dates, reg, ids, series_by_arm = self._cold_slot(0.045)
        baseline = ids["control_null_u"]
        cycle = _cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=None, baseline=baseline)
        assert cycle.decision.incumbent == baseline
        assert cycle.decision.status == "decided"
        assert cycle.decision.champion == ids["real_b"]
        assert cycle.decision.moved is True

        store = LocalStore(tmp_path)
        result = run_promotion(spec=spec, register=reg, cycle=cycle, store=store, code_sha=CODE_SHA)
        assert result.pointer is not None
        assert result.pointer.arm_id == ids["real_b"]
        assert result.pointer.promotion_source == "evidence"
        assert result.pointer.promotion_source in PROMOTION_SOURCES

    def test_the_baseline_is_eligible_but_never_itself_seated(self, tmp_path) -> None:
        """With no real arm ahead of the null control, the cycle holds and no pointer is written."""
        spec, dates, reg, ids, series_by_arm = self._cold_slot(0.0)
        baseline = ids["control_null_u"]
        cycle = _cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=None, baseline=baseline)
        assert baseline not in cycle.decision.ineligible
        assert cycle.decision.status == "held"
        assert cycle.decision.moved is False
        assert cycle.decision.reason

        store = LocalStore(tmp_path)
        result = run_promotion(spec=spec, register=reg, cycle=cycle, store=store, code_sha=CODE_SHA)
        assert result.pointer is None

    def test_a_slot_with_no_scored_null_control_is_still_refused(self, tmp_path) -> None:
        """With nothing to substitute, the slot is a cold start, which is refused and not seated."""
        spec = get_slot("u")
        dates = trading_days(40)
        reg, ids = register_with("u", ["real_a", "real_b"], dates[0])
        series_by_arm = {
            ids["real_a"]: series(ids["real_a"], dates, 0.0),
            ids["real_b"]: series(ids["real_b"], dates, 0.045),
        }
        cycle = _cycle_for(spec, dates[-1], reg, series_by_arm, incumbent=None)
        assert cycle.decision.status == "bootstrap"
        store = LocalStore(tmp_path)
        with pytest.raises(PromotionRefused, match="no scored null control"):
            run_promotion(spec=spec, register=reg, cycle=cycle, store=store, code_sha=CODE_SHA)

    def test_an_unscored_incumbent_is_named_in_the_refusal(self, tmp_path) -> None:
        """A champion the engine did not score is also a cold start; the refusal must name it, not
        the null control.
        """
        spec = get_slot("u")
        dates = trading_days(40)
        reg, ids = register_with("u", ["real_a", "real_b"], dates[0])
        series_by_arm = {
            ids["real_a"]: series(ids["real_a"], dates, 0.0),
            ids["real_b"]: series(ids["real_b"], dates, 0.045),
        }
        cycle = _cycle_for(spec, dates[-1], reg, series_by_arm, incumbent="u:gone:000000000000")
        assert cycle.decision.status == "bootstrap"
        store = LocalStore(tmp_path)
        with pytest.raises(PromotionRefused, match="u:gone:000000000000"):
            run_promotion(spec=spec, register=reg, cycle=cycle, store=store, code_sha=CODE_SHA)


class TestReadGradedCycle:
    """`promote` acts on the cycle `experiment.grade` decided, and refuses one that no manifest
    vouches for.
    """

    def _write_cycle(self, store, slot: str, day: str, ineligible: dict) -> None:
        """A real cycle artifact with `ineligible` substituted.

        Built by the library's `run_cycle`, because a hand-written one would only test itself.
        """
        import json

        from nousergon_lib.arena import ArmRegister
        from nousergon_lib.arena.engine import run_cycle

        from crucible.arena_io import validate_arena_cycle
        from crucible.keys import arena_cycle_key
        from crucible.slots import get_slot

        payload = run_cycle(
            config=get_slot(slot).arena,
            as_of=day,
            register=ArmRegister(),
            series_by_arm={},
            incumbent=None,
        ).to_dict()
        payload["decision"]["ineligible"] = ineligible
        validate_arena_cycle(payload)
        store.put_bytes(arena_cycle_key(slot, day), json.dumps(payload).encode())

    def test_the_wholes_cycles_ineligible_map_is_rehydrated(self, tmp_path) -> None:
        from crucible.promote import read_graded_cycle
        from crucible.store import LocalStore
        from tests.support.manifests import write_grade_manifest

        store = LocalStore(tmp_path)
        self._write_cycle(
            store,
            "m",
            "2026-08-28",
            {"m:a:0123456789ab": [{"name": "behavioural_veto", "passed": False, "reason": "why"}]},
        )
        write_grade_manifest(store, "m", "2026-08-28")
        cycle = read_graded_cycle(store, "m", "2026-08-28")
        assert list(cycle.decision.ineligible) == ["m:a:0123456789ab"]
        (check,) = cycle.decision.ineligible["m:a:0123456789ab"]
        assert (check.name, check.passed, check.reason) == ("behavioural_veto", False, "why")

    def test_a_cycle_with_no_ineligible_arms_round_trips_an_empty_map(self, tmp_path) -> None:
        """The library leaves arms with no failed checks out of `ineligible`, so nothing is filtered
        here.
        """
        from crucible.promote import read_graded_cycle
        from crucible.store import LocalStore
        from tests.support.manifests import write_grade_manifest

        store = LocalStore(tmp_path)
        self._write_cycle(store, "m", "2026-08-28", {})
        write_grade_manifest(store, "m", "2026-08-28")
        assert read_graded_cycle(store, "m", "2026-08-28").decision.ineligible == {}

    def test_an_absent_graded_cycle_refuses_rather_than_deciding_blind(self, tmp_path) -> None:
        from crucible.promote import PromotionRefused, read_graded_cycle
        from crucible.store import LocalStore
        from tests.support.manifests import write_grade_manifest

        store = LocalStore(tmp_path)
        write_grade_manifest(store, "m", "2026-08-28")
        with pytest.raises(PromotionRefused, match="storage inconsistency"):
            read_graded_cycle(store, "m", "2026-08-28")

    def test_an_absent_grade_manifest_refuses_before_reading_the_cycle(self, tmp_path) -> None:
        """A cycle document with no manifest is not proof that any run wrote it."""
        from crucible.promote import PromotionRefused, read_graded_cycle
        from crucible.store import LocalStore

        store = LocalStore(tmp_path)
        self._write_cycle(store, "m", "2026-08-28", {})
        with pytest.raises(PromotionRefused, match="experiment.grade` run manifest"):
            read_graded_cycle(store, "m", "2026-08-28")

    def test_a_failed_grade_run_refuses(self, tmp_path) -> None:
        from crucible.promote import PromotionRefused, read_graded_cycle
        from crucible.store import LocalStore
        from tests.support.manifests import write_grade_manifest

        store = LocalStore(tmp_path)
        self._write_cycle(store, "m", "2026-08-28", {})
        write_grade_manifest(store, "m", "2026-08-28", status="failed", reason="crashed")
        with pytest.raises(PromotionRefused, match="did not succeed"):
            read_graded_cycle(store, "m", "2026-08-28")

    def test_a_manifest_not_claiming_the_cycle_key_refuses(self, tmp_path) -> None:
        """The manifest must list this cycle key among its outputs, or a stale artifact could pass
        as fresh.
        """
        import json

        from crucible.keys import manifest_key
        from crucible.promote import PromotionRefused, read_graded_cycle
        from crucible.store import LocalStore

        store = LocalStore(tmp_path)
        self._write_cycle(store, "m", "2026-08-28", {})
        store.put_bytes(
            manifest_key("experiment.grade", "2026-08-28", discriminator="m"),
            json.dumps({"status": "ok", "run_id": "0" * 26, "outputs": []}).encode(),
        )
        with pytest.raises(PromotionRefused, match="does not claim"):
            read_graded_cycle(store, "m", "2026-08-28")
