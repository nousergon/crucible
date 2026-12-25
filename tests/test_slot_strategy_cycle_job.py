"""The S cycle job drives the real path end to end: a price panel on disk, the real loaders,
`run_job`, and a manifest read back from the store.

A mocked run could not prove that a scheduled run produces these artifacts.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import random

import numpy as np
import pandas as pd
import pytest

from crucible.calendar import is_trading_day
from crucible.config import Settings
from crucible.documents import load_store_document
from crucible.features import DEFAULT_FEATURE_VERSION
from crucible.keys import (
    arena_cycle_key,
    arm_predictions_key,
    arm_register_key,
    champion_key,
    coverage_key,
    data_panel_key,
    features_key,
    manifest_key,
    manifest_prefix,
    session_inputs_key,
    shadow_key,
)
from crucible.portfolio import (
    PORTFOLIO_METRIC_NAME,
    CostModel,
    manifest_records_portfolio_engine,
)
from crucible.runner import run_job
from crucible.slots import dispatchable_slots
from crucible.slots import strategy as strategy_module
from crucible.slots.arms import read_register
from crucible.slots.cycle import MissingArtifactError, run_grade
from crucible.slots.inputs import SlotUnservableError
from crucible.slots.strategy import (
    NO_SETTLED_SESSION_METRIC,
    SLOT,
    UPSTREAM_CHAMPION_ABSENT_METRIC,
    ExitRuleSpec,
    PitParityVerdict,
    RegisteredStrategyArm,
    ResolvedSession,
    SlotStrategies,
    StrategyRecipe,
    SupersededArmUndeclaredError,
    _attestation_precondition,
    grade,
    load_strategy_slot,
    parse_strategy_document,
    produce,
    re_resolve_session,
    registration_specs,
    resolve_session,
)
from crucible.store import LocalStore
from tests.conftest import sessions_ending, synthetic_frames


def _next_session(day: dt.date) -> dt.date:
    """The first NYSE session strictly after ``day``."""
    day = day + dt.timedelta(days=1)
    while not is_trading_day(day):
        day += dt.timedelta(days=1)
    return day


AS_OF = dt.date(2026, 8, 28)
M_CHAMPION = "m:fixture_model:aaaaaaaaaaaa"
U_CHAMPION = "u:fixture_cut:bbbbbbbbbbbb"

FLAT_COST = """\
  cost_model:
    name: flat_bps_v0
    placeholder: true
    params:
      half_spread_bps: 2.5
      commission_bps: 0.5
      slippage_bps: 10.0
"""

IMPACT_COST = """\
  cost_model:
    name: sqrt_impact_v1
    placeholder: false
    params:
      half_spread_bps: 2.5
      commission_bps: 0.5
      impact_coef_bps: 12.0
      min_cost_bps: 1.0
"""

RULES = """\
  rules:
    - rule_id: position_loss_floor
      params:
        position_loss_floor_pct: -0.15
    - rule_id: profit_take
      params:
        profit_take_pct: 0.25
"""


def _recipe_yaml(name: str, *, registered_at: str | None, cost: str = FLAT_COST) -> str:
    head = [f"slot: {SLOT}", f"name: {name}"]
    if registered_at is not None:
        head.append(f"registered_at: '{registered_at}'")
    head.append(f"notes: fixture recipe for {name}")
    return "\n".join(head) + "\nspec:\n  benchmark: SPY\n" + cost + RULES


def _price_rows(
    days: list[dt.date], *, ticker: str, seed: int, start_price: float = 500.0
) -> pd.DataFrame:
    """One ticker's synthetic OHLCV rows. Each ticker needs its own `seed`, or the series would be
    copies of one another.
    """
    rng = random.Random(seed)
    price = start_price
    rows = []
    for day in days:
        price *= math.exp(rng.gauss(0.0003, 0.006))
        rows.append(
            {
                "trading_day": day,
                "ticker": ticker,
                "open_raw": price * 0.999,
                "high_raw": price * 1.004,
                "low_raw": price * 0.996,
                "close_raw": price,
                "volume_raw": 9e7,
            }
        )
    return pd.DataFrame(rows)


def _benchmark_rows(days: list[dt.date]) -> pd.DataFrame:
    return _price_rows(days, ticker="SPY", seed=7)


#: One proxy per required category, fewer than production's six. `estimate_factor_model` needs
#: `n >= k + 2` observations, so 3 factors need only 5 settled sessions.
ATTRIBUTION_FACTOR_PROXIES: dict[str, str] = {"market": "SPY", "size": "IWM", "sector_tech": "XLK"}

ATTRIBUTION_YAML = """\
attribution:
  benchmark_proxy: SPY
  shrinkage: ledoit_wolf
  factors:
    market:
      category: beta
      proxy: SPY
    size:
      category: size
      proxy: IWM
    sector_tech:
      category: sector
      proxy: XLK
"""


def _write_features(
    store, *, days: list[dt.date], tickers: list[str], dollar_volume_usd: float = 5e8
) -> None:
    """Write a minimal `dollar_volume_20d_raw` feature artifact per day.

    `_read_session_adv` reads only `ticker` and that column.
    """
    for day in days:
        frame = pd.DataFrame(
            {
                "trading_day": [day.isoformat()] * len(tickers),
                "ticker": tickers,
                "dollar_volume_20d_raw": [dollar_volume_usd] * len(tickers),
            }
        )
        store.put_bytes(
            features_key(DEFAULT_FEATURE_VERSION, day.isoformat()),
            frame.to_parquet(index=False),
        )


@pytest.fixture
def world(tmp_path):
    """A store with everything an S cycle needs, and the strategy tree beside it.

    The alpha comes from the M champion's `arm_predictions` and the eligibility mask from the U
    champion's cut, because the S job reads them there.
    """
    store = LocalStore(tmp_path / "store")
    days = sessions_ending(AS_OF, 60)
    frames = synthetic_frames(end=AS_OF, n_tickers=12, sessions=60)
    # Every factor proxy needs a real panel row, because the factor model is fitted on them. The
    # seeds are fixed, because `hash(ticker)` differs per process.
    proxy_seeds = {"SPY": 7, "IWM": 17, "XLK": 23}
    proxy_rows = [
        _price_rows(days, ticker=ticker, seed=proxy_seeds[ticker])
        for ticker in sorted({"SPY", *ATTRIBUTION_FACTOR_PROXIES.values()})
    ]
    panel = pd.concat(
        [frame.reset_index() for frame in frames.values()] + proxy_rows,
        ignore_index=True,
    )
    store.put_bytes(data_panel_key(AS_OF.isoformat()), panel.to_parquet(index=False))

    tickers = sorted(frames)
    for slot, champion in (("m", M_CHAMPION), ("u", U_CHAMPION)):
        store.put_bytes(
            champion_key(slot),
            json.dumps(
                {"schema_version": "champion_pointer.v1", "slot": slot, "arm_id": champion}
            ).encode("utf-8"),
        )
    # 7 decision days give 6 settled sessions, because the last never settles. The factor model
    # needs 5.
    decision_days = sessions_ending(AS_OF, 7)
    rng = np.random.default_rng(3)
    for day in decision_days:
        store.put_bytes(
            arm_predictions_key(M_CHAMPION, day.isoformat()),
            json.dumps(
                {
                    "schema_version": "arm_predictions.v1",
                    "arm_id": M_CHAMPION,
                    "trading_day": day.isoformat(),
                    "feature_version": "vfixture",
                    "predicted_alpha": {t: float(rng.normal(0.0005, 0.004)) for t in tickers},
                },
                indent=2,
                sort_keys=True,
            ).encode("utf-8"),
        )
        store.put_bytes(
            shadow_key(U_CHAMPION, day.isoformat()),
            json.dumps(
                {
                    "schema_version": "shadow.v1",
                    "arm_id": U_CHAMPION,
                    "trading_day": day.isoformat(),
                    "selection": tickers[:8],
                    "population": tickers,
                    "ranker": "momentum_sleeve",
                    "params": {},
                    "feature_version": "vfixture",
                },
                indent=2,
                sort_keys=True,
            ).encode("utf-8"),
        )

    root = tmp_path / "strategy"
    (root / "arms" / SLOT).mkdir(parents=True)
    (root / "arms" / SLOT / "stock_registry.yaml").write_text(
        _recipe_yaml("stock_registry", registered_at=decision_days[0].isoformat()),
        encoding="utf-8",
    )
    (root / "slots").mkdir(parents=True)
    (root / "slots" / "s.yaml").write_text(_PARAMS_YAML, encoding="utf-8")
    (root / "slots" / "attribution.yaml").write_text(ATTRIBUTION_YAML, encoding="utf-8")
    settings = Settings(store_uri=str(tmp_path / "store"), arctic_bucket="", strategy_dir=root)
    return store, settings, root, decision_days


def _run_produce(store, settings, days) -> list[str]:
    keys: list[str] = []
    for day in days:
        ctx = run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=day,
            discriminator=SLOT,
            run_mode="replay",
        )
        keys.extend(output["key"] for output in ctx.outputs)
    return keys


def _run_grade(store, settings, *, trading_day: dt.date = AS_OF):
    result: dict = {}

    def job(ctx):
        result.update(grade(ctx, settings=settings))

    ctx = run_job(
        "experiment.grade",
        job,
        store=store,
        trading_day=trading_day,
        discriminator=SLOT,
        run_mode="replay",
    )
    key = sorted(store.list_keys(manifest_prefix("experiment.grade", trading_day.isoformat())))[-1]
    return result, load_store_document(store, key), ctx


class TestTheSlotBecomesDispatchable:
    def test_dispatchable_slots_now_carries_s(self) -> None:
        """The weekly arc and the phase-1 clauses take their stages from this function, so S joins
        them by defining `produce` and `grade`.
        """
        assert SLOT in dispatchable_slots()
        assert callable(strategy_module.produce)
        assert callable(strategy_module.grade)

    def test_the_arc_expands_over_s(self) -> None:
        from crucible.weekly import ARC_SLOT_JOBS, arc_stages

        slots = {stage.slot for stage in arc_stages(AS_OF) if stage.job in ARC_SLOT_JOBS}
        assert SLOT in slots


class TestTheEvidenceReachesARealManifest:
    """The evidence is on artifacts that a real run wrote."""

    def test_a_graded_run_carries_the_portfolio_construction_document(self, world) -> None:
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok"
        evidence = manifest_records_portfolio_engine(manifest)
        assert evidence is not None, (
            "the S grading manifest carries no `portfolio_construction` row, so the "
            "phase-3 clause reads UNMEASURABLE — which is the exact state this job exists "
            "to change"
        )
        assert evidence["engine"] == "crucible.portfolio"
        assert evidence["cost_model"]["name"] == "flat_bps_v0"
        assert evidence["cost_model"]["placeholder"] is True
        assert evidence["sessions"] >= 1
        assert result["strategy_grades"]

    def test_the_phase_three_clause_reads_met_off_that_manifest(self, world) -> None:
        """The phase-3 construction clauses read this job's own output."""
        from crucible.gate import PHASE3_DELIVERABLES

        store, settings, _root, days = world
        _run_produce(store, settings, days)
        _result, manifest, _ctx = _run_grade(store, settings)

        by_id = {d.id: d for d in PHASE3_DELIVERABLES}
        for name in ("portfolio_engine_used_by_s_slot", "named_transaction_cost_model"):
            assert by_id[name].graded_by, (
                f"{name} carries no clause, so this job's evidence is read by nothing"
            )
        assert manifest_records_portfolio_engine(manifest) is not None

    def test_a_graded_run_carries_the_factor_attribution_document(self, world) -> None:
        """The call site is verified on the manifest that a real run wrote."""
        from crucible.attribution import manifest_records_factor_attribution

        store, settings, _root, days = world
        _run_produce(store, settings, days)
        result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok"
        evidence = manifest_records_factor_attribution(manifest)
        assert evidence is not None, (
            "the S grading manifest carries no `factor_attribution` row, so the phase-3 "
            "clause reads UNMEASURABLE — the exact state this issue exists to end"
        )
        assert evidence["engine"] == "crucible.attribution"
        assert set(ATTRIBUTION_FACTOR_PROXIES) <= {row["name"] for row in evidence["factors"]}
        assert set(evidence["category_totals"]) == {"beta", "sector", "size", "residual"}
        for figure in ("residual_alpha", "gross_return", "net_return"):
            assert isinstance(evidence[figure], float)
        assert result["strategy_grades"]

    def test_the_phase_three_attribution_clause_reads_met_off_that_manifest(self, world) -> None:
        """The phase-3 gate clause is met by this job's own output."""
        from crucible.gate import _clause_factor_neutral_attribution

        store, settings, _root, days = world
        _run_produce(store, settings, days)
        _result, _manifest, _ctx = _run_grade(store, settings)

        clause = _clause_factor_neutral_attribution(store, [AS_OF])
        assert clause.met is True, clause.detail

    def test_produce_writes_one_session_inputs_document_per_arm(self, world) -> None:
        store, settings, _root, days = world
        keys = _run_produce(store, settings, days)
        arm_id = registration_specs(load_strategy_slot(strategy_dir=settings.strategy_dir))[
            0
        ].arm_id
        for day in days:
            key = session_inputs_key(arm_id, day.isoformat())
            assert key in keys
            document = load_store_document(store, key)
            assert document["schema_version"] == "session_inputs.v1"
            assert document["alpha_source"] == arm_predictions_key(M_CHAMPION, day.isoformat())
            assert document["eligibility_source"] == shadow_key(U_CHAMPION, day.isoformat())
            # Each absence is a SENTENCE on the record, not a missing key.
            assert "no sector column" in document["sectors_source"]
            assert data_panel_key(day.isoformat()) in document["stance_caps_source"]
            assert len(document["stances"]) == len(document["tickers"])

    def test_the_grade_is_point_in_time_not_reconstructed(self, world) -> None:
        """Revising the upstream alpha after the sessions were recorded leaves the grade unchanged
        and makes the contamination attestation fail.
        """
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        before, _manifest, _ctx = _run_grade(store, settings)

        rng = np.random.default_rng(99)
        for day in days:
            key = arm_predictions_key(M_CHAMPION, day.isoformat())
            document = load_store_document(store, key)
            document["predicted_alpha"] = {
                ticker: float(rng.normal(0.01, 0.02)) for ticker in document["predicted_alpha"]
            }
            store.put_bytes(key, json.dumps(document, indent=2, sort_keys=True).encode("utf-8"))

        after, _manifest2, _ctx2 = _run_grade(store, settings)
        arm_id = next(iter(before["strategy_grades"]))
        assert after["strategy_grades"][arm_id]["cost_bps_total"] == pytest.approx(
            before["strategy_grades"][arm_id]["cost_bps_total"]
        ), "the grade moved when only an upstream artifact was revised — it is not PIT"
        assert after["strategy_grades"][arm_id]["attestation_mean_delta"] != 0.0, (
            "an upstream revision produced no attestation delta at all, so the check "
            "cannot see the contamination it exists to see"
        )
        assert before["strategy_grades"][arm_id]["attestation_mean_delta"] == 0.0, (
            "the two passes disagreed before anything was revised — the attestation is "
            "measuring something other than upstream revision"
        )


class TestTheAttestationMeasuresRevisionNotAChampionChange:
    """A new M or U champion must not read as contamination.

    `re_resolve_session` re-reads the sources that each session recorded, not the current
    pointers.
    """

    NEW_M = "m:fixture_successor:dddddddddddd"
    NEW_U = "u:fixture_successor:eeeeeeeeeeee"

    def _move_both_champions(self, store, days) -> None:
        rng = np.random.default_rng(41)
        for day in days:
            recorded = load_store_document(store, arm_predictions_key(M_CHAMPION, day.isoformat()))
            names = sorted(recorded["predicted_alpha"])
            store.put_bytes(
                arm_predictions_key(self.NEW_M, day.isoformat()),
                json.dumps(
                    {
                        **recorded,
                        "arm_id": self.NEW_M,
                        "predicted_alpha": {t: float(rng.normal(0.0, 0.02)) for t in names},
                    }
                ).encode("utf-8"),
            )
            shadow = load_store_document(store, shadow_key(U_CHAMPION, day.isoformat()))
            store.put_bytes(
                shadow_key(self.NEW_U, day.isoformat()),
                json.dumps({**shadow, "arm_id": self.NEW_U, "selection": names[-8:]}).encode(
                    "utf-8"
                ),
            )
        for slot, arm in (("m", self.NEW_M), ("u", self.NEW_U)):
            store.put_bytes(
                champion_key(slot),
                json.dumps(
                    {"schema_version": "champion_pointer.v1", "slot": slot, "arm_id": arm}
                ).encode("utf-8"),
            )

    def test_an_upstream_champion_change_alone_is_not_contamination(self, world) -> None:
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        self._move_both_champions(store, days)

        result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok", manifest.get("reason")
        for arm_id, graded in result["strategy_grades"].items():
            assert graded["attestation"] == "PASS", (arm_id, graded)
            assert graded["attestation_mean_delta"] == 0.0, (arm_id, graded)

    def test_re_resolution_reads_the_recorded_sources_not_the_pointers(self, world) -> None:
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        arm_id = registration_specs(load_strategy_slot(strategy_dir=settings.strategy_dir))[
            0
        ].arm_id
        recorded = ResolvedSession.from_dict(
            load_store_document(store, session_inputs_key(arm_id, days[0].isoformat()))
        )
        self._move_both_champions(store, days)

        again = re_resolve_session(store, recorded=recorded)

        assert again == recorded

    def test_an_unrecognised_recorded_source_is_refused_not_guessed(self, world) -> None:
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        arm_id = registration_specs(load_strategy_slot(strategy_dir=settings.strategy_dir))[
            0
        ].arm_id
        recorded = ResolvedSession.from_dict(
            load_store_document(store, session_inputs_key(arm_id, days[0].isoformat()))
        )
        with pytest.raises(MissingArtifactError, match="does not recognise"):
            re_resolve_session(
                store, recorded=dataclasses.replace(recorded, eligibility_source="somewhere/else")
            )


class TestTheGradeFilesEachArmsAttestation:
    """The arena cycle records only refused arms, so each arm's verdict is also a row on the grade
    manifest, where `crucible.promote.read_graded_attestation` reads it.
    """

    def test_every_graded_arm_has_one_attestation_row(self, world) -> None:
        from crucible.champion import ATTESTATION_METRIC
        from crucible.promote import read_graded_attestation

        store, settings, _root, days = world
        _run_produce(store, settings, days)
        result, manifest, _ctx = _run_grade(store, settings)

        rows = [m for m in manifest["metrics"] if m["name"] == ATTESTATION_METRIC]
        assert sorted(r["arm_id"] for r in rows) == sorted(result["strategy_grades"])
        for row in rows:
            graded = result["strategy_grades"][row["arm_id"]]
            assert row["attestation"]["kind"] == "pit_parity"
            assert row["attestation"]["status"] == graded["attestation"]
            assert row["status"] == ("OK" if graded["attestation"] == "PASS" else "FAIL")
            attestation = read_graded_attestation(store, SLOT, AS_OF.isoformat(), row["arm_id"])
            assert attestation["status"] == "PASS"


class TestParticipationAwareGradingEndToEnd:
    """A `sqrt_impact_v1` arm registers and grades with a real ADV vector and a real book notional,
    not a placeholder cost model.
    """

    def test_a_sqrt_impact_arm_grades_with_real_adv_and_notional(self, world) -> None:
        store, settings, root, days = world
        population = load_store_document(store, shadow_key(U_CHAMPION, days[0].isoformat()))[
            "population"
        ]
        _write_features(store, days=days, tickers=[*population, "SPY"])
        (root / "arms" / SLOT / "impact.yaml").write_text(
            _recipe_yaml("impact", registered_at=days[0].isoformat(), cost=IMPACT_COST),
            encoding="utf-8",
        )

        _run_produce(store, settings, days)
        result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok"
        assert result["refused"] == []
        impact_grade = next(
            g for g in result["strategy_grades"].values() if g["cost_model"] == "sqrt_impact_v1"
        )
        assert impact_grade["sessions"] >= 1

        evidences = [
            m["portfolio_construction"]
            for m in manifest["metrics"]
            if m["name"] == PORTFOLIO_METRIC_NAME
        ]
        impact_evidence = next(e for e in evidences if e["cost_model"]["name"] == "sqrt_impact_v1")
        assert impact_evidence["cost_model"]["placeholder"] is False
        assert impact_evidence["cost_model"]["params"] == {
            "half_spread_bps": 2.5,
            "commission_bps": 0.5,
            "impact_coef_bps": 12.0,
            "min_cost_bps": 1.0,
        }
        assert impact_evidence["params"]["book_notional_usd"] == pytest.approx(1_000_000.0)
        assert impact_evidence["components"]["cost_model"]["reason"] == "sqrt_impact", (
            "the sqrt-impact term did not engage — it fell back to the flat branch, which "
            "is exactly the fallback-cost-model defect this arm's refusal exists to prevent"
        )

        # A flat cost model never reads the notional, so the flat arm's grade is unchanged.
        flat_evidence = next(e for e in evidences if e["cost_model"]["name"] == "flat_bps_v0")
        assert flat_evidence["cost_model"]["placeholder"] is True


class TestRefusalsAreRecordedFirstAndPerArm:
    def test_an_arm_with_no_oos_clock_registers_stamped_from_its_first_run(self, world) -> None:
        """A recipe without `registered_at` registers and is stamped with this run's trading day.
        The clock starts at the first scorable cycle, not at a filing date.
        """
        store, settings, root, days = world
        (root / "arms" / SLOT / "no_clock.yaml").write_text(
            _recipe_yaml("no_clock", registered_at=None), encoding="utf-8"
        )
        ctx = run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=days[-1],
            discriminator=SLOT,
            run_mode="replay",
        )
        rows = [m for m in ctx.metrics if m["name"] == "arm_refused_at_registration"]
        assert rows == [], "a recipe declaring no `registered_at` registers, it is not refused"
        # Both arms produced — the sibling AND the one with no declared clock.
        assert any(m["name"] == "arms_produced" and m["value"] == 2.0 for m in ctx.metrics)

        recipe = parse_strategy_document(
            (root / "arms" / SLOT / "no_clock.yaml").read_bytes(), origin="no_clock.yaml"
        )
        record = read_register(store, SLOT).state(recipe.arm_id).record
        assert record.created_date == days[-1].isoformat()

    def test_an_already_registered_undeclared_arm_keeps_its_first_stamp(self, world) -> None:
        """A second cycle keeps the first date and never stamps the arm again."""
        store, settings, root, days = world
        (root / "arms" / SLOT / "no_clock.yaml").write_text(
            _recipe_yaml("no_clock", registered_at=None), encoding="utf-8"
        )
        run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=days[0],
            discriminator=SLOT,
            run_mode="replay",
        )
        run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=days[-1],
            discriminator=SLOT,
            run_mode="replay",
        )
        recipe = parse_strategy_document(
            (root / "arms" / SLOT / "no_clock.yaml").read_bytes(), origin="no_clock.yaml"
        )
        record = read_register(store, SLOT).state(recipe.arm_id).record
        assert record.created_date == days[0].isoformat()

    def test_no_registered_at_and_no_cycle_context_still_refuses(self, world) -> None:
        """Called without a register and a `today`, `load_strategy_slot` has nothing to stamp the
        clock with.
        """
        store, settings, root, days = world
        (root / "arms" / SLOT / "no_clock.yaml").write_text(
            _recipe_yaml("no_clock", registered_at=None), encoding="utf-8"
        )
        loaded = load_strategy_slot(strategy_dir=root)
        refused = {r.arm: r for r in loaded.refused}
        assert "no_clock" in refused
        assert "registered_at" in refused["no_clock"].reason
        assert [a.name for a in loaded.registered] == ["stock_registry"]

    def test_a_future_registered_at_is_refused_by_name(self, world) -> None:
        """One of the two refusal cases a DECLARED `registered_at` still has:
        a clock cannot start in the future. Per arm, never slot-wide."""
        store, settings, root, days = world
        future = _next_session(days[-1])
        (root / "arms" / SLOT / "premature.yaml").write_text(
            _recipe_yaml("premature", registered_at=future.isoformat()), encoding="utf-8"
        )
        ctx = run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=days[-1],
            discriminator=SLOT,
            run_mode="replay",
        )
        rows = [m for m in ctx.metrics if m["name"] == "arm_refused_at_registration"]
        assert [r["status"] for r in rows] == ["unservable"]
        assert "AFTER" in rows[0]["status_reason"]
        assert "premature" in rows[0]["source_path"]
        # Per arm, never slot-wide: the sibling still produced.
        assert any(m["name"] == "arms_produced" and m["value"] == 1.0 for m in ctx.metrics)

    def test_a_registered_at_moved_after_the_first_register_row_is_refused(self, world) -> None:
        """Declaring a later date than the first stamp must not re-date an arm."""
        store, settings, root, days = world
        (root / "arms" / SLOT / "mover.yaml").write_text(
            _recipe_yaml("mover", registered_at=None), encoding="utf-8"
        )
        run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=days[0],
            discriminator=SLOT,
            run_mode="replay",
        )
        recipe = parse_strategy_document(
            (root / "arms" / SLOT / "mover.yaml").read_bytes(), origin="mover.yaml"
        )
        first_recorded = read_register(store, SLOT).state(recipe.arm_id).record.created_date
        assert first_recorded == days[0].isoformat()

        (root / "arms" / SLOT / "mover.yaml").write_text(
            _recipe_yaml("mover", registered_at=days[-1].isoformat()), encoding="utf-8"
        )
        ctx = run_job(
            "experiment.run",
            lambda c: produce(c, settings=settings),
            store=store,
            trading_day=days[-1],
            discriminator=SLOT,
            run_mode="replay",
        )
        rows = [
            m
            for m in ctx.metrics
            if m["name"] == "arm_refused_at_registration" and "mover" in m["source_path"]
        ]
        assert rows and rows[0]["status"] == "unservable"
        assert "AFTER" in rows[0]["status_reason"]
        # The register row is untouched: still the date the arm first registered.
        unchanged = read_register(store, SLOT).state(recipe.arm_id).record.created_date
        assert unchanged == days[0].isoformat()

    def test_a_participation_model_registers_once_adv_and_notional_are_wired(self, world) -> None:
        """A participation-aware arm registers because its ADV and book notional both exist."""
        store, settings, root, days = world
        (root / "arms" / SLOT / "impact.yaml").write_text(
            _recipe_yaml("impact", registered_at=days[0].isoformat(), cost=IMPACT_COST),
            encoding="utf-8",
        )
        loaded = load_strategy_slot(strategy_dir=root)
        assert loaded.refused == ()
        assert sorted(a.name for a in loaded.registered) == ["impact", "stock_registry"]

    def test_a_participation_model_still_refuses_with_no_adv_column_declared(
        self, world, monkeypatch
    ) -> None:
        """The relaxed refusal is not a no-op: it still fires when the
        catalog genuinely cannot produce the series the model needs."""
        store, settings, root, days = world
        (root / "arms" / SLOT / "impact.yaml").write_text(
            _recipe_yaml("impact", registered_at=days[0].isoformat(), cost=IMPACT_COST),
            encoding="utf-8",
        )
        monkeypatch.setattr(strategy_module, "_adv_column_declared", lambda: False)
        loaded = load_strategy_slot(strategy_dir=root)
        refused = {r.arm: r for r in loaded.refused}
        assert "impact" in refused
        assert refused["impact"].unresolvable == ("adv_usd",)
        assert "NOT swapped for a flat one" in refused["impact"].reason
        assert [a.name for a in loaded.registered] == ["stock_registry"]

    def test_a_participation_model_still_refuses_with_no_notional_field_declared(
        self, world, monkeypatch
    ) -> None:
        """The other half of the same guard: no declared book-notional field."""
        store, settings, root, days = world
        (root / "arms" / SLOT / "impact.yaml").write_text(
            _recipe_yaml("impact", registered_at=days[0].isoformat(), cost=IMPACT_COST),
            encoding="utf-8",
        )
        monkeypatch.setattr(strategy_module, "_notional_field_declared", lambda: False)
        loaded = load_strategy_slot(strategy_dir=root)
        refused = {r.arm: r for r in loaded.refused}
        assert "impact" in refused
        assert refused["impact"].unresolvable == ("portfolio_notional",)
        assert [a.name for a in loaded.registered] == ["stock_registry"]

    def test_the_raise_that_guards_the_same_substitution_still_fires(self) -> None:
        """A participation-aware recipe given a book without a per-date cost raises. It is never
        charged a flat rate.
        """
        from crucible.portfolio import CostModelInputError
        from crucible.slots.strategy import Book, grade_arm

        recipe = StrategyRecipe(
            name="impact",
            rules=(ExitRuleSpec(rule_id="profit_take", params={"profit_take_pct": 0.25}),),
            cost_model=CostModel(
                name="sqrt_impact_v1",
                placeholder=False,
                params={
                    "half_spread_bps": 2.5,
                    "commission_bps": 0.5,
                    "impact_coef_bps": 12.0,
                    "min_cost_bps": 1.0,
                },
            ),
        )
        book = Book(
            dates=("2026-08-27",),
            portfolio_returns=(0.001,),
            benchmark_returns=(0.0005,),
            turnover=(0.1,),
        )
        with pytest.raises(CostModelInputError, match="prices participation"):
            grade_arm(recipe, book, as_of="2026-08-28")

    def test_every_arm_refused_makes_the_whole_slot_unservable_and_pages(self, world) -> None:
        """The rows are on the manifest before the raise, and `crucible.alerts.evaluate_failure`
        pages on that manifest.
        """
        from crucible.alerts import evaluate_failure

        store, settings, root, days = world
        future = _next_session(days[-1])
        (root / "arms" / SLOT / "stock_registry.yaml").write_text(
            _recipe_yaml("stock_registry", registered_at=future.isoformat()), encoding="utf-8"
        )
        with pytest.raises(SlotUnservableError):
            run_job(
                "experiment.run",
                lambda c: produce(c, settings=settings),
                store=store,
                trading_day=days[-1],
                discriminator=SLOT,
                run_mode="replay",
            )
        key = sorted(store.list_keys(manifest_prefix("experiment.run", days[-1].isoformat())))[-1]
        manifest = load_store_document(store, key)
        assert manifest["status"] == "failed"
        rows = [m for m in manifest["metrics"] if m["name"] == "arm_refused_at_registration"]
        assert rows and rows[0]["status"] == "unservable", (
            "the whole-slot case paged with a reason and no per-arm rows — the least "
            "informative manifest of the three possible outcomes, on the worst of them"
        )
        pages = evaluate_failure(
            store, now=dt.datetime.combine(days[-1], dt.time(22, 0), tzinfo=dt.UTC)
        )
        assert [page.job for page in pages] == ["experiment.run"]

    def test_an_arm_with_no_settled_session_is_refused_per_arm_not_slot_wide(self, world) -> None:
        """A decision is held through the next session, so an arm whose only session is today has no
        book yet.

        When today's is the only recorded session, the grade completes `ok` with a declared
        `unmeasurable` row and writes no arena cycle.
        """
        store, settings, _root, days = world
        _run_produce(store, settings, [days[-1]])
        result, manifest, _ctx = _run_grade(store, settings)
        assert manifest["status"] == "ok"
        rows = [m for m in manifest["metrics"] if m["name"] == "arm_refused_at_registration"]
        assert rows and "no settled session" in rows[0]["status_reason"]
        declared = [m for m in manifest["metrics"] if m["name"] == NO_SETTLED_SESSION_METRIC]
        assert len(declared) == 1
        assert declared[0]["status"] == "unmeasurable"
        assert "value" not in declared[0], "an unmeasurable row carries no number"
        assert result["declared_outcome"] == NO_SETTLED_SESSION_METRIC
        assert not store.exists(arena_cycle_key(SLOT, AS_OF.isoformat()))
        assert arena_cycle_key(SLOT, AS_OF.isoformat()) not in {
            o["key"] for o in manifest["outputs"]
        }

    def test_nothing_recorded_at_all_is_not_a_warm_up(self, world) -> None:
        """An M champion exists and no S session was recorded on the arc day:
        `experiment.run[s]` wrote nothing that should exist. That still fails."""
        store, settings, _root, _days = world
        with pytest.raises(MissingArtifactError, match="no settled session"):
            _run_grade(store, settings)

    def test_an_unsettled_session_other_than_today_is_not_a_warm_up(self, world) -> None:
        """An earlier session that did not settle means the panel lacks a session, and the warm-up
        outcome must not hide that.
        """
        store, settings, _root, days = world
        _run_produce(store, settings, [days[-2]])
        panel = pd.read_parquet(
            __import__("io").BytesIO(store.get_bytes(data_panel_key(AS_OF.isoformat())))
        )
        store.put_bytes(
            data_panel_key(AS_OF.isoformat()),
            panel[panel["trading_day"] != AS_OF].to_parquet(index=False),
        )
        with pytest.raises(MissingArtifactError, match="no settled session"):
            _run_grade(store, settings)


class TestTheEngineSeamsAreAdditiveAndNotDisplaceable:
    def test_a_series_without_settled_dates_is_refused(self, world) -> None:
        store, settings, _root, _days = world

        class _Ctx:
            def __init__(self, s):
                self.store = s
                self.trading_day = AS_OF

        with pytest.raises(ValueError, match="supplied together"):
            run_grade(_Ctx(store), slot=SLOT, settings=settings, series={})

    def test_the_control_exclusion_survives_a_caller_supplied_precondition(self, world) -> None:
        """A caller's precondition must not replace a control's exclusion from the pointer.

        This slot has no champion, so the null control is the baseline incumbent and is exempt
        from the veto. It still cannot take the pointer, and the planted control is never exempt.
        """
        from nousergon_lib.arena.engine import ServingPrecondition

        store, settings, _root, days = world
        _run_produce(store, settings, days)
        result, _manifest, _ctx = _run_grade(store, settings)
        cycle = load_store_document(store, arena_cycle_key(SLOT, AS_OF.isoformat()))
        ineligible = cycle["decision"]["ineligible"]
        controls = [arm for arm in ineligible if "control_" in arm]
        baseline = result["incumbent_source"]["arm_id"]
        assert result["incumbent_source"]["source"] == "baseline_control"
        assert [a for a in controls if "control_planted_" in a] == controls
        assert len(controls) == 1
        for arm in controls:
            assert any(rule["name"] == "not_a_control_arm" for rule in ineligible[arm])
        assert result["pointer"]["champion"] not in controls
        assert baseline not in result["promotable_arms"]
        assert ServingPrecondition  # imported for the contract it names

    def test_a_supplied_series_for_an_unregistered_arm_is_refused(self, world) -> None:
        """An arm scored without a register row is policy §3's defect exactly."""
        from nousergon_lib.arena.window import ArmSeries

        store, settings, _root, days = world
        _run_produce(store, settings, days)
        specs = registration_specs(load_strategy_slot(strategy_dir=settings.strategy_dir))

        class _Ctx:
            def __init__(self, s):
                self.store = s
                self.trading_day = AS_OF
                self.metrics: list = []

            def record_input(self, *a, **k) -> None:
                pass

            def record_metric(self, metric) -> None:
                self.metrics.append(metric)

        with pytest.raises(MissingArtifactError, match="the register does not score"):
            run_grade(
                _Ctx(store),
                slot=SLOT,
                settings=settings,
                horizon_trading_days=1,
                specs=specs,
                series={
                    "s:not_a_real_arm:0123456789ab": ArmSeries(
                        arm_id="s:not_a_real_arm:0123456789ab",
                        scores={days[0].isoformat(): 0.01},
                    )
                },
                settled_dates=[days[0].isoformat()],
            )


class TestTheAttestationCannotBeRoundedUp:
    @pytest.mark.parametrize("status", ["PARTIAL", "UNKNOWN", "FAIL"])
    def test_anything_but_pass_fails_the_serving_precondition(self, status: str) -> None:
        """Plan §9.1: a card without `attestation: PASS` renders UNVERIFIED,
        never a grade. Policy §5.1: an uncomputed gate is not a pass."""
        precondition = _attestation_precondition(
            PitParityVerdict(status=status, reason="fixture", coverage_fraction=0.5)
        )
        assert precondition.passed is False
        assert status in precondition.reason

    def test_pass_passes(self) -> None:
        assert _attestation_precondition(
            PitParityVerdict(status="PASS", reason="fixture", coverage_fraction=1.0)
        ).passed


class TestLineageIsProvenanceUntilThereIsARowToLinkTo:
    def _arm(self, name: str, supersedes: str | None) -> RegisteredStrategyArm:
        return RegisteredStrategyArm(
            StrategyRecipe(
                name=name,
                rules=(ExitRuleSpec(rule_id="profit_take", params={"profit_take_pct": 0.25}),),
                cost_model=CostModel(
                    name="flat_bps_v0",
                    placeholder=True,
                    params={
                        "half_spread_bps": 2.5,
                        "commission_bps": 0.5,
                        "slippage_bps": 10.0,
                    },
                ),
                supersedes=supersedes,
                registered_at="2026-08-03",
            )
        )

    def test_a_pointer_at_an_arm_the_slot_never_declares_still_raises(self) -> None:
        loaded = SlotStrategies(
            registered=(self._arm("child", "s:ghost:0123456789ab"),), refused=()
        )
        with pytest.raises(SupersededArmUndeclaredError, match="ghost"):
            registration_specs(loaded)

    def test_a_pointer_at_a_registered_sibling_becomes_a_link(self) -> None:
        parent = self._arm("parent", None)
        child = self._arm("child", parent.arm_id)
        specs = registration_specs(SlotStrategies(registered=(parent, child), refused=()))
        assert specs[1].supersedes == parent.arm_id
        assert specs[1].notes == ""


def _remove_m_pointer(store) -> None:
    """`champions/` holds U (and R) pointers and no M pointer."""
    (store.root / champion_key("m")).unlink()
    assert not store.exists(champion_key("m"))


def _latest_manifest(store, job: str, day: dt.date) -> dict:
    key = sorted(store.list_keys(manifest_prefix(job, day.isoformat())))[-1]
    return load_store_document(store, key)


def _declared_rows(manifest: dict, name: str) -> list[dict]:
    return [m for m in manifest["metrics"] if m["name"] == name]


class TestNoMChampionIsADeclaredOutcome:
    """Without an M champion, S's three stages complete `ok` and say why they measured nothing. A
    skipped stage would read as a missing manifest.
    """

    def _assert_declared(self, manifest: dict) -> dict:
        assert manifest["status"] == "ok", manifest.get("reason")
        rows = _declared_rows(manifest, UPSTREAM_CHAMPION_ABSENT_METRIC)
        assert len(rows) == 1
        row = rows[0]
        assert row["status"] == "unmeasurable"
        assert "value" not in row and "unit" not in row, "an unmeasurable row carries no number"
        assert row["source_path"] == champion_key("m")
        assert champion_key("m") in row["status_reason"]
        return row

    def test_run_completes_ok_and_constructs_nothing(self, world) -> None:
        store, settings, _root, days = world
        _remove_m_pointer(store)
        assert _run_produce(store, settings, [days[-1]]) == []
        self._assert_declared(_latest_manifest(store, "experiment.run", days[-1]))
        assert not [k for k in store.list_keys("experiments/") if "session_inputs" in k]
        # Registering an arm now would start its out-of-sample clock with nothing to score.
        assert not store.exists(arm_register_key(SLOT))

    def test_grade_completes_ok_and_writes_no_cycle(self, world) -> None:
        store, settings, _root, _days = world
        _remove_m_pointer(store)
        result, manifest, _ctx = _run_grade(store, settings)
        self._assert_declared(manifest)
        assert result["declared_outcome"] == UPSTREAM_CHAMPION_ABSENT_METRIC
        assert not store.exists(arena_cycle_key(SLOT, AS_OF.isoformat()))

    def test_promote_completes_ok_and_files_no_verdict(self, world, monkeypatch) -> None:
        from crucible.cli import main

        store, _settings, root, _days = world
        _remove_m_pointer(store)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        assert main(["promote", "--slot", SLOT, "--date", AS_OF.isoformat()]) == 0
        manifest = _latest_manifest(store, "promote", AS_OF)
        self._assert_declared(manifest)
        # Without a grade there is no `pointer_moved` row, so the phase-3 promotion clause cannot
        # read this as a verdict to hold.
        assert not _declared_rows(manifest, "pointer_moved")
        assert not store.exists(champion_key(SLOT))

    def test_the_arc_s_stages_all_complete_through_the_cli(self, world, monkeypatch) -> None:
        """Runs the exact arguments that the weekly arc uses for S, in its order."""
        from crucible.cli import main
        from crucible.weekly import arc_stages

        store, _settings, root, _days = world
        _remove_m_pointer(store)
        assert store.exists(champion_key("u"))
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        stages = [
            s
            for s in arc_stages(AS_OF)
            if s.slot == SLOT and s.job in {"experiment.run", "experiment.grade", "promote"}
        ]
        assert [s.job for s in stages] == ["experiment.run", "experiment.grade", "promote"]
        for stage in stages:
            argv = stage.argv(trading_day=AS_OF, store=str(store.root), run_mode="replay")
            assert main(argv) == 0, argv
            self._assert_declared(_latest_manifest(store, stage.job, AS_OF))

    def test_promote_after_m_seats_its_first_champion_in_the_same_arc(
        self, world, monkeypatch
    ) -> None:
        """M seats its first champion after S was graded without one. `promote[s]` must accept the
        grade run's declaration in place of a cycle, or it fails the rest of the arc.
        """
        from crucible.cli import main
        from crucible.weekly import arc_stages

        store, _settings, root, _days = world
        seated = store.get_bytes(champion_key("m"))
        _remove_m_pointer(store)
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        stages = {
            s.job: s
            for s in arc_stages(AS_OF)
            if s.slot == SLOT and s.job in {"experiment.run", "experiment.grade", "promote"}
        }
        for job in ("experiment.run", "experiment.grade"):
            argv = stages[job].argv(trading_day=AS_OF, store=str(store.root), run_mode="replay")
            assert main(argv) == 0, argv
            self._assert_declared(_latest_manifest(store, job, AS_OF))
        # `promote[m]`, between the two, seats the pointer.
        store.put_bytes(champion_key("m"), seated)
        argv = stages["promote"].argv(trading_day=AS_OF, store=str(store.root), run_mode="replay")
        assert main(argv) == 0, argv

        manifest = _latest_manifest(store, "promote", AS_OF)
        assert manifest["status"] == "ok", manifest.get("reason")
        rows = _declared_rows(manifest, UPSTREAM_CHAMPION_ABSENT_METRIC)
        assert len(rows) == 1
        assert rows[0]["status"] == "unmeasurable"
        assert "value" not in rows[0] and "unit" not in rows[0]
        grade_key = manifest_key("experiment.grade", AS_OF.isoformat(), discriminator=SLOT)
        assert rows[0]["source_path"] == grade_key
        assert "promote[m]" in rows[0]["status_reason"]
        # No verdict, no pointer, and no register row: nothing was graded.
        assert not _declared_rows(manifest, "pointer_moved")
        assert not _declared_rows(manifest, NO_SETTLED_SESSION_METRIC)
        assert not store.exists(champion_key(SLOT))
        assert not store.exists(arm_register_key(SLOT))

    def test_an_m_pointer_present_when_grade_ran_takes_the_ordinary_path(
        self, world, monkeypatch
    ) -> None:
        """Promote follows the grade run's own row, not its own view of the pointer."""
        from crucible.cli import main

        store, settings, root, days = world
        _run_produce(store, settings, days)
        _result, grade_manifest, _ctx = _run_grade(store, settings)
        assert not _declared_rows(grade_manifest, UPSTREAM_CHAMPION_ABSENT_METRIC)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        assert main(["promote", "--slot", SLOT, "--date", AS_OF.isoformat()]) == 0
        manifest = _latest_manifest(store, "promote", AS_OF)
        assert _declared_rows(manifest, "pointer_moved")
        assert not _declared_rows(manifest, UPSTREAM_CHAMPION_ABSENT_METRIC)

    def test_an_m_pointer_whose_arm_produced_nothing_still_fails_the_run(self, world) -> None:
        """The pointer EXISTS: a serving path with no feed fails loud."""
        store, settings, _root, days = world
        store.put_bytes(
            champion_key("m"),
            json.dumps(
                {
                    "schema_version": "champion_pointer.v1",
                    "slot": "m",
                    "arm_id": "m:never_predicted:cccccccccccc",
                }
            ).encode("utf-8"),
        )
        with pytest.raises(KeyError, match="never_predicted"):
            _run_produce(store, settings, [days[-1]])
        manifest = _latest_manifest(store, "experiment.run", days[-1])
        assert manifest["status"] == "failed"
        assert not _declared_rows(manifest, UPSTREAM_CHAMPION_ABSENT_METRIC)

    def test_an_m_pointer_naming_no_arm_still_fails_the_run(self, world) -> None:
        """A pointer that exists but names no arm is malformed, not absent."""
        store, settings, _root, days = world
        store.put_bytes(
            champion_key("m"),
            json.dumps({"schema_version": "champion_pointer.v1", "slot": "m"}).encode("utf-8"),
        )
        with pytest.raises(MissingArtifactError, match="has no alpha"):
            _run_produce(store, settings, [days[-1]])

    def test_resolve_session_still_raises_with_no_m_pointer(self, world) -> None:
        """The trader's direct call is a serving path: unchanged."""
        store, _settings, _root, days = world
        _remove_m_pointer(store)
        with pytest.raises(MissingArtifactError, match="has no alpha"):
            resolve_session(store, trading_day=days[-1].isoformat())

    def test_the_history_producer_still_raises_with_no_m_pointer(self, world) -> None:
        """A backfill asked for S history that cannot exist has failed."""
        store, settings, _root, days = world
        _remove_m_pointer(store)
        with pytest.raises(MissingArtifactError, match="has no alpha"):
            run_job(
                "experiment.backfill",
                lambda c: strategy_module.produce_history(c, settings=settings),
                store=store,
                trading_day=days[-1],
                discriminator=f"{SLOT}.stock_registry",
                run_mode="replay",
            )


class TestTheWarmUpReachesPromote:
    """`promote[s]` reads the warm-up that the grade declared on its manifest, because no cycle was
    written.
    """

    def test_promote_after_a_declared_warm_up_completes_ok(self, world, monkeypatch) -> None:
        from crucible.cli import main

        store, settings, root, days = world
        _run_produce(store, settings, [days[-1]])
        _result, grade_manifest, _ctx = _run_grade(store, settings)
        assert _declared_rows(grade_manifest, NO_SETTLED_SESSION_METRIC)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        assert main(["promote", "--slot", SLOT, "--date", AS_OF.isoformat()]) == 0
        manifest = _latest_manifest(store, "promote", AS_OF)
        assert manifest["status"] == "ok"
        rows = _declared_rows(manifest, NO_SETTLED_SESSION_METRIC)
        assert len(rows) == 1 and rows[0]["status"] == "unmeasurable"
        assert not _declared_rows(manifest, "pointer_moved")
        assert not store.exists(champion_key(SLOT))

    def test_a_graded_cycle_is_acted_on_not_declared(self, world, monkeypatch) -> None:
        """Settled sessions and an M pointer: `promote[s]` takes the ordinary
        path and files its `pointer_moved` verdict, and no declared row."""
        from crucible.cli import main

        store, settings, root, days = world
        _run_produce(store, settings, days)
        _run_grade(store, settings)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        assert main(["promote", "--slot", SLOT, "--date", AS_OF.isoformat()]) == 0
        manifest = _latest_manifest(store, "promote", AS_OF)
        assert _declared_rows(manifest, "pointer_moved")
        assert not _declared_rows(manifest, NO_SETTLED_SESSION_METRIC)
        assert not _declared_rows(manifest, UPSTREAM_CHAMPION_ABSENT_METRIC)

    def test_an_ok_grade_that_claims_no_cycle_and_declared_nothing_still_refuses(
        self, world, monkeypatch
    ) -> None:
        """Only the grade run's own declaration stands in for a cycle."""
        from crucible.cli import main
        from crucible.promote import PromotionRefused

        store, settings, root, days = world
        _run_produce(store, settings, days)
        _run_grade(store, settings)
        key = sorted(store.list_keys(manifest_prefix("experiment.grade", AS_OF.isoformat())))[-1]
        document = load_store_document(store, key)
        document["outputs"] = []
        store.put_bytes(key, json.dumps(document).encode("utf-8"))
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        monkeypatch.setenv("CRUCIBLE_STRATEGY_DIR", str(root))
        with pytest.raises(PromotionRefused, match="does not claim"):
            main(["promote", "--slot", SLOT, "--date", AS_OF.isoformat()])


#: Six factors, as in production, so `estimate_factor_model` needs 8 observations. A weekly book has
#: that many sessions of its own only after its eighth arc.
PRODUCTION_SHAPED_ATTRIBUTION_YAML = """\
attribution:
  benchmark_proxy: SPY
  shrinkage: ledoit_wolf
  factors:
    market:
      category: beta
      proxy: SPY
    size:
      category: size
      proxy: IWM
      short_proxy: SPY
    sector_technology:
      category: sector
      proxy: XLK
    sector_health_care:
      category: sector
      proxy: XLV
    sector_financials:
      category: sector
      proxy: XLF
    sector_energy:
      category: sector
      proxy: XLE
"""


class TestAWeeklyBookIsAttributedOverTheSessionItEarned:
    """A weekly book has too few sessions of its own to fit six loadings.

    The loadings are fitted on the trailing daily panel, and the return is decomposed over the
    session that earned it, the one after the decision day.
    """

    @pytest.fixture
    def weekly_world(self, world):
        store, settings, root, days = world
        panel = pd.read_parquet(
            __import__("io").BytesIO(store.get_bytes(data_panel_key(AS_OF.isoformat())))
        )
        panel_days = sorted(set(panel["trading_day"]))
        extra = [
            _price_rows(panel_days, ticker=ticker, seed=seed)
            for ticker, seed in (("XLV", 29), ("XLF", 31), ("XLE", 37))
        ]
        store.put_bytes(
            data_panel_key(AS_OF.isoformat()),
            pd.concat([panel, *extra], ignore_index=True).to_parquet(index=False),
        )
        (root / "slots" / "attribution.yaml").write_text(
            PRODUCTION_SHAPED_ATTRIBUTION_YAML, encoding="utf-8"
        )
        # Two arcs a week apart, the second on the arc day itself, give one settled session.
        decision_days = [days[1], days[-1]]
        _run_produce(store, settings, decision_days)
        return store, settings, decision_days

    def test_one_settled_weekly_session_grades_ok_with_attribution(self, weekly_world) -> None:
        from crucible.attribution import manifest_records_factor_attribution

        store, settings, _decision_days = weekly_world
        result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok", manifest.get("reason")
        construction = manifest_records_portfolio_engine(manifest)
        assert construction is not None and construction["sessions"] == 1
        evidence = manifest_records_factor_attribution(manifest)
        assert evidence is not None
        # Fit over the daily panel, at the library's own floor — never lowered.
        assert evidence["window_sessions"] >= 6 + 2
        assert evidence["model"]["n_obs"] == evidence["window_sessions"]
        assert evidence["model"]["n_factors"] == 6
        assert result["strategy_grades"]

    def test_contributions_use_the_settle_session_not_the_decision_day(self, weekly_world) -> None:
        from crucible.attribution import manifest_records_factor_attribution

        store, settings, decision_days = weekly_world
        _result, manifest, _ctx = _run_grade(store, settings)
        evidence = manifest_records_factor_attribution(manifest)
        assert evidence is not None

        panel = pd.read_parquet(
            __import__("io").BytesIO(store.get_bytes(data_panel_key(AS_OF.isoformat())))
        )
        returns = strategy_module._close_returns(panel)
        settle = _next_session(decision_days[0]).isoformat()
        assert evidence["trading_day"] == settle
        decision = decision_days[0].isoformat()
        for row in evidence["factors"]:
            earned = float(returns.loc[settle, row["proxy"]])
            entered = float(returns.loc[decision, row["proxy"]])
            if "short_proxy" in row:
                earned -= float(returns.loc[settle, row["short_proxy"]])
                entered -= float(returns.loc[decision, row["short_proxy"]])
            assert row["contribution_return"] == pytest.approx(row["exposure"] * earned), row
            assert row["contribution_return"] != pytest.approx(row["exposure"] * entered), row


class TestANameThePanelDroppedIsAttributedOnlyIfHeld:
    """A name absent from the panel is skipped only when it was never held and the day's compile
    names it as departed with no stored history. Any other absence fails the slot.
    """

    @staticmethod
    def _drop_from_panel(store, tickers, *, without_history: list[str] | None = None) -> None:
        """Drop ``tickers`` from the panel.

        ``without_history`` also writes the day's coverage record, naming those tickers as
        departed with no stored history.
        """
        key = data_panel_key(AS_OF.isoformat())
        panel = pd.read_parquet(__import__("io").BytesIO(store.get_bytes(key)))
        store.put_bytes(key, panel[~panel["ticker"].isin(tickers)].to_parquet(index=False))
        if without_history is not None:
            store.put_bytes(
                coverage_key(AS_OF.isoformat()),
                json.dumps(
                    {
                        "schema_version": "coverage.v1",
                        "trading_day": AS_OF.isoformat(),
                        "departed_without_history": sorted(without_history),
                    }
                ).encode("utf-8"),
            )

    @staticmethod
    def _held_names(monkeypatch, store, settings) -> set[str]:
        """Every name any constructed book weighted, measured off a real grade."""
        held: set[str] = set()
        real = strategy_module.construct_book

        def spy(**kwargs):
            constructed = real(**kwargs)
            tickers = kwargs["universe"].tickers
            for weights in constructed.weights:
                held.update(t for t, w in zip(tickers, weights, strict=True) if float(w) != 0.0)
            return constructed

        monkeypatch.setattr(strategy_module, "construct_book", spy)
        _result, manifest, _ctx = _run_grade(store, settings)
        monkeypatch.setattr(strategy_module, "construct_book", real)
        assert manifest["status"] == "ok", manifest.get("reason")
        return held - {"SPY", strategy_module.CASH_TICKER}

    @staticmethod
    def _never_held(monkeypatch, store, settings, days) -> list[str]:
        """OLN's shape exactly: priced by M, outside U's cut, so ineligible on
        every session and pinned to weight zero by the solver."""
        _run_produce(store, settings, days)
        priced = set(
            load_store_document(store, arm_predictions_key(M_CHAMPION, days[0].isoformat()))[
                "predicted_alpha"
            ]
        )
        cut = set(
            load_store_document(store, shadow_key(U_CHAMPION, days[0].isoformat()))["selection"]
        )
        ineligible = sorted(priced - cut)
        assert ineligible, "the fixture must price a name outside the U cut"
        assert not set(ineligible) & TestANameThePanelDroppedIsAttributedOnlyIfHeld._held_names(
            monkeypatch, store, settings
        )
        return ineligible

    def test_a_never_held_name_with_no_stored_history_does_not_fail_the_grade(
        self, world, monkeypatch
    ) -> None:
        store, settings, _root, days = world
        ineligible = self._never_held(monkeypatch, store, settings, days)
        self._drop_from_panel(store, ineligible, without_history=ineligible)

        _result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok", manifest.get("reason")

    @pytest.mark.parametrize("statement", ["no coverage record", "not named in it"])
    def test_a_never_held_name_the_compile_did_not_declare_missing_fails_the_grade(
        self, world, monkeypatch, statement
    ) -> None:
        """The panel must be recompiled when the data layer still has the name's history. The
        refusal says so.
        """
        store, settings, _root, days = world
        ineligible = self._never_held(monkeypatch, store, settings, days)
        self._drop_from_panel(
            store, ineligible, without_history=None if statement == "no coverage record" else []
        )

        with pytest.raises(MissingArtifactError, match="crucible data.heal"):
            _run_grade(store, settings)

    def test_a_held_name_missing_from_the_panel_still_fails_the_grade(
        self, world, monkeypatch
    ) -> None:
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        held = sorted(self._held_names(monkeypatch, store, settings))
        assert held, "the fixture's book must hold at least one name"
        # A held name without a return series cannot be attributed, whatever the compile declared.
        self._drop_from_panel(store, held, without_history=held)

        with pytest.raises(MissingArtifactError, match="has no row in the price panel"):
            _run_grade(store, settings)


class TestTheInputsAreNamedWhenTheyAreAbsent:
    """Every refusal on this path names the KEY the operator's next action is
    about. A reason that does not name it sends them looking."""

    def test_no_m_champion_means_the_slot_has_no_alpha(self, world) -> None:
        store, settings, _root, days = world
        store.put_bytes(
            champion_key("m"),
            json.dumps({"schema_version": "champion_pointer.v1", "slot": "m"}).encode("utf-8"),
        )
        with pytest.raises(MissingArtifactError, match="has no alpha"):
            resolve_session(store, trading_day=days[0].isoformat())

    def test_a_u_champion_that_produced_no_cut_is_refused(self, world) -> None:
        store, settings, _root, days = world
        store.put_bytes(
            champion_key("u"),
            json.dumps(
                {
                    "schema_version": "champion_pointer.v1",
                    "slot": "u",
                    "arm_id": "u:never_ran:cccccccccccc",
                }
            ).encode("utf-8"),
        )
        with pytest.raises(MissingArtifactError, match="wrote no cut"):
            resolve_session(store, trading_day=days[0].isoformat())

    def test_no_u_champion_records_the_absence_rather_than_assuming_a_cut(self, world) -> None:
        store, settings, _root, days = world
        store.put_bytes(
            champion_key("u"),
            json.dumps({"schema_version": "champion_pointer.v1", "slot": "u"}).encode("utf-8"),
        )
        session = resolve_session(store, trading_day=days[0].isoformat())
        assert all(session.eligibility)
        assert "recorded absence" in session.eligibility_source

    def test_a_benchmark_the_panel_does_not_carry_is_refused_not_proxied(
        self, world, tmp_path
    ) -> None:
        """Grading against a benchmark that the recipe did not declare can invert wins and
        losses.
        """
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        panel = pd.read_parquet(
            __import__("io").BytesIO(store.get_bytes(data_panel_key(AS_OF.isoformat())))
        )
        store.put_bytes(
            data_panel_key(AS_OF.isoformat()),
            panel[panel["ticker"] != "SPY"].to_parquet(index=False),
        )
        with pytest.raises(MissingArtifactError, match="carries no rows for"):
            _run_grade(store, settings)

    def test_a_factor_proxy_the_panel_does_not_carry_is_refused_not_stubbed(self, world) -> None:
        """No proxy or figure stands in for a missing factor series."""
        store, settings, _root, days = world
        _run_produce(store, settings, days)
        panel = pd.read_parquet(
            __import__("io").BytesIO(store.get_bytes(data_panel_key(AS_OF.isoformat())))
        )
        store.put_bytes(
            data_panel_key(AS_OF.isoformat()),
            panel[panel["ticker"] != "IWM"].to_parquet(index=False),
        )
        with pytest.raises(MissingArtifactError, match="attribution factor 'size' proxies 'IWM'"):
            _run_grade(store, settings)

    def test_an_unknown_arm_selector_is_refused_rather_than_producing_nothing(self, world) -> None:
        store, settings, _root, days = world
        with pytest.raises(MissingArtifactError, match="no arm named"):
            run_job(
                "experiment.run",
                lambda c: produce(c, settings=settings, arm_name="not_filed"),
                store=store,
                trading_day=days[0],
                discriminator=SLOT,
                run_mode="replay",
            )

    def test_the_store_is_the_source_when_there_is_no_checkout(self, world) -> None:
        """The spot-box path. Same parse, same refusals, no second loader."""
        from crucible.keys import strategy_arm_key

        store, settings, root, days = world
        store.put_bytes(
            strategy_arm_key(SLOT, "stock_registry"),
            (root / "arms" / SLOT / "stock_registry.yaml").read_bytes(),
        )
        from_store = load_strategy_slot(store=store)
        from_checkout = load_strategy_slot(strategy_dir=root)
        assert [a.arm_id for a in from_store.registered] == [
            a.arm_id for a in from_checkout.registered
        ]

    def test_neither_source_is_refused(self) -> None:
        with pytest.raises(ValueError, match="either a store or a strategy_dir"):
            load_strategy_slot()

    def test_a_session_document_of_another_version_is_refused(self) -> None:
        from crucible.slots.strategy import ResolvedSession

        with pytest.raises(ValueError, match="read wrong, not read approximately"):
            ResolvedSession.from_dict({"schema_version": "session_inputs.v0"})


_PARAMS_YAML = """\
portfolio:
  risk_aversion: 5.0
  cash_sleeve_pct: 0.03
  max_sector_pct: 0.25
  min_position_pct: 0.005
  covariance_shrinkage: ledoit_wolf
  sigma_horizon_days: 1
  ewma_lambda_decay: 0.94
  vol_target_annual: null
  alpha_uncertainty_penalty: 0.0
  alpha_uncertainty_min_cv: 0.01
  max_pct_adv: null
  max_daily_turnover: 0.15
  large_move_turnover_flag: 0.35
  conviction_budget_gate_enabled: true
  conviction_ir_floor: 0.35
  conviction_ir_full: 0.75
  conviction_budget_min_multiple: 0.05
  conviction_gate_min_names: 3
  max_position_pct: null
  ineligible_held_exit: forced
  book_notional_usd: 1000000.0
"""


class TestARuledMBenchServesZeroAlphaAtOneChokepoint:
    """A benched M slot keeps its pointer, its feed and its priced universe. Only the alpha is zero,
    under a named record.

    `resolve_session` applies this, so the S grade and the traded book stay the same.
    """

    @staticmethod
    def _bench(store, days, *, champion: str = M_CHAMPION, effective_index: int = -3):
        from tests.support.bench import file_bench

        return file_bench(
            store,
            champion,
            effective=days[effective_index].isoformat(),
            filed_on=days[0].isoformat(),
        )

    def test_a_covered_session_serves_zero_alpha_named_by_the_bench(self, world) -> None:
        from crucible.keys import slot_bench_key

        store, _settings, _root, days = world
        day = days[-1].isoformat()
        unbenched = resolve_session(store, trading_day=day)
        self._bench(store, days)

        benched = resolve_session(store, trading_day=day)

        assert benched.alpha_source == slot_bench_key("m")
        assert set(benched.alpha_hat) == {0.0}
        assert any(a != 0.0 for a in unbenched.alpha_hat), "the fixture's alpha is not zero"
        # The priced universe and the cut are the champion's, unchanged.
        assert benched.tickers == unbenched.tickers
        assert benched.eligibility == unbenched.eligibility
        assert benched.eligibility_source == unbenched.eligibility_source

    def test_a_session_before_the_bench_takes_effect_is_resolved_as_it_was(self, world) -> None:
        store, _settings, _root, days = world
        day = days[0].isoformat()
        before = resolve_session(store, trading_day=day)
        self._bench(store, days)
        assert resolve_session(store, trading_day=day) == before

    def test_a_bench_ruled_on_another_arm_is_refused(self, world) -> None:
        from crucible.bench import SlotBenchError

        store, _settings, _root, days = world
        self._bench(store, days, champion="m:other:cccccccccccc")
        with pytest.raises(SlotBenchError, match="a ruling nobody made"):
            resolve_session(store, trading_day=days[-1].isoformat())

    def test_the_attestation_re_reads_the_bench(self, world) -> None:
        from crucible.keys import slot_bench_key

        store, _settings, _root, days = world
        self._bench(store, days)
        recorded = resolve_session(store, trading_day=days[-1].isoformat())
        assert re_resolve_session(store, recorded=recorded) == recorded

        (store.root / slot_bench_key("m")).unlink()
        with pytest.raises(MissingArtifactError, match="no longer filed"):
            re_resolve_session(store, recorded=recorded)

    def test_the_s_cycle_records_and_grades_on_the_benched_vector(self, world) -> None:
        """Produce records the bench as each covered session's alpha source. The grade uses the zero
        vector and files `ok` with a passing attestation.
        """
        from crucible.keys import slot_bench_key

        store, settings, _root, days = world
        self._bench(store, days)
        _run_produce(store, settings, days)
        arm_id = registration_specs(load_strategy_slot(strategy_dir=settings.strategy_dir))[
            0
        ].arm_id
        sources = {
            day: load_store_document(store, session_inputs_key(arm_id, day.isoformat()))[
                "alpha_source"
            ]
            for day in days
        }
        assert [sources[d] == slot_bench_key("m") for d in days] == [False] * 4 + [True] * 3

        result, manifest, _ctx = _run_grade(store, settings)

        assert manifest["status"] == "ok", manifest.get("reason")
        graded = result["strategy_grades"][arm_id]
        assert graded["attestation"] == "PASS", graded
        assert graded["attestation_mean_delta"] == 0.0, graded
