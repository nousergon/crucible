from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from crucible.keys import data_panel_key
from crucible.models import MetricRecordRow
from crucible.portfolio import portfolio_metric_record
from crucible.slots.strategy import (
    _build_sessions,
    _resolved_session,
    _universe_for,
    construct_book,
)
from crucible.stance import classify_stance
from tests.test_strategy_session_resolution import _arm, _cash, _params
from tests.test_strategy_session_resolution import world as world


def test_classifier_matches_v1_on_fixed_inputs() -> None:
    # Labels from crucible-predictor model/stance_classifier.py, feature path.
    assert classify_stance(momentum_20d=0.20, debt_to_equity=4.0) == "momentum"
    assert classify_stance(momentum_20d=-0.20, eps_ttm=2.0) == "value"
    assert classify_stance() == "quality"
    assert classify_stance(days_to_earnings=10.0) == "catalyst"
    assert classify_stance(momentum_20d=-0.08, debt_to_equity=0.0) == "value"
    assert classify_stance(momentum_20d=-0.06, debt_to_equity=0.0) == "quality"
    assert classify_stance(momentum_20d=0.07, price_vs_ma50=1.01, debt_to_equity=1.0) == "quality"
    assert classify_stance(momentum_20d=0.07, price_vs_ma50=1.12, debt_to_equity=1.0) == "momentum"


def test_value_is_capped_at_seven_tenths_of_max_and_momentum_at_max(world) -> None:
    store, settings, _, _ = world
    arm = _arm(settings)
    day, settle = "2026-01-06", "2026-01-07"
    dates = pd.bdate_range(end=day, periods=50).date
    tickers = ("SYNTH_A", "SYNTH_B", "SYNTH_C")
    panel = pd.DataFrame(
        {
            "trading_day": np.tile(dates, 2),
            "ticker": np.repeat(tickers[:2], len(dates)),
            "close_raw": np.concatenate(
                [np.linspace(100.0, 40.0, len(dates)), np.linspace(20.0, 100.0, len(dates))]
            ),
        }
    )
    store.put_bytes(data_panel_key(day), panel.to_parquet(index=False))
    feature_key = "synthetic-features.parquet"
    features = pd.DataFrame({"ticker": [tickers[1]], "debt_to_equity_div2_ratio": [2.0]})
    store.put_bytes(feature_key, features.to_parquet(index=False))
    session = _resolved_session(
        store=store,
        trading_day=day,
        predicted={ticker: 1.0 for ticker in tickers},
        cut=None,
        alpha_source="synthetic",
        eligibility_source="synthetic",
        stance_feature_key=feature_key,
        legacy_stance_source=None,
    )
    assert session.stances == ("value", "momentum", None)
    assert session.stance_caps == (0.7, 1.0, 1.0)
    universe = _universe_for([session], benchmark=arm.recipe.benchmark)
    returns = pd.DataFrame(0.001, index=[day, settle], columns=[*tickers, arm.recipe.benchmark])
    (inputs,) = _build_sessions(
        [session],
        returns=returns,
        benchmark=arm.recipe.benchmark,
        universe=universe,
        next_session={day: settle},
        adv_by_day={},
    )
    params = replace(
        _params(settings),
        max_position_pct=0.10,
        max_daily_turnover=None,
        max_sector_pct=1.0,
        max_pct_adv=None,
    )
    book = construct_book(
        recipe=arm.recipe,
        params=params,
        universe=universe,
        sessions=[
            replace(
                inputs, alpha_hat=np.array([1.0, 1.0, 1.0, 0.0, 0.0]), covariance=np.eye(5) * 0.001
            )
        ],
        portfolio_notional=params.book_notional_usd,
        w_initial=_cash(universe),
    )
    (weights,) = book.weights
    assert weights[:3] == pytest.approx((0.07, 0.10, 0.10), abs=1e-5)
    metric = portfolio_metric_record(book.evidence, now_utc="2026-01-07T00:00:00Z")
    MetricRecordRow.model_validate(metric)
    assert metric["portfolio_construction"]["stance_cap_counts"][day] == {
        "momentum": 1,
        "value": 1,
        "quality": 0,
        "catalyst": 0,
        "missing": 1,
    }


def test_dust_renormalization_cannot_raise_a_stock_above_its_stance_cap() -> None:
    from crucible.portfolio import solve_target_weights
    from tests.test_portfolio import _baseline_universe
    from tests.test_portfolio import _params as portfolio_params

    inputs = _baseline_universe(n_active=4, sector_labels=["a", "b", "c", "d"])
    inputs["params"] = portfolio_params(
        max_position_pct=0.10, min_position_pct=0.04, max_daily_turnover=None
    )
    inputs["stance_caps"] = np.array([0.07, 0.03, 0.03, 0.03, 1.0, 1.0])
    inputs["alpha_hat"] = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.0])
    result = solve_target_weights(**inputs, preserve_stance_caps=True)
    assert result.weights[0] == pytest.approx(0.07, abs=1e-8)
    assert sum(result.weights) == pytest.approx(1.0)
