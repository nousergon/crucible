"""The v1 predictor's feature-based stance label for portfolio sizing."""

from __future__ import annotations

import datetime as dt
import math
import statistics
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from io import BytesIO
from typing import Literal, cast

import pandas as pd  # pyright: ignore[reportMissingTypeStubs] - pandas has no bundled stubs

from crucible.features import read_features
from crucible.keys import data_panel_key
from crucible.store import Store

Stance = Literal["momentum", "value", "quality", "catalyst"]
# The v1 optimizer's defaults. Order also matches the predictor's tie break.
STANCE_FACTORS: Mapping[Stance, float] = {
    "momentum": 1.0,
    "value": 0.7,
    "quality": 0.8,
    "catalyst": 0.6,
}


def _sigmoid(x: float) -> float:
    z = math.exp(-abs(x))
    return 1.0 / (1.0 + z) if x >= 0.0 else z / (1.0 + z)


def _finite(value: float, default: float) -> float:
    return value if math.isfinite(value) else default


def classify_stance(
    *,
    momentum_20d: float = 0.0,
    price_vs_ma50: float = 1.0,
    realized_vol_20d: float = 0.20,
    debt_to_equity: float = 0.5,
    eps_ttm: float = 0.0,
    days_to_earnings: float = math.nan,
) -> Stance:
    """Port v1's raw scores. Softmax is monotonic and sizing needs only the winner."""
    momentum_20d = _finite(momentum_20d, 0.0)
    # V1 also treats numeric zero on these three inputs as its default.
    price_vs_ma50 = _finite(price_vs_ma50, 1.0) or 1.0
    realized_vol_20d = _finite(realized_vol_20d, 0.20) or 0.20
    debt_to_equity = _finite(debt_to_equity, 0.5) or 0.5
    eps_ttm = _finite(eps_ttm, 0.0)

    momentum = _sigmoid(momentum_20d / 0.05) + max(0.0, min(0.2, (price_vs_ma50 - 1.0) * 2.0))
    debt_quality = _sigmoid((1.5 - debt_to_equity) * 2.0)
    earnings_quality = _sigmoid(eps_ttm * 0.5)
    value = _sigmoid(-momentum_20d / 0.05) * ((debt_quality + earnings_quality) / 2.0) * 2.0
    vol_quality = _sigmoid((0.30 - realized_vol_20d) / 0.30)
    quality = (vol_quality + debt_quality) / 2.0 * 1.5
    catalyst = 0.0
    if 0.0 <= days_to_earnings <= 60.0:
        diff = days_to_earnings - 10.0
        catalyst = 1.5 * math.exp(-(diff * diff) / (2.0 * 12.0 * 12.0))

    scores: dict[Stance, float] = {
        "momentum": momentum,
        "value": value,
        "quality": quality,
        "catalyst": catalyst,
    }
    return max(scores, key=scores.__getitem__)


def read_stances(
    store: Store, *, trading_day: str, feature_key: str, tickers: Sequence[str]
) -> dict[str, Stance]:
    """Read the decision-day panel and PIT fundamentals, with v1 feature defaults.

    V2 carries neither trailing EPS nor a point-in-time earnings calendar.
    Its R feed does not carry the v1 qualitative pillar assessment. Use the
    predictor's feature path, with neutral EPS and no event score.
    """
    wanted = set(tickers)
    debt: dict[str, float] = {}
    if store.exists(feature_key):
        features = read_features(store.get_bytes(feature_key))
        if "debt_to_equity_div2_ratio" in features:
            rows = cast(
                "Iterable[tuple[str, float | None]]",
                cast("pd.DataFrame", features[["ticker", "debt_to_equity_div2_ratio"]]).itertuples(
                    index=False, name=None
                ),
            )
            debt = {
                ticker: 2.0 * ratio
                for ticker, ratio in rows
                if ticker in wanted and ratio is not None
            }

    stances: dict[str, Stance] = {
        ticker: classify_stance(debt_to_equity=ratio)
        for ticker, ratio in debt.items()
        if math.isfinite(ratio)
    }
    panel_key = data_panel_key(trading_day)
    if not store.exists(panel_key):
        return stances

    day = dt.date.fromisoformat(trading_day)
    panel = pd.read_parquet(  # pyright: ignore[reportUnknownMemberType] - parquet filter stubs
        BytesIO(store.get_bytes(panel_key)),
        columns=["ticker", "trading_day", "close_raw"],
        filters=[("trading_day", "<=", day), ("ticker", "in", list(wanted))],
    ).sort_values("trading_day")
    rows = cast(
        "Iterable[tuple[str, dt.date, float]]",
        cast("pd.DataFrame", panel[["ticker", "trading_day", "close_raw"]]).itertuples(
            index=False, name=None
        ),
    )
    closes: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=50))
    observed_today: set[str] = set()
    for ticker, price_day, close in rows:
        if ticker not in wanted or price_day > day:
            continue
        history = closes[ticker]
        history.append(close if math.isfinite(close) or not history else history[-1])
        if price_day == day:
            observed_today.add(ticker)

    for ticker in observed_today:
        close = list(closes[ticker])
        latest = close[-1]
        if not math.isfinite(latest):
            continue
        momentum = math.nan
        vol = math.nan
        if len(close) >= 21 and all(price > 0.0 for price in close[-21:]):
            recent = close[-21:]
            momentum = latest / recent[0] - 1.0
            daily = [
                today / yesterday - 1.0
                for yesterday, today in zip(recent[:-1], recent[1:], strict=True)
            ]
            vol = statistics.stdev(daily) * math.sqrt(252.0)
        ma50 = statistics.mean(close) if len(close) == 50 else math.nan
        # The v1 feature supplies fractional distance even though its scorer
        # centers the bonus at 1. Preserve that pairing for parity.
        ma_distance = (latest - ma50) / ma50 if ma50 > 0.0 else math.nan
        stances[ticker] = classify_stance(
            momentum_20d=momentum,
            price_vs_ma50=ma_distance,
            realized_vol_20d=vol,
            debt_to_equity=debt.get(ticker, math.nan),
        )
    return stances
