"""The compiled panel carries a row for every factor-attribution proxy.

S grading raises if a proxy named in the attribution spec has no row, and most proxies (`IWM`,
the sector ETFs) are no slot's benchmark. So `run_daily` also fetches the symbols the spec names.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest
import yaml

from crucible.data import FramePriceSource, MissingSourceError, run_daily
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.keys import data_panel_key, strategy_slot_key
from crucible.manifest import read_manifest
from crucible.runner import run_job
from crucible.slots import attribution_factor_symbols
from tests.conftest import synthetic_frames

# Three proxies: SPY, which is also S's benchmark, plus `IWM` (size) and `XLK` (sector), which
# `declared_benchmark_symbols` does not name.
_ATTRIBUTION_SPEC = {
    "attribution": {
        "benchmark_proxy": "SPY",
        "shrinkage": "ledoit_wolf",
        "factors": {
            "market": {"category": "beta", "proxy": "SPY"},
            "size_factor": {"category": "size", "proxy": "IWM"},
            "sector_tech": {"category": "sector", "proxy": "XLK"},
        },
    }
}

_NON_BENCHMARK_PROXIES = ("IWM", "XLK")


def _write_attribution_spec(store) -> None:
    store.put_bytes(
        strategy_slot_key("attribution"), yaml.safe_dump(_ATTRIBUTION_SPEC).encode("utf-8")
    )


class TestAttributionFactorSymbols:
    def test_no_spec_declared_yields_no_extra_symbols(self, store) -> None:
        """A run with no attribution spec is legitimate and must still compile."""
        assert attribution_factor_symbols(store=store) == frozenset()

    def test_symbols_are_derived_from_the_declared_spec_never_hand_kept(self, store) -> None:
        _write_attribution_spec(store)
        assert attribution_factor_symbols(store=store) == {"SPY", "IWM", "XLK"}

    def test_no_spec_declared_in_a_checkout_directory_yields_no_extra_symbols(
        self, tmp_path
    ) -> None:
        """The same absence, read from a checkout and not from the store."""
        strategy_dir = tmp_path / "strategy"
        (strategy_dir / "slots").mkdir(parents=True)
        assert attribution_factor_symbols(strategy_dir=strategy_dir) == frozenset()

    def test_a_checkout_directory_spec_is_derived_too(self, tmp_path) -> None:
        strategy_dir = tmp_path / "strategy"
        (strategy_dir / "slots").mkdir(parents=True)
        (strategy_dir / "slots" / "attribution.yaml").write_text(
            yaml.safe_dump(_ATTRIBUTION_SPEC), encoding="utf-8"
        )
        assert attribution_factor_symbols(strategy_dir=strategy_dir) == {"SPY", "IWM", "XLK"}

    def test_a_spread_factors_short_proxy_is_included_too(self, store) -> None:
        """A spread factor reads its short leg like its long one, so both need a panel row."""
        spec = {
            "attribution": {
                "benchmark_proxy": "SPY",
                "factors": {
                    "size_factor": {
                        "category": "size",
                        "proxy": "IWM",
                        "short_proxy": "SPY",
                    },
                    "sector_tech": {"category": "sector", "proxy": "XLK"},
                    "market": {"category": "beta", "proxy": "SPY"},
                },
            }
        }
        store.put_bytes(strategy_slot_key("attribution"), yaml.safe_dump(spec).encode("utf-8"))
        assert attribution_factor_symbols(store=store) == {"SPY", "IWM", "XLK"}

    def test_neither_a_store_nor_a_strategy_dir_raises(self) -> None:
        with pytest.raises(ValueError, match="needs either a store or a strategy_dir"):
            attribution_factor_symbols()


class TestPanelCarriesEveryAttributionProxy:
    def test_a_compiled_panel_contains_a_row_for_every_attribution_proxy(
        self, store, frames, benchmark_frames, cycle_date
    ) -> None:
        _write_attribution_spec(store)
        proxy_frames = synthetic_frames(
            end=cycle_date, names=list(_NON_BENCHMARK_PROXIES), seed=20260913
        )
        source = FramePriceSource(
            {**frames, **benchmark_frames, **proxy_frames},
            snapshot="frames:attribution-proxies",
        )
        run_job(
            "data.daily",
            lambda c: run_daily(
                c,
                point_in_time=UnavailablePointInTimeSource(
                    reason="synthetic fixture market carries no fundamentals"
                ),
                source=source,
                expected_symbols=sorted(frames),
            ),
            store=store,
            trading_day=cycle_date,
        )
        manifest = read_manifest(store, "data.daily", cycle_date.isoformat())
        assert manifest["status"] == "ok", manifest.get("reason")

        panel_bytes = store.get_bytes(data_panel_key(cycle_date.isoformat()))
        panel = pd.read_parquet(io.BytesIO(panel_bytes))
        tickers_on_day = set(panel.loc[panel["trading_day"] == cycle_date, "ticker"])

        for symbol in ("SPY", *_NON_BENCHMARK_PROXIES):
            assert symbol in tickers_on_day, (
                f"the compiled panel for {cycle_date} carries no row for {symbol!r}, "
                "a ticker the attribution spec proxies a factor with — "
                "`crucible.attribution.compute_factor_attribution` would raise "
                "MissingArtifactError against this panel"
            )

    def test_a_proxy_absent_from_the_price_source_fails_loud(
        self, store, frames, benchmark_frames, cycle_date
    ) -> None:
        """A proxy the source cannot serve fails the compile; the row is never omitted or
        zero-filled.
        """
        _write_attribution_spec(store)
        source_missing_proxies = FramePriceSource(
            {**frames, **benchmark_frames}, snapshot="frames:missing-attribution-proxy"
        )
        with pytest.raises(MissingSourceError, match="IWM"):
            run_job(
                "data.daily",
                lambda c: run_daily(
                    c,
                    point_in_time=UnavailablePointInTimeSource(
                        reason="synthetic fixture market carries no fundamentals"
                    ),
                    source=source_missing_proxies,
                    expected_symbols=sorted(frames),
                ),
                store=store,
                trading_day=cycle_date,
            )
        assert not store.exists(data_panel_key(cycle_date.isoformat())), (
            "a compile that cannot serve a declared attribution proxy must leave no "
            "panel behind, exactly like any other refused day"
        )

    def test_no_attribution_spec_declared_does_not_break_an_ordinary_compile(
        self, store, frames, source, cycle_date
    ) -> None:
        """An empty `attribution_factor_symbols` is not a refusal."""
        run_job(
            "data.daily",
            lambda c: run_daily(
                c,
                point_in_time=UnavailablePointInTimeSource(
                    reason="synthetic fixture market carries no fundamentals"
                ),
                source=source,
                expected_symbols=sorted(frames),
            ),
            store=store,
            trading_day=cycle_date,
        )
        manifest = read_manifest(store, "data.daily", cycle_date.isoformat())
        assert manifest["status"] == "ok", manifest.get("reason")

    def test_an_attribution_proxy_already_in_the_declared_universe_is_not_refetched(
        self, store, frames, benchmark_frames, cycle_date
    ) -> None:
        _write_attribution_spec(store)
        proxy_frames = synthetic_frames(
            end=cycle_date, names=list(_NON_BENCHMARK_PROXIES), seed=20260913
        )
        merged = {**frames, **benchmark_frames, **proxy_frames}
        expected = [*sorted(frames), "IWM"]

        calls: list[list[str] | None] = []
        real_source = FramePriceSource(merged, snapshot="frames:proxy-already-declared")
        original_load_panel = real_source.load_panel

        def _tracking_load_panel(*, end, lookback_days, symbols=None):
            calls.append(list(symbols) if symbols is not None else None)
            return original_load_panel(end=end, lookback_days=lookback_days, symbols=symbols)

        real_source.load_panel = _tracking_load_panel  # type: ignore[method-assign]

        run_job(
            "data.daily",
            lambda c: run_daily(
                c,
                point_in_time=UnavailablePointInTimeSource(
                    reason="synthetic fixture market carries no fundamentals"
                ),
                source=real_source,
                expected_symbols=expected,
            ),
            store=store,
            trading_day=cycle_date,
        )

        # One call for the universe, which already holds IWM, and one for the rest (SPY, XLK).
        assert len(calls) == 2, calls
        assert "IWM" not in (calls[1] or [])
