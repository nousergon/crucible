"""`regime.daily` and `regime.backfill`: the market-state reading filed per session (aec#14082)."""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import shutil
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crucible import regime, track_a
from crucible.calendar import is_trading_day
from crucible.cli import main
from crucible.daily_chain import run_serve_chain
from crucible.features import DEFAULT_FEATURE_VERSION
from crucible.keys import features_key, regime_key, strategy_slot_key
from crucible.manifest import manifest_key
from crucible.regime import (
    REGIME_HISTORY_SESSIONS,
    RegimeConflictError,
    RegimeParams,
    RegimeParamsError,
    load_regime_params_from_store,
)
from crucible.regime_jobs import MissingCompiledDayError, RegimeHistoryError
from crucible.store import LocalStore

TICKERS = 12
START = dt.date(2022, 1, 3)
PARAMS_YAML = "regime:\n  normal_at: -0.5\n  stressed_at: 0.5\n  crisis_at: 1.5\n"
PARAMS = RegimeParams(normal_at=-0.5, stressed_at=0.5, crisis_at=1.5)


def _sessions(count: int) -> list[str]:
    days: list[str] = []
    day = START
    while len(days) < count:
        if is_trading_day(day):
            days.append(day.isoformat())
        day += dt.timedelta(days=1)
    return days


def _day_frame(day: str, position: int, rng: np.random.Generator) -> pd.DataFrame:
    market = 0.0005 * math.sin(position / 5.0) + float(rng.normal(0.0, 0.002))
    return pd.DataFrame(
        {
            "trading_day": [pd.Timestamp(day)] * TICKERS,
            "ticker": [f"T{ticker:02d}" for ticker in range(TICKERS)],
            "market_return_1d_log_return": [market] * TICKERS,
            "momentum_20d_log_return": rng.normal(0.0, 0.05, TICKERS),
            "close_to_sma50_ratio": rng.uniform(0.9, 1.1, TICKERS),
            "close_to_sma200_ratio": rng.uniform(0.85, 1.15, TICKERS),
        }
    )


def _seed(root: Path, count: int) -> tuple[list[str], pd.DataFrame]:
    """A LocalStore holding ``count`` compiled sessions and the regime params."""
    store = LocalStore(root)
    rng = np.random.default_rng(11)
    days = _sessions(count)
    frames: list[pd.DataFrame] = []
    for position, day in enumerate(days):
        frame = _day_frame(day, position, rng)
        frames.append(frame)
        buffer = io.BytesIO()
        frame.to_parquet(buffer)
        store.put_bytes(features_key(DEFAULT_FEATURE_VERSION, day), buffer.getvalue())
    store.put_bytes(strategy_slot_key("regime"), PARAMS_YAML.encode())
    return days, pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def long_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str], pd.DataFrame]:
    root = tmp_path_factory.mktemp("regime-900")
    days, panel = _seed(root, 900)
    return root, days, panel


@pytest.fixture(scope="module")
def short_template(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[str], pd.DataFrame]:
    root = tmp_path_factory.mktemp("regime-400")
    days, panel = _seed(root, 400)
    return root, days, panel


def _copy(template: Path, tmp_path: Path) -> Path:
    target = tmp_path / "store"
    shutil.copytree(template, target)
    return target


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRUCIBLE_STORE", raising=False)
    monkeypatch.delenv("CRUCIBLE_STRATEGY_DIR", raising=False)


def _run(job: str, root: Path, *argv: str) -> int:
    return main([job, *argv, "--store", str(root), "--run-mode", "replay"])


def _regime_keys(root: Path) -> list[str]:
    return sorted(LocalStore(root).list_keys("regime/"))


# -- 1. the parameter loader ---------------------------------------------------


class TestLoader:
    def test_a_checkout_and_a_store_read_the_same_params(self, tmp_path: Path) -> None:
        checkout = tmp_path / "strategy"
        (checkout / "slots").mkdir(parents=True)
        (checkout / "slots" / "regime.yaml").write_text(PARAMS_YAML)
        store = LocalStore(tmp_path / "store")
        store.put_bytes(strategy_slot_key("regime"), PARAMS_YAML.encode())
        from_checkout = load_regime_params_from_store(strategy_dir=checkout)
        from_store = load_regime_params_from_store(store=store)
        assert from_checkout == from_store == PARAMS

    def test_an_absent_key_names_the_key(self, tmp_path: Path) -> None:
        with pytest.raises(RegimeParamsError, match="strategy/current/slots/regime.yaml"):
            load_regime_params_from_store(store=LocalStore(tmp_path))

    def test_a_file_with_no_regime_block_raises(self, tmp_path: Path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(strategy_slot_key("regime"), b"portfolio:\n  x: 1\n")
        with pytest.raises(RegimeParamsError, match="regime"):
            load_regime_params_from_store(store=store)

    @pytest.mark.parametrize("missing", ["normal_at", "stressed_at", "crisis_at"])
    def test_a_block_short_a_key_names_it(self, tmp_path: Path, missing: str) -> None:
        values = {"normal_at": -0.5, "stressed_at": 0.5, "crisis_at": 1.5}
        del values[missing]
        body = "regime:\n" + "".join(f"  {k}: {v}\n" for k, v in values.items())
        store = LocalStore(tmp_path)
        store.put_bytes(strategy_slot_key("regime"), body.encode())
        with pytest.raises(RegimeParamsError, match=missing):
            load_regime_params_from_store(store=store)


# -- 2. the key ------------------------------------------------------------------


def test_regime_key_is_the_day_under_regime() -> None:
    assert regime_key("2026-11-20") == "regime/2026-11-20.json"


@pytest.mark.parametrize("bad", ["2026-11-2", "20261120", "2026-11-20T00:00", "", "latest"])
def test_regime_key_refuses_a_non_iso_day(bad: str) -> None:
    with pytest.raises(ValueError, match="ISO"):
        regime_key(bad)


# -- 3. the history constant is large enough -------------------------------------


def test_the_history_window_reproduces_the_full_panel_score(
    long_template: tuple[Path, list[str], pd.DataFrame],
) -> None:
    _root, days, panel = long_template
    full = regime.stress_score(panel)
    window_days = [pd.Timestamp(d) for d in days[-REGIME_HISTORY_SESSIONS:]]
    windowed = regime.stress_score(panel[panel["trading_day"].isin(window_days)])
    assert len(windowed) == REGIME_HISTORY_SESSIONS
    assert math.isfinite(float(full.iloc[-1]))
    assert abs(float(windowed.iloc[-1]) - float(full.iloc[-1])) < 1e-9
    assert regime.regime_state(float(windowed.iloc[-1]), PARAMS) == regime.regime_state(
        float(full.iloc[-1]), PARAMS
    )


# -- 4. daily and backfill write the same bytes, in either order ----------------


class TestDailyAndBackfillAgree:
    def test_daily_then_backfill(
        self,
        long_template: tuple[Path, list[str], pd.DataFrame],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        template, days, _panel = long_template
        root = _copy(template, tmp_path)
        last = days[-1]
        assert _run("regime.daily", root, "--date", last) == 0
        daily_body = LocalStore(root).get_bytes(regime_key(last))
        capsys.readouterr()
        assert _run("regime.backfill", root, "--from", days[-3], "--to", last) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["unchanged"] == 1
        assert report["written"] == 2
        assert LocalStore(root).get_bytes(regime_key(last)) == daily_body

    def test_backfill_then_daily(
        self,
        long_template: tuple[Path, list[str], pd.DataFrame],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        template, days, _panel = long_template
        root = _copy(template, tmp_path)
        last = days[-1]
        assert _run("regime.backfill", root, "--from", days[-3], "--to", last) == 0
        backfilled = LocalStore(root).get_bytes(regime_key(last))
        capsys.readouterr()
        assert _run("regime.daily", root, "--date", last) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "unchanged"
        assert report["written"] == []
        assert LocalStore(root).get_bytes(regime_key(last)) == backfilled


# -- 5. a backfill over a short history -------------------------------------------


def test_backfill_over_400_sessions_matches_the_full_panel(
    short_template: tuple[Path, list[str], pd.DataFrame], tmp_path: Path
) -> None:
    template, days, panel = short_template
    root = _copy(template, tmp_path)
    assert _run("regime.backfill", root, "--from", days[0], "--to", days[-1]) == 0
    assert len(_regime_keys(root)) == 400
    full = regime.stress_score(panel)
    store = LocalStore(root)
    stated = 0
    for day, expected in zip(days, full.tolist(), strict=True):
        document = json.loads(store.get_bytes(regime_key(day)))
        assert (document["state"] is None) == (document["stress_score"] is None)
        assert (document["stress_score"] is None) == (not math.isfinite(expected))
        if document["stress_score"] is not None:
            stated += 1
            assert abs(document["stress_score"] - expected) < 1e-9
    assert stated == int(np.isfinite(np.asarray(full, dtype=float)).sum())
    assert stated > 0


# -- 6. refusals happen before any write ------------------------------------------


class TestRefusalsWriteNothing:
    def test_a_conflicting_document_refuses_the_whole_range(
        self, short_template: tuple[Path, list[str], pd.DataFrame], tmp_path: Path
    ) -> None:
        template, days, _panel = short_template
        root = _copy(template, tmp_path)
        key = regime_key(days[-3])
        LocalStore(root).put_bytes(key, b'{"schema": "crucible_regime.v1", "different": true}')
        with pytest.raises(RegimeConflictError, match=key):
            _run("regime.backfill", root, "--from", days[-5], "--to", days[-1])
        assert _regime_keys(root) == [key]

    def test_a_missing_compiled_day_names_the_day(
        self, short_template: tuple[Path, list[str], pd.DataFrame], tmp_path: Path
    ) -> None:
        template, days, _panel = short_template
        root = _copy(template, tmp_path)
        (root / features_key(DEFAULT_FEATURE_VERSION, days[-3])).unlink()
        with pytest.raises(MissingCompiledDayError, match=days[-3]):
            _run("regime.backfill", root, "--from", days[-5], "--to", days[-1])
        assert _regime_keys(root) == []


# -- 7. a daily reading needs the whole window ------------------------------------


def test_daily_over_a_short_history_files_a_failed_manifest_naming_the_count(
    short_template: tuple[Path, list[str], pd.DataFrame], tmp_path: Path
) -> None:
    template, days, _panel = short_template
    root = _copy(template, tmp_path)
    with pytest.raises(RegimeHistoryError, match="400"):
        _run("regime.daily", root, "--date", days[-1])
    manifest = LocalStore(root).get_bytes(manifest_key("regime.daily", days[-1])).decode()
    assert json.loads(manifest)["status"] == "failed"
    assert "400" in manifest
    assert _regime_keys(root) == []


# -- 9. no parameter file: the chain still serves ----------------------------------


def test_the_chain_files_a_failed_regime_manifest_and_still_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = dt.date(2026, 10, 8)
    root = tmp_path / "store"
    store = LocalStore(root)

    def _server() -> types.SimpleNamespace:
        return types.SimpleNamespace(serve_daily=lambda ctx, settings: {})

    monkeypatch.setattr(track_a, "daily_servers", lambda: dict.fromkeys("mus", _server()))
    monkeypatch.setattr(track_a, "_today", lambda: day)
    codes = run_serve_chain(
        day,
        store=str(root),
        run_mode="replay",
        servers=dict.fromkeys("mus"),
    )
    assert codes == {"regime": 1, "m": 0, "u": 0, "s": 0}
    failed = json.loads(store.get_bytes(manifest_key("regime.daily", day.isoformat())))
    assert failed["status"] == "failed"
    assert "strategy/current/slots/regime.yaml" in json.dumps(failed)
    for slot in "mus":
        assert store.exists(manifest_key("serve.daily", day.isoformat(), discriminator=slot))


# -- 10. a rehearsal writes nothing -------------------------------------------------


def test_dry_run_writes_nothing_under_regime(
    long_template: tuple[Path, list[str], pd.DataFrame], tmp_path: Path
) -> None:
    template, days, _panel = long_template
    root = _copy(template, tmp_path)
    assert _run("regime.daily", root, "--date", days[-1], "--dry-run") == 0
    assert _run("regime.backfill", root, "--from", days[-2], "--to", days[-1], "--dry-run") == 0
    assert _regime_keys(root) == []
