"""`data.daily` refuses to rewrite a feature day the serving fit read (aec#16381).

`serve.daily` rebuilds the week's fit from the inputs it recorded, so a feature
day rewritten after the fit broke serving on 2026-11-30. Each test compiles the
synthetic market's day, files a fit manifest that recorded the day's feature
hash, and compiles again.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.data import FramePriceSource, run_daily
from crucible.data.daily import FIT_JOB, FittedDayRewriteError, fits_that_read
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.keys import manifest_key
from crucible.runner import run_job
from crucible.store import sha256_hex


def _compile(store, frames, day, *, rewrite: bool = False):
    return run_job(
        "data.daily",
        lambda c: run_daily(
            c,
            point_in_time=UnavailablePointInTimeSource(reason="synthetic market"),
            source=FramePriceSource(frames),
            expected_symbols=sorted(frames),
            rewrite_fitted_day=rewrite,
        ),
        store=store,
        trading_day=day,
    )


def _feature_output(ctx) -> dict:
    return next(
        o for o in ctx.outputs if o["key"].startswith("features/") and o["key"].endswith(".parquet")
    )


def _file_fit(store, week: dt.date, feature_key: str, sha: str, discriminator: str = "m") -> str:
    key = manifest_key(FIT_JOB, week.isoformat(), discriminator=discriminator)
    body = {
        "status": "ok",
        "inputs": [{"key": feature_key, "sha256": sha, "schema_version": "features.v1"}],
    }
    store.put_bytes(key, json.dumps(body).encode())
    return key


def _nudged(frames, day):
    """The same market with one close on ``day`` moved, so the feature day changes."""
    out = dict(frames)
    name = sorted(n for n in frames if not n.startswith("^"))[0]
    frame = out[name].copy()
    frame.loc[frame.index == day, "close_raw"] = frame.loc[frame.index == day, "close_raw"] * 1.05
    out[name] = frame
    return out


@pytest.fixture
def market(frames, benchmark_frames):
    return {**frames, **benchmark_frames}


class TestTheGuard:
    def test_a_day_no_fit_read_compiles_and_reruns_freely(self, store, market, cycle_date) -> None:
        _compile(store, market, cycle_date)
        _compile(store, _nudged(market, cycle_date), cycle_date)

    def test_rewriting_a_day_the_serving_fit_read_is_refused_and_writes_nothing(
        self, store, market, cycle_date
    ) -> None:
        first = _feature_output(_compile(store, market, cycle_date))
        fit = _file_fit(store, cycle_date, first["key"], first["sha256"])
        with pytest.raises(FittedDayRewriteError, match="serve.daily rebuilds") as raised:
            _compile(store, _nudged(market, cycle_date), cycle_date)
        assert fit in str(raised.value)
        assert sha256_hex(store.get_bytes(first["key"])) == first["sha256"]

    def test_the_same_bytes_again_is_not_a_rewrite(self, store, market, cycle_date) -> None:
        first = _feature_output(_compile(store, market, cycle_date))
        _file_fit(store, cycle_date, first["key"], first["sha256"])
        again = _feature_output(_compile(store, market, cycle_date))
        assert again["sha256"] == first["sha256"]

    def test_the_flag_rewrites_on_purpose_and_says_which_fit_to_redo(
        self, store, market, cycle_date
    ) -> None:
        first = _feature_output(_compile(store, market, cycle_date))
        fit = _file_fit(store, cycle_date, first["key"], first["sha256"])
        ctx = _compile(store, _nudged(market, cycle_date), cycle_date, rewrite=True)
        metric = next(m for m in ctx.metrics if m["name"] == "data.daily.fitted_day_rewritten")
        assert metric["status"] == "WATCH" and fit in metric["status_reason"]
        assert sha256_hex(store.get_bytes(first["key"])) != first["sha256"]
        # The filed run is ok and keeps the metric and the output: a status outside the manifest's
        # vocabulary would have filed a failed run with neither.
        filed = json.loads(store.get_bytes(manifest_key("data.daily", cycle_date.isoformat())))
        assert filed["status"] == "ok"
        assert any(m["name"] == "data.daily.fitted_day_rewritten" for m in filed["metrics"])
        assert any(o["key"] == first["key"] for o in filed["outputs"])


class TestWhichFitsCount:
    KEY = "features/vX/2026-11-27.parquet"
    DAY = dt.date(2026, 11, 27)

    def test_only_the_newest_week_on_or_after_the_day(self, store) -> None:
        _file_fit(store, dt.date(2026, 11, 27), self.KEY, "old")
        newest = _file_fit(store, dt.date(2026, 12, 4), self.KEY, "new")
        _file_fit(store, dt.date(2026, 11, 20), self.KEY, "before")
        assert fits_that_read(store, self.KEY, self.DAY) == [(newest, "new")]

    def test_a_newer_week_that_did_not_read_the_day_does_not_hide_the_fit_that_did(
        self, store
    ) -> None:
        """The weekly fits U and R before M: until M's new week is filed, the last M fit serves."""
        serving = _file_fit(store, dt.date(2026, 11, 27), self.KEY, "m-read")
        _file_fit(store, dt.date(2026, 12, 4), "features/vX/2026-12-04.parquet", "u", "u")
        _file_fit(store, dt.date(2026, 12, 4), "features/vX/2026-12-04.parquet", "r", "r")
        assert fits_that_read(store, self.KEY, self.DAY) == [(serving, "m-read")]

    def test_a_superseded_fit_serves_nothing(self, store) -> None:
        _file_fit(store, self.DAY, self.KEY, "gone", discriminator="m.superseded-01ABC")
        assert fits_that_read(store, self.KEY, self.DAY) == []

    def test_a_fit_that_did_not_read_the_day_does_not_count(self, store) -> None:
        _file_fit(store, self.DAY, "features/vX/2026-11-26.parquet", "other")
        assert fits_that_read(store, self.KEY, self.DAY) == []

    def test_no_fit_week_after_the_day_reads_nothing(self, store) -> None:
        _file_fit(store, dt.date(2026, 11, 20), self.KEY, "before")
        assert fits_that_read(store, self.KEY, self.DAY) == []
