"""A failed `serve.daily` pages when it fails, not at the next sweep (`alpha-engine-config-I16157`).

The 21:00 ET `alerts.sweep` paged a 22:15 ET serve failure about 23 hours
later, after the next session had traded without that slot's feed. The serve
now files the sweep's own failure page on its own failure, and the sweep's
later observation advances the same bus row instead of sending again.
"""

from __future__ import annotations

import argparse
import datetime as dt

import pytest

from crucible import track_a
from crucible.alerts import emit, evaluate_failure, group_pages, page_failed_run
from crucible.store import LocalStore
from tests.test_alerts_grouping import FRIDAY, SATURDAY_NIGHT, _write_manifest

REASON = "MissingArtifactError: arm 'm:x' newest fit is past its refit_cadence_trading_days"


def test_a_failed_serve_pages_once_and_the_sweep_does_not_page_it_again(
    tmp_path, transport
) -> None:
    store = LocalStore(tmp_path)
    _write_manifest(store, "serve.daily", status="failed", reason=REASON, discriminator="m")

    keys = page_failed_run(
        store, job="serve.daily", trading_day=FRIDAY, discriminator="m", transport=transport
    )

    assert len(keys) == 1
    assert len(transport.calls) == 1
    assert REASON in transport.calls[0].message
    # The 21:00 ET sweep observes the same incident: one row, no second send.
    swept = emit(
        store,
        group_pages(evaluate_failure(store, now=SATURDAY_NIGHT)),
        sweep_run_id=None,
        transport=transport,
        now=SATURDAY_NIGHT,
    )
    assert swept == keys
    assert len(transport.calls) == 1


def test_an_ok_or_absent_manifest_pages_for_nothing(tmp_path, transport) -> None:
    store = LocalStore(tmp_path)
    assert page_failed_run(store, job="serve.daily", trading_day=FRIDAY, discriminator="m") == []
    _write_manifest(store, "serve.daily", status="ok", discriminator="m")
    assert (
        page_failed_run(
            store, job="serve.daily", trading_day=FRIDAY, discriminator="m", transport=transport
        )
        == []
    )
    assert transport.calls == []


class _FailingSlot:
    @staticmethod
    def serve_daily(ctx, *, settings):
        raise RuntimeError(REASON)


def _args(tmp_path, **extra) -> argparse.Namespace:
    return argparse.Namespace(
        slot="m",
        trading_day=FRIDAY,
        date=FRIDAY.isoformat(),
        skip_if_ok=False,
        run_mode="replay",
        dry_run=extra.get("dry_run", False),
        store=str(tmp_path),
    )


def test_the_serve_job_pages_its_own_failure_and_still_fails(tmp_path, monkeypatch) -> None:
    store = LocalStore(tmp_path)
    paged: list[tuple[dt.date, str]] = []
    monkeypatch.setattr(
        track_a,
        "page_failed_run",
        lambda s, *, job, trading_day, discriminator: paged.append((trading_day, discriminator)),
    )
    with pytest.raises(RuntimeError, match="refit_cadence"):
        track_a._serve_daily_body(_args(tmp_path), None, store, FRIDAY, {"m": _FailingSlot})
    assert paged == [(FRIDAY, "m")]


def test_a_page_that_cannot_be_sent_leaves_the_runs_own_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    """The bounded swallow: the run's error is what propagates, and the line says the
    sweep still pages it."""
    store = LocalStore(tmp_path)

    def unreachable(*_a, **_k):
        raise RuntimeError("no topic in this environment")

    monkeypatch.setattr(track_a, "page_failed_run", unreachable)
    with pytest.raises(RuntimeError, match="refit_cadence"):
        track_a._serve_daily_body(_args(tmp_path), None, store, FRIDAY, {"m": _FailingSlot})
    assert "alerts.sweep still pages it" in capsys.readouterr().err


def test_a_dry_run_pages_nothing(tmp_path, monkeypatch) -> None:
    store = LocalStore(tmp_path)
    paged: list[str] = []
    monkeypatch.setattr(track_a, "page_failed_run", lambda *a, **k: paged.append("x"))
    with pytest.raises(RuntimeError):
        track_a._serve_daily_body(
            _args(tmp_path, dry_run=True), None, store, FRIDAY, {"m": _FailingSlot}
        )
    assert paged == []
