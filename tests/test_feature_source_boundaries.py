"""Declared source boundaries: the first session on which each source could have data.

Columns are always dead before their source begins. Without the boundary, that permanent band is
the worst session and hides a real defect. `TestTheDefectIsNotHiddenBehindTheBoundary` builds a
layer with both bands and asserts the reading names the defect.
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd
import pytest

from crucible.data.point_in_time import FUNDAMENTAL_FIELD_COLUMNS, INSTITUTIONAL_COLUMNS
from crucible.features.boundaries import (
    DECLARED_SOURCE_BOUNDARIES,
    boundary_for_column,
    explain_dead_columns,
)
from crucible.features.compute import PILLAR_COMPONENTS
from crucible.features.depth import (
    FEATURES_PREFIX,
    check_feature_layer_completeness,
)
from crucible.features.registry import feature_names
from crucible.store import LocalStore

LIVE_VERSION = "vtestboundaries"

#: The sixteen fundamental and three institutional columns seen dead together in a real layer.
_FUNDAMENTAL_DEAD = (
    "roe_ratio",
    "debt_to_equity_div2_ratio",
    "gross_margin_ratio",
    "current_ratio_div3_ratio",
    "pe_div30_ratio",
    "pb_div5_ratio",
    "fcf_yield_ratio",
    "revenue_growth_3y_ratio",
    "eps_growth_3y_ratio",
    "capex_growth_5y_ratio",
    "payout_ratio",
    "sustainable_growth_rate_ratio",
    "quality_pillar_pct",
    "value_pillar_pct",
    "growth_pillar_pct",
    "stewardship_pillar_pct",
)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path)


def _session_frame(day: str, null_columns: tuple[str, ...]) -> pd.DataFrame:
    tickers = tuple(f"T{i:03d}" for i in range(20))
    data: dict[str, list[object]] = {
        "trading_day": [day] * len(tickers),
        "ticker": list(tickers),
    }
    for i, col in enumerate(feature_names()):
        data[col] = [None] * len(tickers) if col in null_columns else [float(i + 1)] * len(tickers)
    return pd.DataFrame(data)


def _put(store: LocalStore, day: str, null_columns: tuple[str, ...] = ()) -> None:
    buf = io.BytesIO()
    _session_frame(day, null_columns).to_parquet(buf)
    store.put_bytes(f"{FEATURES_PREFIX}{LIVE_VERSION}/{day}.parquet", buf.getvalue())


class TestTheDeclarationItself:
    def test_every_vendor_fundamental_field_is_bound_by_the_fundamental_boundary(self) -> None:
        """An undeclared field would read as a defect on every earlier session; this names it
        first.
        """
        for column in FUNDAMENTAL_FIELD_COLUMNS.values():
            boundary = boundary_for_column(column)
            assert boundary is not None, column
            assert boundary.first_measurable_session == dt.date(2022, 1, 4)

    def test_every_institutional_column_is_bound_by_the_13f_deadline(self) -> None:
        for column in INSTITUTIONAL_COLUMNS.values():
            boundary = boundary_for_column(column)
            assert boundary is not None, column
            assert boundary.first_measurable_session == dt.date(2022, 11, 15)

    def test_a_pillar_inherits_the_latest_boundary_among_its_components(self) -> None:
        """`stewardship_pillar_pct` reads `payout_ratio` (2022-01-04) and
        `institutional_accumulation_raw` (2022-11-15), so it is measurable only from the later
        date.
        """
        boundary = boundary_for_column("stewardship_pillar_pct")
        assert boundary is not None
        assert boundary.first_measurable_session == dt.date(2022, 11, 15)

    def test_a_price_only_pillar_carries_no_boundary_at_all(self) -> None:
        """Prices exist wherever the layer does, so a dead session is always a defect."""
        price_only = (
            "momentum_pillar_pct",
            "defensiveness_pillar_pct",
            "momentum_12_1_pillar_pct",
        )
        for pillar in price_only:
            assert pillar in PILLAR_COMPONENTS
            assert boundary_for_column(pillar) is None

    def test_no_boundary_is_open_ended(self) -> None:
        """A boundary without a real date and a reason would be a suppression list."""
        assert DECLARED_SOURCE_BOUNDARIES
        for boundary in DECLARED_SOURCE_BOUNDARIES:
            assert isinstance(boundary.first_measurable_session, dt.date)
            assert len(boundary.reason) > 80
            assert "measured" in boundary.evidence


class TestExplainDeadColumns:
    def test_a_column_dead_before_its_boundary_is_explained(self) -> None:
        unexplained, explained, applied = explain_dead_columns("2022-01-03", ("roe_ratio",))
        assert unexplained == ()
        assert explained == ("roe_ratio",)
        assert [b.group for b in applied] == ["fundamental"]

    def test_the_same_column_dead_ON_its_boundary_is_a_defect(self) -> None:
        """The boundary is the first measurable session, so it excuses nothing on that day."""
        unexplained, explained, _ = explain_dead_columns("2022-01-04", ("roe_ratio",))
        assert unexplained == ("roe_ratio",)
        assert explained == ()

    def test_a_column_dead_long_after_its_boundary_is_a_defect(self) -> None:
        """A boundary excuses nothing after its date."""
        unexplained, explained, _ = explain_dead_columns("2025-09-15", _FUNDAMENTAL_DEAD)
        assert unexplained == tuple(sorted(_FUNDAMENTAL_DEAD))
        assert explained == ()

    def test_a_column_with_no_boundary_is_never_explained(self) -> None:
        unexplained, _, _ = explain_dead_columns("2022-01-03", ("momentum_pillar_pct",))
        assert unexplained == ("momentum_pillar_pct",)

    def test_an_unparseable_session_raises_rather_than_reading_as_explained(self) -> None:
        with pytest.raises(ValueError):
            explain_dead_columns("not-a-date", ("roe_ratio",))


class TestTheDefectIsNotHiddenBehindTheBoundary:
    """A real defect band and an expected one in the same layer, end to end."""

    def test_the_reading_names_the_defect_band_not_the_boundary_band(self, store) -> None:
        # The expected band, before both boundaries: every source-derived column is dead.
        _put(store, "2022-01-03", _FUNDAMENTAL_DEAD + ("institutional_accumulation_raw",))
        # The defect band: the same fundamentals dead, 3.5 years later.
        _put(store, "2025-09-15", _FUNDAMENTAL_DEAD)
        _put(store, "2026-09-16")

        reading = check_feature_layer_completeness(store, live_version=LIVE_VERSION)

        assert reading.state == "RED"
        assert reading.session == "2025-09-15"
        assert reading.dead_sessions == ("2025-09-15",)
        assert reading.boundary_sessions == ("2022-01-03",)
        assert "2025-09-15" in reading.detail
        assert "boundaries, not defects" in reading.detail

    def test_a_layer_whose_only_dead_band_is_declared_reads_green_and_says_so(self, store) -> None:
        """The detail names the band, so missing data is not shown as plain health."""
        _put(store, "2022-01-03", _FUNDAMENTAL_DEAD + ("institutional_accumulation_raw",))
        _put(store, "2022-06-01", ("institutional_accumulation_raw", "stewardship_pillar_pct"))
        _put(store, "2026-09-16")

        reading = check_feature_layer_completeness(store, live_version=LIVE_VERSION)

        assert reading.state == "GREEN"
        assert reading.dead_sessions == ()
        assert reading.boundary_sessions == ("2022-01-03", "2022-06-01")
        assert "boundaries, not defects" in reading.detail
        assert "2022-01-03" in reading.detail

    def test_mutation_without_the_boundary_the_reading_names_the_unfixable_band(
        self, store
    ) -> None:
        """With no boundaries, the same layer reports 2022-01-03, which nobody can fix, and the 2025
        defect is only one date in a list.
        """
        _put(store, "2022-01-03", _FUNDAMENTAL_DEAD + ("institutional_accumulation_raw",))
        _put(store, "2025-09-15", _FUNDAMENTAL_DEAD)
        _put(store, "2026-09-16")

        import crucible.features.depth as depth_module

        original = depth_module.explain_dead_columns
        try:
            depth_module.explain_dead_columns = lambda session, dead: (
                tuple(sorted(dead)),
                (),
                (),
            )
            mutated = check_feature_layer_completeness(store, live_version=LIVE_VERSION)
        finally:
            depth_module.explain_dead_columns = original

        assert mutated.state == "RED"
        assert mutated.session == "2022-01-03"
        assert mutated.boundary_sessions == ()
