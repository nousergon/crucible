"""Producer/consumer contract for the trader's two measured artifacts.

`alpha-engine-config-I10652` (execution-shortfall row) and `-I10653` (shadow
books per challenger). M0 rule: every new cross-repo artifact gets a versioned
schema plus a producer/consumer contract test at birth. The PRODUCER is
`nousergon/crucible-trader` (private), whose own suite validates what it writes
through `crucible.execution.validate_*` as shipped in its pinned wheel; the
CONSUMER is `crucible.report`'s fifth row and `crucible.execution.shadow_book_coverage`.

The negative cases are the point: a validator that only ever sees a happy
document grades nothing.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import random
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from crucible.execution import (
    _BOOTSTRAP_RESAMPLES,
    _BOOTSTRAP_SEED,
    CONTROL_NON_BOOK_STATUS,
    DECISION_PRICE_BASIS,
    EXECUTION_METRIC_NAME,
    EXECUTION_N_FLOOR,
    EXECUTION_SHORTFALL_SCHEMA_VERSION,
    EXECUTION_SHORTFALL_V2_SCHEMA_VERSION,
    FILL_SOURCE_BROKER,
    FILL_SOURCE_SIMULATED_CLOSE,
    SHADOW_BOOK_METRIC_NAME,
    SHADOW_BOOKS_SCHEMA_VERSION,
    SHADOW_FILL_BASIS,
    ExecutionArtifactError,
    execution_shortfall_key,
    reduce_execution_window,
    shadow_book_coverage,
    shadow_books_key,
    validate_execution_shortfall,
    validate_shadow_books,
    weighted_shortfall_ci,
)
from crucible.keys import arm_register_key, shadow_key
from crucible.portfolio import COST_MODELS, CostModel
from crucible.report import REPORT_WINDOW_TRADING_DAYS, ROWS, build_attribution
from crucible.slots.arms import read_register, write_register
from crucible.store import LocalStore

SCHEMAS = Path(__file__).resolve().parents[1] / "crucible" / "schemas"
DAY = "2026-09-11"
WEEK = ["2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]
NOW = dt.datetime(2026, 9, 14, 21, 0, tzinfo=dt.UTC)
BAND = {"baseline_bps": 0.0, "upper_bps": 25.0, "placeholder": True}
ARM = "s:contract_fixture:0123456789ab"
CHALLENGER = "s:contract_fixture:ba9876543210"


def _order(
    oid: str,
    *,
    side: str = "buy",
    decision: float = 100.0,
    fill: float | None = 100.05,
    qty: float = 100.0,
    filled: float | None = None,
) -> dict:
    filled_qty = qty if filled is None else filled
    sign = 1.0 if side == "buy" else -1.0
    if fill is None or filled_qty == 0:
        return {
            "order_id": oid,
            "symbol": "AAA",
            "side": side,
            "quantity": qty,
            "decided_at_utc": "2026-09-11T19:55:00Z",
            "decision_price": decision,
            "submitted_at_utc": "2026-09-11T19:55:02Z",
            "filled_quantity": 0,
            "fill_price": None,
            "notional_usd": 0,
            "decision_notional_usd": 0,
            "shortfall_bps": None,
            "shortfall_usd": 0,
        }
    return {
        "order_id": oid,
        "symbol": "AAA",
        "side": side,
        "quantity": qty,
        "decided_at_utc": "2026-09-11T19:55:00Z",
        "decision_price": decision,
        "submitted_at_utc": "2026-09-11T19:55:02Z",
        "filled_quantity": filled_qty,
        "fill_price": fill,
        "notional_usd": filled_qty * fill,
        "decision_notional_usd": filled_qty * decision,
        "shortfall_bps": sign * (fill - decision) / decision * 1e4,
        "shortfall_usd": sign * (fill - decision) * filled_qty,
    }


def _metric(value: float | None, **extra: object) -> dict:
    row = {
        "name": EXECUTION_METRIC_NAME,
        "module": "crucible_trader.execution_shortfall",
        "metric_type": "ratio",
        "value": value,
        "unit": "bps" if value is not None else None,
        "n_floor": 1,
        "status": "GREEN" if value is not None else "N/A-LOW-N",
        "status_reason": "per-order shortfall against the sizing-decision price",
        "source_path": "trader/execution_shortfall/",
        "last_updated_utc": "2026-09-11T21:00:00Z",
    }
    row.update(extra)
    return row


def _shortfall_doc(day: str = DAY, orders: list[dict] | None = None, **overrides: object) -> dict:
    orders = [_order("o1"), _order("o2", side="sell", fill=99.9)] if orders is None else orders
    notional = sum(o["notional_usd"] for o in orders)
    decision_notional = sum(o["decision_notional_usd"] for o in orders)
    shortfall = sum(o["shortfall_usd"] for o in orders)
    weighted = shortfall / decision_notional * 1e4 if decision_notional > 0 else None
    doc = {
        "schema_version": EXECUTION_SHORTFALL_SCHEMA_VERSION,
        "trading_day": day,
        "calendar_date": day,
        "champion": "m:ridge_21d:0123456789ab",
        "decision_price_basis": DECISION_PRICE_BASIS,
        "shortfall_scope": "filled_quantity_vs_decision_price",
        "outcome": "computed",
        "outcome_reason": None,
        "band": dict(BAND),
        "orders": orders,
        "summary": {
            "n_orders": len(orders),
            "n_filled": sum(1 for o in orders if o["filled_quantity"]),
            "notional_usd": notional,
            "decision_notional_usd": decision_notional,
            "shortfall_usd": shortfall,
            "shortfall_bps_notional_weighted": weighted,
        },
        "metrics": [_metric(weighted)],
    }
    doc.update(overrides)
    return doc


def _no_orders_doc(day: str) -> dict:
    return _shortfall_doc(
        day,
        orders=[],
        outcome="no_orders",
        outcome_reason="the book needed no rebalance",
        summary={
            "n_orders": 0,
            "n_filled": 0,
            "notional_usd": 0.0,
            "decision_notional_usd": 0.0,
            "shortfall_usd": 0.0,
            "shortfall_bps_notional_weighted": None,
        },
        metrics=[],
    )


def _put(store: LocalStore, key: str, doc: dict) -> None:
    store.put_bytes(key, json.dumps(doc).encode("utf-8"))


class TestTheSchemasArePublishedAndVersioned:
    @pytest.mark.parametrize(
        "version", [EXECUTION_SHORTFALL_SCHEMA_VERSION, SHADOW_BOOKS_SCHEMA_VERSION]
    )
    def test_each_schema_is_valid_draft_2020_12_and_names_its_version(self, version) -> None:
        schema = json.loads((SCHEMAS / f"{version}.json").read_text())
        Draft202012Validator.check_schema(schema)
        assert schema["properties"]["schema_version"]["const"] == version

    def test_the_report_row_name_is_the_one_the_producer_emits(self) -> None:
        assert ROWS[-1].name == EXECUTION_METRIC_NAME

    def test_the_shadow_book_key_is_not_the_grading_selection_key(self) -> None:
        """I10653 gotcha: `shadow.json` is an arm's SELECTION; a book is a
        different object and must not share its key shape."""
        assert not shadow_books_key(DAY).startswith("experiments/")
        assert shadow_books_key(DAY) != shadow_key(ARM, DAY)
        assert shadow_books_key(DAY) == f"trader/shadow_books/{DAY}.json"
        assert execution_shortfall_key(DAY) == f"trader/execution_shortfall/{DAY}.json"

    def test_a_key_from_a_non_date_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not an ISO calendar date"):
            execution_shortfall_key("2026-02-31")
        with pytest.raises(ValueError, match="not an ISO calendar date"):
            shadow_books_key("today")


class TestExecutionShortfallValidator:
    def test_a_computed_document_validates(self) -> None:
        assert validate_execution_shortfall(_shortfall_doc())["outcome"] == "computed"

    def test_the_decision_price_basis_is_recorded_and_closed(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="decision_price_basis"):
            validate_execution_shortfall(_shortfall_doc(decision_price_basis="arrival"))

    def test_an_order_submitted_before_its_decision_is_refused(self) -> None:
        doc = _shortfall_doc()
        doc["orders"][0]["submitted_at_utc"] = "2026-09-11T19:54:59Z"
        with pytest.raises(ExecutionArtifactError, match="before its sizing decision"):
            validate_execution_shortfall(doc)

    def test_a_shortfall_not_rederivable_from_the_decision_price_is_refused(self) -> None:
        doc = _shortfall_doc()
        doc["orders"][0]["shortfall_bps"] = 0.0
        with pytest.raises(ExecutionArtifactError, match="re-derived"):
            validate_execution_shortfall(doc)

    def test_computed_with_zero_orders_is_refused(self) -> None:
        doc = _no_orders_doc(DAY)
        doc["outcome"] = "computed"
        doc["outcome_reason"] = None
        with pytest.raises(ExecutionArtifactError, match="zero orders"):
            validate_execution_shortfall(doc)

    def test_no_orders_carrying_orders_is_refused(self) -> None:
        doc = _shortfall_doc(outcome="no_orders", outcome_reason="x")
        with pytest.raises(ExecutionArtifactError, match="carries 2 order"):
            validate_execution_shortfall(doc)

    def test_a_not_measured_outcome_must_name_its_reason(self) -> None:
        doc = _shortfall_doc(outcome="not_computed", outcome_reason=" ", summary=None, metrics=[])
        with pytest.raises(ExecutionArtifactError, match="must name its reason"):
            validate_execution_shortfall(doc)

    def test_not_computed_with_a_summary_is_refused(self) -> None:
        doc = _shortfall_doc(outcome="not_computed", outcome_reason="broker fill feed down")
        with pytest.raises(ExecutionArtifactError, match="carries a summary"):
            validate_execution_shortfall(doc)

    def test_a_filled_order_with_no_shortfall_is_refused(self) -> None:
        doc = _shortfall_doc()
        doc["orders"][0]["shortfall_bps"] = None
        with pytest.raises(ExecutionArtifactError, match="producer failure"):
            validate_execution_shortfall(doc)

    @pytest.mark.parametrize(
        "field", ["notional_usd", "decision_notional_usd", "shortfall_usd", "n_filled"]
    )
    def test_a_summary_that_disagrees_with_its_orders_is_refused(self, field) -> None:
        doc = _shortfall_doc()
        doc["summary"][field] += 1000
        with pytest.raises(ExecutionArtifactError, match=field):
            validate_execution_shortfall(doc)

    def test_a_weighted_figure_on_zero_filled_notional_is_refused(self) -> None:
        doc = _shortfall_doc(orders=[_order("o1", fill=None)], metrics=[_metric(None)])
        doc["summary"]["shortfall_bps_notional_weighted"] = 1.0
        with pytest.raises(ExecutionArtifactError, match="zero filled notional"):
            validate_execution_shortfall(doc)

    def test_a_metric_value_on_zero_filled_notional_is_refused(self) -> None:
        doc = _shortfall_doc(orders=[_order("o1", fill=None)], metrics=[_metric(3.0)])
        with pytest.raises(ExecutionArtifactError, match="no filled notional"):
            validate_execution_shortfall(doc)

    def test_the_weighted_figure_over_identical_orders_is_each_orders_own_bps(self) -> None:
        doc = validate_execution_shortfall(_shortfall_doc(orders=[_order("a"), _order("b")]))
        assert doc["summary"]["shortfall_bps_notional_weighted"] == pytest.approx(
            doc["orders"][0]["shortfall_bps"]
        )

    def test_the_metric_must_equal_the_summary(self) -> None:
        doc = _shortfall_doc()
        doc["metrics"] = [_metric(99.0)]
        with pytest.raises(ExecutionArtifactError, match="!= summary"):
            validate_execution_shortfall(doc)

    def test_a_computed_document_without_its_metric_is_refused(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="exactly one required"):
            validate_execution_shortfall(_shortfall_doc(metrics=[]))

    def test_a_duplicated_order_is_refused(self) -> None:
        orders = [_order("o1"), _order("o1")]
        with pytest.raises(ExecutionArtifactError, match="appears twice"):
            validate_execution_shortfall(_shortfall_doc(orders=orders))

    def test_a_band_with_no_width_is_refused(self) -> None:
        doc = _shortfall_doc(band={"baseline_bps": 5.0, "upper_bps": 5.0, "placeholder": False})
        with pytest.raises(ExecutionArtifactError, match="no width"):
            validate_execution_shortfall(doc)

    def test_an_unfilled_order_carries_no_price_and_is_admitted(self) -> None:
        orders = [_order("o1"), _order("o2", fill=None)]
        doc = validate_execution_shortfall(_shortfall_doc(orders=orders))
        assert doc["summary"]["n_filled"] == 1

    def test_an_unfilled_order_with_a_price_is_refused(self) -> None:
        orders = [_order("o1"), _order("o2", fill=None)]
        orders[1]["fill_price"] = 100.0
        with pytest.raises(ExecutionArtifactError, match="unfilled order"):
            validate_execution_shortfall(_shortfall_doc(orders=orders))

    def test_an_overfilled_order_is_refused(self) -> None:
        orders = [_order("o1", qty=10.0, filled=11.0)]
        with pytest.raises(ExecutionArtifactError, match="filled 11.0 of 10.0"):
            validate_execution_shortfall(_shortfall_doc(orders=orders))

    def test_a_computed_document_with_a_reason_is_refused(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="no outcome_reason"):
            validate_execution_shortfall(_shortfall_doc(outcome_reason="why"))

    @pytest.mark.parametrize("source", ["broker", "simulated_close"])
    def test_a_declared_fill_source_validates(self, source) -> None:
        validate_execution_shortfall(_shortfall_doc(fill_source=source))

    def test_an_unknown_fill_source_is_refused(self) -> None:
        with pytest.raises(ExecutionArtifactError):
            validate_execution_shortfall(_shortfall_doc(fill_source="model"))

    def test_the_fill_source_constants_are_the_schema_enum(self) -> None:
        schema = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "crucible"
                / "schemas"
                / "execution_shortfall.v1.json"
            ).read_text(encoding="utf-8")
        )
        assert schema["properties"]["fill_source"]["enum"] == [
            FILL_SOURCE_BROKER,
            FILL_SOURCE_SIMULATED_CLOSE,
        ]
        assert "fill_source" not in schema["required"]

    def test_a_non_metric_record_is_refused(self) -> None:
        doc = _shortfall_doc()
        doc["metrics"] = [
            {**_metric(doc["summary"]["shortfall_bps_notional_weighted"]), "unit": None}
        ]
        with pytest.raises(ExecutionArtifactError, match="not a MetricRecordRow"):
            validate_execution_shortfall(doc)


def _week_store(tmp_path, docs: dict[str, dict]) -> LocalStore:
    store = LocalStore(tmp_path)
    for day, doc in docs.items():
        _put(store, execution_shortfall_key(day), doc)
    return store


def _execution_row(store: LocalStore) -> dict:
    document, sources = build_attribution(
        store, trading_day=dt.date(2026, 9, 14), now=NOW, run_id="R" * 26
    )
    row = document["rows"][-1]
    assert row["name"] == EXECUTION_METRIC_NAME
    assert len(document["rows"]) == 5, "the table is five rows whether or not the trader ran"
    row["_sources"] = sources
    return row


def _many_orders(n: int, fill: float) -> list[dict]:
    return [_order(f"o{i}", fill=fill) for i in range(n)]


class TestTheFifthRow:
    def test_a_traded_week_populates_the_row_with_baseline_band_and_absolutes(
        self, tmp_path
    ) -> None:
        docs = {
            day: _shortfall_doc(day, orders=_many_orders(5, 100.02 + 0.01 * i))
            for i, day in enumerate(WEEK)
        }
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["status"] in ("GREEN", "WATCH")
        assert row["unit"] == "bps"
        assert row["n_samples"] == 25 >= EXECUTION_N_FLOOR
        assert row["baseline"] == 0.0
        assert row["band"] == BAND
        assert row["red_line"] == 25.0
        assert row["notional_usd"] > 0 and row["shortfall_usd"] > 0
        assert row["decision_price_basis"] == DECISION_PRICE_BASIS
        assert row["window_trading_days"] == REPORT_WINDOW_TRADING_DAYS
        assert "PLACEHOLDER band" in row["status_reason"]
        assert sorted(row["_sources"]) == sorted(execution_shortfall_key(d) for d in WEEK)

    def test_a_week_with_no_orders_renders_a_named_na(self, tmp_path) -> None:
        """Closes-when 2: verified by running the reducer against such a week."""
        row = _execution_row(_week_store(tmp_path, {d: _no_orders_doc(d) for d in WEEK}))
        assert row["status"] == "N/A-LOW-N"
        assert row["value"] is None
        assert "placed no filled order" in row["status_reason"]
        assert row["sessions_no_orders"] == WEEK

    def test_orders_placed_and_not_computed_is_red_not_absent(self, tmp_path) -> None:
        docs = {d: _shortfall_doc(d, orders=_many_orders(5, 100.01)) for d in WEEK[:4]}
        docs[WEEK[4]] = _shortfall_doc(
            WEEK[4],
            outcome="not_computed",
            outcome_reason="broker fill report never arrived",
            summary=None,
            metrics=[],
        )
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["status"] == "RED"
        assert "broker fill report never arrived" in row["status_reason"]
        assert row["sessions_not_computed"] == [WEEK[4]]

    def test_shortfall_beyond_the_band_is_red(self, tmp_path) -> None:
        docs = {d: _shortfall_doc(d, orders=_many_orders(5, 100.40)) for d in WEEK}
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["value"] == pytest.approx(40.0)
        assert row["status"] == "RED"

    def test_missing_sessions_are_named_not_hidden(self, tmp_path) -> None:
        docs = {d: _shortfall_doc(d, orders=_many_orders(6, 100.01)) for d in WEEK[:4]}
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["sessions_missing"] == [WEEK[4]]
        assert WEEK[4] in row["status_reason"]

    def test_a_corrupt_artifact_raises_naming_the_key(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(execution_shortfall_key(WEEK[0]), b"{not json")
        with pytest.raises(ExecutionArtifactError, match=execution_shortfall_key(WEEK[0])):
            _execution_row(store)

    def test_an_artifact_misfiled_under_another_session_is_refused(self, tmp_path) -> None:
        store = _week_store(tmp_path, {WEEK[0]: _shortfall_doc(WEEK[1])})
        with pytest.raises(ExecutionArtifactError, match="misfiled"):
            _execution_row(store)

    def test_simulated_fills_are_named_and_never_pooled(self, tmp_path) -> None:
        """`alpha-engine-config-I12685`: a `simulated_close` session is the plan
        restated, never a measured shortfall, in any environment."""
        docs = {
            day: _shortfall_doc(day, orders=_many_orders(5, 101.0), fill_source="simulated_close")
            for day in WEEK
        }
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["value"] is None
        assert row["n_orders_filled"] == 0
        assert row["sessions_simulated"] == WEEK
        assert "simulated at the close" in row["status_reason"]

    def test_broker_fills_beside_simulated_ones_pool_only_the_broker_fills(self, tmp_path) -> None:
        docs = {day: _shortfall_doc(day, orders=_many_orders(5, 100.02)) for day in WEEK[:4]}
        docs[WEEK[4]] = _shortfall_doc(
            WEEK[4], orders=_many_orders(5, 150.0), fill_source="simulated_close"
        )
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["n_orders_filled"] == 20
        assert row["sessions_simulated"] == [WEEK[4]]
        assert row["value"] == pytest.approx(2.0)

    def test_an_explicit_broker_source_reads_as_an_absent_one(self, tmp_path) -> None:
        plain = {d: _shortfall_doc(d, orders=_many_orders(5, 100.02)) for d in WEEK}
        tagged = {d: {**doc, "fill_source": "broker"} for d, doc in plain.items()}
        a = _execution_row(_week_store(tmp_path / "a", plain))
        b = _execution_row(_week_store(tmp_path / "b", tagged))
        assert (a["value"], a["n_orders_filled"]) == (b["value"], b["n_orders_filled"])
        assert b["sessions_simulated"] == []

    def test_two_bands_in_one_window_are_refused(self, tmp_path) -> None:
        other = {"baseline_bps": 0.0, "upper_bps": 10.0, "placeholder": False}
        docs = {WEEK[0]: _shortfall_doc(WEEK[0]), WEEK[1]: _shortfall_doc(WEEK[1], band=other)}
        with pytest.raises(ExecutionArtifactError, match="two red lines"):
            _execution_row(_week_store(tmp_path, docs))


class TestWeightedCI:
    _DAYS = ["2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]

    def test_fewer_than_two_orders_has_no_interval(self) -> None:
        assert weighted_shortfall_ci([5.0], [100.0], ["2026-09-08"]) == (None, None)

    def test_many_orders_on_one_day_has_no_interval(self) -> None:
        # Old (i.i.d.-over-orders) code returned a spuriously narrow interval
        # here; a single trading day is one observation of that day's common
        # factor no matter how many orders it holds.
        bps = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        notional = [100.0] * 10
        day = ["2026-09-08"] * 10
        assert weighted_shortfall_ci(bps, notional, day) == (None, None)

    def test_identical_orders_have_no_interval(self) -> None:
        days = [self._DAYS[i % len(self._DAYS)] for i in range(10)]
        assert weighted_shortfall_ci([5.0] * 10, [100.0] * 10, days) == (None, None)

    def test_the_interval_brackets_the_weighted_mean(self) -> None:
        bps = [1.0, 2.0, 8.0, 3.0, 5.0, 4.0]
        notional = [10.0, 30.0, 5.0, 20.0, 15.0, 20.0]
        day = [
            "2026-09-08",
            "2026-09-08",
            "2026-09-08",
            "2026-09-09",
            "2026-09-09",
            "2026-09-09",
        ]
        low, high = weighted_shortfall_ci(bps, notional, day)
        mean = sum(b * n for b, n in zip(bps, notional, strict=True)) / sum(notional)
        assert low is not None and high is not None and low < mean < high

    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ValueError, match="notionals"):
            weighted_shortfall_ci([1.0, 2.0], [1.0], ["2026-09-08", "2026-09-09"])
        with pytest.raises(ValueError, match="day labels"):
            weighted_shortfall_ci([1.0, 2.0], [1.0, 1.0], ["2026-09-08"])

    def test_all_zero_notional_has_no_interval(self) -> None:
        days = ["2026-09-08", "2026-09-09", "2026-09-10"]
        assert weighted_shortfall_ci([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], days) == (None, None)

    def test_determinism(self) -> None:
        bps = [1.0, 2.0, 8.0, 3.0, 5.0, 4.0]
        notional = [10.0, 30.0, 5.0, 20.0, 15.0, 20.0]
        day = [
            "2026-09-08",
            "2026-09-08",
            "2026-09-08",
            "2026-09-09",
            "2026-09-09",
            "2026-09-09",
        ]
        assert weighted_shortfall_ci(bps, notional, day) == weighted_shortfall_ci(
            bps, notional, day
        )

    def test_one_order_per_day_matches_iid_order_resampling(self) -> None:
        # The degenerate case where clustering is a no-op: with exactly one
        # order per trading day, resampling days IS resampling orders, so the
        # block estimator and an i.i.d. order estimator built with the same
        # seed and resample count must agree (here, exactly).
        bps = [1.0, 4.0, 2.0, 9.0, 3.0, 7.0]
        notional = [10.0, 5.0, 20.0, 8.0, 15.0, 12.0]
        days = self._DAYS + ["2026-09-15"]
        assert len(days) == len(bps)

        block_low, block_high = weighted_shortfall_ci(bps, notional, days)

        n = len(bps)
        rng = random.Random(_BOOTSTRAP_SEED)
        draws: list[float] = []
        for _ in range(_BOOTSTRAP_RESAMPLES):
            idx = [rng.randrange(n) for _ in range(n)]
            w = sum(notional[i] for i in idx)
            if w <= 0:
                continue
            draws.append(sum(bps[i] * notional[i] for i in idx) / w)
        draws.sort()
        iid_low = draws[int(0.025 * len(draws))]
        iid_high = draws[int(0.975 * len(draws)) - 1]

        assert block_low == pytest.approx(iid_low, abs=1e-9)
        assert block_high == pytest.approx(iid_high, abs=1e-9)

    def test_a_per_day_common_factor_widens_the_block_interval(self) -> None:
        # Four trading days, five orders each, equal notional so weighting
        # does not confound the comparison. Each set shares the SAME
        # idiosyncratic within-day spread and the same zero-mean pattern of
        # per-day shifts, so all three sets have the same weighted point
        # estimate; they differ ONLY in the variance of the common factor
        # each day's orders share, which is the quantity clustering exists
        # to account for.
        days = ["2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11"]
        # Distinct per-day idiosyncratic patterns, all with the same mean, so
        # the days differ from each other even with NO common factor — four
        # identical days would make every block draw the same number and the
        # estimator would correctly return no interval, leaving the
        # comparison below with no baseline.
        idiosyncratic = [
            [-0.4, -0.2, 0.0, 0.2, 0.4],
            [-0.5, -0.1, 0.0, 0.1, 0.5],
            [-0.3, -0.3, 0.0, 0.3, 0.3],
            [-0.6, -0.2, 0.0, 0.2, 0.6],
        ]

        def build(day_deltas: list[float]) -> tuple[list[float], list[float], list[str]]:
            bps: list[float] = []
            notl: list[float] = []
            day_labels: list[str] = []
            for day, delta, offsets in zip(days, day_deltas, idiosyncratic, strict=True):
                for offset in offsets:
                    bps.append(offset + delta)
                    notl.append(10.0)
                    day_labels.append(day)
            return bps, notl, day_labels

        tiny_factor = build([-0.1, 0.1, -0.1, 0.1])
        small_factor = build([-1.0, 1.0, -1.0, 1.0])
        large_factor = build([-5.0, 5.0, -5.0, 5.0])

        def width(
            order_bps: list[float], order_notional: list[float], order_day: list[str]
        ) -> float:
            low, high = weighted_shortfall_ci(order_bps, order_notional, order_day)
            assert low is not None and high is not None
            return high - low

        w_tiny = width(*tiny_factor)
        w_small = width(*small_factor)
        w_large = width(*large_factor)

        assert w_tiny < w_small < w_large
        # Material, not marginal: a 50x larger common factor produces an
        # interval an order of magnitude wider. The block estimator is
        # reading the quantity that actually varies between independent
        # observations, which is the per-DAY mean.
        assert w_large > 5 * w_tiny

    def test_the_iid_estimator_misses_the_common_factor_the_block_catches(self) -> None:
        # The regression proof, stated as the comparison that actually
        # distinguishes the two estimators. A per-day common factor inflates
        # the MARGINAL spread of the shortfalls, so an i.i.d.-over-orders
        # bootstrap widens too — widening alone proves nothing. What it
        # cannot do is count observations correctly: its width scales with
        # 1/sqrt(n_orders) whether or not the orders are clustered, while the
        # block estimator's scales with 1/sqrt(n_days). With 5 orders on each
        # of 4 days the block interval must therefore be materially WIDER
        # than the i.i.d. one on the clustered set, and the gap is the
        # precision the old code was claiming and had not earned.
        days = ["2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11"]
        idiosyncratic = [-0.4, -0.2, 0.0, 0.2, 0.4]
        deltas = [-5.0, 5.0, -5.0, 5.0]
        bps: list[float] = []
        notional: list[float] = []
        day_labels: list[str] = []
        for day, delta in zip(days, deltas, strict=True):
            for offset in idiosyncratic:
                bps.append(offset + delta)
                notional.append(10.0)
                day_labels.append(day)

        block_low, block_high = weighted_shortfall_ci(bps, notional, day_labels)
        assert block_low is not None and block_high is not None

        n = len(bps)
        rng = random.Random(_BOOTSTRAP_SEED)
        draws: list[float] = []
        for _ in range(_BOOTSTRAP_RESAMPLES):
            idx = [rng.randrange(n) for _ in range(n)]
            w = sum(notional[i] for i in idx)
            if w <= 0:
                continue
            draws.append(sum(bps[i] * notional[i] for i in idx) / w)
        draws.sort()
        iid_width = draws[int(0.975 * len(draws)) - 1] - draws[int(0.025 * len(draws))]

        block_width = block_high - block_low
        assert block_width > 1.5 * iid_width, (
            f"block {block_width} vs iid {iid_width}: the i.i.d. estimator is not "
            "understating the interval, so this set does not exercise the defect"
        )


def test_the_reducer_reads_nothing_when_nothing_was_filed(tmp_path) -> None:
    reading = reduce_execution_window(LocalStore(tmp_path), WEEK)
    assert not reading.filed_any and reading.missing == tuple(WEEK)
    assert reading.weighted_bps is None


# -- shadow_books.v1 -------------------------------------------------------------

FLAT = CostModel(
    name="flat_bps_v0",
    placeholder=True,
    params={"half_spread_bps": 2.5, "commission_bps": 0.5, "slippage_bps": 10.0},
)


def _book(
    arm: str = ARM,
    *,
    days: list[str] | None = None,
    gross: float = 0.004,
    cost: float = 3.0,
    cumulative: float = 0.012,
) -> dict:
    days = [WEEK[0], WEEK[1], WEEK[2], DAY] if days is None else days
    return {
        "arm_id": arm,
        "status": "advanced",
        "failure_reason": None,
        "cost_model": FLAT.record(),
        "inception_trading_day": days[0],
        "days_advanced": days,
        "sessions": len(days),
        "portfolio_notional_usd": 1_000_000.0,
        "gross_return_ratio": gross,
        "cost_bps": cost,
        "net_return_ratio": gross - cost / 1e4,
        "cumulative_net_return_ratio": cumulative,
        "turnover_one_way_ratio": 0.1,
        "weights": {"AAA": 0.5, "CASH": 0.5},
    }


def _failed(arm: str, reason: str = "no ADV for a participation-aware model") -> dict:
    return {
        "arm_id": arm,
        "status": "failed",
        "failure_reason": reason,
        "cost_model": None,
        "inception_trading_day": None,
        "days_advanced": [],
        "sessions": 0,
        "portfolio_notional_usd": None,
        "gross_return_ratio": None,
        "cost_bps": None,
        "net_return_ratio": None,
        "cumulative_net_return_ratio": None,
        "turnover_one_way_ratio": None,
        "weights": {},
    }


def _control(arm: str, reason: str = "scored by the grade's seeded control selection") -> dict:
    """The ruled non-book entry for a control arm (alpha-engine-config-I12021)."""
    return {
        **_failed(arm),
        "status": CONTROL_NON_BOOK_STATUS,
        "failure_reason": None,
        "non_book_reason": reason,
    }


def _register_controls(store: LocalStore, *names: str, created: str = WEEK[0]) -> list[str]:
    """File ``names`` as CONTROL arms in the S register; return their ids."""
    register = read_register(store, "s")
    ids = []
    for name in names:
        register, record = register.register(
            "s", name, {"kind": name}, created, control=True, filed_on=created
        )
        ids.append(record.arm_id)
    write_register(store, "s", register)
    return ids


def _shadow_metric(book: dict) -> dict:
    return {
        "name": SHADOW_BOOK_METRIC_NAME,
        "module": "crucible_trader.shadow_books",
        "metric_type": "ratio",
        "value": book["cumulative_net_return_ratio"],
        "unit": "ratio",
        "n_floor": 1,
        "status": "GREEN",
        "status_reason": "cumulative paper P&L, fills at close, net of the grade's cost model",
        "source_path": "trader/shadow_books/",
        "last_updated_utc": "2026-09-11T21:00:00Z",
        "arm_id": book["arm_id"],
    }


def _shadow_doc(books: list[dict] | None = None, active: list[str] | None = None) -> dict:
    books = [_book(ARM), _book(CHALLENGER)] if books is None else books
    return {
        "schema_version": SHADOW_BOOKS_SCHEMA_VERSION,
        "trading_day": DAY,
        "calendar_date": DAY,
        "fill_basis": SHADOW_FILL_BASIS,
        "slot": "s",
        "active_arms": [b["arm_id"] for b in books] if active is None else active,
        "books": books,
        "metrics": [_shadow_metric(b) for b in books if b["status"] == "advanced"],
    }


class TestShadowBooksValidator:
    def test_a_conforming_document_validates(self) -> None:
        assert len(validate_shadow_books(_shadow_doc())["books"]) == 2

    def test_an_active_arm_with_no_book_is_refused_not_dropped(self) -> None:
        doc = _shadow_doc(books=[_book(ARM)], active=[ARM, CHALLENGER])
        with pytest.raises(ExecutionArtifactError, match="carry no book"):
            validate_shadow_books(doc)

    def test_a_book_for_an_inactive_arm_is_refused(self) -> None:
        doc = _shadow_doc(active=[ARM])
        with pytest.raises(ExecutionArtifactError, match="not active"):
            validate_shadow_books(doc)

    def test_a_cost_model_outside_the_grade_registry_is_refused(self) -> None:
        book = _book()
        book["cost_model"] = {**book["cost_model"], "name": "trader_private_flat"}
        with pytest.raises(ExecutionArtifactError, match="COST_MODELS"):
            validate_shadow_books(_shadow_doc(books=[book]))

    def test_a_cost_model_recorded_under_the_wrong_kind_is_refused(self) -> None:
        book = _book()
        book["cost_model"] = {**book["cost_model"], "kind": "sqrt_impact"}
        with pytest.raises(ExecutionArtifactError, match="kind"):
            validate_shadow_books(_shadow_doc(books=[book]))

    def test_a_cost_model_with_other_params_is_refused(self) -> None:
        book = _book()
        book["cost_model"] = {**book["cost_model"], "params": {"half_spread_bps": 1.0}}
        with pytest.raises(ExecutionArtifactError, match="requires exactly"):
            validate_shadow_books(_shadow_doc(books=[book]))

    def test_every_registered_model_is_admissible(self) -> None:
        assert set(COST_MODELS) >= {"flat_bps_v0", FLAT.name}

    def test_net_that_is_not_gross_minus_cost_is_refused(self) -> None:
        book = _book()
        book["net_return_ratio"] = book["gross_return_ratio"]
        with pytest.raises(ExecutionArtifactError, match="gross"):
            validate_shadow_books(_shadow_doc(books=[book]))

    def test_a_session_count_the_days_do_not_support_is_refused(self) -> None:
        book = _book()
        book["sessions"] = 9
        with pytest.raises(ExecutionArtifactError, match="len\\(days_advanced\\)"):
            validate_shadow_books(_shadow_doc(books=[book]))

    def test_days_that_do_not_end_at_this_session_are_refused(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="from its inception"):
            validate_shadow_books(_shadow_doc(books=[_book(days=[WEEK[0], WEEK[1]])]))

    def test_unordered_days_are_refused(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="strictly increasing"):
            validate_shadow_books(_shadow_doc(books=[_book(days=[WEEK[1], WEEK[0], DAY])]))

    def test_an_advanced_book_needs_exactly_one_matching_metric(self) -> None:
        doc = _shadow_doc()
        doc["metrics"] = doc["metrics"][:1]
        with pytest.raises(ExecutionArtifactError, match="exactly one required"):
            validate_shadow_books(doc)
        doc = _shadow_doc()
        doc["metrics"][0]["value"] = 0.5
        with pytest.raises(ExecutionArtifactError, match="cumulative_net_return_ratio"):
            validate_shadow_books(doc)

    def test_a_failed_book_names_its_reason_and_carries_no_figure(self) -> None:
        doc = _shadow_doc(books=[_book(ARM), _failed(CHALLENGER)])
        assert validate_shadow_books(doc)
        bad = copy.deepcopy(doc)
        bad["books"][1]["failure_reason"] = ""
        with pytest.raises(ExecutionArtifactError, match="names no failure_reason"):
            validate_shadow_books(bad)
        bad = copy.deepcopy(doc)
        bad["books"][1]["gross_return_ratio"] = 0.01
        with pytest.raises(ExecutionArtifactError, match="carries a return figure"):
            validate_shadow_books(bad)

    def test_an_advanced_book_missing_a_figure_or_carrying_a_reason_is_refused(self) -> None:
        book = _book()
        book["failure_reason"] = "x"
        with pytest.raises(ExecutionArtifactError, match="carries a failure_reason"):
            validate_shadow_books(_shadow_doc(books=[book]))
        book = _book()
        book["cost_model"] = None
        with pytest.raises(ExecutionArtifactError, match="is missing"):
            validate_shadow_books(_shadow_doc(books=[book]))

    def test_duplicates_are_refused(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="lists an arm twice"):
            validate_shadow_books(_shadow_doc(books=[_book()], active=[ARM, ARM]))
        with pytest.raises(ExecutionArtifactError, match="two books"):
            validate_shadow_books(_shadow_doc(books=[_book(), _book()], active=[ARM]))

    def test_fill_basis_is_close(self) -> None:
        doc = _shadow_doc()
        doc["fill_basis"] = "vwap"
        with pytest.raises(ExecutionArtifactError, match="fill_basis"):
            validate_shadow_books(doc)


class TestShadowBookCoverage:
    def test_absent_is_unmet(self, tmp_path) -> None:
        reading = shadow_book_coverage(LocalStore(tmp_path), DAY)
        assert not reading.met and "absent" in reading.detail

    def test_every_active_arm_advanced_is_met(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _put(store, shadow_books_key(DAY), _shadow_doc())
        reading = shadow_book_coverage(store, DAY, days_served=[WEEK[0], WEEK[1], WEEK[2], DAY])
        assert reading.met, reading.detail
        assert reading.sources == (shadow_books_key(DAY), arm_register_key("s"))

    def test_a_failed_book_is_unmet_and_named(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _put(store, shadow_books_key(DAY), _shadow_doc(books=[_book(ARM), _failed(CHALLENGER)]))
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met and CHALLENGER in reading.detail

    def test_a_book_behind_the_traders_own_day_count_is_unmet(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _put(store, shadow_books_key(DAY), _shadow_doc(books=[_book(days=[WEEK[0], DAY])]))
        reading = shadow_book_coverage(store, DAY, days_served=[WEEK[0], WEEK[1], DAY])
        assert not reading.met and WEEK[1] in reading.detail

    def test_an_empty_register_is_unmet(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _put(store, shadow_books_key(DAY), _shadow_doc(books=[], active=[]))
        assert not shadow_book_coverage(store, DAY).met

    def test_a_corrupt_document_raises(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(shadow_books_key(DAY), b"\xff")
        with pytest.raises(ExecutionArtifactError, match="not readable JSON"):
            shadow_book_coverage(store, DAY)


class TestControlArmsAreARuledNonBook:
    """alpha-engine-config-I12021: Brian's ruling (2026-10-05) — a control is listed
    with `control_scored_by_grade` and a reason, never dropped, never failed for
    lacking a recipe; coverage requires an advanced book of CHALLENGERS only."""

    def _store(self, tmp_path, books_for) -> tuple[LocalStore, list[str]]:
        store = LocalStore(tmp_path)
        controls = _register_controls(store, "control_null_s", "control_planted_s")
        _put(store, shadow_books_key(DAY), _shadow_doc(books_for(controls)))
        return store, controls

    def test_the_10_01_shape_with_every_challenger_advanced_is_met(self, tmp_path) -> None:
        store, controls = self._store(
            tmp_path, lambda c: [_control(c[0]), _control(c[1]), _book(ARM), _book(CHALLENGER)]
        )
        reading = shadow_book_coverage(store, DAY, days_served=[WEEK[0], WEEK[1], WEEK[2], DAY])
        assert reading.met, reading.detail
        assert "2 active challenger(s)" in reading.detail
        assert f"2 control(s) listed as {CONTROL_NON_BOOK_STATUS!r}" in reading.detail

    def test_a_control_missing_from_the_document_is_unmet(self, tmp_path) -> None:
        store, controls = self._store(tmp_path, lambda c: [_control(c[0]), _book(ARM)])
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met
        assert controls[1] in reading.detail and "never dropped" in reading.detail

    def test_a_control_registered_after_the_session_is_not_required(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _register_controls(store, "control_null_s", created="2026-09-14")
        _put(store, shadow_books_key(DAY), _shadow_doc([_book(ARM)]))
        assert shadow_book_coverage(store, DAY).met

    def test_a_control_listed_without_any_book_is_refused(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        controls = _register_controls(store, "control_null_s")
        _put(store, shadow_books_key(DAY), _shadow_doc([_book(ARM)], active=[controls[0], ARM]))
        with pytest.raises(ExecutionArtifactError, match="carry no book"):
            shadow_book_coverage(store, DAY)

    @pytest.mark.parametrize("status", ["failed", "advanced"])
    def test_a_control_with_any_other_status_is_unmet(self, tmp_path, status) -> None:
        def books(c: list[str]) -> list[dict]:
            other = (
                _failed(c[0], "no filed recipe registers it") if status == "failed" else _book(c[0])
            )
            return [other, _control(c[1]), _book(ARM)]

        store, controls = self._store(tmp_path, books)
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met
        assert controls[0] in reading.detail and f"control recorded as {status!r}" in reading.detail

    def test_a_failed_challenger_beside_ruled_controls_is_unmet(self, tmp_path) -> None:
        store, _ = self._store(
            tmp_path,
            lambda c: [_control(c[0]), _control(c[1]), _book(ARM), _failed(CHALLENGER)],
        )
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met and CHALLENGER in reading.detail

    def test_a_challenger_dressed_as_a_control_is_unmet(self, tmp_path) -> None:
        """The register, not the document, decides who is a control."""
        store, _ = self._store(
            tmp_path, lambda c: [_control(c[0]), _control(c[1]), _book(ARM), _control(CHALLENGER)]
        )
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met
        assert CHALLENGER in reading.detail and "does not mark it a control" in reading.detail

    def test_controls_alone_measure_nothing(self, tmp_path) -> None:
        store, _ = self._store(tmp_path, lambda c: [_control(c[0]), _control(c[1])])
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met and "no active challenger" in reading.detail

    def test_an_unreadable_register_is_unmet_naming_it(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _put(store, shadow_books_key(DAY), _shadow_doc())
        store.put_bytes(arm_register_key("s"), b"not json\n")
        reading = shadow_book_coverage(store, DAY)
        assert not reading.met and arm_register_key("s") in reading.detail

    def test_the_non_book_entry_needs_its_reason(self) -> None:
        entry = _control("s:control_null_s:0123456789ab", reason=" ")
        with pytest.raises(ExecutionArtifactError, match="no non_book_reason"):
            validate_shadow_books(_shadow_doc([entry, _book(ARM)]))

    def test_the_non_book_entry_carries_no_failure_reason(self) -> None:
        entry = {**_control("s:control_null_s:0123456789ab"), "failure_reason": "x"}
        with pytest.raises(ExecutionArtifactError, match="also carries a failure_reason"):
            validate_shadow_books(_shadow_doc([entry, _book(ARM)]))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("gross_return_ratio", 0.01),
            ("cost_model", FLAT.record()),
            ("inception_trading_day", DAY),
            ("weights", {"AAA": 1.0}),
        ],
    )
    def test_the_non_book_entry_holds_nothing(self, field, value) -> None:
        entry = {**_control("s:control_null_s:0123456789ab"), field: value}
        with pytest.raises(ExecutionArtifactError, match="non-book holds nothing"):
            validate_shadow_books(_shadow_doc([entry, _book(ARM)]))

    def test_the_non_book_entry_with_advanced_days_is_refused(self) -> None:
        entry = {**_control("s:control_null_s:0123456789ab"), "days_advanced": [DAY], "sessions": 1}
        with pytest.raises(ExecutionArtifactError, match="non-book holds nothing"):
            validate_shadow_books(_shadow_doc([entry, _book(ARM)]))

    def test_the_non_book_entry_carries_no_metric(self) -> None:
        entry = _control("s:control_null_s:0123456789ab")
        doc = _shadow_doc([entry, _book(ARM)])
        doc["metrics"].append(_shadow_metric({**entry, "cumulative_net_return_ratio": 0.0}))
        with pytest.raises(ExecutionArtifactError, match="non-book earned nothing"):
            validate_shadow_books(doc)

    @pytest.mark.parametrize("builder", [_book, _failed])
    def test_only_a_control_entry_may_carry_a_non_book_reason(self, builder) -> None:
        entry = {**builder(ARM), "non_book_reason": "x"}
        with pytest.raises(ExecutionArtifactError, match="carries a non_book_reason"):
            validate_shadow_books(_shadow_doc([entry]))

    def test_the_schema_admits_the_ruled_status_and_nothing_else(self) -> None:
        entry = {**_control("s:control_null_s:0123456789ab"), "status": "control_skipped"}
        with pytest.raises(ExecutionArtifactError):
            validate_shadow_books(_shadow_doc([entry, _book(ARM)]))


# -- execution_shortfall.v2 ------------------------------------------------------

V2 = EXECUTION_SHORTFALL_V2_SCHEMA_VERSION


def _opt(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return None if len(present) != len(values) else float(sum(present))


def _v2_order(
    oid: str,
    *,
    side: str = "buy",
    intended: float = 100.0,
    decision: float = 100.0,
    arrival: float | None = 100.1,
    fills: list[tuple[float, float, float | None]] | None = None,
    mark: float | None = 101.0,
    status: str | None = None,
    reason: str | None = None,
) -> dict:
    """An order whose figures are computed here, independently of the validator."""
    sign = 1.0 if side == "buy" else -1.0
    fills = [] if fills is None else fills
    filled = sum(q for q, _, _ in fills)
    if status is None:
        status = "no_fill" if filled == 0 else ("filled" if filled >= intended else "partial")
        reason = "nothing executed" if status == "no_fill" else None
    if filled == 0:
        delay = execution = fee = 0.0
    else:
        delay = None if arrival is None else sign * (arrival - decision) * filled
        execution = (
            None if arrival is None else sign * sum(q * (p - arrival) for q, p, _ in fills)
        )
        fee = _opt([f for _, _, f in fills])
    remainder = intended - filled
    opportunity = (
        0.0 if remainder <= 0 else (None if mark is None else sign * (mark - decision) * remainder)
    )
    gross = _opt([delay, execution, opportunity])
    net = None if gross is None or fee is None else gross + fee
    return {
        "order_id": oid,
        "symbol": "AAA",
        "side": side,
        "intended_quantity": intended,
        "decided_at_utc": "2026-09-11T19:55:00Z",
        "decision_price": decision,
        "submitted_at_utc": "2026-09-11T19:55:02Z",
        "status": status,
        "status_reason": reason,
        "arrival": {
            "price": arrival,
            "observed_at_utc": None if arrival is None else "2026-09-11T19:55:02Z",
        },
        "executions": [
            {
                "execution_id": f"{oid}-x{i}",
                "executed_at_utc": "2026-09-11T19:56:00Z",
                "quantity": q,
                "price": p,
                "fee_usd": f,
            }
            for i, (q, p, f) in enumerate(fills)
        ],
        "terminal_mark_price": mark,
        "filled_quantity": filled,
        "components_usd": {
            "delay": delay,
            "execution": execution,
            "fee": fee,
            "unfilled_opportunity": opportunity,
        },
        "gross_shortfall_usd": gross,
        "net_shortfall_usd": net,
    }


def _v2_doc(day: str = DAY, orders: list[dict] | None = None, **overrides: object) -> dict:
    if orders is None:
        orders = [_v2_order("o1", fills=[(60, 100.2, 0.5), (40, 100.3, 0.4)])]
    intended = sum(o["intended_quantity"] * o["decision_price"] for o in orders)
    filled_decision = sum(o["filled_quantity"] * o["decision_price"] for o in orders)
    filled_notional = sum(e["quantity"] * e["price"] for o in orders for e in o["executions"])
    signed = sum(
        (1.0 if o["side"] == "buy" else -1.0)
        * (
            sum(e["quantity"] * e["price"] for e in o["executions"])
            - o["filled_quantity"] * o["decision_price"]
        )
        for o in orders
    )
    gross = _opt([o["gross_shortfall_usd"] for o in orders])
    net = _opt([o["net_shortfall_usd"] for o in orders])
    weighted = signed / filled_decision * 1e4 if filled_decision > 0 else None
    n_complete = sum(1 for o in orders if o["net_shortfall_usd"] is not None)
    doc = {
        "schema_version": V2,
        "trading_day": day,
        "calendar_date": day,
        "champion": "m:ridge_21d:0123456789ab",
        "decision_price_basis": DECISION_PRICE_BASIS,
        "shortfall_scope": "intended_decision_notional_components",
        "evaluation": {
            "terminal_horizon_trading_days": 0,
            "terminal_mark_at_utc": "2026-09-11T20:00:00Z",
        },
        "outcome": "computed",
        "outcome_reason": None,
        "band": dict(BAND),
        "orders": orders,
        "summary": {
            "n_orders": len(orders),
            "n_filled": sum(1 for o in orders if o["filled_quantity"] > 0),
            "n_complete": n_complete,
            "complete": n_complete == len(orders),
            "intended_decision_notional_usd": intended,
            "filled_decision_notional_usd": filled_decision,
            "filled_notional_usd": filled_notional,
            "filled_shortfall_usd": signed,
            "filled_shortfall_bps_notional_weighted": weighted,
            "components_usd": {
                name: _opt([o["components_usd"][name] for o in orders])
                for name in ("delay", "execution", "fee", "unfilled_opportunity")
            },
            "gross_shortfall_usd": gross,
            "net_shortfall_usd": net,
            "gross_shortfall_bps": None if gross is None else gross / intended * 1e4,
            "net_shortfall_bps": None if net is None else net / intended * 1e4,
        },
        "metrics": [_metric(weighted)],
    }
    doc.update(overrides)
    return doc


class TestTheV2Contract:
    def test_the_schema_is_published_and_v1_stays_readable_with_its_scope_explicit(self) -> None:
        schema = json.loads((SCHEMAS / "execution_shortfall.v2.json").read_text())
        Draft202012Validator.check_schema(schema)
        assert schema["properties"]["schema_version"]["const"] == V2
        v1 = json.loads((SCHEMAS / "execution_shortfall.v1.json").read_text())
        assert "LIMITED SCOPE" in v1["description"]
        assert v1["properties"]["shortfall_scope"]["const"] == "filled_quantity_vs_decision_price"
        assert validate_execution_shortfall(_shortfall_doc())["schema_version"] == (
            EXECUTION_SHORTFALL_SCHEMA_VERSION
        )

    def test_an_unknown_version_is_refused_not_guessed(self) -> None:
        with pytest.raises(ExecutionArtifactError, match="unreadable execution_shortfall"):
            validate_execution_shortfall({**_v2_doc(), "schema_version": "execution_shortfall.v3"})

    def test_the_components_of_a_full_fill_are_signed_and_summed(self) -> None:
        doc = validate_execution_shortfall(_v2_doc())
        parts = doc["summary"]["components_usd"]
        assert parts["delay"] == pytest.approx(10.0)
        assert parts["execution"] == pytest.approx(14.0)
        assert parts["fee"] == pytest.approx(0.9)
        assert parts["unfilled_opportunity"] == 0.0
        assert doc["summary"]["gross_shortfall_usd"] == pytest.approx(24.0)
        assert doc["summary"]["net_shortfall_usd"] == pytest.approx(24.9)
        assert doc["summary"]["net_shortfall_bps"] == pytest.approx(24.9)
        assert doc["summary"]["complete"] is True

    def test_a_partial_fill_charges_the_unfilled_opportunity(self) -> None:
        order = _v2_order("p", fills=[(60, 100.2, 0.5)])
        doc = validate_execution_shortfall(_v2_doc(orders=[order]))
        assert order["status"] == "partial"
        assert order["components_usd"]["unfilled_opportunity"] == pytest.approx(40.0)
        assert doc["summary"]["net_shortfall_usd"] == pytest.approx(6 + 6 + 0.5 + 40)

    def test_a_sell_side_gain_is_a_negative_cost(self) -> None:
        order = _v2_order("s", side="sell", fills=[(100, 100.5, 1.0)], arrival=100.2, mark=99.0)
        validate_execution_shortfall(_v2_doc(orders=[order]))
        assert order["components_usd"]["delay"] == pytest.approx(-20.0)
        assert order["components_usd"]["execution"] == pytest.approx(-30.0)

    @pytest.mark.parametrize("status", ["rejected", "cancelled", "no_fill"])
    def test_an_order_with_no_fills_costs_only_its_unfilled_opportunity(self, status) -> None:
        order = _v2_order("n", fills=[], status=status, reason="venue said so", arrival=None)
        doc = validate_execution_shortfall(_v2_doc(orders=[order]))
        assert order["components_usd"] == {
            "delay": 0.0,
            "execution": 0.0,
            "fee": 0.0,
            "unfilled_opportunity": pytest.approx(100.0),
        }
        assert doc["summary"]["n_filled"] == 0
        assert doc["summary"]["filled_shortfall_bps_notional_weighted"] is None

    def test_a_cancelled_remainder_after_a_fill_is_admitted(self) -> None:
        order = _v2_order("c", fills=[(30, 100.1, 0.1)], status="cancelled", reason="user")
        validate_execution_shortfall(_v2_doc(orders=[order]))

    @pytest.mark.parametrize(
        ("kwargs", "unavailable"),
        [
            ({"arrival": None}, ("delay", "execution")),
            ({"fills": [(100, 100.2, None)]}, ("fee",)),
            ({"mark": None, "fills": [(60, 100.2, 0.5)]}, ("unfilled_opportunity",)),
        ],
    )
    def test_missing_inputs_stay_unavailable_not_zero(self, kwargs, unavailable) -> None:
        base = {"fills": [(100, 100.2, 0.5)]}
        order = _v2_order("m", **{**base, **kwargs})
        doc = validate_execution_shortfall(_v2_doc(orders=[order]))
        for name in unavailable:
            assert order["components_usd"][name] is None
            assert doc["summary"]["components_usd"][name] is None
        assert doc["summary"]["net_shortfall_usd"] is None
        assert doc["summary"]["net_shortfall_bps"] is None
        assert doc["summary"]["complete"] is False
        zeroed = copy.deepcopy(doc)
        zeroed["orders"][0]["components_usd"][unavailable[0]] = 0.0
        with pytest.raises(ExecutionArtifactError, match="never zero"):
            validate_execution_shortfall(zeroed)

    def test_a_missing_fee_keeps_gross_but_not_net(self) -> None:
        order = _v2_order("f", fills=[(100, 100.2, None)])
        doc = validate_execution_shortfall(_v2_doc(orders=[order]))
        assert doc["summary"]["gross_shortfall_usd"] == pytest.approx(20.0)
        assert doc["summary"]["net_shortfall_usd"] is None

    def test_a_zeroed_summary_total_is_refused(self) -> None:
        doc = _v2_doc(orders=[_v2_order("m", arrival=None, fills=[(100, 100.2, 0.5)])])
        doc["summary"]["gross_shortfall_usd"] = 0.0
        with pytest.raises(ExecutionArtifactError, match="never zero"):
            validate_execution_shortfall(doc)

    def test_inconsistent_identities_are_refused(self) -> None:
        dup_order = _v2_doc(orders=[_v2_order("a", fills=[(100, 100, 0)]), _v2_order("a")])
        with pytest.raises(ExecutionArtifactError, match="order_id 'a' appears twice"):
            validate_execution_shortfall(dup_order)
        dup_exec = _v2_doc(
            orders=[_v2_order("a", fills=[(100, 100, 0)]), _v2_order("b", fills=[(100, 100, 0)])]
        )
        dup_exec["orders"][1]["executions"][0]["execution_id"] = "a-x0"
        with pytest.raises(ExecutionArtifactError, match="execution_id 'a-x0' appears twice"):
            validate_execution_shortfall(dup_exec)

    def test_inconsistent_quantities_are_refused(self) -> None:
        doc = _v2_doc()
        doc["orders"][0]["filled_quantity"] = 90
        with pytest.raises(ExecutionArtifactError, match="filled_quantity"):
            validate_execution_shortfall(doc)
        over = _v2_doc(orders=[_v2_order("o", fills=[(120, 100, 0)])])
        with pytest.raises(ExecutionArtifactError, match="intended"):
            validate_execution_shortfall(over)

    @pytest.mark.parametrize(
        ("status", "fills"),
        [("filled", [(50, 100, 0)]), ("partial", [(100, 100, 0)]), ("rejected", [(10, 100, 0)])],
    )
    def test_status_must_agree_with_the_executions(self, status, fills) -> None:
        reason = None if status == "filled" else "r"
        order = _v2_order("o", fills=fills, status=status, reason=reason)
        with pytest.raises(ExecutionArtifactError, match=status):
            validate_execution_shortfall(_v2_doc(orders=[order]))

    def test_a_reasonless_reject_is_refused(self) -> None:
        order = _v2_order("o", fills=[], status="rejected", reason=None)
        with pytest.raises(ExecutionArtifactError, match="status_reason"):
            validate_execution_shortfall(_v2_doc(orders=[order]))

    def test_inconsistent_component_and_summary_totals_are_refused(self) -> None:
        doc = _v2_doc()
        doc["orders"][0]["components_usd"]["delay"] = 11.0
        with pytest.raises(ExecutionArtifactError, match="component delay"):
            validate_execution_shortfall(doc)
        doc = _v2_doc()
        doc["summary"]["net_shortfall_usd"] += 1.0
        with pytest.raises(ExecutionArtifactError, match="summary.net_shortfall_usd"):
            validate_execution_shortfall(doc)
        doc = _v2_doc()
        doc["metrics"] = [_metric(1234.0)]
        with pytest.raises(ExecutionArtifactError, match="value"):
            validate_execution_shortfall(doc)

    def test_a_mark_needs_an_evaluation_instant(self) -> None:
        doc = _v2_doc()
        doc["evaluation"]["terminal_mark_at_utc"] = None
        with pytest.raises(ExecutionArtifactError, match="terminal_mark_at_utc"):
            validate_execution_shortfall(doc)


def _v2_week(orders_for: dict[str, list[dict]]) -> dict[str, dict]:
    return {day: _v2_doc(day, orders=orders) for day, orders in orders_for.items()}


def _full(i: int, day_index: int, **kwargs: object) -> dict:
    return _v2_order(
        f"d{day_index}o{i}", fills=[(100, 100.02 + 0.01 * (i + day_index), 0.01)], **kwargs
    )


class TestTheV2Reducer:
    def test_a_complete_window_reports_gross_net_and_components(self, tmp_path) -> None:
        docs = _v2_week({d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK)})
        store = _week_store(tmp_path, docs)
        reading = reduce_execution_window(store, WEEK)
        cost = reading.cost
        assert cost is not None and cost.complete
        assert cost.n_orders == cost.n_complete == 25
        assert cost.gross_usd is not None and cost.net_usd is not None
        assert cost.net_usd == pytest.approx(cost.gross_usd + cost.components_usd["fee"])
        assert cost.intended_decision_notional_usd == pytest.approx(25 * 10_000)
        assert cost.net_bps == pytest.approx(cost.net_usd / 250_000 * 1e4)
        assert reading.n_filled == 25
        row = _execution_row(store)
        assert row["cost"]["complete"] is True
        assert row["cost"]["net_shortfall_bps"] == pytest.approx(cost.net_bps)
        assert row["cost"]["net_ci_clustering"] == "trading_day"
        assert set(row["cost"]["components_bps"]) == {
            "delay",
            "execution",
            "fee",
            "unfilled_opportunity",
        }

    def test_incomplete_inputs_cannot_produce_a_green_complete_cost(self, tmp_path) -> None:
        complete = _week_store(
            tmp_path / "c",
            _v2_week({d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK)}),
        )
        assert "cannot grade GREEN" not in _execution_row(complete)["status_reason"]
        gapped = {d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK)}
        gapped[WEEK[0]][0] = _full(0, 0, arrival=None)
        store = _week_store(tmp_path / "g", _v2_week(gapped))
        row = _execution_row(store)
        assert row["status"] in ("N/A-MISSING-INPUT", "RED")
        assert "cannot grade GREEN" in row["status_reason"]
        assert row["cost"]["complete"] is False
        assert row["cost"]["net_shortfall_usd"] is None
        assert row["cost"]["components_usd"]["delay"] is None
        assert row["cost"]["n_orders_complete"] == 24
        assert any("delay unavailable" in r for r in row["cost"]["incomplete_reasons"])

    def test_a_window_with_a_missing_session_is_not_complete(self, tmp_path) -> None:
        docs = _v2_week({d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK[:4])})
        reading = reduce_execution_window(_week_store(tmp_path, docs), WEEK)
        assert reading.cost is not None and not reading.cost.complete

    def test_a_not_computed_v2_session_is_not_complete(self, tmp_path) -> None:
        docs = _v2_week({d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK)})
        docs[WEEK[2]] = _v2_doc(
            WEEK[2],
            outcome="not_computed",
            outcome_reason="fills feed down",
            summary=None,
            metrics=[],
        )
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["status"] == "RED"
        assert row["cost"]["complete"] is False

    def test_mixed_versions_pool_the_headline_but_never_claim_a_complete_cost(
        self, tmp_path
    ) -> None:
        docs = {d: _shortfall_doc(d, orders=_many_orders(5, 100.02)) for d in WEEK[:2]}
        docs |= _v2_week({d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK[2:])})
        store = _week_store(tmp_path, docs)
        reading = reduce_execution_window(store, WEEK)
        assert reading.v1_sessions == tuple(WEEK[:2])
        assert reading.v2_sessions == tuple(WEEK[2:])
        assert reading.n_filled == 25
        assert reading.cost is not None and not reading.cost.complete
        assert reading.cost.n_orders == 15, "v1 orders carry no cost and are not in it"
        row = _execution_row(store)
        assert row["status"] in ("N/A-MISSING-INPUT", "RED")
        assert any("v1" in r for r in row["cost"]["incomplete_reasons"])
        assert row["sessions_v1"] == WEEK[:2]

    def test_a_v1_only_window_has_no_cost_block_and_is_unchanged(self, tmp_path) -> None:
        docs = {d: _shortfall_doc(d, orders=_many_orders(5, 100.02)) for d in WEEK}
        row = _execution_row(_week_store(tmp_path, docs))
        assert row["cost"] is None
        assert "cannot grade GREEN" not in row["status_reason"]

    def test_all_unfilled_sessions_have_a_cost_but_no_filled_figure(self, tmp_path) -> None:
        orders = [
            _v2_order("r", fills=[], status="rejected", reason="halted", arrival=None),
            _v2_order("c", fills=[], status="cancelled", reason="user", arrival=None),
        ]
        store = _week_store(tmp_path, {DAY: _v2_doc(orders=orders)})
        reading = reduce_execution_window(store, [DAY])
        assert reading.weighted_bps is None
        assert reading.cost is not None and reading.cost.complete
        assert reading.cost.net_usd == pytest.approx(200.0)
        assert reading.cost.components_usd["unfilled_opportunity"] == pytest.approx(200.0)

    def test_the_cost_interval_clusters_by_trading_day(self, tmp_path) -> None:
        docs = _v2_week({d: [_full(i, k) for i in range(5)] for k, d in enumerate(WEEK)})
        store = _week_store(tmp_path, docs)
        cost = reduce_execution_window(store, WEEK).cost
        assert cost is not None
        assert set(cost.order_day) == set(WEEK) and len(cost.order_day) == 25
        row = _execution_row(store)
        low, high = weighted_shortfall_ci(cost.order_net_bps, cost.order_weight, cost.order_day)
        assert (row["cost"]["net_ci_low_bps"], row["cost"]["net_ci_high_bps"]) == (low, high)
        # One day is one observation of that day's common factor: no interval.
        one = _week_store(tmp_path / "one", {DAY: _v2_doc(orders=[_full(i, 0) for i in range(8)])})
        single = reduce_execution_window(one, [DAY]).cost
        assert single is not None
        assert weighted_shortfall_ci(
            single.order_net_bps, single.order_weight, single.order_day
        ) == (None, None)
