"""The manifest's LLM spend and the fleet cost sink's rows must sum to the same number.

A mismatch is a `FAIL` metric on the manifest, not an exception. A sink object that cannot be
read does raise, because that is a pipeline defect.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.llm import (
    RECONCILIATION_TOLERANCE_USD,
    CostSinkReconciliationError,
    reconcile_run_cost,
)

BUCKET = "test-cost-sink-bucket"
PREFIX = "ops/llm/cost/crucible-v2"
RUN_ID = "01J8Z9K3M4N5P6Q7R8S9T0V1W2"
CALENDAR_DATE = dt.date(2026, 8, 29)


def _manifest(*, llm_calls_usd: list[float], calendar_date: dt.date = CALENDAR_DATE) -> dict:
    return {
        "run_id": RUN_ID,
        "calendar_date": calendar_date.isoformat(),
        "llm_calls": [
            {"callsite_id": "test.probe", "usd": usd, "model_served": "m"} for usd in llm_calls_usd
        ],
    }


def _put_sink_object(
    fake_s3, *, date: dt.date, run_id: str, callsite_id: str, rows: list[dict]
) -> None:
    key = f"{PREFIX}/{date.isoformat()}/{run_id}/{callsite_id}.0.jsonl"
    body = "\n".join(json.dumps(r) for r in rows).encode("utf-8")
    fake_s3.put_object(Bucket=BUCKET, Key=key, Body=body)


class TestAgreement:
    def test_the_two_ledgers_agreeing_reads_ok(self, fake_s3) -> None:
        manifest = _manifest(llm_calls_usd=[0.4, 0.35])
        _put_sink_object(
            fake_s3,
            date=CALENDAR_DATE,
            run_id=RUN_ID,
            callsite_id="test.probe",
            rows=[{"cost_usd": 0.4}, {"cost_usd": 0.35}],
        )

        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)

        assert metric["status"] == "OK"
        assert metric["name"] == "llm_cost_reconciliation_usd"
        assert metric["value"] == pytest.approx(0.75)
        assert metric["sink_usd"] == pytest.approx(0.75)
        assert metric["discrepancy_usd"] == pytest.approx(0.0)
        assert metric["run_id"] == RUN_ID
        assert metric["sink_objects_read"] == 1

    def test_a_discrepancy_within_the_rounding_tolerance_still_reads_ok(self, fake_s3) -> None:
        manifest = _manifest(llm_calls_usd=[1.000004])
        _put_sink_object(
            fake_s3,
            date=CALENDAR_DATE,
            run_id=RUN_ID,
            callsite_id="test.probe",
            rows=[{"cost_usd": 1.0}],
        )

        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)
        assert metric["status"] == "OK"

    def test_a_run_that_spent_and_sank_nothing_reads_ok(self, fake_s3) -> None:
        """The metric is emitted even when a run made no LLM calls."""
        manifest = _manifest(llm_calls_usd=[])

        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)
        assert metric["status"] == "OK"
        assert metric["value"] == 0.0
        assert metric["sink_usd"] == 0.0
        assert metric["sink_objects_read"] == 0


class TestMismatch:
    def test_the_sink_missing_a_call_the_manifest_recorded_fails_by_name(self, fake_s3) -> None:
        """Spend that reached one ledger and not the other."""
        manifest = _manifest(llm_calls_usd=[0.75])
        # The manifest recorded a call the sink never received.

        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)

        assert metric["status"] == "FAIL"
        assert "MISMATCH" in metric["status_reason"]
        assert RUN_ID in metric["status_reason"]
        assert metric["value"] == pytest.approx(0.75)
        assert metric["sink_usd"] == 0.0
        assert metric["discrepancy_usd"] == pytest.approx(0.75)

    def test_the_sink_holding_a_call_the_manifest_never_recorded_also_fails(self, fake_s3) -> None:
        """A sink row with no manifest counterpart is a mismatch too."""
        manifest = _manifest(llm_calls_usd=[0.10])
        _put_sink_object(
            fake_s3,
            date=CALENDAR_DATE,
            run_id=RUN_ID,
            callsite_id="test.probe",
            rows=[{"cost_usd": 0.10}, {"cost_usd": 5.00}],
        )

        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)

        assert metric["status"] == "FAIL"
        assert metric["sink_usd"] == pytest.approx(5.10)
        assert metric["discrepancy_usd"] == pytest.approx(-5.00)

    def test_this_reconciliation_has_been_seen_failing(self, fake_s3) -> None:
        """A mismatch reads FAIL."""
        manifest = _manifest(llm_calls_usd=[2.00])
        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)
        assert metric["status"] == "FAIL", "the mismatch this assertion exists to catch"


class TestUnreadableSinkRow:
    def test_a_row_with_no_numeric_cost_usd_raises_rather_than_summing_as_zero(
        self, fake_s3
    ) -> None:
        """A call with unreported usage has `cost_usd: None`; counted as zero, it would hide the
        gap.
        """
        manifest = _manifest(llm_calls_usd=[0.5])
        _put_sink_object(
            fake_s3,
            date=CALENDAR_DATE,
            run_id=RUN_ID,
            callsite_id="test.probe",
            rows=[{"cost_usd": None, "cost_source": "usage_unreported"}],
        )

        with pytest.raises(CostSinkReconciliationError, match="no numeric"):
            reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)

    def test_a_row_that_is_not_an_object_raises_named_rather_than_attributeerror(
        self, fake_s3
    ) -> None:
        """Valid JSON that is not an object raises the same named error as any other bad row."""
        key = f"{PREFIX}/{CALENDAR_DATE.isoformat()}/{RUN_ID}/test.probe.0.jsonl"
        fake_s3.put_object(Bucket=BUCKET, Key=key, Body=b"[1, 2, 3]\n")
        manifest = _manifest(llm_calls_usd=[0.0])

        with pytest.raises(CostSinkReconciliationError, match="does not conform"):
            reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)

    def test_a_malformed_jsonl_line_raises_naming_the_key_and_line(self, fake_s3) -> None:
        key = f"{PREFIX}/{CALENDAR_DATE.isoformat()}/{RUN_ID}/test.probe.0.jsonl"
        fake_s3.put_object(Bucket=BUCKET, Key=key, Body=b"{not json}\n")
        manifest = _manifest(llm_calls_usd=[0.0])

        with pytest.raises(CostSinkReconciliationError, match=key):
            reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)


class TestDateWindow:
    def test_a_call_that_landed_the_day_after_calendar_date_is_still_found(self, fake_s3) -> None:
        """The sink files rows by their own UTC time, so a run across midnight lands on the next
        day.
        """
        manifest = _manifest(llm_calls_usd=[0.20], calendar_date=CALENDAR_DATE)
        _put_sink_object(
            fake_s3,
            date=CALENDAR_DATE + dt.timedelta(days=1),
            run_id=RUN_ID,
            callsite_id="test.probe",
            rows=[{"cost_usd": 0.20}],
        )

        metric = reconcile_run_cost(manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3)
        assert metric["status"] == "OK"
        assert metric["sink_objects_read"] == 1

    def test_an_explicit_dates_argument_overrides_the_default_window(self, fake_s3) -> None:
        manifest = _manifest(llm_calls_usd=[0.20], calendar_date=CALENDAR_DATE)
        far_date = CALENDAR_DATE + dt.timedelta(days=5)
        _put_sink_object(
            fake_s3,
            date=far_date,
            run_id=RUN_ID,
            callsite_id="test.probe",
            rows=[{"cost_usd": 0.20}],
        )

        # Default window (calendar_date, calendar_date + 1) misses it.
        default_metric = reconcile_run_cost(
            manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3
        )
        assert default_metric["status"] == "FAIL"

        explicit_metric = reconcile_run_cost(
            manifest, bucket=BUCKET, prefix=PREFIX, s3_client=fake_s3, dates=[far_date]
        )
        assert explicit_metric["status"] == "OK"


class TestDeclaration:
    def test_the_tolerance_is_a_positive_number_of_dollars(self) -> None:
        assert RECONCILIATION_TOLERANCE_USD > 0
