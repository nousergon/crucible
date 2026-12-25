"""Contract test for the current run manifest schema, read through `crucible.manifest.load_schema`
so a version bump needs no edit here. A run either writes a complete `ok` manifest or it failed;
most tests check that the schema refuses anything in between.
"""

from __future__ import annotations

import copy
import json
import pathlib

import pytest
from jsonschema import Draft202012Validator, ValidationError

from crucible.manifest import (
    RUN_MANIFEST_SCHEMA_VERSION,
    ManifestValidationError,
    load_schema,
    validate,
)
from crucible.models import RETIRED_JOB_VALUES, RunManifestV2

SCHEMA_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "crucible" / "schemas" / "run_manifest.v2.json"
)

# Run states that must not be representable: a run is `ok` or `failed`, nothing else.
FORBIDDEN_STATUSES = ("partial", "skipped", "unknown", "degraded", "success", "OK", "")

# §4.12: a horizon expressed in a calendar unit fails schema validation.
CALENDAR_UNIT_HORIZONS = ("1 month", "3mo", "1y", "30d_calendar", "quarter")


def _valid_manifest() -> dict:
    """The minimum a job must write. Optional fields are left out so the required ones are proven
    required.
    """
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": "01JG0000000000000000000000",
        "job": "experiment.run",
        # Required with no default, so it belongs in the minimum fixture.
        "run_mode": "live",
        "trading_day": "2026-08-28",
        "calendar_date": "2026-08-29",
        "status": "ok",
        "reason": "",
        "started": "2026-08-29T13:00:00Z",
        "finished": "2026-08-29T13:04:11Z",
        # Not all zeros: the schema refuses that as a placeholder.
        "code_sha": "2" * 40,
        "release_sha": "1" * 40,
        "seed": 20260828,
        "inputs": [
            {
                "key": "features/v3/2026-08-28.parquet",
                "sha256": "a" * 64,
                "schema_version": "v3",
            }
        ],
        "outputs": [
            {
                "key": "signals/2026-08-28/signals.json",
                "sha256": "b" * 64,
                "schema_version": "v1",
            }
        ],
        "rows_in": 903,
        "rows_out": 40,
        "rows_rejected": [{"reason": "no_price_history", "count": 3}],
        "cost_usd": 0.41,
        "llm_calls": [
            {
                "callsite_id": "research.rank.v1",
                "model_requested": "tier:high",
                "model_served": "glm-4.6",
                "route_degraded": False,
                "fallback_used": False,
                "served_deployment": "high-1",
                "tokens_in": 12000,
                "tokens_out": 900,
                "cache_read": 11000,
                "cache_write": 0,
                "usd": 0.41,
                "arm_id": None,
            }
        ],
        "resource": {
            "instance_type": "c7i.xlarge",
            "spot": True,
            "escalated_to_on_demand": False,
            "interruptions": 0,
            "mem_peak_mb": 2100,
            "disk_free_mb": 41000,
        },
        "metrics": [
            {
                "name": "signal_ic_21d",
                "module": "research",
                "metric_type": "ic",
                "value": 0.031,
                "unit": "ratio",
                "n_floor": 60,
                "status": "OK",
                "status_reason": "Rank IC over 903 paired names, 21 trading-day horizon.",
                "source_path": "s3://crucible/signals/2026-08-28/signals.json",
                "last_updated_utc": "2026-08-29T13:04:11Z",
                "horizon_trading_days": 21,
            }
        ],
        "attempts": [{"n": 1, "reason": "initial"}],
    }


@pytest.fixture(scope="module")
def validator() -> Draft202012Validator:
    schema = load_schema()
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_new_manifest_is_not_a_live_stub() -> None:
    """`crucible.manifest.new_manifest` was an uncalled `NotImplementedError` stub that claimed
    outstanding work; it must not come back.
    """
    import crucible.manifest as manifest_module

    assert not hasattr(manifest_module, "new_manifest"), (
        "new_manifest must be removed, not merely left unimplemented — its only "
        "caller was never written, and a stub with none is dead code"
    )


def test_a_complete_manifest_validates(validator: Draft202012Validator) -> None:
    validator.validate(_valid_manifest())


def test_schema_is_closed(validator: Draft202012Validator) -> None:
    """Every object sets `additionalProperties: false`; an open schema would silently accept a field
    such as `skip_reason: "no new data"`.
    """
    doc = _valid_manifest()
    doc["skip_reason"] = "no new data"
    with pytest.raises(ValidationError):
        validator.validate(doc)


@pytest.mark.parametrize("bad_status", FORBIDDEN_STATUSES)
def test_only_ok_and_failed_are_representable(
    validator: Draft202012Validator, bad_status: str
) -> None:
    doc = _valid_manifest()
    doc["status"] = bad_status
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_failed_requires_a_non_empty_reason() -> None:
    """Failures with an empty reason cannot be told apart. This checks the model's rule;
    `TestThePublishedSchemaAloneEnforcesStatusAndReason` checks the published file.
    """
    doc = _valid_manifest()
    doc["status"] = "failed"
    doc["reason"] = ""
    with pytest.raises(ManifestValidationError):
        validate(doc)

    doc["reason"] = "SpotInterruption: instance reclaimed at 13:02Z"
    validate(doc)


def test_ok_requires_an_empty_reason() -> None:
    """An `ok` run with a reason would be a degraded success in disguise."""
    doc = _valid_manifest()
    doc["status"] = "ok"
    doc["reason"] = "ran fine, mostly"
    with pytest.raises(ManifestValidationError):
        validate(doc)


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "run_id",
        "job",
        "trading_day",
        "calendar_date",
        "status",
        "reason",
        "started",
        "finished",
        "code_sha",
        "inputs",
        "outputs",
        "cost_usd",
        "llm_calls",
        "resource",
        "metrics",
        "attempts",
    ],
)
def test_every_required_field_is_required(validator: Draft202012Validator, field: str) -> None:
    doc = _valid_manifest()
    del doc[field]
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_trading_day_and_calendar_date_are_separate_typed_fields(
    validator: Draft202012Validator,
) -> None:
    """The key is the trading day and `calendar_date` is provenance, so a Saturday run keyed to
    Friday can be represented.
    """
    doc = _valid_manifest()
    assert doc["trading_day"] != doc["calendar_date"]
    validator.validate(doc)

    doc["trading_day"] = "2026/08/28"
    with pytest.raises(ValidationError):
        validator.validate(doc)


@pytest.mark.parametrize("horizon", CALENDAR_UNIT_HORIZONS)
def test_a_calendar_unit_horizon_fails_validation(
    validator: Draft202012Validator, horizon: str
) -> None:
    """A horizon is an integer count of trading days, so a string such as a month must fail."""
    doc = _valid_manifest()
    doc["metrics"][0]["horizon_trading_days"] = horizon
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_llm_call_records_the_model_actually_served(validator: Draft202012Validator) -> None:
    """Requested and served are both recorded, so a silent model switch is visible."""
    doc = _valid_manifest()
    del doc["llm_calls"][0]["model_served"]
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_llm_call_records_whether_the_route_was_degraded(
    validator: Draft202012Validator,
) -> None:
    """Required and boolean: if absent, "the primary served" and "nobody recorded it" would look
    alike.
    """
    doc = _valid_manifest()
    del doc["llm_calls"][0]["route_degraded"]
    with pytest.raises(ValidationError):
        validator.validate(doc)

    doc = _valid_manifest()
    doc["llm_calls"][0]["route_degraded"] = "false"
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_the_call_time_fallback_fact_is_required_and_boolean(
    validator: Draft202012Validator,
) -> None:
    """`route_degraded` is known when the route is resolved, but the proxy can fall back later, so
    the call-time fact is recorded separately and is required too.
    """
    doc = _valid_manifest()
    del doc["llm_calls"][0]["fallback_used"]
    with pytest.raises(ValidationError):
        validator.validate(doc)

    doc = _valid_manifest()
    doc["llm_calls"][0]["fallback_used"] = "false"
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_served_deployment_is_required_and_admits_null_but_not_a_number(
    validator: Draft202012Validator,
) -> None:
    """`null` means the router reported no deployment, which is an answer; a missing key means the
    producer does not record the field.
    """
    doc = _valid_manifest()
    del doc["llm_calls"][0]["served_deployment"]
    with pytest.raises(ValidationError):
        validator.validate(doc)

    doc = _valid_manifest()
    doc["llm_calls"][0]["served_deployment"] = None
    validator.validate(doc)

    doc = _valid_manifest()
    doc["llm_calls"][0]["served_deployment"] = 7
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_rejected_rows_carry_a_reason(validator: Draft202012Validator) -> None:
    """A bare count of rejected rows cannot be acted on."""
    doc = _valid_manifest()
    doc["rows_rejected"] = [{"count": 3}]
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_resource_class_records_spot_escalation(validator: Draft202012Validator) -> None:
    """A fallback from spot to on-demand must be countable, so the boolean is required."""
    doc = _valid_manifest()
    del doc["resource"]["escalated_to_on_demand"]
    with pytest.raises(ValidationError):
        validator.validate(doc)


def test_attempts_records_the_declared_transient_retry(
    validator: Draft202012Validator,
) -> None:
    """Both attempts are recorded, so a retry cannot look like a clean first run."""
    doc = _valid_manifest()
    doc["attempts"] = [
        {"n": 1, "reason": "spot_interruption"},
        {"n": 2, "reason": "initial"},
    ]
    validator.validate(doc)

    doc["attempts"] = []
    with pytest.raises(ValidationError):
        validator.validate(doc)


@pytest.mark.parametrize(
    "bad_metric_status",
    ["DEGRADED_BY_OPERATOR_CONSENT", "DEGRADED", "PARTIAL", "SKIPPED", "UNKNOWN", "ok", ""],
)
def test_a_metric_cannot_spell_a_third_state_either(
    validator: Draft202012Validator, bad_metric_status: str
) -> None:
    """A metric inside an `ok` manifest is read by people too, so its status is a closed enum like
    the run's own.
    """
    doc = _valid_manifest()
    doc["metrics"][0]["status"] = bad_metric_status
    with pytest.raises(ValidationError):
        validator.validate(doc)


@pytest.mark.parametrize(
    "ok_metric_status",
    [
        "OK",
        "FAIL",
        "BREACH",
        "unservable",
        "bootstrap",
        "unmeasurable",
        "measured",
        "decided",
        "held",
    ],
)
def test_every_currently_used_metric_status_still_validates(
    validator: Draft202012Validator, ok_metric_status: str
) -> None:
    """Closing the enum must not break a value a live producer writes, including the arena engine's
    decisions that `crucible.promote` forwards.
    """
    doc = _valid_manifest()
    doc["metrics"][0]["status"] = ok_metric_status
    validator.validate(doc)


def test_the_valid_fixture_is_not_mutated_between_tests() -> None:
    """Guards the parametrized tests above: they all mutate a fresh copy."""
    a = _valid_manifest()
    b = _valid_manifest()
    a["status"] = "failed"
    assert b["status"] == "ok"
    assert b == copy.deepcopy(_valid_manifest())


class TestTheMetricStatusVocabularyIsDerivedNotRestated:
    """The allowed statuses are derived from `krepis.metrics.derive_status`, so a state krepis adds
    fails here and not when a live run writes its manifest.
    """

    def test_the_enum_admits_every_status_krepis_can_return(self) -> None:
        from typing import get_args

        from krepis.metrics import StatusLiteral

        from crucible.manifest import load_schema

        schema = load_schema()
        enum = set(_status_enum(schema))
        missing = set(get_args(StatusLiteral)) - enum
        assert not missing, (
            f"`metricRecord.status` cannot spell {sorted(missing)}, which "
            "`krepis.metrics.derive_status` returns and `crucible.report` writes. A "
            "manifest carrying one fails validation inside the runner, so the job "
            "fails on the path where its telemetry is written."
        )

    def test_the_enum_is_still_closed(self) -> None:
        """A metric that could hold any word would bring back the third state the run status
        forbids.
        """
        from crucible.manifest import load_schema

        enum = _status_enum(load_schema())
        assert enum, "the status property must carry an enum, not a bare string type"
        assert "DEGRADED_BY_OPERATOR_CONSENT" not in enum


def _status_enum(schema: dict) -> list[str]:
    """The `metricRecord.status` enum, found wherever the schema keeps it."""

    def walk(node: object) -> list[str] | None:
        if isinstance(node, dict):
            if node.get("type") == "string" and isinstance(node.get("enum"), list):
                if "BREACH" in node["enum"]:
                    return node["enum"]
            for value in node.values():
                found = walk(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = walk(value)
                if found is not None:
                    return found
        return None

    found = walk(schema)
    assert found is not None, "no metricRecord status enum in the schema"
    return found


class TestTheV2SchemaIsGeneratedFromTheModel:
    """The published schema is generated from `crucible.models.RunManifestV2`, so the two cannot
    differ.
    """

    def test_the_committed_schema_is_byte_identical_to_the_generated_one(self) -> None:
        generated = json.dumps(RunManifestV2.model_json_schema(), indent=2, sort_keys=True) + "\n"
        committed = SCHEMA_PATH.read_text(encoding="utf-8")
        assert committed == generated, (
            f"{SCHEMA_PATH.name} has drifted from `crucible.models.RunManifestV2`. The "
            "schema is GENERATED, never hand-edited: regenerate it in the same commit "
            "as the model change."
        )

    def test_the_valid_fixture_validates_against_the_committed_schema(self) -> None:
        """A schema nobody has validated a real document against is a schema
        nobody knows is right."""
        Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(
            _valid_manifest()
        )

    def test_the_schema_version_literal_matches_the_module_constant(self) -> None:
        """The model restates `RUN_MANIFEST_SCHEMA_VERSION` because importing it would be circular,
        so this keeps the two equal.
        """
        doc = _valid_manifest()
        assert doc["schema_version"] == RUN_MANIFEST_SCHEMA_VERSION
        RunManifestV2.model_validate(doc)

    def test_the_attempt_reason_vocabulary_matches_the_transient_retry_set(self) -> None:
        """`crucible.models.ATTEMPT_REASON_VALUES` is restated to avoid an import cycle, so this
        keeps the two equal.
        """
        from crucible.manifest import TRANSIENT_RETRY_REASONS
        from crucible.models import ATTEMPT_REASON_VALUES

        assert ATTEMPT_REASON_VALUES == ("initial", *TRANSIENT_RETRY_REASONS)


class TestThePublishedSchemaAloneEnforcesStatusAndReason:
    """A consumer with only the JSON file must get the status and reason rule too, so these tests
    use plain `jsonschema` and never import the model.
    """

    def test_status_ok_with_a_non_empty_reason_is_refused_by_the_file_alone(self) -> None:
        doc = _valid_manifest()
        doc["status"] = "ok"
        doc["reason"] = "ran fine, mostly"
        with pytest.raises(ValidationError):
            Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(doc)

    def test_status_failed_with_an_empty_reason_is_refused_by_the_file_alone(self) -> None:
        doc = _valid_manifest()
        doc["status"] = "failed"
        doc["reason"] = ""
        with pytest.raises(ValidationError):
            Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(doc)

    def test_status_ok_with_an_empty_reason_still_validates_against_the_file_alone(self) -> None:
        Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(
            _valid_manifest()
        )

    def test_status_failed_with_a_reason_still_validates_against_the_file_alone(self) -> None:
        doc = _valid_manifest()
        doc["status"] = "failed"
        doc["reason"] = "SpotInterruption: instance reclaimed at 13:02Z"
        Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(doc)


class TestCodeShaRefusesTheAllZeroPlaceholder:
    """Forty zeros match the `code_sha` pattern but say nothing about the code that ran. A pattern
    cannot express "not all zeros" (pydantic-core has no look-around), so both the model
    validator and the published schema's `allOf` must refuse it.
    """

    def test_the_model_refuses_it(self) -> None:
        doc = _valid_manifest()
        doc["code_sha"] = "0" * 40
        with pytest.raises(ManifestValidationError, match="placeholder"):
            validate(doc)

    def test_the_published_file_alone_refuses_it_too(self) -> None:
        """No model import: the published schema enforces this for a consumer with only the JSON
        file.
        """
        doc = _valid_manifest()
        doc["code_sha"] = "0" * 40
        with pytest.raises(ValidationError):
            Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(doc)

    def test_a_real_looking_sha_still_validates(self) -> None:
        """Only the all-zero value is refused; a mostly-zero sha still passes."""
        doc = _valid_manifest()
        doc["code_sha"] = "0" * 39 + "1"
        validate(doc)
        Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(doc)

    def test_release_sha_is_unaffected(self) -> None:
        """The refusal covers `code_sha` only."""
        doc = _valid_manifest()
        doc["release_sha"] = "0" * 40
        validate(doc)


class TestAMalformedV2ManifestNamesTheFieldAtTheBoundary:
    """A bad manifest gives a named field error on load, not a `KeyError` several functions
    later.
    """

    def test_a_missing_required_field_names_it(self) -> None:
        doc = _valid_manifest()
        del doc["run_id"]

        with pytest.raises(ManifestValidationError) as excinfo:
            validate(doc)

        assert "run_id" in str(excinfo.value)

    def test_a_wrongly_typed_field_names_the_field(self) -> None:
        doc = _valid_manifest()
        doc["rows_in"] = "nine hundred three"

        with pytest.raises(ManifestValidationError) as excinfo:
            validate(doc)

        assert "rows_in" in str(excinfo.value)

    def test_an_UNKNOWN_top_level_key_is_refused(self) -> None:
        doc = _valid_manifest()
        doc["skip_reason"] = "no new data"

        with pytest.raises(ManifestValidationError) as excinfo:
            validate(doc)

        assert "skip_reason" in str(excinfo.value)

    def test_a_metric_value_with_no_unit_is_refused(self) -> None:
        """Without a unit, a consumer can read a ratio as raw shares."""
        doc = _valid_manifest()
        del doc["metrics"][0]["unit"]

        with pytest.raises(ManifestValidationError) as excinfo:
            validate(doc)

        assert "no unit" in str(excinfo.value)

    def test_a_metric_type_outside_krepis_still_validates(self) -> None:
        """Live producers write metric types krepis does not list, such as `operational` and
        `coverage`.
        """
        doc = _valid_manifest()
        doc["metrics"][0]["metric_type"] = "operational"
        validate(doc)

    def test_a_served_deployment_of_null_is_an_answer_not_an_absence(self) -> None:
        doc = _valid_manifest()
        doc["llm_calls"][0]["served_deployment"] = None
        validate(doc)

    def test_a_served_deployment_key_missing_entirely_is_refused(self) -> None:
        doc = _valid_manifest()
        del doc["llm_calls"][0]["served_deployment"]

        with pytest.raises(ManifestValidationError) as excinfo:
            validate(doc)

        assert "served_deployment" in str(excinfo.value)

    @pytest.mark.parametrize("job", RETIRED_JOB_VALUES)
    def test_a_stored_manifest_of_a_retired_job_still_validates(self, job: str) -> None:
        """`crucible explain` drops a manifest that does not validate, and the money-path chain
        stops at one that wrote a champion pointer.
        """
        doc = _valid_manifest()
        doc["job"] = job
        validate(doc)
