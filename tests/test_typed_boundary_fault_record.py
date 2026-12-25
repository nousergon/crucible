"""`fault_record.v1`'s typed boundary: the committed schema matches
`crucible.models.FaultRecordDocument`, which generates it.
"""

from __future__ import annotations

import json
import pathlib

import pytest
from pydantic import ValidationError

from crucible.gate import (
    FAULT_OUTCOME_INDUCED,
    FAULT_RECORD_BUS_FIELD,
    FAULT_RECORD_MANIFEST_FIELD,
    FAULT_RECORD_OUTCOME_FIELD,
    SCRIPTED_FAULTS,
)
from crucible.models import FAULT_OUTCOME_VALUES, FaultRecordDocument

SCHEMA_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "crucible" / "schemas" / "fault_record.v1.json"
)


#: One valid record per outcome, each written out in full, because the three shapes differ.
_BY_OUTCOME: dict[str, dict] = {
    "induced": {
        "schema_version": "fault_record.v1",
        "fault_id": "data_source_withheld",
        "outcome": "induced",
        "trading_day": "2026-08-07",
        "run_id": "01M23BQV1C6EPDR8DEA5WS59M4",
        "manifest_key": "runs/data.weekly/2026-08-07/run.json",
        "bus_key": "alerts/2026-08-07/failure.data.weekly.json",
        "attempt": None,
        "closed_paths": None,
        "recorded_at_utc": "2026-09-09T12:00:00Z",
    },
    "absorbed": {
        "schema_version": "fault_record.v1",
        "fault_id": "spot_terminated_mid_job",
        "outcome": "absorbed",
        "trading_day": "2026-08-07",
        "run_id": "01M23BQV1C6EPDR8DEA5WS59M4",
        "manifest_key": "runs/data.weekly/2026-08-07/run.json",
        "bus_key": None,
        "attempt": {"n": 2, "reason": "spot_interruption"},
        "closed_paths": None,
        "recorded_at_utc": "2026-09-09T12:00:00Z",
    },
    "unreachable": {
        "schema_version": "fault_record.v1",
        "fault_id": "stale_release_pointer",
        "outcome": "unreachable",
        "trading_day": "2026-08-07",
        "run_id": None,
        "manifest_key": None,
        "bus_key": None,
        "attempt": None,
        "closed_paths": [
            {
                "path": "the pointer comes to name an unpublished sha",
                "mechanism": "crucible.release.pin",
                "probe": "pin_refuses_an_unpublished_sha",
                "expected": "StaleReleasePointerError, raised before any write",
                "observed": "StaleReleasePointerError: was never published",
                "checked_at_utc": "2026-09-09T12:00:00Z",
            }
        ],
        "recorded_at_utc": "2026-09-09T12:00:00Z",
    },
}


def _valid_document(outcome: str = "induced", **overrides: object) -> dict:
    document = dict(_BY_OUTCOME[outcome])
    document.update(overrides)
    return document


class TestTheCommittedSchemaIsGeneratedFromTheModel:
    def test_the_committed_schema_is_byte_identical_to_the_generated_one(self) -> None:
        generated = (
            json.dumps(FaultRecordDocument.model_json_schema(), indent=2, sort_keys=True) + "\n"
        )
        committed = SCHEMA_PATH.read_text(encoding="utf-8")
        assert committed == generated, (
            f"{SCHEMA_PATH.name} has drifted from FaultRecordDocument. The schema is "
            "GENERATED, never hand-edited: regenerate it in the same commit as the "
            "model change."
        )

    def test_a_real_record_validates_against_the_committed_schema(self) -> None:
        FaultRecordDocument.model_validate(_valid_document())


class TestTheFieldNamesMatchTheReaderTheGateAlreadyShipped:
    """Pins the two field names `crucible.gate._clause_fault_injection_against_scheduled_path`
    reads.
    """

    def test_the_manifest_field_name_matches(self) -> None:
        assert "manifest_key" == FAULT_RECORD_MANIFEST_FIELD

    def test_the_bus_field_name_matches(self) -> None:
        assert "bus_key" == FAULT_RECORD_BUS_FIELD

    def test_a_document_missing_the_manifest_field_is_refused(self) -> None:
        document = _valid_document()
        del document[FAULT_RECORD_MANIFEST_FIELD]
        with pytest.raises(ValidationError, match=FAULT_RECORD_MANIFEST_FIELD):
            FaultRecordDocument.model_validate(document)

    def test_an_induced_document_with_a_null_manifest_field_is_refused(self) -> None:
        with pytest.raises(ValidationError, match=f"requires `{FAULT_RECORD_MANIFEST_FIELD}`"):
            FaultRecordDocument.model_validate(
                _valid_document(**{FAULT_RECORD_MANIFEST_FIELD: None})
            )


class TestRunIdIsTheMatchKeyNeverTradingDayAlone:
    """`run_id` is ULID-shaped and required for exactly the two outcomes that describe a run."""

    def test_run_id_is_required_for_induced(self) -> None:
        with pytest.raises(ValidationError, match="run_id"):
            FaultRecordDocument.model_validate(_valid_document(run_id=None))

    def test_run_id_is_required_for_absorbed(self) -> None:
        with pytest.raises(ValidationError, match="run_id"):
            FaultRecordDocument.model_validate(_valid_document("absorbed", run_id=None))

    def test_a_malformed_run_id_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="run_id"):
            FaultRecordDocument.model_validate(_valid_document(run_id="not-a-ulid"))

    def test_an_unreachable_record_carrying_a_run_id_is_refused(self) -> None:
        """With a `run_id`, an `unreachable` record could excuse a manifest."""
        with pytest.raises(ValidationError, match="must not carry `run_id`"):
            FaultRecordDocument.model_validate(
                _valid_document("unreachable", run_id="01M23BQV1C6EPDR8DEA5WS59M4")
            )

    def test_a_field_omitted_entirely_is_refused_not_defaulted(self) -> None:
        """Evidence fields are nullable but required, so a forgotten one never passes as
        deliberately empty.
        """
        document = _valid_document()
        del document["closed_paths"]
        with pytest.raises(ValidationError, match="closed_paths"):
            FaultRecordDocument.model_validate(document)


class TestBusKeyIsRequiredForInducedAndForbiddenForAbsorbed:
    """A nullable `bus_key` would let a record cite a bus row from another incident."""

    def test_an_induced_record_without_a_bus_key_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="requires `bus_key`"):
            FaultRecordDocument.model_validate(_valid_document(bus_key=None))

    def test_an_absorbed_record_carrying_a_bus_key_is_refused(self) -> None:
        """A page would mean the retry did not work."""
        with pytest.raises(ValidationError, match="must not carry `bus_key`"):
            FaultRecordDocument.model_validate(
                _valid_document("absorbed", bus_key="alerts/2026-08-07/x.json")
            )

    def test_an_unreachable_record_carrying_a_bus_key_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="must not carry `bus_key`"):
            FaultRecordDocument.model_validate(
                _valid_document("unreachable", bus_key="alerts/2026-08-07/x.json")
            )

    def test_an_empty_bus_key_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="bus_key"):
            FaultRecordDocument.model_validate(_valid_document(bus_key=""))


class TestTheOutcomeMatrixIsEnforcedInEveryCell:
    """For each outcome, every required field is refused when null and every forbidden one when
    present.
    """

    def test_every_outcome_has_a_conforming_fixture(self) -> None:
        assert set(_BY_OUTCOME) == set(FAULT_OUTCOME_VALUES)
        for outcome in FAULT_OUTCOME_VALUES:
            assert FaultRecordDocument.model_validate(_valid_document(outcome)).outcome == outcome

    def test_every_required_field_is_refused_when_null(self) -> None:
        for outcome in FAULT_OUTCOME_VALUES:
            required = FaultRecordDocument._REQUIRED_BY_OUTCOME[outcome]
            assert required, f"{outcome} requires nothing, which cannot be evidence"
            for field in required:
                with pytest.raises(ValidationError, match=f"requires `{field}`"):
                    FaultRecordDocument.model_validate(_valid_document(outcome, **{field: None}))

    def test_every_forbidden_field_is_refused_when_present(self) -> None:
        populated = {
            "run_id": "01M23BQV1C6EPDR8DEA5WS59M4",
            "manifest_key": "runs/data.weekly/2026-08-07/run.json",
            "bus_key": "alerts/2026-08-07/failure.data.weekly.json",
            "attempt": {"n": 2, "reason": "spot_interruption"},
            "closed_paths": _BY_OUTCOME["unreachable"]["closed_paths"],
        }
        for outcome in FAULT_OUTCOME_VALUES:
            required = set(FaultRecordDocument._REQUIRED_BY_OUTCOME[outcome])
            for field in FaultRecordDocument._EVIDENCE_FIELDS:
                if field in required:
                    continue
                with pytest.raises(ValidationError, match=f"must not carry `{field}`"):
                    FaultRecordDocument.model_validate(
                        _valid_document(outcome, **{field: populated[field]})
                    )

    def test_an_unknown_outcome_is_refused(self) -> None:
        document = _valid_document()
        document["outcome"] = "mostly_fine"
        with pytest.raises(ValidationError, match="outcome"):
            FaultRecordDocument.model_validate(document)

    def test_the_outcome_field_name_matches_the_reader(self) -> None:
        assert "outcome" == FAULT_RECORD_OUTCOME_FIELD
        assert FAULT_OUTCOME_INDUCED in FAULT_OUTCOME_VALUES


class TestAnAbsorbedRecordsAttemptIsTheRetryNotTheFirstTry:
    """Every clean run has a first attempt, so only a later one shows a fault was handled."""

    def test_the_initial_attempt_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="must be the RETRY"):
            FaultRecordDocument.model_validate(
                _valid_document("absorbed", attempt={"n": 1, "reason": "initial"})
            )

    def test_an_attempt_numbered_one_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="at least 2"):
            FaultRecordDocument.model_validate(
                _valid_document("absorbed", attempt={"n": 1, "reason": "spot_interruption"})
            )

    def test_a_reason_outside_the_declared_transient_class_is_refused(self) -> None:
        """`AttemptRow.reason` is the manifest schema's own enum, so a retry
        reason the runner could never have recorded cannot be recorded here."""
        with pytest.raises(ValidationError, match="reason"):
            FaultRecordDocument.model_validate(
                _valid_document("absorbed", attempt={"n": 2, "reason": "felt_like_it"})
            )


class TestAnUnreachableRecordsEvidenceCannotBeEmpty:
    def test_an_empty_closed_paths_list_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="EMPTY `closed_paths`"):
            FaultRecordDocument.model_validate(_valid_document("unreachable", closed_paths=[]))

    def test_a_closed_path_with_no_observation_is_refused(self) -> None:
        """A probe with no observation is not evidence."""
        row = dict(_BY_OUTCOME["unreachable"]["closed_paths"][0])
        row["observed"] = ""
        with pytest.raises(ValidationError, match="observed"):
            FaultRecordDocument.model_validate(_valid_document("unreachable", closed_paths=[row]))

    def test_a_closed_path_missing_a_field_is_refused(self) -> None:
        row = dict(_BY_OUTCOME["unreachable"]["closed_paths"][0])
        del row["probe"]
        with pytest.raises(ValidationError, match="probe"):
            FaultRecordDocument.model_validate(_valid_document("unreachable", closed_paths=[row]))


class TestUnknownFieldsAreRefused:
    def test_an_unknown_top_level_key_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="bogus_field"):
            FaultRecordDocument.model_validate(_valid_document(bogus_field="nope"))


class TestFaultIdVocabulary:
    """The four scripted fault ids are legal under the schema's pattern.

    The model cannot import the closed list from the gate without a cycle, so
    `crucible.faults.record_fault` enforces membership on write.
    """

    def test_every_scripted_fault_id_is_schema_legal(self) -> None:
        for fault_id in SCRIPTED_FAULTS:
            FaultRecordDocument.model_validate(_valid_document(fault_id=fault_id))
