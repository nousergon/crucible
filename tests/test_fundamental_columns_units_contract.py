"""The fundamental columns crucible reads from nousergon-data, pinned by name and dtype.

crucible cannot import the producer, so the pinned schema is the contract: a units or dtype
change there would otherwise be read silently with the wrong meaning. Change the pin and
`FUNDAMENTAL_FIELD_COLUMNS` together.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from crucible.data.point_in_time import FUNDAMENTAL_FIELD_COLUMNS

CONTRACTS_DIR = Path(__file__).parent / "contracts"
SCHEMA_PATH = CONTRACTS_DIR / "fundamental_snapshot_columns.schema.json"


def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def _pinned_instance() -> dict[str, str]:
    """``{column_name: dtype}`` for every column `FUNDAMENTAL_FIELD_COLUMNS` reads, at the pinned
    dtype.
    """
    return {v1_field: "float32" for v1_field in FUNDAMENTAL_FIELD_COLUMNS}


def test_the_pinned_schema_is_itself_valid_json_schema():
    jsonschema.Draft202012Validator.check_schema(_schema())


def test_the_pin_names_exactly_the_columns_point_in_time_reads():
    """Fails on a column that is read but not pinned, or pinned but no longer read."""
    pinned = set(_schema()["required"])
    read = set(FUNDAMENTAL_FIELD_COLUMNS)
    assert pinned == read, (
        f"pin vs FUNDAMENTAL_FIELD_COLUMNS mismatch -- pinned only: "
        f"{sorted(pinned - read)}, read only: {sorted(read - pinned)}"
    )


def test_the_live_reader_shape_validates_against_the_pin():
    jsonschema.validate(instance=_pinned_instance(), schema=_schema())


def test_a_units_suffix_rename_fails_the_pin():
    """A renamed column is both an unknown key and a missing required one."""
    instance = _pinned_instance()
    instance["pe_ratio_ratio"] = instance.pop("pe_ratio")
    errors = list(jsonschema.Draft202012Validator(_schema()).iter_errors(instance))
    assert errors, "a renamed (suffix-added) column must fail the pinned schema"


def test_a_dtype_change_fails_the_pin():
    """The same name with another type, such as a string for a float32, is refused."""
    instance = _pinned_instance()
    instance["roe"] = "object"
    errors = list(jsonschema.Draft202012Validator(_schema()).iter_errors(instance))
    assert errors, "a dtype change on a pinned column must fail the pinned schema"


def test_a_missing_required_column_fails_the_pin():
    """A dropped column fails here, before `point_in_time.py` raises at read time."""
    instance = _pinned_instance()
    del instance["fcf_yield"]
    errors = list(jsonschema.Draft202012Validator(_schema()).iter_errors(instance))
    assert errors, "a dropped required column must fail the pinned schema"
