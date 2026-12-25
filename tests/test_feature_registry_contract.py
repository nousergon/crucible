"""The feature layer's producer/consumer contract, declared in `feature_registry.v1.json`.

The producer may not emit a document the schema refuses. The consumer resolves exactly the names
the document lists and never names a version of its own. The schema is tested by what it refuses.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from crucible.features import (
    CATALOG,
    DEFAULT_FEATURE_VERSION,
    FEATURE_REGISTRY_SCHEMA_VERSION,
    FeatureRegistryValidationError,
    feature_names,
    load_registry_schema,
    registry_payload,
    validate_registry_payload,
)
from crucible.features.docgen import DOC_PATH, render_document
from crucible.slots.model import FeatureLayerSource


def _valid() -> dict[str, Any]:
    """The real producer's document; a hand-made example would prove nothing about what is
    written.
    """
    return copy.deepcopy(registry_payload())


def _errors(payload: dict[str, Any]) -> list[str]:
    return [e.message for e in Draft202012Validator(load_registry_schema()).iter_errors(payload)]


class TestTheSchemaIsWellFormed:
    def test_the_schema_itself_validates_against_its_metaschema(self) -> None:
        Draft202012Validator.check_schema(load_registry_schema())

    def test_the_schema_is_the_version_the_producer_stamps(self) -> None:
        schema = load_registry_schema()
        assert schema["properties"]["schema_version"]["const"] == FEATURE_REGISTRY_SCHEMA_VERSION
        assert _valid()["schema_version"] == FEATURE_REGISTRY_SCHEMA_VERSION


class TestTheProducerConforms:
    def test_the_real_catalogue_validates(self) -> None:
        assert not _errors(_valid())

    def test_registry_payload_validates_on_the_way_out(self, monkeypatch) -> None:
        """The check is inside the constructor, so no caller can forget it."""
        import crucible.features.registry as registry_module

        monkeypatch.setattr(registry_module, "feature_version", lambda catalog=CATALOG: "v1")
        with pytest.raises(FeatureRegistryValidationError, match="feature_registry.v1"):
            registry_module.registry_payload()

    def test_the_document_names_every_catalogue_column_in_order(self) -> None:
        assert tuple(f["name"] for f in _valid()["features"]) == feature_names(CATALOG)

    def test_it_is_json_serialisable_as_written(self) -> None:
        """`crucible/data/daily.py` writes it with `json.dumps(..., sort_keys=True)`."""
        assert json.loads(json.dumps(_valid(), sort_keys=True)) == _valid()

    def test_every_feature_carries_market_wide(self) -> None:
        """Optional in the schema for older documents, but always emitted, so a reader can tell a
        market-wide column without importing `CATALOG`.
        """
        payload = _valid()
        assert payload["features"], "the fixture must be non-empty for this to assert anything"
        for feature in payload["features"]:
            assert isinstance(feature["market_wide"], bool), feature["name"]

    def test_name_embedded_windows_match_the_declared_economic_window(self) -> None:
        for feature in _valid()["features"]:
            match = re.search(r"_(\d+)d_", feature["name"])
            if match is None:
                continue
            declared = feature.get("economic_window_trading_days")
            if declared is None:
                declared = feature["window_trading_days"]
            assert declared == int(match.group(1)), feature["name"]

        momentum_change = next(
            feature
            for feature in _valid()["features"]
            if feature["name"] == "momentum_change_21d_log_return"
        )
        assert momentum_change["window_trading_days"] == 42
        assert momentum_change["economic_window_trading_days"] == 21

    def test_market_wide_is_excluded_from_the_feature_version_hash(self) -> None:
        """Hashing a purely descriptive field would change every version and orphan existing
        verdicts.
        """
        import hashlib
        import json as _json

        from crucible.features.registry import feature_version

        naive_input = _json.dumps(
            [spec.to_dict() for spec in CATALOG], sort_keys=True, separators=(",", ":")
        )
        assert '"market_wide"' in naive_input, (
            "to_dict() must carry market_wide for this test to plant the right defect"
        )
        naive_version = "v" + hashlib.sha256(naive_input.encode("utf-8")).hexdigest()[:12]
        assert feature_version(CATALOG) != naive_version, (
            "feature_version() must exclude market_wide from its hash input, or a "
            "purely descriptive schema field silently orphans every existing "
            "features/{version}/ prefix"
        )


class TestAnOlderDocumentStillValidates:
    """`required` never grows for a field that an already written document cannot carry."""

    def test_a_document_missing_market_wide_on_every_feature_still_validates(self) -> None:
        payload = _valid()
        for feature in payload["features"]:
            del feature["market_wide"]
        assert not _errors(payload), (
            "market_wide must be additive-optional: a pre-existing registry document "
            "that predates this field must not be refused by the updated schema"
        )

    def test_market_wide_is_not_in_the_required_list(self) -> None:
        # Find the feature row by its `required` shape: renaming the model must not make this pass
        # vacuously.
        schema = load_registry_schema()
        [feature_def] = [d for d in schema["$defs"].values() if "name" in d.get("required", ())]
        assert "market_wide" not in feature_def["required"]


class TestTheSchemaRefuses:
    def test_a_hand_written_feature_version(self) -> None:
        """A declared `"v1"` would let an edited recipe overwrite the layer an earlier verdict
        used.
        """
        payload = _valid()
        payload["feature_version"] = "v1"
        assert _errors(payload)

    def test_a_bare_column_name(self) -> None:
        """`avg_volume_20d`: emitted as a normalized ratio, consumed as raw
        shares, 901 of 903 tickers silently failing the liquidity gate."""
        payload = _valid()
        payload["features"][0]["name"] = "avg_volume_20d"
        assert _errors(payload)

    def test_a_ratio_column_declaring_some_other_unit(self) -> None:
        payload = _valid()
        entry = next(f for f in payload["features"] if f["name"].endswith("_ratio"))
        entry["unit"] = "USD"
        assert _errors(payload)

    def test_a_raw_column_claiming_a_normalized_unit(self) -> None:
        """The same defect in the other direction: the name promises the
        consumer an unnormalized value and the declared unit says otherwise."""
        payload = _valid()
        entry = next(f for f in payload["features"] if f["name"].endswith("_raw"))
        entry["unit"] = "zscore"
        assert _errors(payload)

    @pytest.mark.parametrize("variant", ["Ratio", "RATIO", "ratio "])
    def test_a_raw_column_claiming_a_case_or_whitespace_variant_of_a_normalized_unit(
        self, variant: str
    ) -> None:
        """`unit` is a closed enum; as a free string, `"Ratio"` would slip past the check on
        `"ratio"`.
        """
        payload = _valid()
        entry = next(f for f in payload["features"] if f["name"].endswith("_raw"))
        entry["unit"] = variant
        assert _errors(payload)

    def test_a_column_with_no_lineage(self) -> None:
        payload = _valid()
        payload["features"][0]["inputs"] = []
        assert _errors(payload)

    def test_a_window_of_zero_sessions(self) -> None:
        payload = _valid()
        payload["features"][0]["window_trading_days"] = 0
        assert _errors(payload)

    def test_a_name_embedded_window_that_disagrees_with_declarations(self) -> None:
        payload = _valid()
        entry = next(f for f in payload["features"] if f["name"] == "momentum_20d_log_return")
        entry["window_trading_days"] = 21
        with pytest.raises(FeatureRegistryValidationError, match="economic window of 20"):
            validate_registry_payload(payload)

    def test_an_undeclared_field_on_a_feature(self) -> None:
        """`additionalProperties: false` on both levels: a field the consumer
        does not read, carried in the artifact, is a second interface."""
        payload = _valid()
        payload["features"][0]["source_of_truth"] = "somewhere else"
        assert _errors(payload)

    def test_a_document_with_no_features(self) -> None:
        payload = _valid()
        payload["features"] = []
        assert _errors(payload)

    def test_a_document_that_does_not_say_which_schema_it_is(self) -> None:
        payload = _valid()
        del payload["schema_version"]
        assert _errors(payload)

    def test_validate_registry_payload_names_the_offending_path(self) -> None:
        payload = _valid()
        payload["features"][0]["inputs"] = []
        with pytest.raises(FeatureRegistryValidationError, match=r"features/0/inputs"):
            validate_registry_payload(payload)


class TestTheConsumerBindsToTheSameDocument:
    """`FeatureLayerSource` is the consumer side. It reads the registry object
    and never a path, a literal column list, or a version string of its own."""

    def test_the_consumer_resolves_exactly_the_documented_columns(self) -> None:
        layer = FeatureLayerSource(store=object(), registry=CATALOG)
        assert layer.columns == tuple(f["name"] for f in _valid()["features"])

    def test_no_consumer_names_a_version(self) -> None:
        """`version=None` resolves the derived version, so an edited catalogue writes to a new
        prefix.
        """
        layer = FeatureLayerSource(store=object(), registry=CATALOG)
        assert layer.version == DEFAULT_FEATURE_VERSION
        assert layer.version == _valid()["feature_version"]
        assert layer.key("2026-08-28") == f"features/{DEFAULT_FEATURE_VERSION}/2026-08-28.parquet"

    def test_a_column_the_document_does_not_list_is_refused_by_name(self) -> None:
        """It fails at load, naming the column, and never arrives as a silent zero."""
        layer = FeatureLayerSource(store=object(), registry=CATALOG)
        with pytest.raises(KeyError, match="not produced by feature layer version") as exc:
            layer.panel(
                trading_day="2026-08-28",
                columns=("gbm_directional_score_zscore",),
            )
        assert "gbm_directional_score_zscore" in str(exc.value)

    def test_a_panel_of_no_columns_is_refused(self) -> None:
        layer = FeatureLayerSource(store=object(), registry=CATALOG)
        with pytest.raises(ValueError, match="at least one column"):
            layer.panel(trading_day="2026-08-28", columns=())

    def test_the_consumers_registry_element_type_is_the_producers(self) -> None:
        """`CATALOG` holds specs, not names: `explain` needs the lineage each spec carries."""
        layer = FeatureLayerSource(store=object(), registry=CATALOG)
        assert layer.columns == feature_names(CATALOG)
        assert all(hasattr(spec, "inputs") and spec.inputs for spec in CATALOG)


class TestTheDocumentationIsTheCatalogue:
    def test_the_documentation_table_is_the_catalogue(self) -> None:
        """A column added without regenerating the table fails here; the message names the command
        to run.
        """
        current = DOC_PATH.read_text(encoding="utf-8")
        assert current == render_document(current), (
            f"{DOC_PATH} is stale. Regenerate it with `uv run python -m crucible.features.docgen`."
        )

    def test_every_column_has_a_row(self) -> None:
        current = DOC_PATH.read_text(encoding="utf-8")
        for name in feature_names(CATALOG):
            assert f"`{name}`" in current, f"{name} has no row in {DOC_PATH}"


class TestTheCommittedSchemaIsGeneratedFromTheModel:
    """The schema file is generated from `crucible.models.FeatureRegistryDocument`, never edited by
    hand.
    """

    def test_the_committed_schema_is_byte_identical_to_the_generated_one(self) -> None:
        import json

        from crucible.features.registry import FEATURE_REGISTRY_SCHEMA_PATH
        from crucible.models import FeatureRegistryDocument

        generated = (
            json.dumps(FeatureRegistryDocument.model_json_schema(), indent=2, sort_keys=True) + "\n"
        )
        committed = FEATURE_REGISTRY_SCHEMA_PATH.read_text(encoding="utf-8")
        assert committed == generated, (
            f"{FEATURE_REGISTRY_SCHEMA_PATH.name} has drifted from FeatureRegistryDocument. "
            "The schema is GENERATED, never hand-edited: regenerate it in the same commit "
            "as the model change."
        )
