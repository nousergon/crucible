"""`data.daily` compiles every feature version a live arm is pinned to
(`alpha-engine-config-I15321`).

A catalogue bump re-addresses the default layer. A live champion fitted on the
previous version re-reads THAT version in `serve.daily`, so a default-only
compile cuts it off its features the next session (the 2026-12-02 M outage).
"""

from __future__ import annotations

import json

import pytest

from crucible.data import run_daily
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.features import CATALOG, DEFAULT_FEATURE_VERSION, feature_version, registry_payload
from crucible.features.pins import (
    PinnedCatalogueError,
    catalogue_for_version,
    pinned_feature_versions,
)
from crucible.keys import (
    arm_predictions_key,
    champion_key,
    cross_section_key,
    feature_registry_key,
    features_key,
)
from crucible.runner import run_job

ARM = "m:pinned_fixture:0123456789ab"


def _old_catalogue() -> tuple:
    return CATALOG[:-1]


def _pin_champion_to(store, version: str, day: str) -> None:
    store.put_bytes(champion_key("m"), json.dumps({"arm_id": ARM}).encode())
    store.put_bytes(cross_section_key(ARM, day), b"{}")
    store.put_bytes(
        arm_predictions_key(ARM, day), json.dumps({"feature_version": version}).encode()
    )


def _seed_old_registry(store) -> str:
    old = _old_catalogue()
    version = feature_version(old)
    assert version != DEFAULT_FEATURE_VERSION
    store.put_bytes(
        feature_registry_key(version), json.dumps(registry_payload(old)).encode("utf-8")
    )
    return version


def _run(store, source, frames, cycle_date):
    return run_job(
        "data.daily",
        lambda c: run_daily(
            c,
            point_in_time=UnavailablePointInTimeSource(reason="synthetic fixture market"),
            source=source,
            expected_symbols=sorted(frames),
        ),
        store=store,
        trading_day=cycle_date,
    )


def test_a_champion_pinned_to_the_old_version_still_finds_its_features(
    store, source, frames, cycle_date
) -> None:
    old = _seed_old_registry(store)
    _pin_champion_to(store, old, "2020-01-02")

    _run(store, source, frames, cycle_date)

    day = cycle_date.isoformat()
    assert store.exists(features_key(DEFAULT_FEATURE_VERSION, day))
    assert store.exists(features_key(old, day)), (
        "the pinned version's layer is absent: serve.daily would raise MissingArtifactError"
    )


def test_no_pin_writes_only_the_default_layer(store, source, frames, cycle_date) -> None:
    _run(store, source, frames, cycle_date)
    day = cycle_date.isoformat()
    assert store.exists(features_key(DEFAULT_FEATURE_VERSION, day))
    assert pinned_feature_versions(store) == set()


def test_the_pinned_layer_carries_exactly_the_old_columns(
    store, source, frames, cycle_date
) -> None:
    import io

    import pandas as pd

    old = _seed_old_registry(store)
    _pin_champion_to(store, old, "2020-01-02")
    _run(store, source, frames, cycle_date)
    layer = pd.read_parquet(io.BytesIO(store.get_bytes(features_key(old, cycle_date.isoformat()))))
    assert CATALOG[-1].name not in layer.columns
    assert layer.attrs.get("feature_version", old) == old


def test_a_pin_with_no_registry_is_refused_by_name(store) -> None:
    with pytest.raises(PinnedCatalogueError, match="is absent"):
        catalogue_for_version(store, "vdeadbeef0000")


def test_a_registry_that_does_not_hash_to_its_version_is_refused(store) -> None:
    store.put_bytes(
        feature_registry_key("vdeadbeef0000"),
        json.dumps(registry_payload(_old_catalogue())).encode("utf-8"),
    )
    with pytest.raises(PinnedCatalogueError, match="not 'vdeadbeef0000'"):
        catalogue_for_version(store, "vdeadbeef0000")
