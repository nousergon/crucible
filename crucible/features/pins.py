"""Which feature-layer versions live arms are pinned to, and the catalogue each names.

`alpha-engine-config-I15321`. A serving arm is fitted on one feature-layer
version and `serve.daily` re-reads that SAME version
(`crucible.slots.model._carried_forward_fit`). `data.daily` used to write only
`DEFAULT_FEATURE_VERSION`, so a catalogue edit cut every live arm off its
features the next session. This module names the versions that must keep being
compiled and rebuilds the catalogue of each from the registry document written
beside its first compile, so an old version is recompiled from its own declared
columns and never from whatever the current catalogue happens to be.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from crucible.features.registry import FeatureSpec, JsonValue, feature_version
from crucible.keys import (
    arm_predictions_key,
    champion_key,
    experiments_prefix,
    feature_registry_key,
)

if TYPE_CHECKING:
    from crucible.store import Store

SLOTS = ("u", "r", "m", "s")


class PinnedCatalogueError(RuntimeError):
    """A pinned version's catalogue cannot be rebuilt as the version it names."""


def _latest_fit_version(store: Store, arm_id: str) -> str | None:
    """The feature version of ``arm_id``'s newest fitted session, if it has one.

    A fitted session is one carrying both `cross_section.json` and its
    `arm_predictions.v1`, the same recognition `_fit_of_record` uses.
    """
    from crucible.documents import load_store_document  # noqa: PLC0415

    prefix = experiments_prefix(arm_id)
    days = sorted(
        key[len(prefix) :].partition("/")[0]
        for key in store.list_keys(prefix)
        if key.endswith("/cross_section.json")
    )
    for day in reversed(days):
        key = arm_predictions_key(arm_id, day)
        if store.exists(key):
            version = load_store_document(store, key).get("feature_version")
            return str(version) if version else None
    return None


def pinned_feature_versions(store: Store) -> set[str]:
    """Every feature version a live champion or active arm was fitted on."""
    from crucible.documents import load_store_document  # noqa: PLC0415
    from crucible.slots.arms import read_register  # noqa: PLC0415

    arms: set[str] = set()
    for slot in SLOTS:
        key = champion_key(slot)
        if store.exists(key):
            arm = load_store_document(store, key).get("arm_id")
            if arm:
                arms.add(str(arm))
        arms.update(read_register(store, slot).active_arms())
    versions: set[str] = set()
    for arm in sorted(arms):
        version = _latest_fit_version(store, arm)
        if version:
            versions.add(version)
    return versions


def catalogue_for_version(store: Store, version: str) -> tuple[FeatureSpec, ...]:
    """The catalogue ``version`` was compiled from, rebuilt from its registry.

    Refused when the registry is absent or the rebuilt catalogue does not hash
    to ``version``: compiling under a name the columns do not earn would write
    a layer an arm's verdict was never computed from.
    """
    from crucible.documents import load_store_document  # noqa: PLC0415

    key = feature_registry_key(version)
    if not store.exists(key):
        raise PinnedCatalogueError(
            f"a live arm is pinned to feature version {version!r} but {key} is absent, "
            "so its catalogue cannot be rebuilt. Refit the arm on the current version."
        )
    document = cast(dict[str, JsonValue], load_store_document(store, key))
    catalogue = tuple(
        FeatureSpec.from_dict(cast(dict[str, JsonValue], raw))
        for raw in cast(list[JsonValue], document["features"])
    )
    rebuilt = feature_version(catalogue)
    if rebuilt != version:
        raise PinnedCatalogueError(
            f"{key} rebuilds to {rebuilt!r}, not {version!r}; refusing to compile a layer "
            "under a version its own columns do not hash to."
        )
    return catalogue
