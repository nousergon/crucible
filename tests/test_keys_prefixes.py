"""Every key a `*_key` function builds starts with its sibling `*_prefix`.

If the two diverge, `list_keys` does not fail: it returns fewer keys, which reads as no data. The
literal-shape tests catch a rename made to both at once, which `startswith` cannot.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import pytest

from crucible import keys as crucible_keys
from crucible.data.point_in_time import UnavailablePointInTimeSource
from crucible.keys import (
    ARM_PREDICTIONS_PREFIX,
    DRIFT_INPUTS,
    PREDICTIONS_PREFIX,
    arm_id_from_segment,
    arm_predictions_key,
    cross_section_key,
    cross_section_settled_key,
    drift_input_key,
    drift_metrics_key,
    experiments_prefix,
    features_key,
    features_prefix,
    gate_key,
    gate_prefix,
    heal_key,
    manifest_key,
    migration_key,
    predictions_key,
    runs_prefix,
    shadow_key,
    strategy_arm_key,
    strategy_arms_prefix,
    strategy_slot_key,
    strategy_slots_prefix,
    verdict_key,
)
from crucible.store import LocalStore
from crucible.track_c import drift_handler

FRIDAY = dt.date(2026, 8, 28)


class TestExperimentsPrefix:
    """Covers an arm id that `arm_key_segment` escapes and one it does not."""

    @pytest.mark.parametrize(
        "arm_id",
        ["u:momentum_sleeve:ab12cd", "already_flat_no_colons"],
    )
    def test_every_dated_key_starts_with_the_prefix(self, arm_id: str) -> None:
        prefix = experiments_prefix(arm_id)
        for key in (
            shadow_key(arm_id, FRIDAY.isoformat()),
            verdict_key(arm_id, FRIDAY.isoformat()),
            cross_section_key(arm_id, FRIDAY.isoformat()),
            cross_section_settled_key(arm_id, FRIDAY.isoformat()),
        ):
            assert key.startswith(prefix), f"{key!r} does not start with {prefix!r}"

    def test_the_shape_is_literal(self) -> None:
        """Catches a rename made to the prefix and its key functions together."""
        assert experiments_prefix("u:momentum_sleeve:ab12cd") == (
            "experiments/u~momentum_sleeve~ab12cd/"
        )


class TestFeaturesPrefix:
    @pytest.mark.parametrize("version", ["v1", "2026-08-28-v3"])
    def test_the_key_starts_with_the_prefix(self, version: str) -> None:
        prefix = features_prefix(version)
        assert features_key(version, FRIDAY.isoformat()).startswith(prefix)

    def test_the_shape_is_literal(self) -> None:
        """Catches a rename of `features/{version}/` made in both functions."""
        assert features_prefix("v1") == "features/v1/"

    def test_an_empty_version_raises_rather_than_listing_every_version(self) -> None:
        """A blank version would list nothing under `features//` and read as no data."""
        with pytest.raises(ValueError):
            features_prefix("")


class TestStrategyArmsPrefix:
    @pytest.mark.parametrize("slot", ["r", "m"])
    def test_the_key_starts_with_the_prefix(self, slot: str) -> None:
        prefix = strategy_arms_prefix(slot)
        assert strategy_arm_key(slot, "momentum_sleeve").startswith(prefix)

    def test_the_shape_is_literal(self) -> None:
        """Catches a rename of `strategy/current/arms/` made in both functions."""
        assert strategy_arms_prefix("r") == "strategy/current/arms/r/"

    def test_an_empty_slot_raises_rather_than_listing_every_slot(self) -> None:
        with pytest.raises(ValueError):
            strategy_arms_prefix("")


class TestStrategySlotsPrefix:
    """The S slot's portfolio parameters: one file per slot, not an arm directory."""

    @pytest.mark.parametrize("slot", ["s", "u"])
    def test_the_key_starts_with_the_prefix(self, slot: str) -> None:
        prefix = strategy_slots_prefix()
        assert strategy_slot_key(slot).startswith(prefix)

    def test_the_shape_is_literal(self) -> None:
        """Catches a rename of `strategy/current/slots/` made in both functions."""
        assert strategy_slot_key("s") == "strategy/current/slots/s.yaml"
        assert strategy_slots_prefix() == "strategy/current/slots/"

    def test_an_empty_slot_raises_rather_than_resolving_to_a_real_looking_key(self) -> None:
        with pytest.raises(ValueError):
            strategy_slot_key("")


class TestRunsPrefix:
    def test_the_key_starts_with_the_prefix(self) -> None:
        prefix = runs_prefix("report")
        assert manifest_key("report", FRIDAY.isoformat()).startswith(prefix)
        assert manifest_key("report", FRIDAY.isoformat(), discriminator="r").startswith(prefix)

    def test_the_shape_is_literal(self) -> None:
        """Catches a rename made to `runs_prefix` and `manifest_key` together."""
        assert runs_prefix("report") == "runs/report/"

    def test_an_empty_job_raises(self) -> None:
        with pytest.raises(ValueError):
            runs_prefix("")


class TestGatePrefix:
    """`crucible.gate.last_read` lists this prefix."""

    @pytest.mark.parametrize("gate", ["phase0", "phase1"])
    def test_the_key_starts_with_the_prefix(self, gate: str) -> None:
        prefix = gate_prefix(gate)
        assert gate_key(gate, FRIDAY.isoformat()).startswith(prefix)

    def test_the_shape_is_literal(self) -> None:
        """Catches a rename made to `gate_prefix` and `gate_key` together."""
        assert gate_prefix("phase0") == "gates/phase0/"

    def test_an_empty_gate_raises_rather_than_listing_every_gate(self) -> None:
        with pytest.raises(ValueError):
            gate_prefix("")


class TestMigrationAndHealKeys:
    """`migration_key` and `heal_key` name real store writes that no other test pins."""

    def test_the_shapes_are_literal(self) -> None:
        assert migration_key("2026-08-28", "run-42") == "migrations/2026-08-28/run-42.json"
        assert heal_key("2026-08-28", "run-42") == "heals/2026-08-28/run-42.json"

    def test_an_empty_run_id_raises_for_both(self) -> None:
        with pytest.raises(ValueError):
            migration_key("2026-08-28", "")
        with pytest.raises(ValueError):
            heal_key("2026-08-28", "")


class TestDriftKeys:
    def test_the_three_shapes_are_literal(self) -> None:
        assert drift_input_key("features", "2026-08-28") == "drift/2026-08-28/input_features.json"
        assert (
            drift_input_key("predictions", "2026-08-28")
            == "drift/2026-08-28/input_predictions.json"
        )
        assert drift_input_key("ic", "2026-08-28") == "drift/2026-08-28/input_ic.json"
        assert drift_metrics_key("2026-08-28") == "drift/2026-08-28/metrics.json"

    def test_drift_inputs_is_exhaustive_and_matches_the_key_function(self) -> None:
        assert DRIFT_INPUTS == ("features", "predictions", "ic")
        for name in DRIFT_INPUTS:
            assert drift_input_key(name, "2026-08-28")  # does not raise

    def test_an_unknown_drift_input_name_raises(self) -> None:
        """A typo in an input name must not create an orphaned key."""
        with pytest.raises(ValueError, match="unknown drift input"):
            drift_input_key("feature", "2026-08-28")


class TestAllIsSortedAndDeduplicated:
    """`crucible.keys.__all__` is kept by hand, and a merge conflict can leave it unsorted or
    duplicated.
    """

    def test_all_is_alphabetically_sorted(self) -> None:
        assert crucible_keys.__all__ == sorted(crucible_keys.__all__), (
            "crucible.keys.__all__ is out of alphabetical order — likely a merge "
            "conflict resolved by taking both sides in conflict order instead of "
            "re-sorting."
        )

    def test_all_has_no_duplicate_entries(self) -> None:
        seen: list[str] = []
        duplicates: list[str] = []
        for name in crucible_keys.__all__:
            (duplicates if name in seen else seen).append(name)
        assert not duplicates, f"crucible.keys.__all__ names {duplicates} more than once"

    def test_the_guards_actually_fire(self) -> None:
        """Both checks fail on mutated local lists."""
        unsorted = ["strategy_arm_key", "arm_key_segment", "champion_key"]
        assert unsorted != sorted(unsorted)

        duplicated = ["champion_key", "arm_key_segment", "champion_key"]
        seen: list[str] = []
        duplicates: list[str] = []
        for name in duplicated:
            (duplicates if name in seen else seen).append(name)
        assert duplicates == ["champion_key"]


class TestDriftHandlerKeyShape:
    """`drift_handler` reads the keys `crucible.keys` writes; a typo would report present inputs as
    absent.
    """

    def _compile_two_days(self, store: LocalStore) -> None:
        """Compile two feature days, so the feature row has a reference to drift from."""
        from conftest import sessions_ending, synthetic_frames

        from crucible.data import FramePriceSource
        from crucible.data.daily import run_daily
        from crucible.runner import run_job
        from crucible.slots import declared_benchmark_symbols

        frames = synthetic_frames(end=FRIDAY)
        benchmarks = synthetic_frames(
            end=FRIDAY, names=sorted(declared_benchmark_symbols()), seed=20260902
        )
        source = FramePriceSource({**frames, **benchmarks}, snapshot="frames:keys-test")
        for day in sessions_ending(FRIDAY, 2):
            run_job(
                "data.daily",
                lambda c: run_daily(
                    c,
                    point_in_time=UnavailablePointInTimeSource(
                        reason="synthetic fixture market carries no fundamentals"
                    ),
                    source=source,
                    expected_symbols=source.symbols(),
                ),
                store=store,
                trading_day=day,
            )

    def test_it_writes_its_inputs_and_output_under_the_keys_crucible_keys_declares(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path / "store")
        day = FRIDAY.isoformat()
        self._compile_two_days(store)

        drift_handler(argparse.Namespace(trading_day=FRIDAY, store=str(tmp_path / "store")))

        manifest = json.loads(store.get_bytes(manifest_key("drift", day)).decode("utf-8"))
        assert manifest["status"] == "ok", manifest.get("reason")
        for name in ("features", "predictions", "ic"):
            assert store.exists(drift_input_key(name, day)), name
        outputs = {o["key"] for o in manifest["outputs"]}
        assert {drift_input_key(n, day) for n in ("features", "predictions", "ic")} <= outputs
        assert store.exists(drift_metrics_key(day))
        records = json.loads(store.get_bytes(drift_metrics_key(day)).decode("utf-8"))
        assert len(records) == 3

    def test_an_absent_feature_layer_fails_the_manifest_rather_than_scoring_from_nothing(
        self, tmp_path
    ) -> None:
        from crucible.features import DEFAULT_FEATURE_VERSION
        from crucible.keys import features_key

        store = LocalStore(tmp_path / "store")
        day = FRIDAY.isoformat()

        # `run_job` writes the failed manifest and lets the exception propagate.
        with pytest.raises(FileNotFoundError, match="nothing to measure"):
            drift_handler(argparse.Namespace(trading_day=FRIDAY, store=str(tmp_path / "store")))

        manifest = json.loads(store.get_bytes(manifest_key("drift", day)).decode("utf-8"))
        assert manifest["status"] == "failed"
        assert features_key(DEFAULT_FEATURE_VERSION, day) in manifest["reason"]


class TestPredictionsPrefixesCannotCollide:
    """The trader's feed and the per-arm artifacts live under different prefixes.

    Under one prefix, a listing could take an arm's artifact for the day's feed.
    """

    def test_the_two_shapes_live_under_different_prefixes(self) -> None:
        day = "2026-08-28"
        feed = predictions_key(day)
        arm = arm_predictions_key("m:base:abc123", day)

        assert feed.startswith(PREDICTIONS_PREFIX)
        assert arm.startswith(ARM_PREDICTIONS_PREFIX)
        assert not arm.startswith(PREDICTIONS_PREFIX), (
            "the per-arm artifact is under `predictions/` again; a listing of "
            "that prefix now returns two shapes and every consumer must "
            "discriminate by path depth"
        )

    def test_a_listing_of_the_feed_prefix_cannot_return_an_arm_artifact(self) -> None:
        """Checked as a listing, which is how a consumer reads the prefix."""
        day = "2026-08-28"
        keys = [predictions_key(day)] + [
            arm_predictions_key(arm, day)
            for arm in ("m:base:abc123", "r:llm:deadbeef", "s:momentum:0001")
        ]
        under_feed = [k for k in keys if k.startswith(PREDICTIONS_PREFIX)]
        assert under_feed == [predictions_key(day)], (
            f"listing {PREDICTIONS_PREFIX!r} returned {under_feed}; it must "
            "return the champion's serving feed and nothing else"
        )

    def test_no_arm_id_can_make_the_two_builders_collide(self) -> None:
        """Includes an arm whose id looks like a trading day."""
        day = "2026-08-28"
        for arm_id in ("m:base:abc123", "2026-08-28", "m:2026-08-28:x", "a:b:c"):
            assert arm_predictions_key(arm_id, day) != predictions_key(day)

    def test_the_arm_segment_stays_invertible(self) -> None:
        """An `arm_id` that already contains the separator is refused."""
        arm_id = "m:base:abc123"
        key = arm_predictions_key(arm_id, "2026-08-28")
        segment = key.removeprefix(ARM_PREDICTIONS_PREFIX).split("/")[0]
        assert arm_id_from_segment(segment) == arm_id

        with pytest.raises(ValueError):
            arm_predictions_key("m~base~abc123", "2026-08-28")
