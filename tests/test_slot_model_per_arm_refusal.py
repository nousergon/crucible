"""An arm that cannot be produced refuses itself, not the whole slot.

The refused arm still names its missing input and is recorded as a metric on the manifest, and a
slot where nothing registers raises and pages. A dependency cycle and two recipes sharing a name
still refuse the whole slot, because they are faults of the graph, not of one arm.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from crucible.alerts import evaluate_failure
from crucible.manifest import read_manifest
from crucible.runner import run_job
from crucible.slots.inputs import (
    PER_ARM_REFUSALS,
    EmptyDesignMatrixError,
    InputCycleError,
    InputRefusal,
    SlotUnservableError,
    UnproducibleInputError,
)
from crucible.slots.model import (
    ARM_REFUSED_METRIC,
    SlotRecipes,
    design_panel,
    load_model_recipes,
)
from crucible.store import LocalStore

_LAYER = ("mom_21d_ratio", "vol_21d_ratio")

#: A fixed ordinary NYSE session.
FRIDAY = dt.date(2026, 8, 28)


def _write(directory: Path, name: str, *, features: str, inputs: tuple[str, ...] = ()) -> None:
    """A recipe file, written the way the private strategy tree writes one."""
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        "slot: m",
        f"name: {name}",
        "spec:",
        f"  features: {features}",
    ]
    if inputs:
        lines.append("  inputs:")
        lines += [f"    - {entry}" for entry in inputs]
    lines += [
        "  estimator: {kind: ridge, alpha: 1.0}",
        "  label_horizon_trading_days: 21",
        "  refit_cadence_trading_days: 5",
        "  training_window: {kind: expanding, min_trading_days: 504}",
        "  cpcv: {n_groups: 6, k_test: 2, embargo_trading_days: 2}",
        "registered_at: '2026-06-01'",
    ]
    (directory / f"{name}.yaml").write_text("\n".join(lines), encoding="utf-8")


def _mixed_slot(tmp_path: Path) -> Path:
    """One producible arm beside one that cannot be built."""
    arms = tmp_path / "arms"
    _write(arms, "residual_momentum_like", features="[mom_21d_ratio]")
    _write(
        arms,
        "sota_directional_combine_like",
        features="[vol_21d_ratio]",
        inputs=("predictions[gbm_directional]",),
    )
    return arms


class TestOneRefusedArmDoesNotTakeTheSlotDown:
    """The producible arms load even when a neighbour is refused."""

    def test_the_producible_arm_registers_while_its_sibling_is_refused(self, tmp_path) -> None:
        loaded = load_model_recipes(_mixed_slot(tmp_path), feature_columns=_LAYER)

        assert [r.name for r in loaded.registered] == ["residual_momentum_like"], (
            "the producible arm loads. Before I9955 the whole directory raised, so an arm "
            "with nothing wrong with it could not be graded because a SIBLING named a "
            "base model that does not exist until phase 5."
        )
        assert not loaded.unservable, "one arm registered, so the slot serves"

    def test_the_refusal_names_the_arm_and_the_exact_unresolvable_input(self, tmp_path) -> None:
        """A recorded refusal is as precise as the exception."""
        loaded = load_model_recipes(_mixed_slot(tmp_path), feature_columns=_LAYER)

        assert len(loaded.refused) == 1
        refusal = loaded.refused[0]
        assert refusal.arm == "sota_directional_combine_like"
        assert refusal.unresolvable == ("predictions[gbm_directional]",)
        assert "no recipe named ['gbm_directional']" in refusal.reason
        assert "does not register" in refusal.reason

    def test_a_refused_arm_is_absent_from_the_registered_set(self, tmp_path) -> None:
        """Reporting the refusal is not enough: the arm must not be handed on for grading."""
        loaded = load_model_recipes(_mixed_slot(tmp_path), feature_columns=_LAYER)
        assert "sota_directional_combine_like" not in {r.name for r in loaded.registered}

    def test_a_missing_feature_column_refuses_only_its_own_arm(self, tmp_path) -> None:
        """The same rule for `spec.features` naming a column the layer does not produce."""
        arms = tmp_path / "arms"
        _write(arms, "good", features="[mom_21d_ratio]")
        _write(arms, "bad", features="[mom_21d_ratio, gbm_directional_score_zscore]")

        loaded = load_model_recipes(arms, feature_columns=_LAYER)

        assert [r.name for r in loaded.registered] == ["good"]
        assert [r.arm for r in loaded.refused] == ["bad"]
        assert "gbm_directional_score_zscore" in loaded.refused[0].reason


class TestARefusedArmIsRecordedOnTheManifest:
    """Deliverable 2. A refusal that produces no record is the defect moved."""

    def test_each_refused_arm_produces_one_metric_naming_it_and_its_input(self, tmp_path) -> None:
        loaded = load_model_recipes(_mixed_slot(tmp_path), feature_columns=_LAYER)

        metrics = loaded.refusal_metrics(slot="m")

        assert len(metrics) == 1, "one row per refused arm — not one row for the slot"
        metric = metrics[0]
        assert metric["name"] == ARM_REFUSED_METRIC
        assert metric["status"] == "unservable", (
            "the arena's own first-class status (plan §7), forwarded verbatim rather than "
            "re-encoded into a second word that would drift from the first"
        )
        assert "sota_directional_combine_like" in metric["status_reason"]
        assert "predictions[gbm_directional]" in metric["status_reason"]
        assert metric["source_path"].endswith("sota_directional_combine_like.yaml")

    def test_a_slot_with_nothing_refused_emits_no_refusal_metric(self, tmp_path) -> None:
        """Rule 7 read the other way: a metric that always fires says nothing."""
        arms = tmp_path / "arms"
        _write(arms, "clean", features="[mom_21d_ratio]")
        assert load_model_recipes(arms, feature_columns=_LAYER).refusal_metrics() == []

    def test_the_metric_survives_the_run_manifest_schema_on_a_real_run(self, tmp_path) -> None:
        """Written by `run_job`, validated against the schema and read back from the store."""
        store = LocalStore(tmp_path)
        arms = _mixed_slot(tmp_path)

        def _fn(ctx):
            loaded = load_model_recipes(arms, feature_columns=_LAYER)
            for metric in loaded.refusal_metrics(slot="m"):
                ctx.record_metric(metric)
            return {"registered": [r.name for r in loaded.registered]}

        run_job(
            "experiment.run",
            _fn,
            store=store,
            trading_day=FRIDAY,
            now=dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC),
            run_mode="replay",
        )

        # `read_manifest` validates, so a metric row the schema would refuse fails here.
        manifest = read_manifest(store, "experiment.run", FRIDAY.isoformat())
        assert manifest["status"] == "ok", "one arm registered, so the slot served"
        rows = [m for m in manifest["metrics"] if m["name"] == ARM_REFUSED_METRIC]
        assert len(rows) == 1
        assert "sota_directional_combine_like" in rows[0]["status_reason"]
        assert "predictions[gbm_directional]" in rows[0]["status_reason"]


class TestASlotThatCanServeNothingIsUnservableAndPages:
    """An `unservable` slot pages through the ordinary failure condition: the raise writes a failed
    manifest.
    """

    def test_every_arm_refused_raises_slot_wide(self, tmp_path) -> None:
        arms = tmp_path / "arms"
        _write(arms, "one", features="[mom_21d_ratio]", inputs=("predictions[nowhere]",))
        _write(arms, "two", features="[nowhere_ratio]")

        with pytest.raises(SlotUnservableError) as excinfo:
            load_model_recipes(arms, feature_columns=_LAYER)

        message = str(excinfo.value)
        assert "unservable" in message
        assert {r.arm for r in excinfo.value.refusals} == {"one", "two"}
        assert "nowhere" in message and "nowhere_ratio" in message, (
            "the whole-slot refusal still names every arm and every unresolvable input"
        )

    def test_a_single_arm_slot_whose_only_arm_is_refused_still_raises(self, tmp_path) -> None:
        """The error subclasses `UnproducibleInputError`, so existing handlers keep working."""
        arms = tmp_path / "arms"
        _write(arms, "solo", features="[mom_21d_ratio]", inputs=("predictions[gbm_directional]",))
        with pytest.raises(UnproducibleInputError, match="gbm_directional"):
            load_model_recipes(arms, feature_columns=_LAYER)

    def test_the_unservable_slot_writes_a_failed_manifest_and_pages(self, tmp_path) -> None:
        """The whole path: the loader raises, `run_job` writes `status: failed`, `evaluate_failure`
        pages.
        """
        store = LocalStore(tmp_path)
        arms = tmp_path / "arms"
        _write(arms, "only", features="[mom_21d_ratio]", inputs=("predictions[gbm_directional]",))

        with pytest.raises(SlotUnservableError):
            run_job(
                "experiment.run",
                lambda ctx: load_model_recipes(arms, feature_columns=_LAYER),
                store=store,
                trading_day=FRIDAY,
                now=dt.datetime(2026, 8, 28, 21, 0, tzinfo=dt.UTC),
                run_mode="replay",
                transient_retry=False,
            )

        manifest = read_manifest(store, "experiment.run", FRIDAY.isoformat())
        assert manifest["status"] == "failed"
        assert "unservable" in manifest["reason"]
        assert "gbm_directional" in manifest["reason"]

        pages = evaluate_failure(store, now=dt.datetime(2026, 8, 28, 23, 0, tzinfo=dt.UTC))
        assert [p.job for p in pages] == ["experiment.run"], (
            "an unservable M slot pages. It does so through the FAILURE condition, which "
            "already exists — there are exactly two page conditions and this change adds "
            "none."
        )

    def test_an_empty_directory_is_not_unservable(self, tmp_path) -> None:
        """Otherwise a slot nobody has written an arm for would page."""
        arms = tmp_path / "arms"
        arms.mkdir()
        loaded = load_model_recipes(arms, feature_columns=_LAYER)
        assert loaded.registered == ()
        assert loaded.refused == ()
        assert not loaded.unservable


class TestWhatStaysSlotWide:
    """A cycle and an ambiguous name belong to the GRAPH, not to a member."""

    def test_a_genuine_cycle_still_refuses_the_whole_slot(self, tmp_path) -> None:
        """Refusing each arm separately would hide that they point at each other."""
        arms = tmp_path / "arms"
        _write(arms, "innocent", features="[mom_21d_ratio]")
        _write(arms, "alpha", features="[mom_21d_ratio]", inputs=("predictions[beta]",))
        _write(arms, "beta", features="[vol_21d_ratio]", inputs=("predictions[alpha]",))

        with pytest.raises(InputCycleError) as excinfo:
            load_model_recipes(arms, feature_columns=_LAYER)
        assert "alpha -> beta -> alpha" in str(excinfo.value)

    def test_a_cycle_is_reported_even_when_another_arm_is_unproducible(self, tmp_path) -> None:
        """The cycle check runs first: dropping refused arms could remove a real cycle from the
        graph.
        """
        arms = tmp_path / "arms"
        _write(arms, "alpha", features="[mom_21d_ratio]", inputs=("predictions[beta]",))
        _write(arms, "beta", features="[vol_21d_ratio]", inputs=("predictions[alpha]",))
        _write(arms, "unbuildable", features="[nowhere_ratio]")

        with pytest.raises(InputCycleError):
            load_model_recipes(arms, feature_columns=_LAYER)

    def test_two_recipes_sharing_a_name_still_refuse_the_whole_slot(self, tmp_path) -> None:
        """A `predictions[...]` reference would resolve to whichever file loaded last."""
        arms = tmp_path / "arms"
        _write(arms, "first", features="[mom_21d_ratio]")
        (arms / "second.yaml").write_text(
            (arms / "first.yaml").read_text(encoding="utf-8"), encoding="utf-8"
        )
        with pytest.raises(UnproducibleInputError, match="share the name"):
            load_model_recipes(arms, feature_columns=_LAYER)


class TestRefusalIsTransitive:
    """An arm stacking on a refused arm cannot be graded either."""

    def test_an_arm_stacking_on_a_refused_arm_is_refused_too(self, tmp_path) -> None:
        """`top` parses cleanly, but its base `middle` is refused, so it would register and fail at
        grading.
        """
        arms = tmp_path / "arms"
        _write(arms, "fine", features="[mom_21d_ratio]")
        _write(arms, "middle", features="[mom_21d_ratio]", inputs=("predictions[absent]",))
        _write(arms, "top", features="[vol_21d_ratio]", inputs=("predictions[middle]",))

        loaded = load_model_recipes(arms, feature_columns=_LAYER)

        assert [r.name for r in loaded.registered] == ["fine"]
        assert [r.arm for r in loaded.refused] == ["middle", "top"]
        assert loaded.refused[1].unresolvable == ("predictions[middle]",)
        assert "itself refused" in loaded.refused[1].reason


class TestTheRefusalValueRefusesToBeEmpty:
    """The record cannot be shaped so that it says nothing."""

    def test_a_refusal_naming_no_unresolvable_input_is_refused(self) -> None:
        with pytest.raises(ValueError, match="names no unresolvable input"):
            InputRefusal(arm="x", unresolvable=(), reason="because")

    def test_a_refusal_with_no_arm_is_refused(self) -> None:
        with pytest.raises(ValueError, match="does not name the arm"):
            InputRefusal(arm="  ", unresolvable=("predictions[y]",), reason="because")

    def test_an_arm_cannot_be_both_registered_and_refused(self) -> None:
        """A set saying both renders as healthy on whichever half is read first."""
        from tests.test_slot_model import _recipe

        with pytest.raises(ValueError, match="both registered and refused"):
            SlotRecipes(
                registered=(_recipe(),),
                refused=(
                    InputRefusal(
                        arm=_recipe().name, unresolvable=("predictions[y]",), reason="because"
                    ),
                ),
            )


class TestAnArmWithNoDesignMatrixIsRefusedByType:
    """An arm with no design column is refused with a typed error the slot loops catch per arm.

    Registration and the panel seam each refuse it, and each guard is tested on its own.
    """

    def test_registration_refuses_an_arm_that_declares_no_design_column(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path, "featureless", features="[]")
        with pytest.raises(ValueError, match="no design columns"):
            load_model_recipes(tmp_path, feature_columns=_LAYER)

    def test_the_panel_seam_refuses_it_again_and_by_TYPE(self, tmp_path: Path) -> None:
        """A bare `ValueError` here would end the run for every arm in the slot."""
        _write(tmp_path, "ok_arm", features=f"[{_LAYER[0]}]")
        recipe = load_model_recipes(tmp_path, feature_columns=_LAYER).registered[0]
        # `__post_init__` forbids this state, so bypass it to show the seam's own guard fires.
        object.__setattr__(recipe, "features", ())
        with pytest.raises(EmptyDesignMatrixError) as exc:
            design_panel(recipe, source=object(), trading_day="2026-08-28")
        assert exc.value.arm == "ok_arm"
        assert exc.value.unresolvable == ("spec.features", "spec.inputs")

    def test_the_type_is_in_the_set_both_slot_loops_absorb(self) -> None:
        """A typed error outside `PER_ARM_REFUSALS` would still fail the slot."""
        assert EmptyDesignMatrixError in PER_ARM_REFUSALS
