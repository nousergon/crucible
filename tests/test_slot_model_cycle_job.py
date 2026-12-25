"""The M cycle job: `experiment.run --slot m` and `experiment.grade --slot m`.

Every test drives the real path (feature layer, loader, `run_job`, manifest), because the claim
is about what a written `run.json` holds.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

import crucible.slots.model as model_slot
from crucible.calendar import is_trading_day
from crucible.cli import main as cli_main
from crucible.features import DEFAULT_FEATURE_VERSION
from crucible.keys import (
    arm_predictions_key,
    arm_register_key,
    cross_section_key,
    data_panel_key,
    manifest_key,
    shadow_key,
)
from crucible.promote import load_slot_inputs
from crucible.runner import run_job
from crucible.slots.cycle import NOT_YET_REGISTERED_METRIC
from crucible.slots.inputs import SlotUnservableError
from crucible.slots.model import (
    ARM_REFUSED_METRIC,
    CPCV_OOS_IC_METRIC,
    FEATURE_COMPLETENESS_METRIC,
    SERVABLE_AS_OF_PRECONDITION,
    SIGNED_TARGET_PRECONDITION,
    SLOT,
    UNSERVABLE_AS_OF_METRIC,
    UNSIGNED_TARGET_METRIC,
    FeatureLayerSource,
    FeaturePanel,
    ModelRecipe,
    RegisteredModelArm,
    SlotRecipes,
    SupersededArmUndeclaredError,
    _in_dependency_order,
    grade,
    load_model_recipes,
    produce,
    registration_specs,
)
from crucible.store import LocalStore

#: Real names from `crucible.features.CATALOG`, so registration is checked against production's.
BASE_COLUMN = "momentum_20d_zscore"
SECOND_COLUMN = "volatility_20d_ratio"

#: Enough sessions for a 10-session training window, a 2-session label horizon and settlement.
_START = dt.date(2026, 6, 1)
_SESSIONS = 60
#: Twelve names, because an M shadow selects `M_SELECTION_TOP_N` = 10 and the controls match that
#: count. With a smaller population the control would refuse, not the arm.
_NAMES = (
    "AAA",
    "BBB",
    "CCC",
    "DDD",
    "EEE",
    "FFF",
    "GGG",
    "HHH",
    "III",
    "JJJ",
    "KKK",
    "LLL",
)


def _sessions() -> tuple[str, ...]:
    """Real NYSE sessions from `crucible.calendar`, because a weekday can be a market holiday."""
    days: list[str] = []
    day = _START
    while len(days) < _SESSIONS:
        if is_trading_day(day):
            days.append(day.isoformat())
        day += dt.timedelta(days=1)
    return tuple(days)


SESSIONS = _sessions()
#: Deep enough to train on, and early enough to leave sessions unsettled.
RUN_DAY = SESSIONS[45]

#: The sessions that a stacked arm needs its base to have predicted: `min_trading_days +
#: label_horizon` rows, plus the anchor.
WARMUP = SESSIONS[32:46]

#: The last session that the whole slot produced for, so every arm has a panel and a settled shadow.
GRADE_DAY = SESSIONS[51]


@pytest.fixture
def store(tmp_path):
    """A real store carrying a real feature layer and a real price panel."""
    return _build_store(tmp_path)


@pytest.fixture
def stationary_store(tmp_path):
    """The same store over a constant-volatility random walk.

    In `store`, the variance of returns shrinks as prices rise, so a std estimated early is wrong
    later. A calibrated arm can stay eligible only on a label whose noise does not change.
    """
    return _build_store(tmp_path, stationary=True)


def _build_store(tmp_path, *, stationary: bool = False):
    import pandas as pd

    backing = LocalStore(tmp_path / "store")
    rng = np.random.default_rng(20260906)
    rows = []
    walk = np.zeros(len(_NAMES))
    for i, day in enumerate(SESSIONS):
        if stationary:
            walk = walk + rng.normal(0.0, 0.01, len(_NAMES))
            closes = 100.0 * np.exp(walk)
        else:
            closes = 100.0 + i * 0.5 + rng.normal(0.0, 1.0, len(_NAMES))
        frame = pd.DataFrame(
            {
                "ticker": list(_NAMES),
                "close_raw": closes,
                BASE_COLUMN: rng.normal(0.0, 1.0, len(_NAMES)),
                SECOND_COLUMN: rng.normal(1.0, 0.3, len(_NAMES)),
            }
        )
        backing.put_bytes(
            f"features/{DEFAULT_FEATURE_VERSION}/{day}.parquet", frame.to_parquet(index=False)
        )
        rows.extend(
            {"trading_day": dt.date.fromisoformat(day), "ticker": t, "close_raw": float(c)}
            for t, c in zip(_NAMES, closes, strict=True)
        )
    panel = pd.DataFrame(rows)
    for day in SESSIONS:
        backing.put_bytes(data_panel_key(day), panel.to_parquet(index=False))
    return backing


def _write_recipe(
    directory, name, *, features, inputs=(), supersedes=None, min_days=10, target=None
):
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["slot: m", f"name: {name}"]
    if supersedes:
        lines.append(f"supersedes: {supersedes}")
    lines += ["spec:", f"  features: [{', '.join(features)}]"]
    if inputs:
        lines.append("  inputs:")
        lines += [f"    - {entry}" for entry in inputs]
    lines += [
        "  estimator: {kind: ridge, alpha: 1.0}",
        "  label_horizon_trading_days: 2",
        "  refit_cadence_trading_days: 5",
        f"  training_window: {{kind: expanding, min_trading_days: {min_days}}}",
        "  cpcv: {n_groups: 4, k_test: 1, embargo_trading_days: 1}",
    ]
    if target is not None:
        lines.append(f"  target: {target}")
    lines += [
        f"registered_at: '{SESSIONS[0]}'",
    ]
    (directory / f"{name}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


class _Settings:
    """The two attributes the M job reads off `crucible.config.Settings`."""

    def __init__(self, strategy_dir=None):
        self.strategy_dir = strategy_dir


@pytest.fixture
def strategy(tmp_path):
    """`base`, `stacked` (which uses `predictions[base]`), and one refused arm.

    `refused_leg` names an input arm that this slot does not carry.
    """
    arms = tmp_path / "strategy" / "arms" / SLOT
    _write_recipe(arms, "base", features=[BASE_COLUMN])
    _write_recipe(arms, "stacked", features=[SECOND_COLUMN], inputs=["predictions[base]"])
    _write_recipe(arms, "refused_leg", features=[BASE_COLUMN], inputs=["predictions[nowhere]"])
    return _Settings(tmp_path / "strategy")


def _run_produce(store, settings, day=RUN_DAY, **kwargs):
    result: dict = {}
    ctx = run_job(
        "experiment.run",
        lambda c: result.update(produce(c, settings=settings, **kwargs)),
        store=store,
        trading_day=dt.date.fromisoformat(day),
        run_mode="replay",
        discriminator=SLOT,
    )
    return ctx, result


def _manifest(store, job, day):
    return json.loads(store.get_bytes(manifest_key(job, day, discriminator=SLOT)).decode("utf-8"))


def _warm_the_base(store, settings):
    """Run `base` alone over the sessions that the stacked arm's window covers.

    A stacked arm reads its base's prediction on every training row, so the base must run first.
    """
    for day in WARMUP:
        _run_produce(store, settings, day=day, arm_name="base")


class TestTheRefusalRowReachesARealManifest:
    """The tracker's closes-when, as a property of a written `run.json`."""

    def test_produce_writes_the_refusal_metric_on_its_own_manifest(self, store, strategy) -> None:
        _warm_the_base(store, strategy)
        _run_produce(store, strategy)
        document = _manifest(store, "experiment.run", RUN_DAY)
        rows = [m for m in document["metrics"] if m["name"] == ARM_REFUSED_METRIC]
        assert [r["status"] for r in rows] == ["unservable"]
        assert "refused_leg" in rows[0]["status_reason"]
        assert "predictions[nowhere]" in rows[0]["status_reason"]
        assert document["status"] == "ok", document["reason"]

    def test_the_refused_arm_produces_no_artifact_while_its_siblings_do(
        self, store, strategy
    ) -> None:
        """The blast radius, asserted rather than assumed: one refused arm
        must not take the two producible arms down with it."""
        _warm_the_base(store, strategy)
        _, result = _run_produce(store, strategy)
        assert [r["arm"] for r in result["refused"]] == ["refused_leg"]
        assert len(result["arms"]) == 2
        for arm_id in result["arms"]:
            assert store.exists(shadow_key(arm_id, RUN_DAY))
            assert store.exists(cross_section_key(arm_id, RUN_DAY))
            assert store.exists(arm_predictions_key(arm_id, RUN_DAY))

    def test_the_shadow_and_the_predictions_artifact_rank_the_same_session(
        self, store, strategy
    ) -> None:
        """One `predict_cross_section` call feeds both writes, so they cannot rank a day
        differently.
        """
        _warm_the_base(store, strategy)
        _, result = _run_produce(store, strategy)
        arm_id = result["arms"][0]
        shadow = json.loads(store.get_bytes(shadow_key(arm_id, RUN_DAY)).decode("utf-8"))
        predictions = json.loads(
            store.get_bytes(arm_predictions_key(arm_id, RUN_DAY)).decode("utf-8")
        )["predicted_alpha"]
        ranked = sorted(predictions.items(), key=lambda item: (-item[1], item[0]))
        assert shadow["selection"] == [t for t, _ in ranked[: len(shadow["selection"])]]
        assert shadow["population"] == sorted(predictions)


class TestTheUnservableSlotPagesEndToEnd:
    """Deliverable 2: the whole-slot refusal reaches a `failed` manifest and
    the existing failure page — by running, not by construction."""

    def test_every_arm_refused_fails_the_run_after_recording_every_row(
        self, store, tmp_path
    ) -> None:
        from crucible.alerts import evaluate_failure

        arms = tmp_path / "only-refused" / "arms" / SLOT
        _write_recipe(arms, "leg_a", features=[BASE_COLUMN], inputs=["predictions[nowhere]"])
        _write_recipe(arms, "leg_b", features=[SECOND_COLUMN], inputs=["predictions[elsewhere]"])
        with pytest.raises(SlotUnservableError):
            _run_produce(store, _Settings(tmp_path / "only-refused"))
        document = _manifest(store, "experiment.run", RUN_DAY)
        assert document["status"] == "failed"
        rows = sorted(
            m["status_reason"] for m in document["metrics"] if m["name"] == ARM_REFUSED_METRIC
        )
        assert len(rows) == 2, "the whole-slot case must still name every arm"
        assert any("leg_a" in r for r in rows) and any("leg_b" in r for r in rows)
        pages = evaluate_failure(store, now=dt.datetime.fromisoformat(f"{RUN_DAY}T23:00:00+00:00"))
        assert [p.job for p in pages] == ["experiment.run"], (
            "an unservable slot must page through the ordinary failed-manifest "
            "condition — no third page condition, ever"
        )


class TestRegistrationCarriesADeclaredLineage:
    """A recipe can supersede a sibling that is refused and so has no register row."""

    def _loaded(self, tmp_path, *, supersedes):
        arms = tmp_path / "lineage" / "arms" / SLOT
        _write_recipe(arms, "parent", features=[BASE_COLUMN], inputs=["predictions[nowhere]"])
        _write_recipe(arms, "child", features=[BASE_COLUMN], supersedes=supersedes)
        return load_model_recipes(arms)

    def test_a_refused_parent_is_provenance_not_a_register_link(self, tmp_path) -> None:
        loaded = self._loaded(tmp_path, supersedes="m:parent:0123456789ab")
        specs = registration_specs(loaded)
        child = next(s for s in specs if s.name == "child")
        assert child.supersedes is None, "a refused parent has no row to link to"
        assert "m:parent:0123456789ab" in child.notes

    def test_the_registration_actually_succeeds_with_a_refused_parent(
        self, store, tmp_path
    ) -> None:
        """The measured failure, made to pass. Before this the whole slot
        raised `ValueError: ... which is not in the register`."""
        arms = tmp_path / "lineage" / "arms" / SLOT
        _write_recipe(arms, "parent", features=[BASE_COLUMN], inputs=["predictions[nowhere]"])
        _write_recipe(arms, "child", features=[BASE_COLUMN], supersedes="m:parent:0123456789ab")
        _run_produce(store, _Settings(tmp_path / "lineage"))
        register = store.get_bytes(arm_register_key(SLOT)).decode("utf-8")
        assert "child" in register

    def test_a_parent_the_slot_never_declared_still_raises(self, tmp_path) -> None:
        """The guard, made to fire. Moving the check from REGISTERED to
        DECLARED must not have removed it."""
        loaded = self._loaded(tmp_path, supersedes="m:typo:0123456789ab")
        with pytest.raises(SupersededArmUndeclaredError, match="typo"):
            registration_specs(loaded)


class TestBaseArmsProduceBeforeTheArmsThatStackOnThem:
    def test_the_stacked_arm_reads_a_prediction_written_this_cycle(self, store, strategy) -> None:
        """In file-name order the stack could run before `base` has written today's prediction."""
        _warm_the_base(store, strategy)
        _, result = _run_produce(store, strategy)
        assert len(result["arms"]) == 2
        base_id = next(a for a in result["arms"] if ":base:" in a)
        assert result["arms"].index(base_id) == 0

    def test_the_order_is_derived_and_not_alphabetical(self, tmp_path) -> None:
        """A detector for the ordering itself: `zzz` is the base, so an
        alphabetical order would produce it last and refuse `aaa`."""
        arms = tmp_path / "order" / "arms" / SLOT
        _write_recipe(arms, "zzz", features=[BASE_COLUMN])
        _write_recipe(arms, "aaa", features=[SECOND_COLUMN], inputs=["predictions[zzz]"])
        specs = registration_specs(load_model_recipes(arms))
        assert [s.name for s in _in_dependency_order(specs)] == ["zzz", "aaa"]
        assert sorted(s.name for s in specs) == ["aaa", "zzz"], "the input was not pre-sorted"


class TestTheLoaderReadsTheStoreAsWellAsACheckout:
    """Blocker 3 of the tracker's 2026-09-04 re-scope: the loader took a
    filesystem path and nothing else, and a spot box has no checkout."""

    def test_recipes_load_from_the_synced_strategy_tree(self, store, tmp_path) -> None:
        arms = tmp_path / "checkout" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        store.put_bytes(
            f"strategy/current/arms/{SLOT}/base.yaml", (arms / "base.yaml").read_bytes()
        )
        loaded = load_model_recipes(store=store)
        assert [r.name for r in loaded.registered] == ["base"]
        assert loaded.registered[0].source_key == f"strategy/current/arms/{SLOT}/base.yaml"

    def test_the_job_reads_the_store_when_no_checkout_is_configured(self, store, tmp_path) -> None:
        arms = tmp_path / "checkout" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        store.put_bytes(
            f"strategy/current/arms/{SLOT}/base.yaml", (arms / "base.yaml").read_bytes()
        )
        _, result = _run_produce(store, _Settings(None))
        assert len(result["arms"]) == 1

    @pytest.mark.parametrize(("directory", "store_arg"), [(None, None), ("some/dir", "a store")])
    def test_neither_source_and_both_sources_are_both_refused(self, directory, store_arg) -> None:
        """Neither is a caller that resolved no source and would register
        nothing; both is two trees that can disagree."""
        with pytest.raises(ValueError, match="EITHER a checkout"):
            load_model_recipes(directory, store=store_arg)


class TestGradeRunsTheSharedEngine:
    """M is graded by `crucible.slots.cycle.run_grade`, not by a second copy of the grader.

    `load_arm_specs` refuses slot `m` by name, so the specs are supplied.
    """

    def _produce_a_series(self, store, strategy):
        _warm_the_base(store, strategy)
        for day in SESSIONS[46:52]:
            _run_produce(store, strategy, day=day)

    def _grade(self, store, strategy, day):
        result: dict = {}
        ctx = run_job(
            "experiment.grade",
            lambda c: result.update(grade(c, settings=strategy)),
            store=store,
            trading_day=dt.date.fromisoformat(day),
            run_mode="replay",
            discriminator=SLOT,
        )
        return ctx, result

    def test_a_cycle_is_written_and_the_cpcv_ic_reaches_the_manifest(
        self, store, strategy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original_fold_ic = model_slot._fold_ic
        calls = 0

        def refuse_one_combination(
            panel: FeaturePanel,
            recipe: ModelRecipe,
            train_idx: np.ndarray,
            test_idx: np.ndarray,
        ) -> float | None:
            nonlocal calls
            calls += 1
            if calls == 1:
                return None
            return original_fold_ic(panel, recipe, train_idx, test_idx)

        monkeypatch.setattr(model_slot, "_fold_ic", refuse_one_combination)
        for recipe_path in (strategy.strategy_dir / "arms" / SLOT).glob("*.yaml"):
            recipe_path.write_text(
                recipe_path.read_text(encoding="utf-8").replace(
                    "cpcv: {n_groups: 4, k_test: 1, embargo_trading_days: 1}",
                    "cpcv: {n_groups: 6, k_test: 2, embargo_trading_days: 1}",
                ),
                encoding="utf-8",
            )
        self._produce_a_series(store, strategy)
        _, result = self._grade(store, strategy, GRADE_DAY)
        assert result["arena_cycle_key"]
        assert store.exists(result["arena_cycle_key"])
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        assert document["status"] == "ok", document["reason"]
        cpcv = [m for m in document["metrics"] if m["name"] == CPCV_OOS_IC_METRIC]
        assert len(cpcv) == 2, "one out-of-sample IC row per registered arm"
        assert {m["horizon_trading_days"] for m in cpcv} == {2}
        recovered = [m for m in cpcv if "14 of 15 combination(s) fitted" in m["status_reason"]]
        assert len(recovered) == 1
        assert recovered[0]["status"] == "OK"
        assert isinstance(recovered[0]["value"], float)
        recovered_arm = recovered[0]["status_reason"].split("'")[1]
        recovered_grade = next(
            grade for arm, grade in result["model_grades"].items() if f":{recovered_arm}:" in arm
        )
        assert isinstance(recovered_grade["cpcv_mean_ic"], float)
        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        assert recovered_arm in json.dumps(cycle), "the recovered arm still carries a cycle figure"

    def test_the_refusal_row_reaches_the_grade_manifest_too(self, store, strategy) -> None:
        """A slot that became unservable between produce and grade must page
        from whichever job ran."""
        self._produce_a_series(store, strategy)
        self._grade(store, strategy, GRADE_DAY)
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        assert any(m["name"] == ARM_REFUSED_METRIC for m in document["metrics"])

    def test_the_veto_reaches_a_real_verdict_on_a_replayed_cycle(self, store, strategy) -> None:
        """The unstacked arm reaches a real verdict. Only the stacked arm, whose base has too short
        a history, reads `insufficient`.

        The features have no edge, so the verdict is `veto`. `tests/test_slot_model.py` covers
        `pass`.
        """
        self._produce_a_series(store, strategy)
        _, result = self._grade(store, strategy, GRADE_DAY)
        grades = result["model_grades"]
        unstacked = next(g for arm, g in grades.items() if ":base:" in arm)
        stacked = next(g for arm, g in grades.items() if ":stacked:" in arm)

        assert unstacked["veto"] == "veto"
        assert unstacked["settled_n"] >= 30
        assert unstacked["settled_first"] and unstacked["settled_last"]
        assert set(unstacked["veto_metrics"]) >= {
            "alpha_stdev",
            "stdev_p_up",
            "n_high_confidence",
            "model_hit_rate_30d",
        }
        assert "veto_window_reason" not in unstacked

        assert stacked["veto"] == "insufficient"
        assert "settled out-of-sample decision date(s)" in stacked["veto_window_reason"]

        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        assert "behavioural_veto" in json.dumps(cycle)

    def test_the_cycle_reports_whether_the_veto_could_be_read_at_all(self, store, strategy) -> None:
        """`serving_veto_window`: `insufficient` has a temporary cause now, and
        a cycle that did not say which would make the fix look like the gap."""
        from crucible.slots.model import DEAD_SLOT_METRIC, SERVING_VETO_WINDOW_METRIC

        self._produce_a_series(store, strategy)
        self._grade(store, strategy, GRADE_DAY)
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        rows = [m for m in document["metrics"] if m["name"] == SERVING_VETO_WINDOW_METRIC]
        assert len(rows) == 1
        assert rows[0]["status"] == "OK"
        assert rows[0]["value"] == 1.0
        # And the permanent finding is GONE, because the producers exist.
        assert not [m for m in document["metrics"] if m["name"] == DEAD_SLOT_METRIC]

    def test_the_control_exclusion_survives_a_caller_supplied_precondition(
        self, store, strategy
    ) -> None:
        """§10.1 is the harness's rule, not a slot's: a caller able to
        displace it is a look-ahead arm one dict key away from the pointer."""
        self._produce_a_series(store, strategy)
        _, result = self._grade(store, strategy, GRADE_DAY)
        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        assert "not_a_control_arm" in json.dumps(cycle)
        assert not [a for a in result["promotable_arms"] if "control" in a]


class TestAnArmWithNoCrossSectionForTheDayCannotTakeThePointer:
    """An arm that wrote no predictions for the graded day must not be promoted on its long history.
    The stacked arm's cross-section is removed after a real produce run.
    """

    def _graded(self, store, strategy, *, remove_stacked: bool):
        runner = TestGradeRunsTheSharedEngine()
        runner._produce_a_series(store, strategy)
        register = store.get_bytes(arm_register_key(SLOT)).decode("utf-8")
        stacked = next(
            json.loads(line)["arm_id"]
            for line in register.splitlines()
            if line.strip() and ":stacked:" in line
        )
        if remove_stacked:
            (store.root / arm_predictions_key(stacked, GRADE_DAY)).unlink()
        _, result = runner._grade(store, strategy, GRADE_DAY)
        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        rows = [
            m
            for m in _manifest(store, "experiment.grade", GRADE_DAY)["metrics"]
            if m["name"] == UNSERVABLE_AS_OF_METRIC
        ]
        return stacked, result, cycle, rows

    def test_the_arm_is_barred_by_name_in_the_decision_and_on_the_manifest(
        self, store, strategy
    ) -> None:
        stacked, result, cycle, rows = self._graded(store, strategy, remove_stacked=True)

        checks = cycle["decision"]["ineligible"][stacked]
        servable = [c for c in checks if c["name"] == SERVABLE_AS_OF_PRECONDITION]
        assert len(servable) == 1 and not servable[0]["passed"]
        assert arm_predictions_key(stacked, GRADE_DAY) in servable[0]["reason"]

        assert list(result["unservable_as_of"]) == [stacked]
        assert len(rows) == 1
        assert rows[0]["value"] == 1.0
        assert rows[0]["status"] == "OK", "a barred challenger is a pointer fact, not a fault"
        assert stacked in rows[0]["status_reason"]

    def test_an_arm_that_served_the_day_is_not_barred_and_the_zero_is_filed(
        self, store, strategy
    ) -> None:
        stacked, result, cycle, rows = self._graded(store, strategy, remove_stacked=False)
        for checks in cycle["decision"]["ineligible"].values():
            assert not [
                c for c in checks if c["name"] == SERVABLE_AS_OF_PRECONDITION and not c["passed"]
            ]
        assert result["unservable_as_of"] == {}
        assert [r["value"] for r in rows] == [0.0]
        assert not [a for a in result["model_grades"] if "control" in a]
        assert result["model_grades"][stacked]["servable_as_of"] is True


class TestAnUnsignedArmIsGradedButCannotTakeThePointer:
    """An arm fitted to `abs_forward_return` predicts size, not direction.

    It is still graded, but the decision names it ineligible. Otherwise it could win on evidence
    and fail the whole promote stage.
    """

    def _graded(self, store, tmp_path):
        arms = tmp_path / "strategy" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        _write_recipe(arms, "vol_head", features=[SECOND_COLUMN], target="abs_forward_return")
        settings = _Settings(tmp_path / "strategy")
        runner = TestGradeRunsTheSharedEngine()
        for day in (*WARMUP, *SESSIONS[46:52]):
            _run_produce(store, settings, day=day)
        _, result = runner._grade(store, settings, GRADE_DAY)
        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        rows = [
            m
            for m in _manifest(store, "experiment.grade", GRADE_DAY)["metrics"]
            if m["name"] == UNSIGNED_TARGET_METRIC
        ]
        head = next(arm for arm in result["model_grades"] if ":vol_head:" in arm)
        base = next(arm for arm in result["model_grades"] if ":base:" in arm)
        return head, base, result, cycle, rows

    def test_the_head_still_has_a_grade_row(self, store, tmp_path) -> None:
        head, _, result, _, _ = self._graded(store, tmp_path)
        graded = result["model_grades"][head]
        assert graded["oos_n"] > 0, "an unsigned head is a research arm and is still scored"
        assert graded[SIGNED_TARGET_PRECONDITION] is False

    def test_the_head_is_barred_by_name_in_the_decision_and_on_the_manifest(
        self, store, tmp_path
    ) -> None:
        head, base, result, cycle, rows = self._graded(store, tmp_path)

        checks = cycle["decision"]["ineligible"][head]
        signed = [c for c in checks if c["name"] == SIGNED_TARGET_PRECONDITION]
        assert len(signed) == 1 and not signed[0]["passed"]
        assert "abs_forward_return" in signed[0]["reason"]
        assert cycle["decision"]["champion"] != head

        assert list(result["unsigned_target"]) == [head]
        assert result["model_grades"][base][SIGNED_TARGET_PRECONDITION] is True
        for arm, others in cycle["decision"]["ineligible"].items():
            if arm != head:
                assert not [
                    c for c in others if c["name"] == SIGNED_TARGET_PRECONDITION and not c["passed"]
                ]
        assert len(rows) == 1
        assert rows[0]["value"] == 1.0
        assert rows[0]["status"] == "OK", "a barred challenger is a pointer fact, not a fault"
        assert head in rows[0]["status_reason"]

    def test_a_signed_slot_files_the_zero(self, store, strategy) -> None:
        runner = TestGradeRunsTheSharedEngine()
        runner._produce_a_series(store, strategy)
        _, result = runner._grade(store, strategy, GRADE_DAY)
        rows = [
            m
            for m in _manifest(store, "experiment.grade", GRADE_DAY)["metrics"]
            if m["name"] == UNSIGNED_TARGET_METRIC
        ]
        assert result["unsigned_target"] == {}
        assert [r["value"] for r in rows] == [0.0]


class TestAMiscalibratedStdIsIneligibleToServe:
    """A miscalibrated std bars an arm from the pointer. The veto is forced to `pass` so that
    calibration is the only gate under test.
    """

    def _graded(self, store, strategy, monkeypatch, *, shrink: float):
        from crucible.slots import model as model_module
        from crucible.slots.model import PredictiveStd, VetoResult

        monkeypatch.setattr(
            model_module,
            "evaluate_behavioural_veto",
            lambda *a, **k: VetoResult("pass"),
        )
        if shrink != 1.0:
            original = model_module.FittedEstimator.predict_std

            def shrunk(self, matrix):
                std = original(self, matrix)
                return PredictiveStd(method=std.method, note=std.note, total=std.total / shrink)

            monkeypatch.setattr(model_module.FittedEstimator, "predict_std", shrunk)
        runner = TestGradeRunsTheSharedEngine()
        runner._produce_a_series(store, strategy)
        _, result = runner._grade(store, strategy, GRADE_DAY)
        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        base = next(arm for arm in result["model_grades"] if ":base:" in arm)
        return result, json.dumps(cycle), base

    def test_a_calibrated_arm_stays_eligible(self, stationary_store, strategy, monkeypatch) -> None:
        result, cycle, base = self._graded(stationary_store, strategy, monkeypatch, shrink=1.0)
        reading = result["model_grades"][base]["uncertainty_calibration"]
        assert reading["status"] == "pass", reading["reason"]
        assert base not in json.loads(cycle)["decision"]["ineligible"], (
            "a calibrated arm whose veto passed must stay eligible to serve"
        )

    def test_a_std_shrunk_three_fold_bars_the_arm_from_the_pointer(
        self, stationary_store, strategy, monkeypatch
    ) -> None:
        from crucible.slots.model import UNCERTAINTY_CALIBRATION_METRIC

        store = stationary_store
        result, cycle, base = self._graded(store, strategy, monkeypatch, shrink=3.0)
        reading = result["model_grades"][base]["uncertainty_calibration"]
        assert reading["status"] == "fail"
        assert reading["z_var"] > reading["z_var_band"][1]

        ineligible = json.loads(cycle)["decision"]["ineligible"]
        assert base in ineligible, "a miscalibrated arm must be ineligible to serve"
        failed = [p for p in ineligible[base] if not p["passed"]]
        assert [p["name"] for p in failed] == ["uncertainty_calibration"]
        assert "OVERCONFIDENT" in failed[0]["reason"]

        rows = [
            m
            for m in _manifest(store, "experiment.grade", GRADE_DAY)["metrics"]
            if m["name"] == UNCERTAINTY_CALIBRATION_METRIC
            and base.split(":")[1] in m["status_reason"]
        ]
        assert [r["status"] for r in rows] == ["FAIL"]


class TestTheOutOfSampleClockStartsOnASession:
    def test_a_recipe_registered_on_a_non_session_is_refused(self) -> None:
        """`ModelRecipe` checks only that the field is an ISO date, and the clock counts sessions
        from it.
        """
        from crucible.calendar import NonTradingDayKeyError
        from crucible.slots.model import CPCVSpec, EstimatorSpec, TrainingWindowSpec

        recipe = ModelRecipe(
            name="saturday",
            features=(BASE_COLUMN,),
            estimator=EstimatorSpec(kind="ridge"),
            label_horizon_trading_days=2,
            refit_cadence_trading_days=5,
            training_window=TrainingWindowSpec(min_trading_days=10),
            cpcv=CPCVSpec(n_groups=4, k_test=1, embargo_trading_days=1),
            registered_at="2026-08-29",
        )
        with pytest.raises(NonTradingDayKeyError):
            RegisteredModelArm(recipe)


class TestTheIdIsTheRecipesOwn:
    def test_the_adapter_never_re_derives_an_arm_id(self, tmp_path) -> None:
        """Hashing a `ModelRecipe` again as an `ArmSpec` would give one arm two identities."""
        arms = tmp_path / "id" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        loaded = load_model_recipes(arms)
        spec = registration_specs(loaded)[0]
        assert spec.arm_id == loaded.registered[0].arm_id
        assert spec.spec == loaded.registered[0].spec


class TestExperimentNewRegistersTheMSlot:
    def test_the_command_no_longer_refuses_m_by_name(self, store, strategy, capsys) -> None:
        """`experiment.new --slot m` must not reach `load_arm_specs`, which would fail on a missing
        `ranker`.
        """
        import argparse

        from crucible.track_a import _recipes_for_registration

        specs = _recipes_for_registration(
            SLOT, config=argparse.Namespace(strategy_dir=strategy.strategy_dir), store=store
        )
        assert sorted(s.name for s in specs) == ["base", "stacked"]
        assert "refused_leg" in capsys.readouterr().out

    def test_load_arm_specs_still_refuses_s_by_name(self, store) -> None:
        """Tested on the loader itself, because no caller reaches this refusal for `s`."""
        from crucible.slots.arms import ForeignRecipeSchemaError, load_arm_specs

        with pytest.raises(ForeignRecipeSchemaError):
            load_arm_specs("s", store=store, strategy_dir=None)


class TestRefusalMetricsAreRecordedBeforeAnyFittingWork:
    def test_a_run_that_raises_later_still_carries_every_refusal(self, store, tmp_path) -> None:
        """Refusals are recorded before any fitting. Here the fit is impossible, because the window
        exceeds the sessions, and the failed manifest still has the row.
        """
        arms = tmp_path / "deep" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN], min_days=5000)
        _write_recipe(arms, "refused_leg", features=[BASE_COLUMN], inputs=["predictions[gone]"])
        with pytest.raises(Exception, match="min_trading_days"):
            _run_produce(store, _Settings(tmp_path / "deep"))
        document = _manifest(store, "experiment.run", RUN_DAY)
        assert document["status"] == "failed"
        assert [m["name"] for m in document["metrics"]] == [ARM_REFUSED_METRIC]


class TestTheSlotRecipesRefusalMetricNamesTheSlot:
    def test_the_two_metric_names_are_one_literal(self) -> None:
        """`crucible.slots.cycle` restates the name, because importing it would pull the fitting
        stack onto the U and R path.
        """
        from crucible.slots.cycle import ARM_REFUSED_METRIC as CYCLE_NAME

        assert CYCLE_NAME == ARM_REFUSED_METRIC

    def test_an_empty_slot_is_absence_and_not_unservable(self) -> None:
        """An empty slot refuses nothing. `crucible.alerts` already covers its absence."""
        assert SlotRecipes(registered=()).unservable is False


class TestAStackedArmWaitsForItsBaseWithoutTakingTheSlotDown:
    """A stacked arm always refuses during its base's first `min_trading_days` cycles. That must
    cost only the arm, not the slot.
    """

    def test_a_cold_slot_produces_its_base_and_refuses_the_stack_by_name(
        self, store, strategy
    ) -> None:
        _, result = _run_produce(store, strategy)
        assert [a.split(":")[1] for a in result["arms"]] == ["base"]
        document = _manifest(store, "experiment.run", RUN_DAY)
        assert document["status"] == "ok", document["reason"]
        rows = [m for m in document["metrics"] if m["name"] == ARM_REFUSED_METRIC]
        assert {r["status"] for r in rows} == {"unservable"}
        waiting = [r for r in rows if "arm 'stacked' is refused" in r["status_reason"]]
        assert len(waiting) == 1
        assert "predictions[base]" in waiting[0]["status_reason"]
        assert "no predictions artifact" in waiting[0]["status_reason"]

    def test_a_slot_of_nothing_but_waiting_stacks_is_unservable_and_pages(
        self, store, tmp_path
    ) -> None:
        """`ok` would be a lie: a slot that produced no cross-section did not
        have nothing to do."""
        arms = tmp_path / "cold" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        _write_recipe(arms, "only", features=[SECOND_COLUMN], inputs=["predictions[base]"])
        with pytest.raises(SlotUnservableError):
            _run_produce(store, _Settings(tmp_path / "cold"), arm_name="only")
        document = _manifest(store, "experiment.run", RUN_DAY)
        assert document["status"] == "failed"
        assert [m["name"] for m in document["metrics"]] == [ARM_REFUSED_METRIC]

    def test_the_grade_job_refuses_the_waiting_stack_the_same_way(self, store, strategy) -> None:
        """Same condition, same row, on the other job — and the cycle still
        runs for the arms that do have a panel."""
        for day in SESSIONS[15:21]:
            _run_produce(store, strategy, day=day)
        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(grade(c, settings=strategy)),
            store=store,
            trading_day=dt.date.fromisoformat(GRADE_DAY),
            run_mode="replay",
            discriminator=SLOT,
        )
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        assert document["status"] == "ok", document["reason"]
        waiting = [
            m
            for m in document["metrics"]
            if m["name"] == ARM_REFUSED_METRIC and "arm 'stacked' is refused" in m["status_reason"]
        ]
        assert len(waiting) == 1
        assert list(result["model_grades"]) == [
            a for a in result["model_grades"] if ":base:" in a
        ], "an arm with no panel has no CPCV reading and no precondition to evaluate"

    def test_a_defective_feature_layer_is_still_slot_wide(self, store, tmp_path) -> None:
        """What the swallow does NOT absorb. A training window the layer
        cannot supply fails the whole slot, exactly as plan §4.4 requires."""
        from nousergon_lib.arena.engine import TrainingIntegrityError

        arms = tmp_path / "deep" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN], min_days=5000)
        with pytest.raises(TrainingIntegrityError, match="min_trading_days"):
            _run_produce(store, _Settings(tmp_path / "deep"))


class TestTheIncumbentsMetricsComeFromThePointer:
    """`_baseline_serving_metrics` returns the champion's own cross-section, or `{}`.

    Its second value says whether a champion exists. Without one the dispersion rules are
    `inapplicable`. With one that has no cross-section they are `uncomputable`.
    """

    def _grade_at(self, store, strategy, day):
        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(grade(c, settings=strategy)),
            store=store,
            trading_day=dt.date.fromisoformat(day),
            run_mode="replay",
            discriminator=SLOT,
        )
        return result

    def test_a_champion_pointer_supplies_the_dispersion_denominator(self, store, strategy) -> None:
        """A champion not graded this cycle supplies only its `alpha_stdev`, so the veto is
        `insufficient`.
        """
        from crucible.keys import champion_key
        from crucible.slots.model import _baseline_serving_metrics, _champion_arm

        _warm_the_base(store, strategy)
        for day in SESSIONS[46:52]:
            _run_produce(store, strategy, day=day)
        register = store.get_bytes(arm_register_key(SLOT)).decode("utf-8")
        champion = next(
            json.loads(line)["arm_id"]
            for line in register.splitlines()
            if line.strip() and ":base:" in line
        )
        store.put_bytes(champion_key(SLOT), json.dumps({"arm_id": champion}).encode("utf-8"))
        assert _champion_arm(store) == champion
        metrics, has_incumbent = _baseline_serving_metrics(
            store, champion=champion, candidates={}, as_of=GRADE_DAY
        )
        assert has_incumbent
        assert set(metrics) == {"alpha_stdev"}
        assert metrics["alpha_stdev"] > 0.0

    def test_a_champion_graded_this_cycle_supplies_its_own_in_cycle_row(self, store) -> None:
        """Both sides of the ratio come from the same producer over the same window."""
        from crucible.slots.model import _baseline_serving_metrics

        row = {"alpha_stdev": 0.02, "stdev_p_up": 0.05}
        metrics, has_incumbent = _baseline_serving_metrics(
            store,
            champion="m:base:0123456789ab",
            candidates={"m:base:0123456789ab": row},
            as_of=GRADE_DAY,
        )
        assert has_incumbent
        assert metrics == row

    def test_a_pointer_to_an_arm_that_did_not_predict_today_supplies_nothing(
        self, store, strategy
    ) -> None:
        """A stale figure could let a collapsed candidate pass.

        `has_incumbent` stays true, or the candidate would skip the dispersion rules.
        """
        from crucible.keys import champion_key
        from crucible.slots.model import _baseline_serving_metrics

        store.put_bytes(
            champion_key(SLOT), json.dumps({"arm_id": "m:absent:0123456789ab"}).encode("utf-8")
        )
        assert _baseline_serving_metrics(
            store, champion="m:absent:0123456789ab", candidates={}, as_of=GRADE_DAY
        ) == ({}, True)

    def test_a_champion_document_with_no_pointer_supplies_nothing(self, store) -> None:
        from crucible.keys import champion_key
        from crucible.slots.model import _baseline_serving_metrics, _champion_arm

        store.put_bytes(champion_key(SLOT), json.dumps({"arm_id": ""}).encode("utf-8"))
        assert _champion_arm(store) is None
        assert _baseline_serving_metrics(store, champion=None, candidates={}, as_of=GRADE_DAY) == (
            {},
            False,
        )


class TestAnUnmeasurableCpcvCarriesNoNumber:
    def test_the_row_omits_value_and_unit_rather_than_reporting_a_zero(
        self, store, tmp_path
    ) -> None:
        """A number beside `unmeasurable` would read as a measurement that nobody made."""
        arms = tmp_path / "thin" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        settings = _Settings(tmp_path / "thin")
        for day in SESSIONS[15:21]:
            _run_produce(store, settings, day=day)
        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(grade(c, settings=settings)),
            store=store,
            trading_day=dt.date.fromisoformat(GRADE_DAY),
            run_mode="replay",
            discriminator=SLOT,
        )
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        rows = [m for m in document["metrics"] if m["name"] == CPCV_OOS_IC_METRIC]
        assert len(rows) == 1
        row = rows[0]
        if row["status"] == "unmeasurable":
            assert "value" not in row and "unit" not in row
            assert (
                result["model_grades"][next(iter(result["model_grades"]))]["cpcv_mean_ic"] is None
            )
        else:
            assert row["unit"] == "rank_ic" and isinstance(row["value"], float)


class TestTheProduceJobServesTheTrader:
    """`experiment.run --slot m` also writes `predictions/{trading_day}.json` for the trader.

    The manifest must tell "no feed is owed" from "a feed is owed and absent".
    """

    def _seat_champion(self, store, arm_id, *, day, status="ok"):
        import json as _json

        from crucible.champion import ChampionPointer, read_champion_etag, write_champion

        manifest_key_ = f"runs/promote/{day}/run.json"
        pointer = ChampionPointer(
            slot=SLOT,
            arm_id=arm_id,
            as_of=day,
            decided_at="2026-08-29T02:00:00Z",
            run_id="01JG0000000000000000000000",
            code_sha="a" * 40,
            promotion_source="evidence",
            manifest_key=manifest_key_,
            evidence={"status": "decided", "moved": True, "paired_dates": 40},
        )
        write_champion(store, pointer, expected=read_champion_etag(store, SLOT))
        store.put_bytes(
            manifest_key_,
            _json.dumps(
                {"status": status, "job": "promote", "trading_day": day, "reason": ""}
            ).encode("utf-8"),
        )
        return pointer

    def test_no_champion_owes_no_feed_and_the_run_says_so(self, store, strategy) -> None:
        from crucible.keys import predictions_key

        _, result = _run_produce(store, strategy, arm_name="base")
        assert result["champion_feed"] is None
        assert not store.exists(predictions_key(RUN_DAY))

    def test_a_seated_champion_is_served_and_the_feed_is_on_the_manifest(
        self, store, strategy
    ) -> None:
        from crucible.keys import predictions_key
        from crucible.serving import read_predictions_feed

        _, first = _run_produce(store, strategy, day=SESSIONS[44], arm_name="base")
        arm_id = first["arms"][0]
        self._seat_champion(store, arm_id, day=SESSIONS[44])

        _, result = _run_produce(store, strategy, arm_name="base")
        key = predictions_key(RUN_DAY)
        assert result["champion_feed"] == key

        feed = read_predictions_feed(store, RUN_DAY)
        assert feed.champion == arm_id
        # The trader's numbers are the arm's own artifact, not a second derivation.
        assert feed.source_key == arm_predictions_key(arm_id, RUN_DAY)
        assert (
            feed.predicted_alpha
            == json.loads(store.get_bytes(feed.source_key).decode("utf-8"))["predicted_alpha"]
        )

        outputs = {row["key"] for row in _manifest(store, "experiment.run", RUN_DAY)["outputs"]}
        assert key in outputs, (
            "the feed the trader reads must enter the manifest's outputs[], or "
            "`crucible explain` cannot name the run that served it"
        )

    def test_a_champion_whose_producing_run_failed_stops_the_produce_job(
        self, store, strategy
    ) -> None:
        from crucible.champion import ChampionUnusableError
        from crucible.keys import predictions_key

        _, first = _run_produce(store, strategy, day=SESSIONS[44], arm_name="base")
        self._seat_champion(store, first["arms"][0], day=SESSIONS[44], status="failed")

        with pytest.raises(ChampionUnusableError):
            _run_produce(store, strategy, arm_name="base")
        assert not store.exists(predictions_key(RUN_DAY))


class TestTheCompletenessRecordReachesARealManifest:
    """A completeness record that the produce job computes and drops would hide the excluded
    rows.
    """

    def test_a_clean_cycle_records_a_zero_exclusion_reading(self, store, strategy) -> None:
        """A missing row and a zero row must not look alike."""
        _warm_the_base(store, strategy)
        _run_produce(store, strategy)
        document = _manifest(store, "experiment.run", RUN_DAY)
        rows = [m for m in document["metrics"] if m["name"] == FEATURE_COMPLETENESS_METRIC]
        assert rows, "every produced arm files a completeness reading, breach or not"
        assert {r["status"] for r in rows} == {"OK"}
        assert all(r["value"] == 0.0 for r in rows)
        assert all("nan_rows_by_column" in r["feature_completeness"] for r in rows)

    def test_an_excluded_ticker_row_is_counted_on_the_manifest(self, store, strategy) -> None:
        """One name's feature column punched out across the whole layer: the
        production class-B shape (a new listing without the full lookback)."""
        import io

        import pandas as pd

        for day in SESSIONS:
            key = f"features/{DEFAULT_FEATURE_VERSION}/{day}.parquet"
            frame = pd.read_parquet(io.BytesIO(store.get_bytes(key)))
            frame.loc[frame["ticker"] == "AAA", BASE_COLUMN] = float("nan")
            store.put_bytes(key, frame.to_parquet(index=False))

        _, result = _run_produce(store, strategy, arm_name="base")
        document = _manifest(store, "experiment.run", RUN_DAY)
        rows = [m for m in document["metrics"] if m["name"] == FEATURE_COMPLETENESS_METRIC]
        assert {r["phase"] for r in rows} == {"training", "serving"}, (
            "the fit's block and the served session answer different questions and "
            "each files its own reading"
        )
        record = next(r for r in rows if r["phase"] == "training")["feature_completeness"]
        assert record["excluded_names_sample"] == ["AAA"]
        assert record["excluded_name_count"] == 1
        assert record["rows_excluded"] == record["rows_total"] - record["rows_complete"]
        assert record["nan_rows_by_column"][BASE_COLUMN] == record["rows_excluded"]
        assert document["rows_rejected"]
        served = next(r for r in rows if r["phase"] == "serving")["feature_completeness"]
        assert served["excluded_names_sample"] == ["AAA"]
        assert result["training_rows_excluded"] == record["rows_excluded"] + served["rows_excluded"]
        assert document["status"] == "ok", document["reason"]

    def test_a_dead_column_fails_the_whole_slot_rather_than_fitting_on_nothing(
        self, store, strategy
    ) -> None:
        """The production class-A shape: 903 of 903 tickers null."""
        import io

        import pandas as pd
        from nousergon_lib.arena.engine import TrainingIntegrityError

        for day in SESSIONS:
            key = f"features/{DEFAULT_FEATURE_VERSION}/{day}.parquet"
            frame = pd.read_parquet(io.BytesIO(store.get_bytes(key)))
            frame[BASE_COLUMN] = float("nan")
            store.put_bytes(key, frame.to_parquet(index=False))

        with pytest.raises(TrainingIntegrityError, match="incomplete feature vector"):
            _run_produce(store, strategy, arm_name="base")
        document = _manifest(store, "experiment.run", RUN_DAY)
        assert document["status"] == "failed"


class TestAPureStackerDoesNotEndTheSlot:
    """An arm with no features and only `predictions[...]` inputs is valid and must grade.

    When one arm's own inputs do refuse it, the manifest names it and the rest of the slot
    grades.
    """

    @pytest.fixture
    def pure_stack_strategy(self, tmp_path):
        """`base`, and a stacker whose every design column is `base`'s output."""
        arms = tmp_path / "strategy" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        _write_recipe(arms, "pure_stack", features=[], inputs=["predictions[base]"])
        return _Settings(tmp_path / "strategy")

    @pytest.fixture
    def cold_stack_strategy(self, tmp_path):
        """The same pair, with the stacker asking for more of `base`'s history
        than `base` has run — the warm-up condition, on a featureless arm."""
        arms = tmp_path / "strategy" / "arms" / SLOT
        _write_recipe(arms, "base", features=[BASE_COLUMN])
        _write_recipe(arms, "pure_stack", features=[], inputs=["predictions[base]"], min_days=40)
        return _Settings(tmp_path / "strategy")

    def _grade(self, store, settings, day):
        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(grade(c, settings=settings)),
            store=store,
            trading_day=dt.date.fromisoformat(day),
            run_mode="replay",
            discriminator=SLOT,
        )
        return result

    def test_the_slot_grades_a_featureless_arm_rather_than_failing(
        self, store, pure_stack_strategy
    ) -> None:
        """The production condition, end to end: both arms score, slot is `ok`."""
        _warm_the_base(store, pure_stack_strategy)
        for day in SESSIONS[46:52]:
            _run_produce(store, pure_stack_strategy, day=day)
        result = self._grade(store, pure_stack_strategy, GRADE_DAY)
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        assert document["status"] == "ok", document["reason"]
        assert store.exists(result["arena_cycle_key"])
        graded = {
            m["status_reason"].split("'")[1]
            for m in document["metrics"]
            if m["name"] == CPCV_OOS_IC_METRIC
        }
        assert graded == {"base", "pure_stack"}

    def test_one_arms_unusable_input_costs_the_slot_nothing(
        self, store, cold_stack_strategy
    ) -> None:
        """The stacker's window starts before `base` first ran, so its input does not exist. It is
        named `unservable`, and `base` still grades.
        """
        for day in [*WARMUP, *SESSIONS[46:52]]:
            _run_produce(store, cold_stack_strategy, day=day, arm_name="base")
        self._grade(store, cold_stack_strategy, GRADE_DAY)
        document = _manifest(store, "experiment.grade", GRADE_DAY)
        assert document["status"] == "ok", document["reason"]
        scored = [m for m in document["metrics"] if m["name"] == CPCV_OOS_IC_METRIC]
        assert len(scored) == 1
        assert "'base'" in scored[0]["status_reason"]
        refusals = [m for m in document["metrics"] if m["name"] == ARM_REFUSED_METRIC]
        assert len(refusals) == 1
        assert "'pure_stack'" in refusals[0]["status_reason"]
        assert refusals[0]["status"] == "unservable"
        assert refusals[0]["value"] > 0, "a refusal row naming no input is unactionable"

    def test_the_layer_itself_still_refuses_a_read_that_names_nothing(self, store) -> None:
        """`label_panel` is the featureless read. `panel` still refuses a caller that resolved no
        columns.
        """
        source = FeatureLayerSource(store=store)
        with pytest.raises(ValueError, match="at least one column"):
            source.panel(trading_day=RUN_DAY, columns=())
        panel = source.label_panel(
            trading_day=RUN_DAY, lookback_trading_days=3, label_horizon_trading_days=2
        )
        assert panel.features == {}
        assert panel.names == tuple(sorted(_NAMES))
        assert panel.forward_returns.shape == (len(panel.dates), len(_NAMES))
        assert np.isfinite(panel.forward_returns[0]).all(), "the label is read, not skipped"


class TestAnArmRegisteredAfterTheGradedDay:
    """A grade for a past day must exclude an arm registered later, not fail on it.

    The other arms still score, and the manifest names the excluded arm with its reason and both
    dates.
    """

    LATE_DAY = SESSIONS[55]

    def _register_late_arm(self, store, strategy) -> str:
        """Produce the slot's history, then file `late` on a day after `GRADE_DAY`."""
        _warm_the_base(store, strategy)
        for day in SESSIONS[46:52]:
            _run_produce(store, strategy, day=day)
        arms = strategy.strategy_dir / "arms" / SLOT
        _write_recipe(arms, "late", features=[SECOND_COLUMN])
        path = arms / "late.yaml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                f"registered_at: '{SESSIONS[0]}'", f"registered_at: '{self.LATE_DAY}'"
            ),
            encoding="utf-8",
        )
        _, result = _run_produce(store, strategy, day=self.LATE_DAY)
        [late] = [a for a in result["arms"] if ":late:" in a]
        return late

    def _grade(self, store, strategy, day=GRADE_DAY):
        result: dict = {}
        run_job(
            "experiment.grade",
            lambda c: result.update(grade(c, settings=strategy)),
            store=store,
            trading_day=dt.date.fromisoformat(day),
            run_mode="replay",
            discriminator=SLOT,
        )
        return result, _manifest(store, "experiment.grade", day)

    def test_the_past_day_grades_and_the_other_arms_are_scored(self, store, strategy) -> None:
        late = self._register_late_arm(store, strategy)
        result, document = self._grade(store, strategy)
        assert document["status"] == "ok", document["reason"]
        assert store.exists(result["arena_cycle_key"])
        assert late not in result["scored_arms"]
        assert any(":base:" in a for a in result["scored_arms"])
        assert any(":stacked:" in a for a in result["scored_arms"])

    def test_the_excluded_arm_is_named_on_the_manifest_with_both_dates(
        self, store, strategy
    ) -> None:
        late = self._register_late_arm(store, strategy)
        result, document = self._grade(store, strategy)
        [row] = [m for m in document["metrics"] if m["name"] == NOT_YET_REGISTERED_METRIC]
        assert row["status"] == "OK", "a non-question is never a fault"
        assert row["value"] == 1.0
        assert late in row["status_reason"]
        assert f"created {self.LATE_DAY}" in row["status_reason"]
        assert f"filed {self.LATE_DAY}" in row["status_reason"]
        [excluded] = result["not_yet_registered_arms"]
        assert excluded["arm_id"] == late
        assert (excluded["created_date"], excluded["filed_date"]) == (self.LATE_DAY,) * 2
        cycle = json.loads(store.get_bytes(result["arena_cycle_key"]).decode("utf-8"))
        assert [e["arm_id"] for e in cycle["not_yet_registered_arms"]] == [late]

    def test_the_absent_arm_gets_no_cpcv_reading_or_veto_for_that_day(
        self, store, strategy
    ) -> None:
        """Grading it would be grading an arm over a period it was absent
        from; the exclusion is the manifest row above, not a CPCV figure."""
        late = self._register_late_arm(store, strategy)
        result, document = self._grade(store, strategy)
        assert late not in result["model_grades"]
        cpcv = [m for m in document["metrics"] if m["name"] == CPCV_OOS_IC_METRIC]
        assert not [m for m in cpcv if "'late'" in m["status_reason"]]
        assert len(cpcv) == 2

    def test_the_same_arm_is_graded_once_the_day_is_on_or_after_its_filing(
        self, store, strategy
    ) -> None:
        """The exclusion is point-in-time, not permanent."""
        late = self._register_late_arm(store, strategy)
        result, document = self._grade(store, strategy, day=self.LATE_DAY)
        assert document["status"] == "ok", document["reason"]
        assert late in result["scored_arms"]
        assert late in result["model_grades"]
        assert result["not_yet_registered_arms"] == []
        [row] = [m for m in document["metrics"] if m["name"] == NOT_YET_REGISTERED_METRIC]
        assert row["value"] == 0.0

    def test_experiment_run_for_the_past_day_does_not_raise(self, store, strategy) -> None:
        """A backfill for a past day runs clean with the later arm in the register."""
        self._register_late_arm(store, strategy)
        day = SESSIONS[53]
        _run_produce(store, strategy, day=day)
        document = _manifest(store, "experiment.run", day)
        assert document["status"] == "ok", document["reason"]

    def test_promote_reads_the_past_day_without_the_absent_arms_series(
        self, store, strategy
    ) -> None:
        """The excluded arm has no series, and `promote` must not demand one for it."""
        late = self._register_late_arm(store, strategy)
        self._grade(store, strategy)
        inputs = load_slot_inputs(store, SLOT, as_of=GRADE_DAY)
        assert late not in inputs.series_by_arm
        assert any(":base:" in a for a in inputs.series_by_arm)
        # Present tense still demands every arm: the narrowing is the day's.
        with pytest.raises(KeyError, match="late"):
            load_slot_inputs(store, SLOT)

    def test_the_promote_command_runs_for_the_past_day(self, store, strategy, monkeypatch) -> None:
        self._register_late_arm(store, strategy)
        self._grade(store, strategy)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        assert (
            cli_main(["promote", "--slot", SLOT, "--date", GRADE_DAY, "--run-mode", "replay"]) == 0
        )
        document = json.loads(
            store.get_bytes(manifest_key("promote", GRADE_DAY, discriminator=SLOT))
        )
        assert document["status"] == "ok", document["reason"]
