"""The M slot: which trained recipe emits `predicted_alpha`.

Normative sources: `champion-challenger-policy.md` §3 (improper training
fails the TASK), §3.1 (the recipe is the immutable unit; a refit is not a
change), §5.3 (the behavioural veto stays SCALE-DEPENDENT; input
completeness); plan §4.4, §9.1, §10.4.

Lifted, not imported, from `crucible-predictor`: the CPCV splitter
(`training/leakfree_meta_ic.py::cpcv_meta_oos_ic`), the behavioural veto
(`training/promotion_behavioral_veto.py`) and the input-completeness gate
(`training/data_completeness.py`). Nothing in this module imports from that
repository — v2 is a separate wheel, and a runtime edge back into v1 would
make the cutover impossible to finish.

**Seven things this module is careful about, each a measured defect:**

1. **`TrainingIntegrityError` fails the whole slot, never one arm.** Arms in a
   slot share a training substrate, so a defect that spoils one fit is
   evidence the cycle's inputs are compromised. The week of 2026-08-29 every
   surface said healthy while every model was fitted with seven features
   hard-zeroed. `train_arm` raises; the runner's `finally` writes a `failed`
   manifest; nothing downstream sees a miss.
2. **The behavioural veto stays scale-DEPENDENT** (policy §5.3). A
   standardized version passes the collapsed 2026-08-28 model at 0.943 and the
   2026-08-21 model at 0.973, because dividing by the spread divides the
   collapse away. The rules below compare RAW dispersion against the
   incumbent's raw dispersion and apply ABSOLUTE floors. Do not normalise them.
3. **An uncomputable check is `insufficient`, never a pass.** Policy §5.1:
   "you cannot gate on a statistic you did not measure", and an uncomputed
   gate reported as a pass is the defect the gate exists to prevent.
4. **The benchmark is the scored cross-section, never SPY.** M is graded on
   out-of-sample rank IC against the population it scored (`ArenaConfig`
   refuses anything else for a selection-kind slot; M declares `population`
   for the same reason).
5. **The series the pointer is decided on is OUT-OF-SAMPLE** (plan §9.1, the
   out-of-sample clock). `grade_arm` used to fit once on every date up to
   `as_of` and then score those same dates with that fit, so the number the
   arena paired on was in-sample and the only OOS figure — `ModelGrade.cpcv`
   — was consumed by nothing on the promotion path. Measured on 40 pure-noise
   features over a pure-noise label: the in-sample series read +0.0728 mean IC
   while CPCV OOS read -0.0214, and a 40-feature arm beat a 3-feature arm
   0.0728 vs 0.0118 on data containing no signal. Overfit was the thing being
   ranked. :func:`grade_arm` now walks forward — every scored day is predicted
   by a fit that never saw that day's label — and the window opens no earlier
   than the recipe's `registered_at`.
6. **`_rank_ic` averages tied ranks.** The lifted implementation
   (`training/leakfree_meta_ic.py`) called `scipy.stats.spearmanr`, which
   assigns mid-ranks to ties; the lift replaced it with an argsort, which
   assigns ties distinct index-order ranks. Measured: two flat vectors scored
   +1.0 (the docstring claimed 0.0), a collapsed model emitting one constant
   `predicted_alpha` scored +1.0 against a flat day, and 45 of 50 names tied
   scored -0.4558 where the mid-rank Spearman is -0.1043. A collapsed model is
   the exact condition the behavioural veto exists to catch; the grader was
   handing it a perfect score. Zero dispersion on either side is now
   UNMEASURABLE — a miss on the series, never a number.
7. **A fit dated `as_of` may not consume a label realized after it.** A
   `label_horizon_trading_days=21` forward return on `as_of` settles on
   `as_of + 21` sessions, so :func:`train_arm` purges the final horizon from
   its training rows. Without it every replayed Saturday in the plan's §6.1
   gate used post-date information, and a panel that leaves the unsettled rows
   NULL (which `FeatureLayerSource.panel` does) failed the finiteness check
   instead of naming the real condition.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import numpy as np
import yaml
from nousergon_lib.arena import ArmSeries, ServingPrecondition, derive_arm_id
from nousergon_lib.arena.engine import TrainingIntegrityError, TrainingStatus

from crucible.features.registry import UNIT_SUFFIXES
from crucible.keys import (
    arena_cycle_key,
    arm_predictions_key,
    cross_section_key,
    experiments_prefix,
    features_key,
    features_prefix,
    shadow_key,
    strategy_arms_prefix,
)
from crucible.slots.arms import (
    SupersededArmUndeclaredError,
    read_register,
    register_arms,
    resolve_declared_lineage,
)
from crucible.slots.inputs import (
    PER_ARM_REFUSALS,
    UNCERTAINTY_OMITTED,
    UNCERTAINTY_OOS_RESIDUAL,
    UNCERTAINTY_POSTERIOR,
    BaseCoverage,
    BasePredictionsUnavailableError,
    EmptyDesignMatrixError,
    FactorResidualUnavailableError,
    InputRef,
    InputRefusal,
    PredictionUncertainty,
    SlotUnservableError,
    UnresolvedInputError,
    parse_input_ref,
    partition_producible,
    resolve_declared_inputs,
    write_arm_predictions,
)
from crucible.slots.vocab import refuse_unknown_keys

if TYPE_CHECKING:
    from crucible.runner import RunContext
    from crucible.store import Store

__all__ = [
    "BASE_GAP_FILLED_METRIC",
    "BASE_GAP_FILL_CADENCES",
    "CPCV_OOS_IC_METRIC",
    "ChampionWarmingError",
    "DAILY_FEED_METRIC",
    "DAILY_SERVE_JOB",
    "DEAD_SLOT_METRIC",
    "DISPERSION_METRICS",
    "FACTOR_RESIDUAL_TARGET",
    "FLOOR_VETO_METRICS",
    "HIGH_CONFIDENCE_P_UP",
    "MIN_DISPERSION_RATIO",
    "SERVABLE_AS_OF_PRECONDITION",
    "SIGNED_TARGET_PRECONDITION",
    "SERVING_VETO_WINDOW_METRIC",
    "SETTLED_WINDOW_DECISION_DATES",
    "UNPRODUCED_VETO_METRICS",
    "GAUSSIAN_ONE_SIGMA_COVERAGE",
    "UNCERTAINTY_CALIBRATION_METRIC",
    "UNSERVABLE_AS_OF_METRIC",
    "UNSIGNED_TARGET_METRIC",
    "Z_VAR_BAND",
    "M_SELECTION_TOP_N",
    "OOS_METHOD",
    "SLOT",
    "TARGETS",
    "PROPORTION_METRICS",
    "UNITS_SUFFIXES",
    "ZERO_VETO_METRICS",
    "CPCVResult",
    "CPCVSpec",
    "CompletenessResult",
    "EstimatorSpec",
    "FeatureLayerSource",
    "FeaturePanel",
    "Fit",
    "FitReconstructionError",
    "FitUncertainty",
    "PredictiveStd",
    "UncertaintyCalibration",
    "MetricScaleError",
    "ModelGrade",
    "InputRef",
    "InputRefusal",
    "ModelRecipe",
    "RegisteredModelArm",
    "SettledCrossSections",
    "SupersededArmUndeclaredError",
    "SlotRecipes",
    "SlotUnservableError",
    "UnresolvedInputError",
    "UnsignedChampionTargetError",
    "DEFAULT_TARGET",
    "SIGNED_FORWARD_RETURN_TARGETS",
    "effective_target",
    "require_signed_champion",
    "require_signed_target",
    "resolve_arm_recipe",
    "UpProbabilityCalibration",
    "calibrate_up_probability",
    "design_panel",
    "predict_cross_section",
    "predict_uncertainty",
    "score_cross_section",
    "produce_arm_predictions",
    "TrainingWindowSpec",
    "VetoResult",
    "assert_units_suffixes",
    "cpcv_oos_ic",
    "evaluate_behavioural_veto",
    "evaluate_uncertainty_calibration",
    "evaluate_input_completeness",
    "evaluate_servable_as_of",
    "evaluate_signed_target",
    "factor_residual_panel",
    "neutralize_cross_section",
    "point_in_time_factor_betas",
    "grade",
    "grade_arm",
    "load_model_recipes",
    "produce",
    "produce_history",
    "serve_daily",
    "read_model_recipes",
    "realized_hit_rate",
    "registration_specs",
    "serving_metrics",
    "settled_training_days",
    "train_arm",
]

# ---------------------------------------------------------------------------
# The behavioural veto — policy §5.3 precondition 1, in its measured form.
# ---------------------------------------------------------------------------

#: A candidate whose dispersion falls below this fraction of the INCUMBENT's is
#: refused. Half is the stated bar, not a tuned threshold: halving the spread
#: the executor ranks on is a different model, not a better one.
MIN_DISPERSION_RATIO = 0.5

#: Compared as a ratio against the incumbent's value for the SAME metric, in
#: the metric's own units. Not standardized: dividing by the spread is exactly
#: the transformation that made 2026-08-28's collapse read as healthy.
DISPERSION_METRICS: tuple[str, ...] = ("alpha_stdev", "stdev_p_up")

#: Vetoed on an absolute zero — no incumbent value needed. A model that names
#: nothing with high confidence produced five live sessions with zero names on
#: 2026-08-21 while every ratio said healthy.
ZERO_VETO_METRICS: tuple[str, ...] = ("n_high_confidence",)

#: Vetoed on falling below an absolute floor, in the metric's own units. This
#: is the scale-DEPENDENT part by construction, and the scale is ASSERTED
#: rather than assumed — see :data:`PROPORTION_METRICS`.
FLOOR_VETO_METRICS: dict[str, float] = {"model_hit_rate_30d": 0.50}

#: The veto inputs NOTHING IN THIS HARNESS PRODUCES, and the producer each
#: one waits on (`alpha-engine-config-I9759`, from `crucible-PR149`'s note).
#:
#: **EMPTY since `alpha-engine-config-I10680`, and that is the whole point of
#: it still existing.** It carried `stdev_p_up`, `n_high_confidence` and
#: `model_hit_rate_30d` from 2026-09-13 until their producers landed: for as
#: long as a veto input has no producer, the veto can only ever read
#: `insufficient`, the serving precondition can only ever FAIL, and the M
#: pointer can never move — not this cycle, but permanently. §5.1's rule is
#: "an uncomputed gate is not a pass"; it is not "a gate that can never
#: compute is a healthy slot", and the difference is a slot that renders
#: identically to one that merely held its pointer this week.
#:
#: The three producers are now :func:`serving_metrics` and its helpers:
#: `model_hit_rate_30d` from the arm's own settled walk-forward cross
#: sections, and `stdev_p_up`/`n_high_confidence` through the per-arm
#: up-probability calibration fitted on that same settled block. None of them
#: is a stand-in — each is read off a real measurement, which is the only
#: form §5.1 permits.
#:
#: Two contract tests hold this to the truth in BOTH directions
#: (`tests/test_slot_model.py::TestTheDeadSlotIsObserved`): every name here
#: must be one a rule family actually reads, and every veto input
#: :func:`serving_metrics` does not emit must be declared here. So a metric
#: added to a rule family with no producer re-populates this map and
#: re-arms :data:`DEAD_SLOT_METRIC` rather than killing the slot in silence.
UNPRODUCED_VETO_METRICS: dict[str, str] = {}

#: The metric name :data:`UNPRODUCED_VETO_METRICS` is reported under.
DEAD_SLOT_METRIC = "serving_veto_has_no_producer"

#: The metric name the cycle reports the veto's per-cycle reading under when
#: every producer exists and the window is simply not long enough yet
#: (`alpha-engine-config-I10680`). Distinct from :data:`DEAD_SLOT_METRIC` by
#: design: "no arm can EVER serve" and "no arm can serve YET" have different
#: owners and different remedies, and collapsing them into one row is how a
#: temporary state gets read as a permanent one and a permanent one gets
#: waited out.
SERVING_VETO_WINDOW_METRIC = "serving_veto_window"

#: The serving precondition that bars an arm from the M pointer when it has
#: no servable cross-section for the graded day (2026-10-05). See
#: :func:`evaluate_servable_as_of`.
SERVABLE_AS_OF_PRECONDITION = "servable_as_of"

#: The grade-manifest row naming every arm :data:`SERVABLE_AS_OF_PRECONDITION`
#: barred this cycle — filed on every grade, as a zero when none was, so
#: "no arm was barred" is a reading rather than an absence.
UNSERVABLE_AS_OF_METRIC = "arms_unservable_as_of"

#: The serving precondition that bars an arm from the M pointer when its
#: declared fit target is not in :data:`SIGNED_FORWARD_RETURN_TARGETS`
#: (2026-10-14). See :func:`evaluate_signed_target`.
SIGNED_TARGET_PRECONDITION = "signed_target"

#: The grade-manifest row naming every arm :data:`SIGNED_TARGET_PRECONDITION`
#: barred this cycle — filed on every grade, zero included, for the reason
#: :data:`UNSERVABLE_AS_OF_METRIC` is.
UNSIGNED_TARGET_METRIC = "arms_unsigned_target"

#: Settled out-of-sample DECISION DATES an arm needs before its realized
#: veto inputs exist. The metric's own name declares the window —
#: `model_hit_rate_30d` — and a hit rate computed over eight dates reported
#: under that name is a different statistic wearing it, which is the same
#: class of defect as the unit-scale error :data:`PROPORTION_METRICS` exists
#: against. Not a tuned bar and not an evidence floor in policy §5.0's sense
#: (those are removed, and `promote_min_weeks` is the only age rule): it is
#: the well-formedness condition of the statistic itself. The up-probability
#: calibration is fitted on the SAME block, so one number states the whole
#: minimum.
#:
#: What it costs, in sessions: a date's label settles `label_horizon` sessions
#: after it, and the walk-forward window opens at `registered_at`, so an arm
#: needs `SETTLED_WINDOW_DECISION_DATES + label_horizon_trading_days`
#: sessions of panel beyond its registration — 51 at the default 21-session
#: horizon, a little over ten trading weeks.
SETTLED_WINDOW_DECISION_DATES = 30

#: The calibrated up-probability above which a name counts toward
#: `n_high_confidence`. **The coin flip, and deliberately nothing else.**
#:
#: A tuned confidence bar would be a strategy parameter and would not belong
#: in this repository at all. It is not needed: the zero-veto rule this feeds
#: asks whether the model *names anything it can serve*, and the answer is
#: read off the selection the slot actually hands downstream — the top
#: :data:`M_SELECTION_TOP_N` names — counting those whose calibrated
#: probability of beating the cross-section is better than a coin flip. Zero
#: then means exactly what the 2026-08-21 model did: of the ten names it
#: ranked highest, not one was calibrated to beat the population, so there
#: was nothing in its output to trade. Both inputs (the selection width and
#: the coin flip) are already declared in this module; the bar introduces no
#: new number.
HIGH_CONFIDENCE_P_UP = 0.5

#: Metrics this module declares to be 0–1 proportions, range-checked on BOTH
#: sides before any floor is applied.
#:
#: The comment that used to sit on :data:`FLOOR_VETO_METRICS` claimed "a
#: producer emitting a percentage would break it loudly at the first cycle,
#: which is the correct failure". It did the opposite. Measured: the same
#: model at two scales — `model_hit_rate_30d=0.4` vetoes on "below the
#: absolute floor 0.5", and `model_hit_rate_30d=40.0` PASSES, because 40.0 is
#: comfortably above 0.5. A unit-scale error made the veto fail OPEN, which is
#: the one direction a veto may never fail. An out-of-range value now raises
#: :class:`MetricScaleError`: it is not a veto (the model may be fine) and not
#: a pass (nothing was measured) — it is a producer contract violation, and
#: the fleet default on those is RAISE.
#:
#: Only metrics with a DECLARED unit appear here. `alpha_stdev` and
#: `stdev_p_up` are compared as ratios against the incumbent's value for the
#: same metric, which is unit-free by construction, so a scale error on those
#: cancels rather than misreads and there is nothing to assert.
PROPORTION_METRICS: tuple[str, ...] = ("model_hit_rate_30d",)


class MetricScaleError(ValueError):
    """A metric declared a 0–1 proportion arrived outside [0, 1].

    Raised rather than vetoed or recorded: a producer emitting a percentage
    where the contract says proportion has broken the contract, and every
    downstream comparison against an absolute floor is meaningless in a
    direction that fails OPEN. `champion-challenger-policy.md` §5.1 — you
    cannot gate on a statistic you did not measure — and the fleet default on
    a producer contract violation is to raise, not to degrade.
    """


#: The fleet's units-suffix contract (`AGENTS.md`): `avg_volume_20d` was
#: emitted as a normalized ratio and consumed as raw shares, silently failing
#: 901 of 903 tickers for months. A recipe may not name a bare column.
#:
#: **Re-exported, not re-declared** (`alpha-engine-config-I9772`). This module
#: and `crucible.features.registry` carried two declarations of one contract,
#: one character apart in their names, which is how the duplication survived
#: review. The producer's is canonical — it is enforced at `FeatureSpec`
#: construction — and the consumer's name is kept as an alias so a recipe and
#: the column it names can never be checked against different rules.
UNITS_SUFFIXES: tuple[str, ...] = UNIT_SUFFIXES


@dataclass(frozen=True)
class VetoResult:
    """The veto's verdict, with every reason it reached it.

    ``uncomputable`` and ``inapplicable`` are deliberately two fields, not
    one (`alpha-engine-config-I10680`). A metric that has no producer, or
    whose window is too short, was NOT MEASURED and makes the result
    ``insufficient`` — §5.1. A *relative* rule on a slot with no incumbent
    has no comparand to measure against at all, which is a different fact
    with a different remedy, and folding it into ``uncomputable`` would make
    a cold slot permanently unservable for a reason no producer could ever
    fix. See :func:`evaluate_behavioural_veto`.
    """

    status: str  # veto | pass | insufficient
    reasons: tuple[str, ...] = ()
    uncomputable: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    inapplicable: tuple[str, ...] = ()

    def as_precondition(self) -> ServingPrecondition:
        """The engine consumes an evaluated RESULT, never a computation.

        Policy §5.3: "Both are per-slot facts and are supplied to the engine
        as evaluated results; the engine does not compute them and must not
        be given a default." `insufficient` fails the precondition — an
        uncomputed gate reported as a pass is the defect it prevents.
        """
        passed = self.status == "pass"
        if self.status == "insufficient":
            reason = (
                "behavioural veto could not be computed for "
                f"{', '.join(self.uncomputable)}; an uncomputed gate is not a pass "
                "(champion-challenger-policy.md §5.1)"
            )
        else:
            reason = "; ".join(self.reasons)
        if self.inapplicable:
            # Recorded on the PASS too, and on the precondition rather than
            # only in `metrics`: "passed every rule" and "passed every rule
            # that had a comparand" are different claims about a first
            # champion, and the artifact must not render them identically.
            note = (
                f"{', '.join(self.inapplicable)} had no incumbent to compare against "
                "(the slot has no champion); the absolute rules were applied in full"
            )
            reason = f"{reason}; {note}" if reason else note
        return ServingPrecondition(name="behavioural_veto", passed=passed, reason=reason)


def evaluate_behavioural_veto(
    candidate: dict[str, Any],
    incumbent: dict[str, Any],
    *,
    min_dispersion_ratio: float = MIN_DISPERSION_RATIO,
    has_incumbent: bool = True,
) -> VetoResult:
    """The M slot's serving veto. **Keep it scale-dependent.**

    Three rule families, applied to raw metric values:

    * ``DISPERSION_METRICS`` — ``candidate / incumbent < min_dispersion_ratio``;
    * ``ZERO_VETO_METRICS`` — ``candidate == 0``;
    * ``FLOOR_VETO_METRICS`` — ``candidate < floor``.

    A metric absent from either side, or an incumbent dispersion of zero, is
    recorded in ``uncomputable`` and makes the whole result ``insufficient``.
    Any ``standardized_*`` key present on the inputs is deliberately IGNORED:
    it is carried by producers for reporting, and reading it here would
    reintroduce the exact normalisation policy §5.3 forbids.

    Every metric in :data:`PROPORTION_METRICS` is range-asserted on BOTH sides
    first and raises :class:`MetricScaleError` when it is outside [0, 1]. A
    percentage-scaled hit rate used to sail past its own absolute floor.

    **``has_incumbent=False`` — the cold-start reading**
    (`alpha-engine-config-I10680`). Every dispersion rule is a ratio against
    what is BEING SERVED. On a slot whose `champions/m/current.json` does not
    exist, nothing is being served, so the rule has no comparand — and this
    is a *measured* property of the M slot, not a convenience: §10.1's null
    control, which `crucible-PR257` made the baseline for a first champion,
    is a SELECTION-shaped harness control (`control_null_m` ranks names on
    noise). It publishes no predicted-alpha cross-section, so it has no
    `alpha_stdev` and no `stdev_p_up` in the candidate's units; scoring one
    off its noise draw would compare a 1e-3 alpha spread against a unit
    normal and veto every real arm on arithmetic.

    So a cold slot records the dispersion family in ``inapplicable`` rather
    than ``uncomputable``, and the verdict rests on the two ABSOLUTE families
    — which are fully measured. This is not §5.1's forbidden move: nothing is
    reported as a pass for a statistic nobody measured, because the statistic
    is not a statistic about this slot until something is serving. It applies
    at most once in a slot's life, and from the second cycle after a first
    champion the ratios are back.

    What the cold slot keeps instead is an ABSOLUTE non-degeneracy check on
    the same two metrics: a dispersion of zero is vetoed outright. That is
    strictly narrower than the ratio rule — it catches a model that collapsed
    to a constant, not one that merely halved — and it is the part of the
    2026-08-28 lesson that survives having nothing to halve against.
    """
    _assert_proportions(candidate, "candidate")
    _assert_proportions(incumbent, "incumbent")

    reasons: list[str] = []
    uncomputable: list[str] = []
    inapplicable: list[str] = []
    metrics: dict[str, Any] = {}

    for name in DISPERSION_METRICS:
        cand = candidate.get(name)
        if cand is None:
            uncomputable.append(name)
            continue
        if not has_incumbent:
            # No comparand exists. The absolute floor of the ratio rule — a
            # collapsed constant — still applies and still vetoes.
            inapplicable.append(name)
            metrics[name] = cand
            if float(cand) <= 0.0:
                reasons.append(
                    f"{name}={cand!r} with no incumbent to compare against: the slot has no "
                    "champion, so the dispersion RATIO has no comparand, but a cross-section "
                    "with zero spread is a collapsed model whichever way it is measured and "
                    "is not the arm a cold slot wins its first champion with"
                )
            continue
        inc = incumbent.get(name)
        if inc is None:
            uncomputable.append(name)
            continue
        if float(inc) == 0.0:
            uncomputable.append(name)
            continue
        ratio = float(cand) / float(inc)
        metrics[f"{name}_ratio_vs_incumbent"] = ratio
        if ratio < min_dispersion_ratio:
            reasons.append(
                f"{name}={cand!r} is {ratio:.3f} of the incumbent's {inc!r}, below the "
                f"{min_dispersion_ratio} bar: halving the spread the executor ranks on "
                "is a different model, not a better one"
            )

    for name in ZERO_VETO_METRICS:
        cand = candidate.get(name)
        if cand is None:
            uncomputable.append(name)
            continue
        metrics[name] = cand
        if float(cand) == 0.0:
            reasons.append(
                f"{name}=0: the model names nothing at high confidence, which is not a "
                "conservative model, it is a model with no output to serve"
            )
            slope = candidate.get("p_up_calibration_slope")
            if slope is not None:
                n = candidate["p_up_calibration_n"]
                if slope < 0:
                    reasons[-1] += (
                        f"; its up-probability calibration slope is {slope:.2f} (n={n}): "
                        "its top names are calibrated to underperform"
                    )
                else:
                    base_rate = candidate["p_up_calibration_base_rate"]
                    reasons[-1] += (
                        f"; calibration slope {slope:.2f}, base rate {base_rate:.2f} (n={n})"
                    )

    for name, floor in FLOOR_VETO_METRICS.items():
        cand = candidate.get(name)
        if cand is None:
            uncomputable.append(name)
            continue
        metrics[name] = cand
        if float(cand) < floor:
            reasons.append(f"{name}={cand!r} is below the absolute floor {floor}")

    if reasons:
        return VetoResult("veto", tuple(reasons), tuple(uncomputable), metrics, tuple(inapplicable))
    if uncomputable:
        return VetoResult("insufficient", (), tuple(uncomputable), metrics, tuple(inapplicable))
    return VetoResult("pass", (), (), metrics, tuple(inapplicable))


def _assert_proportions(metrics: dict[str, Any], side: str) -> None:
    """Raise on any :data:`PROPORTION_METRICS` value outside [0, 1]."""
    for name in PROPORTION_METRICS:
        value = metrics.get(name)
        if value is None:
            # Absence is already handled by the veto itself, which records it
            # in `uncomputable` and returns `insufficient` — an absent metric
            # is never a pass. Nothing is swallowed here.
            continue
        numeric = float(value)
        if not (0.0 <= numeric <= 1.0):
            raise MetricScaleError(
                f"{side} {name}={value!r} is outside [0, 1], and this module declares it a "
                "0–1 proportion. A producer emitting a percentage makes the absolute floor "
                f"{FLOOR_VETO_METRICS.get(name)} meaningless in the failing-OPEN direction: "
                "measured, hit rate 0.4 vetoes and the same model at 40.0 passes. Fix the "
                "producer's units; there is no scale this gate infers."
            )


# ---------------------------------------------------------------------------
# Input completeness — policy §5.3 precondition 2.
# ---------------------------------------------------------------------------

#: An input whose newest observation is older than this many calendar days is
#: stale. Calendar, not trading, days: this is a data-freshness property of an
#: upstream vendor feed, which is one of §4.12's exhaustive exceptions — the
#: value it gates is never an input to a promotion or grading decision, only
#: to whether the arm may serve at all.
DEFAULT_MAX_STALENESS_DAYS = 7

#: An input with fewer than this fraction of the expected rows is incomplete.
DEFAULT_MIN_ROWS_RATIO = 0.90


@dataclass(frozen=True)
class CompletenessResult:
    """Per-input coverage grades and the precondition they imply."""

    grades: dict[str, dict[str, Any]]
    failures: tuple[str, ...]

    def as_precondition(self) -> ServingPrecondition:
        if not self.failures:
            return ServingPrecondition(
                name="input_completeness", passed=True, reason="every required input complete"
            )
        detail = "; ".join(
            f"{name}: {self.grades[name]['status']} ({self.grades[name]['detail']})"
            for name in self.failures
        )
        return ServingPrecondition(
            name="input_completeness",
            passed=False,
            reason=(
                f"required input(s) incomplete — {detail}. An arm scored on partial "
                "inputs may rank first and still be unfit to trade "
                "(champion-challenger-policy.md §5.3)."
            ),
        )


def evaluate_input_completeness(
    *,
    required: tuple[str, ...],
    observed: dict[str, dict[str, Any]],
    expected_rows: int,
    as_of: dt.date,
    min_rows_ratio: float = DEFAULT_MIN_ROWS_RATIO,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> CompletenessResult:
    """Grade every required input on rows and freshness.

    Root cause this exists in this shape: a symbol-PRESENCE coverage ratio
    read 1.0 while a 16-row VIX3M series forward-filled into a full macro
    feature column across 799 dates. Rows are counted, not symbols.
    """
    grades: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for name in required:
        row = observed.get(name)
        if row is None:
            grades[name] = {"status": "absent", "detail": "no observation reported"}
            failures.append(name)
            continue
        rows = int(row.get("rows", 0))
        ratio = rows / expected_rows if expected_rows else 0.0
        last = row.get("last_date")
        staleness = None
        if last:
            staleness = (as_of - dt.date.fromisoformat(str(last))).days
        if ratio < min_rows_ratio:
            grades[name] = {
                "status": "insufficient_rows",
                "detail": f"{rows}/{expected_rows} rows = {ratio:.3f} < {min_rows_ratio}",
                "rows_ratio": ratio,
            }
            failures.append(name)
        elif staleness is None:
            grades[name] = {"status": "unknown_dates", "detail": "no last_date reported"}
            failures.append(name)
        elif staleness > max_staleness_days:
            grades[name] = {
                "status": "stale",
                "detail": f"newest observation {last} is {staleness}d old",
                "rows_ratio": ratio,
            }
            failures.append(name)
        else:
            grades[name] = {
                "status": "ok",
                "detail": f"{rows} rows, newest {last}",
                "rows_ratio": ratio,
            }
    return CompletenessResult(grades=grades, failures=tuple(failures))


# ---------------------------------------------------------------------------
# The feature panel and the layer that produces it.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeaturePanel:
    """A (trading_day x name) block of features and their forward labels.

    Held as arrays rather than a dataframe so this module depends on numpy
    alone: parquet, the registry and the point-in-time read are track A's
    feature layer (plan §10.4), and pulling pandas in here would put it on
    every consumer's cold start.
    """

    dates: tuple[str, ...]
    names: tuple[str, ...]
    features: dict[str, np.ndarray]
    forward_returns: np.ndarray
    feature_version: str
    #: The `spec.inputs` references materialised onto this panel, in the
    #: text form the recipe declared them (`predictions[base]`). Empty on a
    #: panel straight from :meth:`FeatureLayerSource.panel`, which produces
    #: feature columns and nothing else. :func:`_design` reads it to tell a
    #: skipped seam from a missing parquet column — two defects whose
    #: remedies have nothing in common and which used to raise the same
    #: `KeyError` (`alpha-engine-config-I9777`).
    resolved_inputs: tuple[str, ...] = ()
    #: One :class:`~crucible.slots.inputs.BaseCoverage` per `predictions[...]`
    #: input materialised onto this panel — how much of the panel each base
    #: model actually had an opinion on, per session
    #: (`alpha-engine-config-I10947`). Empty on a panel with no stacked
    #: inputs. :func:`produce_arm_predictions` files it as a metric for the
    #: session it produces, which is what makes the intersection a figure on
    #: the board rather than a cross-section a reader notices is short.
    input_coverage: tuple[BaseCoverage, ...] = ()
    #: Alternative FIT labels, keyed by :data:`TARGETS` name, each shaped like
    #: :attr:`forward_returns` (`alpha-engine-config-I11791`). Empty on every
    #: panel except one built for a :data:`FACTOR_RESIDUAL_TARGET` arm by
    #: :func:`factor_residual_panel`. It is what such an arm is FITTED to and
    #: what its std is calibrated against; :attr:`forward_returns` is left
    #: untouched beside it because it is what EVERY arm is GRADED against, so
    #: an easier label cannot win the slot by being easier.
    target_returns: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.names))
        if self.forward_returns.shape != shape:
            raise ValueError(
                f"forward_returns has shape {self.forward_returns.shape}, expected {shape}"
            )
        for name, block in self.target_returns.items():
            if block.shape != shape:
                raise ValueError(
                    f"target_returns[{name!r}] has shape {block.shape}, expected {shape}"
                )
        for name, block in self.features.items():
            if block.shape != shape:
                raise ValueError(f"feature {name!r} has shape {block.shape}, expected {shape}")

    def column(self, name: str) -> np.ndarray:
        try:
            return self.features[name]
        except KeyError as exc:
            raise KeyError(
                f"feature {name!r} is not in this panel (version {self.feature_version!r}); "
                f"available: {sorted(self.features)}. A recipe naming a column the layer "
                "does not produce must fail here, not train on a silently substituted zero."
            ) from exc

    def head(self, n: int) -> FeaturePanel:
        """The first ``n`` trading days. Used to build deliberately thin panels."""
        return FeaturePanel(
            dates=self.dates[:n],
            names=self.names,
            features={k: v[:n] for k, v in self.features.items()},
            forward_returns=self.forward_returns[:n],
            feature_version=self.feature_version,
            resolved_inputs=self.resolved_inputs,
            input_coverage=self.input_coverage,
            target_returns={k: v[:n] for k, v in self.target_returns.items()},
        )

    def with_zeroed(self, columns: tuple[str, ...]) -> FeaturePanel:
        """The 2026-08-28 condition: named columns hard-zeroed.

        A fixture rather than a production path — but the production path
        must fail on it, so it lives beside the panel it corrupts.
        """
        zeroed = dict(self.features)
        for name in columns:
            zeroed[name] = np.zeros_like(self.column(name))
        return replace(self, features=zeroed)


class FeatureRegistry(Protocol):
    """The registry interface track A's `crucible/features/` exposes.

    A tuple of :class:`crucible.features.FeatureSpec`, iterated for its specs
    and read for their names. It is deliberately NOT a tuple of strings: a
    registry of names is enough for a units check and nothing else, and the
    lineage each spec carries is what `explain` answers "which data produced
    this column" from (`alpha-engine-config-I9772`).
    """

    def __iter__(self) -> Any: ...


@dataclass(frozen=True)
class FeatureLayerSource:
    """Reads a versioned feature panel through track A's registry.

    Plan §10.4: the M slot resolves its declared columns through the registry
    and records the layer's version and hash as a manifest input, so R and M
    provably read the same artifact. **It never recomputes a feature.** A
    local recomputation is the precise defect the feature layer exists to
    remove: R and M computing from different code, so "the signal degraded"
    cannot be separated from "the feature changed". Every value here comes
    from `features/{version}/{trading_day}.parquet` as track A wrote it.

    **The version is resolved, never named by a consumer**
    (`alpha-engine-config-I9772`). `version=None` resolves
    `crucible.features.DEFAULT_FEATURE_VERSION`, which is derived by hashing
    the catalogue — so an edited recipe writes to a new prefix and cannot
    overwrite the layer an earlier verdict was computed from. A consumer
    hard-coding `"v1"` would defeat that mechanism silently.
    """

    store: Any
    registry: Any = None
    version: str | None = None

    def __post_init__(self) -> None:
        from crucible.features import CATALOG, DEFAULT_FEATURE_VERSION  # noqa: PLC0415

        if self.registry is None:
            object.__setattr__(self, "registry", CATALOG)
        if self.version is None:
            object.__setattr__(self, "version", DEFAULT_FEATURE_VERSION)

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column this layer version produces, from the registry."""
        return tuple(spec.name for spec in self.registry)

    def key(self, trading_day: str) -> str:
        """The documented path shape, single-sourced in `crucible.keys`."""
        return features_key(str(self.version), trading_day)

    def _read(self, trading_day: str, ctx: Any = None) -> Any:
        """One day's cross-section, recorded as a manifest input when asked.

        The recorded entry is byte-for-byte what `crucible.slots.cycle`
        records for the R slot — same key, same sha256, same schema version —
        which is what makes the §10.4 identity an assertion rather than a
        convention.
        """
        from crucible.features import read_features  # noqa: PLC0415
        from crucible.slots.cycle import MissingArtifactError  # noqa: PLC0415

        key = self.key(trading_day)
        if not self.store.exists(key):
            raise MissingArtifactError(
                f"the feature layer is absent at {key}. The M slot reads this artifact "
                "and nothing else (§10.4) — it does NOT recompute features locally, "
                "which would put R and M on different code. Compile it with:\n"
                f"    crucible data.daily --date {trading_day}"
            )
        payload = self.store.get_bytes(key)
        if ctx is not None:
            ctx.record_input(key, payload, schema_version="features.v1")
        return read_features(payload)

    def _sessions(self, trading_day: str, lookback_trading_days: int) -> list[str]:
        """The days to read, listed from the STORE rather than from a calendar.

        A date range derived from the calendar would name days the layer was
        never compiled for and turn a producer gap into a run of nulls. The
        store knows which days exist; a gap therefore raises by name below.
        """
        prefix = features_prefix(self.version)
        available = sorted(
            key[len(prefix) : -len(".parquet")]
            for key in self.store.list_keys(prefix)
            if key.endswith(".parquet")
        )
        earlier = [d for d in available if d <= trading_day]
        if trading_day not in earlier:
            earlier.append(trading_day)
        wanted = earlier[-(lookback_trading_days + 1) :]
        return wanted

    def panel(
        self,
        *,
        trading_day: str,
        columns: tuple[str, ...],
        lookback_trading_days: int = 0,
        label_horizon_trading_days: int | None = None,
        ctx: Any = None,
    ) -> FeaturePanel:
        """The declared ``columns`` for ``trading_day``, read from the layer.

        ``lookback_trading_days`` extends the panel backwards over the days
        the layer has actually been compiled for; ``label_horizon_trading_days``
        fills `forward_returns` from the layer's own ``close_raw`` over that
        many SESSIONS of the panel's own date axis (§4.12), leaving a row
        whose horizon has not settled NULL rather than zero — an unsettled
        return is not a flat one, and training raises on the null instead of
        banking it.

        A panel of NO columns is refused here and is never this method's
        answer: a caller reading the feature layer for nothing named is a
        caller that resolved no columns, not one that wants the date axis.
        The one shape that legitimately reads the layer without naming a
        feature is a PURE meta-learner, whose every design column is a
        `predictions[...]` input — it calls :meth:`label_panel`, which says
        so in its name (`alpha-engine-config-I11021`).
        """
        requested = tuple(columns)
        if not requested:
            raise ValueError(
                "panel() needs at least one column; a panel of no features would train "
                "an arm on an empty design matrix. An arm whose design matrix is entirely "
                "`spec.inputs` reads `label_panel()` instead"
            )
        return self._panel(
            trading_day=trading_day,
            columns=requested,
            lookback_trading_days=lookback_trading_days,
            label_horizon_trading_days=label_horizon_trading_days,
            ctx=ctx,
        )

    def label_panel(
        self,
        *,
        trading_day: str,
        lookback_trading_days: int = 0,
        label_horizon_trading_days: int | None = None,
        ctx: Any = None,
    ) -> FeaturePanel:
        """The panel's date axis, names and forward returns, carrying NO feature.

        `alpha-engine-config-I11021`. `alpha-engine-config-I9821` established
        that a PURE meta-learner — `features == ()`, every design column a
        `predictions[...]` input — is a real, intended arm shape, and
        corrected :meth:`ModelRecipe.__post_init__` to test
        :attr:`ModelRecipe.design_columns` rather than `features`. The same
        correction was never made one frame down, in :func:`design_panel`,
        which still handed `()` to :meth:`panel` — so `v3meta_stack` (two
        prediction inputs, no features) raised `panel() needs at least one
        column` and, being an untyped `ValueError`, took the WHOLE M slot's
        grade down with it on run `35273950392`.

        This is not an opt-out of :meth:`panel`'s refusal: the refusal is
        about a DESIGN MATRIX, which the feature layer cannot see, and the
        arm asking for this panel has one — it is completed by
        :func:`crucible.slots.inputs.resolve_declared_inputs`, and
        :func:`_assert_inputs_resolved` refuses a fit on a panel where that
        did not happen. What this method removes is a featureless READ being
        mistaken for an empty design matrix.
        """
        return self._panel(
            trading_day=trading_day,
            columns=(),
            lookback_trading_days=lookback_trading_days,
            label_horizon_trading_days=label_horizon_trading_days,
            ctx=ctx,
        )

    def _panel(
        self,
        *,
        trading_day: str,
        columns: tuple[str, ...],
        lookback_trading_days: int,
        label_horizon_trading_days: int | None,
        ctx: Any,
    ) -> FeaturePanel:
        """The read itself, for the two public entry points above.

        Deliberately one implementation: two readers is how the panel a
        stacked arm trains on and the panel every other arm trains on come to
        differ in their date axis or their label.
        """
        import numpy as np  # noqa: PLC0415

        requested = tuple(columns)
        unknown = sorted(set(requested) - set(self.columns))
        if unknown:
            raise KeyError(
                f"column(s) {unknown} are not produced by feature layer version "
                f"{self.version!r}; the registry produces {sorted(self.columns)}. A "
                "recipe naming a column the layer does not produce fails HERE, at "
                "load, and is never trained on a silently substituted zero "
                "(the 2026-08-28 seven-hard-zeroed-features condition)."
            )

        dates = tuple(self._sessions(trading_day, lookback_trading_days))
        frames = {day: self._read(day, ctx=ctx) for day in dates}

        anchor = frames[trading_day]
        names = tuple(str(t) for t in sorted(anchor["ticker"]))
        needed = sorted(set(requested) | {"close_raw"})

        blocks: dict[str, np.ndarray] = {}
        closes = np.full((len(dates), len(names)), np.nan, dtype="float64")
        for column in needed:
            block = np.full((len(dates), len(names)), np.nan, dtype="float64")
            for row, day in enumerate(dates):
                frame = frames[day].set_index("ticker")
                if column not in frame.columns:
                    raise KeyError(
                        f"feature {column!r} is absent from {self.key(day)}, which the "
                        f"registry for version {self.version!r} says it produces. The "
                        "artifact and the registry disagree; nothing is substituted."
                    )
                series = frame[column].reindex(list(names))
                block[row, :] = series.to_numpy(dtype="float64")
            if column == "close_raw":
                closes = block
            if column in requested:
                blocks[column] = block

        forward = np.full((len(dates), len(names)), np.nan, dtype="float64")
        if label_horizon_trading_days is not None:
            if label_horizon_trading_days < 1:
                raise ValueError(
                    "label_horizon_trading_days is a count of SESSIONS and is at least "
                    "one (plan §4.12)"
                )
            settled = len(dates) - label_horizon_trading_days
            for row in range(max(settled, 0)):
                start = closes[row, :]
                end = closes[row + label_horizon_trading_days, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    forward[row, :] = np.where(start > 0, end / start - 1.0, np.nan)

        return FeaturePanel(
            dates=dates,
            names=names,
            features=blocks,
            forward_returns=forward,
            feature_version=str(self.version),
        )


def assert_units_suffixes(columns: tuple[str, ...]) -> None:
    """Refuse a bare column name.

    `AGENTS.md`: `avg_volume_20d` was emitted as a normalized ratio and
    consumed as raw shares, silently failing 901 of 903 tickers on the
    scanner liquidity gate for months. There is no grandfather list here —
    this repository carries no suppression collection at all (§11.1) — so a
    v1 column arrives in v2 renamed or not at all.
    """
    bare = sorted(c for c in columns if not c.endswith(UNITS_SUFFIXES))
    if bare:
        raise ValueError(
            f"feature column(s) {bare} carry no units suffix; every column must end in "
            f"one of {list(UNITS_SUFFIXES)}. A bare name is how `avg_volume_20d` was "
            "emitted as a ratio and consumed as raw shares."
        )


# ---------------------------------------------------------------------------
# The recipe — the immutable unit (policy §3.1).
# ---------------------------------------------------------------------------

_ESTIMATORS: tuple[str, ...] = ("ridge", "ols", "bayesian_ridge", "fixed_linear", "lightgbm")

#: `{kind: (required params, optional params)}`, exhaustive over
#: :data:`_ESTIMATORS` (`alpha-engine-config-I10695`). A parameter outside a
#: kind's set is refused at construction: a key the fitter never reads is a
#: recipe describing a fit that did not happen, and LightGBM in particular
#: accepts and silently ignores a misspelled parameter.
#:
#: Defaults below are LIBRARY defaults (LightGBM's and scikit-learn's
#: `BayesianRidge`'s), never tuned values — those live in the private
#: `alpha-engine-config/strategy/` recipes.
_ESTIMATOR_PARAMS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "ridge": (frozenset(), frozenset({"alpha"})),
    "ols": (frozenset(), frozenset()),
    "bayesian_ridge": (
        frozenset(),
        frozenset({"max_iter", "tol", "alpha_1", "alpha_2", "lambda_1", "lambda_2"}),
    ),
    "fixed_linear": (frozenset({"weights"}), frozenset({"intercept"})),
    "lightgbm": (
        frozenset({"num_boost_round", "seed"}),
        frozenset(
            {
                "objective",
                "num_leaves",
                "max_depth",
                "min_child_samples",
                "learning_rate",
                "feature_fraction",
                "bagging_fraction",
                "bagging_freq",
                "lambda_l1",
                "lambda_l2",
                "min_split_gain",
                "max_bin",
            }
        ),
    ),
}

#: LightGBM parameters the HARNESS sets and a recipe may not. Each one is what
#: makes a refit reproducible byte for byte (plan §9.1): one thread, the
#: deterministic code path, row-wise histograms, and every internal seed
#: derived from the recipe's one declared `seed`.
_LIGHTGBM_HARNESS_PARAMS: frozenset[str] = frozenset(
    {
        "num_threads",
        "deterministic",
        "force_row_wise",
        "force_col_wise",
        "bagging_seed",
        "feature_fraction_seed",
        "data_random_seed",
        "drop_seed",
        "extra_seed",
        "objective_seed",
        "verbosity",
    }
)

#: The regression objectives an M arm may declare. Each predicts a conditional
#: location of the label, which is what the slot grades; a ranking or
#: classification objective would produce a score on a different scale from
#: the one `grade_arm` and the stacked-input contract consume.
_LIGHTGBM_OBJECTIVES: frozenset[str] = frozenset({"regression", "regression_l1", "huber"})


@dataclass(frozen=True)
class EstimatorSpec:
    """Which estimator, with which hyperparameters. Part of the recipe hash."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in _ESTIMATORS:
            raise ValueError(
                f"unknown estimator {self.kind!r}; registered kinds are {list(_ESTIMATORS)}. "
                "An estimator resolved by name at runtime rather than from this closed "
                "set is an arm whose recipe does not describe what it fits."
            )
        required, optional = _ESTIMATOR_PARAMS[self.kind]
        declared = set(self.params)
        harness_owned = sorted(declared & _LIGHTGBM_HARNESS_PARAMS)
        if self.kind == "lightgbm" and harness_owned:
            raise ValueError(
                f"estimator 'lightgbm' declares harness-owned parameter(s) {harness_owned}. "
                "Threads, the deterministic path and the derived seeds are fixed by the "
                "harness so a replayed date refits to the same trees; a recipe that could "
                "set them could declare a fit no rerun reproduces."
            )
        missing = sorted(required - declared)
        if missing:
            raise ValueError(
                f"estimator {self.kind!r} requires parameter(s) {missing}; declared "
                f"{sorted(declared)}."
            )
        unknown = sorted(declared - required - optional)
        if unknown:
            raise ValueError(
                f"estimator {self.kind!r} does not read parameter(s) {unknown}; it reads "
                f"{sorted(required | optional)}. A parameter the fitter ignores is a recipe "
                "describing a fit that did not happen."
            )
        if self.kind == "lightgbm":
            rounds = self.params["num_boost_round"]
            if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
                raise ValueError(f"lightgbm num_boost_round must be an int >= 1; got {rounds!r}")
            seed = self.params["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"lightgbm seed must be an int; got {seed!r}")
            objective = self.params.get("objective", "regression")
            if objective not in _LIGHTGBM_OBJECTIVES:
                raise ValueError(
                    f"lightgbm objective {objective!r} is not one of {sorted(_LIGHTGBM_OBJECTIVES)}"
                )
        if self.kind == "fixed_linear":
            weights = self.params["weights"]
            if not isinstance(weights, dict) or not weights:
                raise ValueError(
                    "fixed_linear weights must be a non-empty {column: weight} mapping; "
                    f"got {weights!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": dict(self.params)}


@dataclass(frozen=True)
class TrainingWindowSpec:
    """The training-window RULE, fixed at registration (policy §3.1)."""

    kind: str = "expanding"
    min_trading_days: int = 504

    def __post_init__(self) -> None:
        if self.kind not in ("expanding", "rolling"):
            raise ValueError(f"training_window.kind must be expanding|rolling; got {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "min_trading_days": self.min_trading_days}


@dataclass(frozen=True)
class CPCVSpec:
    """Combinatorial purged cross-validation parameters (López de Prado)."""

    n_groups: int = 6
    k_test: int = 2
    embargo_trading_days: int = 2

    def __post_init__(self) -> None:
        if self.k_test < 1 or self.k_test >= self.n_groups:
            raise ValueError(
                f"k_test must be in [1, n_groups); got k_test={self.k_test}, "
                f"n_groups={self.n_groups}"
            )
        if self.embargo_trading_days < 0:
            raise ValueError("embargo_trading_days must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_groups": self.n_groups,
            "k_test": self.k_test,
            "embargo_trading_days": self.embargo_trading_days,
        }


@dataclass(frozen=True)
class ModelRecipe:
    """One M arm. Its id is the hash of this spec (policy §3.1).

    Editing any field below produces a different id, so an edited recipe
    cannot inherit a track record. A refit on `refit_cadence_trading_days`
    changes nothing here — same id, continuous series.
    """

    name: str
    features: tuple[str, ...]
    estimator: EstimatorSpec
    label_horizon_trading_days: int
    refit_cadence_trading_days: int
    training_window: TrainingWindowSpec
    cpcv: CPCVSpec
    registered_at: str
    #: Typed input references (`alpha-engine-config-I9777`). Empty for every
    #: arm whose whole design matrix comes from the feature layer, which is
    #: why it is absent from :attr:`spec` when empty — see that property.
    inputs: tuple[InputRef, ...] = ()
    #: The share of the training block's ticker-rows this arm tolerates losing
    #: to an incomplete feature vector before the fit refuses. `None` means
    #: the arm declares none and is held to
    #: :data:`DEFAULT_MAX_INCOMPLETE_ROW_RATIO`.
    #: A stacked base's unscored names are incomplete rows too and consume this
    #: SAME allowance alongside genuinely null features: both remove rows from
    #: the training block, and the declared limit bounds their combined loss.
    #:
    #: A TUNED number and therefore a private-tree one: how much of a
    #: cross-section an arm may lose and still be the arm that was
    #: pre-registered is a belief about that arm's hypothesis, not a property
    #: of the harness. It is read here, defaulted here, and set in
    #: `alpha-engine-config/strategy/`.
    max_incomplete_row_ratio: float | None = None
    #: What the arm is FITTED to (`alpha-engine-config-I10695`). `None` is the
    #: slot's forward return, which every arm is graded against.
    #: `abs_forward_return` is a MAGNITUDE head — v1's volatility L1, whose
    #: output is a stacked input and never a directional ranking.
    #: :data:`FACTOR_RESIDUAL_TARGET` is the forward return net of its
    #: point-in-time beta/sector/size exposure (`alpha-engine-config-I11791`).
    #: Grading is unchanged by this field: it scores every arm against the
    #: signed forward return, so a magnitude head cannot win the slot on the
    #: strength of predicting how far a name moves.
    target: str | None = None
    #: The trailing window, in SESSIONS, over which a
    #: :data:`FACTOR_RESIDUAL_TARGET` arm estimates each name's factor betas
    #: (`alpha-engine-config-I11791`). REQUIRED with that target and refused
    #: with any other: a beta window is a tuned belief about how fast
    #: exposures drift, so it is pre-registered with the arm rather than
    #: defaulted by the harness, where a changed default would re-define every
    #: such arm without moving its id.
    factor_beta_window_trading_days: int | None = None
    #: Cross-sectionally residualize every design column on the same
    #: point-in-time factor betas before fitting and scoring
    #: (:func:`neutralize_cross_section`). Only with
    #: :data:`FACTOR_RESIDUAL_TARGET`, whose panel is the one that carries the
    #: betas; a label stripped of factor return fitted on features that still
    #: carry factor exposure spends its capacity re-learning the exposure.
    neutralize_features: bool = False
    supersedes: str | None = None
    slot: str = "m"
    #: The v1 model this arm descends from, as v1 names it (a zoo
    #: `served_version` such as `v3.0-meta-2026-08-14-119e069b`, or a v1 spec
    #: id). PROVENANCE ONLY, exactly like :attr:`source_key`: it is outside
    #: :attr:`spec`, so it never moves the id, and it is not a series link —
    #: a v2 arm starts its own series. Its one reader is `crucible
    #: migrate.history`, which maps v1's serving M champion onto the recipe
    #: that reproduces it (`crucible.migrate.served_model_recipe`,
    #: `alpha-engine-config-I10961` deliverable 2). Until that reader existed
    #: the loader accepted the key and dropped the value.
    supersedes_v1: str | None = None
    #: Where these bytes were read from — a checkout path or a store key.
    #: Provenance, exactly as `crucible.slots.arms.ArmSpec.source_key` is, and
    #: deliberately outside :attr:`spec`: which tree a recipe was read from is
    #: not what it computes, and hashing it would give one recipe two ids.
    source_key: str = ""

    def __post_init__(self) -> None:
        # alpha-engine-config-I9821: this guard predates `inputs` (I9777) — a
        # PURE meta-learner (every design column a `predictions[...]` input,
        # `features == ()`) is a real, intended arm shape (the canonical
        # stacking ensemble), and `not self.features` refused it outright.
        # The refusal itself is still correct and still required: an arm
        # with NEITHER features nor inputs has an empty design matrix and
        # cannot be fit. Testing `design_columns` (the union both
        # `assert_units_suffixes` calls below and the duplicate check already
        # use) is the union this guard should have been checking all along.
        if not self.design_columns:
            raise ValueError(f"arm {self.name!r} declares no design columns")
        assert_units_suffixes(self.features)
        assert_units_suffixes(tuple(r.column for r in self.inputs))
        duplicates = sorted({c for c in self.design_columns if self.design_columns.count(c) > 1})
        if duplicates:
            raise ValueError(
                f"arm {self.name!r} declares column(s) {duplicates} more than once across "
                "`features` and `inputs`. A design matrix with a column twice is exactly "
                "collinear, and the normal equations answer it with an arbitrary split of "
                "one coefficient across two."
            )
        if self.target is not None and self.target not in TARGETS:
            raise ValueError(
                f"arm {self.name!r}: target={self.target!r} is not one of {list(TARGETS)}"
            )
        if self.target == FACTOR_RESIDUAL_TARGET:
            if self.factor_beta_window_trading_days is None:
                raise ValueError(
                    f"arm {self.name!r}: target={FACTOR_RESIDUAL_TARGET!r} needs "
                    "`factor_beta_window_trading_days` — the trailing session count its "
                    "factor betas are estimated over. It is part of what the label IS, so "
                    "it is declared and hashed, never defaulted."
                )
            if self.factor_beta_window_trading_days < MIN_FACTOR_BETA_WINDOW_TRADING_DAYS:
                raise ValueError(
                    f"arm {self.name!r}: factor_beta_window_trading_days="
                    f"{self.factor_beta_window_trading_days} is below "
                    f"{MIN_FACTOR_BETA_WINDOW_TRADING_DAYS}. A time-series regression on a "
                    "handful of sessions fits the noise of the window, and its residual "
                    "is then the label minus that noise."
                )
        else:
            stray = [
                key
                for key, declared in (
                    (
                        "factor_beta_window_trading_days",
                        self.factor_beta_window_trading_days is not None,
                    ),
                    ("neutralize_features", self.neutralize_features),
                )
                if declared
            ]
            if stray:
                raise ValueError(
                    f"arm {self.name!r}: {stray} only mean something with "
                    f"target={FACTOR_RESIDUAL_TARGET!r}, whose panel carries the factor "
                    f"betas; target={self.target!r} has none, so the declaration would be "
                    "accepted and ignored."
                )
        if self.estimator.kind == "fixed_linear":
            weighted = set(self.estimator.params["weights"])
            if weighted != set(self.design_columns):
                raise ValueError(
                    f"arm {self.name!r}: fixed_linear weights name {sorted(weighted)} but the "
                    f"design columns are {sorted(self.design_columns)}. A column with no "
                    "weight, or a weight on a column the arm does not read, is a formula "
                    "the recipe does not describe."
                )
        if self.label_horizon_trading_days < 1:
            raise ValueError("label_horizon_trading_days must be >= 1 (trading days, §4.12)")
        if self.refit_cadence_trading_days < 1:
            raise ValueError("refit_cadence_trading_days must be >= 1 (trading days, §4.12)")
        if self.max_incomplete_row_ratio is not None and not (
            0.0 <= self.max_incomplete_row_ratio < 1.0
        ):
            raise ValueError(
                f"arm {self.name!r}: max_incomplete_row_ratio="
                f"{self.max_incomplete_row_ratio!r} is outside [0, 1). It is the SHARE of "
                "the training block that may be dropped for an incomplete feature vector; "
                "a value of 1 or above is a ceiling nothing can breach, which is the same "
                "as having none."
            )
        try:
            dt.date.fromisoformat(self.registered_at)
        except ValueError as exc:
            raise ValueError(
                f"arm {self.name!r}: registered_at={self.registered_at!r} is not an ISO date. "
                "It is the arm's out-of-sample clock (plan §9.1) — the grader refuses to "
                "score a date before it — so an unparseable one is not a cosmetic defect."
            ) from exc

    @property
    def design_columns(self) -> tuple[str, ...]:
        """Every column of this arm's design matrix, in fit order.

        `spec.features` first, then one column per `predictions[...]` input.
        One accessor, so the fitter, the trainability check and the panel
        builder cannot disagree about what the arm actually reads.
        """
        return tuple(self.features) + tuple(r.column for r in self.inputs)

    @property
    def spec(self) -> dict[str, Any]:
        """The canonical spec the arm id hashes. Order-independent by key.

        ``registered_at`` is deliberately NOT hashed, exactly as
        `crucible.slots.arms.ArmSpec.spec` omits it: it says when the arm
        started accumulating evidence, not what it computes. Hashing it would
        make re-registering an arm produce a new id and orphan its series.

        **There is no ``feature_version`` key here** (`alpha-engine-config-
        I9801`). The recipe's inputs are already pinned by `features` and
        `inputs`, which ARE hashed; which feature-layer artifact a run
        actually reads is resolved at produce time, not declared by the
        recipe, and is recorded as the run's lineage — `crucible.slots.
        cycle.run_produce` (the production path for every slot, M included)
        calls ``ctx.record_input(features_key(feature_version, day), ...)``,
        so the layer's resolved version is embedded in the recorded key
        (``features/<version>/<day>.parquet``) inside ``inputs[]`` on the
        run's own manifest (``runs/{job}/{day}/run.json``). R and M are
        asserted to record the SAME entry, byte-for-byte, by
        `tests/test_feature_layer_input_identity.py`. (`FeatureLayerSource`
        /`FeaturePanel.feature_version` resolve and carry the same version
        through :func:`design_panel` and :func:`grade_arm` for training and
        grading; :func:`produce_arm_predictions` also threads it into the
        `arm_predictions.v1` artifact, but that function has no production
        caller today — `cycle.run_produce`'s `ctx.record_input` is the
        lineage that is actually live.) Hashing a catalogue version into this
        spec instead would mean an unrelated feature added to the catalogue
        re-ids every M arm and orphans its score series — worse than the
        stale-and-unread field it would replace.
        """
        payload: dict[str, Any] = {
            "features": list(self.features),
            "estimator": self.estimator.to_dict(),
            "label_horizon_trading_days": self.label_horizon_trading_days,
            "refit_cadence_trading_days": self.refit_cadence_trading_days,
            "training_window": self.training_window.to_dict(),
            "cpcv": self.cpcv.to_dict(),
        }
        if self.inputs:
            # Emitted ONLY when declared. A key that always appeared would
            # re-hash every arm already registered and orphan its score
            # series the moment this field shipped (policy §3.1).
            payload["inputs"] = [r.text for r in self.inputs]
        if self.max_incomplete_row_ratio is not None:
            # Same rule, same reason. It IS hashed once declared — how much of
            # a cross-section an arm may lose and still be itself is part of
            # what the arm is, so changing it is a different arm — but an arm
            # that declares none keeps the id it registered under.
            payload["max_incomplete_row_ratio"] = float(self.max_incomplete_row_ratio)
        if self.target is not None:
            # Same rule again: an arm fitted to the forward return keeps the
            # id it registered under before this field existed.
            payload["target"] = self.target
        if self.factor_beta_window_trading_days is not None:
            payload["factor_beta_window_trading_days"] = int(self.factor_beta_window_trading_days)
        if self.neutralize_features:
            payload["neutralize_features"] = True
        return payload

    @property
    def resolved_max_incomplete_row_ratio(self) -> float:
        """The ceiling this arm is actually held to — declared or default."""
        if self.max_incomplete_row_ratio is None:
            return DEFAULT_MAX_INCOMPLETE_ROW_RATIO
        return float(self.max_incomplete_row_ratio)

    @property
    def arm_id(self) -> str:
        return derive_arm_id(self.slot, self.name, self.spec)


#: Every field a recipe must declare before its first score (plan §9.1
#: pre-registration). Missing any of them and the arm does not register.
REQUIRED_RECIPE_FIELDS: tuple[str, ...] = (
    "features",
    "estimator",
    "label_horizon_trading_days",
    "refit_cadence_trading_days",
    "training_window",
    "cpcv",
)

#: Every key a filed M recipe's `spec:` may declare (`alpha-engine-config-
#: I9944`) — the required fields above, plus `inputs`, the one optional
#: stacked-input declaration `load_model_recipes` also reads
#: (`alpha-engine-config-I9777`). A key outside this set is accepted-and-
#: ignored nowhere: it is a guarantee the loader cannot honour, and the
#: loader refuses it by name.
M_SPEC_KEYS: frozenset[str] = frozenset(
    {
        *REQUIRED_RECIPE_FIELDS,
        "inputs",
        "max_incomplete_row_ratio",
        "target",
        "factor_beta_window_trading_days",
        "neutralize_features",
    }
)

#: Every top-level key a filed M recipe may declare (`alpha-engine-config-
#: I9944`) — named explicitly in the issue rather than derived, because
#: `supersedes_v1` is provenance-only and read by `crucible migrate.history`,
#: not by this loader, and a derivation off this module's own reads would
#: miss it.
M_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"slot", "name", "registered_at", "supersedes", "supersedes_v1", "notes", "spec"}
)


#: The metric a refused arm emits, one row per arm, on the manifest of
#: whatever job loaded the slot. Named rather than spelled at the call site so
#: a console adapter and a test read the same literal.
ARM_REFUSED_METRIC = "arm_refused_at_registration"


@dataclass(frozen=True)
class SlotRecipes:
    """What a slot directory REGISTERS and what it REFUSES, side by side.

    `alpha-engine-config-I9955`. Until this type existed the loader returned
    a tuple and threw on the first unbuildable arm, so a directory carrying
    one arm that will not be producible until phase 5 registered nothing at
    all — and Brian's `alpha-engine-config-I9808` ruling (b), whose entire
    justification is that the M slot accumulates evidence BEFORE phase 5,
    accumulated none.

    Returning both halves is what makes the refusal impossible to drop by
    accident: a caller cannot iterate this object as if it were the recipe
    list, so every call site is made to say what it does with :attr:`refused`
    rather than inheriting silence from a tuple that no longer mentions it.
    """

    registered: tuple[ModelRecipe, ...]
    refused: tuple[InputRefusal, ...] = ()

    def __post_init__(self) -> None:
        overlap = {r.name for r in self.registered} & {r.arm for r in self.refused}
        if overlap:
            raise ValueError(
                f"arm(s) {sorted(overlap)} appear as both registered and refused. An arm is "
                "one or the other; a set that says both renders as healthy on whichever "
                "surface reads the registered half first."
            )

    @property
    def unservable(self) -> bool:
        """True iff NOTHING registered while something was refused (plan §5.3).

        Deliberately not `not self.registered`: an EMPTY directory registers
        nothing and refuses nothing, and calling that `unservable` would page
        for a slot nobody has written an arm for yet — an absence condition,
        which `crucible.alerts` already owns.
        """
        return not self.registered and bool(self.refused)

    def refusal_metrics(
        self, *, slot: str = "m", now: dt.datetime | None = None
    ) -> list[dict[str, Any]]:
        """One MetricRecord per refused arm, naming the arm and its input.

        This is deliverable 2 of `alpha-engine-config-I9955` and it is what
        keeps a per-arm refusal from being quieter than the slot-wide
        exception it replaces: the arm and the exact unresolvable input reach
        the manifest — and through it the console and the board — with the
        same precision the exception carried.

        **Reached by no scheduled job yet** (`alpha-engine-config-I9957`): the
        rows are well-formed and schema-validated, and the only caller of
        :func:`load_model_recipes` is `tests/`. See that function's docstring
        for the measurement and the phase-3 blocker.

        ``status`` is `unservable`, the arena's own vocabulary (plan §7:
        "`unmeasurable` and `unservable` are first-class statuses"), forwarded
        verbatim rather than re-encoded into a second word that would drift
        from the first.
        """
        stamp = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return [
            {
                "name": ARM_REFUSED_METRIC,
                "module": f"crucible.slots.{slot}",
                "metric_type": "count",
                "value": float(len(refusal.unresolvable)),
                "unit": "inputs",
                "n_floor": 1,
                "status": "unservable",
                "status_reason": (
                    f"slot {slot}: arm {refusal.arm!r} is refused at registration and cannot "
                    f"be graded; unresolvable input(s) {list(refusal.unresolvable)}. "
                    f"{refusal.reason}"
                ),
                "source_path": f"strategy/arms/{slot}/{refusal.arm}.yaml",
                "last_updated_utc": stamp,
            }
            for refusal in self.refused
        ]


def _parse_bool(value: Any, *, field: str, origin: str) -> bool:
    """A YAML boolean, refused when it is anything else.

    `bool("false")` is ``True``; a recipe whose string is read as its
    opposite is an arm nobody declared.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{origin}: spec.{field} must be true or false; got {value!r}")
    return value


def _parse_model_recipe(payload: bytes, origin: str) -> ModelRecipe:
    """One recipe document, from wherever its bytes came from.

    Split out of :func:`load_model_recipes` so a checkout and the strategy
    tree synced into the store are read by ONE parser: two parsers is how a
    recipe that loads on a laptop refuses on the box, and the box is where
    the scheduled M cycle runs.
    """
    document = yaml.safe_load(payload.decode("utf-8")) or {}
    spec = document.get("spec") or {}
    missing = [f for f in REQUIRED_RECIPE_FIELDS if f not in spec]
    if "registered_at" not in document:
        # Top-level, beside `name` and `slot` and outside the hashed
        # `spec`, mirroring `crucible.slots.arms`. One shape for one fact.
        missing = [*missing, "registered_at"]
    if missing:
        raise ValueError(
            f"{origin}: recipe is missing pre-registration field(s) {missing}. Plan §9.1: "
            "an arm declares its slot, recipe and lineage BEFORE its first score, and "
            "missing fields mean the arm does not register — a half-declared arm's "
            "verdicts cannot be interpreted later."
        )
    refuse_unknown_keys(
        path=origin,
        keys=set(document),
        vocabulary=M_TOP_LEVEL_KEYS,
        level="top-level recipe",
        slot_label="M",
    )
    refuse_unknown_keys(
        path=origin,
        keys=set(spec),
        vocabulary=M_SPEC_KEYS,
        level="spec",
        slot_label="M",
    )
    return ModelRecipe(
        slot=document.get("slot", "m"),
        name=document["name"],
        features=tuple(spec["features"]),
        estimator=EstimatorSpec(
            kind=spec["estimator"]["kind"],
            params={k: v for k, v in spec["estimator"].items() if k != "kind"},
        ),
        label_horizon_trading_days=int(spec["label_horizon_trading_days"]),
        refit_cadence_trading_days=int(spec["refit_cadence_trading_days"]),
        training_window=TrainingWindowSpec(**spec["training_window"]),
        cpcv=CPCVSpec(**spec["cpcv"]),
        registered_at=str(document["registered_at"]),
        inputs=tuple(parse_input_ref(t) for t in (spec.get("inputs") or ())),
        max_incomplete_row_ratio=(
            None
            if spec.get("max_incomplete_row_ratio") is None
            else float(spec["max_incomplete_row_ratio"])
        ),
        target=None if spec.get("target") is None else str(spec["target"]),
        factor_beta_window_trading_days=(
            None
            if spec.get("factor_beta_window_trading_days") is None
            else int(spec["factor_beta_window_trading_days"])
        ),
        neutralize_features=_parse_bool(
            spec.get("neutralize_features", False), field="neutralize_features", origin=origin
        ),
        supersedes=document.get("supersedes"),
        supersedes_v1=(
            None if document.get("supersedes_v1") is None else str(document["supersedes_v1"])
        ),
        source_key=origin,
    )


def read_model_recipes(
    directory: Path | str | None = None, *, store: Any = None
) -> tuple[ModelRecipe, ...]:
    """Every M recipe FILED under ``directory`` (or the synced store tree),
    parsed and sorted by file name — registrable or not.

    The parse half of :func:`load_model_recipes`, which partitions this by
    producibility. It exists on its own for the one reader that needs the
    whole DECLARED graph rather than the registrable half of it: `crucible
    migrate.history` identifies which recipe reproduces v1's served model by
    the `predictions[...]` edges between the recipes descending from it, and
    reading those edges off the registrable half alone would let a refused
    stacker drop out and a leg of it be mistaken for the model
    (`alpha-engine-config-I10961` deliverable 2).
    """
    if (directory is None) == (store is None):
        raise ValueError(
            "load_model_recipes reads EITHER a checkout (`directory`) or the strategy "
            "tree synced into the store (`store`), and needs exactly one of them. "
            "Neither is a caller that resolved no source and would register nothing; "
            "both is two trees that can disagree about what the slot declares."
        )
    recipes: list[ModelRecipe] = []
    if directory is not None:
        for path in sorted(Path(directory).glob("*.yaml")):
            recipes.append(_parse_model_recipe(path.read_bytes(), str(path)))
    else:
        prefix = strategy_arms_prefix("m")
        for key in sorted(store.list_keys(prefix)):
            if key.endswith(".yaml"):
                recipes.append(_parse_model_recipe(store.get_bytes(key), key))
    return tuple(recipes)


def load_model_recipes(
    directory: Path | str | None = None,
    *,
    store: Any = None,
    feature_columns: tuple[str, ...] | None = None,
) -> SlotRecipes:
    """Load every `*.yaml` M recipe under ``directory``, sorted by name.

    **Either a checkout or the store, exactly as `load_arm_specs` resolves
    U and R** (`alpha-engine-config-I9957`, blocker 3 of the 2026-09-04
    re-scope). Until this parameter existed the loader accepted a filesystem
    `Path` and nothing else, so the M cycle job — which runs on a spot box
    with no `alpha-engine-config` checkout — could not have read its own
    recipes from where they actually are. ``store`` reads
    `strategy/current/arms/m/*.yaml` (`crucible.keys.strategy_arms_prefix`),
    the same synced tree `load_arm_specs` reads for U and R.

    The directory is `alpha-engine-config/strategy/arms/m/` in production —
    recipes are strategy content and live in the private repository
    (`repository-tiering-policy` test 2). This repository holds the shape.

    **Loading is registration, and registration validates PRODUCIBILITY**
    (`alpha-engine-config-I9777`). Until this check existed the loader
    validated shape alone, so `sota_directional_combine` — which declared two
    columns that are another model's output and have no feature-layer
    producer — registered cleanly and then failed deep inside
    `FeatureLayerSource.panel()` at grading time. An arm nobody can grade is
    indistinguishable, on every surface, from an arm nobody has graded yet;
    that is the failure mode this refusal makes structurally impossible.

    **The refusal is PER ARM** (`alpha-engine-config-I9955`). It used to end
    the load, so one arm declaring an input nothing can produce refused the
    whole directory — three arms in `alpha-engine-config/strategy/arms/m/`,
    one unbuildable until phase 5, and none of the three loaded. The refusal
    itself is unchanged and is not softened: a refused arm does not register,
    it is returned as an :class:`~crucible.slots.inputs.InputRefusal` naming
    the exact unresolvable input, and :meth:`SlotRecipes.refusal_metrics`
    renders it as a MetricRecord for the loading job's manifest. What changed
    is the blast radius.

    **This function has NO production caller** (`alpha-engine-config-I9957`,
    measured 2026-09-04 on `main` 32933bf; the whole of this module's
    ``__all__`` is in the same position). `crucible.track_a._slot_module`
    refuses slots `m` and `s` by design until phase 3, so `experiment.run
    --slot m` and `experiment.grade --slot m` — both declared weekly-arc
    stages — exit non-zero, and the refusal metrics above therefore reach no
    manifest a scheduled run ever writes. `tests/test_slot_inputs_wiring.py::
    TestTheModelPathIsNotDeclaredAndLeftUnwired` pins that as a measured gap
    and goes red the day it closes. Read every "…on the manifest" sentence in
    this module against that fact until the M cycle job exists.

    When NOTHING registers the slot is `unservable` and
    :class:`~crucible.slots.inputs.SlotUnservableError` is raised — which,
    once a job does load the slot, reaches `crucible.runner.run_job`'s
    `try/finally`, writes a `status: failed` manifest, and pages through the
    existing failure condition. A slot with one good arm and one refused arm
    SERVES and reports the refusal, which is the honest reading and the one that lets
    Brian's `alpha-engine-config-I9808` ruling (b) accumulate the evidence it
    was chosen for.

    A dependency CYCLE still refuses the whole slot: a cycle is a property of
    the graph, not of one member, and so is two files sharing a name.

    ``feature_columns`` defaults to the live catalogue, exactly as
    :class:`FeatureLayerSource` resolves its version rather than taking one
    from a consumer. It is a parameter only so a test can state a small
    catalogue explicitly — never so a caller can opt out, which is why there
    is no value of it that disables the check.
    """
    recipes = read_model_recipes(directory, store=store)

    if feature_columns is None:
        from crucible.features import CATALOG  # noqa: PLC0415

        feature_columns = tuple(f.name for f in CATALOG)
    registered, refused = partition_producible(recipes, feature_columns=feature_columns)
    result = SlotRecipes(registered=tuple(registered), refused=refused)
    if result.unservable:
        raise SlotUnservableError(refused)
    return result


# ---------------------------------------------------------------------------
# Fitting.
# ---------------------------------------------------------------------------

#: A design column whose standard deviation is below this is degenerate. It is
#: an absolute floor on a z-scored/ratio feature, deliberately: the 2026-08-28
#: condition was columns hard-ZEROED, and a relative test against the column's
#: own scale cannot see a column that has no scale.
DEGENERATE_STD = 1e-9


def design_panel(
    recipe: ModelRecipe,
    *,
    source: FeatureLayerSource,
    trading_day: str,
    recipes: Sequence[ModelRecipe] = (),
    store: Any = None,
    lookback_trading_days: int = 0,
    ctx: Any = None,
    attribution: Any = None,
    strategy_dir: Path | str | None = None,
) -> FeaturePanel:
    """The ONE way to obtain a panel an M arm can be fitted on.

    `alpha-engine-config-I9777` was filed because a stacked arm registered
    and could never be graded. The first fix moved the refusal from
    `FeatureLayerSource.panel()` to `FeaturePanel.column()` and declared a
    producer and a stacker that no production code called — the same defect,
    one frame later. This function is the seam that was missing: it reads the
    feature layer for the arm's `spec.features` and then materialises every
    `spec.inputs` reference through
    :func:`crucible.slots.inputs.resolve_declared_inputs`, so a panel handed
    to :func:`train_arm` or :func:`grade_arm` carries the arm's WHOLE design
    matrix or the call already failed.

    **A :data:`FACTOR_RESIDUAL_TARGET` arm also gets its label here**
    (`alpha-engine-config-I11791`): the layer is read
    `factor_beta_window_trading_days` sessions deeper, with ``close_raw``,
    and :func:`factor_residual_panel` builds the residual label and trims the
    extra sessions back off — so the panel spans the same sessions it would
    for any other arm. ``attribution`` is the factor spec; when ``None`` it is
    read from ``strategy_dir`` or the store exactly as the S slot reads it.
    With `neutralize_features`, every design column — stacked inputs included
    — is then residualized on the same betas (:func:`neutralize_cross_
    section`), once, here, so the fit, the walk-forward and the serving row
    all read the same neutralized values.

    **Base ids are resolved here, from the loaded recipe set.** The caller
    never supplies them, so the mapping cannot name an arm other than the one
    the recipe declared; :func:`crucible.slots.inputs.stack_prediction_columns`
    asserts the same property again on the value it receives, because a check
    that only holds when one caller behaves is not a property of the code.

    ``recipes`` is the slot's loaded set — what
    :func:`load_model_recipes` returned. It is required only when the arm
    declares prediction inputs; an arm whose design matrix is entirely the
    feature layer needs no graph and passes none.
    """
    columns = tuple(recipe.features)
    if not columns and not recipe.inputs:
        # `ModelRecipe.__post_init__` already refuses this at registration.
        # Asserted again HERE, typed, because until `alpha-engine-config
        # -I11021` the condition arrived as `FeatureLayerSource.panel()`'s
        # bare `ValueError` — untyped, so no per-arm loop could tell it from
        # a broken feature layer, so it ended the whole slot.
        raise EmptyDesignMatrixError(
            f"arm {recipe.name!r} resolves no design column: it declares neither "
            "`spec.features` nor `spec.inputs`, so there is nothing to fit. The arm is "
            "refused and named; the slot's remaining arms are unaffected.",
            arm=recipe.name,
            unresolvable=("spec.features", "spec.inputs"),
        )
    if recipe.target == FACTOR_RESIDUAL_TARGET:
        params = (
            attribution
            if attribution is not None
            else _load_factor_spec(
                recipe,
                store=store if store is not None else source.store,
                strategy_dir=strategy_dir,
            )
        )
        raw = source.panel(
            trading_day=trading_day,
            columns=tuple(dict.fromkeys((*columns, "close_raw"))),
            lookback_trading_days=lookback_trading_days
            + int(recipe.factor_beta_window_trading_days or 0),
            label_horizon_trading_days=recipe.label_horizon_trading_days,
            ctx=ctx,
        )
        panel, betas = factor_residual_panel(recipe, raw, params)
        if recipe.inputs:
            panel = resolve_declared_inputs(
                panel,
                store=store if store is not None else source.store,
                recipe=recipe,
                base_arm_ids=_base_arm_ids(recipe, recipes),
                ctx=ctx,
            )
        if not recipe.neutralize_features:
            return panel
        neutral = {
            column: neutralize_cross_section(panel.column(column), betas)
            for column in recipe.design_columns
        }
        return replace(panel, features={**panel.features, **neutral})
    panel = (
        source.label_panel(
            trading_day=trading_day,
            lookback_trading_days=lookback_trading_days,
            label_horizon_trading_days=recipe.label_horizon_trading_days,
            ctx=ctx,
        )
        if not columns
        # A PURE meta-learner (`alpha-engine-config-I9821`): every design
        # column is a `predictions[...]` input, so the layer is read for the
        # date axis and the label alone. `resolve_declared_inputs` below
        # completes the design matrix and `_assert_inputs_resolved` refuses a
        # fit where it did not.
        else source.panel(
            trading_day=trading_day,
            columns=columns,
            lookback_trading_days=lookback_trading_days,
            label_horizon_trading_days=recipe.label_horizon_trading_days,
            ctx=ctx,
        )
    )
    if not recipe.inputs:
        return panel
    if store is None:
        store = source.store
    return resolve_declared_inputs(
        panel,
        store=store,
        recipe=recipe,
        base_arm_ids=_base_arm_ids(recipe, recipes),
        ctx=ctx,
    )


# ---------------------------------------------------------------------------
# The factor-residual target (`alpha-engine-config-I11791`).
# ---------------------------------------------------------------------------


def point_in_time_factor_betas(
    stock_log_returns: np.ndarray, factor_log_returns: np.ndarray, *, window: int
) -> np.ndarray:
    """Each name's factor betas on each session, from the TRAILING window only.

    ``stock_log_returns`` is ``(T, N)`` and ``factor_log_returns`` ``(T, k)``,
    both one-session log returns on the panel's own session axis (row ``j``
    is the return from close ``j - 1`` to close ``j``). The betas on row ``i``
    are the OLS slopes, with an intercept, of the ``window`` returns on rows
    ``i - window + 1 .. i`` — returns realized by the close of session ``i``,
    which is the label's START. Nothing at or after row ``i + 1`` enters, so
    the exposure a label is stripped of is one that could have been estimated
    on the day the prediction was made; ``TestNoLookAhead`` asserts it by
    truncation.

    The intercept is estimated and DISCARDED: it is the name's own drift, which
    is stock-specific return, and removing it would strip from the label the
    very thing the arm exists to predict.

    A window with any non-finite FACTOR return leaves the whole row NULL, and
    a name with any non-finite return in the window leaves that name NULL on
    that row — an unmeasurable beta is not a beta of zero, and a zero would
    leave the factor's whole move in the residual without saying so. Collinear
    proxies (sector ETFs move with the market) are solved by `lstsq`'s
    minimum-norm solution, as `nousergon_lib.quant.factor_risk` does: the
    per-factor split is then not identified, but the TOTAL explained return —
    the only thing the residual depends on — is.
    """
    n_dates, n_names = stock_log_returns.shape
    if factor_log_returns.shape[0] != n_dates:
        raise ValueError(
            f"{factor_log_returns.shape[0]} factor session(s) against {n_dates} stock "
            "session(s); the two return blocks must share the panel's session axis"
        )
    n_factors = factor_log_returns.shape[1]
    if window < n_factors + 2:
        raise ValueError(
            f"a {window}-session window cannot determine {n_factors} betas and an "
            "intercept; it needs at least k + 2 sessions"
        )
    betas = np.full((n_dates, n_names, n_factors), np.nan)
    design_ones = np.ones((window, 1))
    for i in range(window - 1, n_dates):
        lo = i - window + 1
        factors = factor_log_returns[lo : i + 1]
        if not np.isfinite(factors).all():
            continue
        block = stock_log_returns[lo : i + 1]
        complete = np.isfinite(block).all(axis=0)
        if not complete.any():
            continue
        design = np.hstack([design_ones, factors])
        coef, *_ = np.linalg.lstsq(design, block[:, complete], rcond=None)
        betas[i, complete, :] = coef[1:].T
    return betas


def _log_closes(closes: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(closes > 0, closes, np.nan))


def factor_residual_panel(
    recipe: ModelRecipe, panel: FeaturePanel, params: Any
) -> tuple[FeaturePanel, np.ndarray]:
    """``panel`` with its :data:`FACTOR_RESIDUAL_TARGET` label, and the betas.

    ``panel`` must carry ``close_raw`` and reach ``recipe.
    factor_beta_window_trading_days`` sessions further back than the window
    the arm trains on; :func:`design_panel` reads it that way. ``params`` is
    the fleet's :class:`crucible.attribution.AttributionFactorParams` — the
    SAME beta/sector/size proxy spec the S slot's book is attributed against,
    deliberately not a per-arm choice: an arm able to pick its own factors
    could pick a set that leaves whatever it predicts in the residual.

    **The label.** For session ``t`` and horizon ``h``::

        y_res[t, n] = log(1 + R[t, n]) - sum_k beta[t, n, k] * F_k(t -> t + h)

    where ``R`` is the panel's own forward simple return (close ``t`` to
    close ``t + h``), ``F_k`` is factor ``k``'s forward log return over the
    SAME sessions (a spread factor's is its long leg's minus its short leg's),
    and ``beta[t]`` is :func:`point_in_time_factor_betas` over the
    ``factor_beta_window_trading_days`` one-session log returns ending at
    close ``t``. Log returns, so a factor model linear in daily returns is
    linear over the horizon too and the decomposition is exact rather than a
    compounding approximation; the v1 champion's anchor is a 21-session LOG
    alpha, so the served number keeps those units.

    **Why there is no look-ahead.** The betas use returns realized by close
    ``t``. The factor returns over ``t -> t + h`` are not a prediction input:
    they are part of the realized return being decomposed, exactly as the
    label's own ``R`` is, and they settle on the same session — so the purge
    :func:`settled_training_days` already applies to ``R`` covers them.

    **Returned trimmed.** The first ``factor_beta_window_trading_days`` rows
    have no full window behind them; they are dropped so every row the arm
    trains on carries a label, rather than counted against the arm's
    incomplete-row ceiling as if the layer had failed. ``close_raw`` is
    dropped too unless the recipe declares it as a feature.

    :attr:`FeaturePanel.forward_returns` is NOT touched. It is what every arm
    is graded against, and this label is only what this arm is fitted to.
    """
    window = recipe.factor_beta_window_trading_days
    if window is None:
        raise ValueError(f"arm {recipe.name!r} declares no factor_beta_window_trading_days")
    closes = panel.column("close_raw")
    index = {name: i for i, name in enumerate(panel.names)}
    factor_names = tuple(sorted(params.factors))
    proxies = sorted(
        {p for f in params.factors.values() for p in (f.proxy, f.short_proxy) if p is not None}
    )
    absent = [p for p in proxies if p not in index]
    if absent:
        raise FactorResidualUnavailableError(
            f"arm {recipe.name!r}: factor proxy(ies) {absent} named by the attribution spec "
            f"are not in the feature layer's cross-section on {panel.dates[-1]}. The layer "
            "carries a proxy only when the spec declares it at compile time "
            "(`crucible.data.daily`); no factor return is invented for a missing one.",
            arm=recipe.name,
            unresolvable=tuple(absent),
        )
    log_closes = _log_closes(closes)
    unpriced: dict[str, list[str]] = {}
    for proxy in proxies:
        priced = np.isfinite(log_closes[:, index[proxy]])
        missing = [d for d, ok in zip(panel.dates, priced, strict=True) if not ok]
        if missing:
            unpriced[proxy] = missing
    if unpriced:
        raise FactorResidualUnavailableError(
            f"arm {recipe.name!r}: factor proxy(ies) carry no close on session(s) the betas "
            f"or the label need: "
            f"{ {p: [days[0], days[-1], len(days)] for p, days in unpriced.items()} } "
            "([first, last, count]). A zero factor return would leave that factor's move in "
            "the residual, so the arm is refused rather than fitted on one.",
            arm=recipe.name,
            unresolvable=tuple(sorted(unpriced)),
        )

    n_dates = len(panel.dates)
    daily = np.full_like(log_closes, np.nan)
    daily[1:] = log_closes[1:] - log_closes[:-1]

    def leg(series: np.ndarray, factor: Any) -> np.ndarray:
        long = series[:, index[factor.proxy]]
        if factor.short_proxy is None:
            return long
        return long - series[:, index[factor.short_proxy]]

    factor_daily = np.column_stack([leg(daily, params.factors[f]) for f in factor_names])
    betas = point_in_time_factor_betas(daily, factor_daily, window=int(window))

    horizon = recipe.label_horizon_trading_days
    forward_log_closes = np.full_like(log_closes, np.nan)
    if horizon < n_dates:
        forward_log_closes[:-horizon] = log_closes[horizon:] - log_closes[:-horizon]
    factor_forward = np.column_stack(
        [leg(forward_log_closes, params.factors[f]) for f in factor_names]
    )
    with np.errstate(invalid="ignore"):
        stock_forward = np.log1p(panel.forward_returns)
    residual = stock_forward - np.einsum("tnk,tk->tn", betas, factor_forward)

    trim = min(int(window), n_dates)
    keep = set(recipe.features)
    trimmed = replace(
        panel,
        dates=panel.dates[trim:],
        features={k: v[trim:] for k, v in panel.features.items() if k in keep},
        forward_returns=panel.forward_returns[trim:],
        target_returns={**panel.target_returns, FACTOR_RESIDUAL_TARGET: residual[trim:]},
    )
    return trimmed, betas[trim:]


def neutralize_cross_section(values: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """``values`` residualized, per session, on that session's factor betas.

    For each session, an OLS of the column on ``[1, beta_1 .. beta_k]`` across
    every name carrying both, and the residual in its place. Same-session
    only: the betas on a row are point-in-time (:func:`point_in_time_factor_
    betas`), so a neutralized feature knows nothing the raw one did not. A
    name without a beta, or a session with fewer than ``k + 2`` such names, is
    NULL rather than passed through raw — half a cross-section neutralized and
    half not is a column measuring two different things.
    """
    n_dates, n_names = values.shape
    n_factors = betas.shape[2]
    out = np.full((n_dates, n_names), np.nan)
    for t in range(n_dates):
        usable = np.isfinite(values[t]) & np.isfinite(betas[t]).all(axis=1)
        if int(usable.sum()) < n_factors + 2:
            continue
        design = np.hstack([np.ones((int(usable.sum()), 1)), betas[t][usable]])
        coef, *_ = np.linalg.lstsq(design, values[t][usable], rcond=None)
        out[t, usable] = values[t][usable] - design @ coef
    return out


def _load_factor_spec(recipe: ModelRecipe, *, store: Any, strategy_dir: Path | str | None) -> Any:
    """The attribution spec a factor-residual arm residualizes against."""
    from crucible.attribution import (  # noqa: PLC0415 - only factor-residual arms pay for it
        AttributionParamsError,
        load_attribution_params_from_store,
    )

    try:
        return load_attribution_params_from_store(store=store, strategy_dir=strategy_dir)
    except AttributionParamsError as exc:
        raise FactorResidualUnavailableError(
            f"arm {recipe.name!r}: target={FACTOR_RESIDUAL_TARGET!r} residualizes against the "
            f"attribution spec, which could not be read: {exc}",
            arm=recipe.name,
            unresolvable=("strategy/slots/attribution.yaml",),
        ) from exc


def _base_arm_ids(recipe: ModelRecipe, recipes: Sequence[ModelRecipe]) -> dict[str, str]:
    """`{base name: base arm id}` for this recipe, from the loaded slot set.

    Registration already refused an input naming an arm the slot does not
    declare (`assert_inputs_producible`), so reaching this raise means the
    panel is being built from a different recipe set than the one that
    registered — which is a caller defect and not a data condition.
    """
    by_name = {r.name: r for r in recipes}
    resolved: dict[str, str] = {}
    for ref in recipe.inputs:
        if ref.kind != "predictions":
            continue
        base = by_name.get(ref.ref)
        if base is None:
            raise UnresolvedInputError(
                f"arm {recipe.name!r} declares input {ref.text!r}, but the recipe set "
                f"passed to `design_panel` declares {sorted(by_name)}. Pass the set "
                "`load_model_recipes` returned: the base arm's ID is derived from its "
                "recipe and is never supplied by a caller, so an absent recipe means the "
                "id cannot be derived rather than that it is unknown."
            )
        resolved[ref.ref] = base.arm_id
    return resolved


@dataclass(frozen=True)
class Fit:
    """One fitted arm. The weights are the refit; the recipe is the arm."""

    arm_id: str
    recipe: ModelRecipe
    fitted: FittedEstimator
    fitted_at: str
    n_rows: int
    training_status: TrainingStatus
    #: Which ticker-rows of the training block the design SELECTED, and what
    #: it dropped. Carried on the fit rather than recorded inside the fitter
    #: so the record reaches the manifest through the job that owns the
    #: manifest — `_fit_rows` is also called by the grader and by `_fold_ic`,
    #: neither of which holds a `ctx`, and a recorder threaded into a pure
    #: function would have to be optional and would then be absent exactly
    #: where it mattered.
    completeness: FeatureCompleteness | None = None

    @property
    def coefficients(self) -> np.ndarray:
        """The linear weights, for a linear estimator only."""
        if self.fitted.coefficients is None:
            raise AttributeError(
                f"arm {self.recipe.name!r} is fitted by {self.fitted.kind!r}, which has no "
                "coefficient vector; read `fit.fitted` instead"
            )
        return self.fitted.coefficients

    @property
    def intercept(self) -> float:
        """The linear intercept, for a linear estimator only."""
        if self.fitted.coefficients is None:
            raise AttributeError(
                f"arm {self.recipe.name!r} is fitted by {self.fitted.kind!r}, which has no "
                "intercept; read `fit.fitted` instead"
            )
        return self.fitted.intercept


def _design(recipe: ModelRecipe, panel: FeaturePanel, rows: np.ndarray) -> np.ndarray:
    _assert_inputs_resolved(recipe, panel)
    return np.column_stack([panel.column(f).reshape(-1)[rows] for f in recipe.design_columns])


def _assert_inputs_resolved(recipe: ModelRecipe, panel: FeaturePanel) -> None:
    """Refuse a panel that never had this arm's declared inputs materialised.

    The `alpha-engine-config-I9777` defect in its second form. A stacked arm
    registers, and then `panel.column()` raises `KeyError: feature
    'predicted_alpha_base_raw' is not in this panel` — a message about a
    missing parquet column, for a column the parquet layer was never asked
    to produce and never could. The remedy is not "compile the feature
    layer"; it is "build the panel through :func:`design_panel`", and a
    refusal that does not say so sends an operator to the wrong file.

    Reads the panel's own provenance rather than re-deriving anything, so it
    is total over :data:`crucible.slots.inputs.INPUT_KINDS` — a fourth kind
    needs no line here.
    """
    if not recipe.inputs:
        return
    resolved = set(panel.resolved_inputs)
    unresolved = [r for r in recipe.inputs if r.text not in resolved]
    if not unresolved:
        return
    # Historical citation, not a phase pointer: alpha-engine-config-I9777 is where
    # this wiring gap was first found. Kept in this comment rather than the raised
    # message per alpha-engine-config-I9839.
    raise UnresolvedInputError(
        f"arm {recipe.name!r} declares input(s) {[r.text for r in unresolved]}, which "
        f"contribute design column(s) {[r.column for r in unresolved]}; this panel "
        f"resolved {sorted(resolved)} and carries columns {sorted(panel.features)}. A "
        "panel for an arm with declared inputs is built by "
        "`crucible.slots.model.design_panel`, which resolves every input through "
        "`crucible.slots.inputs.INPUT_RESOLVERS`; a panel straight from "
        "`FeatureLayerSource.panel()` carries feature columns and nothing else. This "
        "refusal replaces the `KeyError` about a missing parquet column that made the "
        "wiring gap read as a feature-layer gap."
    )


#: The share of a training block's ticker-rows that may be dropped for an
#: incomplete feature vector before the fit is refused outright.
#:
#: A GENERIC order-of-magnitude guard, not a tuned value: an arm that has to
#: discard more than one row in ten is no longer being fitted on the
#: cross-section it was pre-registered against, and the difference between
#: "a handful of new listings lack a 252-session window" and "the feature
#: layer stopped producing a column" is exactly the difference this number
#: has to keep loud. The tuned per-arm value belongs in the arm's own recipe
#: (`spec.max_incomplete_row_ratio`), in the private strategy tree; this is
#: what an arm that declares none is held to.
#:
#: Root cause it exists (`alpha-engine-config-I10688`): with no ceiling at
#: all, ANY row-selection rule silently accepts a total outage. Measured that
#: day, `residual_momentum_252d_skip21d_zscore` was null for 903 of 903
#: tickers on every compiled session; selecting complete rows without a
#: ceiling would have fitted the arm on nothing and returned `ok`.
DEFAULT_MAX_INCOMPLETE_ROW_RATIO = 0.10

#: How many excluded ticker names a completeness record names outright. The
#: full count is always carried; the sample is for a reader who wants somewhere
#: to start, and is bounded because a manifest is loaded whole by every
#: consumer of it.
_SAMPLE_SIZE = 20

#: The metric name the completeness record is filed under on the run manifest.
#: Named rather than spelled at the call site so a console adapter and a test
#: read the same literal.
FEATURE_COMPLETENESS_METRIC = "feature_completeness_excluded_ratio"


@dataclass(frozen=True)
class FeatureCompleteness:
    """Which ticker-rows of a training block carry a COMPLETE feature vector.

    The producer declares per-row completeness and the training design selects
    on it; this record is the second half of that contract — what was dropped,
    which column was missing, and which names it cost — written onto the run
    manifest so an excluded row is a recorded exclusion rather than an
    invisible one.

    The distinction this type exists to keep is between two conditions that
    produce byte-identical nulls:

    * a ticker listed inside the arm's lookback (an IPO, a symbol change) and
      genuinely has no 252-session window yet — correct, expected, and the
      feature layer's declared behaviour ("the layer never fills");
    * a column the producer stopped computing — a vendor outage, a panel
      shallower than the catalogue needs — which must FAIL the cycle.

    Row selection alone cannot tell them apart, which is why
    :attr:`excluded_ratio` is checked against a declared ceiling and the fit
    refuses above it. Dropping rows without a ceiling is the suppression
    collection `crucible/AGENTS.md` rule 4 forbids, wearing a statistician's
    hat.
    """

    arm_name: str
    rows_total: int
    rows_complete: int
    excluded_ratio: float
    ceiling: float
    nan_rows_by_column: dict[str, int]
    excluded_names: tuple[str, ...]
    excluded_dates: tuple[str, ...]

    @property
    def rows_excluded(self) -> int:
        return self.rows_total - self.rows_complete

    @property
    def breached(self) -> bool:
        return self.excluded_ratio > self.ceiling

    def to_dict(self) -> dict[str, Any]:
        """The manifest form: every COUNT in full, the identifier lists BOUNDED.

        A 504-session training block over a ~900-name universe can exclude at
        least one row of nearly every name on nearly every session, and the
        unbounded lists put ~900 tickers and ~400 dates into one metric row —
        measured at 200KB on the first real replay, on a document every
        console reader and every `explain` walk loads whole. The counts are
        what a reader acts on; the samples are what they open a parquet with.
        """
        return {
            "arm_name": self.arm_name,
            "rows_total": self.rows_total,
            "rows_complete": self.rows_complete,
            "rows_excluded": self.rows_excluded,
            "excluded_ratio": self.excluded_ratio,
            "ceiling": self.ceiling,
            "nan_rows_by_column": dict(self.nan_rows_by_column),
            "excluded_name_count": len(self.excluded_names),
            "excluded_names_sample": list(self.excluded_names[:_SAMPLE_SIZE]),
            "excluded_session_count": len(self.excluded_dates),
            "excluded_first_session": self.excluded_dates[0] if self.excluded_dates else None,
            "excluded_last_session": self.excluded_dates[-1] if self.excluded_dates else None,
        }

    @property
    def detail(self) -> str:
        """The one-line reason a rejection or a refusal carries.

        Bounded at the schema's 200-character rejection cap by construction —
        the column list is truncated, never the counts — because
        `RunContext.record_rejected` RAISES on an over-long reason and costs
        the run every other field it had recorded
        (`alpha-engine-config-I10484`).
        """
        worst = sorted(self.nan_rows_by_column.items(), key=lambda kv: (-kv[1], kv[0]))
        named = ", ".join(f"{name}={count}" for name, count in worst[:3] if count)
        return (
            f"incomplete feature vector: {self.rows_excluded}/{self.rows_total} rows "
            f"({self.excluded_ratio:.4f}); {named or 'no column null'}"
        )[:200]

    def as_metric(
        self, *, slot: str, phase: str = "training", now: dt.datetime | None = None
    ) -> dict[str, Any]:
        """The manifest row. `feature_completeness` rides as an extra field.

        ``phase`` separates the TRAINING block's reading from the SERVING
        session's: the same arm files both on one manifest, they answer
        different questions (what the fit was computed over, and which names
        the cross-section could rank), and one row overwriting the other in a
        reader's mind is how a clean fit on a session nobody could be scored
        for reads as healthy.

        `run_manifest.v2.json`'s `MetricRecordRow` is `additionalProperties:
        true` on purpose, so the whole record reaches the manifest beside the
        number rather than being flattened into prose nobody can query.
        """
        stamp = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "name": FEATURE_COMPLETENESS_METRIC,
            "module": f"crucible.slots.{slot}",
            "metric_type": "coverage",
            "value": float(self.excluded_ratio),
            "unit": "ratio",
            "n_floor": 1,
            "status": "BREACH" if self.breached else "OK",
            "phase": phase,
            "status_reason": (
                f"arm {self.arm_name!r} ({phase}): {self.rows_excluded} of "
                f"{self.rows_total} ticker-row(s) dropped for an incomplete feature vector "
                f"({self.excluded_ratio:.4f} against a ceiling of {self.ceiling}); "
                f"{len(self.excluded_names)} name(s) affected"
            ),
            "source_path": f"strategy/arms/{slot}/{self.arm_name}.yaml",
            "last_updated_utc": stamp,
            "baseline": float(self.ceiling),
            "feature_completeness": {**self.to_dict(), "phase": phase},
        }


def feature_completeness(
    recipe: ModelRecipe,
    panel: FeaturePanel,
    rows: np.ndarray,
    matrix: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, FeatureCompleteness]:
    """The complete-row mask over a training block, and the record of it.

    A row is COMPLETE when every design column AND the forward label on it is
    finite. Nothing is imputed and nothing is filled: an incomplete row is
    removed from the fit and counted, which is the only treatment that leaves
    the surviving rows measurements rather than a mixture of measurements and
    inventions.
    """
    complete = np.isfinite(matrix).all(axis=1) & np.isfinite(labels)
    n_names = len(panel.names)
    nan_rows_by_column: dict[str, int] = {}
    for index, column in enumerate(recipe.design_columns):
        nan_rows_by_column[column] = int((~np.isfinite(matrix[:, index])).sum())
    nan_rows_by_column[_label_column(recipe)] = int((~np.isfinite(labels)).sum())

    dropped = rows[~complete]
    excluded_names = tuple(sorted({panel.names[int(r) % n_names] for r in dropped}))
    excluded_dates = tuple(sorted({panel.dates[int(r) // n_names] for r in dropped}))
    total = int(matrix.shape[0])
    kept = int(complete.sum())
    record = FeatureCompleteness(
        arm_name=recipe.name,
        rows_total=total,
        rows_complete=kept,
        excluded_ratio=(total - kept) / total if total else 1.0,
        ceiling=recipe.resolved_max_incomplete_row_ratio,
        nan_rows_by_column=nan_rows_by_column,
        excluded_names=excluded_names,
        excluded_dates=excluded_dates,
    )
    return complete, record


def _assert_trainable(recipe: ModelRecipe, matrix: np.ndarray, labels: np.ndarray) -> None:
    """Raise TrainingIntegrityError on any condition that voids the fit.

    A hard raise, never a status field: policy §3 is explicit that a status a
    caller can read and ignore is how a complete-looking artifact gets written
    over void inputs.
    """
    if matrix.size == 0 or matrix.shape[0] < matrix.shape[1] + 2:
        raise TrainingIntegrityError(
            f"arm {recipe.name}: {matrix.shape[0]} usable row(s) for "
            f"{matrix.shape[1]} feature(s) — not enough to fit. This fails the whole "
            "slot's cycle rather than recording a miss: a miss means the arm "
            "legitimately had nothing to say, and broken inputs are not that "
            "(champion-challenger-policy.md §3)."
        )
    if not np.isfinite(matrix).all() or not np.isfinite(labels).all():
        raise TrainingIntegrityError(
            f"arm {recipe.name}: non-finite values in the training block. The cycle does "
            "not run on inputs nobody vouched for (Brian ruling 2026-08-29)."
        )
    stds = matrix.std(axis=0)
    dead = [recipe.design_columns[i] for i, s in enumerate(stds) if float(s) < DEGENERATE_STD]
    if dead:
        raise TrainingIntegrityError(
            f"arm {recipe.name}: feature(s) {dead} are constant across the training "
            "block — the 2026-08-28 seven-hard-zeroed-features condition. Every "
            "surface said healthy that week; this raises instead, which fails the "
            "whole slot (champion-challenger-policy.md §3)."
        )


def settled_training_days(panel: FeaturePanel, *, as_of: str, label_horizon: int) -> list[int]:
    """Panel row indices whose forward label is REALIZED on or before ``as_of``.

    The purge that was missing (plan §4.12; the §6.1 replay gate). A
    ``label_horizon`` forward return observed on day ``t`` is not known until
    ``t + label_horizon`` SESSIONS have passed, so a fit dated ``as_of`` that
    trains on every date ``<= as_of`` consumes returns from after ``as_of``.
    Every replayed Saturday would then use post-date information, and the
    replay would reproduce a verdict that could not have been reached on the
    day — which is the one property a replay gate exists to establish.

    Measured before the fix: a 160-day panel with a 21-day horizon fitted on
    all 160 dates. It now fits on 139, and the 21 dates whose labels have not
    settled are excluded rather than banked.

    Sessions are counted on the PANEL's own date axis, never on a calendar:
    the axis is exactly the sessions the feature layer was compiled for, and
    a calendar-derived offset would name days the panel does not carry.
    """
    if label_horizon < 1:
        raise ValueError("label_horizon is a count of SESSIONS and is at least one (§4.12)")
    dates = panel.dates
    settled: list[int] = []
    for i, day in enumerate(dates):
        if day > as_of:
            continue
        realized = i + label_horizon
        if realized < len(dates) and dates[realized] <= as_of:
            settled.append(i)
    return settled


def _target_labels(recipe: ModelRecipe, panel: FeaturePanel, rows: np.ndarray) -> np.ndarray:
    """The label the recipe is FITTED to, on the panel's flattened ``rows``.

    One function, because the fit, the out-of-sample residuals the std rests
    on and the calibration check must all measure error against the same
    quantity — a magnitude head's std is a std of ``|r|``, not of ``r``, and a
    factor-residual arm's is a std of the residual it predicts.

    Never called by the GRADER's score: :func:`grade_arm` and
    :func:`cpcv_oos_ic` rank every arm against ``panel.forward_returns``
    whatever it was fitted to.
    """
    raw = panel.forward_returns.reshape(-1)[rows]
    if recipe.target == "abs_forward_return":
        return np.abs(raw)
    if recipe.target == FACTOR_RESIDUAL_TARGET:
        block = panel.target_returns.get(FACTOR_RESIDUAL_TARGET)
        if block is None:
            raise ValueError(
                f"arm {recipe.name!r} is fitted to {FACTOR_RESIDUAL_TARGET!r}, and this panel "
                f"carries no such label (it carries {sorted(panel.target_returns)}). Build "
                "the panel through `design_panel`, which computes it; fitting the raw "
                "forward return in its place would be a different arm wearing this id."
            )
        return block.reshape(-1)[rows]
    return raw


def _label_column(recipe: ModelRecipe) -> str:
    """The completeness record's name for the label column."""
    return FACTOR_RESIDUAL_TARGET if recipe.target == FACTOR_RESIDUAL_TARGET else "forward_return"


def _fit_rows(
    recipe: ModelRecipe,
    panel: FeaturePanel,
    day_indices: list[int],
    *,
    with_uncertainty: bool = False,
) -> tuple[FittedEstimator, int, FeatureCompleteness]:
    """Fit the recipe on the named panel days. Raises on an unsound fit.

    One implementation, three callers — :func:`train_arm`, :func:`_fold_ic`
    and the walk-forward grader — because a grading path that fits by
    slightly different code from the serving path is how "the model changed"
    and "the measurement changed" become indistinguishable.

    ``with_uncertainty`` asks a fit with no native posterior for its
    out-of-sample residual std (:func:`_purged_kfold_uncertainty`). The
    serving fit and every walk-forward refit ask; a CV sub-fit does not, and
    carries :data:`_NOT_COMPUTED` — it exists to measure an error, never to
    serve one, and asking would nest a k-fold inside every fold.
    """
    n_names = len(panel.names)
    rows = np.array([d * n_names + n for d in day_indices for n in range(n_names)], dtype=int)
    matrix = _design(recipe, panel, rows)
    # The FITTED label, so a row whose factor-residual label is unmeasurable
    # (a name with no full beta window) is selected out and counted exactly
    # as a row with an unsettled return is.
    labels = _target_labels(recipe, panel, rows)

    # SELECT, then assert. The order is the whole design: `_assert_trainable`
    # is unchanged and still refuses any non-finite cell (Brian ruling
    # 2026-08-29) — it is now asked about a block the design VOUCHED for,
    # rather than about every row the panel happened to carry. What the
    # selection may not do is hide an outage, so the ratio it drops is
    # checked against the arm's declared ceiling FIRST and the fit refuses
    # above it.
    complete, record = feature_completeness(recipe, panel, rows, matrix, labels)
    if record.breached:
        worst = sorted(record.nan_rows_by_column.items(), key=lambda kv: (-kv[1], kv[0]))
        raise TrainingIntegrityError(
            f"arm {recipe.name}: {record.rows_excluded} of {record.rows_total} "
            f"ticker-row(s) carry an incomplete feature vector "
            f"({record.excluded_ratio:.4f}), above the declared ceiling "
            f"{record.ceiling}. Null rows by column: "
            f"{[f'{n}={c}' for n, c in worst if c]}; {len(record.excluded_names)} "
            f"name(s) and {len(record.excluded_dates)} session(s) affected. A handful "
            "of new listings without a full lookback is the layer working as declared; "
            "a share this large is a producer gap, and fitting on what survived would "
            "grade the arm on a cross-section nobody pre-registered it against."
        )
    matrix = matrix[complete]
    labels = labels[complete]

    _assert_trainable(recipe, matrix, labels)
    fitted = _fit_estimator(recipe, matrix, labels)
    if with_uncertainty and fitted.uncertainty.method != UNCERTAINTY_POSTERIOR:
        fitted = replace(fitted, uncertainty=_purged_kfold_uncertainty(recipe, panel, day_indices))
    return fitted, int(matrix.shape[0]), record


def _purged_kfold_uncertainty(
    recipe: ModelRecipe, panel: FeaturePanel, day_indices: Sequence[int]
) -> FitUncertainty:
    """The out-of-sample residual variance of ``recipe`` over its own window.

    `alpha-engine-config-I11791`, for every estimator with no posterior. The
    training days are split into the recipe's ``cpcv.n_groups`` contiguous
    blocks; each block is predicted by a fit on the OTHER blocks, purged and
    embargoed exactly as :func:`cpcv_oos_ic` purges — every day whose
    ``label_horizon`` window overlaps the test block's labels is dropped on
    BOTH sides, plus ``embargo_trading_days`` beyond the after-side purge.
    That is the slot's own CPCV
    construction at ``k_test = 1``: each training day is predicted exactly
    once, by a fit that never saw its label, so the pooled mean squared
    residual is an honest estimate of the serving fit's error rather than of
    how well it memorised its rows.

    Mean SQUARED residual, not the residuals' variance: a std is a claim
    about ``E[(y - y_hat)^2]``, and a biased fit's bias is error the trader
    should see, not a mean to be subtracted away.

    Returns an OMITTED reading — never a small number — when any block
    cannot be fitted or the pooled variance is not positive. An arm with a
    zero out-of-sample residual is leaking its label, and serving that as
    certainty is the failure this function exists to prevent.
    """
    days = sorted(int(d) for d in day_indices)
    k = recipe.cpcv.n_groups
    horizon = recipe.label_horizon_trading_days
    embargo = recipe.cpcv.embargo_trading_days
    n_names = len(panel.names)
    if len(days) < k:
        return FitUncertainty(
            method=UNCERTAINTY_OMITTED,
            note=(
                f"{len(days)} training day(s) cannot be split into the recipe's "
                f"{k} purged folds, so no out-of-sample residual exists to estimate a "
                "std from; an in-sample residual would understate the error"
            ),
        )
    squared = 0.0
    count = 0
    for start, end in _contiguous_groups(len(days), k):
        test = days[start : end + 1]
        first, last = test[0], test[-1]
        train = [d for d in days if d < first - horizon or d > last + horizon + embargo]
        try:
            fold, _, _ = _fit_rows(recipe, panel, train)
        except (TrainingIntegrityError, np.linalg.LinAlgError) as exc:
            return FitUncertainty(
                method=UNCERTAINTY_OMITTED,
                note=(
                    f"the purged fold testing {panel.dates[first]}..{panel.dates[last]} "
                    f"could not be fitted on {len(train)} day(s): {exc}"
                ),
            )
        rows = _flatten(np.asarray(test), n_names)
        predicted = fold.predict(_design(recipe, panel, rows))
        actual = _target_labels(recipe, panel, rows)
        usable = np.isfinite(predicted) & np.isfinite(actual)
        squared += float(np.sum((actual[usable] - predicted[usable]) ** 2))
        count += int(usable.sum())
    variance = squared / count if count else float("nan")
    if not (math.isfinite(variance) and variance > 0.0):
        return FitUncertainty(
            method=UNCERTAINTY_OMITTED,
            note=(
                f"the purged {k}-fold read an out-of-sample residual variance of "
                f"{variance!r} over {count} residual(s); a non-positive or undefined "
                "error is a leak or an empty block, not a certainty to serve"
            ),
        )
    return FitUncertainty(
        method=UNCERTAINTY_OOS_RESIDUAL,
        note=(
            f"{recipe.estimator.kind} has no posterior: mean squared out-of-sample "
            f"residual of a purged {k}-fold over the fit's {len(days)} training day(s) "
            f"({count} residual(s), {horizon}-session purge, {embargo}-session embargo). "
            "Cross-sectionally flat; no aleatoric/epistemic split is measured, so none "
            "is written"
        ),
        residual_variance=variance,
        n_residuals=count,
    )


def train_arm(recipe: ModelRecipe, panel: FeaturePanel, *, as_of: str) -> Fit:
    """Fit ``recipe`` on ``panel`` up to ``as_of``. Raises on an unsound fit.

    The refit is the arm executing the cadence its own recipe declares: the
    id and the score series are unchanged across it (policy §3.1), which is
    why `fitted_at` is on the :class:`Fit` and not in the arm id.

    The training rows are the SETTLED ones — see
    :func:`settled_training_days`. `min_trading_days` is measured against the
    settled count, not the raw one: a window rule satisfied only by rows whose
    labels do not exist yet is not satisfied.
    """
    usable = settled_training_days(
        panel, as_of=as_of, label_horizon=recipe.label_horizon_trading_days
    )
    if len(usable) < recipe.training_window.min_trading_days:
        raise TrainingIntegrityError(
            f"arm {recipe.name}: {len(usable)} trading day(s) with a SETTLED "
            f"{recipe.label_horizon_trading_days}-session label up to {as_of}, below the "
            f"recipe's declared min_trading_days="
            f"{recipe.training_window.min_trading_days}. The window rule is part of the "
            "recipe, so a fit on a shorter one is a different arm's fit — and a fit that "
            f"reached the count by including dates whose labels settle after {as_of} would "
            "be trained on post-date information."
        )
    if recipe.training_window.kind == "rolling":
        usable = usable[-recipe.training_window.min_trading_days :]

    fitted, n_rows, completeness = _fit_rows(recipe, panel, usable, with_uncertainty=True)
    return Fit(
        arm_id=recipe.arm_id,
        recipe=recipe,
        fitted=fitted,
        fitted_at=as_of,
        n_rows=n_rows,
        training_status=TrainingStatus(arm_id=recipe.arm_id, ok=True),
        completeness=completeness,
    )


def score_cross_section(
    fit: Fit, panel: FeaturePanel, *, trading_day: str
) -> tuple[dict[str, float], FeatureCompleteness]:
    """``fit``'s predicted alpha per name for ONE session of ``panel``.

    The same `_design` the fit was trained through, so a stacked arm's
    serving row is assembled by the code that assembled its training rows —
    a serving path that built its design matrix separately is how "the model
    changed" and "the input changed" stop being distinguishable.
    """
    try:
        row = panel.dates.index(trading_day)
    except ValueError as exc:
        raise KeyError(
            f"{trading_day} is not on this panel's session axis "
            f"({panel.dates[0]}..{panel.dates[-1]}, {len(panel.dates)} session(s)). A "
            "prediction for a session the panel does not carry would be computed from "
            "some other session's features."
        ) from exc
    rows = row * len(panel.names) + np.arange(len(panel.names))
    matrix = _design(fit.recipe, panel, rows)

    # The SERVING half of the completeness contract. A name whose feature
    # vector is incomplete on this session is a name this arm cannot score,
    # and there are exactly two honest things to do with it: leave it out of
    # the cross-section, or refuse the session. Writing a NaN into the
    # predictions artifact is neither — it is a hole a stacked arm would train
    # on — which is what the refusal below used to be the only defence
    # against, at the cost of one new listing failing the whole slot.
    #
    # The SAME ceiling the training block is held to, deliberately: if this
    # many names cannot be scored, the layer is broken and a ranking over what
    # survived is a ranking of a different universe.
    scorable = np.isfinite(matrix).all(axis=1)
    labels = np.full(matrix.shape[0], 0.0)
    _, record = feature_completeness(fit.recipe, panel, rows, matrix, labels)
    if record.breached:
        raise TrainingIntegrityError(
            f"arm {fit.recipe.name}: {record.rows_excluded} of {record.rows_total} "
            f"name(s) carry an incomplete feature vector on {trading_day} "
            f"({record.excluded_ratio:.4f}), above the declared ceiling "
            f"{record.ceiling}; first five {list(record.excluded_names[:5])}. Ranking "
            "the remainder would rank a different universe from the one this arm is "
            "graded against."
        )

    values = fit.fitted.predict(matrix)
    unscored = [
        n
        for n, v, ok in zip(panel.names, values, scorable, strict=True)
        if ok and not np.isfinite(float(v))
    ]
    if unscored:
        raise TrainingIntegrityError(
            f"arm {fit.recipe.name}: {len(unscored)} name(s) produced a non-finite "
            f"prediction on {trading_day} from a COMPLETE feature vector, first five "
            f"{unscored[:5]}. A finite design matrix that fits to a NaN is a defect in "
            "the fit, not a gap in the inputs, and it fails here rather than writing a "
            "hole a downstream stacked arm would train on."
        )
    predicted = {n: float(v) for n, v, ok in zip(panel.names, values, scorable, strict=True) if ok}
    return predicted, record


def predict_cross_section(fit: Fit, panel: FeaturePanel, *, trading_day: str) -> dict[str, float]:
    """``fit``'s predicted alpha per SCORABLE name for one session.

    The scores alone, for every caller that has no manifest to record the
    completeness half onto. :func:`score_cross_section` is the same
    computation and returns both; there is no second derivation.
    """
    predicted, _ = score_cross_section(fit, panel, trading_day=trading_day)
    return predicted


def predict_uncertainty(
    fit: Fit, panel: FeaturePanel, *, trading_day: str, names: Sequence[str]
) -> PredictionUncertainty:
    """``fit``'s predictive std for ``names`` on one session — the served std.

    `alpha-engine-config-I11791`. ``names`` is the cross-section
    :func:`score_cross_section` already scored, so the std covers exactly the
    names that carry an alpha. Through :meth:`FittedEstimator.predict_std`,
    the same call the walk-forward calibration check makes, so the std that
    is served is the std that was graded.

    A non-finite or non-positive std on a scored name is a defect in the fit
    and RAISES, exactly as a non-finite prediction does: writing it would be
    a hole, and writing a zero in its place would be a claim of certainty.
    """
    row = panel.dates.index(trading_day)
    index = {n: i for i, n in enumerate(panel.names)}
    wanted = set(names)
    chosen = [n for n in panel.names if n in wanted]
    rows = row * len(panel.names) + np.array([index[n] for n in chosen], dtype=int)
    std = fit.fitted.predict_std(_design(fit.recipe, panel, rows))
    if std.total is None:
        return PredictionUncertainty(method=std.method, note=std.note)
    bad = [n for n, v in zip(chosen, std.total, strict=True) if not (np.isfinite(v) and v > 0)]
    if bad:
        raise TrainingIntegrityError(
            f"arm {fit.recipe.name}: {len(bad)} scored name(s) produced a non-finite or "
            f"non-positive predictive std on {trading_day}, first five {bad[:5]}. A std "
            "of zero is a claim of certainty, and a hole is a name the executor would "
            "size with no noise penalty; neither is written."
        )

    def as_map(values: np.ndarray | None) -> dict[str, float] | None:
        if values is None:
            return None
        return {n: float(v) for n, v in zip(chosen, values, strict=True)}

    return PredictionUncertainty(
        method=std.method,
        note=std.note,
        std=as_map(std.total),
        aleatoric=as_map(std.aleatoric),
        epistemic=as_map(std.epistemic),
    )


def produce_arm_predictions(ctx: Any, *, fit: Fit, panel: FeaturePanel, trading_day: str) -> str:
    """Write ONE arm's cross-section for ONE session. The M produce path.

    The producer half of the `arm_predictions.v1` contract, called from the
    module that owns fitting rather than from the module that defines the
    schema — so the artifact a stacked arm consumes is written by the same
    code that trains the arm which consumes it, and neither half of the
    contract is reachable only from a test.
    """
    # §9.2 class 5, one row per stacked base: scored / panel / missing on the
    # session being published, against the floor its slot declares
    # (`alpha-engine-config-I10947`). Filed HERE rather than at the read
    # because the figure that belongs on the board is the coverage of the
    # cross-section this run actually wrote — a panel-wide average would hide
    # the session, and an intersection nobody published a number for is a
    # universe change nobody can see.
    for coverage in panel.input_coverage:
        ctx.record_metric(coverage.as_metric(slot=SLOT, trading_day=trading_day, phase="serving"))
    predicted = predict_cross_section(fit, panel, trading_day=trading_day)
    return write_arm_predictions(
        ctx,
        arm_id=fit.arm_id,
        trading_day=trading_day,
        feature_version=panel.feature_version,
        predicted_alpha=predicted,
        uncertainty=predict_uncertainty(
            fit, panel, trading_day=trading_day, names=tuple(predicted)
        ),
    )


#: The factor-residual label (`alpha-engine-config-I11791`): the forward
#: return with its point-in-time exposure to the attribution spec's
#: beta/sector/size factors removed. See :func:`factor_residual_panel`.
FACTOR_RESIDUAL_TARGET = "factor_residual_forward_return"

#: The fit targets a recipe may declare. `None` on the recipe means the first.
TARGETS: tuple[str, ...] = ("forward_return", "abs_forward_return", FACTOR_RESIDUAL_TARGET)

#: The slot's default fit target — what a recipe that declares no ``target``
#: is fitted to. Named so the "absent means signed forward return" reading is
#: stated once, where :data:`SIGNED_FORWARD_RETURN_TARGETS` can include it.
DEFAULT_TARGET: str = TARGETS[0]

#: The fit targets whose output is a SIGNED forward return — the only kind of
#: number that may be published as `predicted_alpha` and sized on by the
#: trader (`alpha-engine-config-I12121`).
#:
#: * :data:`DEFAULT_TARGET` (``forward_return``, and a recipe that declares no
#:   target at all): the session's signed forward return.
#: * :data:`FACTOR_RESIDUAL_TARGET`: the same return net of its point-in-time
#:   factor exposure — still signed, still directional.
#:
#: ``abs_forward_return`` is NOT a member, and nothing unsigned ever may be.
#: It is a magnitude head (v1's volatility L1): it predicts how FAR a name
#: moves, never which way, so its output is non-negative by construction. On
#: 2026-10-07 the M pointer named exactly such an arm
#: (`m:v3meta_volatility_head:97645d421bea`, seated by an operator revert),
#: and `serve.daily` published its |return| forecasts as `predicted_alpha` —
#: a book that reads every name as a long. Scoring cannot catch this (it
#: scores every arm against the signed return, and a magnitude head merely
#: scores badly), so the rule is held three times: as the grade's
#: :data:`SIGNED_TARGET_PRECONDITION`, which bars such an arm from the
#: DECISION (2026-10-14), and as refusals on the pointer write and the feed.
#:
#: An ALLOWLIST, deliberately: a target added to :data:`TARGETS` later is
#: refused as a champion until someone states here that it is signed.
SIGNED_FORWARD_RETURN_TARGETS: frozenset[str] = frozenset({DEFAULT_TARGET, FACTOR_RESIDUAL_TARGET})


class UnsignedChampionTargetError(RuntimeError):
    """An M arm cannot be shown to emit a signed forward return.

    Raised when the arm's recipe declares a target outside
    :data:`SIGNED_FORWARD_RETURN_TARGETS`, and when no recipe in the strategy
    tree declares the arm at all — an arm whose target cannot be read cannot
    be shown to be signed, and the champion pointer and the predictions feed
    are the two surfaces the trader sizes on (`alpha-engine-config-I12121`).
    Always a raise: refusing by returning would be indistinguishable at the
    call site from a write that happened.
    """


def effective_target(recipe: ModelRecipe) -> str:
    """The target ``recipe`` is fitted to, with the slot default made explicit."""
    return recipe.target if recipe.target is not None else DEFAULT_TARGET


def require_signed_target(recipe: ModelRecipe, *, action: str) -> None:
    """Refuse ``action`` when ``recipe`` is not fitted to a signed forward return.

    ``action`` names what was about to happen (seating the arm as champion,
    publishing its feed), so the refusal says what it stopped.
    """
    target = effective_target(recipe)
    if target in SIGNED_FORWARD_RETURN_TARGETS:
        return
    raise UnsignedChampionTargetError(
        f"refusing to {action}: arm {recipe.arm_id!r} declares target={target!r}, which "
        f"is not a signed forward return (signed targets: "
        f"{sorted(SIGNED_FORWARD_RETURN_TARGETS)}). Its output would be published as "
        "`predicted_alpha` and sized on by the trader, and an unsigned magnitude reads "
        "every name as a long."
    )


def resolve_arm_recipe(
    arm_id: str, *, store: Any = None, strategy_dir: Path | str | None = None
) -> ModelRecipe:
    """The M recipe that declares exactly ``arm_id``, from the strategy tree.

    Reads the checkout's ``arms/m/`` when ``strategy_dir`` is given, and the
    tree synced into ``store`` otherwise — the resolution order
    :func:`_load_slot` uses. Matched on the full arm id, so a recipe file of
    the same NAME whose spec has since changed (a different arm) never stands
    in for it. No match raises :class:`UnsignedChampionTargetError`: the
    arm's target cannot be read, so it cannot be shown to be signed.
    """
    directory = Path(strategy_dir) / "arms" / SLOT if strategy_dir is not None else None
    recipes = read_model_recipes(directory, store=None if directory is not None else store)
    for recipe in recipes:
        if recipe.arm_id == arm_id:
            return recipe
    source = str(directory) if directory is not None else strategy_arms_prefix(SLOT)
    raise UnsignedChampionTargetError(
        f"arm {arm_id!r} is declared by no M recipe under {source!r} (declared: "
        f"{sorted(r.arm_id for r in recipes)}), so its fit target cannot be read and it "
        "cannot be shown to emit a signed forward return. An arm the strategy tree does "
        "not declare is refused as champion and refused a predictions feed."
    )


def require_signed_champion(
    arm_id: str, *, action: str, store: Any = None, strategy_dir: Path | str | None = None
) -> ModelRecipe:
    """:func:`resolve_arm_recipe` then :func:`require_signed_target`; the recipe."""
    recipe = resolve_arm_recipe(arm_id, store=store, strategy_dir=strategy_dir)
    require_signed_target(recipe, action=action)
    return recipe


#: The shortest factor-beta window a recipe may declare. An order-of-magnitude
#: guard, not a tuned value: the attribution spec carries six factors, and a
#: regression with an intercept needs `k + 2` sessions merely to be
#: determined — a few more than that and the betas are the window's noise.
#: The tuned window is the recipe's (`factor_beta_window_trading_days`).
MIN_FACTOR_BETA_WINDOW_TRADING_DAYS = 20


@dataclass(frozen=True)
class PredictiveStd:
    """Per-row predictive std for one design matrix, and how it was produced.

    ``total`` is ``None`` exactly when ``method`` is
    :data:`~crucible.slots.inputs.UNCERTAINTY_OMITTED`; ``aleatoric`` and
    ``epistemic`` are present only under the posterior method. All three are
    STDs, not variances, matching the fields the executor reads.
    """

    method: str
    note: str
    total: np.ndarray | None = None
    aleatoric: np.ndarray | None = None
    epistemic: np.ndarray | None = None


@dataclass(frozen=True)
class FitUncertainty:
    """What one fit knows about its own predictive error.

    `alpha-engine-config-I11791`. The executor's conviction gate turns
    turnover throttling OFF (q = 1) when the champion's predictions carry no
    std, so a predictor that discards its noise estimate silently disables a
    risk control the moment it is promoted. Every fit that reaches serving or
    the walk-forward grader therefore carries one of three readings:

    * **posterior** (`bayesian_ridge`): the evidence-maximised noise
      precision ``alpha_`` and the weight posterior covariance ``Sigma_w``
      over the CENTRED design, scikit-learn's ``BayesianRidge.predict(
      return_std=True)`` term for term: aleatoric ``1/alpha_``, epistemic
      ``(x - centre)^T Sigma_w (x - centre)``. No extra fit.
    * **out-of-sample residual** (`ols`, `ridge`, `fixed_linear`,
      `lightgbm`): none of these has a posterior, and an IN-sample residual
      variance understates the error of a fit that chose its weights on those
      very rows. The variance is the mean squared residual of a purged k-fold
      over the fit's own training days — :func:`_purged_kfold_uncertainty`,
      the slot's CPCV purge and embargo at ``k_test = 1`` — so every residual
      it rests on was predicted by a fit that never saw that day's label. It
      is cross-sectionally flat by construction and carries no
      aleatoric/epistemic split, which is recorded rather than invented.
    * **omitted**: neither is available (the k-fold could not be fitted, or
      read a zero variance). ``note`` says why, and the document carries no
      std — never a zero, which downstream reads as certainty.
    """

    method: str
    note: str
    noise_variance: float | None = None
    weight_covariance: np.ndarray | None = None
    feature_centre: np.ndarray | None = None
    residual_variance: float | None = None
    n_residuals: int = 0

    def predict_std(self, matrix: np.ndarray) -> PredictiveStd:
        if self.method == UNCERTAINTY_POSTERIOR:
            centred = matrix - self.feature_centre
            epistemic_var = np.einsum("ij,jk,ik->i", centred, self.weight_covariance, centred)
            # A posterior covariance is PSD, so a negative quadratic form is
            # rounding at the 1e-17 scale and nothing else.
            epistemic_var = np.maximum(epistemic_var, 0.0)
            aleatoric_var = np.full(matrix.shape[0], float(self.noise_variance))
            return PredictiveStd(
                method=self.method,
                note=self.note,
                total=np.sqrt(aleatoric_var + epistemic_var),
                aleatoric=np.sqrt(aleatoric_var),
                epistemic=np.sqrt(epistemic_var),
            )
        if self.method == UNCERTAINTY_OOS_RESIDUAL:
            return PredictiveStd(
                method=self.method,
                note=self.note,
                total=np.full(matrix.shape[0], math.sqrt(float(self.residual_variance))),
            )
        return PredictiveStd(method=self.method, note=self.note)


#: The reading a fit carries when nobody asked it for one — a CPCV fold or a
#: purged k-fold's own sub-fit, which exist to MEASURE an error and are never
#: served. Stated, so a path that forgot to ask reads as omitted rather than
#: as a fit with no error.
_NOT_COMPUTED = FitUncertainty(
    method=UNCERTAINTY_OMITTED,
    note=(
        "this fit was not asked for a predictive std: it is a cross-validation "
        "sub-fit, and only a fit that serves or is walked forward carries one"
    ),
)


@dataclass(frozen=True)
class FittedEstimator:
    """One fitted estimator: the thing a design matrix is scored through.

    Linear kinds carry `coefficients`/`intercept`; `lightgbm` carries its
    booster. ONE `predict`, called by the serving path, the CPCV folds and the
    walk-forward grader alike, so no caller multiplies weights by hand and a
    non-linear kind cannot be scored by code that assumes a linear one.

    ``uncertainty`` is the same idea for the std (`alpha-engine-config-
    I11791`): ONE :meth:`predict_std`, called by the produce path and by the
    walk-forward grader's calibration check, so the std that is served is the
    std that was calibrated.
    """

    kind: str
    coefficients: np.ndarray | None = None
    intercept: float = 0.0
    booster: Any = None
    uncertainty: FitUncertainty = _NOT_COMPUTED

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.kind == "lightgbm":
            # One thread at predict time as at fit time: a tree ensemble's
            # prediction is a sum, and the harness does not let a thread count
            # choose the order floating-point terms are added in.
            return np.asarray(self.booster.predict(matrix, num_threads=1), dtype="float64")
        return matrix @ self.coefficients + self.intercept

    def predict_std(self, matrix: np.ndarray) -> PredictiveStd:
        return self.uncertainty.predict_std(matrix)


def _fit_estimator(recipe: ModelRecipe, matrix: np.ndarray, labels: np.ndarray) -> FittedEstimator:
    """Dispatch on the recipe's closed estimator vocabulary."""
    estimator = recipe.estimator
    if estimator.kind in ("ridge", "ols"):
        coefficients, intercept = _fit_linear(estimator, matrix, labels)
        return FittedEstimator(kind=estimator.kind, coefficients=coefficients, intercept=intercept)
    if estimator.kind == "bayesian_ridge":
        coefficients, intercept, posterior = _fit_bayesian_ridge_posterior(recipe, matrix, labels)
        return FittedEstimator(
            kind=estimator.kind,
            coefficients=coefficients,
            intercept=intercept,
            uncertainty=posterior,
        )
    if estimator.kind == "fixed_linear":
        weights = estimator.params["weights"]
        return FittedEstimator(
            kind=estimator.kind,
            coefficients=np.array([float(weights[c]) for c in recipe.design_columns]),
            intercept=float(estimator.params.get("intercept", 0.0)),
        )
    # `EstimatorSpec` refuses any kind outside `_ESTIMATORS` at construction,
    # so the one kind left is `lightgbm`; `test_every_estimator_kind_has_a_fitter`
    # fails the moment a kind is added to the vocabulary without a branch here.
    return FittedEstimator(kind="lightgbm", booster=_fit_lightgbm(estimator, matrix, labels))


def _fit_lightgbm(estimator: EstimatorSpec, matrix: np.ndarray, labels: np.ndarray) -> Any:
    """A gradient-boosted tree ensemble, deterministic by construction.

    A FIXED number of rounds, no early stopping. Early stopping needs a
    validation block carved out of the training rows, and inside a walk-forward
    fit that block must itself be purged by the label horizon or the stopping
    round is chosen on labels that overlap the training rows. A declared round
    count is the pre-registered form: the recipe says how many trees, and every
    refit, fold and replay grows exactly that many.

    Imported here rather than at module load so the U and R slots, which never
    fit a tree, do not pay for the native library on cold start.
    """
    import lightgbm  # noqa: PLC0415

    params = {k: v for k, v in estimator.params.items() if k != "num_boost_round"}
    seed = int(params["seed"])
    params.setdefault("objective", "regression")
    params.update(
        {
            "num_threads": 1,
            "deterministic": True,
            "force_row_wise": True,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "data_random_seed": seed,
            "drop_seed": seed,
            "extra_seed": seed,
            "objective_seed": seed,
            "verbosity": -1,
        }
    )
    dataset = lightgbm.Dataset(matrix, label=labels, params=params, free_raw_data=True)
    return lightgbm.train(params, dataset, num_boost_round=int(estimator.params["num_boost_round"]))


def _fit_bayesian_ridge(
    recipe: ModelRecipe, matrix: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, float]:
    """The point estimate of :func:`_fit_bayesian_ridge_posterior`."""
    coefficients, intercept, _ = _fit_bayesian_ridge_posterior(recipe, matrix, labels)
    return coefficients, intercept


def _fit_bayesian_ridge_posterior(
    recipe: ModelRecipe, matrix: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, float, FitUncertainty]:
    """Bayesian ridge by evidence maximisation (MacKay), centred.

    The algorithm and the defaults are scikit-learn's `BayesianRidge` — the
    estimator v1's `v3.0-meta` L2 stacker is fitted with
    (`crucible-predictor/model/meta_model.py`) — written out over one SVD
    rather than imported, because this module depends on numpy alone. The
    precision of the weights (`lambda`) and of the noise (`alpha`) are
    re-estimated until the coefficients stop moving; the penalty is therefore
    learned from the training block rather than declared.

    **Non-convergence raises.** The iteration's result at `max_iter` is a
    ridge fit at whatever penalty it had reached, which is a model nobody
    declared; the fit fails rather than serving it.

    **The posterior is kept, not discarded** (`alpha-engine-config-I11791`).
    The learned noise precision ``alpha`` and the weight posterior
    ``Sigma_w = (lambda I + alpha X^T X)^-1`` over the centred design are
    returned as a :class:`FitUncertainty` — scikit-learn's ``sigma_`` and
    ``alpha_``, the terms ``predict(return_std=True)`` is built from. Until
    this existed they were computed on every iteration and thrown away, so
    the M slot's one Bayesian estimator served a point estimate only.
    """
    params = recipe.estimator.params
    max_iter = int(params.get("max_iter", 300))
    tol = float(params.get("tol", 1.0e-3))
    alpha_1 = float(params.get("alpha_1", 1.0e-6))
    alpha_2 = float(params.get("alpha_2", 1.0e-6))
    lambda_1 = float(params.get("lambda_1", 1.0e-6))
    lambda_2 = float(params.get("lambda_2", 1.0e-6))

    centre = matrix.mean(axis=0)
    centred = matrix - centre
    label_mean = float(labels.mean())
    target = labels - label_mean
    n_samples = centred.shape[0]

    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    eigen = singular**2
    xty = centred.T @ target
    alpha = 1.0 / (float(np.var(target)) + float(np.finfo(np.float64).eps))
    lam = 1.0

    def _coefficients(alpha: float, lam: float) -> np.ndarray:
        return vt.T @ ((vt @ xty) / (eigen + lam / alpha))

    previous: np.ndarray | None = None
    converged = False
    for _ in range(max_iter):
        coefficients = _coefficients(alpha, lam)
        residual = float(np.sum((target - centred @ coefficients) ** 2))
        gamma = float(np.sum((alpha * eigen) / (lam + alpha * eigen)))
        lam = (gamma + 2.0 * lambda_1) / (float(np.sum(coefficients**2)) + 2.0 * lambda_2)
        alpha = (n_samples - gamma + 2.0 * alpha_1) / (residual + 2.0 * alpha_2)
        if previous is not None and float(np.sum(np.abs(previous - coefficients))) < tol:
            converged = True
            break
        previous = coefficients
    if not converged:
        raise TrainingIntegrityError(
            f"arm {recipe.name}: bayesian_ridge did not converge in {max_iter} iteration(s) "
            f"(tol {tol}). The coefficients at the last iteration are a ridge fit at a "
            "penalty the evidence never settled on — a model nobody declared."
        )
    coefficients = _coefficients(alpha, lam)
    n_features = centred.shape[1]
    # Solved, not inverted through the SVD: with fewer rows than features the
    # thin SVD has no basis for the null space, where the posterior is the
    # prior (1/lambda). The p x p solve is exact in both regimes and p is a
    # handful of columns.
    weight_covariance = np.linalg.solve(
        lam * np.eye(n_features) + alpha * (centred.T @ centred), np.eye(n_features)
    )
    posterior = FitUncertainty(
        method=UNCERTAINTY_POSTERIOR,
        note=(
            f"bayesian_ridge posterior predictive over {n_samples} training row(s): "
            f"aleatoric = 1/alpha_ (alpha_={alpha:.6g}), epistemic = x^T Sigma_w x "
            f"(lambda_={lam:.6g}), total = sqrt(aleatoric + epistemic)"
        ),
        noise_variance=1.0 / alpha,
        weight_covariance=weight_covariance,
        feature_centre=centre,
    )
    return coefficients, label_mean - float(centre @ coefficients), posterior


def _fit_linear(
    estimator: EstimatorSpec, matrix: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, float]:
    """Ridge / OLS by normal equations, centred.

    Closed form rather than an iterative solver: at a handful of features the
    normal equations are exact, deterministic and seed-free, and determinism
    is a plan §9.1 requirement (a rerun of a replayed date must reproduce the
    verdict byte for byte).
    """
    centre = matrix.mean(axis=0)
    centred = matrix - centre
    label_mean = float(labels.mean())
    gram = centred.T @ centred
    if estimator.kind == "ridge":
        alpha = float(estimator.params.get("alpha", 1.0))
        if alpha < 0:
            raise ValueError(f"ridge alpha must be >= 0; got {alpha}")
        gram = gram + alpha * np.eye(gram.shape[0])
    coefficients = np.linalg.solve(gram, centred.T @ (labels - label_mean))
    intercept = label_mean - float(centre @ coefficients)
    return coefficients, intercept


# ---------------------------------------------------------------------------
# CPCV — combinatorial purged cross-validation with an embargo.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CPCVFold:
    """One combination's train / test / purged date sets."""

    test_groups: tuple[int, ...]
    train_dates: tuple[str, ...]
    test_dates: tuple[str, ...]
    purged_dates: tuple[str, ...]
    failure_reason: str | None = None


@dataclass(frozen=True)
class CPCVResult:
    """The out-of-sample IC distribution across every group combination."""

    status: str  # ok | unmeasurable
    reason: str
    ics: tuple[float, ...]
    folds: tuple[CPCVFold, ...]
    n_backtest_paths: int

    @property
    def mean_ic(self) -> float:
        if not self.ics:
            raise ValueError(
                f"mean_ic on an unmeasurable CPCV result: {self.reason}. "
                "n_dates == 0 across all folds is a defect, not a result "
                "(champion-challenger-policy.md §7.2)."
            )
        return float(np.mean(self.ics))


#: A CPCV battery is a distribution, not an all-or-nothing chain of fits.
#: Four fifths keeps that distribution meaningful while allowing one refusal
#: in the production 15-combination battery to remain a measurable result.
CPCV_MIN_FITTABLE_SHARE = 0.8


def _contiguous_groups(n: int, n_groups: int) -> list[tuple[int, int]]:
    """``n_groups`` contiguous [start, end] index blocks over ``n`` dates.

    Contiguous, not interleaved: the labels are overlapping forward returns,
    so an interleaved split leaks the test block's label into training
    through the overlap the purge is sized to remove.
    """
    size = n / n_groups
    bounds: list[tuple[int, int]] = []
    for g in range(n_groups):
        start = int(round(g * size))
        end = int(round((g + 1) * size)) - 1
        bounds.append((start, end))
    return bounds


def cpcv_oos_ic(
    panel: FeaturePanel,
    *,
    recipe: ModelRecipe,
    cpcv: CPCVSpec,
    label_horizon_trading_days: int,
) -> CPCVResult:
    """Out-of-sample rank IC over every ``C(n_groups, k_test)`` combination.

    Purge and embargo (López de Prado): every date within
    ``label_horizon_trading_days`` BEFORE a test block, and within
    ``label_horizon_trading_days + embargo_trading_days`` AFTER it, is removed
    from training. The purge is two-sided because a label window overlaps the
    test labels from either side; the embargo is the serial-correlation buffer
    applied beyond the after-side purge. Until alpha-engine-config-I12395 the
    after side carried the embargo alone (2 sessions against a 21-session
    label), and 14 of 15 folds trained on labels overlapping their test labels.

    Every empty, unfittable, or unrankable fold is recorded and the remaining
    combinations are still attempted.  The battery is measurable when at
    least :data:`CPCV_MIN_FITTABLE_SHARE` of its combinations fit.  An
    unmeasurable battery never substitutes a zero IC.
    """
    n = len(panel.dates)
    if n < cpcv.n_groups:
        total = math.comb(cpcv.n_groups, cpcv.k_test)
        return CPCVResult(
            "unmeasurable",
            (
                f"0 of {total} combination(s) fitted: {n} trading day(s) cannot be split "
                f"into {cpcv.n_groups} groups"
            ),
            (),
            (),
            0,
        )
    groups = _contiguous_groups(n, cpcv.n_groups)
    folds: list[CPCVFold] = []
    ics: list[float] = []
    n_paths = int(cpcv.k_test * math.comb(cpcv.n_groups, cpcv.k_test) / cpcv.n_groups)

    for combo in combinations(range(cpcv.n_groups), cpcv.k_test):
        is_test = np.zeros(n, dtype=bool)
        excluded = np.zeros(n, dtype=bool)
        for gi in combo:
            a, b = groups[gi]
            is_test[a : b + 1] = True
            lo = max(0, a - label_horizon_trading_days)
            # Two-sided purge: a day within the horizon AFTER the block has a
            # label that starts inside the block's label windows. The embargo
            # is applied on top of that purge, never instead of it.
            hi = min(n - 1, b + label_horizon_trading_days + cpcv.embargo_trading_days)
            excluded[lo : hi + 1] = True
        keep = (~is_test) & (~excluded)
        purged = excluded & (~is_test)

        fold = CPCVFold(
            test_groups=combo,
            train_dates=tuple(d for d, k in zip(panel.dates, keep, strict=True) if k),
            test_dates=tuple(d for d, k in zip(panel.dates, is_test, strict=True) if k),
            purged_dates=tuple(d for d, k in zip(panel.dates, purged, strict=True) if k),
        )
        folds.append(fold)

        train_idx = np.flatnonzero(keep)
        test_idx = np.flatnonzero(is_test)
        failure_reason: str | None = None
        if train_idx.size == 0 or test_idx.size == 0:
            failure_reason = (
                f"combination {combo} leaves {train_idx.size} training and "
                f"{test_idx.size} test day(s) after a "
                f"{label_horizon_trading_days}d purge and a "
                f"{cpcv.embargo_trading_days}d embargo"
            )
        else:
            try:
                ic = _fold_ic(panel, recipe, train_idx, test_idx)
            except (TrainingIntegrityError, np.linalg.LinAlgError) as exc:
                failure_reason = f"combination {combo} could not be fitted: {exc}"
            else:
                if ic is None:
                    failure_reason = (
                        f"combination {combo} produced no dispersion on one side of the rank "
                        "correlation — a collapsed prediction or a flat label block cannot be "
                        "ranked, and an unrankable fold is not a zero IC"
                    )
                else:
                    ics.append(ic)
        if failure_reason is not None:
            folds[-1] = replace(fold, failure_reason=failure_reason)

    total = len(folds)
    fitted = len(ics)
    reason = f"{fitted} of {total} combination(s) fitted"
    status = "ok" if fitted / total >= CPCV_MIN_FITTABLE_SHARE else "unmeasurable"
    return CPCVResult(status, reason, tuple(ics) if status == "ok" else (), tuple(folds), n_paths)


def _flatten(day_idx: np.ndarray, n_names: int) -> np.ndarray:
    return np.concatenate([d * n_names + np.arange(n_names) for d in day_idx])


def _fold_ic(
    panel: FeaturePanel, recipe: ModelRecipe, train_idx: np.ndarray, test_idx: np.ndarray
) -> float | None:
    """One fold's out-of-sample rank IC, or ``None`` when it cannot be ranked."""
    n_names = len(panel.names)
    fitted, _, _ = _fit_rows(recipe, panel, [int(i) for i in train_idx])
    test_rows = _flatten(test_idx, n_names)
    predicted = fitted.predict(_design(recipe, panel, test_rows))
    actual = panel.forward_returns.reshape(-1)[test_rows]
    return _rank_ic(predicted, actual)


def _rank_ic(predicted: np.ndarray, actual: np.ndarray) -> float | None:
    """Spearman rank IC over AVERAGE ranks, or ``None`` when unmeasurable.

    ``None`` is an explicit verdict, not a swallowed failure: it means one
    side of the comparison has no dispersion, so there is no ordering to
    correlate. Every call site handles it by name — :func:`cpcv_oos_ic` turns
    it into an ``unmeasurable`` result and :func:`grade_arm` records the date
    as a MISS on the arm's series. Neither substitutes a number, because "the
    cross-section could not be ranked" and "the model ranked it at zero skill"
    are different facts and only one of them is a grade.

    **Ties are averaged** (mid-ranks), which is what `scipy.stats.spearmanr`
    does and what the lifted `training/leakfree_meta_ic.py` therefore did.
    The lift replaced it with an argsort, which hands tied values distinct
    ranks in index order — an ordering invented by the sort, not present in
    the data. Measured on the argsort form:

    * two flat vectors scored ``+1.0``, against a docstring claiming ``0.0``;
    * a collapsed model emitting one constant ``predicted_alpha`` scored
      ``+1.0`` on a flat day — the grader awarding a perfect score to exactly
      the condition the behavioural veto exists to refuse;
    * 45 of 50 names tied scored ``-0.4558`` where the mid-rank Spearman is
      ``-0.1043``, a sign-preserving but four-fold error driven entirely by
      ticker order.

    Implemented in numpy rather than by adding `scipy`. The fleet rule is to
    mirror the SOTA pattern that already exists rather than invent a parallel
    one, and mid-ranking IS that pattern — but the pattern is the statistic,
    not the wheel. `scipy` is a large compiled dependency this repository does
    not otherwise need, on the cold start of every job, for one function of
    twelve lines whose result is asserted here against hand-computed
    mid-rank values. Adding it would also make the M slot's grade depend on a
    transitive numpy ABI pin that `pyproject.toml` deliberately floors.
    """
    if predicted.size != actual.size:
        raise ValueError(
            f"rank IC needs paired vectors; got {predicted.size} predicted and "
            f"{actual.size} actual. A length mismatch here is a panel-indexing defect, "
            "not something to align away."
        )
    if predicted.size < 2:
        return None
    pr = _ranks(predicted)
    ar = _ranks(actual)
    pr = pr - pr.mean()
    ar = ar - ar.mean()
    denom = float(np.sqrt((pr * pr).sum() * (ar * ar).sum()))
    if denom == 0.0:
        return None
    return float((pr * ar).sum() / denom)


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average (mid-)ranks: every member of a tied block gets the block mean.

    A group of ``k`` equal values occupying sorted positions ``i .. i+k-1``
    all receive ``(i + i+k-1) / 2``. With no ties this is identical to the
    argsort form it replaces, so the untied paths of the grader are
    unchanged; with ties it is the only form under which a constant vector
    has zero dispersion and is therefore correctly unrankable.
    """
    order = np.argsort(values, kind="stable")
    ordered = np.asarray(values, dtype="float64")[order]
    ranks = np.empty(ordered.size, dtype="float64")
    start = 0
    for end in range(1, ordered.size + 1):
        if end == ordered.size or ordered[end] != ordered[start]:
            ranks[order[start:end]] = 0.5 * (start + end - 1)
            start = end
    return ranks


# ---------------------------------------------------------------------------
# Grading — the per-date series the arena pairs on.
# ---------------------------------------------------------------------------


#: A per-date score is only produced from a fit that never saw that date's
#: label. This names the mechanism in the artifact so a reader of a verdict
#: does not have to infer it from the code that produced it.
OOS_METHOD = "walk_forward_purged"


@dataclass(frozen=True)
class SettledCrossSections:
    """An arm's out-of-sample predictions beside the labels that REALIZED.

    `alpha-engine-config-I10680`. The walk-forward grader already builds a
    predicted and a realized vector for every date it WALKS, and used to
    keep only the rank IC of the pair. Three of the §5.3 veto's four inputs
    are statistics of exactly this block — a realized directional hit rate,
    and the up-probability calibration that `stdev_p_up` and
    `n_high_confidence` are read through — so the block is now carried out
    of the grader rather than recomputed by a second walk somewhere else,
    which is the only way the veto's inputs and the arm's score can be
    guaranteed to describe the same fit on the same dates.

    **Settled only.** A date is here when its `label_horizon` forward return
    is realized on or before the cycle's `as_of` (:func:`settled_training_
    days`). A date whose label has not settled has a prediction and no
    outcome, and counting it would put an unresolved bet in a hit rate.

    **Not gated by `registered_at`** (`alpha-engine-config-I10709`). Every
    date here is still walked forward and still predicted by a fit trained
    only on days that had settled before it — it is the arm's measurable
    BEHAVIOUR, not its track record. The track record is `ModelGrade.series`
    and that one opens at registration; nothing read off this block reaches
    a ladder rung, a paired window or `promote_min_weeks`.

    **Cross-sectional excess, not raw return.** Both sides are demeaned per
    date. M declares `population` as its benchmark — the scored cross-section
    IS the benchmark (plan §9.1) — so "the model was directionally right"
    means right about beating the population, and the 0.50 floor
    :data:`FLOOR_VETO_METRICS` applies is then a genuine coin flip rather
    than a bar that market drift alone clears. Demeaning is a shift, not a
    division: nothing about §5.3's scale-dependence is touched by it.
    """

    dates: tuple[str, ...] = ()
    #: Shape ``(len(dates), n_names)``, cross-sectionally demeaned.
    predicted: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype="float64"))
    #: Shape ``(len(dates), n_names)``, cross-sectionally demeaned.
    realized: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype="float64"))

    def __post_init__(self) -> None:
        if self.predicted.shape != self.realized.shape:
            raise ValueError(
                f"predicted {self.predicted.shape} and realized {self.realized.shape} must "
                "describe the same block; a mismatch would pair a prediction with another "
                "name's outcome"
            )
        if self.predicted.shape[0] != len(self.dates):
            raise ValueError(
                f"{len(self.dates)} date(s) but {self.predicted.shape[0]} row(s) of predictions"
            )

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    def tail(self, n: int) -> SettledCrossSections:
        """The most recent ``n`` settled decision dates."""
        return SettledCrossSections(
            dates=self.dates[-n:], predicted=self.predicted[-n:], realized=self.realized[-n:]
        )


# ---------------------------------------------------------------------------
# Uncertainty calibration — a serving precondition (`alpha-engine-config-I11791`).
# ---------------------------------------------------------------------------

#: The band the mean squared STANDARDISED out-of-sample error must fall in.
#: A std is a claim that ``E[((y - y_hat) / sigma)^2] = 1``; inside
#: ``[0.8, 1.25]`` the claim is off by at most ~12% in std terms either way,
#: which is the precision the executor's conviction band (IR 0.35..0.75) can
#: absorb. Symmetric in log terms (0.8 = 1/1.25): an overconfident std
#: (z_var high) inflates the gate's IR and switches the throttle off, an
#: underconfident one (z_var low) throttles a model that has edge.
Z_VAR_BAND: tuple[float, float] = (0.8, 1.25)

#: The ±1 sigma coverage a Gaussian std would show. RECORDED beside the band
#: and deliberately not gated: daily equity returns are fat-tailed, and a std
#: whose VARIANCE is exactly right covers more than 68% of a fat-tailed
#: distribution within one sigma (a unit-variance Student-t with 4 degrees of
#: freedom covers ~78%). Gating on it would veto a correctly calibrated arm
#: for the shape of the market, not for its std.
GAUSSIAN_ONE_SIGMA_COVERAGE = 0.6827

#: The metric the per-arm calibration reading files on the grading manifest.
UNCERTAINTY_CALIBRATION_METRIC = "model_uncertainty_z_var"


@dataclass(frozen=True)
class UncertaintyCalibration:
    """Whether an arm's served std describes its out-of-sample error.

    Measured on the walk-forward's SETTLED block (:class:`SettledCrossSections`'
    dates): every prediction and every std there come from a fit trained only
    on days whose labels had settled before the scored day, by the same
    :meth:`FittedEstimator.predict_std` the produce path serves through.

    * ``z_var`` — mean of ``((y - y_hat) / sigma)^2`` over every settled
      name-date pair, against :data:`Z_VAR_BAND`. **The gated statistic.**
      Uncentred on purpose: bias is error the std must cover.
    * ``coverage_1sigma`` — share of pairs with ``|z| <= 1``, against
      :data:`GAUSSIAN_ONE_SIGMA_COVERAGE`. Recorded, not gated (see there).
    * ``ir_xs`` — mean over dates of ``std_xs(y_hat) / median(sigma)``: the
      statistic the executor's conviction gate computes off this very std.
    * ``oos_ic`` — mean per-date rank IC over the same block, and
      ``ir_xs_to_ic`` their ratio. For a calibrated linear-Gaussian signal the
      cross-sectional IR and the IC agree to first order, so a ratio far
      above 1 says the gate will read more conviction than the ranking has.
      Recorded, not gated: an IC is a noisy quantity over a short block and a
      ratio against it noisier still.

    ``status`` is ``pass`` | ``fail`` | ``insufficient``. ``insufficient`` —
    no std, or too short a block — FAILS the precondition, because an
    uncomputed gate is not a pass (champion-challenger-policy.md §5.1).
    """

    status: str
    reason: str
    method: str = UNCERTAINTY_OMITTED
    z_var: float | None = None
    z_mean: float | None = None
    coverage_1sigma: float | None = None
    ir_xs: float | None = None
    oos_ic: float | None = None
    ir_xs_to_ic: float | None = None
    n_dates: int = 0
    n_pairs: int = 0
    band: tuple[float, float] = Z_VAR_BAND

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "method": self.method,
            "z_var": self.z_var,
            "z_var_band": list(self.band),
            "z_mean": self.z_mean,
            "coverage_1sigma": self.coverage_1sigma,
            "coverage_1sigma_target": GAUSSIAN_ONE_SIGMA_COVERAGE,
            "ir_xs": self.ir_xs,
            "oos_ic": self.oos_ic,
            "ir_xs_to_ic": self.ir_xs_to_ic,
            "n_dates": self.n_dates,
            "n_pairs": self.n_pairs,
        }

    def as_precondition(self) -> ServingPrecondition:
        """A SERVING precondition, the shape the §5.3 veto already takes.

        The engine reads a failed precondition as INELIGIBLE: a challenger
        cannot be promoted over the incumbent, and an incumbent that fails it
        forces the pointer off itself. That is the intent — a miscalibrated
        std served to the executor switches its turnover throttle off or
        clamps it on, whichever arm carries it.
        """
        return ServingPrecondition(
            name="uncertainty_calibration",
            passed=self.status == "pass",
            reason=self.reason,
        )


def evaluate_uncertainty_calibration(
    predicted: np.ndarray,
    realized: np.ndarray,
    sigma: np.ndarray | None,
    *,
    method: str,
    omitted_reason: str = "",
    min_dates: int = SETTLED_WINDOW_DECISION_DATES,
    band: tuple[float, float] = Z_VAR_BAND,
) -> UncertaintyCalibration:
    """Calibrate ``sigma`` against the realized error of ``predicted``.

    All three arrays are ``(n_dates, n_names)`` and RAW — the fitted label,
    not the demeaned excess :class:`SettledCrossSections` carries — because
    the std is a claim about the error of the number served. Non-finite or
    non-positive cells are excluded pair by pair.
    """
    if sigma is None:
        return UncertaintyCalibration(
            status="insufficient",
            method=method,
            reason=(
                "uncertainty calibration could not be computed: the arm served no "
                f"predictive std ({omitted_reason or 'no reason recorded'}). An arm with no "
                "std disables the executor's conviction gate on promotion, and an "
                "uncomputed gate is not a pass (champion-challenger-policy.md §5.1)"
            ),
        )
    n_dates = int(predicted.shape[0])
    if n_dates < min_dates:
        return UncertaintyCalibration(
            status="insufficient",
            method=method,
            n_dates=n_dates,
            reason=(
                f"uncertainty calibration needs {min_dates} settled out-of-sample decision "
                f"date(s) and has {n_dates}: the window being short, not a producer being "
                "absent"
            ),
        )
    usable = np.isfinite(predicted) & np.isfinite(realized) & np.isfinite(sigma) & (sigma > 0.0)
    n_pairs = int(usable.sum())
    if n_pairs == 0:
        return UncertaintyCalibration(
            status="insufficient",
            method=method,
            n_dates=n_dates,
            reason=f"no settled name-date pair over {n_dates} date(s) carried a finite std",
        )
    z = (realized[usable] - predicted[usable]) / sigma[usable]
    z_var = float(np.mean(z**2))
    coverage = float(np.mean(np.abs(z) <= 1.0))

    irs: list[float] = []
    ics: list[float] = []
    for t in range(n_dates):
        row = usable[t]
        if int(row.sum()) < 2:
            continue
        irs.append(float(np.std(predicted[t][row]) / np.median(sigma[t][row])))
        ic = _rank_ic(predicted[t][row], realized[t][row])
        if ic is not None:
            ics.append(ic)
    ir_xs = float(np.mean(irs)) if irs else None
    oos_ic = float(np.mean(ics)) if ics else None
    ratio = ir_xs / oos_ic if ir_xs is not None and oos_ic is not None and oos_ic > 0 else None

    lo, hi = band
    measured = (
        f"z_var={z_var:.4f} over {n_pairs} out-of-sample name-date pair(s) on {n_dates} "
        f"settled date(s) (band [{lo}, {hi}]), ±1σ coverage {coverage:.3f} "
        f"(Gaussian {GAUSSIAN_ONE_SIGMA_COVERAGE}), IR_xs "
        f"{'n/a' if ir_xs is None else f'{ir_xs:.4f}'} vs OOS IC "
        f"{'n/a' if oos_ic is None else f'{oos_ic:.4f}'}"
    )
    if lo <= z_var <= hi:
        status, reason = "pass", f"std calibrated ({method}): {measured}"
    elif z_var > hi:
        status = "fail"
        reason = (
            f"std OVERCONFIDENT ({method}): {measured}. The realized error is "
            f"{math.sqrt(z_var):.2f}x the served std, so the executor's conviction gate "
            "would read an inflated IR and leave turnover unthrottled"
        )
    else:
        status = "fail"
        reason = (
            f"std UNDERCONFIDENT ({method}): {measured}. The served std is "
            f"{1.0 / math.sqrt(z_var):.2f}x the realized error, so the executor's "
            "conviction gate would throttle a ranking that has edge"
        )
    return UncertaintyCalibration(
        status=status,
        reason=reason,
        method=method,
        z_var=z_var,
        z_mean=float(np.mean(z)),
        coverage_1sigma=coverage,
        ir_xs=ir_xs,
        oos_ic=oos_ic,
        ir_xs_to_ic=ratio,
        n_dates=n_dates,
        n_pairs=n_pairs,
        band=band,
    )


@dataclass(frozen=True)
class ModelGrade:
    """One arm's cycle grade: the OOS series, the CPCV battery, the fit.

    ``series`` is the number the arena pairs on and the pointer is therefore
    decided by, and every date in it is OUT-OF-SAMPLE (see :func:`grade_arm`).
    ``status`` is ``ok`` or ``unmeasurable``; an arm with too little
    out-of-sample history carries ``unmeasurable``, an empty series and a
    ``reason``, and is never handed a backfilled one.

    **There is deliberately no pooled figure on this object** (plan §9.1: "the
    grader refuses to report a single pooled figure"). ``oos_n`` and
    ``in_sample_n`` are reported separately, and a caller that wants a summary
    states which population it is summarising. A single mean across an
    in-sample warm-up and an out-of-sample window is a number no decision can
    legitimately be taken on, and the way it gets taken anyway is by existing.
    """

    series: ArmSeries
    cpcv: CPCVResult
    fit: Fit
    status: str
    reason: str
    oos_start: str
    oos_n: int
    in_sample_n: int
    unrankable_dates: tuple[str, ...] = ()
    oos_method: str = OOS_METHOD
    benchmark: str = "population"
    #: The WALKED dates whose labels have REALIZED, with both sides of each
    #: cross-section. The §5.3 veto's realized inputs are read off this and
    #: nothing else — see :class:`SettledCrossSections`. Deliberately a wider
    #: window than ``series``, which opens at ``registered_at``: see
    #: :func:`grade_arm`'s "two windows" paragraph
    #: (`alpha-engine-config-I10709`).
    settled: SettledCrossSections = field(default_factory=SettledCrossSections)
    #: The served std held against the same settled block
    #: (`alpha-engine-config-I11791`). A serving precondition, read by
    #: :func:`grade`; never part of the score.
    calibration: UncertaintyCalibration = field(
        default_factory=lambda: UncertaintyCalibration(
            status="insufficient", reason="uncertainty calibration was not computed"
        )
    )

    def __post_init__(self) -> None:
        if self.status not in ("ok", "unmeasurable"):
            raise ValueError(f"ModelGrade.status must be ok|unmeasurable; got {self.status!r}")
        if self.status == "unmeasurable" and not self.reason:
            raise ValueError(
                "an unmeasurable grade must carry the reason it could not be measured; "
                "an unexplained absence is indistinguishable from a producer that never ran"
            )


def grade_arm(recipe: ModelRecipe, panel: FeaturePanel, *, as_of: str) -> ModelGrade:
    """Score ``recipe`` per trading day, OUT-OF-SAMPLE, against the population.

    The per-date score is the cross-sectional rank IC of that day's
    predictions against that day's realized forward return — the scored
    cross-section IS the benchmark, which is why M declares `population`
    rather than SPY. The engine then pairs these series across arms; nothing
    here computes a comparison.

    **What changed, and why it had to** (plan §9.1, the out-of-sample clock).
    This function used to fit ONCE on every date ``<= as_of`` and then score
    those same dates with that fit. The series the arena paired on — and so
    the series the champion pointer was decided by — was therefore in-sample,
    and the only out-of-sample number on this object, ``cpcv``, was consumed
    by nothing on the promotion path. Measured on 40 pure-noise features over
    a pure-noise label: the in-sample series read ``+0.0728`` mean IC while
    CPCV OOS read ``-0.0214``, and a 40-feature arm beat a 3-feature arm
    ``0.0728`` vs ``0.0118`` on data containing no signal at all. The slot was
    ranking capacity to overfit and calling it edge. Exposing ``cpcv``
    alongside the in-sample series would not have fixed it: the number the
    pointer reads is the one that has to change.

    **The construction.** Walking forward over the panel's own session axis:

    * the window opens at ``max(recipe.registered_at, first date with a full
      settled training window)`` — an arm accumulates evidence from
      registration, never before it, so a three-day-old arm cannot be handed a
      120-date track record;
    * a day is scored by a fit trained only on days whose labels had SETTLED
      by that day (:func:`settled_training_days`), which is the purge — the
      day's own label, and the ``label_horizon`` days before it whose labels
      overlap it, are outside the fit;
    * refits happen on the recipe's declared ``refit_cadence_trading_days``,
      which is the cadence the arm actually runs at; a fit carried forward
      between refits is older than the day it scores and so still strictly
      out-of-sample. The cadence is anchored at the END OF THE WARM-UP — the
      first day the arm has a fit that could have existed — not at
      ``registered_at``, so one arm has one walk-forward whatever date it was
      filed on.

    **Two windows, and only one of them is the registration clock**
    (`alpha-engine-config-I10709`). ``series`` — the track record the arena
    pairs, and so everything ``promote_min_weeks`` measures — opens at
    ``registered_at`` and nothing widens it. ``settled`` — the block the §5.3
    behavioural veto's realized inputs are read off (:func:`serving_metrics`)
    — is every walked date whose label has realized, registration or no
    registration. The veto is a SERVING PRECONDITION about how the arm behaves
    (dispersion, a directional hit rate), not evidence of edge: it can refuse
    an arm and can never promote one, and each of its dates is predicted by a
    fit trained only on days settled before it, so widening it backfills no
    track record and clears no age bar.

    Measured 2026-09-14, which is why this distinction is written down: with
    one window for both, ``residual_momentum`` — registered 2026-09-01, 68
    backfilled sessions behind it, 47 paired dates in the arena — carried 0
    settled dates, the veto read "could not be computed" for three of its four
    inputs, and the arm was INELIGIBLE for a reason no amount of accumulated
    history could resolve inside :func:`_grade_lookback`'s window. A gate dark
    for a new arm's first ~50 sessions is dark exactly where it is needed.

    **Nothing is backfilled.** Too little OOS history is ``status ==
    "unmeasurable"`` with an empty series and a reason. A day whose
    cross-section cannot be ranked — a collapsed constant prediction, a flat
    label block — is a MISS on the series (`ArmSeries.misses`), which the
    engine excludes from every window, because "unrankable" is not "zero
    skill".

    **The series carries its feature-layer lineage** (`alpha-engine-config-
    I9903`, wired by `-I9963`). `ArmSeries.lineage` is an opaque
    `dimension -> distinct values` map the arena engine passes through
    unread and `ScoreLadder` emits per ladder entry, so a verdict artifact
    can answer "did this champion's score series rest on one feature-layer
    version or several" without walking every constituent run manifest. The
    M slot declares one dimension, `feature_version`, and its value is the
    panel's — not a version supplied by a caller.

    **No scheduled job calls this function** (`alpha-engine-config-I9957`,
    still true: the whole of this module is reachable only from `tests/`).
    The lineage above is therefore a CONTRACT exercised by tests, not a fact
    observed on a live M cycle, and it reaches no `arena_cycle` document any
    scheduled run writes until phase 3 builds the M cycle job.
    """
    fit = train_arm(recipe, panel, as_of=as_of)
    horizon = recipe.label_horizon_trading_days
    cadence = recipe.refit_cadence_trading_days
    minimum = recipe.training_window.min_trading_days
    n_names = len(panel.names)

    scorable = [i for i, day in enumerate(panel.dates) if day <= as_of]
    # The scored dates whose labels have realized by `as_of`. Computed once,
    # from the same function the purge uses, so "settled" means one thing on
    # the training side and the measurement side (`alpha-engine-config-I10680`).
    realized_by_as_of = set(settled_training_days(panel, as_of=as_of, label_horizon=horizon))
    settled_dates: list[str] = []
    settled_predicted: list[np.ndarray] = []
    settled_realized: list[np.ndarray] = []
    # The calibration block (`alpha-engine-config-I11791`): the same settled
    # dates, RAW rather than demeaned, with the std the walked fit served.
    calibration_predicted: list[np.ndarray] = []
    calibration_realized: list[np.ndarray] = []
    calibration_sigma: list[np.ndarray] = []
    std_methods: set[str] = set()
    std_omitted: str = ""
    in_sample_n = 0
    scores: dict[str, float] = {}
    unrankable: list[str] = []
    fitted: FittedEstimator | None = None
    last_refit: int | None = None

    for i in scorable:
        day = panel.dates[i]
        train_days = settled_training_days(panel, as_of=day, label_horizon=horizon)
        if recipe.training_window.kind == "rolling":
            train_days = train_days[-minimum:]
        if len(train_days) < minimum:
            # Warm-up: the arm has no fit that could have existed on this day.
            # Counted and reported as `in_sample_n`, never scored — the count
            # is what makes "OOS N = 4" legible beside "panel N = 160".
            in_sample_n += 1
            continue
        if fitted is None or last_refit is None or (i - last_refit) >= cadence:
            # `with_uncertainty`: the walked fit carries the same std the
            # serving fit does, so the calibration below grades the served
            # construction rather than a cheaper stand-in for it.
            fitted, _, _ = _fit_rows(recipe, panel, train_days, with_uncertainty=True)
            last_refit = i
        rows = i * n_names + np.arange(n_names)
        design = _design(recipe, panel, rows)
        predicted = fitted.predict(design)
        actual = panel.forward_returns.reshape(-1)[rows]
        if i in realized_by_as_of:
            std = fitted.predict_std(design)
            std_methods.add(std.method)
            if std.total is None:
                std_omitted = std_omitted or f"{day}: {std.note}"
            else:
                calibration_predicted.append(predicted)
                calibration_realized.append(_target_labels(recipe, panel, rows))
                calibration_sigma.append(std.total)
            # Demeaned per date: M's benchmark is the cross-section it scored
            # (plan §9.1), so the quantity with a settled outcome is the
            # excess, not the raw return. An unrankable date is still a
            # settled observation — it is a miss on the SERIES because "no
            # ordering" is not "zero skill", which says nothing about whether
            # the day's directions were right.
            #
            # Collected BEFORE the registration gate below, and that placement
            # is the whole of `alpha-engine-config-I10709`. See the
            # "two windows" paragraph in this function's docstring.
            #
            # Demeaned over the names carrying BOTH sides, and only them
            # (`alpha-engine-config-I10709`, the second half). A plain `.mean()`
            # over a cross-section holding one non-finite name returns NaN and
            # writes NaN into every one of that date's 900-odd entries, so a
            # single unpriced ticker silently voided the whole date — and, on
            # the real universe, all 30 of them: measured 2026-09-14, 0 of
            # 27,240 name-date pairs finite, `model_hit_rate_30d` absent and
            # the up-probability calibration refusing a block it read as
            # constant. Both downstream readers mask non-finite pairs already
            # (:func:`realized_hit_rate`, :func:`calibrate_up_probability`), so
            # the mask belongs here, where the population being demeaned is
            # decided: the excess is measured against the names actually
            # scored, which is the same population both sides describe.
            usable = np.isfinite(predicted) & np.isfinite(actual)
            if usable.any():
                settled_dates.append(day)
                settled_predicted.append(
                    np.where(usable, predicted - predicted[usable].mean(), np.nan)
                )
                settled_realized.append(np.where(usable, actual - actual[usable].mean(), np.nan))
        if day < recipe.registered_at:
            # Before registration the arm did not exist to be SCORED. Plan
            # §9.1: the track record BEGINS at registration, so these dates
            # reach no series, no ladder rung and no paired window.
            in_sample_n += 1
            continue
        ic = _rank_ic(predicted, actual)
        if ic is None:
            unrankable.append(day)
            continue
        scores[day] = ic

    cpcv = cpcv_oos_ic(
        panel,
        recipe=recipe,
        cpcv=recipe.cpcv,
        label_horizon_trading_days=recipe.label_horizon_trading_days,
    )
    # One method per arm in practice; joined rather than picked, so an arm
    # whose std construction changed mid-window says so on the artifact.
    std_method = " + ".join(sorted(std_methods)) or UNCERTAINTY_OMITTED

    def _block(values: list[np.ndarray]) -> np.ndarray:
        return np.array(values, dtype="float64").reshape(len(values), n_names)

    calibration = evaluate_uncertainty_calibration(
        _block(calibration_predicted),
        _block(calibration_realized),
        None if std_omitted else _block(calibration_sigma),
        method=std_method,
        omitted_reason=std_omitted,
    )
    oos_start = min(scores) if scores else recipe.registered_at
    if scores:
        status, reason = "ok", ""
    else:
        status = "unmeasurable"
        reason = (
            f"arm {recipe.name!r} has no out-of-sample date up to {as_of}: its window opens "
            f"at registered_at={recipe.registered_at} and needs "
            f"{minimum} settled training day(s) at a {horizon}-session label horizon before "
            f"its first score. {in_sample_n} panel date(s) fell in the warm-up and "
            f"{len(unrankable)} could not be ranked. An arm with no out-of-sample history "
            "gets no series — a backfilled one is what let a three-day-old arm carry a "
            "120-date track record past `promote_min_weeks` (plan §9.1)."
        )
    return ModelGrade(
        series=ArmSeries(
            arm_id=fit.arm_id,
            scores=scores,
            misses=frozenset(unrankable),
            # The M slot's own provenance, carried to the verdict surface
            # (`alpha-engine-config-I9903`/`-I9963`). Every date scored above
            # comes from THIS panel, so the panel's resolved feature-layer
            # version is the lineage of the whole series and no manifest walk
            # is needed to derive it.
            #
            # Declared only when there IS a scored date. The contract is "the
            # distinct values this dimension took across the dates in
            # `scores`", and an unmeasurable arm has no dates — declaring the
            # panel's version anyway would record a version the series never
            # rested on. `{}` is the honest reading, and the engine's own
            # normaliser refuses a dimension with nothing to report rather
            # than emitting an empty claim.
            lineage={"feature_version": (panel.feature_version,)} if scores else {},
        ),
        cpcv=cpcv,
        fit=fit,
        status=status,
        reason=reason,
        oos_start=oos_start,
        oos_n=len(scores),
        in_sample_n=in_sample_n,
        unrankable_dates=tuple(unrankable),
        settled=SettledCrossSections(
            dates=tuple(settled_dates),
            predicted=np.array(settled_predicted, dtype="float64").reshape(
                len(settled_dates), n_names
            ),
            realized=np.array(settled_realized, dtype="float64").reshape(
                len(settled_dates), n_names
            ),
        ),
        calibration=calibration,
    )


# ---------------------------------------------------------------------------
# The M cycle job — `experiment.run --slot m` and `experiment.grade --slot m`.
#
# `alpha-engine-config-I9957` deliverables 1 and 2. Everything above this line
# was reachable only from `tests/` until this section existed: the loader had
# no production caller, so `SlotRecipes.refusal_metrics` — one `unservable`
# row per refused arm — landed on no manifest a scheduled run ever wrote, and
# a standing refusal was a fact nobody was shown.
#
# The shape is the one every other slot already has (plan §4.4, "four slots,
# one engine"): `produce` and `grade` with `crucible.slots.research`'s
# signature, read off the module by `crucible.slots.dispatchable_slots`.
# M differs from U and R in exactly one place — how its cross-section is
# produced. A recipe is FITTED (`design_panel` -> `train_arm` ->
# `predict_cross_section`) rather than ranked by a pure function, and the
# fitted cross-section is written twice: once as the `arm_predictions.v1`
# artifact a stacked arm consumes, and once as the `ShadowSelection` +
# `ScoredCrossSection` pair `crucible.slots.cycle.run_grade` scores. The
# grading half is `run_grade` UNCHANGED — a second copy of the grader for one
# slot is the four-drifting-implementations shape v2 exists to remove.
# ---------------------------------------------------------------------------

#: This module's slot key, read by `crucible.slots.dispatchable_slots` through
#: :func:`produce` / :func:`grade` rather than from this constant.
SLOT = "m"

#: How many names an M arm's shadow SELECTS out of the cross-section it
#: scored. The M recipe declares no `top_n` — it predicts an alpha for every
#: name and expresses no view about portfolio size, which is the S slot's
#: decision — so the count is the harness's, and it is the same default
#: `crucible.slots.grading._top_n` applies to a U/R recipe that omits one.
#: Identical across every M arm on purpose: policy §4 grades a slot's arms on
#: one axis, and two arms selecting different counts have different dispersion
#: before either has any skill.
M_SELECTION_TOP_N = 10

#: The metric one arm's out-of-sample CPCV rank IC files on the grading job's
#: manifest. Named rather than spelled at the call site so a console adapter
#: and a test read the same literal.
CPCV_OOS_IC_METRIC = "model_cpcv_oos_ic"


@dataclass(frozen=True)
class RegisteredModelArm:
    """A loaded :class:`ModelRecipe` in the shape the register and grader read.

    `crucible.slots.arms.register_arms` and `crucible.slots.cycle.run_grade`
    are written against `ArmSpec` — `arm_id`, `spec`, `registered_at`,
    `supersedes`, `control`, `params`. An M recipe carries the same facts
    under a different document schema (it has no `ranker` and no `params`),
    which is exactly why `load_arm_specs` refuses slot `m` by name
    (`crucible.slots.arms.FOREIGN_RECIPE_LOADERS`).

    **The id is the RECIPE's, never re-derived here.** Wrapping a
    `ModelRecipe` in a real `ArmSpec` would hash `ranker`/`params` into
    `derive_arm_id` and produce a second id for one arm — the register, the
    shadows, the predictions artifact and the series would then each speak
    about a different arm, and every surface would render it as healthy.
    This adapter forwards :attr:`ModelRecipe.arm_id` and
    :attr:`ModelRecipe.spec` untouched, so there is one identity.

    ``params`` exists for one reader: `run_grade`'s `_control_top_n`, which
    count-matches the slot's controls to the arms they are checking.
    """

    recipe: ModelRecipe
    top_n: int = M_SELECTION_TOP_N

    def __post_init__(self) -> None:
        """§4.12: the OOS clock starts on a SESSION, or it starts nowhere.

        The same assertion `ArmSpec.__post_init__` makes, made here for the
        same reason: `registered_at` is what every ladder rung, eligibility
        rung and grace rung is counted from, so a recipe naming a Saturday
        starts its whole eligibility clock on a day the market never traded.
        :class:`ModelRecipe` validates the field is an ISO date and stops
        there — a date and a session are two different claims.
        """
        from crucible.calendar import assert_trading_day  # noqa: PLC0415 - avoids a cycle

        assert_trading_day(
            self.recipe.registered_at,
            context=(
                f"M arm {self.recipe.slot}:{self.recipe.name} `registered_at` "
                f"(source: {self.recipe.source_key or 'constructed in code'})"
            ),
        )

    @property
    def name(self) -> str:
        return self.recipe.name

    @property
    def slot(self) -> str:
        return self.recipe.slot

    @property
    def arm_id(self) -> str:
        return self.recipe.arm_id

    @property
    def spec(self) -> dict[str, Any]:
        return self.recipe.spec

    @property
    def registered_at(self) -> str:
        return self.recipe.registered_at

    @property
    def params(self) -> dict[str, Any]:
        return {"top_n": self.top_n}

    #: The register LINK, which is not the same fact as the recipe's declared
    #: `supersedes` — see :func:`registration_specs`. Set there, never here.
    supersedes: str | None = None
    #: Provenance the register row carries verbatim: the declared lineage,
    #: including a parent this slot refuses and therefore never registers.
    notes: str = ""
    #: An M recipe is never a control: controls are GENERATED by
    #: `crucible.slots.arms.control_specs` and never filed, precisely so a
    #: planted-edge arm cannot sit in the strategy tree where an operator
    #: could clear the flag (§10.1).
    control: bool = False
    control_kind: str | None = None
    bootstrap: bool = False


def registration_specs(loaded: SlotRecipes) -> list[RegisteredModelArm]:
    """The slot's registered recipes, with their declared lineage resolved.

    Thin per-slot adapter over `crucible.slots.arms.resolve_declared_lineage`
    (`alpha-engine-config-I10637`, `policy-shared-code`'s second-adoption
    trigger: this function and `crucible.slots.strategy.registration_specs`
    carried the identical lineage-resolution guard, raising the identical
    :class:`~crucible.slots.arms.SupersededArmUndeclaredError`, over a
    different recipe type). The resolution logic — what makes an M arm that
    supersedes a declared-but-refused sibling register anyway
    (`alpha-engine-config-I9957`, `-I9808` ruling (b)) — now lives once, in
    `crucible.slots.arms`; what stays here is only the M-specific shape:
    `loaded.registered` is a tuple of raw `ModelRecipe`s (M has no separate
    "registered arm" wrapper until this function builds one), and the output
    wraps each in :class:`RegisteredModelArm`.
    """
    resolved = resolve_declared_lineage(
        registered=[
            (recipe.name, recipe.arm_id, recipe.supersedes) for recipe in loaded.registered
        ],
        refused=[r.arm for r in loaded.refused],
    )
    specs: list[RegisteredModelArm] = []
    for recipe in loaded.registered:
        link, notes = resolved[recipe.arm_id]
        specs.append(RegisteredModelArm(recipe, supersedes=link, notes=notes))
    return specs


def _in_dependency_order(specs: Sequence[RegisteredModelArm]) -> list[RegisteredModelArm]:
    """Base arms before the arms that stack on them, name-ordered within a rank.

    A stacked arm's design matrix reads `predictions/{base}/{day}.json`, which
    the base arm's own produce writes THIS cycle. Producing in file-name order
    would therefore refuse the stack on the one session it could have been
    satisfied — the base's artifact for today does not exist until the base
    has run. The cycle is already impossible: `partition_producible` runs
    `_assert_acyclic` at load and refuses the whole slot on one, so a rank
    always exists here.
    """
    by_name = {s.name: s for s in specs}
    rank: dict[str, int] = {}

    def _rank(name: str, seen: frozenset[str]) -> int:
        if name in rank:
            return rank[name]
        spec = by_name[name]
        bases = [r.ref for r in spec.recipe.inputs if r.kind == "predictions" and r.ref in by_name]
        rank[name] = 1 + max((_rank(b, seen | {name}) for b in bases), default=-1)
        return rank[name]

    for spec in specs:
        _rank(spec.name, frozenset())
    return sorted(specs, key=lambda s: (rank[s.name], s.name))


def _load_slot(ctx: Any, *, settings: Any) -> SlotRecipes:
    """Load the M slot and put every refusal on THIS run's manifest, first.

    Deliverables 1 and 2 of `alpha-engine-config-I9957` in one place, and the
    order matters in both directions:

    * a refused arm's `unservable` row is recorded BEFORE any fitting work,
      so it reaches the manifest whether the rest of the run succeeds or
      raises — `crucible.runner.run_job` writes the manifest in a `finally`,
      and metrics recorded before the raise are on it;
    * when NOTHING registers, :class:`SlotUnservableError` is re-raised after
      the rows are recorded rather than propagating straight out of the
      loader. Without this the whole-slot case would page with a `reason` and
      no per-arm rows — the least informative manifest of the three possible
      outcomes, on the worst of them.

    The source is the checkout when one is configured and the store otherwise,
    the same resolution order `crucible.slots.arms.load_arm_specs` uses: a
    developer editing `alpha-engine-config/strategy/` expects the edit to take
    effect, and a spot box has no checkout at all.
    """
    strategy_dir = getattr(settings, "strategy_dir", None)
    directory = Path(strategy_dir) / "arms" / SLOT if strategy_dir is not None else None
    try:
        loaded = load_model_recipes(directory, store=None if directory is not None else ctx.store)
    except SlotUnservableError as exc:
        for metric in SlotRecipes(registered=(), refused=exc.refusals).refusal_metrics(slot=SLOT):
            ctx.record_metric(metric)
        raise
    for metric in loaded.refusal_metrics(slot=SLOT):
        ctx.record_metric(metric)
    return loaded


def _registered_arms(ctx: Any, *, settings: Any) -> tuple[SlotRecipes, list[RegisteredModelArm]]:
    loaded = _load_slot(ctx, settings=settings)
    return loaded, registration_specs(loaded)


def _per_arm_refusal(recipe: ModelRecipe, exc: Exception) -> InputRefusal:
    """One :class:`InputRefusal` for an arm whose own inputs refused it.

    `alpha-engine-config-I11021`. The produce loop and the grade loop absorb
    the SAME named set (:data:`crucible.slots.inputs.PER_ARM_REFUSALS`) and
    render it through this one function, so the two manifests cannot describe
    the same condition differently.

    ``unresolvable`` comes off the exception when it carries one and from the
    recipe's declared prediction inputs otherwise — which is what a
    :class:`~crucible.slots.inputs.BasePredictionsUnavailableError` is always
    about. It is never empty: a refusal row naming no input is a row an
    operator cannot act on.
    """
    unresolvable = tuple(getattr(exc, "unresolvable", ()) or ()) or tuple(
        r.text for r in recipe.inputs if r.kind == "predictions"
    )
    return InputRefusal(arm=recipe.name, unresolvable=unresolvable, reason=str(exc))


#: How far back the weekly fills a stacked arm's base itself, in multiples of
#: that base's own `refit_cadence_trading_days` (`alpha-engine-config-I16157`).
#: Two cadences covers one missed weekly plus the week the daily serve then
#: could not score; a longer gap is a warm-up or an outage and stays a
#: refusal that names `experiment.backfill`.
BASE_GAP_FILL_CADENCES = 2

#: The metric row a filled base gap leaves on the producing run's manifest.
BASE_GAP_FILLED_METRIC = "base_gap_filled"


def _write_arm_session(
    ctx: RunContext, spec: RegisteredModelArm, panel: FeaturePanel, *, trading_day: str
) -> tuple[str, int]:
    """Fit one arm on ``panel`` and write its session: returns its id and the
    rows excluded.

    :func:`train_arm`, :func:`predict_cross_section` (through
    :func:`score_cross_section`), then two writes of the same numbers --

    * :func:`produce_arm_predictions`, the `arm_predictions.v1` artifact a
      stacked arm consumes and `crucible explain` walks;
    * a :class:`~crucible.slots.grading.ShadowSelection` and
      :class:`~crucible.slots.grading.ScoredCrossSection` through
      `write_shadow` / `write_cross_section`, exactly as
      `crucible.slots.cycle.run_produce` writes them for R.

    One function for the weekly's arms and for a base session the weekly
    fills (:func:`_fill_recent_base_gap`), so a filled session is the same
    three artifacts `experiment.backfill` writes.
    """
    from crucible.slots.grading import (  # noqa: PLC0415 - avoids a cycle
        ScoredCrossSection,
        ShadowSelection,
        write_cross_section,
        write_shadow,
    )

    recipe = spec.recipe
    excluded_rows = 0
    fit = train_arm(recipe, panel, as_of=trading_day)
    if fit.completeness is not None:
        # §9.2 class 4 and class 5, both: the count with its reason, and
        # the ratio with the ceiling it was measured against. An excluded
        # ticker-row that reaches no manifest is a suppression collection
        # with no file (`crucible/AGENTS.md` rule 4).
        ctx.record_metric(fit.completeness.as_metric(slot=SLOT, phase="training"))
        if fit.completeness.rows_excluded:
            ctx.record_rejected(fit.completeness.detail, fit.completeness.rows_excluded)
            excluded_rows += fit.completeness.rows_excluded
    predicted, serving = score_cross_section(fit, panel, trading_day=trading_day)
    ctx.record_metric(serving.as_metric(slot=SLOT, phase="serving"))
    if serving.rows_excluded:
        ctx.record_rejected(serving.detail, serving.rows_excluded)
        excluded_rows += serving.rows_excluded
    produce_arm_predictions(ctx, fit=fit, panel=panel, trading_day=trading_day)
    ranked = sorted(predicted.items(), key=lambda item: (-item[1], item[0]))
    shadow = ShadowSelection(
        arm_id=fit.arm_id,
        trading_day=trading_day,
        selection=tuple(ticker for ticker, _ in ranked[: spec.top_n]),
        population=tuple(sorted(predicted)),
        # Provenance, not a lookup: the M slot resolves no `crucible.slots.
        # rankers` callable, and naming one here would claim a ranking
        # function this arm never ran. The estimator IS what ranked it.
        ranker=f"model:{recipe.estimator.kind}",
        params=dict(spec.params),
        feature_version=panel.feature_version,
    )
    write_shadow(ctx.store, shadow)
    ctx.record_output(
        shadow_key(shadow.arm_id, shadow.trading_day),
        json.dumps(shadow.to_dict(), indent=2, sort_keys=True).encode("utf-8"),
        schema_version="shadow.v1",
    )
    cross_section = ScoredCrossSection(
        arm_id=fit.arm_id,
        trading_day=trading_day,
        ranks=tuple(
            (ticker, score, position) for position, (ticker, score) in enumerate(ranked, start=1)
        ),
    )
    write_cross_section(ctx.store, cross_section)
    ctx.record_output(
        cross_section_key(cross_section.arm_id, cross_section.trading_day),
        json.dumps(cross_section.to_dict(), indent=2, sort_keys=True).encode("utf-8"),
        schema_version="cross_section.v2",
    )
    return fit.arm_id, excluded_rows


def _recent_sessions(trading_day: str, count: int) -> list[str]:
    """The ``count`` NYSE sessions before ``trading_day``, oldest first."""
    from crucible.calendar import previous_trading_day  # noqa: PLC0415 - avoids a cycle

    days: list[str] = []
    day = dt.date.fromisoformat(trading_day)
    while len(days) < count:
        day = previous_trading_day(day)
        days.append(day.isoformat())
    return sorted(days)


def _fill_recent_base_gap(
    ctx: RunContext,
    exc: Exception,
    *,
    trading_day: str,
    recipes: Sequence[ModelRecipe],
    specs: Mapping[str, RegisteredModelArm],
    settings: object,
) -> list[str]:
    """Produce a stacked arm's missing base sessions, when the gap is short and recent.

    `alpha-engine-config-I16157`. One missed weekly leaves the champion's
    fit of record past its cadence, so every daily serve after it fails and
    writes no base predictions; the next weekly then refused the stack as
    warming on exactly those sessions, never refitted it, and the slot stayed
    wedged with nothing scheduled to unwedge it.

    The fill is the same fit `experiment.backfill` makes for each session --
    :func:`design_panel` at the session, point-in-time, then
    :func:`_write_arm_session` -- under the weekly's own manifest
    (:func:`crucible.runner.rebind_trading_day`), so the sessions it writes
    are byte-for-byte what the backfill would have written.

    Bounded, and anything outside the bound returns ``[]`` so the caller
    keeps the refusal, whose message names the backfill command:

    * the refusal is a :class:`BasePredictionsUnavailableError` that names
      its base and the missing sessions;
    * the base is a registered arm;
    * every missing session is one of the last
      :data:`BASE_GAP_FILL_CADENCES` x the base's refit cadence before
      ``trading_day``. A gap further back is a base still warming up or an
      outage, and a person decides how to repair it.

    A base session that itself refuses (its own base gap, an empty design)
    stops the fill and is returned as nothing filled; the stack then refuses
    with its original cause. A :class:`TrainingIntegrityError` is not caught:
    it fails the slot, as it does on the weekly's own arms.
    """
    from crucible.runner import rebind_trading_day  # noqa: PLC0415 - avoids a cycle

    if not isinstance(exc, BasePredictionsUnavailableError) or not exc.missing:
        return []
    spec = specs.get(exc.base_arm_id or "")
    if spec is None:
        return []
    base = spec.recipe
    window = set(
        _recent_sessions(trading_day, BASE_GAP_FILL_CADENCES * base.refit_cadence_trading_days)
    )
    if not set(exc.missing) <= window:
        return []
    for session in exc.missing:
        day_ctx = rebind_trading_day(ctx, dt.date.fromisoformat(session))
        try:
            panel = _stack_aware_panel(
                day_ctx,
                base,
                source=FeatureLayerSource(store=ctx.store),
                trading_day=session,
                recipes=recipes,
                specs=specs,
                settings=settings,
            )
        except PER_ARM_REFUSALS:
            return []
        _write_arm_session(day_ctx, spec, panel, trading_day=session)
    ctx.record_metric(
        {
            "name": BASE_GAP_FILLED_METRIC,
            "module": f"crucible.slots.{SLOT}",
            "metric_type": "repair",
            "value": float(len(exc.missing)),
            "unit": "sessions",
            "n_floor": 1,
            "status": "OK",
            "status_reason": (
                f"base arm {base.arm_id!r} had no predictions for {len(exc.missing)} "
                f"recent session(s) ({exc.missing[0]}..{exc.missing[-1]}); produced them "
                f"before fitting the arm that stacks on it for {trading_day}"
            ),
            "source_path": f"arm_predictions/{base.arm_id}/",
            "last_updated_utc": _utc_now(),
        }
    )
    return list(exc.missing)


def _stack_aware_panel(
    ctx: RunContext,
    recipe: ModelRecipe,
    *,
    source: FeatureLayerSource,
    trading_day: str,
    recipes: Sequence[ModelRecipe],
    specs: Mapping[str, RegisteredModelArm],
    settings: object,
) -> FeaturePanel:
    """:func:`design_panel` over the recipe's whole training window, filling a
    short recent gap on each base, once per base (:func:`_fill_recent_base_gap`),
    before refusing.

    The window is the declared one plus the label horizon whose final rows
    `settled_training_days` purges: asking for fewer sessions than the
    recipe's own `min_trading_days` would make `train_arm` refuse a window
    the store could have supplied.
    """

    def build() -> FeaturePanel:
        return design_panel(
            recipe,
            source=source,
            trading_day=trading_day,
            recipes=recipes,
            store=ctx.store,
            lookback_trading_days=_produce_lookback(recipe),
            ctx=ctx,
            strategy_dir=getattr(settings, "strategy_dir", None),
        )

    # One fill per base: a stack reads several bases, and one missed weekly
    # leaves a gap on each, but the panel names one base per refusal. A base
    # refused again after its own fill made no progress, so the refusal stands.
    filled: set[str | None] = set()
    while True:
        try:
            return build()
        except BasePredictionsUnavailableError as exc:
            if exc.base_arm_id in filled or not _fill_recent_base_gap(
                ctx, exc, trading_day=trading_day, recipes=recipes, specs=specs, settings=settings
            ):
                raise
            filled.add(exc.base_arm_id)


def _produce_arms(ctx: Any, *, settings: Any, **kwargs: Any) -> dict[str, Any]:
    """Fit every selected M arm for one trading day and write its cross-section.

    The PRODUCE mechanics and nothing else. The SERVING half — republishing
    the champion pointer's own `arm_predictions.v1` document under the
    trader's key — lives in :func:`produce`, which is the only M entry point
    that reads the pointer (`alpha-engine-config-I11005`).

    The M half of `experiment.run`. Same signature as
    `crucible.slots.research.produce`, because `crucible.track_a` dispatches
    both through one call and `crucible.slots.dispatchable_slots` reads this
    name off the module.

    Per arm, in base-before-stack order: :func:`design_panel` (the ONE seam
    that materialises a declared `predictions[...]` input),
    :func:`train_arm`, :func:`predict_cross_section`, then two writes of the
    same numbers —

    * :func:`produce_arm_predictions`, the `arm_predictions.v1` artifact a
      stacked arm consumes and `crucible explain` walks;
    * a :class:`~crucible.slots.grading.ShadowSelection` and
      :class:`~crucible.slots.grading.ScoredCrossSection` through
      `write_shadow` / `write_cross_section`, exactly as
      `crucible.slots.cycle.run_produce` writes them for R — which is what
      lets `run_grade` score M with no M-specific grading code at all.

    Both are derived from ONE :func:`predict_cross_section` call, so the
    artifact a stacked arm trains on and the shadow the arena scores can
    never be two different rankings of one session.

    **A `TrainingIntegrityError` fails the whole slot run** (plan §4.4, Brian
    ruling 2026-08-29). It is not caught here and must not be: arms in a slot
    share a training substrate, so a defect that spoils one fit is evidence
    the cycle's inputs are compromised, and "this arm had nothing to say" and
    "this arm's inputs were broken" must never render alike.
    """
    from crucible.calendar import assert_trading_day  # noqa: PLC0415 - avoids a cycle
    from crucible.slots import get_slot  # noqa: PLC0415 - avoids a cycle
    from crucible.slots.arms import (  # noqa: PLC0415 - avoids a cycle
        control_specs,
        read_register,
        register_arms,
        write_register,
    )
    from crucible.slots.cycle import MissingArtifactError  # noqa: PLC0415 - avoids a cycle

    arm_name: str | None = kwargs.get("arm_name")
    feature_version: str | None = kwargs.get("feature_version")
    slot_spec = get_slot(SLOT)
    trading_day = ctx.trading_day.isoformat()
    assert_trading_day(
        ctx.trading_day, context=f"experiment.run --slot {SLOT} --date {trading_day}"
    )

    loaded, specs = _registered_arms(ctx, settings=settings)
    if arm_name is not None:
        specs = [s for s in specs if s.name == arm_name]
        if not specs:
            raise MissingArtifactError(
                f"no arm named {arm_name!r} registered in slot {SLOT!r}; the slot "
                f"registered {[r.name for r in loaded.registered]} and refused "
                f"{[r.arm for r in loaded.refused]}. Producing nothing and exiting 0 "
                "would be indistinguishable from an arm that ran and predicted nothing."
            )

    register = read_register(ctx.store, SLOT)
    register, _ = register_arms(register, [*specs, *control_specs(slot_spec)], filed_on=trading_day)
    write_register(ctx.store, SLOT, register)

    source = FeatureLayerSource(store=ctx.store, version=feature_version)
    # The WHOLE registered set, never the `--arm` filtered one: `design_panel`
    # derives a stacked arm's base id from the recipe set it is given, so a
    # filtered set makes `experiment.run --slot m --arm <a stack>` refuse its
    # own base as an arm the slot does not declare. Which arms PRODUCE is a
    # different question from which arms the slot DECLARES.
    recipes = list(loaded.registered)
    produced: list[str] = []
    warming: list[InputRefusal] = []
    warming_ids: dict[str, str] = {}
    excluded_rows = 0
    # Every registered arm's spec, not the `--arm` filtered set: a gap fill
    # produces a BASE the filtered run may not have selected.
    specs_by_id = {s.recipe.arm_id: s for s in registration_specs(loaded)}
    for spec in _in_dependency_order(specs):
        recipe = spec.recipe
        try:
            panel = _stack_aware_panel(
                ctx,
                recipe,
                source=source,
                trading_day=trading_day,
                recipes=recipes,
                specs=specs_by_id,
                settings=settings,
            )
        except PER_ARM_REFUSALS as exc:
            # A DELIBERATE per-arm refusal, and the only swallow in this loop.
            #
            # The set absorbed is `crucible.slots.inputs.PER_ARM_REFUSALS` —
            # typed, named and exhaustive, never a bare `except Exception`.
            # It gained `EmptyDesignMatrixError` in `alpha-engine-config
            # -I11021`, where an arm resolving no design column raised an
            # untyped `ValueError` out of `FeatureLayerSource.panel()` and
            # ended the whole slot's run.
            #
            # Failure mode absorbed: a stacked arm's base has not produced a
            # prediction for every session of the stack's training window yet.
            # That is a WARM-UP, not a broken input — the base is registered,
            # producible, and filling its own history one cycle at a time —
            # and it is unsatisfiable by construction on the base arm's first
            # `min_trading_days` cycles. Left slot-wide it makes the whole M
            # slot unproducible for as long as any stacked arm is filed, which
            # is exactly the blast radius `alpha-engine-config-I9955` removed
            # one layer in, at registration; the arm Brian's I9808 ruling (b)
            # added is a stack, so the condition is live from the first cycle.
            #
            # Why the deliverable survives: the base arm and every unstacked
            # sibling produce normally, so the slot serves and accumulates
            # evidence. Recording surface: `ARM_REFUSED_METRIC` on THIS run's
            # manifest with `status: unservable`, the same row and the same
            # vocabulary a registration refusal files, naming the arm, the
            # input and the missing sessions.
            #
            # What is NOT absorbed: a defective feature layer, a non-finite
            # prediction, or a training window the layer cannot supply. Those
            # are `TrainingIntegrityError` and still fail the whole slot.
            warming.append(_per_arm_refusal(recipe, exc))
            warming_ids[recipe.name] = recipe.arm_id
            continue
        arm_id, excluded = _write_arm_session(ctx, spec, panel, trading_day=trading_day)
        excluded_rows += excluded
        produced.append(arm_id)

    for refusal in warming:
        ctx.record_metric(
            SlotRecipes(registered=(), refused=(refusal,)).refusal_metrics(slot=SLOT)[0]
        )
    if warming and not produced:
        # Every arm that registered is waiting on a base that has not run
        # enough sessions: the slot can serve nothing this cycle, which is the
        # same `unservable` reading an all-refused registration produces and
        # pages through the same failed manifest. It is NOT `ok` — a slot that
        # produced no cross-section did not have nothing to do.
        raise SlotUnservableError(tuple(warming))

    ctx.record_rows(rows_in=len(specs), rows_out=len(produced))
    ctx.record_metric(
        {
            "name": "arms_produced",
            "module": f"crucible.slots.{SLOT}",
            "metric_type": "count",
            "value": float(len(produced)),
            "unit": "arms",
            "n_floor": 1,
            "status": "OK",
            "status_reason": (
                f"slot {SLOT}: {len(produced)} registered arm(s) fitted and predicted a "
                f"cross-section for {trading_day}; {len(loaded.refused)} arm(s) refused "
                "at registration"
            ),
            "source_path": f"predictions/*/{trading_day}.json",
            "last_updated_utc": _utc_now(),
        }
    )
    return {
        "slot": SLOT,
        "trading_day": trading_day,
        "arms": produced,
        "refused": [{"arm": r.arm, "unresolvable": list(r.unresolvable)} for r in loaded.refused],
        # The arms refused as warming THIS cycle, with their ids, so the
        # serving half can tell a champion that produced nothing because its
        # base has a gap from one that was never selected
        # (`alpha-engine-config-I16157`).
        "warming": [
            WarmingArm(
                arm=r.arm,
                arm_id=warming_ids[r.arm],
                unresolvable=list(r.unresolvable),
                reason=r.reason,
            )
            for r in warming
        ],
        "feature_version": str(source.version),
        # The count, not the record: the per-column detail is on the manifest
        # metric, and a payload that restated it would be a second copy free
        # to disagree with the first.
        "training_rows_excluded": excluded_rows,
    }


class ChampionWarmingError(SlotUnservableError):
    """The champion was refused as warming this cycle, so the slot has no feed.

    `alpha-engine-config-I16157`. Raised by :func:`produce` before the feed
    is published, so the failed manifest and its page name the champion's
    own cause -- a base with no predictions for the named sessions, and the
    command that fills them -- rather than the feed's "wrote no prediction
    cross-section", which says only that something upstream did not run.
    """

    def __init__(self, refusal: InputRefusal, *, arm_id: str, trading_day: str) -> None:
        super().__init__((refusal,))
        self.args = (
            f"slot {SLOT!r}: the champion {arm_id!r} was refused as warming for "
            f"{trading_day}, so no feed can be published: {refusal.reason}",
        )


class WarmingArm(TypedDict):
    """One arm `experiment.run --slot m` refused as warming, as its result reports it."""

    arm: str
    arm_id: str
    unresolvable: list[str]
    reason: str


def _refuse_a_warming_champion(
    store: Store, warming: Sequence[WarmingArm], *, trading_day: str
) -> None:
    """Raise :class:`ChampionWarmingError` when the champion is among the ``warming`` arms.

    An absent or unreadable pointer is left to `publish_predictions_feed`,
    which owns that refusal; this reads the pointer only to name the cause.
    """
    from crucible.champion import read_champion  # noqa: PLC0415 - avoids a cycle

    if not warming:
        return
    try:
        pointer = read_champion(store, SLOT)
    except Exception:  # noqa: BLE001 - the feed publish raises this refusal itself
        return
    entry = next((w for w in warming if w["arm_id"] == pointer.arm_id), None)
    if entry is None:
        return
    raise ChampionWarmingError(
        InputRefusal(
            arm=entry["arm"], unresolvable=tuple(entry["unresolvable"]), reason=entry["reason"]
        ),
        arm_id=pointer.arm_id,
        trading_day=trading_day,
    )


def produce(ctx: Any, *, settings: Any, **kwargs: Any) -> dict[str, Any]:
    """One PRODUCTION M cycle: fit every registered arm, then serve.

    The M half of `experiment.run`. Same signature as
    `crucible.slots.research.produce`, because `crucible.track_a` dispatches
    both through one call and `crucible.slots.dispatchable_slots` reads this
    name off the module.

    The second statement is the SERVING half and the second half of the
    trader contract (`crucible/AGENTS.md`: the trader reads
    `champions/{slot}/current.json` PLUS `predictions/{trading_day}.json`). A
    republication of exactly the `arm_predictions.v1` document the champion
    pointer resolves to — never a fourth derivation of the same numbers — so
    the trader's cross-section and the one `crucible explain` walks are the
    same bytes. It returns None and writes nothing while the slot has no
    champion, which is every cycle before the M slot's first promotion;
    refuses outright for a pointer whose producing run was not `ok`; and
    raises when the pointer names an arm that produced nothing this cycle.
    `alpha-engine-config-I10129`.
    """
    from crucible.serving import publish_predictions_feed  # noqa: PLC0415 - avoids a cycle

    result = _produce_arms(ctx, settings=settings, **kwargs)
    _refuse_a_warming_champion(ctx.store, result["warming"], trading_day=result["trading_day"])
    # `None` when the slot has no champion, which is a true statement and
    # deliberately a different one from a key that was written.
    result["champion_feed"] = publish_predictions_feed(
        ctx.store,
        trading_day=result["trading_day"],
        ctx=ctx,
        strategy_dir=getattr(settings, "strategy_dir", None),
    )
    return result


def produce_history(ctx: Any, *, settings: Any, **kwargs: Any) -> dict[str, Any]:
    """Fit the selected M arm for ONE historical session. Serves nothing.

    `experiment.backfill`'s per-session entry point
    (`alpha-engine-config-I11005`). The same :func:`_produce_arms` call
    `experiment.run` makes — one fitting path, and a backfilled session is
    byte-for-byte the artifact the weekly arc would have written — and then
    it stops.

    **It never publishes the predictions feed.** A backfill produces one
    arm's history for past sessions to establish a track record; it feeds
    nothing and serves nothing, so requiring that TODAY's champion also
    produced on each of those past days would make every non-champion arm
    unbackfillable — the closed loop in which only the incumbent can
    accumulate history. The M slot has no champion at all today
    (`champions/m/current.json` is absent, and `publish_predictions_feed`
    answers an absent pointer with `None`), so this path is not what unblocks
    the M backfill TODAY; it is what keeps the M backfill working the day
    after the M slot wins its first champion.

    The result deliberately carries no ``champion_feed`` field: the slot may
    have a champion and this run simply did not serve, which a ``None``
    there would misreport as "the slot has no pointer".
    """
    result = _produce_arms(ctx, settings=settings, **kwargs)
    result["served"] = False
    return result


# ---------------------------------------------------------------------------
# The daily serving job (`serve.daily --slot m`).
# ---------------------------------------------------------------------------

#: The CLI job that publishes the champion's feed on every trading day. One
#: name for every slot that serves daily; the slot is its `--slot` and its
#: manifest discriminator, and :func:`crucible.slots.daily_servers` reads
#: which slots qualify off the modules, exactly as `dispatchable_slots` does.
DAILY_SERVE_JOB = "serve.daily"

#: The metric every `serve.daily --slot m` manifest carries: 1 when the feed
#: for the session was published, 0 when the slot has no champion and owes
#: none. A run that could not publish fails instead, so a 0 never means
#: "tried and could not".
DAILY_FEED_METRIC = "daily_feed_published"

#: One row per stack base `serve.daily --slot m` scores AFTER the feed is
#: published (`alpha-engine-config-I12539`): `OK` when the base's
#: `arm_predictions.v1` for the session was written, `FAIL` with the exception
#: class and message when it was not. Best-effort by design — the feed is the
#: money path and is already written — so this row is the surface a failure
#: is recorded on, never the run's status.
STACK_BASE_METRIC = "stack_base_scored"


class FitReconstructionError(TrainingIntegrityError):
    """The carried-forward fit does not reproduce the cross-section its own
    fitting run published.

    The daily job never persists or reads weights; it re-derives the fit of
    record from the same inputs, at the same `as_of`, through the same
    :func:`design_panel` / :func:`train_arm` calls the fitting run made, and
    then PROVES the result is that fit by scoring the fit's own session and
    comparing against the `arm_predictions.v1` document the fitting run
    wrote. A disagreement means the inputs changed under the fit (a healed
    feature day inside the training window, a new feature-layer vintage) or
    the code did — and in either case the weights that would be served today
    are not the weights that were graded, so nothing is served.
    """


#: Relative tolerance for the reconstruction proof. The re-derivation is the
#: same deterministic computation over the same bytes, so the expected
#: difference is zero; the tolerance exists only so a BLAS reordering of one
#: dot product cannot refuse a feed, and is nine orders of magnitude below
#: any cross-sectional alpha that ranks differently.
_RECONSTRUCTION_RTOL = 1e-9
_RECONSTRUCTION_ATOL = 1e-12


def _reconstruction_worst(
    names: Sequence[str], rederived: dict[str, float], published: dict[str, float]
) -> str:
    """The element that fails the reconstruction proof by the most, described.

    Ranked by EXCESS OVER ITS OWN TOLERANCE, ``|a - b| - (atol + rtol * |b|)``
    — the exact quantity :func:`numpy.allclose` compares against zero — never
    by absolute difference (`alpha-engine-config-I16381`). The tolerance is
    per element, so the name with the largest absolute difference can be
    comfortably inside its own band while a near-zero name, whose band
    collapses to ``atol``, is the one that failed: a name near 0.5 with a
    1.8e-10 difference sits inside its ~5e-10 band and must not be named. A
    non-finite comparison (NaN on either side) ranks first, since
    :func:`numpy.allclose` fails it for any tolerance. Diagnostic only: the
    pass/fail decision stays the ``np.allclose`` call in
    :func:`_carried_forward_fit`.
    """
    a = np.asarray([rederived[n] for n in names], dtype="float64")
    b = np.asarray([published[n] for n in names], dtype="float64")
    tolerance = _RECONSTRUCTION_ATOL + _RECONSTRUCTION_RTOL * np.abs(b)
    with np.errstate(invalid="ignore"):
        excess = np.abs(a - b) - tolerance
    excess = np.where(np.isnan(excess), np.inf, excess)
    i = int(np.argmax(excess))
    got, want, band = float(a[i]), float(b[i]), float(tolerance[i])
    return (
        f"worst over tolerance {names[i]}: {got!r} vs {want!r}, "
        f"|diff| {abs(got - want)!r} > tolerance {band!r} "
        f"(atol {_RECONSTRUCTION_ATOL!r} + rtol {_RECONSTRUCTION_RTOL!r} x |published|)"
    )


def _sessions_after(anchor: str, trading_day: str) -> int:
    """Trading sessions in ``(anchor, trading_day]`` — the age of a fit."""
    from crucible.calendar import is_trading_day  # noqa: PLC0415 - avoids a cycle

    day = dt.date.fromisoformat(anchor) + dt.timedelta(days=1)
    end = dt.date.fromisoformat(trading_day)
    count = 0
    while day <= end:
        if is_trading_day(day):
            count += 1
        day += dt.timedelta(days=1)
    return count


def _fit_of_record(store: Any, recipe: ModelRecipe, *, trading_day: str) -> str:
    """The session ``recipe``'s most recent fit was made as of, before ``trading_day``.

    A FIT session is one the slot's own produce path ran for the arm —
    `experiment.run[m]` on the weekly arc, or `experiment.backfill` — and it
    is recognised by the artifact only that path writes: the arm's
    `cross_section.json` (with its `arm_predictions.v1` beside it). This job
    writes `arm_predictions.v1` and never a cross-section, so a session it
    served can never be mistaken for one the arm was fitted on.

    Refused when there is none, and when the newest is older than the
    recipe's declared `refit_cadence_trading_days`: carrying a fit forward
    for longer than the arm declares it lives is serving an arm on a cadence
    it never declared and was never graded on (`grade_arm` walks forward on
    that same cadence).
    """
    from crucible.slots.cycle import MissingArtifactError  # noqa: PLC0415 - avoids a cycle

    prefix = experiments_prefix(recipe.arm_id)
    fitted: list[str] = []
    for key in store.list_keys(prefix):
        day, _, leaf = key[len(prefix) :].partition("/")
        if (
            leaf == "cross_section.json"
            and day < trading_day
            and store.exists(arm_predictions_key(recipe.arm_id, day))
        ):
            fitted.append(day)
    if not fitted:
        raise MissingArtifactError(
            f"arm {recipe.arm_id!r} has never been fitted before {trading_day}: no session "
            f"under {prefix!r} carries both a cross-section and its arm_predictions.v1 "
            "document. The daily job serves the champion's fit of record and never fits "
            "one itself, so there is nothing to carry forward; the weekly arc's "
            "`experiment.run --slot m` is what fits it."
        )
    anchor = max(fitted)
    age = _sessions_after(anchor, trading_day)
    if age > recipe.refit_cadence_trading_days:
        raise MissingArtifactError(
            f"arm {recipe.arm_id!r}'s newest fit is as of {anchor}, {age} session(s) "
            f"before {trading_day}, past the recipe's refit_cadence_trading_days="
            f"{recipe.refit_cadence_trading_days}. A fit older than the arm's own declared "
            "cadence is not the arm the arena graded; the missing weekly fit is the defect "
            "to repair, not a reason to serve a staler one."
        )
    return anchor


def _carried_forward_fit(
    ctx: Any,
    recipe: ModelRecipe,
    *,
    anchor: str,
    recipes: Sequence[ModelRecipe],
    strategy_dir: Path | str | None,
) -> tuple[Fit, str]:
    """``recipe``'s fit of record as of ``anchor``, PROVEN to be that fit.

    Returns the fit and the feature-layer version it was fitted on. Re-derived,
    because fitted weights are not persisted anywhere — only their
    predictions are — and re-derived through exactly the calls
    :func:`_produce_arms` made on ``anchor``: :func:`design_panel` at the same
    session, lookback and layer version, then :func:`train_arm` at the same
    ``as_of``. The proof is the fit's own session: the re-derived fit must
    reproduce, name for name, the `arm_predictions.v1` cross-section the
    fitting run published for ``anchor``. Otherwise :class:`FitReconstructionError`.
    """
    from crucible.documents import load_document_bytes  # noqa: PLC0415
    from crucible.slots.inputs import read_arm_predictions  # noqa: PLC0415

    # The reader validates the document and records it as this run's input;
    # the layer version is read off the same validated document.
    published = read_arm_predictions(ctx.store, arm_id=recipe.arm_id, trading_day=anchor, ctx=ctx)
    key = arm_predictions_key(recipe.arm_id, anchor)
    version = str(load_document_bytes(key, ctx.store.get_bytes(key))["feature_version"])
    panel = design_panel(
        recipe,
        source=FeatureLayerSource(store=ctx.store, version=version),
        trading_day=anchor,
        recipes=recipes,
        store=ctx.store,
        lookback_trading_days=_produce_lookback(recipe),
        ctx=ctx,
        strategy_dir=strategy_dir,
    )
    fit = train_arm(recipe, panel, as_of=anchor)
    rederived = predict_cross_section(fit, panel, trading_day=anchor)
    if set(rederived) != set(published):
        raise FitReconstructionError(
            f"arm {recipe.arm_id!r}: the fit re-derived as of {anchor} scores "
            f"{len(rederived)} name(s) on {anchor}, the published cross-section has "
            f"{len(published)}; first differences "
            f"{sorted(set(rederived) ^ set(published))[:5]}. The inputs under the fit "
            "changed, so these are not the weights that were graded."
        )
    names = sorted(published)
    if not np.allclose(
        [rederived[n] for n in names],
        [published[n] for n in names],
        rtol=_RECONSTRUCTION_RTOL,
        atol=_RECONSTRUCTION_ATOL,
    ):
        raise FitReconstructionError(
            f"arm {recipe.arm_id!r}: the fit re-derived as of {anchor} does not reproduce "
            f"the cross-section its fitting run published for {anchor} "
            f"({_reconstruction_worst(names, rederived, published)}). The inputs or the "
            "code under the fit changed, so these are not the weights that were graded."
        )
    return fit, version


def _serving_closure(champion: ModelRecipe, recipes: Sequence[ModelRecipe]) -> list[ModelRecipe]:
    """The champion and every base it stacks on, transitively, bases first.

    A stacked champion's design row for a session reads its bases'
    `arm_predictions.v1` for that SAME session, so serving it daily means
    scoring the bases daily too. Order is :func:`_in_dependency_order`'s, so
    one ordering rule governs the weekly fit and the daily score.
    """
    by_id = {r.arm_id: r for r in recipes}
    wanted: dict[str, ModelRecipe] = {}
    pending = [champion]
    while pending:
        recipe = pending.pop()
        if recipe.name not in wanted:
            wanted[recipe.name] = recipe
            pending.extend(by_id[b] for b in _base_arm_ids(recipe, recipes).values())
    ordered = _in_dependency_order([RegisteredModelArm(recipe=r) for r in wanted.values()])
    return [spec.recipe for spec in ordered]


def _stack_bases(recipes: Sequence[ModelRecipe]) -> list[ModelRecipe]:
    """Every base a registered stacked arm reads, transitively, bases first.

    A stacked arm is one declaring a `predictions[...]` input. The stacked
    arms themselves are not included unless another stack reads them: a
    stack's registration needs its BASES' `arm_predictions.v1` on every
    session of its training panel (`alpha-engine-config-I12539`), not its own.
    Order is :func:`_in_dependency_order`'s, the rule :func:`_serving_closure`
    and the weekly fit share, so a base that is itself a stack is scored after
    the bases it reads.
    """
    wanted: dict[str, ModelRecipe] = {}
    for recipe in recipes:
        if not _base_arm_ids(recipe, recipes):
            continue
        for member in _serving_closure(recipe, recipes):
            if member.arm_id != recipe.arm_id:
                wanted[member.name] = member
    ordered = _in_dependency_order([RegisteredModelArm(recipe=r) for r in wanted.values()])
    return [spec.recipe for spec in ordered]


def _score_from_fit_of_record(
    ctx: Any,
    recipe: ModelRecipe,
    *,
    trading_day: str,
    recipes: Sequence[ModelRecipe],
    strategy_dir: Path | str | None,
) -> str:
    """Score ``recipe`` for ``trading_day`` from its fit of record and write
    its `arm_predictions.v1`. Returns the session the fit was made as of.

    The one scoring sequence `serve.daily --slot m` runs, for the champion's
    closure and for the stack bases alike, so the two can never drift apart.
    """
    anchor = _fit_of_record(ctx.store, recipe, trading_day=trading_day)
    fit, version = _carried_forward_fit(
        ctx, recipe, anchor=anchor, recipes=recipes, strategy_dir=strategy_dir
    )
    panel = design_panel(
        recipe,
        source=FeatureLayerSource(store=ctx.store, version=version),
        trading_day=trading_day,
        recipes=recipes,
        store=ctx.store,
        ctx=ctx,
        strategy_dir=strategy_dir,
    )
    _, serving = score_cross_section(fit, panel, trading_day=trading_day)
    ctx.record_metric(serving.as_metric(slot=SLOT, phase="serving"))
    if serving.rows_excluded:
        ctx.record_rejected(serving.detail, serving.rows_excluded)
    produce_arm_predictions(ctx, fit=fit, panel=panel, trading_day=trading_day)
    return anchor


def _serve_stack_bases(
    ctx: Any,
    *,
    trading_day: str,
    recipes: Sequence[ModelRecipe],
    already: set[str],
    strategy_dir: Path | str | None,
) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Best-effort: score every stack base not in ``already`` for the session.

    Returns `(scored {arm_id: fit-of-record session}, present [arm_id],
    failed {arm_id: reason})`. Runs only AFTER the feed is published, and
    never raises an `Exception`: each base's failure is caught, recorded as a
    `FAIL` :data:`STACK_BASE_METRIC` row naming the arm and the exception, and
    the next base is tried. See :func:`serve_daily` for why.
    """
    scored: dict[str, str] = {}
    present: list[str] = []
    failed: dict[str, str] = {}
    try:
        bases = _stack_bases(recipes)
    except Exception as exc:  # noqa: BLE001 - recorded as the FAIL row below
        # Swallowed: an unresolvable stack graph. The feed is already
        # published; the failure is recorded on this run's manifest as a
        # FAIL `stack_base_scored` row, and the weekly registration's own
        # refusal of the stack still names it.
        reason = f"{type(exc).__name__}: {exc}"
        failed["<stack graph>"] = reason
        ctx.record_metric(
            _stack_base_metric(
                0.0,
                "FAIL",
                f"slot {SLOT}: the stack bases for {trading_day} could not be resolved "
                f"({reason}); the feed was published regardless",
                "arm_predictions/",
            )
        )
        return scored, present, failed
    for recipe in bases:
        if recipe.arm_id in already:
            continue
        key = arm_predictions_key(recipe.arm_id, trading_day)
        try:
            if ctx.store.exists(key):
                # Produced already (the arc, a backfill, an earlier run of
                # this job): never overwritten with a carried-forward score.
                present.append(recipe.arm_id)
                continue
            anchor = _score_from_fit_of_record(
                ctx,
                recipe,
                trading_day=trading_day,
                recipes=recipes,
                strategy_dir=strategy_dir,
            )
        except Exception as exc:  # noqa: BLE001 - recorded as the FAIL row below
            # Swallowed per arm: a base with no fit of record, a stale fit, a
            # fit that does not reproduce, absent features. The feed is the
            # money path and is already written, so this is never the run's
            # failure; it is recorded as a FAIL `stack_base_scored` row on
            # this manifest naming the arm and the exception, and the gap it
            # leaves is what `experiment.run[m]`'s registration refusal and
            # the gate's `every_registered_arm_produces` silence reading see.
            reason = f"{type(exc).__name__}: {exc}"
            failed[recipe.arm_id] = reason
            ctx.record_metric(
                _stack_base_metric(
                    0.0,
                    "FAIL",
                    f"slot {SLOT}: stack base {recipe.arm_id} was NOT scored for "
                    f"{trading_day}: {reason}",
                    key,
                )
            )
            continue
        scored[recipe.arm_id] = anchor
        ctx.record_metric(
            _stack_base_metric(
                1.0,
                "OK",
                f"slot {SLOT}: stack base {recipe.arm_id} scored for {trading_day} from its "
                f"fit of record as of {anchor}",
                key,
            )
        )
    return scored, present, failed


def _stack_base_metric(value: float, status: str, reason: str, source: str) -> dict[str, Any]:
    return {
        "name": STACK_BASE_METRIC,
        "module": f"crucible.slots.{SLOT}",
        "metric_type": "count",
        "value": value,
        "unit": "cross_sections",
        "n_floor": 0,
        "status": status,
        "status_reason": reason,
        "source_path": source,
        "last_updated_utc": _utc_now(),
    }


def serve_daily(ctx: Any, *, settings: Any, **kwargs: Any) -> dict[str, Any]:
    """Publish `predictions/{trading_day}.json` for the CURRENT champion. Never fits.

    `alpha-engine-config-I12047` (Brian's ruling: a daily M job). The trader's
    session binds to the last closed trading day and requires that day's feed,
    and refuses an older one by design — while `experiment.run[m]`, the only
    other producer of the feed, runs on the weekly arc. So every session but
    the one after the arc held the book.

    Per session: read `champions/m/current.json`; for the champion and every
    base it stacks on, score the session's cross-section from that arm's fit
    of record (:func:`_fit_of_record`, proven by :func:`_carried_forward_fit`)
    and write it through :func:`produce_arm_predictions` — the same writer the
    weekly fit uses, so the document, its `predicted_alpha_std` and its
    coverage metrics are the same shape; then publish the feed through
    :func:`crucible.serving.publish_predictions_feed`, the one serving path,
    so the feed is a republication of that document and the trader's contract
    check (`champion` equals the pointer's `arm_id`, `trading_day` equals the
    key's) holds by construction.

    **Then the stack bases, best-effort** (`alpha-engine-config-I12539`).
    After the feed is published, every base a REGISTERED stacked arm reads
    (transitively, :func:`_stack_bases`) that the champion's closure did not
    already cover is scored the same way, when its `arm_predictions.v1` for
    the session does not exist yet. A stacked arm's training panel needs its
    bases' cross-sections on EVERY session, and `experiment.run[m]` refuses
    the stack at registration on a single gap; the weekly arc alone writes
    one base session per week. Scoring only the champion's closure therefore
    left every non-champion stack refused every week, forever — measured
    2026-10-21: two stacks silent since 2026-09-25 and 2026-08-12, and the M
    arena without a champion since 2026-10-09. Each base is one `OK` or
    `FAIL` :data:`STACK_BASE_METRIC` row; a failure is caught per arm and can
    neither fail the run nor touch the feed, which is already written.

    **What it never does.** It does not refit, so the weights served Monday to
    Friday are the weights the arc fitted — exactly the walk-forward
    `grade_arm` grades, which carries a fit forward between refits on the
    recipe's cadence. It writes no `shadow.json` or `cross_section.json` for
    any arm it scores — the champion, its bases, or a stack base — so it adds
    nothing to any arm's graded series and no session it serves becomes a
    fit of record. It does not overwrite an arm's `arm_predictions.v1`: a
    session the fitting path already produced (the arc day, a backfilled day,
    a re-run) is served from that document as it stands. It scores no arm
    that is neither in the champion's closure nor a stack base: an unstacked
    challenger's `arm_predictions.v1` stays the weekly arc's.

    **No champion is not a failure** — the same reading
    :func:`crucible.serving.publish_predictions_feed` gives: nothing has been
    promoted, no feed is owed, and the result says so. An unusable pointer,
    a champion with no fit of record, a fit that cannot be reproduced and a
    session whose feature layer is absent all RAISE, so the manifest fails and
    pages; a feed for the wrong arm or the wrong day is never written.
    """
    from crucible.calendar import assert_trading_day  # noqa: PLC0415 - avoids a cycle
    from crucible.champion import read_champion  # noqa: PLC0415 - avoids a cycle
    from crucible.serving import publish_predictions_feed  # noqa: PLC0415 - avoids a cycle
    from crucible.slots.cycle import MissingArtifactError  # noqa: PLC0415 - avoids a cycle

    trading_day = ctx.trading_day.isoformat()
    assert_trading_day(
        ctx.trading_day, context=f"{DAILY_SERVE_JOB} --slot {SLOT} --date {trading_day}"
    )
    try:
        pointer = read_champion(ctx.store, SLOT)
    except KeyError:
        # Not swallowed: the absence is this run's recorded outcome — the
        # metric below at 0 with its reason, and `champion: None` in the
        # result — exactly as `publish_predictions_feed` reports it for the
        # weekly path. A pointer that EXISTS and is unusable raises
        # `ChampionUnusableError` out of `read_champion` untouched.
        ctx.record_rows(rows_in=0, rows_out=0)
        ctx.record_metric(
            _daily_feed_metric(
                0.0,
                trading_day,
                f"slot {SLOT} has no champion pointer; nothing has been promoted, so no "
                f"feed is owed for {trading_day}",
            )
        )
        return {"slot": SLOT, "trading_day": trading_day, "champion": None, "champion_feed": None}

    loaded = _load_slot(ctx, settings=settings)
    recipes = list(loaded.registered)
    champion = next((r for r in recipes if r.arm_id == pointer.arm_id), None)
    if champion is None:
        raise MissingArtifactError(
            f"the champion pointer for slot {SLOT!r} names {pointer.arm_id!r}, which no "
            f"recipe in the release in force declares (registered: "
            f"{sorted(r.arm_id for r in recipes)}). Its fit cannot be re-derived without "
            "its recipe, and a feed for any other arm would fail the trader's contract."
        )
    # `alpha-engine-config-I12121`: refused BEFORE any scoring, so a champion
    # fitted to an unsigned target fails this run with nothing written — no
    # carried-forward cross-section and no feed. `publish_predictions_feed`
    # makes the same refusal at the write; this one names the job.
    require_signed_target(
        champion,
        action=f"serve {DAILY_SERVE_JOB} --slot {SLOT} for {trading_day} from this champion",
    )

    strategy_dir = getattr(settings, "strategy_dir", None)
    scored: dict[str, str] = {}
    reused: list[str] = []
    for recipe in _serving_closure(champion, recipes):
        if ctx.store.exists(arm_predictions_key(recipe.arm_id, trading_day)):
            # The fitting path (or an earlier run of this job) already wrote
            # this arm's cross-section for the session; it is served as it
            # stands and never overwritten with a carried-forward score.
            reused.append(recipe.arm_id)
            continue
        scored[recipe.arm_id] = _score_from_fit_of_record(
            ctx, recipe, trading_day=trading_day, recipes=recipes, strategy_dir=strategy_dir
        )

    feed = publish_predictions_feed(
        ctx.store, trading_day=trading_day, ctx=ctx, strategy_dir=strategy_dir
    )
    ctx.record_rows(rows_in=len(scored) + len(reused), rows_out=1)
    ctx.record_metric(
        _daily_feed_metric(
            1.0,
            trading_day,
            f"slot {SLOT}: published the feed for {trading_day} from champion "
            f"{pointer.arm_id}; scored {len(scored)} arm(s) from their fit of record, "
            f"served {len(reused)} already-produced cross-section(s) as they stand",
        )
    )
    # `alpha-engine-config-I12539`: AFTER the feed, and best-effort — see the
    # docstring. Nothing below can change or fail what was published above.
    bases_scored, bases_present, bases_failed = _serve_stack_bases(
        ctx,
        trading_day=trading_day,
        recipes=recipes,
        already=set(scored) | set(reused),
        strategy_dir=strategy_dir,
    )
    return {
        "slot": SLOT,
        "trading_day": trading_day,
        "champion": pointer.arm_id,
        "champion_feed": feed,
        # `{arm_id: the session its fit of record was made as of}`.
        "scored_from_fit_of": scored,
        "reused": reused,
        # Stack bases outside the champion's closure (`-I12539`): scored
        # `{arm_id: fit session}`, already present, and `{arm_id: reason}`.
        "stack_bases_scored": bases_scored,
        "stack_bases_present": bases_present,
        "stack_bases_failed": bases_failed,
    }


def _daily_feed_metric(value: float, trading_day: str, reason: str) -> dict[str, Any]:
    return {
        "name": DAILY_FEED_METRIC,
        "module": f"crucible.slots.{SLOT}",
        "metric_type": "count",
        "value": value,
        "unit": "feeds",
        "n_floor": 0,
        "status": "OK",
        "status_reason": reason,
        "source_path": f"predictions/{trading_day}.json",
        "last_updated_utc": _utc_now(),
    }


#: IRLS iterations the up-probability calibration is allowed. A logistic fit
#: on two parameters converges in a handful; not converging inside this many
#: is a degenerate block (perfect separation, a constant predictor), and the
#: calibration REFUSES rather than returning the last iterate. A half-fitted
#: map would put a number on `stdev_p_up` that no measurement stands behind.
_CALIBRATION_MAX_ITERATIONS = 50

#: Convergence tolerance on the coefficient step, in units of the internally
#: standardised predictor.
_CALIBRATION_TOLERANCE = 1e-8


@dataclass(frozen=True)
class UpProbabilityCalibration:
    """An arm's fitted map from predicted excess alpha to P(beats the population).

    `alpha-engine-config-I10680`. Platt scaling — a two-parameter logistic
    of the realized direction on the predicted excess — fitted on the arm's
    OWN settled walk-forward block (:class:`SettledCrossSections`), which is
    the only history that is out-of-sample by construction.

    **Fitted on HISTORY, applied to TODAY, and that is what keeps §5.3's
    scale-dependence intact.** The map is a fixed affine function of the
    predicted alpha, so a cross-section whose spread collapses to half
    produces an up-probability spread that collapses with it — which is the
    property `stdev_p_up` is in :data:`DISPERSION_METRICS` for. Fitting the
    map on today's cross-section instead (or standardising the predictor at
    serving time) would divide the collapse away exactly as the standardized
    ratio did on 2026-08-28, and is the one thing this class must never do.
    The internal standardisation below is of the TRAINING block only and is
    folded back out of the returned coefficients, so the map it yields is in
    the arm's own predicted-alpha units.
    """

    slope: float
    intercept: float
    n_pairs: int
    n_dates: int
    base_rate: float

    def p_up(self, predicted_excess: np.ndarray) -> np.ndarray:
        """P(this name beats the cross-section) for each predicted excess."""
        return 1.0 / (1.0 + np.exp(-(self.slope * np.asarray(predicted_excess) + self.intercept)))


def calibrate_up_probability(settled: SettledCrossSections) -> UpProbabilityCalibration | None:
    """Fit :class:`UpProbabilityCalibration` on ``settled``, or ``None``.

    ``None`` — never a default map — when the block cannot support a fit:
    no rows, one realized direction only (nothing to discriminate), a
    constant predictor, a non-finite value, or IRLS not converging inside
    :data:`_CALIBRATION_MAX_ITERATIONS`. The caller records the absence, the
    veto reads `insufficient`, and the arm does not serve. An identity or
    a 0.5-everywhere fallback would be a stand-in for a statistic nobody
    measured (`champion-challenger-policy.md` §5.1).
    """
    x = np.asarray(settled.predicted, dtype="float64").reshape(-1)
    outcomes = np.asarray(settled.realized, dtype="float64").reshape(-1)
    if x.size == 0:
        return None
    finite = np.isfinite(x) & np.isfinite(outcomes)
    x, outcomes = x[finite], outcomes[finite]
    if x.size == 0:
        return None
    y = (outcomes > 0.0).astype("float64")
    if float(y.sum()) in (0.0, float(y.size)):
        # One class only: a logistic fit would run to infinity, and a map
        # that says "every name goes up" is not a calibration.
        return None
    scale = float(x.std())
    if scale < DEGENERATE_STD:
        return None
    z = x / scale

    beta = np.zeros(2, dtype="float64")
    design = np.column_stack((np.ones_like(z), z))
    converged = False
    for _ in range(_CALIBRATION_MAX_ITERATIONS):
        probability = 1.0 / (1.0 + np.exp(-(design @ beta)))
        weights = probability * (1.0 - probability)
        hessian = design.T @ (design * weights[:, None])
        # A ridge on the order of the float epsilon, not a regulariser: it
        # keeps a near-singular Hessian solvable without moving the fit.
        hessian[np.diag_indices(2)] += 1e-10
        gradient = design.T @ (y - probability)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        beta = beta + step
        if float(np.max(np.abs(step))) < _CALIBRATION_TOLERANCE:
            converged = True
            break
    if not converged or not np.isfinite(beta).all():
        return None
    return UpProbabilityCalibration(
        slope=float(beta[1] / scale),
        intercept=float(beta[0]),
        n_pairs=int(x.size),
        n_dates=settled.n_dates,
        base_rate=float(y.mean()),
    )


def realized_hit_rate(settled: SettledCrossSections) -> float | None:
    """Sign agreement between predicted and realized excess, or ``None``.

    The proportion of (settled date, name) pairs whose predicted excess and
    realized excess share a sign. Both sides are already cross-sectionally
    demeaned (:class:`SettledCrossSections`), so this is "how often was the
    model right about beating the population" — against which
    :data:`FLOOR_VETO_METRICS`' 0.50 is a coin flip rather than a bar that a
    rising market clears on its own.

    Pairs where either side is exactly zero or non-finite are excluded: a
    name the model expressed no view on is not a directional call, and
    scoring it either way would move the statistic without any prediction
    behind it. ``None`` when nothing is left, which the caller records as
    uncomputable rather than as a rate.
    """
    predicted = np.asarray(settled.predicted, dtype="float64").reshape(-1)
    realized = np.asarray(settled.realized, dtype="float64").reshape(-1)
    usable = np.isfinite(predicted) & np.isfinite(realized) & (predicted != 0.0) & (realized != 0.0)
    if not usable.any():
        return None
    agree = np.sign(predicted[usable]) == np.sign(realized[usable])
    return float(agree.sum()) / float(usable.sum())


def _serving_metrics(predicted: dict[str, float]) -> dict[str, Any]:
    """The §5.3 veto input one predicted cross-section supplies on its own.

    `alpha_stdev`, and only it: the other three are statistics of the arm's
    settled HISTORY as well as of today's cross-section, and they are
    produced by :func:`serving_metrics`, which takes both.

    Raw, never standardized (policy §5.3): dividing by the spread is the
    transformation that made 2026-08-28's collapse read as healthy.
    """
    values = np.array(sorted(predicted.values()), dtype="float64")
    return {"alpha_stdev": float(values.std())}


def serving_metrics(
    predicted: dict[str, float],
    *,
    settled: SettledCrossSections,
    window: int = SETTLED_WINDOW_DECISION_DATES,
    top_n: int = M_SELECTION_TOP_N,
) -> tuple[dict[str, Any], str]:
    """Every §5.3 veto input this arm can supply, and why any is missing.

    `alpha-engine-config-I10680` — the producers the veto waited on.

    * ``alpha_stdev`` — today's predicted cross-section's spread, raw.
    * ``model_hit_rate_30d`` — :func:`realized_hit_rate` over the trailing
      :data:`SETTLED_WINDOW_DECISION_DATES` settled decision dates.
    * ``stdev_p_up`` — the spread of the calibrated up-probability across
      today's cross-section, through the arm's own
      :class:`UpProbabilityCalibration`.
    * ``n_high_confidence`` — how many of the ``top_n`` names the slot would
      actually serve carry a calibrated probability above
      :data:`HIGH_CONFIDENCE_P_UP` of beating the population.

    Returns the metrics and a REASON, empty when all four are present. The
    reason is non-empty exactly when the settled window is too short (or a
    fit on it is not supportable), which is the only legitimate route to
    `insufficient` once the producers exist — and it is stated rather than
    left for a reader to infer from an absent key.

    Nothing is defaulted. A metric that cannot be computed is ABSENT, which
    :func:`evaluate_behavioural_veto` reads as `insufficient` and never as a
    pass (`champion-challenger-policy.md` §5.1).
    """
    metrics = _serving_metrics(predicted)
    if settled.n_dates < window:
        return metrics, (
            f"{settled.n_dates} settled out-of-sample decision date(s), and the realized "
            f"veto inputs need {window}: `model_hit_rate_30d` names its own window, and a "
            "hit rate computed over fewer dates reported under that name is a different "
            "statistic wearing it. The up-probability calibration is fitted on the same "
            "block. This is the window being short, not a producer being absent"
        )

    block = settled.tail(window)
    hit_rate = realized_hit_rate(block)
    if hit_rate is not None:
        metrics["model_hit_rate_30d"] = hit_rate

    calibration = calibrate_up_probability(block)
    if calibration is None:
        return metrics, (
            f"the up-probability calibration could not be fitted on {block.n_dates} settled "
            f"date(s) ({block.predicted.size} name-date pair(s)): the block carries one "
            "realized direction only, a constant predictor, or a fit that did not "
            "converge. `stdev_p_up` and `n_high_confidence` are read through that map and "
            "are absent rather than assumed"
        )

    metrics["p_up_calibration_slope"] = calibration.slope
    metrics["p_up_calibration_intercept"] = calibration.intercept
    metrics["p_up_calibration_base_rate"] = calibration.base_rate
    metrics["p_up_calibration_n"] = calibration.n_pairs

    names = sorted(predicted)
    values = np.array([predicted[n] for n in names], dtype="float64")
    # Demeaned to match the block the map was fitted on, which is the
    # cross-sectional excess. A shift, not a division — the collapse the
    # dispersion rule looks for survives it.
    probabilities = calibration.p_up(values - values.mean())
    metrics["stdev_p_up"] = float(probabilities.std())

    served = np.argsort(-values, kind="stable")[: min(top_n, values.size)]
    metrics["n_high_confidence"] = int((probabilities[served] > HIGH_CONFIDENCE_P_UP).sum())
    if hit_rate is None:
        return metrics, (
            f"no (date, name) pair over {block.n_dates} settled date(s) carried a non-zero "
            "predicted AND realized excess, so there is no directional call to score. "
            "`model_hit_rate_30d` is absent rather than 0.5"
        )
    return metrics, ""


def _grade_lookback(recipe: ModelRecipe) -> int:
    """Sessions of panel :func:`grade` reads, so the settled window can fill.

    `alpha-engine-config-I10680`. The produce path needs exactly one fit, so
    it reads ``min_trading_days + label_horizon`` sessions. The grade path
    additionally measures the §5.3 veto's realized inputs over
    :data:`SETTLED_WINDOW_DECISION_DATES` settled out-of-sample decision
    dates, and each of those costs a session twice over: once to be scorable
    at all, once for its label to settle. With the old lookback the
    walk-forward had room for a handful of scorable dates and none of them
    settled, so the realized inputs could not have existed however long the
    slot ran — a producer bounded by the window it was given rather than by
    the data.

    Reading MORE panel does not weaken the purge: every scored day is still
    predicted by a fit trained only on days whose labels had settled by that
    day (:func:`grade_arm`), and the window still opens no earlier than the
    arm's ``registered_at``. It reads more parquet, which is the whole cost.
    """
    return (
        recipe.training_window.min_trading_days
        + 2 * recipe.label_horizon_trading_days
        + SETTLED_WINDOW_DECISION_DATES
    )


def _grade_panel(
    recipe: ModelRecipe,
    *,
    source: Any,
    as_of: str,
    loaded: SlotRecipes,
    ctx: Any,
    strategy_dir: Path | str | None = None,
) -> FeaturePanel:
    """The panel :func:`grade` walks, at :func:`_grade_lookback` where it can be.

    Two attempts, and the second is not a degradation to hide
    (`alpha-engine-config-I10680`). A STACKED arm reads `predictions[base]` on
    every row of its panel, so it can only be measured over a window its base
    has actually published — and the extended window reaches further back than
    any base has run. Falling back to the produce-sized window keeps the
    stacked arm's CPCV reading and its veto exactly as they were: its settled
    window is then short, the veto reads `insufficient`, and
    :func:`_record_serving_veto_window` says so with the arm named. The
    alternative was the extended read raising and the arm being refused
    outright, which would have taken away a reading it already had.
    """

    def read(lookback: int) -> FeaturePanel:
        return design_panel(
            recipe,
            source=source,
            trading_day=as_of,
            recipes=list(loaded.registered),
            store=ctx.store,
            lookback_trading_days=lookback,
            ctx=ctx,
            strategy_dir=strategy_dir,
        )

    try:
        return read(_grade_lookback(recipe))
    except BasePredictionsUnavailableError:
        # Not swallowed: the produce-sized read below either succeeds — and
        # the arm grades exactly as it did before this change — or raises the
        # same exception straight into `grade`'s refusal row.
        return read(_produce_lookback(recipe))


def _produce_lookback(recipe: ModelRecipe) -> int:
    """Sessions of panel one fit needs: the declared window plus the purge."""
    return recipe.training_window.min_trading_days + recipe.label_horizon_trading_days


def grade(ctx: Any, *, settings: Any, **kwargs: Any) -> dict[str, Any]:
    """Score every settled M shadow and run the slot's arena cycle.

    `crucible.slots.cycle.run_grade`, unchanged, with two M-specific facts
    supplied to it as evaluated RESULTS rather than as computations the
    engine performs (policy §5.3):

    * the per-arm **CPCV out-of-sample rank IC** from :func:`grade_arm`,
      recorded as a metric on this run's manifest. It is the battery §3
      requires, and it is a reading, not a second verdict path — the series
      the pointer is decided on is still the one the arena pairs;
    * a **behavioural-veto serving precondition** per arm, from
      :func:`evaluate_behavioural_veto` over the arm's own predicted
      cross-section against the incumbent's. All four of the metrics the veto
      reads are produced here (:func:`serving_metrics`,
      `alpha-engine-config-I10680`), so the reading is `pass` or `veto` on any
      arm carrying :data:`SETTLED_WINDOW_DECISION_DATES` settled
      out-of-sample decision dates, and `insufficient` only while that window
      is short. The veto is evaluated in a second pass over the graded arms,
      because the incumbent's inputs must come off the same producer and the
      same window as every candidate's — see :func:`_baseline_serving_metrics`;
    * an **uncertainty-calibration serving precondition** per arm
      (`alpha-engine-config-I11791`), from :class:`UncertaintyCalibration`
      over the same settled block: the served std's standardised
      out-of-sample error must fall in :data:`Z_VAR_BAND`. Recorded on the
      grade as ``uncertainty_calibration`` and on the manifest as
      :data:`UNCERTAINTY_CALIBRATION_METRIC`.

    The refusal rows are recorded here too, on this manifest, for the same
    reason they are recorded on the produce manifest: a slot that became
    unservable between the two jobs must page from whichever one ran.
    """
    from crucible.slots.cycle import run_grade  # noqa: PLC0415 - avoids a cycle

    loaded, specs = _registered_arms(ctx, settings=settings)
    as_of = ctx.trading_day.isoformat()
    source = FeatureLayerSource(store=ctx.store, version=kwargs.get("feature_version"))
    champion = _champion_arm(ctx.store)

    preconditions: dict[str, list[ServingPrecondition]] = {}
    grades: dict[str, dict[str, Any]] = {}
    candidates: dict[str, dict[str, Any]] = {}
    windows: dict[str, str] = {}
    calibrations: dict[str, UncertaintyCalibration] = {}
    absent = _not_yet_registered(ctx, specs, as_of=as_of)
    for spec in _in_dependency_order(specs):
        recipe = spec.recipe
        if spec.arm_id in absent:
            # `alpha-engine-config-I11037`. An arm filed or created after the
            # graded day did not exist on it, so it has no CPCV reading and no
            # serving precondition to evaluate FOR that day — computing either
            # would be grading an arm over a period it was absent from. It is
            # not dropped silently: `run_grade` below registers the same set,
            # the library excludes it from the cycle and names it in
            # `ArenaCycle.not_yet_registered_arms`, and
            # `crucible.slots.cycle.NOT_YET_REGISTERED_METRIC` puts that name,
            # its reason and both dates on this run's manifest.
            continue
        try:
            panel = _grade_panel(
                recipe,
                source=source,
                as_of=as_of,
                loaded=loaded,
                ctx=ctx,
                strategy_dir=getattr(settings, "strategy_dir", None),
            )
        except PER_ARM_REFUSALS as exc:
            # The produce-side warm-up, seen again here — and, since
            # `alpha-engine-config-I11021`, every other TYPED per-arm input
            # refusal beside it, from the one named set the produce loop
            # absorbs. Same failure mode,
            # same reason it is per-arm rather than slot-wide (see `produce`),
            # and the same recording surface: an `unservable` row on this
            # run's manifest naming the arm and its unresolvable input. An
            # arm with no panel has no CPCV reading and no serving
            # precondition to evaluate; `run_grade` below still supplies its
            # score series, which is empty, so it cannot null another arm's
            # figure. What is NOT absorbed is anything about the feature layer
            # or the fit — those still fail the whole slot.
            ctx.record_metric(
                SlotRecipes(
                    registered=(), refused=(_per_arm_refusal(recipe, exc),)
                ).refusal_metrics(slot=SLOT)[0]
            )
            continue
        model_grade = grade_arm(recipe, panel, as_of=as_of)
        measurable = bool(model_grade.cpcv.ics)
        row: dict[str, Any] = {
            "name": CPCV_OOS_IC_METRIC,
            "module": f"crucible.slots.{SLOT}",
            "metric_type": "gauge",
            "n_floor": 1,
            "status": "OK" if measurable else "unmeasurable",
            "status_reason": (
                f"arm {recipe.name!r}: combinatorial purged CV over "
                f"{len(model_grade.cpcv.folds)} fold(s) at a "
                f"{recipe.label_horizon_trading_days}-session label horizon; the "
                f"walk-forward series carries {model_grade.oos_n} out-of-sample "
                f"date(s). {model_grade.cpcv.reason} {model_grade.reason}"
            ).strip(),
            "source_path": arena_cycle_key(SLOT, as_of),
            "last_updated_utc": _utc_now(),
            "horizon_trading_days": recipe.label_horizon_trading_days,
        }
        if measurable:
            row["value"] = float(model_grade.cpcv.mean_ic)
            row["unit"] = "rank_ic"
        # An unmeasurable battery carries NO value and NO unit. Not a zero and
        # not a carried-forward figure: `unmeasurable` is a first-class status
        # (plan §7) and a number beside it would be read as a measurement
        # nobody made. `CPCVResult.mean_ic` refuses to be read at all in that
        # state, which is what surfaced this.
        ctx.record_metric(row)
        calibration = model_grade.calibration
        ctx.record_metric(_calibration_metric(recipe, calibration, as_of=as_of))
        calibrations[spec.arm_id] = calibration
        candidates[spec.arm_id], windows[spec.arm_id] = serving_metrics(
            predict_cross_section(model_grade.fit, panel, trading_day=as_of),
            settled=model_grade.settled,
        )
        grades[spec.arm_id] = {
            "cpcv_mean_ic": model_grade.cpcv.mean_ic if measurable else None,
            "oos_n": model_grade.oos_n,
            "status": model_grade.status,
            # The window the veto's realized inputs were read over, on the
            # artifact. A gate whose window a reader has to re-derive from the
            # code that produced it is a gate nobody can check.
            "settled_n": model_grade.settled.n_dates,
            "settled_first": model_grade.settled.dates[0] if model_grade.settled.dates else None,
            "settled_last": model_grade.settled.dates[-1] if model_grade.settled.dates else None,
            # `alpha-engine-config-I11791`: the served std held against the
            # same settled block — z_var, ±1σ coverage, IR_xs vs OOS IC.
            "uncertainty_calibration": calibration.to_dict(),
        }

    # The veto runs in a SECOND pass, because the incumbent's own veto inputs
    # are produced by the same code over the same window as every candidate's
    # (`alpha-engine-config-I10680`). Policy §4: hold everything constant
    # except the thing under test — a ratio whose numerator came from this
    # cycle's walk-forward and whose denominator came from a stored artifact
    # would be comparing two constructions, not two models.
    incumbent, has_incumbent = _baseline_serving_metrics(
        ctx.store, champion=champion, candidates=candidates, as_of=as_of
    )
    for arm_id, candidate in candidates.items():
        veto = evaluate_behavioural_veto(candidate, incumbent, has_incumbent=has_incumbent)
        # Two serving preconditions, both evaluated here and handed to the
        # engine as results (policy §5.3). The calibration one is
        # `alpha-engine-config-I11791`: an arm whose std does not describe its
        # out-of-sample error is INELIGIBLE, because serving it would switch
        # the executor's conviction gate off (or clamp it on) on promotion.
        preconditions[arm_id] = [veto.as_precondition(), calibrations[arm_id].as_precondition()]
        grades[arm_id]["veto"] = veto.status
        grades[arm_id]["veto_metrics"] = veto.metrics
        if windows[arm_id]:
            grades[arm_id]["veto_window_reason"] = windows[arm_id]

    # The THIRD serving precondition, and the only one about TODAY rather
    # than about the arm's history (2026-10-05). On 2026-10-02 `promote`
    # seated `m:v3meta_stack:1bb8d3646649`, which that same day's
    # `experiment.run[m]` had refused (its base heads lacked predictions for
    # four sessions of its window), so it wrote no `arm_predictions` for the
    # day: the feed `experiment.run` had already published named the old
    # champion, the pointer named the new one, and the trader refused the
    # disagreement. Its history was fine — the arena had paired windows
    # through 09-02 — and every other precondition passed, because an arm
    # whose grade panel or produce run was refused got NO precondition at all,
    # which the engine reads as eligible. Barring it HERE puts the refusal
    # into the decision: the engine picks among arms that can serve, the
    # incumbent holds if none of them beats it, and the barred arm is named
    # with its reason in `decision.ineligible` and on this manifest.
    challengers = _servable_candidates(ctx, specs, champion=champion, as_of=as_of)
    servable = evaluate_servable_as_of(ctx.store, challengers, as_of=as_of)
    for arm_id, check in servable.items():
        preconditions.setdefault(arm_id, []).append(check)
        if arm_id in grades:
            grades[arm_id]["servable_as_of"] = check.passed

    # The FOURTH serving precondition, and the only one about what the arm
    # IS rather than how it scored or what it wrote (2026-10-14). Replaying
    # the 2026-10-09 weekly arc, the engine chose
    # `m:v3meta_volatility_head:97645d421bea` — a magnitude head fitted to
    # `abs_forward_return` — as the evidence winner, and only `promote`'s
    # write-side witness (`_refuse_unsigned_champion`) refused it, failing
    # the stage and every stage after it. The arm is still graded and scored
    # above (an unsigned head is a legitimate research arm); it is barred
    # from the POINTER here, so the engine chooses among signed arms and
    # names this one in `decision.ineligible`. Same candidate set as
    # `servable_as_of`, for the same reasons.
    signed = evaluate_signed_target(
        challengers,
        recipes=loaded.registered,
        store=ctx.store,
        strategy_dir=getattr(settings, "strategy_dir", None),
    )
    for arm_id, check in signed.items():
        preconditions.setdefault(arm_id, []).append(check)
        if arm_id in grades:
            grades[arm_id][SIGNED_TARGET_PRECONDITION] = check.passed

    _record_dead_slot_finding(ctx, grades, as_of=as_of)
    _record_serving_veto_window(ctx, grades, windows, as_of=as_of)
    _record_unservable_as_of(ctx, servable, as_of=as_of)
    _record_unsigned_target(ctx, signed, as_of=as_of)

    result = run_grade(
        ctx,
        slot=SLOT,
        settings=settings,
        specs=specs,
        preconditions=preconditions,
        **{k: v for k, v in kwargs.items() if k != "feature_version"},
    )
    result["model_grades"] = grades
    result["unservable_as_of"] = {
        arm_id: check.reason for arm_id, check in sorted(servable.items()) if not check.passed
    }
    result["unsigned_target"] = {
        arm_id: check.reason for arm_id, check in sorted(signed.items()) if not check.passed
    }
    result["refused"] = [
        {"arm": r.arm, "unresolvable": list(r.unresolvable)} for r in loaded.refused
    ]
    return result


def evaluate_signed_target(
    arm_ids: Sequence[str],
    *,
    recipes: Sequence[ModelRecipe] = (),
    store: Any = None,
    strategy_dir: Path | str | None = None,
) -> dict[str, ServingPrecondition]:
    """One :data:`SIGNED_TARGET_PRECONDITION` per arm: is its output signed?

    The rule is :func:`require_signed_target`'s and the resolution is
    :func:`resolve_arm_recipe`'s — the same two functions
    `crucible.promote._refuse_unsigned_champion` runs on the pointer write —
    so "the decision may seat this arm" and "the write may seat it" are one
    answer. ``recipes`` (the cycle's loaded recipes) are matched on the full
    arm id first; an arm none of them declares is resolved from the strategy
    tree (``strategy_dir``, else ``store``), and one the tree does not
    declare either FAILS, because its target cannot be read.

    **A declared swallow** (`crucible/AGENTS.md`, fail-loud). (a) Swallowed:
    :class:`UnsignedChampionTargetError`. (b) The deliverable survives
    because an unsigned arm is not a broken grade: it is still scored and
    ladder-aged, only the POINTER is closed to it. (c) Recording surface: a
    FAILED precondition carrying the refusal's own message, filed by the
    engine under `decision.ineligible` in the `arena_cycle` artifact, and the
    :data:`UNSIGNED_TARGET_METRIC` row on the grade manifest.
    """
    known = {recipe.arm_id: recipe for recipe in recipes}
    checks: dict[str, ServingPrecondition] = {}
    for arm_id in sorted(arm_ids):
        action = f"let the decision seat {arm_id!r} as slot {SLOT} champion"
        try:
            recipe = known.get(arm_id) or resolve_arm_recipe(
                arm_id, store=store, strategy_dir=strategy_dir
            )
            require_signed_target(recipe, action=action)
        except UnsignedChampionTargetError as exc:
            checks[arm_id] = ServingPrecondition(
                name=SIGNED_TARGET_PRECONDITION, passed=False, reason=str(exc)
            )
        else:
            checks[arm_id] = ServingPrecondition(
                name=SIGNED_TARGET_PRECONDITION,
                passed=True,
                reason=(
                    f"arm {arm_id} is fitted to {effective_target(recipe)!r}, a signed "
                    "forward return"
                ),
            )
    return checks


def _record_unsigned_target(
    ctx: Any, signed: dict[str, ServingPrecondition], *, as_of: str
) -> None:
    """File :data:`UNSIGNED_TARGET_METRIC` — on every grade, zero included.

    Status ``OK`` in both directions, as :func:`_record_unservable_as_of`: a
    barred challenger is a fact about the pointer, not a fault in the grade.
    """
    barred = [arm for arm, check in sorted(signed.items()) if not check.passed]
    ctx.record_metric(
        {
            "name": UNSIGNED_TARGET_METRIC,
            "module": f"crucible.slots.{SLOT}",
            "metric_type": "count",
            "value": float(len(barred)),
            "unit": "arms",
            "n_floor": 0,
            "status": "OK",
            "status_reason": (
                f"{len(barred)} of {len(signed)} challenger arm(s) are not fitted to a "
                f"signed forward return and are barred from the pointer this cycle "
                f"({SIGNED_TARGET_PRECONDITION}): {', '.join(barred)}"
                if barred
                else f"every one of {len(signed)} challenger arm(s) is fitted to a signed "
                "forward return"
            ),
            "source_path": arena_cycle_key(SLOT, as_of),
            "last_updated_utc": _utc_now(),
        }
    )


def evaluate_servable_as_of(
    store: Any, arm_ids: Sequence[str], *, as_of: str
) -> dict[str, ServingPrecondition]:
    """One :data:`SERVABLE_AS_OF_PRECONDITION` per arm: can it serve ``as_of``?

    Asked of the serving path itself — :func:`crucible.serving.servable_source`
    runs exactly the checks `publish_predictions_feed` runs before it writes
    the trader's feed — so "the decision may seat this arm" and "the feed can
    be published for this arm" are one answer, not two copies of it free to
    drift.

    **A declared swallow** (`crucible/AGENTS.md`, fail-loud). (a) Swallowed:
    `MissingArtifactError` (the arm wrote no cross-section for the session —
    the 2026-10-02 shape, a stack refused at produce time) and
    `PredictionsFeedContractError` (it wrote one the serving path refuses).
    (b) The deliverable survives because neither is a broken grade: the arm's
    history is still scored and ladder-aged, only the POINTER is closed to
    it. (c) Recording surface: a FAILED precondition whose reason is the
    serving path's own message, which the engine files under
    `decision.ineligible` in the `arena_cycle` artifact, and the
    :data:`UNSERVABLE_AS_OF_METRIC` row on the grade manifest.
    """
    from crucible.serving import (  # noqa: PLC0415 - avoids a cycle
        PredictionsFeedContractError,
        servable_source,
    )
    from crucible.slots.cycle import MissingArtifactError  # noqa: PLC0415 - avoids a cycle

    checks: dict[str, ServingPrecondition] = {}
    for arm_id in sorted(arm_ids):
        try:
            source_key = servable_source(store, arm_id=arm_id, trading_day=as_of)
        except (MissingArtifactError, PredictionsFeedContractError) as exc:
            checks[arm_id] = ServingPrecondition(
                name=SERVABLE_AS_OF_PRECONDITION,
                passed=False,
                reason=(
                    f"arm {arm_id} cannot serve {as_of}: {exc} Seating it would leave "
                    f"champions/{SLOT}/current.json and predictions/{as_of}.json naming "
                    "two different arms, which the trader refuses."
                ),
            )
        else:
            checks[arm_id] = ServingPrecondition(
                name=SERVABLE_AS_OF_PRECONDITION,
                passed=True,
                reason=f"arm {arm_id} produced a servable cross-section for {as_of} ({source_key})",
            )
    return checks


def _servable_candidates(
    ctx: Any, specs: Sequence[RegisteredModelArm], *, champion: str | None, as_of: str
) -> tuple[str, ...]:
    """The arms :func:`evaluate_servable_as_of` is asked about.

    Every arm the cycle will SCORE as of ``as_of`` — read off the register as
    `crucible.slots.cycle.run_grade` folds it, not off ``specs``, because an
    arm refused at registration this cycle is still in the register with a
    series, and an arm with no precondition is one the engine reads as
    eligible. Three exclusions, each deliberate:

    - **controls**, which `run_grade` already bars with `not_a_control_arm`
      and which must stay ELIGIBLE when the null control stands in as the
      baseline incumbent (`alpha-engine-config-I10687`);
    - **the incumbent**. The engine forces the pointer OFF an incumbent that
      fails a precondition, and an incumbent with no cross-section for the
      day has already failed `experiment.run[m]` loudly at
      `publish_predictions_feed`. Turning a production failure into an
      automatic pointer move is a different decision with a different owner;
      this precondition exists to stop the pointer moving ONTO an arm that
      cannot serve, not to move it off one;
    - **arms that did not exist on ``as_of``**, which the library excludes
      from the cycle already (`alpha-engine-config-I11037`).
    """
    from crucible.slots import get_slot, is_control_arm  # noqa: PLC0415 - avoids a cycle

    slot_spec = get_slot(SLOT)
    register, _ = register_arms(read_register(ctx.store, SLOT), list(specs), filed_on=as_of)
    absent = frozenset(register.not_yet_registered(as_of))
    return tuple(
        arm_id
        for arm_id in register.scored_arms(as_of, slot_spec.retired_trailing_cycles)
        if arm_id != champion
        and arm_id not in absent
        and not is_control_arm(slot_spec, arm_id, register)
    )


def _record_unservable_as_of(
    ctx: Any, servable: dict[str, ServingPrecondition], *, as_of: str
) -> None:
    """File :data:`UNSERVABLE_AS_OF_METRIC` — on every grade, zero included.

    Status ``OK`` in both directions, like
    `crucible.slots.cycle.not_yet_registered_metric`: a barred challenger is a
    fact about the pointer, not a fault in the grade, and the incumbent keeps
    serving. The row exists so the arm is NAMED on the manifest an operator
    reads, rather than only inside the `arena_cycle` artifact.
    """
    barred = {arm: check for arm, check in sorted(servable.items()) if not check.passed}
    ctx.record_metric(
        {
            "name": UNSERVABLE_AS_OF_METRIC,
            "module": f"crucible.slots.{SLOT}",
            "metric_type": "count",
            "value": float(len(barred)),
            "unit": "arms",
            "n_floor": 0,
            "status": "OK",
            "status_reason": (
                f"{len(barred)} of {len(servable)} challenger arm(s) produced no servable "
                f"cross-section for {as_of} and are barred from the pointer this cycle "
                f"({SERVABLE_AS_OF_PRECONDITION}): {', '.join(barred)}"
                if barred
                else f"every one of {len(servable)} challenger arm(s) can serve {as_of}"
            ),
            "source_path": arena_cycle_key(SLOT, as_of),
            "last_updated_utc": _utc_now(),
        }
    )


def _calibration_metric(
    recipe: ModelRecipe, calibration: UncertaintyCalibration, *, as_of: str
) -> dict[str, Any]:
    """One arm's :data:`UNCERTAINTY_CALIBRATION_METRIC` row.

    ``OK`` inside the band, ``FAIL`` outside it, ``unmeasurable`` — with no
    value and no unit, for the reason an unmeasurable CPCV battery carries
    none — when there was no std or too short a block.
    """
    row: dict[str, Any] = {
        "name": UNCERTAINTY_CALIBRATION_METRIC,
        "module": f"crucible.slots.{SLOT}",
        "metric_type": "gauge",
        "n_floor": 1,
        "status": {"pass": "OK", "fail": "FAIL"}.get(calibration.status, "unmeasurable"),
        "status_reason": f"arm {recipe.name!r}: {calibration.reason}",
        "source_path": arena_cycle_key(SLOT, as_of),
        "last_updated_utc": _utc_now(),
        "horizon_trading_days": recipe.label_horizon_trading_days,
    }
    if calibration.z_var is not None:
        row["value"] = float(calibration.z_var)
        row["unit"] = "ratio"
    return row


def _not_yet_registered(
    ctx: Any, specs: Sequence[RegisteredModelArm], *, as_of: str
) -> frozenset[str]:
    """The arm ids in ``specs`` that did not exist on ``as_of``.

    `alpha-engine-config-I11037`. Read off the register exactly as
    `crucible.slots.cycle.run_grade` will fold it — the stored log plus this
    run's own appends, filed on ``as_of`` — so this loop and the library's
    cycle agree on which arms the day contains. Nothing is written here;
    `run_grade` is the one writer of the register.
    """
    register, _ = register_arms(read_register(ctx.store, SLOT), list(specs), filed_on=as_of)
    return frozenset(register.not_yet_registered(as_of))


def _record_dead_slot_finding(ctx: Any, grades: dict[str, dict[str, Any]], *, as_of: str) -> None:
    """Emit :data:`DEAD_SLOT_METRIC` when no M arm can ever take the pointer.

    `alpha-engine-config-I9759`. The condition is "every arm this cycle
    evaluated reads `insufficient`", which is what
    :data:`UNPRODUCED_VETO_METRICS` guarantees for as long as those three
    producers do not exist: the veto cannot pass, so the slot cannot promote,
    so the M pointer will never move on evidence no matter how many cycles
    run. Without this row the only trace is a precondition reason buried per
    arm in the cycle artifact, and the slot renders as one that held its
    pointer — which is a different fact with a different owner.

    `status: FAIL`, not `unmeasurable`: this IS a measurement, of a permanent
    condition, and it is the reading that should keep the M slot off any
    surface claiming the arena is complete. It does not fail the run — the
    cycle's verdicts, ladders and ranking are all sound and the slot is being
    graded correctly; what it cannot do is serve.

    Silent when at least one arm's veto passed or vetoed on real values: the
    slot is then alive and this row would be a false permanent finding.
    """
    if not UNPRODUCED_VETO_METRICS:
        # Every veto input has a producer (`alpha-engine-config-I10680`), so
        # an all-`insufficient` cycle is a short window, not a dead slot, and
        # `_record_serving_veto_window` is the row that says so. Emitting this
        # one anyway would name three producers that exist.
        return
    statuses = {row.get("veto") for row in grades.values()}
    if not statuses or statuses != {"insufficient"}:
        return
    missing = ", ".join(f"{name} (needs {why})" for name, why in UNPRODUCED_VETO_METRICS.items())
    ctx.record_metric(
        {
            "name": DEAD_SLOT_METRIC,
            "module": f"crucible.slots.{SLOT}",
            "metric_type": "count",
            "value": float(len(UNPRODUCED_VETO_METRICS)),
            "unit": "count",
            "n_floor": 1,
            "status": "FAIL",
            "status_reason": (
                f"every one of {len(grades)} graded arm(s) read `insufficient` on the "
                f"§5.3 behavioural veto, because nothing in this harness produces: "
                f"{missing}. An uncomputed gate is not a pass "
                "(champion-challenger-policy.md §5.1), so no M arm can take the pointer "
                "— not this cycle and not any cycle until those producers exist. The "
                "slot is graded correctly and cannot serve; `promote` will file a "
                "verdict-backed non-promotion every week until then."
            ),
            "source_path": arena_cycle_key(SLOT, as_of),
            "last_updated_utc": _utc_now(),
        }
    )


def _champion_arm(store: Any) -> str | None:
    """The M slot's champion arm id, or ``None`` when the slot has none."""
    from crucible.documents import load_store_document  # noqa: PLC0415 - avoids a cycle
    from crucible.keys import champion_key  # noqa: PLC0415 - one call site

    key = champion_key(SLOT)
    if not store.exists(key):
        return None
    champion = load_store_document(store, key).get("arm_id")
    return str(champion) if champion else None


def _baseline_serving_metrics(
    store: Any,
    *,
    champion: str | None,
    candidates: dict[str, dict[str, Any]],
    as_of: str,
) -> tuple[dict[str, Any], bool]:
    """The incumbent's veto inputs, and whether there IS an incumbent.

    Three states, deliberately distinguished (`alpha-engine-config-I10680`):

    1. **No champion pointer.** ``({}, False)``. Every dispersion rule is a
       ratio against what is being served, and nothing is; the veto records
       the family `inapplicable` and decides on the absolute rules alone. §10.1's
       null control, which `crucible-PR257` made the baseline for a first
       champion on the SCORE series, cannot stand in here: `control_null_m` is
       a selection-shaped harness control that ranks names on a noise draw and
       publishes no predicted-alpha cross-section, so it has no `alpha_stdev`
       in the candidates' units at all. Measured, not assumed — see
       `crucible.slots._controls`.
    2. **Champion graded this cycle.** Its own row out of ``candidates`` —
       same producer, same window, same fit vintage as every candidate's
       (policy §4). This is the ordinary case: the champion arm is registered
       and graded every cycle.
    3. **Champion NOT graded this cycle** (retired from the register,
       refused on inputs). ``(alpha_stdev only, True)`` off the stored
       cross-section it published for ``as_of``, or ``({}, True)`` when even
       that is absent. Either way `stdev_p_up` is uncomputable and the veto
       reads `insufficient` — which is correct and is emphatically not state 1:
       a champion we cannot measure must not read as a slot with nothing to
       compare against, because that direction lets an unmeasured arm keep
       serving while a candidate walks past a gate on absolute rules alone.
    """
    from crucible.slots.inputs import read_arm_predictions  # noqa: PLC0415 - avoids a cycle

    if champion is None:
        return {}, False
    if champion in candidates:
        return candidates[champion], True
    if not store.exists(arm_predictions_key(champion, as_of)):
        return {}, True
    return _serving_metrics(read_arm_predictions(store, arm_id=champion, trading_day=as_of)), True


def _record_serving_veto_window(
    ctx: Any,
    grades: dict[str, dict[str, Any]],
    windows: dict[str, str],
    *,
    as_of: str,
) -> None:
    """Emit :data:`SERVING_VETO_WINDOW_METRIC` — the veto's per-cycle reading.

    `alpha-engine-config-I10680`. The M slot spent every cycle of its life
    reading `insufficient`, and the reason was permanent (no producer). Now
    that the producers exist the same reading has a temporary cause — an arm
    whose settled out-of-sample window is shorter than
    :data:`SETTLED_WINDOW_DECISION_DATES` — and a cycle must say which it is
    or the fix looks like the gap.

    ``status``:

    * ``OK`` — at least one arm reached a real verdict (`pass` or `veto`). The
      value is how many did, and the slot can serve.
    * ``unmeasurable`` — every arm reads `insufficient` and every one of them
      named a short window. Nothing is broken and nothing is owed; the arms
      are accruing settled dates. No VALUE is carried, for the same reason an
      unmeasurable CPCV battery carries none.
    * ``FAIL`` — every arm reads `insufficient` and at least one did NOT name
      a short window, so something other than the window is missing. That is
      an unexplained dead slot and it pages.

    Silent on a cycle that graded no arm: an empty slot is not an unservable
    one.
    """
    if not grades:
        return
    verdicts = [row.get("veto") for row in grades.values()]
    live = [v for v in verdicts if v in ("pass", "veto")]
    row: dict[str, Any] = {
        "name": SERVING_VETO_WINDOW_METRIC,
        "module": f"crucible.slots.{SLOT}",
        "metric_type": "count",
        "n_floor": 1,
        "source_path": arena_cycle_key(SLOT, as_of),
        "last_updated_utc": _utc_now(),
    }
    if live:
        row["status"] = "OK"
        row["value"] = float(len(live))
        row["unit"] = "arms"
        row["status_reason"] = (
            f"{len(live)} of {len(grades)} graded arm(s) reached a real §5.3 behavioural-veto "
            f"verdict on {as_of} against {SETTLED_WINDOW_DECISION_DATES} settled "
            "out-of-sample decision date(s); the slot can serve a champion"
        )
    elif all(windows.get(arm) for arm in grades):
        row["status"] = "unmeasurable"
        row["status_reason"] = (
            f"every one of {len(grades)} graded arm(s) reads `insufficient` on {as_of} "
            f"because its settled out-of-sample window is shorter than "
            f"{SETTLED_WINDOW_DECISION_DATES} decision date(s): "
            + " | ".join(f"{arm}: {windows[arm]}" for arm in sorted(grades))
            + ". Every producer exists; the arms are accruing dates and no action is owed"
        )
    else:
        row["status"] = "FAIL"
        row["value"] = float(len(grades))
        row["unit"] = "arms"
        unexplained = sorted(arm for arm in grades if not windows.get(arm))
        row["status_reason"] = (
            f"every one of {len(grades)} graded arm(s) reads `insufficient` on {as_of} and "
            f"arm(s) {unexplained} did NOT name a short settled window, so a veto input is "
            "missing for a reason other than the window. An uncomputed gate is not a pass "
            "(champion-challenger-policy.md §5.1), so the M pointer cannot move until this "
            "is diagnosed"
        )
    ctx.record_metric(row)


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
