"""`crucible promote <slot>` — move the pointer, record every verdict.

Normative sources: `champion-challenger-policy.md` §5 (promotion), §5.0 (the
anytime-valid sequence and the `promote_min_weeks` delta), §5.2 (free
movement), §5.3 (serving preconditions), §6 (Condorcet retirement), §11 (the
`arena_cycle` artifact); plan §4.4, §4.12, §9.1.

**This module decides nothing statistical.** The ladder, the paired windows,
the confidence sequence, the Condorcet ranking, the pointer decision, the
promotion bar and the cap-with-grace retirement rule all live in
`nousergon_lib.arena` and are CALLED (policy §10 makes re-implementing §§3–6 a
defect). What crucible adds is exactly two things the library does not own:

1. **The durable artifacts**: the `arena_cycle`, the champion pointer, the
   append-only retirement log, and the generated `EXPERIMENTS` feed.

2. **The revert**, which is an operator action and is recorded as one.

**The eligibility age is the LIBRARY's, not this module's**
(`alpha-engine-config-I10547`). Brian's 2026-09-01 ruling — a challenger is
promotable only after `promote_min_weeks` paired weeks against the incumbent —
was enforced here as a post-filter for as long as `ArenaConfig` had no such
field. It has one now, together with `promote_evidence`, so the bar is
configured in `crucible.slots` and applied inside `run_cycle`. Keeping a
second copy here would have meant the 2026-09-12 ruling that puts the U slot
on `promote_evidence=point` at 2 paired weeks had to be re-implemented twice,
and the harness would have gone on holding a promotion the engine had already
decided. What survives is :func:`paired_days_required`, which is the
library's WEEK bar rendered in the trading days §4.12 speaks in — a reporting
conversion, no longer a decision (`tests/test_promote.py` asserts the two
agree on a contiguous window).

Every artifact is written only when a store is supplied. A caller grading in
memory (a test, a `--dry-run`) gets the same decision and writes nothing —
there is no second code path for the dry case, which is how a dry run stays
evidence about the wet one.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nousergon_lib.arena import (
    ArenaCycle,
    ArmRegister,
    ArmSeries,
    PointerDecision,
)
from nousergon_lib.arena.arms import EVENT_RETIRED, ArmEvent, ImmutableArmError

from crucible.arena_io import read_arena_cycle
from crucible.calendar import TRADING_DAYS_PER_WEEK, assert_trading_day
from crucible.champion import (
    ATTESTATION_METRIC,
    ATTESTATION_PASS,
    ATTESTED_SLOTS,
    PROMOTION_SOURCES,
    ChampionPointer,
    read_champion,
    read_champion_etag,
    write_champion,
)
from crucible.documents import load_document_bytes, load_store_document
from crucible.keys import (
    arena_cycle_key,
    arm_register_key,
    arm_series_key,
    champion_key,
    experiments_key,
    retirement_log_key,
)
from crucible.keys import manifest_key as _promote_manifest_key
from crucible.models import EXPERIMENT_EVENT_ROW_ADAPTER, RetirementLogRow
from crucible.serving import (
    PREDICTIONS_FEED_SLOT,
    PredictionsFeedContractError,
    publish_promoted_feed,
    servable_source,
)
from crucible.slots import EVIDENCE_POINT, SlotSpec, is_control_arm
from crucible.store import ETAG_ABSENT, Store, append_conditionally

__all__ = [
    "PROMOTION_SOURCES",
    "PromotionRefused",
    "PromotionResult",
    "SlotInputs",
    "age_held_leaders",
    "append_events",
    # Re-exported from `crucible.keys`, which is the single producer of every
    # key shape (plan §4.12). They appear here because a promote consumer
    # imports them from this module, NOT because promote.py also declares
    # them: `arm_register_key` did, in two places producing the same string,
    # until `alpha-engine-config-I9757` F11 collapsed them; `arm_series_key`
    # did the same until I9784 moved it here too.
    "arm_register_key",
    "arm_series_key",
    "experiments_key",
    "load_arm_register",
    "load_slot_inputs",
    "paired_days_required",
    "read_graded_attestation",
    "read_graded_cycle",
    "retirement_log_key",
    "revert_champion",
    "run_promotion",
]


class PromotionRefused(RuntimeError):
    """A promotion or revert that must not be written.

    Always a raise. A refused promotion that returned a value would be
    indistinguishable at the call site from one that happened.
    """


#: `alpha-engine-config-I10506`: same value, same reasoning as
#: `crucible.runner._REAL_SHA_RE`'s excluded case and
#: `crucible.models._PLACEHOLDER_GIT_SHA` — kept local rather than imported
#: so this module carries no import-time dependency on either.
_PLACEHOLDER_CODE_SHA = "0" * 40


def _require_code_sha(code_sha: str | None, *, slot: str) -> str:
    """The pointer's `code_sha`, or a refusal.

    Both `run_promotion` and `revert_champion` used to default a missing
    ``code_sha`` to the all-zero placeholder — and every real invocation WAS
    missing it (`crucible.cli._promote` never passed one), so every champion
    pointer this harness ever wrote carried a value that validates the same
    pattern as a real commit sha and answers nothing. Mirrors
    `crucible.runner.resolve_code_sha`'s own reasoning: a producer that
    cannot measure `code_sha` for real must refuse to write at all, never
    substitute this value.
    """
    if code_sha is None or code_sha == _PLACEHOLDER_CODE_SHA:
        raise PromotionRefused(
            f"cannot write slot {slot!r}'s champion pointer: code_sha is "
            f"{code_sha!r}, not a real 40-character lowercase git sha. Half of "
            "`explain`'s answer to 'why did this promote' would be silently "
            "absent. Pass the run's own code_sha "
            "(`crucible.runner.resolve_code_sha()`) rather than leaving it unset."
        )
    return code_sha


def paired_days_required(spec: SlotSpec) -> int:
    """`promote_min_weeks` expressed in **paired trading days**.

    §4.12 is explicit: "`promote_min_weeks = 4` is 20 paired trading days,
    and a holiday week is still one rung". Counting calendar days here would
    make the bar drift by whatever holidays happened to fall inside the
    window — an eligibility clock nobody declared.

    **Reporting only.** The bar itself is the library's and is stated in
    paired WEEKS (`ArenaConfig.promote_min_weeks`, read by
    `nousergon_lib.arena.engine._age_eligible` off `PairedWindow.weeks`);
    this function exists because every crucible artifact and every §4.12
    reader speaks trading days. The two agree on a contiguous window — a run
    of `promote_min_weeks * TRADING_DAYS_PER_WEEK` consecutive trading days
    spans exactly `promote_min_weeks` weeks — and
    `tests/test_promote.py::TestPairedDaysAgreeWithTheEngineWeekBar` measures
    that rather than asserting it. Nothing DECIDES on this number
    (`alpha-engine-config-I10547`).
    """
    return spec.promote_min_weeks * TRADING_DAYS_PER_WEEK


def _read_ok_grade_manifest(store: Store, slot: str, as_of: str) -> tuple[str, dict[str, Any]]:
    """``(key, manifest)`` of the `experiment.grade` run for ``(slot, as_of)``,
    refused unless it exists and finished ``ok``. Shared by
    :func:`read_graded_cycle` and :func:`read_graded_attestation`: both act on
    what that run measured, and neither may act on a run nothing vouches for.
    """
    grade_manifest_key = _promote_manifest_key("experiment.grade", as_of, discriminator=slot)
    try:
        grade_manifest = load_store_document(store, grade_manifest_key)
    except KeyError as exc:
        raise PromotionRefused(
            f"slot {slot!r} has no `experiment.grade` run manifest at {grade_manifest_key!r} "
            f"for {as_of}. `promote` acts on the cycle `experiment.grade` computed rather "
            "than recomputing it, so deciding the pointer "
            "without a manifest attesting to that run would decide it on an artifact "
            "nothing vouches for. Run `experiment.grade --slot "
            f"{slot} --date {as_of}` first; the weekly arc already does, at 14:00."
        ) from exc
    if grade_manifest.get("status") != "ok":
        raise PromotionRefused(
            f"slot {slot!r}'s `experiment.grade` run for {as_of} did not succeed — "
            f"status={grade_manifest.get('status')!r}, reason="
            f"{grade_manifest.get('reason') or '<none>'!r}, run_id="
            f"{grade_manifest.get('run_id')!r}, at {grade_manifest_key!r}. Acting on a cycle "
            "a FAILED grade run may have partially written would decide the pointer on "
            "evidence nobody vouched for."
        )
    return grade_manifest_key, grade_manifest


def read_graded_attestation(store: Store, slot: str, as_of: str, arm_id: str) -> dict[str, Any]:
    """The `pit_parity` attestation `experiment.grade` MEASURED for ``arm_id``
    on ``as_of``, shaped for the champion pointer — or a refusal.

    Plan §9.1: an S champion with no attestation `PASS` renders UNVERIFIED,
    and `crucible.champion._assert_attested` refuses it at the reader. Neither
    pointer writer used to attach one: `crucible.cli._promote` passed no
    ``attestation=`` on either path, so every S pointer this harness could
    write was one the trader would refuse — the 2026-10-07 operator revert
    wrote exactly that, and the 2026-10-12 session was refused on it.

    The attestation is READ, never computed here and never typed by an
    operator: the grade run measured it (``ATTESTATION_METRIC`` rows on its
    own manifest, one per graded arm) and this returns that measurement,
    with ``key`` naming the manifest it came from. Refused, loudly, when the
    grade run is absent or failed, when it attested no such arm, when it
    attested it more than once, or when the verdict is not ``PASS`` — a
    pointer the reader will refuse is not written in the first place.
    """
    grade_manifest_key, grade_manifest = _read_ok_grade_manifest(store, slot, as_of)
    rows = [
        row
        for row in grade_manifest.get("metrics") or ()
        if row.get("name") == ATTESTATION_METRIC and row.get("arm_id") == arm_id
    ]
    if len(rows) != 1:
        raise PromotionRefused(
            f"slot {slot!r}: the `experiment.grade` run for {as_of} at {grade_manifest_key!r} "
            f"carries {len(rows)} {ATTESTATION_METRIC!r} row(s) for {arm_id!r}, not one. "
            "Plan §9.1: a champion without a measured attestation PASS renders UNVERIFIED, "
            "and the trader refuses it. Grade the arm on this day first "
            f"(`experiment.grade --slot {slot} --date {as_of}`) and seat it from that run."
        )
    verdict = rows[0].get("attestation") or {}
    status = verdict.get("status")
    if verdict.get("kind") != "pit_parity" or status != ATTESTATION_PASS:
        raise PromotionRefused(
            f"slot {slot!r}: {arm_id} was graded on {as_of} with a {verdict.get('kind')!r} "
            f"attestation of {status!r}, not {ATTESTATION_PASS!r} "
            f"({verdict.get('reason') or 'no reason recorded'}; mean delta "
            f"{verdict.get('mean_delta')!r}, interval {verdict.get('ci')!r}, coverage "
            f"{verdict.get('coverage_fraction')!r}). Plan §9.1: it would render UNVERIFIED, "
            "and the trader refuses a pointer that does — so it is not written."
        )
    return {
        "kind": "pit_parity",
        "status": status,
        "key": grade_manifest_key,
        "reason": (
            f"measured by experiment.grade run {grade_manifest.get('run_id')} on {as_of}: "
            f"{verdict.get('reason')} (mean delta {verdict.get('mean_delta')!r}, interval "
            f"{verdict.get('ci')!r}, coverage {verdict.get('coverage_fraction')!r})"
        ),
    }


def _attestation_for(
    store: Store,
    spec: SlotSpec,
    *,
    as_of: str,
    arm_id: str,
    attestation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The attestation a pointer for ``arm_id`` carries, resolved for both writers.

    Outside :data:`~crucible.champion.ATTESTED_SLOTS`, whatever the caller
    passed (normally ``None``). Inside, the caller's own attestation if it
    passed one that is ``PASS``, else the one :func:`read_graded_attestation`
    reads off the grade run — and a refusal either way rather than a pointer
    `crucible.champion._assert_attested` would refuse.
    """
    if spec.slot not in ATTESTED_SLOTS:
        return attestation
    if attestation is None:
        return read_graded_attestation(store, spec.slot, as_of, arm_id)
    if attestation.get("status") != ATTESTATION_PASS:
        raise PromotionRefused(
            f"slot {spec.slot!r}: the attestation supplied for {arm_id} is "
            f"{attestation.get('status')!r}, not {ATTESTATION_PASS!r}. Plan §9.1: the "
            "pointer would render UNVERIFIED and the trader refuses it."
        )
    return attestation


def read_graded_cycle(store: Store, slot: str, as_of: str) -> ArenaCycle:
    """The cycle `experiment.grade` computed for ``(slot, as_of)`` — READ, never recomputed.

    `alpha-engine-config-I10679`. `experiment.grade` and `promote` used to
    each call `nousergon_lib.arena.engine.run_cycle` over the same series —
    duplicated compute rather than divergence (the two agreed by
    construction since `alpha-engine-config-I9759` fed promote the same
    `preconditions` grade evaluated), but still two computations of one
    decision, the second overwriting the first's validated artifact. This
    function is the single place that decision is read back: the pointer
    decision, the retirement verdicts, and the serving preconditions grade
    evaluated (the M behavioural veto, the S contamination attestation —
    both expressible only in `experiment.grade`, which has the fitted model
    and the constructed book) are ALL already inside the artifact this reads.

    Two refusals, both loud, before the artifact is trusted:

    - **the grade run's own manifest is absent, failed, or does not claim
      this cycle's key among its outputs.** A document sitting at the
      expected key is not proof THIS run wrote it — `crucible/AGENTS.md`
      rule 1 is "manifest or it did not happen", and a promotion is exactly
      the case where a stale artifact an unrelated or failed run left behind
      must not be read as though it were fresh.
    - **the cycle itself is absent** despite a claiming manifest — a storage
      inconsistency, not an ordinary absence.

    The arc runs `experiment.grade[{slot}]` at 14:00 and `promote[{slot}]` at
    15:00 (plan §4.4), so the ordinary absent case is "grade has not run yet
    today", named in the refusal.
    """
    grade_manifest_key, grade_manifest = _read_ok_grade_manifest(store, slot, as_of)
    cycle_key = arena_cycle_key(slot, as_of)
    claimed = {output.get("key") for output in grade_manifest.get("outputs") or ()}
    if cycle_key not in claimed:
        raise PromotionRefused(
            f"slot {slot!r}'s `experiment.grade` manifest at {grade_manifest_key!r} "
            f"(run_id={grade_manifest.get('run_id')!r}, status=ok) does not claim "
            f"{cycle_key!r} among its outputs. A document existing at that key is not "
            "proof THIS run wrote it (rule 1, `crucible/AGENTS.md`: 'manifest or it did "
            "not happen') — acting on it regardless would risk deciding the pointer on a "
            "stale artifact an earlier, unrelated run left behind."
        )
    try:
        document = read_arena_cycle(store, slot, as_of)
    except KeyError as exc:
        raise PromotionRefused(
            f"slot {slot!r}'s `experiment.grade` manifest at {grade_manifest_key!r} claims "
            f"{cycle_key!r} as an output for {as_of}, but the key itself is absent. That is "
            "a storage inconsistency between the manifest and the artifact it claims, not "
            "an ordinary absence."
        ) from exc
    return ArenaCycle.from_dict(document.model_dump())


@dataclass(frozen=True)
class SlotInputs:
    """Everything one cycle needs, read from the store."""

    register: ArmRegister
    series_by_arm: dict[str, ArmSeries]
    incumbent: str | None
    #: The champion key's version at the moment ``incumbent`` was read, to be
    #: handed back to :func:`run_promotion` so the cycle's write is
    #: conditional on the premise the cycle was decided against. Never
    #: ``None``: an absent pointer is :data:`~crucible.store.ETAG_ABSENT`,
    #: which is the create case and not a third thing to handle.
    pointer_etag: str = ETAG_ABSENT


def load_arm_register(store: Store, slot: str) -> ArmRegister:
    """Read the slot's arm register, and nothing else.

    Split out of :func:`load_slot_inputs` for the operator revert
    (``crucible promote --revert-to``), which needs only the register to
    check the target arm is registered and unretired. Going through
    :func:`load_slot_inputs` made a revert require every arm's score series,
    so on 2026-09-23 the escape hatch for an unservable R champion was
    refused because no R grade had yet run since the series writer landed:
    the revert was blocked by the very breakage it exists to undo.
    """
    events = [
        json.loads(line)
        for line in store.get_bytes(arm_register_key(slot)).decode().splitlines()
        if line.strip()
    ]
    return ArmRegister.from_dicts(events)


def load_slot_inputs(store: Store, slot: str, *, as_of: str | None = None) -> SlotInputs:
    """Read the register, every arm's series, and the current pointer.

    **A registered arm with no series raises.** The engine's own contract is
    that every registered arm is scored every cycle and that a missing series
    is a defect rather than an omission; a loader that quietly presented the
    smaller cohort would satisfy the engine while changing what was compared.

    **Point-in-time when ``as_of`` is given** (`alpha-engine-config-I11037`).
    "Every registered arm" means every arm that EXISTED on the day being
    promoted. An arm filed or created after ``as_of`` was excluded from that
    day's cycle by the library (`ArenaCycle.not_yet_registered_arms`), so
    `experiment.grade` wrote it no series — and demanding one made `promote`
    raise for every historical day the moment any arm registered, which is
    the grade-side defect one job further on. The cohort is not narrowed for
    any other reason: an arm that existed on ``as_of`` and has no series
    still raises.
    """
    register = load_arm_register(store, slot)
    absent = frozenset(register.not_yet_registered(as_of)) if as_of is not None else frozenset()

    series_by_arm: dict[str, ArmSeries] = {}
    for arm_id in register.all_arms():
        if arm_id in absent:
            continue
        try:
            payload = load_store_document(store, arm_series_key(slot, arm_id))
        except KeyError as exc:
            raise KeyError(
                f"arm {arm_id!r} is registered in slot {slot!r} but has no series at "
                f"{arm_series_key(slot, arm_id)!r}. Every registered arm is scored every "
                "cycle (champion-challenger-policy.md §3); a missing series is a "
                "grading defect, and running the cycle without it would silently "
                "change the cohort every verdict rests on."
            ) from exc
        series_by_arm[arm_id] = ArmSeries(
            arm_id=payload["arm_id"],
            scores={k: float(v) for k, v in payload["scores"].items()},
            misses=frozenset(payload.get("misses") or ()),
        )

    # The etag FIRST, then the value it describes. A token captured after
    # the read would be newer than the bytes in hand, and the conditional
    # write at the end of the cycle would sail through and overwrite a
    # pointer this process never saw. Captured first, a concurrent write
    # makes the token stale and the swap fails — the safe direction.
    pointer_etag = read_champion_etag(store, slot)
    incumbent = _current_arm(store, slot)
    return SlotInputs(
        register=register,
        series_by_arm=series_by_arm,
        incumbent=incumbent,
        pointer_etag=pointer_etag,
    )


@dataclass(frozen=True)
class PromotionResult:
    """One cycle's outcome: the artifact, the pointer, and what was written."""

    cycle: ArenaCycle
    decision: PointerDecision
    pointer: ChampionPointer | None
    keys_written: tuple[str, ...]
    eligibility_held: bool
    eligibility_reason: str


# ---------------------------------------------------------------------------
# The eligibility age — READ from the engine's decision, never re-applied.
# ---------------------------------------------------------------------------


def age_held_leaders(spec: SlotSpec, decision: PointerDecision) -> tuple[str, ...]:
    """Challengers the engine measured as LEADING but held below the age bar.

    A reporting read over `decision.comparisons`, not a second decision: the
    engine has already refused these arms the pointer
    (`nousergon_lib.arena.engine._promotable`), and this names them so the
    `experiments` feed can say *why nothing moved* in the one case that
    clears itself with time.

    "Leading" is read under the slot's own ``promote_evidence`` — the mean
    paired difference under ``point``, the anytime-valid lower bound under
    ``anytime_valid`` — because a hold that names arms by a statistic the
    slot does not decide on would report a queue that will never promote.
    """
    held: list[str] = []
    for comparison in decision.comparisons:
        window = comparison.window
        if comparison.status != "measured" or not window.measurable:
            continue
        if window.weeks >= spec.promote_min_weeks:
            continue
        if spec.promote_evidence == EVIDENCE_POINT:
            leads = window.mean_diff > 0
        else:
            leads = comparison.bound is not None and comparison.bound.supported
        if leads:
            held.append(comparison.challenger)
    return tuple(sorted(held))


# ---------------------------------------------------------------------------
# One cycle, end to end.
# ---------------------------------------------------------------------------


def run_promotion(
    *,
    spec: SlotSpec,
    cycle: ArenaCycle,
    register: ArmRegister,
    store: Store | None = None,
    pointer_etag: str | None = None,
    manifest_key: str | None = None,
    run_id: str | None = None,
    code_sha: str | None = None,
    attestation: dict[str, Any] | None = None,
    now: dt.datetime | None = None,
) -> PromotionResult:
    """Act on ``cycle`` — the decision `experiment.grade` already made — and
    record every verdict. Decides nothing statistical itself
    (`alpha-engine-config-I10679`): score, decide, apply serving
    preconditions and control vetoes are all `experiment.grade`'s, read back
    off ``cycle`` via :func:`read_graded_cycle` rather than recomputed here.
    Callers should source ``cycle`` from that function, which also validates
    against the grade run's own manifest before handing it back.

    ``pointer_etag`` is the champion key's version at the moment the
    incumbent was read — :attr:`SlotInputs.pointer_etag`. The cycle's pointer
    write is conditional on it, so a decision taken against an incumbent
    that has since moved fails loudly instead of clobbering the writer that
    moved it. A caller that does not supply one gets a token read here,
    which still covers the whole scoring window.

    **A `bootstrap` decision is refused, not seated.** With no incumbent, the
    library cold-starts (§9.1): it ranks the eligible arms and takes the top
    one with `status="bootstrap"`, on no evidence at all — the one pointer
    kind the §6 phase-3 clause rejects by name ("a bootstrap or an operator
    revert is not a promotion the system won"). The substitution that keeps a
    cold slot off that path — §10.1's null control standing in as the
    baseline incumbent (`alpha-engine-config-I9759`) — lives in
    `crucible.slots.cycle.run_grade`, the one writer that computes the cycle
    (`alpha-engine-config-I10687`). A first champion is therefore won on
    evidence, or held with a stated reason, before `promote` ever reads the
    artifact; this refusal is what remains for the case grade could not
    substitute at all (no scored null control), and it fails loudly rather
    than silently seating the un-evidenced pointer I9759 exists to prevent.
    """
    decision = cycle.decision
    age_held = age_held_leaders(spec, decision) if not decision.moved else ()
    held_by_age = bool(age_held)

    written: list[str] = []
    pointer: ChampionPointer | None = None
    if store is not None:
        expected = (
            pointer_etag if pointer_etag is not None else read_champion_etag(store, spec.slot)
        )
        # `write_arena_cycle` is NOT called here (`alpha-engine-config-I10679`):
        # `cycle` is `experiment.grade`'s own validated artifact, read via
        # `read_graded_cycle`, and this module no longer writes a second,
        # recomputed copy over it.
        written.append(_append_retirement_events(store, spec.slot, cycle.as_of, cycle))
        applied = _apply_retirements_to_register(store, spec.slot, cycle.as_of, cycle, register)
        if applied is not None:
            written.append(applied)
        written.append(_append_experiment_events(store, cycle.as_of, spec, cycle, held_by_age))
        pointer = _write_pointer_if_moved(
            store=store,
            spec=spec,
            cycle=cycle,
            expected=expected,
            manifest_key=manifest_key,
            run_id=run_id,
            code_sha=code_sha,
            attestation=attestation,
            now=now,
            register=register,
        )
        if pointer is not None:
            written.append(champion_key(spec.slot))
            if spec.slot == PREDICTIONS_FEED_SLOT:
                # The second half of the trader contract, moved WITH the first.
                # `experiment.run[m]` published this session's feed for the
                # PREVIOUS champion before the grade ran, so a promotion that
                # stopped at the pointer left the two naming different arms —
                # which the trader refuses (2026-10-05). Pointer first, then
                # feed: a failure here fails this run, whose manifest the
                # pointer names, so `read_champion` refuses the pointer and the
                # trader is never handed a feed and a pointer that disagree.
                written.append(publish_promoted_feed(store, pointer=pointer))

    return PromotionResult(
        cycle=cycle,
        decision=decision,
        pointer=pointer,
        keys_written=tuple(written),
        eligibility_held=held_by_age,
        eligibility_reason=decision.reason if held_by_age else "",
    )


def revert_champion(
    *,
    spec: SlotSpec,
    register: ArmRegister,
    store: Store,
    arm_id: str,
    as_of: str,
    operator: str,
    reason: str,
    manifest_key: str | None = None,
    run_id: str | None = None,
    code_sha: str | None = None,
    attestation: dict[str, Any] | None = None,
    now: dt.datetime | None = None,
) -> ChampionPointer:
    """`promote <slot> --revert-to <arm>` — one command, recorded as operator.

    A revert is not a promotion and must never read as one. It writes
    ``promotion_source: operator_bootstrap``, names the operator and the
    reason in the evidence, and appends an event to the EXPERIMENTS feed, so
    the console's "has this pointer ever moved on evidence?" question keeps
    answering honestly (policy §11).

    The write is conditional on the pointer's version as read at the top of
    this call: an operator reverting a pointer that has moved underneath is
    reverting to a premise that no longer holds, and
    :class:`~crucible.store.PointerConflictError` propagates rather than the
    revert overwriting whatever just published.
    """
    assert_trading_day(as_of, context=f"promote --slot {spec.slot} --revert-to {arm_id}")
    if not reason:
        raise PromotionRefused(
            "a revert requires a reason; an unexplained operator override is the one "
            "kind of pointer movement nobody can reconstruct later (principles.md §2.1)"
        )
    if arm_id not in register:
        raise PromotionRefused(
            f"cannot revert slot {spec.slot} to {arm_id!r}: it is not in the register. "
            "An unregistered arm has no score history, so reverting to it would put "
            "the live path on something the harness has never measured."
        )
    # Read the version before the value it describes; see `load_slot_inputs`.
    expected = read_champion_etag(store, spec.slot)
    state = register.state(arm_id)
    if state.retired_date is not None:
        raise PromotionRefused(
            f"cannot revert slot {spec.slot} to {arm_id!r}: it was retired on "
            f"{state.retired_date}. Reverting to a retired arm is a registration "
            "decision, not a pointer decision — register it again if it should serve."
        )
    # `alpha-engine-config-I12121`: the operator path is held to the same
    # target rule as the evidence path. The 2026-10-07 M pointer named a
    # magnitude head seated by exactly this function, and nothing checked.
    _refuse_unsigned_champion(store, spec, arm_id, how="operator revert")
    # An operator revert names the arm, never its attestation: for an
    # attested slot the pointer carries what `experiment.grade` measured for
    # that arm on this day, or nothing is written.
    attestation = _attestation_for(store, spec, as_of=as_of, arm_id=arm_id, attestation=attestation)

    decided_at = _utc(now)
    pointer = ChampionPointer(
        slot=spec.slot,
        arm_id=arm_id,
        as_of=as_of,
        decided_at=decided_at,
        run_id=run_id or _placeholder_run_id(),
        code_sha=_require_code_sha(code_sha, slot=spec.slot),
        promotion_source="operator_bootstrap",
        # `alpha-engine-config-I9759`: slot-discriminated, like the key the
        # CLI actually passes. Four slots write `promote` on one trading day,
        # so the bare shape names a manifest belonging to whichever slot ran
        # last and `explain` walks the promotion back to the wrong run.
        manifest_key=manifest_key
        or _promote_manifest_key("promote", as_of, discriminator=spec.slot),
        evidence={
            "operator": operator,
            "reason": reason,
            "status": "operator_revert",
            "moved": True,
            "incumbent": _current_arm(store, spec.slot),
        },
        attestation=attestation,
    )
    write_champion(store, pointer, expected=expected)
    _append_events(
        store,
        experiments_key(as_of),
        [
            {
                "kind": "operator_revert",
                "slot": spec.slot,
                "as_of": as_of,
                "arm_id": arm_id,
                "operator": operator,
                "reason": reason,
                # The revert's own timestamp, so two genuinely distinct
                # reverts of the same arm on the same day stay two events
                # while a re-entered one collapses to one (`_append_events`).
                "decided_at": decided_at,
            }
        ],
    )
    return pointer


# ---------------------------------------------------------------------------
# Artifact writers.
# ---------------------------------------------------------------------------
#
# `alpha-engine-config-I10679` removed this module's own copy of the
# control-veto injection (`_with_control_vetoes`) and the null-control
# baseline substitution (`baseline_control_arm`): both existed only to
# prepare the `run_cycle` call this module no longer makes.
# `crucible/slots/cycle.py::run_grade` carries its own control-veto
# injection already (grade has always applied it, independently); the
# baseline substitution has no home yet — `alpha-engine-config-I10687`
# tracks moving it there.


def _write_pointer_if_moved(
    *,
    store: Store,
    spec: SlotSpec,
    cycle: ArenaCycle,
    expected: str,
    manifest_key: str | None,
    run_id: str | None,
    code_sha: str | None,
    attestation: dict[str, Any] | None,
    now: dt.datetime | None,
    register: ArmRegister,
) -> ChampionPointer | None:
    decision = cycle.decision
    if decision.champion is None:
        return None
    if decision.status == "bootstrap":
        # `alpha-engine-config-I10679`: a RAISE, never a `return None` — a
        # writer that quietly declined would leave the slot with no pointer
        # and an `ok` manifest, indistinguishable from a legitimate
        # verdict-backed non-promotion. The library cold-starts (§9.1) only
        # when handed no incumbent at all, and `experiment.grade` now
        # substitutes §10.1's null control as the baseline incumbent for a
        # slot with no champion (`alpha-engine-config-I9759`, moved into
        # `crucible.slots.cycle.run_grade` by `-I10687`) — so reaching this
        # branch means the slot had no scored null control either. Writing
        # this pointer would seat a champion nothing won, with
        # `promotion_source: bootstrap` — the one value the §6 phase-3 gate
        # rejects by name — AND make every later promotion measure against
        # an arm nothing had ever compared.
        # Name the incumbent the engine was handed. The library bootstraps on
        # an incumbent that is None OR that it did not score this cycle, and
        # the two need different fixes: the staging weekly of 2026-11-27
        # (re-run 2026-11-30) was refused with only the first explanation, and
        # which case held could not be read from the run.
        if decision.incumbent is None:
            cause = (
                "The engine was handed no incumbent: `experiment.grade` substitutes "
                "§10.1's null control as the baseline incumbent for a slot with no "
                "champion, so this slot had no scored null control to stand in. "
                "Score the slot's controls and re-grade"
            )
        else:
            cause = (
                f"The engine was handed incumbent {decision.incumbent!r} but did not "
                "score it this cycle (it is not an active arm of the register on "
                f"{decision.as_of}: retired, or not yet registered), so it had no "
                "incumbent to compare against. Seat a champion the register scores, "
                "or re-register the incumbent, and re-grade"
            )
        raise PromotionRefused(
            f"slot {spec.slot}: the graded cycle's pointer decision is a §9.1 cold-start "
            f"({decision.reason!r}), which would seat {decision.champion!r} as champion "
            "on no evidence at all and write `promotion_source: bootstrap` — a pointer "
            "the §6 phase-3 gate rejects by name as 'not a promotion the system won'. "
            f"{cause}; this is refused rather than silently seated."
        )
    if decision.status != "decided":
        return None
    if not decision.moved:
        return None
    if is_control_arm(spec, decision.champion, register):
        # Unreachable while `experiment.grade`'s own control-veto injection
        # (`crucible/slots/cycle.py::run_grade`) runs ahead of the engine,
        # and kept because it sits on the write to the one contract the
        # trader reads. A RAISE rather than a silent `return None`: if a
        # control ever reaches here the decision layer has stopped excluding
        # it, and a writer that quietly declined would leave the pointer on
        # the previous arm while every artifact recorded a promotion that did
        # not happen — policy §7.2's dominant bug class, self-inflicted.
        raise PromotionRefused(
            f"slot {spec.slot}: the pointer decision names control arm "
            f"{decision.champion!r} as champion. A control arm must never serve "
            "(§10.1): the planted control reads next-period returns, so this would "
            "put a look-ahead arm on champions/{slot}/current.json. The exclusion "
            "belongs at the decision (`experiment.grade`'s control-veto injection); "
            "reaching this guard means it did not fire."
        )

    comparison = next((c for c in decision.comparisons if c.challenger == decision.champion), None)
    evidence: dict[str, Any] = {
        "incumbent": decision.incumbent,
        "status": decision.status,
        "reason": decision.reason,
        "moved": decision.moved,
        "promote_min_weeks": spec.promote_min_weeks,
        "promote_evidence": spec.promote_evidence,
        "promote_against": spec.promote_against,
        "paired_dates_required": paired_days_required(spec),
        "eligible_arms": sorted(
            arm for arm in cycle.active_arms if arm not in (decision.ineligible or {})
        ),
    }
    if comparison is not None:
        evidence.update(
            {
                "paired_dates": comparison.window.n_dates,
                "window_start": comparison.window.start_date,
                "window_end": comparison.window.end_date,
                "mean_diff": comparison.window.mean_diff if comparison.window.measurable else None,
                "confidence_sequence": comparison.bound.to_dict() if comparison.bound else None,
            }
        )

    # The engine only promotes an arm whose `pit_parity_attested` serving
    # precondition passed, so on an attested slot this reads that same PASS
    # back off the grade run — and refuses rather than writing a pointer the
    # trader would refuse, if it somehow is not there.
    attestation = _attestation_for(
        store, spec, as_of=decision.as_of, arm_id=decision.champion, attestation=attestation
    )
    pointer = ChampionPointer(
        slot=spec.slot,
        arm_id=decision.champion,
        as_of=decision.as_of,
        decided_at=_utc(now),
        run_id=run_id or _placeholder_run_id(),
        code_sha=_require_code_sha(code_sha, slot=spec.slot),
        # `decided` is the only status that reaches this line
        # (`alpha-engine-config-I9759`): `bootstrap` raises above and every
        # other status returns before it. Written as the literal rather than
        # a conditional so the one value this writer can produce is stated
        # once, where it is read.
        promotion_source="evidence",
        manifest_key=manifest_key
        or _promote_manifest_key("promote", decision.as_of, discriminator=spec.slot),
        evidence=evidence,
        attestation=attestation,
    )
    if spec.slot == PREDICTIONS_FEED_SLOT:
        _refuse_unsigned_champion(store, spec, decision.champion, how="promotion on evidence")
        _refuse_unservable_champion(store, spec, decision)
    write_champion(store, pointer, expected=expected)
    return pointer


def _refuse_unsigned_champion(store: Store, spec: SlotSpec, arm_id: str, *, how: str) -> None:
    """Refuse to seat an M arm whose fit target is not a signed forward return.

    `alpha-engine-config-I12121`. The M pointer is half of what the trader
    sizes on: the arm it names is republished as `predicted_alpha`. An arm
    fitted to ``abs_forward_return`` (or to anything else outside
    :data:`~crucible.slots.model.SIGNED_FORWARD_RETURN_TARGETS`) predicts a
    magnitude, and seating it makes every name read as a long. Grading cannot
    prevent this — it scores every arm against the signed return, and a
    magnitude head merely scores badly — and an operator revert never
    consults grading at all, so the refusal sits on the pointer write itself,
    on BOTH writers. An arm no recipe declares is refused too: its target
    cannot be read, so it cannot be shown to be signed.

    A RAISE before :func:`~crucible.champion.write_champion`, so the pointer
    is left exactly as it was. Only the feed slot carries fit targets; the
    other slots' arms are not M recipes and are not checked here.
    """
    if spec.slot != PREDICTIONS_FEED_SLOT:
        return
    # Local, as in `_refuse_unservable_champion`: the M module imports the
    # whole fitting stack, and only this one check is wanted from it.
    from crucible.slots.model import (  # noqa: PLC0415
        UnsignedChampionTargetError,
        require_signed_champion,
    )

    try:
        require_signed_champion(
            arm_id,
            action=f"seat {arm_id!r} as slot {spec.slot} champion by {how}",
            store=store,
        )
    except UnsignedChampionTargetError as exc:
        raise PromotionRefused(
            f"slot {spec.slot}: {exc} The pointer at {champion_key(spec.slot)} is left unchanged."
        ) from exc


def _refuse_unservable_champion(store: Store, spec: SlotSpec, decision: PointerDecision) -> None:
    """Refuse to MOVE the feed slot's pointer onto an arm with nothing to serve.

    2026-10-05: `promote --slot m` for 2026-10-02 seated
    `m:v3meta_stack:1bb8d3646649`, which that day's `experiment.run[m]` had
    refused, so it wrote no `arm_predictions` for the session. The feed
    `experiment.run` had already published named the old champion, and the
    trader refused the pointer/feed disagreement.

    The exclusion belongs at the DECISION — `crucible.slots.model.grade`'s
    ``servable_as_of`` serving precondition, which bars the arm, lets the
    engine choose among servable arms, and names the barred arm in
    `decision.ineligible`. This is the second witness on the write to the one
    contract the trader reads, the same shape as the control-arm guard above:
    a RAISE, never a silent `return None`, because a writer that quietly
    declined would leave the pointer on the incumbent while the `arena_cycle`
    and the EXPERIMENTS feed both recorded a promotion that did not happen
    (policy §7.2's dominant bug class). Reaching it means the decision layer
    did not fire — a cycle graded before that precondition existed, or a
    grade that no longer supplies it — and the incumbent stays because the
    run fails before the pointer is touched.
    """
    # Local, as in `crucible.serving`: `crucible.slots.cycle` imports the
    # grading stack, and only the error TYPE is wanted here.
    from crucible.slots.cycle import MissingArtifactError  # noqa: PLC0415

    try:
        servable_source(store, arm_id=decision.champion, trading_day=decision.as_of)
    except (MissingArtifactError, PredictionsFeedContractError) as exc:
        raise PromotionRefused(
            f"slot {spec.slot}: the pointer decision for {decision.as_of} would move the "
            f"champion from {decision.incumbent!r} to {decision.champion!r}, which has no "
            f"servable cross-section for that session — {exc} Seating it would leave "
            f"{champion_key(spec.slot)} and the session's predictions feed naming two "
            "different arms, and the trader refuses that disagreement. The exclusion "
            "belongs at the decision (`experiment.grade`'s `servable_as_of` serving "
            "precondition); reaching this guard means it did not fire. The incumbent "
            "pointer is left as it is."
        ) from exc


def _apply_retirements_to_register(
    store: Store, slot: str, as_of: str, cycle: ArenaCycle, register: ArmRegister
) -> str | None:
    """Append this cycle's RETIRE verdicts to the slot's arm register.

    Policy §6 makes retirement automatic, and §6.3 makes ``retired_date`` a
    **queryable fact** rather than an inference. Both require the verdict to
    reach `arms/{slot}/register.jsonl`, because that log is what
    :func:`load_slot_inputs` folds into the register the next cycle runs
    against. Without this, a decided retirement was written to the event log
    and to the EXPERIMENTS feed and to nothing that any later cycle reads:
    the arm stayed in ``active_arms()`` forever, was re-retired every week,
    ``retired_trailing_cycles`` never started counting, and
    :func:`revert_champion`'s ``retired_date is not None`` guard could never
    fire (`alpha-engine-config-I9757`, F3).

    **Idempotent against the STORE, not against the in-memory register.** The
    runner retries a transient failure by re-entering the whole job with a
    fresh context, so a second pass can arrive holding a register loaded
    before the first pass wrote. The already-retired set is therefore folded
    from the bytes now in the store, and an arm the log already retires is
    skipped. Appending a second ``retired`` event would not merely duplicate
    a line — `ArmRegister._fold` raises ``ImmutableArmError`` on it, so the
    slot would be unloadable from the next cycle onward.

    **Appended, never rewritten from the in-memory register.** Rewriting the
    whole log would silently drop any ``registered`` event another writer
    (`experiment.new`) appended since this cycle read it — last-writer-wins
    on a shared log, which is the failure this module exists to refuse.

    Returns the key when something was written, ``None`` when this cycle
    retired nobody, so a caller's `keys_written` names only real writes.
    """
    retiring = [verdict for verdict in cycle.retirements if verdict.retire]
    if not retiring:
        return None

    key = arm_register_key(slot)
    in_memory_retired = {
        arm for arm in register.all_arms() if register.state(arm).retired_date is not None
    }

    def extend(current: bytes) -> bytes | None:
        # Re-derived from the bytes handed in, on every attempt: a lost
        # conditional write re-reads the log, and a retirement another
        # writer recorded in between must be skipped, not appended twice
        # (`alpha-engine-config-I12562`, CR-01 sweep).
        existing = _parse_jsonl(current)
        # Both sources, because they answer the question at different moments:
        # the STORE's log covers a first pass whose write this re-entered pass
        # cannot see in its own register, and the in-memory register covers an
        # arm already retired before this cycle began.
        already_retired = {e["arm_id"] for e in existing if e.get("kind") == EVENT_RETIRED}
        already_retired |= in_memory_retired

        rows: list[dict[str, object]] = []
        for verdict in retiring:
            if verdict.arm_id in already_retired:
                continue
            rows.append(
                ArmEvent(
                    kind=EVENT_RETIRED,
                    arm_id=verdict.arm_id,
                    date=as_of,
                    reason=verdict.reason,
                ).to_dict()
            )
        if not rows:
            return None

        # Fold the log as it WILL be before writing it. The register is the
        # document every later cycle reads; a malformed one is discovered at the
        # next promote run otherwise, a week later and one slot at a time.
        try:
            ArmRegister.from_dicts(existing + rows)
        except ImmutableArmError as exc:
            raise PromotionRefused(
                f"slot {slot}: this cycle's retirements cannot be appended to {key!r} — "
                f"the folded log refuses them ({exc}). The usual cause is that the cycle "
                "ran against a register the store does not hold: `run_promotion` retires "
                "arms in the SAME document `load_slot_inputs` reads, so a caller that "
                "supplied an in-memory register while the store's log is absent or "
                "narrower has no place to record the verdict. Writing the event anyway "
                "would leave a register no later cycle could load."
            ) from exc
        return current + _jsonl_lines(rows)

    return key if append_conditionally(store, key, extend) else None


def _parse_jsonl(raw: bytes) -> list[dict[str, object]]:
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def _jsonl_lines(rows: list[dict[str, object]]) -> bytes:
    return b"".join(json.dumps(row, sort_keys=True).encode("utf-8") + b"\n" for row in rows)


def _append_retirement_events(store: Store, slot: str, as_of: str, cycle: ArenaCycle) -> str:
    """Append EVERY retirement verdict, survivors included.

    Policy §6.1: "a retirement list containing only retirements cannot be
    audited". The log is append-only — the previous bytes are read and
    re-written ahead of the new lines rather than overwritten — so the
    history of a slot's retirement decisions is reconstructible even when the
    register itself is rebuilt.

    `alpha-engine-config-I10045` row 14: each row validated against
    `crucible.models.RetirementLogRow` before `_append_events` stamps its
    `event_id` — a producer-validates-on-the-way-out check, the same
    pattern row 9's `trial_rows` takes.
    """
    rows = [{"as_of": as_of, "slot": slot, **verdict.to_dict()} for verdict in cycle.retirements]
    for row in rows:
        RetirementLogRow.model_validate(row)
    return _append_events(store, retirement_log_key(slot), rows)


def _append_experiment_events(
    store: Store,
    as_of: str,
    spec: SlotSpec,
    cycle: ArenaCycle,
    held_by_age: bool,
) -> str:
    """Generate the EXPERIMENTS feed rows for this cycle.

    A challenger that was measured and did not win is a **negative result**,
    and plan §9.1 requires it to reach a durable feed rather than a private
    doc somebody remembers to edit. Retirements and eligibility holds are
    recorded on the same feed, because "why did nothing happen this week" is
    the question the feed exists to answer.
    """
    decision = cycle.decision
    rows: list[dict[str, Any]] = []
    for comparison in decision.comparisons:
        if comparison.challenger == decision.champion and decision.moved:
            rows.append(
                {
                    "kind": "promotion",
                    "slot": spec.slot,
                    "as_of": as_of,
                    "arm_id": comparison.challenger,
                    "incumbent": comparison.incumbent,
                    "status": comparison.status,
                    "reason": comparison.reason,
                    "window": comparison.window.to_dict(),
                }
            )
            continue
        rows.append(
            {
                "kind": "negative_result",
                "slot": spec.slot,
                "as_of": as_of,
                "arm_id": comparison.challenger,
                "incumbent": comparison.incumbent,
                "status": comparison.status,
                "reason": comparison.reason,
                "window": comparison.window.to_dict(),
                "confidence_sequence": comparison.bound.to_dict() if comparison.bound else None,
            }
        )
    if held_by_age:
        rows.append(
            {
                "kind": "eligibility_hold",
                "slot": spec.slot,
                "as_of": as_of,
                "reason": decision.reason,
                "promote_min_weeks": spec.promote_min_weeks,
                "promote_evidence": spec.promote_evidence,
                "promote_against": spec.promote_against,
                "paired_dates_required": paired_days_required(spec),
            }
        )
    for verdict in cycle.retirements:
        if verdict.retire:
            rows.append(
                {
                    "kind": "retirement",
                    "slot": spec.slot,
                    "as_of": as_of,
                    "arm_id": verdict.arm_id,
                    "reason": verdict.reason,
                }
            )
    if not rows:
        # A cycle with no comparisons at all (a single-arm slot, an
        # unservable slot) still emits its shape, because a feed that is
        # silent on a cycle is indistinguishable from a cycle that never ran.
        rows.append(
            {
                "kind": "no_comparison",
                "slot": spec.slot,
                "as_of": as_of,
                "status": decision.status,
                "reason": decision.reason,
            }
        )
    # `alpha-engine-config-I10045` row 14: each row validated against the
    # closed `kind` union (`crucible.models.ExperimentEventRow`) before
    # `_append_events` stamps its `event_id` — an unrecognized or malformed
    # `kind` is refused here, at construction, rather than by whatever
    # reads the feed back.
    for row in rows:
        EXPERIMENT_EVENT_ROW_ADAPTER.validate_python(row)
    return _append_events(store, experiments_key(as_of), rows)


def _event_id(key: str, row: dict[str, Any]) -> str:
    """A row's identity: the log it belongs to plus its canonical content.

    Every field a cycle row carries is deterministic given (slot, as_of,
    arm), so a re-entered run regenerates byte-identical rows and they
    collapse onto one id. A genuinely distinct event differs in at least one
    field — an operator revert carries its own timestamp for exactly that
    reason — and keeps its own id.
    """
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{key}\x00{canonical}".encode()).hexdigest()[:16]


def append_events(store: Store, key: str, rows: Sequence[Mapping[str, object]]) -> str:
    """Public entry to :func:`_append_events` for writers outside this module.

    `crucible.retire` writes the same retirement log this module does, and must
    keep the same once-each guarantee, so it calls this rather than a copy.
    """
    return _append_events(store, key, [dict(row) for row in rows])


def _append_events(store: Store, key: str, rows: list[dict[str, Any]]) -> str:
    """Append JSONL ``rows`` to ``key``, once each, preserving what is there.

    Read-modify-write rather than a true append because the `Store`
    interface is four methods on purpose (principle 8) and S3 has no append.

    **Idempotent, because "one writer" was never the same claim as "one
    pass".** The previous version reasoned "single-writer by construction:
    one `promote` job per slot per cycle", which is true about *concurrency*
    and says nothing about *re-entrancy*: `crucible.runner.run_job` retries a
    declared transient class (spot reclamation, provider 5xx, S3 throttle) by
    re-running the job body from the top with a fresh context. A first pass
    that wrote the retirement log and then hit a throttle on the experiments
    write left both logs to be appended again, doubling every row of the
    first — and a duplicated negative result or retirement verdict is a
    record asserting an action happened twice (policy §7.2).

    So each row carries an ``event_id`` derived from the log key and the
    row's canonical content, and a row whose id is already present is
    skipped. The id is written into the row rather than kept in a sidecar:
    the log is the record, and dedupe state that lived anywhere else could
    drift from it.
    """

    def extend(current: bytes) -> bytes | None:
        # Re-derived on every attempt (`alpha-engine-config-I12562`, CR-01
        # sweep): a lost conditional write re-reads the log, and a row the
        # concurrent writer already recorded must be skipped, not doubled.
        seen: set[str] = set()
        for recorded_row in _parse_jsonl(current):
            recorded = recorded_row.get("event_id")
            if recorded is not None:
                seen.add(str(recorded))
        fresh: list[dict[str, object]] = []
        for row in rows:
            event_id = _event_id(key, row)
            if event_id in seen:
                continue
            seen.add(event_id)
            stamped: dict[str, object] = {**row, "event_id": event_id}
            fresh.append(stamped)
        if not fresh:
            return None
        return current + _jsonl_lines(fresh)

    append_conditionally(store, key, extend)
    return key


def _current_arm(store: Store, slot: str) -> str | None:
    """The arm currently pointed at, recorded as the revert's provenance.

    **A declared swallow, with its three fields** (`AGENTS.md`, fail-loud):
    (a) the failure swallowed is `ChampionUnusableError` — the current pointer
    is refused by the reader — plus `KeyError` for no pointer at all;
    (b) the deliverable survives because this value is *provenance on the new
    pointer*, never an input to the revert: a revert is precisely the action
    taken when the current pointer is unusable, so raising here would make the
    recovery command depend on the thing it is recovering from;
    (c) the recording surface is the written pointer's
    `evidence.incumbent`, which reads `null` when the prior pointer could not
    be resolved — visible in the artifact rather than lost.

    Only those two exceptions. A malformed JSON body or an I/O error still
    propagates: those are not "no usable champion", they are a broken store.
    """
    from crucible.champion import ChampionUnusableError

    try:
        return read_champion(store, slot).arm_id
    except KeyError:
        return None
    except ChampionUnusableError:
        # Refused by the reader, but its arm_id is still the honest answer to
        # "what was this pointing at before the revert".
        # The reader refused the pointer for a REASON other than parse (a
        # failed producing run, a missing attestation); a pointer that does
        # not even parse to an object re-raises here as UnreadableDocumentError
        # from the strict face, which is the honest answer — there is no arm_id
        # to report.
        key = champion_key(slot)
        payload = load_document_bytes(key, store.get_bytes(key))
        arm_id = payload.get("arm_id")
        return str(arm_id) if arm_id is not None else None


def _utc(now: dt.datetime | None) -> str:
    moment = now or dt.datetime.now(dt.UTC)
    return moment.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _placeholder_run_id() -> str:
    """A ULID-shaped id for a decision taken outside `run_job`.

    All zeroes rather than a fresh random id: a caller that bypassed the
    runner produced no manifest, and inventing a plausible-looking run id
    would make an unrecorded decision look recorded.
    """
    return "0" * 26
