"""`crucible fault.record`: the producer of `faults/{trading_day}/{fault}.json`
(`alpha-engine-config-I10320`, `-I10322`, `-I10327`).

The key shape (`crucible.keys.fault_injection_key`), the scripted-fault vocabulary
(`crucible.gate.SCRIPTED_FAULTS`) and the two required field names are declared by
`crucible.gate`; this module conforms to them.

**The design is the refusal, not the write.** Three outcome kinds
(`crucible.models.FAULT_OUTCOME_VALUES`), none reachable by relaxing another's rules:

* **`induced`**: the fault fired and the job FAILED. Needs a manifest with that exact `run_id`
  under `runs/{target_job}/{trading_day}/` reading `status: failed`, and a `bus_key` the store
  holds. Only this kind excuses a failed run, and only by its `run_id`.
* **`absorbed`**: the fault fired and the system HANDLED it. Needs a manifest reading `ok` whose
  `attempts[]` carries a retry with a reason in `crucible.runner.TRANSIENT_CLASSIFIERS`.
  `bus_key` is forbidden, because a page would mean the retry did not work.
* **`unreachable`**: the state cannot be entered. Carries no `run_id`. Every probe in
  :data:`UNREACHABLE_PROBES` for the fault is EXECUTED against the real store and must observe
  what it requires; a fault with no probe is refused.

A `bus_key` must parse as a bus key and be present on the store, so an unrelated incident cannot
stand in for the page.

Every refusal is a `ValueError` raised inside `crucible.runner.run_job`'s job body, so it leaves
a `status: failed` manifest of THIS job.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

from pydantic import ValidationError

from crucible.documents import read_store_document
from crucible.fault_probe import (
    FAULT_PROBE_JOB,
    PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE,
    probe_outcome_from_reason,
)
from crucible.gate import (
    FAULT_RECORD_BUS_FIELD,
    FAULT_RECORD_MANIFEST_FIELD,
    FIRE_DRILL_FAULT,
    FIRE_DRILL_SCHEMA_VERSION,
    SCRIPTED_FAULTS,
    TRADER_FIRE_DRILL_JOB,
)
from crucible.keys import (
    TRADER_FIRE_DRILLS_PREFIX,
    fault_injection_key,
    is_manifest_key,
    manifest_prefix,
    parse_bus_key,
)
from crucible.models import FAULT_OUTCOME_VALUES, FaultRecordDocument
from crucible.runner import TRANSIENT_CLASSIFIERS, RunContext
from crucible.store import Store

__all__ = [
    "ARTIFACT_GRADED_FAULTS",
    "FAULT_RECORD_JOB",
    "FAULT_RECORD_SCHEMA_VERSION",
    "TRANSIENT_RETRY_REASONS",
    "UNREACHABLE_PROBES",
    "ArtifactGradedFault",
    "ClosedPath",
    "FaultRecordRefusedError",
    "record_fault",
]

#: The registered job name. A constant, so its three registration sites cannot drift.
FAULT_RECORD_JOB = "fault.record"

FAULT_RECORD_SCHEMA_VERSION = "fault_record.v1"

#: The declared transient class's `attempts[].reason` vocabulary, DERIVED so a retry outside the
#: class can never be recorded as an absorption.
TRANSIENT_RETRY_REASONS: frozenset[str] = frozenset(
    reason for reason, _types, _needles in TRANSIENT_CLASSIFIERS
)


class FaultRecordRefusedError(ValueError):
    """The exercise did not happen the way the record claims.

    Always raised, never swallowed: `crucible.runner.run_job` still writes this JOB's own failed
    manifest naming the refusal. A record that could be filed anyway could turn any red clause
    green.
    """


class ClosedPath:
    """One executed probe's result, on its way into a `ClosedPathRow`. A plain carrier, so a probe
    cannot file a row that skips `record_fault`'s one validation.
    """

    __slots__ = ("expected", "mechanism", "observed", "path", "probe")

    def __init__(
        self, *, path: str, mechanism: str, probe: str, expected: str, observed: str
    ) -> None:
        self.path = path
        self.mechanism = mechanism
        self.probe = probe
        self.expected = expected
        self.observed = observed

    def as_row(self, now: dt.datetime) -> dict[str, str]:
        return {
            "path": self.path,
            "mechanism": self.mechanism,
            "probe": self.probe,
            "expected": self.expected,
            "observed": self.observed,
            "checked_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }


#: A sha that cannot name a published release: it has a legal SHAPE, so the probe reaches the
#: refusal it tests, and is not a reachable git object id.
_UNPUBLISHABLE_SHA = "0" * 40


def _probe_pin_refuses_an_unpublished_sha(store: Store) -> ClosedPath:
    """`release.pin` refuses at WRITE time, so `releases/current` never names a sha whose artifacts
    are not there.

    `pin` is really called, against a :func:`crucible.store.read_only` view, so the probe cannot
    move the pointer. A `DryRunWriteRefusedError` instead of a `StaleReleasePointerError` means
    `pin` reached the swap: the path is open and the record is refused.
    """
    from crucible.release import StaleReleasePointerError, pin  # noqa: PLC0415 - one call site
    from crucible.store import DryRunWriteRefusedError, read_only  # noqa: PLC0415

    expected = "StaleReleasePointerError, raised before any write"
    try:
        # ``None`` is pin's explicit fault-fixture path; normal pins keep the wheelhouse guard.
        pin(read_only(store), _UNPUBLISHABLE_SHA, target=None)
    except StaleReleasePointerError as exc:
        return ClosedPath(
            path="`releases/current` comes to name a sha whose artifacts are absent",
            mechanism="crucible.release.pin",
            probe="pin_refuses_an_unpublished_sha",
            expected=expected,
            observed=f"StaleReleasePointerError: {exc}",
        )
    except DryRunWriteRefusedError as exc:
        raise FaultRecordRefusedError(
            f"pin_refuses_an_unpublished_sha: `release.pin` reached a WRITE for the "
            f"unpublished sha {_UNPUBLISHABLE_SHA} ({type(exc).__name__}: {exc}). The path "
            "this record claims is closed is OPEN, which is a finding, not a record."
        ) from exc
    except Exception as exc:
        raise FaultRecordRefusedError(
            f"pin_refuses_an_unpublished_sha: expected {expected}, observed "
            f"{type(exc).__name__}: {exc}. A probe that did not observe what it required "
            "is not evidence a path is closed."
        ) from exc
    raise FaultRecordRefusedError(
        f"pin_refuses_an_unpublished_sha: `release.pin` did NOT refuse the unpublished "
        f"sha {_UNPUBLISHABLE_SHA}. `stale_release_pointer` is reachable, so it is not "
        "an `unreachable` fault — record it as `induced` against the run it breaks."
    )


def _probe_published_release_objects_are_retained(store: Store) -> ClosedPath:
    """Every published release object carries Object Lock retention, so the artifacts cannot be
    deleted from under a valid pointer.

    Read through the existing detector, `crucible.release_lock_sweep.release_lock_findings`. An
    UNMEASURABLE finding refuses the record; a `LocalStore` has no Object Lock, so this record
    cannot be filed from a laptop store.
    """
    from crucible.release import RELEASE_OBJECT_LOCK_RETENTION  # noqa: PLC0415
    from crucible.release_lock_sweep import release_lock_findings  # noqa: PLC0415

    expected = (
        f"every published release object MET the declared "
        f"{RELEASE_OBJECT_LOCK_RETENTION.days}-day Object Lock retention"
    )
    try:
        findings = list(release_lock_findings(store))
    except Exception as exc:
        raise FaultRecordRefusedError(
            f"published_release_objects_are_retained: the retention readings could not be "
            f"taken: {type(exc).__name__}: {exc}. That is a statement about our access, "
            "and a record may not be filed over one."
        ) from exc
    if not findings:
        raise FaultRecordRefusedError(
            "published_release_objects_are_retained: not one published release object was "
            "found, so 'every published object is locked' is vacuously true and evidence "
            "of nothing."
        )
    unmeasurable = [f for f in findings if f.state == "UNMEASURABLE"]
    if unmeasurable:
        causes = ", ".join(sorted({f.cause for f in unmeasurable})[:3])
        raise FaultRecordRefusedError(
            f"published_release_objects_are_retained: {len(unmeasurable)} of "
            f"{len(findings)} release object(s) could not be read ({causes}). An "
            "unreadable retention is not a closed path."
        )
    unmet = [f for f in findings if f.state == "UNMET"]
    if unmet:
        raise FaultRecordRefusedError(
            f"published_release_objects_are_retained: {len(unmet)} of {len(findings)} "
            f"release object(s) are NOT retained to policy — {unmet[0].detail} The path "
            "is open."
        )
    return ClosedPath(
        path="a published release artifact is deleted from under a valid pointer",
        mechanism="crucible.release.release_object_lock_params",
        probe="published_release_objects_are_retained",
        expected=expected,
        observed=f"{len(findings)} published release object(s) read, all MET",
    )


#: Per fault, the probes that must ALL observe what they require before an `unreachable` record may
#: be filed. A fault absent here cannot be recorded `unreachable`: adding one means writing a probe.
#:
#: `stale_release_pointer` has two because the state has two routes in: the pointer coming to name
#: an unpublished sha, and the artifacts being deleted from under a valid pointer.
UNREACHABLE_PROBES: dict[str, tuple[Callable[[Store], ClosedPath], ...]] = {
    "stale_release_pointer": (
        _probe_pin_refuses_an_unpublished_sha,
        _probe_published_release_objects_are_retained,
    ),
}


@dataclass(frozen=True)
class ArtifactGradedFault:
    """A scripted fault whose evidence is its PRODUCER's own artifact, not a `fault_record.v1`.

    The fire drill fits none of the three outcome kinds, and its evidence is already
    content-hashed into the drill run's manifest. A fault record could only restate it, so
    :func:`record_fault` refuses one.
    """

    producer_job: str
    artifact_prefix: str
    schema_version: str
    graded_by: str


#: The register entries graded from artifacts. The gate clause in `graded_by` reads
#: `artifact_prefix` documents of `schema_version`, each an output of a `producer_job` manifest;
#: `tests/test_gate_phase4_fire_drill.py` asserts that this entry and the clause agree.
ARTIFACT_GRADED_FAULTS: Mapping[str, ArtifactGradedFault] = {
    FIRE_DRILL_FAULT: ArtifactGradedFault(
        producer_job=TRADER_FIRE_DRILL_JOB,
        artifact_prefix=TRADER_FIRE_DRILLS_PREFIX,
        schema_version=FIRE_DRILL_SCHEMA_VERSION,
        graded_by="kill_switch_fire_drill_passed",
    ),
}


def _find_manifest(
    store: Store, target_job: str, trading_day: str, run_id: str
) -> tuple[str, dict[str, object]]:
    """The manifest key and document under `runs/{target_job}/{trading_day}/` whose own `run_id`
    equals ``run_id``, or a refusal naming why not.

    Lists the per-day prefix, because some jobs write a discriminated manifest and this command
    knows only the `run_id`. The caller checks `status`: `induced` and `absorbed` need opposite
    ones.
    """
    prefix = manifest_prefix(target_job, trading_day)
    try:
        keys = sorted(store.list_keys(prefix))
    except Exception as exc:
        raise FaultRecordRefusedError(
            f"could not list {prefix!r} to find the manifest run_id {run_id!r} claims to "
            f"describe: {type(exc).__name__}: {exc}. A record cannot be filed against a "
            "listing we could not read."
        ) from exc
    matches: list[tuple[str, dict[str, object]]] = []
    for key in keys:
        if not is_manifest_key(key):
            continue
        read = read_store_document(store, key)
        if read.problem is not None or read.absent:
            continue
        document: dict[str, object] = read.document or {}
        if document.get("run_id") == run_id:
            matches.append((key, document))
    if not matches:
        raise FaultRecordRefusedError(
            f"no manifest under {prefix!r} carries run_id {run_id!r}. A fault record "
            "names the run it describes; this run does not exist on the store, so there "
            "is nothing for this record to be evidence of."
        )
    # At most one writer per run_id in practice; the lexically-last key keeps this deterministic.
    return sorted(matches)[-1]


def _induced_evidence(
    store: Store, target_job: str, trading_day: str, run_id: str
) -> tuple[str, None]:
    """The FAILED manifest an `induced` record excuses."""
    key, document = _find_manifest(store, target_job, trading_day, run_id)
    if document.get("status") != "failed":
        # A record naming a successful run would excuse nothing real.
        raise FaultRecordRefusedError(
            f"{key} (run_id {run_id!r}) reads status {document.get('status')!r}, not "
            "'failed' — an `induced` fault record may only excuse a run that actually "
            "failed. A run the system handled is `--outcome absorbed`, which requires "
            "the retry to be recorded and forbids a bus key."
        )
    _refuse_a_failure_that_is_not_the_fault(key, document)
    return key, None


def _refuse_a_failure_that_is_not_the_fault(key: str, document: dict[str, object]) -> None:
    """Refuse a FAILED manifest whose failure is not the fault it was launched to induce
    (`alpha-engine-config-I10367`).

    A probe can fail three ways (`crucible.fault_probe.PROBE_OUTCOMES`): a routing refusal, where
    nothing upstream was contacted; an upstream 5xx or timeout, which IS plan §10.7 fault 3; and
    an upstream 4xx, where a provider answered and refused. Only the second is evidence of the
    fault.

    Keyed on the marker, not the job name, because `crucible.llm.call` classifies every job
    routed to a fault-injection class. A `fault.probe` manifest, or any manifest carrying
    `fault_capability_class`, with no outcome marker failed before its router call and is refused
    too. A job never routed to such a class is outside this check.
    """
    reason = str(document.get("reason") or "")
    outcome = probe_outcome_from_reason(reason)
    if outcome is None:
        job_name = document.get("job")
        fault_class = document.get("fault_capability_class")
        if job_name != FAULT_PROBE_JOB and not fault_class:
            return
        detail = (
            f"a {FAULT_PROBE_JOB} manifest"
            if job_name == FAULT_PROBE_JOB
            else f"a {job_name!r} manifest carrying fault_capability_class {fault_class!r}"
        )
        raise FaultRecordRefusedError(
            f"{key} is {detail} carrying no fault-probe outcome. Every failure of a "
            "run routed to a fault-injection capability class that reached its router "
            "call is classified (`crucible.fault_probe.classify_probe_failure`), so a "
            "manifest with no outcome failed BEFORE the call — a missing capability "
            "class, a store that would not open, a probe that served. None of those is "
            f"evidence about the router. Reason recorded: {reason!r}"
        )
    if outcome != PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE:
        raise FaultRecordRefusedError(
            f"{key} records fault-probe outcome {outcome!r}, and an `induced` record "
            f"requires {PROBE_OUTCOME_UPSTREAM_TRANSPORT_FAILURE!r}. A "
            "`routing_refusal` means no upstream was ever contacted and an "
            "`upstream_refusal` means one answered and rejected the request at its "
            "validator; plan §10.7 fault 3 is a transport failure, and its retry "
            "class is keyed on `provider_5xx`/`provider_timeout`. Filing either of "
            "the other two would attest to a fault that did not happen. Fix the "
            "seam so the probe takes a real 5xx — do not relax this refusal."
        )


def _absorbed_evidence(
    store: Store, target_job: str, trading_day: str, run_id: str
) -> tuple[str, dict[str, object]]:
    """The OK manifest an `absorbed` record describes, plus the `attempts[]` row for the retry that
    made it ok.

    An `ok` manifest alone says only that the job succeeded. The retry inside the declared class
    is what makes it an ABSORPTION, so a manifest without one is refused.
    """
    key, document = _find_manifest(store, target_job, trading_day, run_id)
    status = document.get("status")
    if status != "ok":
        raise FaultRecordRefusedError(
            f"{key} (run_id {run_id!r}) reads status {status!r}, not 'ok' — an "
            "`absorbed` fault record claims the system HANDLED the fault, so the run it "
            "names has to have succeeded. A run that failed is `--outcome induced`, "
            "which requires the bus row the failure paged."
        )
    attempts = document.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise FaultRecordRefusedError(
            f"{key} records no `attempts[]`, so it cannot show a retry. A manifest "
            "without the attempt ladder predates the guarantee this record reads and is "
            "not evidence of an absorption."
        )
    # Raw manifest JSON: `isinstance` narrows only to a list or dict of unknown members.
    attempt_list = cast("list[object]", attempts)
    attempt_rows = [cast("dict[str, object]", a) for a in attempt_list if isinstance(a, dict)]
    retries = [
        (n, a)
        for a in attempt_rows
        if isinstance(n := a.get("n"), int) and n > 1 and a.get("reason") in TRANSIENT_RETRY_REASONS
    ]
    if not retries:
        reasons = [a.get("reason") for a in attempt_rows]
        raise FaultRecordRefusedError(
            f"{key} records {len(attempt_list)} attempt(s) with reason(s) {reasons} and not "
            "one retry in the declared transient class "
            f"({sorted(TRANSIENT_RETRY_REASONS)}). An `ok` manifest with no retry is a "
            "clean first-attempt run: it is evidence the job worked, never evidence a "
            "fault was absorbed."
        )
    # The LAST retry: the attempt that carried the run to `ok`.
    _, last_retry = max(retries, key=lambda retry: retry[0])
    return key, dict(last_retry)


def _validate_bus_key(store: Store, bus_key: str, run_id: str, target_job: str) -> None:
    if parse_bus_key(bus_key) is None:
        raise FaultRecordRefusedError(
            f"--bus-key {bus_key!r} is not shaped like an alert bus key "
            "(alerts/{trading_day}/{incident_id}.json)."
        )
    try:
        present = store.exists(bus_key)
    except Exception as exc:
        raise FaultRecordRefusedError(
            f"--bus-key {bus_key!r} could not be checked against the store: "
            f"{type(exc).__name__}: {exc}."
        ) from exc
    if not present:
        raise FaultRecordRefusedError(
            f"--bus-key {bus_key!r} names a key the store does not hold — a fault "
            "record may only name a page that actually fired."
        )
    read = read_store_document(store, bus_key)
    if read.problem is not None or read.absent or read.document is None:
        problem = read.problem or "the row disappeared while it was being read"
        raise FaultRecordRefusedError(
            f"--bus-key {bus_key!r} is not a readable alert bus row: {problem}. A "
            "fault record cannot be filed against bus evidence it cannot parse."
        )
    alert_id = read.document.get("alert_id")
    if alert_id == run_id:
        return
    members = read.document.get("members")
    if not isinstance(alert_id, str) or not isinstance(members, list):
        raise FaultRecordRefusedError(
            f"--bus-key {bus_key!r} is incorrectly shaped: `alert_id` must be a string "
            "and `members` must be a list."
        )
    member_run_ids: list[str] = []
    for member in cast("list[object]", members):
        if not isinstance(member, dict):
            continue
        member_row = cast("dict[str, object]", member)
        member_run_id = member_row.get("run_id")
        if isinstance(member_run_id, str):
            member_run_ids.append(member_run_id)
    if run_id in member_run_ids:
        return
    row_run_ids = [alert_id, *member_run_ids]
    raise FaultRecordRefusedError(
        f"--bus-key {bus_key!r} does not belong to run_id {run_id!r} of "
        f"target job {target_job!r}; the row names different run ID(s) "
        f"{row_run_ids!r}. A page from another run cannot be borrowed."
    )


def _unreachable_evidence(store: Store, fault_id: str, now: dt.datetime) -> list[dict[str, str]]:
    """Run every probe declared for ``fault_id`` and return the rows. A fault with no declared probe
    is REFUSED: no code path here accepts prose.
    """
    probes = UNREACHABLE_PROBES.get(fault_id)
    if not probes:
        raise FaultRecordRefusedError(
            f"no machine-checkable evidence is declared for {fault_id!r}, so it cannot be "
            f"recorded `unreachable`. Registered: {sorted(UNREACHABLE_PROBES)}. An "
            "`unreachable` record with no executed probe would be an attestation a human "
            "typed, which is what plan §10.7 exists to replace — leave the clause "
            "UNMEASURABLE instead."
        )
    return [probe(store).as_row(now) for probe in probes]


def record_fault(
    ctx: RunContext,
    store: Store,
    *,
    fault_id: str,
    outcome: str,
    target_job: str | None,
    trading_day: str,
    run_id: str | None,
    bus_key: str | None,
) -> str:
    """Write `faults/{trading_day}/{fault_id}.json`, or refuse. Returns the key written.

    Raises :class:`FaultRecordRefusedError` for every refusal in the module docstring. Overwrites
    an existing record for the same fault and day: the record describes the day's state.
    """
    if fault_id not in SCRIPTED_FAULTS:
        raise FaultRecordRefusedError(
            f"fault_id {fault_id!r} is not one of the {len(SCRIPTED_FAULTS)} scripted "
            f"faults plan §10.7 names ({sorted(SCRIPTED_FAULTS)}). A record for a fault "
            "the gate does not grade would never move any clause and is not evidence of "
            "anything."
        )
    graded = ARTIFACT_GRADED_FAULTS.get(fault_id)
    if graded is not None:
        raise FaultRecordRefusedError(
            f"fault_id {fault_id!r} is graded from its producer's own "
            f"`{graded.schema_version}` artifacts under {graded.artifact_prefix} (each an "
            f"output of a `{graded.producer_job}` run), read by the `{graded.graded_by}` "
            "clause. A `fault_record.v1` for it would be an attestation beside that "
            "evidence, so none is filed: run the drill instead."
        )
    if outcome not in FAULT_OUTCOME_VALUES:
        raise FaultRecordRefusedError(
            f"outcome {outcome!r} is not one of {list(FAULT_OUTCOME_VALUES)}. The three "
            "kinds are a closed set for the same reason the runner has two statuses: a "
            "fourth is a design change that has to be visible in a diff."
        )

    manifest_key: str | None = None
    attempt: dict[str, object] | None = None
    closed_paths: list[dict[str, str]] | None = None

    if outcome == "unreachable":
        for name, value in (("--run-id", run_id), ("--target-job", target_job)):
            if value:
                raise FaultRecordRefusedError(
                    f"an `unreachable` record names no run, so {name} {value!r} is "
                    "refused. Carrying one would make a record that claims a state "
                    "cannot be entered also capable of excusing a manifest — the exact "
                    "widening the run_id-keyed exclusion exists to prevent."
                )
        if bus_key:
            raise FaultRecordRefusedError(
                f"an `unreachable` record names no run, so there is nothing for a page to "
                f"be about; --bus-key {bus_key!r} is refused."
            )
        closed_paths = _unreachable_evidence(store, fault_id, ctx.started)
    else:
        if not run_id or not target_job:
            raise FaultRecordRefusedError(
                f"an `{outcome}` record describes a run, so both --target-job and "
                "--run-id are required; this one names "
                f"target_job={target_job!r}, run_id={run_id!r}."
            )
        if outcome == "induced":
            if not bus_key:
                raise FaultRecordRefusedError(
                    "an `induced` record requires --bus-key: the fault fired and the job "
                    "failed, so the sweep filed a page, and a manifest with no bus row is "
                    "half of plan §10.7's exercise. If the live-sweep half has not "
                    "produced the row yet, the record waits for it — the clause reads "
                    "UNMEASURABLE until then, which is the honest reading."
                )
            _validate_bus_key(store, bus_key, run_id, target_job)
            manifest_key, attempt = _induced_evidence(store, target_job, trading_day, run_id)
        else:
            if bus_key:
                raise FaultRecordRefusedError(
                    f"an `absorbed` record forbids --bus-key, and this one names "
                    f"{bus_key!r}. A page on an absorbed fault would mean the retry did "
                    "NOT work, so the bus row's ABSENCE is part of what this record "
                    "asserts — it is not a field to be borrowed from an unrelated "
                    "incident to make a clause read better."
                )
            manifest_key, attempt = _absorbed_evidence(store, target_job, trading_day, run_id)

    document: dict[str, object] = {
        "schema_version": FAULT_RECORD_SCHEMA_VERSION,
        "fault_id": fault_id,
        "outcome": outcome,
        "trading_day": trading_day,
        "run_id": run_id or None,
        FAULT_RECORD_MANIFEST_FIELD: manifest_key,
        FAULT_RECORD_BUS_FIELD: bus_key or None,
        "attempt": attempt,
        "closed_paths": closed_paths,
        "recorded_at_utc": ctx.started.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    try:
        FaultRecordDocument.model_validate(document)
    except ValidationError as exc:
        # Refuse BEFORE writing anything: a non-conformant document must never reach the store.
        detail = "\n".join(
            f"  - {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
            for e in exc.errors()
        )
        raise FaultRecordRefusedError(
            f"fault_record.v1: document does not conform:\n{detail}"
        ) from exc
    payload = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
    key = fault_injection_key(fault_id, trading_day)
    ctx.record_output(key, payload, schema_version=FAULT_RECORD_SCHEMA_VERSION)
    return key
