"""Typed models for the documents this package reads and writes (`alpha-engine-config-I9847`).

A malformed document fails at the boundary, naming the document, the row and the field,
instead of as a `KeyError` three functions in. `extra="forbid"` matters as much as the
types: an untyped read silently ignores a misspelled key.

**The published JSON Schemas stay.** `crucible/schemas/` is the contract other
repositories read without a Python import. Where a document has both, the schema is
GENERATED from the model (`tests/test_typed_boundaries.py`,
`tests/test_manifest_schema.py`), so a model's docstring is that schema's published
`description`: editing one changes a contract file. A cross-field rule JSON Schema can
state is enforced by a `model_validator` here and mirrored into the schema by that
model's `_json_schema_extra` function.

`run_manifest.v1.json` is frozen (`alpha-engine-config-I9918`) and has no model.

This module imports nothing it types. The readers import it, so a rule that needs a live
registry, the trading calendar or the whole store stays in the reader.

`MetricRecordRow` is not a subclass of `krepis.metrics.MetricRecord`: crucible's
producers write `metric_type` and `status` values outside the krepis vocabularies.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Annotated, Any, ClassVar, Final, Literal, get_args

from krepis.metrics import StatusLiteral
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

__all__ = [
    "ARM_RECIPE_REQUIRED_FIELDS",
    "ArenaCycleDocument",
    "ArmRecipeDocument",
    "ArtifactRef",
    "AttemptRow",
    "BoardCurrentDocument",
    "BoardCurrentHumanTouchDocument",
    "BoardCurrentRowDocument",
    "BoardDeclarationRow",
    "ChampionAttestation",
    "ClosingReadingClauseRow",
    "ChampionEvidence",
    "ChampionPointerDocument",
    "CloudTrailRecord",
    "CloudTrailSessionContext",
    "CloudTrailSessionIssuer",
    "CloudTrailUserIdentity",
    "ClosedPathRow",
    "ComponentRow",
    "ComponentsDocument",
    "CostSinkRow",
    "DeadlineRow",
    "DeclaredUniverseDocument",
    "DispatchRecordDocument",
    "EXPERIMENT_EVENT_ROW_ADAPTER",
    "FAULT_OUTCOME_VALUES",
    "EligibilityHoldEventRow",
    "ExperimentEventRow",
    "FaultRecordDocument",
    "FeatureRegistryDocument",
    "FireDrillDocument",
    "FireDrillScheduleDocument",
    "FireDrillScheduleReveal",
    "FeatureRow",
    "GitHubCommit",
    "GitHubCommitDetail",
    "GitHubCommitIdentity",
    "GitHubUser",
    "LlmCallRow",
    "LlmCallSiteRow",
    "LlmCallsiteRegistryDocument",
    "METRIC_STATUS_VALUES",
    "MetricRecordRow",
    "MoneyPathLink",
    "NegativeResultEventRow",
    "NoComparisonEventRow",
    "PhaseClosingReadingDocument",
    "PhaseLadderDocument",
    "PhaseLadderRow",
    "PredictionsFeedDocument",
    "PromotionEventRow",
    "RegistryDefaults",
    "RejectedRow",
    "ReleasePointerDocument",
    "ReleaseProvenanceDocument",
    "ReleaseRecordDocument",
    "ResourceRow",
    "RetirementEventRow",
    "RetirementLogRow",
    "ReviewDocument",
    "RunManifestV2",
    "RunTurnover",
    "SERVED_SESSION_MODES",
    "SESSION_ENVIRONMENT_VAR",
    "STAGING_ENVIRONMENT",
    "STAGING_SERVED_SESSION_MODES",
    "SessionModeLiteral",
    "SignalsRow",
    "TraderEvidenceDocument",
    "TraderPinRequestDocument",
    "TraderReleasePinDocument",
    "TrialRow",
    "served_session_modes",
]


class _Strict(BaseModel):
    """Forbids any key the model does not declare: such a key is an edit that did nothing."""

    model_config = ConfigDict(extra="forbid")


class SignalsRow(_Strict):
    """§9.2's five signal classes, always all five.

    A class the job legitimately does not emit is `null` — DECLARED, not
    omitted, because an omitted class is indistinguishable from a forgotten
    one. That is why every field is required and nullable rather than
    optional with a default: a default would let an omission read as a
    declaration.
    """

    execution: str | None
    cost: str | None
    resource: str | None
    lineage: str | None
    outcome: str | None


class DeadlineRow(_Strict):
    """The structured deadline `crucible.components.Deadline` is built from.

    Two anchors, exhaustively; a third is a design change visible in a diff,
    for the same reason the two page conditions are a closed set.
    """

    anchor: Literal["close_plus", "next_calendar_day_at", "next_open_plus"]
    #: WHICH trading days this row is due on. Required and closed: without it a weekly row is
    #: graded, and paged absent, on days it never runs. `schedule` is prose and nothing reads it.
    cadence: Literal["daily", "weekly"]
    offset_hours: float | None = None
    at: dt.time | None = None

    @model_validator(mode="after")
    def _the_anchor_carries_the_field_it_needs(self) -> DeadlineRow:
        if self.anchor in ("close_plus", "next_open_plus") and self.offset_hours is None:
            raise ValueError(f"a {self.anchor} deadline needs offset_hours")
        if self.anchor == "next_calendar_day_at" and self.at is None:
            raise ValueError("a next_calendar_day_at deadline needs `at`")
        return self


class ComponentRow(_Strict):
    """One CLI job's observability declaration.

    A component with no row is unobserved, not healthy: its absence cannot
    page (§4.6 reads `deadline` from this file), its logs have no declared
    location or retention, and the console has no surface to render it on.
    """

    description: str = Field(min_length=1)
    lifecycle: Literal["ACTIVE", "DISABLED", "RETIRED"] = "ACTIVE"
    signals: SignalsRow
    #: `<scheme>:<locator>`, see :data:`LOG_LOCATION_SCHEMES`. Derived from the row's own
    #: `dispatch` (:func:`derived_log_location`) and enforced by :class:`ComponentsDocument`,
    #: because the rule needs the row's name (`alpha-engine-config-I10971`).
    log_location: str = Field(min_length=1)
    #: CALENDAR days (a §4.12 exception): retention is an AWS property billed by calendar time.
    log_retention_days: Annotated[int, Field(ge=1)] | Literal["forever"]
    alert_channel: str = Field(min_length=1)
    console_surface: str = Field(min_length=1)
    artifact_retention: str = Field(min_length=1)
    #: Prose. `dispatch` below is the wiring.
    schedule: str | None
    #: WHO starts a scheduled row. Required and nullable: `null` asserts "on demand".
    dispatch: Literal["arc", "scheduler", "github-actions", "box-timer"] | None
    dispatch_workflow: str | None = None
    #: The systemd timer that starts a `box-timer` row.
    dispatch_unit: str | None = None
    #: WHAT would notice this component is missing. Required and not defaulted: coverage is
    #: declared, never assumed (`alpha-engine-config-I10970`).
    absence_watched_by: str = Field(min_length=1)
    deadline: DeadlineRow | None

    @model_validator(mode="after")
    def _a_scheduled_row_names_who_starts_it(self) -> ComponentRow:
        """Every scheduled row names its starter; no other row does.

        Otherwise a component can have a deadline and an absence watch while nothing starts it.
        """
        scheduled = self.schedule is not None
        if scheduled and self.dispatch is None:
            raise ValueError(
                "is scheduled but its dispatch is null. Something has to start it, "
                "and a row naming no starter is a job whose absence pages every "
                "cycle for work nobody was going to run."
            )
        if not scheduled and self.dispatch is not None:
            raise ValueError(
                f"is on-demand but declares dispatch {self.dispatch!r}; an "
                "unscheduled job is started by a person or another job, and naming "
                "a starter here would claim a cadence it does not have."
            )
        return self

    @model_validator(mode="after")
    def _an_on_demand_row_declares_no_deadline(self) -> ComponentRow:
        if self.schedule is None and self.deadline is not None:
            raise ValueError(
                "is on-demand but declares a deadline; its absence is not a fact "
                "about the system and the deadline would page for nothing."
            )
        return self


class RegistryDefaults(_Strict):
    """§4.6: exactly two page conditions, and one channel either reaches."""

    page_channel: str = Field(min_length=1)
    quiet_channel: str = Field(min_length=1)


#: The closed scheme vocabulary for `components.yaml`'s `log_location`
#: (`alpha-engine-config-I10971`).
#:
#: * `cloudwatch:` a CloudWatch Logs group, created at run time by the box shell.
#: * `github-actions:` a workflow in this repository. Its logs live in the Actions run.
LOG_LOCATION_SCHEMES: tuple[str, ...] = ("cloudwatch", "github-actions")

#: The one CloudWatch group every `dispatch: arc` row writes to: the box shell derives the
#: group from the dispatched job, `weekly`, and the arc runs its stages in that process.
ARC_LOG_GROUP = "/crucible/weekly"


def derived_log_location(
    name: str, dispatch: str | None, dispatch_workflow: str | None
) -> str | None:
    """The `log_location` a row's own `dispatch` forces, or ``None`` where it forces none.

    An on-demand row may run on a box or in a workflow and the registry does not say which,
    so only its grammar and its CloudWatch group name are checked.
    """
    if dispatch == "arc":
        return f"cloudwatch:{ARC_LOG_GROUP}"
    if dispatch == "scheduler":
        return f"cloudwatch:/crucible/{name}"
    if dispatch == "github-actions":
        if not dispatch_workflow:
            # Unreachable through `ComponentsDocument`. Raises instead of returning None, which
            # would make the caller skip the check for an incomplete declaration.
            raise ValueError(
                f"{name} declares dispatch 'github-actions' with no dispatch_workflow; "
                "its log location cannot be derived and must not be guessed."
            )
        return f"github-actions:{dispatch_workflow}"
    # `box-timer` derives nothing: the trader's units write to the box journal, and nothing
    # ships that to `/crucible/<job>` yet (`alpha-engine-config-I12353`).
    return None


class ComponentsDocument(_Strict):
    """`crucible/components.yaml`, whole.

    Read by this package AND, across the repo boundary, by
    `nous-ergon-ops/tests/crossrepo/test_crucible_dispatch_lockstep.py`, which
    is why it is a versioned artifact with a published schema rather than a
    private config file: the M0 contract discipline applies to every
    cross-repo artifact, and this is one.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"$id": "components_registry.v1"})

    version: Literal[1]
    defaults: RegistryDefaults
    components: dict[str, ComponentRow] = Field(min_length=1)

    @model_validator(mode="after")
    def _every_row_declares_the_log_location_its_dispatch_produces(self) -> ComponentsDocument:
        """`log_location` is derived from the row, never asserted by hand.

        The board and the console show it to an operator as the place to look
        (`alpha-engine-config-I10971`).
        """
        problems: list[str] = []
        for name, row in self.components.items():
            scheme, _, locator = row.log_location.partition(":")
            if scheme not in LOG_LOCATION_SCHEMES or not locator:
                problems.append(
                    f"{name}: log_location {row.log_location!r} is not "
                    f"'<scheme>:<locator>' with scheme in {list(LOG_LOCATION_SCHEMES)}"
                )
                continue
            expected = derived_log_location(name, row.dispatch, row.dispatch_workflow)
            if expected is not None:
                if row.log_location != expected:
                    problems.append(
                        f"{name}: dispatch {row.dispatch!r} puts its output in "
                        f"{expected!r}, and the row declares {row.log_location!r}"
                    )
                continue
            # On demand: the scheme is open, but a dispatched run always lands in the group the box
            # shell derives from the job name.
            if scheme == "cloudwatch" and locator != f"/crucible/{name}":
                problems.append(
                    f"{name}: an on-demand row dispatched to a box logs to "
                    f"'/crucible/{name}' (the box shell derives the group from the "
                    f"job name); the row declares {locator!r}"
                )
            if scheme == "github-actions" and not locator.endswith(".yml"):
                problems.append(
                    f"{name}: a github-actions log location names a workflow file "
                    f"in .github/workflows/; the row declares {locator!r}"
                )
        if problems:
            raise ValueError(
                "log_location must be what the row's own dispatch produces: " + "; ".join(problems)
            )
        return self


# ── The run manifest (`alpha-engine-config-I10045` row 1) ─────────────────

#: Jobs whose manifest the TRADER (`nousergon/crucible-trader`) writes under its own
#: identity through `crucible.runner.run_job`, so its sessions appear beside harness runs
#: on every surface that reads `run.json`. They are not in `crucible.cli.JOBS`: the harness
#: may not reach into the trader (plan §3). A trader job missing here cannot write its
#: manifest at all, and each needs a `crucible/components.yaml` row
#: (`tests/test_components_registry.py` checks both directions).
#:
#: * `trader.reconcile`: the daily broker reconciliation.
#: * `trader.smoke`: the trader's IB-paper smoke. Its `ok` manifest for a sha is what
#:   `crucible release.pin --target trader` requires (`alpha-engine-config-I10649`).
#: * `trader.kill_switch`: flattens or freezes the paper book, or releases the halt. Writes
#:   `crucible.keys.TRADER_KILL_SWITCH_KEY` and one event per fire.
#: * `trader.fire_drill`: the kill switch or hold-book safeguard fired on purpose against
#:   the paper book. `crucible.gate._clause_kill_switch_fire_drill_passed` grades it.
#: * `trader.session`: one session served on the M champion, recorded in
#:   `crucible.keys.TRADER_EVIDENCE_KEY` with its mode (:data:`SERVED_SESSION_MODES`).
TRADER_JOB_VALUES: tuple[str, ...] = (
    "trader.reconcile",
    "trader.smoke",
    "trader.kill_switch",
    "trader.fire_drill",
    "trader.session",
)

#: Jobs whose manifest a GitHub Actions WORKFLOW writes. `deploy` is not a
#: `crucible.cli.JOBS` entry because every runtime identity would then hold a subcommand it
#: must never run (see `crucible/deploy.py`). It still has a `crucible/components.yaml` row,
#: checked in both directions by `tests/test_components_registry.py`.
WORKFLOW_JOB_VALUES: tuple[str, ...] = ("deploy",)

#: Jobs that no longer exist. Nothing writes these names, but stored manifests carry them, and
#: `crucible.manifest.validate` must still accept those: a refused one drops out of
#: `crucible explain` and, if it wrote a champion pointer, stops the money-path chain.
RETIRED_JOB_VALUES: tuple[str, ...] = ("migrate.history",)


JOB_VALUES: tuple[str, ...] = (
    "data.daily",
    "data.weekly",
    "data.heal",
    "replay.full_universe",
    "experiment.new",
    "experiment.register",
    "experiment.run",
    "experiment.backfill",
    "experiment.retire",
    "experiment.grade",
    "serve.daily",
    "promote",
    "report",
    "explain",
    "holdout",
    "bench",
    *RETIRED_JOB_VALUES,
    "release.pin",
    "release.pin_request",
    "release.pin_apply",
    "release.lock",
    "smoke",
    "alerts.sweep",
    "heartbeat",
    "drift",
    "console",
    "board",
    *WORKFLOW_JOB_VALUES,
    "weekly",
    "gate",
    "gate.close",
    "report.morning",
    "fault.record",
    "fault.probe",
    "iac.conformance",
    "test.integration",
    "review.record",
    "acceptance.publish",
    *TRADER_JOB_VALUES,
)

#: The `attempts[].reason` vocabulary: `initial`, or one of
#: `crucible.manifest.TRANSIENT_RETRY_REASONS`. Restated because `crucible.manifest` imports
#: this module; `tests/test_manifest_schema.py` pins the two equal.
ATTEMPT_REASON_VALUES: tuple[str, ...] = (
    "initial",
    "spot_interruption",
    "provider_5xx",
    "provider_timeout",
    "s3_throttling",
)

#: The closed `fault_record.outcome` vocabulary (plan §10.7, `alpha-engine-config-I10327`).
#:
#: * `induced`: the fault fired and the job FAILED. The only kind whose `run_id` excuses
#:   that failed manifest from `arc_runs_ok` and `replays_ok`.
#: * `absorbed`: the fault fired and the declared retry handled it, so the manifest reads
#:   `ok`. `bus_key` is forbidden: a page would mean the retry did not work.
#: * `unreachable`: the state cannot be entered, shown by an executed probe per closed path.
#:   It names no `run_id`, so it can excuse nothing.
FAULT_OUTCOME_VALUES: tuple[str, ...] = ("induced", "absorbed", "unreachable")

#: `metricRecord.status` is the krepis vocabulary plus these, which only crucible's own
#: producers write. Add a value to whichever half is its source, never to a third list.
_METRIC_STATUS_EXTRAS: tuple[str, ...] = (
    "OK",
    "FAIL",
    "BREACH",
    "unservable",
    "bootstrap",
    "unmeasurable",
    "measured",
    "decided",
    "held",
    "UNREPORTED",
)
METRIC_STATUS_VALUES: tuple[str, ...] = get_args(StatusLiteral) + _METRIC_STATUS_EXTRAS

_ISO_DATE_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
_UTC_TIMESTAMP_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?Z$"
_GIT_SHA_PATTERN = r"^[0-9a-f]{40}$"
_SHA256_PATTERN = r"^[0-9a-f]{64}$"
#: The all-zero `code_sha` is refused here as well as by `crucible.runner.resolve_code_sha`
#: (`alpha-engine-config-I10454`). Not a `pattern`, because pydantic-core's regex engine has
#: no look-around; a validator enforces it and the published schema mirrors it as `not`.
_PLACEHOLDER_GIT_SHA = "0" * 40

IsoDate = Annotated[str, Field(pattern=_ISO_DATE_PATTERN, json_schema_extra={"format": "date"})]
UtcTimestamp = Annotated[
    str,
    Field(
        pattern=_UTC_TIMESTAMP_PATTERN,
        description="RFC 3339, UTC, `Z` suffix. A local-time timestamp in an "
        "artifact keyed by trading day is a date bug waiting to happen.",
    ),
]
GitSha = Annotated[str, Field(pattern=_GIT_SHA_PATTERN)]
Sha256 = Annotated[str, Field(pattern=_SHA256_PATTERN)]


class ArtifactRef(_Strict):
    """§9.2 class 4: one artifact a job read or wrote, content-hashed.

    A store key rather than a URI, so the same manifest is portable between
    the S3 and local-dir store backends; `schema_version` is required
    because an un-versioned cross-module artifact is the M0 contract
    violation.
    """

    key: str = Field(
        min_length=1,
        description=(
            "Store key, not a URI. The store backend (S3 or local dir) resolves it, so the same "
            "manifest is portable between them."
        ),
    )
    sha256: Sha256
    schema_version: str = Field(
        min_length=1,
        description=(
            "The version the artifact was read or written under. Required — an un-versioned "
            "cross-module artifact is the M0 contract violation."
        ),
    )


def _money_path_link_json_schema_extra(schema: dict[str, object]) -> None:
    """Mirrors :meth:`MoneyPathLink._genesis_is_the_only_linkless_record` into ``allOf``."""
    schema["allOf"] = [
        {
            "description": (
                "Record 0 is the genesis: it has no predecessor, so `prev_sha256` and "
                "`prev_run_id` are both null."
            ),
            "if": {"properties": {"index": {"const": 0}}, "required": ["index"]},
            "then": {
                "properties": {"prev_sha256": {"type": "null"}, "prev_run_id": {"type": "null"}}
            },
        },
        {
            "description": (
                "Every record after the genesis names its predecessor: `prev_sha256` and "
                "`prev_run_id` are both present. A linkless record at index > 0 is an "
                "unverifiable hop, which is the whole thing the chain exists to exclude."
            ),
            "if": {
                "properties": {"index": {"minimum": 1}},
                "required": ["index"],
            },
            "then": {
                "properties": {
                    "prev_sha256": {"type": "string"},
                    "prev_run_id": {"type": "string"},
                },
                "required": ["prev_sha256", "prev_run_id"],
            },
        },
    ]


class MoneyPathLink(_Strict):
    """One record's place in the money-path hash chain (plan §9.5, added
    2026-09-10; `alpha-engine-config-I10414`).

    Present on a run manifest **exactly when** that run wrote at least one
    money-path artifact — the champion pointers, the champion serving feed,
    and the sealed holdout plus its unseal records
    (`crucible.manifest.MONEY_PATH_PREDICATES`). Absent from every other
    manifest, the same "omitted entirely rather than written as null" shape
    `discriminator` and `now_override_utc` use: a field present on every
    manifest would make "this run is not on the money path" and "this run's
    link was dropped" the same document.

    **`prev_sha256` is the digest of the predecessor manifest's STORED
    BYTES**, computed by the writer with `crucible.store.sha256_hex` over
    exactly what `Store.get_bytes` returns for the predecessor's key — never
    a backend version token. `nous-ergon-ops-I1145` is the incident: an
    S3 ETag written into a field named `sha256` agreed with every local test
    (where the ETag happened to be an MD5 of the whole body) and was wrong
    the moment the object was multipart-uploaded. `Store.etag` exists and its
    own docstring calls itself "an opaque version token"; a chain built on
    one verifies the backend's bookkeeping, not the history.

    **What this does and does not prove.** It proves that the money-path
    history now in the store is the history that was written, record by
    record: mutating any record breaks its successor's link, and overwriting
    a record in place (a manifest key is `runs/{job}/{day}/run.json`, so a
    rerun overwrites) breaks it too, which is the point. It does NOT prove
    that the chain's own head or tail was not truncated — that needs a signed
    or externally anchored chain, which plan §9.5's written delta names as a
    phase-6-or-later decision rather than an omission.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_money_path_link_json_schema_extra,
    )

    index: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "This record's position in the money-path chain, from 0. Contiguous by "
                "construction: `crucible.explain.verify_money_path_chain` fails on a gap, "
                "because a missing index is a removed record and a chain that renumbered "
                "around one would report the deletion as health."
            ),
        ),
    ]
    prev_sha256: Sha256 | None = Field(
        description=(
            "sha256 of the PREDECESSOR manifest's stored bytes — what `Store.get_bytes` "
            "returns for its key, hashed with `crucible.store.sha256_hex`. NEVER a backend "
            "version token: `Store.etag` is documented as opaque, and an ETag in a field "
            "named sha256 passed every local test and was wrong on S3 "
            "(nous-ergon-ops-I1145). Null only at `index` 0, the genesis record."
        )
    )
    prev_run_id: str | None = Field(
        pattern=r"^[0-9A-HJKMNP-TV-Z]{26}$",
        description=(
            "The predecessor's `run_id`, carried alongside the digest so a break names a "
            "RUN an operator can go read, not only a hex string. Null only at `index` 0."
        ),
    )
    money_path_writes: list[str] = Field(
        min_length=1,
        description=(
            "The money-path store keys THIS run wrote, sorted. Never empty: a link on a "
            "manifest that wrote nothing on the money path would put a record in the chain "
            "with nothing to attest to, and the chain's membership rule "
            "(`crucible.manifest.money_path_writes`) would no longer be derivable from the "
            "manifests themselves."
        ),
    )

    @model_validator(mode="after")
    def _genesis_is_the_only_linkless_record(self) -> MoneyPathLink:
        """A predecessor is absent exactly at index 0.

        A later record without one is an unverifiable hop, and a genesis record with one claims a
        link the chain does not contain. Mirrored by :func:`_money_path_link_json_schema_extra`.
        """
        linked = self.prev_sha256 is not None
        named = self.prev_run_id is not None
        if linked != named:
            raise ValueError(
                f"prev_sha256={self.prev_sha256!r} and prev_run_id={self.prev_run_id!r} "
                "disagree about whether this record has a predecessor. Both are present "
                "or both are null; one alone is half a link."
            )
        if self.index == 0 and linked:
            raise ValueError(
                f"index is 0 — the genesis record — but it names predecessor "
                f"{self.prev_run_id!r}. A genesis that claims a predecessor the chain "
                "does not contain verifies against nothing while reading as verified."
            )
        if self.index > 0 and not linked:
            raise ValueError(
                f"index is {self.index} but `prev_sha256` is null. Only the genesis "
                "record has no predecessor; a linkless record anywhere else is an "
                "unverifiable hop, which is exactly what the chain exists to exclude."
            )
        return self


class LlmCallRow(_Strict):
    """§9.2 class 2: one logical LLM call.

    `model_requested`/`model_served` are separate because a routed call that
    silently served a different model is the failure this field exists to
    make visible (principle 8: never a provider model id at the call site,
    always a capability class or registry group). `route_degraded` and
    `fallback_used` are both required booleans and are separate facts —
    resolve-time versus call-time — because on the router-edge route the
    fallback chain is walked by the proxy AFTER resolution, so a route can
    resolve healthy while the call is actually served by a fallback
    (`alpha-engine-config-I9969`, `I10006`).
    """

    callsite_id: str = Field(
        min_length=1,
        description=(
            "Key into LLM_CALLSITE_REGISTRY. Registry coverage of v2 call sites is 100%, and that "
            "is a test."
        ),
    )
    model_requested: str = Field(
        min_length=1,
        description=(
            "What the caller asked the router for — a capability class or registry group, never a "
            "provider model id (principle 8)."
        ),
    )
    model_served: str = Field(
        min_length=1,
        description=(
            "What the router actually served. Required and separate from `model_requested`: a "
            "routed call that silently served a different model is the failure this field exists "
            "to make visible."
        ),
    )
    route_degraded: bool = Field(
        description=(
            "Whether RESOLUTION had already fallen past the group's primary entry when this call "
            "was routed (model-router-policy R12: serving from a fallback is an alert, not a log "
            "line). Required and boolean, so a fallback-served call is distinguishable from a "
            "primary-served one in the durable record rather than only in a log; `false` is an "
            "assertion that the primary served, never an absence. Added by I9969 WITHOUT a version "
            "bump, unlike `run_mode`: the field is on `llmCall`, `crucible.llm.call` is the only "
            "writer of one, and it could not complete a call at all before this change (the "
            "registry it admits against is empty and the spec it resolved came from an SSM path "
            "that does not exist) — so no manifest in the store carries an `llm_calls` row this "
            "could retroactively invalidate."
        )
    )
    #: `null` is the router reporting no deployment, which is an answer, so the key is required
    #: (`alpha-engine-config-I10006`).
    fallback_used: bool = Field(
        description=(
            "Whether a fallback entry in the group's chain actually SERVED this call — the "
            "call-time fact, from `krepis.llm.LLMResult.fallback_used`. Distinct from "
            "`route_degraded`, which is the resolve-time fact about the route object: on the "
            "router-edge route the chain is walked by the proxy AFTER resolution, so resolution "
            "can report a healthy route while the proxy serves from a fallback, and "
            "`route_degraded` alone would then read `false` beside a call the primary never "
            "answered. Both are recorded because they answer different questions and neither can "
            "be derived from the other; a run whose arm was served by a fallback and whose "
            "manifest says the primary served is a run that grades a model nobody selected. Added "
            "by I10006 WITHOUT a version bump, on the same reasoning `route_degraded` records: the "
            "field is on `llmCall`, `crucible.llm.call` is its only writer, and "
            "`crucible/llm_callsites.yaml` still declares `callsites: {}` so the door has never "
            "completed a call — no manifest in the store carries an `llm_calls` row this could "
            "retroactively invalidate."
        )
    )
    served_deployment: str | None = Field(
        description=(
            "The deployment name the router reported for this call — `{group}-{mid}` on the router "
            "edge, the upstream model id elsewhere — from "
            "`krepis.llm.LLMResult.served_deployment`. `null` when the route reported none, which "
            "is an absence of the router's own answer and is NOT the same as an absent field. "
            "Recorded beside `model_served` rather than folded into it: `model_served` is the "
            "resolved upstream id price cards key on, and two deployments can share one upstream "
            "model, so the comparison that decides `fallback_used` happens at the deployment layer "
            "and an artifact reader cannot reconstruct it from `model_served` alone (krepis, "
            "I9995). Added by I10006 without a version bump, same reasoning as `fallback_used`."
        )
    )
    tokens_in: Annotated[int, Field(ge=0)]
    tokens_out: Annotated[int, Field(ge=0)]
    cache_read: Annotated[int, Field(ge=0)]
    cache_write: Annotated[int, Field(ge=0)]
    usd: Annotated[float, Field(ge=0)]
    #: Which registered arm this call was made for; `null` asserts that no arm was in scope.
    #: Only `crucible.runner.RunContext.record_llm_call` writes it, from the arm set by
    #: `RunContext.scoring_arm`. LLM spend per arm needs it, because two arms can share a call
    #: site (`alpha-engine-config-I9920`).
    arm_id: str | None = Field(
        description=(
            "The registered arm id this call was made on behalf of, or null when the call is "
            "not attributable to one. Required so an unclassified call is a declared null, not "
            "an absent key indistinguishable from a producer that never learned this field "
            "existed."
        )
    )


class ResourceRow(_Strict):
    """§9.2 class 3. Present on every manifest including laptop runs, where
    `spot` is false and `instance_type` is `local`."""

    instance_type: str = Field(
        min_length=1, description="EC2 instance type, `lambda`, or `local` for a laptop run."
    )
    spot: bool
    #: Required because spot-to-on-demand fallback is a counted metric.
    escalated_to_on_demand: bool = Field(
        description=(
            "I5727: spot-to-on-demand fallback emits a COUNTABLE metric. Required, so a fleet-wide "
            "escalation rate is always computable rather than sampled from whichever runs happened "
            "to annotate it."
        )
    )
    interruptions: Annotated[int, Field(ge=0)]
    mem_peak_mb: Annotated[float, Field(ge=0)]
    disk_free_mb: Annotated[float, Field(ge=0)]


class RejectedRow(_Strict):
    """Rejections WITH REASON, never a bare count — a count with no reason
    cannot be acted on, and is how 901 of 903 tickers silently failed a
    liquidity gate for months."""

    reason: str = Field(min_length=1, max_length=200)
    count: Annotated[int, Field(ge=1)]


class AttemptRow(_Strict):
    """§11 risk 2: one attempt this run made, including the declared
    transient-class retry. A run that executed once records one attempt, so a
    retried run cannot be mistaken for a clean first-attempt run."""

    n: Annotated[int, Field(ge=1)]
    reason: Literal[ATTEMPT_REASON_VALUES] = Field(
        description=(
            "Why THIS attempt happened. `initial` for the first; otherwise the declared transient "
            "class that caused the retry. The class grows only by PR with the failure named."
        )
    )  # type: ignore[valid-type]


class MetricRecordRow(BaseModel):
    """§9.2 class 5. Shaped like `krepis.metrics.MetricRecord`, and open on extra fields so a
    newer producer still validates, but strict about the two that make a number readable.

    Its own model because crucible writes `metric_type` values that krepis's does not allow.
    """

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "description": (
                "MetricRecord-shaped. Open (`additionalProperties: true`) to match "
                "krepis.metrics.MetricRecord's forward-compat contract, but the required core and "
                "the two constrained fields below are enforced here."
            )
        },
    )

    name: str = Field(min_length=1)
    module: str = Field(min_length=1)
    metric_type: str = Field(min_length=1)
    value: float | None = None
    #: Required whenever `value` is set (validator below): a number with no declared unit was
    #: once emitted as a ratio and consumed as raw shares.
    unit: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Required whenever `value` is set — see the dependency below. A numeric field with no "
            "declared unit is the defect that emitted avg_volume_20d as a ratio and consumed it as "
            "raw shares."
        ),
    )
    n_floor: Annotated[int, Field(ge=0)]
    status: Literal[METRIC_STATUS_VALUES] = Field(  # type: ignore[valid-type]
        description=(
            "Closed set (I9757, defect #3): a run's own `status` above is `ok`/`failed` by schema "
            "so a third state cannot be spelled there, but §2 row 4 ('no degraded-SUCCEEDED') is a "
            "claim about every level a human reads, and a metric nested inside an `ok` manifest is "
            "one of them — `migrate.history --allow-missing` once wrote "
            "`DEGRADED_BY_OPERATOR_CONSENT` here, inside a manifest whose own `status` said `ok`, "
            "which reintroduces exactly the third state the top-level enum exists to forbid. "
            "Enumerated rather than left open: `OK`/`FAIL`/`BREACH` are the coverage-and-ceiling "
            "vocabulary shared by `crucible.data`, `crucible.alerts`, `crucible.deploy`, "
            "`crucible.slots.cycle` and `crucible.track_c`; "
            "`unservable`/`bootstrap`/`unmeasurable`/`measured`/`decided`/`held` are "
            "`nousergon_lib.arena.engine`'s own champion/challenger decision vocabulary, forwarded "
            "verbatim by `crucible.promote`'s `pointer_moved` metric rather than re-encoded into a "
            "second vocabulary that could drift from the first. `GREEN`/`WATCH`/`RED` and the four "
            "`N/A-*` states are `krepis.metrics.StatusLiteral` — the vocabulary "
            "`krepis.metrics.derive_status` returns and `MetricRecord` carries — forwarded "
            "verbatim by `crucible.report`'s five attribution rows for the same reason the arena's "
            "vocabulary is: re-encoding them into a second set is how two spellings of one state "
            "drift apart. They were MISSING when the enum was closed, because the audit that built "
            "it read the call sites that existed on that branch and `crucible.report` was on "
            "another one: two PRs green apart and red together, which is what `main` looked like "
            "for eleven minutes on 2026-09-01. `tests/test_manifest_schema.py` now derives the "
            "requirement from `typing.get_args(StatusLiteral)` rather than restating it. A "
            "producer needing a value outside this set grows the enum by PR, with the new state "
            "named here, same discipline as `TRANSIENT_CLASSIFIERS` — never by writing a word this "
            "schema does not know and letting `additionalProperties` wave it through. `UNREPORTED` "
            "is `crucible.drift`'s no-value status (`Band.status`, plan §10 component 5): a drift "
            "row whose input history has not settled yet renders `UNREPORTED` with its reason, "
            "never a green, and `crucible.console.classify` already counts a metric in that state "
            "toward the transparency gap. Added 2026-09-05 when the first arc to reach `drift` "
            "(weekly@2026-08-07) showed the row could not be filed at all — the word was in the "
            "console's vocabulary and not in this one."
        )
    )
    status_reason: str = Field(
        min_length=1, description="One operator-readable sentence, never generic."
    )
    source_path: str = Field(min_length=1)
    last_updated_utc: UtcTimestamp
    #: §4.12: an integer count of TRADING days (21/63/126/252). Absent when the metric has no
    #: forward horizon.
    horizon_trading_days: Annotated[int, Field(ge=1)] | None = Field(
        default=None,
        description=(
            "§4.12: a horizon is an INTEGER COUNT OF TRADING DAYS — 21 / 63 / 126 / 252. There is "
            "no string form, so `1 month` cannot be expressed and fails validation. Absent when "
            "the metric has no forward horizon."
        ),
    )

    @model_validator(mode="after")
    def _unit_required_when_value_present(self) -> MetricRecordRow:
        if self.value is not None and not self.unit:
            raise ValueError(
                f"{self.name!r} sets value={self.value!r} with no unit. A numeric "
                "value with no declared unit is not a measurement a consumer can "
                "safely render or compare."
            )
        return self


# ── alpha-engine-config-I10682: the cost-sink row ──────────────────────────


class CostSinkRow(BaseModel):
    """One row of `krepis.cost_sink.S3JsonlCostSink`'s JSONL, which `crucible.llm` reconciles
    against the LLM spend on the run manifest (`alpha-engine-config-I10682`).

    `extra="allow"` because krepis writes it. `cost_usd` stays `Any` because the reader must
    refuse a row with no numeric cost, and pydantic's `float` would turn a `bool` into one.
    """

    model_config = ConfigDict(extra="allow")

    cost_usd: Any = None


def _run_manifest_v2_json_schema_extra(schema: dict[str, object]) -> None:
    """Sets `run_manifest.v2.json`'s metadata and mirrors the model's validators into it.

    A consumer with no Python import gets the same rules. The validators are the source of
    truth and this is the only copy, so change the two together.
    """
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/nousergon/crucible/schemas/run_manifest.v2.json"
    schema["title"] = "Crucible run manifest, v2"
    schema["description"] = (
        "The record every job writes at runs/{job}/{trading_day}/run.json. This "
        "schema is the enforcement surface for the plan's central guarantee (§4.2): "
        "a run is `ok` or it is `failed`; there is no third state, and it is "
        "excluded here rather than by policy. It is also the observability contract "
        "(§9.2): one document carries all five signal classes — execution, "
        "cost/tokens, resource, data lineage, and outcome vs baseline — under one "
        "run_id. v2 adds one REQUIRED field, `run_mode`, and is otherwise "
        "byte-for-byte v1's contract. v1 declared `additionalProperties: false` and "
        "no live/replay field, so no producer could say whether a run was a live "
        "Saturday or a replay of a historical one, and phase 2's exit gate (plan §6 "
        "row 2 / §6.1) was permanently UNMEASURABLE — I9918. It "
        "is a NEW VERSION rather than a v1 addition because a required field added "
        "to v1 would retroactively invalidate every manifest already in the store: "
        "`run_manifest.v1.json` stays in this package, frozen, and every object "
        "written under it stays readable at its own declared version. Nothing "
        "backfills those objects — a manufactured `run_mode` on a run nobody "
        "observed is exactly the false liveness claim this field exists to prevent."
    )
    schema["allOf"] = [
        {
            "description": (
                "A failed run states why. Enforced in the schema so no writer can omit it."
            ),
            "if": {"properties": {"status": {"const": "failed"}}, "required": ["status"]},
            "then": {"properties": {"reason": {"minLength": 1}}},
        },
        {
            "description": (
                "An ok run has nothing to explain; a non-empty reason on success is a "
                "degraded-SUCCEEDED in disguise."
            ),
            "if": {"properties": {"status": {"const": "ok"}}, "required": ["status"]},
            "then": {"properties": {"reason": {"const": ""}}},
        },
        # See `RunManifestV2._code_sha_is_not_the_placeholder`.
        {
            "description": (
                "code_sha is never the all-zero placeholder: it validates the same pattern "
                "as a real commit sha and answers nothing. Mirrors "
                "`RunManifestV2._code_sha_is_not_the_placeholder`, which pydantic-core's lack "
                "of regex look-around keeps out of `code_sha`'s own `pattern`."
            ),
            "not": {"properties": {"code_sha": {"const": "0" * 40}}, "required": ["code_sha"]},
        },
    ]


class RunTurnover(_Strict):
    """The book turnover a run that MOVES a book traded, against its budget.

    `alpha-engine-config-I13305`. Carried only by a job that trades or
    simulates a book (`trader.session`); absent for every other job. The
    staging soak gate (nous-ergon-ops `scripts/promote_soak_gate.py`) grades
    `breached` alone and reads a missing block as unknown, never as green.
    """

    value: float = Field(
        ge=0.0,
        description=(
            "One-way turnover the session traded, as a fraction of the book's notional: half "
            "the L1 distance between the book held into the session and the book it ended on."
        ),
    )
    budget: float = Field(
        ge=0.0,
        description=(
            "The turnover the session was allowed: the construction's effective daily cap "
            "(the configured budget scaled by the conviction gate, raised only by the movement "
            "the other constraints force, such as an exit from an ineligible name)."
        ),
    )
    breached: bool = Field(
        description=(
            "True when `value` exceeds `budget` beyond solver tolerance. Computed by "
            "`RunContext.record_turnover`, never passed in, so it cannot disagree with the two "
            "numbers beside it."
        ),
    )


class RunManifestV2(_Strict):
    """`run_manifest.v2`: the record every job writes at `runs/{job}/{trading_day}/run.json`
    (plan §4.2, §9.2).

    `crucible.manifest.validate` and `read_manifest` check a document against this model;
    readers still get the plain `dict`. A v1 document is checked against the frozen v1 schema
    instead, because a field required here would invalidate every v1 manifest in the store.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_run_manifest_v2_json_schema_extra,
    )

    schema_version: Literal["run_manifest.v2"] = Field(
        description=(
            "Version of THIS schema. A consumer that cannot read the version refuses the document "
            "rather than guessing."
        )
    )
    run_id: str = Field(
        pattern=r"^[0-9A-HJKMNP-TV-Z]{26}$",
        description=(
            "The correlation identity (§9.2). Appears on every log line, alert, cost row and S3 "
            "object's metadata for this run. ULID: lexically sortable by creation time."
        ),
    )
    job: Literal[JOB_VALUES] = Field(  # type: ignore[valid-type]
        description=(
            "The CLI job that produced this manifest. Closed set: a job absent from "
            "crucible/components.yaml has no declared log location, alert channel or retention, "
            "and is therefore unobserved."
        )
    )
    #: Required and deliberately without a default, which would let a replay read as a live run
    #: (`alpha-engine-config-I9918`). Set from the invocation, never derived from the dates.
    run_mode: Literal["live", "replay"] = Field(
        description=(
            "Whether this run was a LIVE execution or a REPLAY of a historical trading day. "
            "REQUIRED, closed vocabulary, and deliberately NO DEFAULT: a default is what makes a "
            "replay indistinguishable from a live run the first time a producer forgets to set it, "
            "so absence is a schema violation rather than a silent `live`. The value comes from "
            "the INVOCATION — `crucible --run-mode` or $CRUCIBLE_RUN_MODE, resolved by "
            "`crucible.runmode.resolve_run_mode`, which refuses when neither says. It is NEVER "
            "derived from `trading_day` or `calendar_date`: plan §6.1 replays past Saturdays on an "
            "accelerated schedule, so a date-derived reading would call exactly those replays "
            "live, which is the `green on replays` failure phase 2's clause list was withheld for "
            "(I9918). Read by `crucible.gate._clause_live_saturdays_first_attempt_ok`."
        )
    )
    #: THE KEY (§4.12). Never the wall-clock date.
    trading_day: IsoDate = Field(
        description=(
            "THE KEY (§4.12). An NYSE trading day from krepis.trading_calendar. A run launched on "
            "a non-trading day binds to the last completed trading day — a Saturday weekly run is "
            "keyed to Friday's close. Never the wall-clock date."
        )
    )
    #: Present only for a job that writes more than one manifest per `job` and `trading_day`
    #: (`alpha-engine-config-I9781`).
    discriminator: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]{1,64}$",
        description=(
            "Present only for a job that legitimately writes more than one manifest for the same "
            "`job`+`trading_day` — the slot letter (u/r/m/s) for "
            "`experiment.run`/`experiment.grade`, or the firing's own `calendar_date` for "
            "`alerts.sweep`, which runs every calendar day and can therefore fire more than once "
            "against one trading day. Absent for every other job. Never encodes a fact `job` or "
            "`trading_day` already carries (I9781); see `crucible.manifest.manifest_key`."
        ),
    )
    #: Present only when the run reasoned from an operator-supplied instant instead of the
    #: wall clock (`alpha-engine-config-I10125`).
    now_override_utc: UtcTimestamp | None = Field(
        default=None,
        description=(
            "I10125: present only when the run's own evaluation logic "
            "reasoned from an OPERATOR-OVERRIDDEN instant rather than the real wall clock at "
            "`started`/`finished`. Today only `alerts.sweep --now` sets it, to sweep a historical "
            "trading day's catch-up and ceiling windows without landing inside "
            "`crucible.gate._clause_pages_within_ceiling`'s live grading window, which is "
            "anchored to the real wall clock and unaffected by this field. Absent for every "
            "natural run — never encodes a fact `started`/`finished` already carry, and its "
            "presence is what makes a hand-chosen historical sweep structurally distinguishable "
            "from one that actually happened live."
        ),
    )
    #: Present only when the process was installed from a release's hash-locked wheelhouse
    #: (`alpha-engine-config-I10812`).
    wheelhouse_digest: Sha256 | None = Field(
        default=None,
        description=(
            "I10812: the digest of the hash-locked wheelhouse this process was installed from "
            "(release.v4 `wheelhouse.digest`), so a run names the dependency set it executed "
            "against and not only its code. Present on every run a dispatched box installs "
            "offline from `releases/{release_sha}/wheelhouse/`; absent for a laptop or CI run, "
            "which installed from no wheelhouse and so has no digest to name."
        ),
    )
    #: The release manifest digest this run executed under. Absent where no release pointer is
    #: followed (`alpha-engine-config-I12517`).
    release_manifest: Sha256 | None = Field(
        default=None,
        description=(
            "I12517: the `release_manifest.v1` digest this run executed under, as the box read it "
            "from `releases/env/{env}/current` at job start. It binds the run to one release, so "
            "promote.yml's soak gate (nous-ergon-ops `scripts/promote_soak_gate.py`) can count "
            "this run toward that digest. Absent where no release pointer is followed (a laptop, "
            "CI, or a box not yet bootstrapped from a manifest); the soak gate counts such a run "
            "as unknown, never as green."
        ),
    )
    #: Present only on a run that moves a book, `trader.session` (`alpha-engine-config-I13305`).
    turnover: RunTurnover | None = Field(
        default=None,
        description=(
            "I13305: the turnover this run traded against its budget, present only on a run "
            "that moves a book (`trader.session`), recorded through "
            "`RunContext.record_turnover`. The staging soak gate grades `breached`; a book-moving "
            "run without this block reads as unknown there, never as green."
        ),
    )
    #: Present only when this run's LLM routing was deliberately redirected to a fault-injection
    #: capability class (`alpha-engine-config-I10343`).
    fault_capability_class: str | None = Field(
        default=None,
        pattern=r"^[a-z][a-z0-9_]{0,63}$",
        description=(
            "I10343: present only when an operator deliberately redirected this run's LLM "
            "routing to a capability class contracted NEVER to serve, to induce plan §10.7 "
            "fault 3 (the router returns an error) against the real dispatched path. Set from "
            "`crucible fault.probe --fault-capability-class`, never by a job body, and only "
            "ever one of `crucible.llm.FAULT_INJECTION_CAPABILITY_CLASSES`. Absent for every "
            "natural run — its presence is what makes an ARRANGED transport failure "
            "structurally distinguishable from a real one, which a fault record naming this "
            "manifest as `induced` evidence depends on."
        ),
    )
    #: Wall-clock date of execution, for PROVENANCE ONLY. Never a key, and never an input to a
    #: promotion, retirement, freshness or grading decision.
    calendar_date: IsoDate = Field(
        description=(
            "Wall-clock date the run actually executed on, recorded for provenance ONLY. Never "
            "used as a key, never an input to a promotion, retirement, freshness or grading "
            "decision."
        )
    )
    #: Exhaustive: there is no `partial`, `skipped`, `degraded` or `unknown`.
    status: Literal["ok", "failed"] = Field(
        description=(
            "Exhaustive. `ok` means a complete manifest with every output written; `failed` means "
            "the run did not produce its deliverable and pages. There is deliberately no "
            "`partial`, `skipped`, `degraded` or `unknown` — the v1 system's `cycle_verdict: "
            "unknown` (I9729) and its 32-of-33 no-op skip flags (I9721) are unrepresentable here."
        )
    )
    #: Empty when `ok`, a specific cause when `failed`: `_status_and_reason_agree`.
    reason: str = Field(
        max_length=2000,
        description=(
            "Mandatory. Empty string when `status` is `ok`; a specific, operator-readable cause "
            "when `failed` — the conditional below forbids an empty reason on a failure, because a "
            "failure with no cause is indistinguishable from every other failure."
        ),
    )
    started: UtcTimestamp
    #: Written in the runner's `finally`, so it is present even when the job raised.
    finished: UtcTimestamp = Field(
        description=(
            "Written in the runner's `finally` block, so it is present even when the job raised."
        )
    )
    #: A producer that cannot measure this must raise, not write the all-zero placeholder
    #: (`alpha-engine-config-I10454`).
    code_sha: GitSha = Field(
        description=(
            "Commit sha of the crucible tree that ran. Half of `explain`'s answer to 'why did it "
            "do that'. The all-zero placeholder is refused: a producer that cannot measure this "
            "for real must not write it."
        )
    )
    release_sha: GitSha = Field(
        description=(
            "Sha of the immutable release artifact this process was installed from. Differs from "
            "code_sha only when running from a working tree, where it is the same value."
        )
    )
    #: Required for deterministic jobs too: without it a replay diff cannot be attributed.
    seed: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "The RNG seed. Required, including for jobs that are deterministic today: an "
                "unrecorded seed makes a replay diff unattributable."
            ),
        ),
    ]
    inputs: list[ArtifactRef] = Field(
        description=(
            "§9.2 class 4, upstream half. Every artifact read, content-hashed, with the schema "
            "version it was read under. An empty list is legal and means the job read nothing."
        )
    )
    outputs: list[ArtifactRef] = Field(
        description=(
            "§9.2 class 4, downstream half. Content hashes are what make a rerun idempotent: "
            "identical bytes are a no-op."
        )
    )
    rows_in: Annotated[int, Field(ge=0)]
    rows_out: Annotated[int, Field(ge=0)]
    rows_rejected: list[RejectedRow] = Field(
        description=(
            "Rejections WITH REASON, never a bare count. A count with no reason cannot be acted "
            "on, and is how 901 of 903 tickers silently failed a liquidity gate for months."
        )
    )
    #: Must be >= the sum of `llm_calls[].usd`, which the runner asserts.
    cost_usd: Annotated[
        float,
        Field(
            ge=0,
            description=(
                "Total spend attributable to this run: LLM plus metered infrastructure. Must be >= "
                "the sum of llm_calls[].usd; the runner asserts that, since a schema cannot."
            ),
        ),
    ]
    #: Empty for every non-research job: only research may call an LLM.
    llm_calls: list[LlmCallRow] = Field(
        description=(
            "§9.2 class 2. One entry per logical call. Empty for every non-research job — LLM "
            "access is confined to research by standing rule, and an empty list is the evidence of "
            "that, not an absence of instrumentation."
        )
    )
    resource: ResourceRow = Field(
        description=(
            "§9.2 class 3. Present on every manifest including laptop runs, where `spot` is false "
            "and the instance type is `local`."
        )
    )
    metrics: list[MetricRecordRow] = Field(
        description=(
            "§9.2 class 5. MetricRecord-shaped (krepis.metrics.MetricRecord), permissive on extra "
            "fields for forward compatibility with a newer producer, but strict about the two that "
            "make a number readable: `unit` whenever `value` is set, and `horizon_trading_days` as "
            "an integer count of TRADING days."
        )
    )
    #: Never empty: a run that executed once records one attempt.
    attempts: list[AttemptRow] = Field(
        min_length=1,
        description=(
            "§11 risk 2. Every attempt this run made, including the transient-class retry. Never "
            "empty: a run that executed once records one attempt, so a retried run cannot be "
            "mistaken for a clean first-attempt run."
        ),
    )
    #: Present exactly when this run wrote a money-path artifact
    #: (`alpha-engine-config-I10414`).
    money_path_link: MoneyPathLink | None = Field(
        default=None,
        description=(
            "I10414 / plan §9.5: this run's record in the money-path hash chain. Present "
            "exactly when the run wrote at least one money-path artifact — the champion "
            "pointers, the champion serving feed, the sealed holdout and its unseal records "
            "(`crucible.manifest.MONEY_PATH_PREDICATES`) — and absent otherwise, so "
            "`not on the money path` and `link dropped` are not the same document. Written "
            "by `crucible.manifest.write_manifest`, the single writer; verified by "
            "`crucible.explain.verify_money_path_chain`, which reports a break as "
            "`status: failed` naming the record index and both digests, never as a warning."
        ),
    )

    @model_validator(mode="after")
    def _status_and_reason_agree(self) -> RunManifestV2:
        """A failed run states why, and an ok run has nothing to explain (plan §4.2).

        Mirrored into the schema's `allOf` by `_run_manifest_v2_json_schema_extra`, and
        `tests/test_manifest_schema.py` checks the committed schema refuses the same documents.
        """
        if self.status == "failed" and self.reason == "":
            raise ValueError(
                "status is `failed` but `reason` is empty. A failed run states why; "
                "an empty reason is indistinguishable from every other failure."
            )
        if self.status == "ok" and self.reason != "":
            raise ValueError(
                f"status is `ok` but reason={self.reason!r}, not empty. An ok run "
                "has nothing to explain, and a non-empty reason on success is a "
                "degraded-SUCCEEDED in disguise."
            )
        return self

    @model_validator(mode="after")
    def _the_link_attests_only_to_keys_this_run_wrote(self) -> RunManifestV2:
        """A chain record attests only to artifacts its own run produced
        (`alpha-engine-config-I10414`).

        The other direction, that a money-path write must carry a link, is checked over the whole
        store by `crucible.explain.verify_money_path_chain`: a stripped link is invisible to the
        document it was stripped from.
        """
        if self.money_path_link is None:
            return self
        written = {output.key for output in self.outputs}
        orphans = sorted(set(self.money_path_link.money_path_writes) - written)
        if orphans:
            raise ValueError(
                f"money_path_link.money_path_writes names {orphans}, which this run does "
                f"not list among its outputs ({sorted(written)}). A chain record that "
                "attests to an artifact its run did not write is a claim about somebody "
                "else's bytes."
            )
        return self

    @model_validator(mode="after")
    def _code_sha_is_not_the_placeholder(self) -> RunManifestV2:
        """The all-zero sha matches `code_sha`'s pattern and answers nothing.

        See :data:`_PLACEHOLDER_GIT_SHA`; mirrored into the published schema's `not`.
        """
        if self.code_sha == _PLACEHOLDER_GIT_SHA:
            raise ValueError(
                f"code_sha is the all-zero placeholder ({_PLACEHOLDER_GIT_SHA!r}). It "
                "validates the same pattern as a real commit sha and answers nothing — "
                "half of `explain`'s answer to 'why did it do that' would be silently "
                "absent. A producer that cannot measure code_sha for real must refuse to "
                "write a manifest at all (see `crucible.runner.resolve_code_sha`), never "
                "substitute this value."
            )
        return self


# ── The arm register ───────────────────────────────────────────────────────

#: §9.1 pre-registration. Restated from `crucible.slots.arms.REQUIRED_ARM_FIELDS`, which
#: imports this module; `tests/test_public_surface.py` pins the two equal.
ARM_RECIPE_REQUIRED_FIELDS: tuple[str, ...] = ("name", "slot", "ranker", "params", "registered_at")


class ArmRecipeDocument(_Strict):
    """One filed U/R arm recipe, `arms/{slot}/{name}.yaml`.

    Normative source: `champion-challenger-policy.md` §3, §3.1, §4; plan
    §4.4; §9.1 pre-registration. `crucible.slots.arms._parse` used to build
    this by hand: a missing field raised a `KeyError` on the field it forgot
    to check for, not the one that was actually missing, and an unknown
    top-level key registered cleanly and did nothing — the same silent-typo
    failure `alpha-engine-config-I9944` named for `components.yaml`.

    Three checks stay in the READER rather than moving onto this model,
    because each needs something a document-shape model cannot carry:

    * `ranker` naming a real ranking callable — checked against
      `crucible.slots.rankers.get_ranker`'s live registry, and raised as
      `KeyError` (`"unknown ranker"`), a distinct failure mode from a
      malformed document.
    * `params.llm_callsite` naming a registered LLM call site — checked
      against `crucible.llm.LLM_CALLSITE_REGISTRY`, imported lazily because
      it is a heavy module with one caller.
    * `registered_at` naming an actual NYSE trading day — asserted on
      `ArmSpec.__post_init__` via `crucible.calendar.assert_trading_day`,
      which needs the trading calendar rather than the document alone. It is
      a validity check against an external oracle, not a rule relating this
      document's fields to each other, so it is not the kind of cross-field
      rule binding constraint 3 asks to move onto the model.

    `params` is required and non-empty, matching the reader's existing
    falsy-field check (`not document.get("params")`) exactly: this PR types
    the boundary, it does not decide whether a ranker with zero parameters
    should be legal — that is a separate, un-filed question about the
    reader's own semantics.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"$id": "arm_recipe.v1"})

    #: Defaulted, because recipes filed before the contract had a version omit the key.
    schema_version: Literal["arm_recipe.v1"] = Field(
        default="arm_recipe.v1",
        description="Version of THIS schema. Defaulted for recipes filed before this "
        "boundary existed; a future incompatible version makes this field required.",
    )
    name: str = Field(min_length=1, description="the arm's name, unique within its slot")
    slot: str = Field(min_length=1, description="the slot this recipe belongs to (u/r/m/s)")
    ranker: str = Field(
        min_length=1,
        description="the ranking callable's registered name; existence is checked at "
        "load time against the live ranker registry, not by this schema",
    )
    params: dict[str, Any] = Field(
        description="the ranker's own open argument mapping, hashed as-is into the "
        "arm's spec (`ArmSpec.spec`). Membership of this KEY is closed by the "
        "top-level vocabulary; its CONTENTS are an open mapping. Required and "
        "non-empty, matching the reader's existing behaviour."
    )
    registered_at: IsoDate = Field(
        description="the NYSE trading day the arm's out-of-sample clock starts on. "
        "Every ladder rung is counted in trading weeks from this date; validity as "
        "an actual session is asserted at construction (`crucible.calendar."
        "assert_trading_day`), not by this schema."
    )
    supersedes: str | None = Field(
        default=None, description="the arm id this recipe replaces, if any (§3.1 lineage)"
    )
    control: bool = Field(
        default=False,
        description="whether this is a control arm. Filed recipes normally leave this "
        "false; the harness sets it on the two control arms it generates itself "
        "(`crucible.slots.arms.control_specs`).",
    )
    control_kind: str | None = Field(default=None, description="the control's kind, if any")
    bootstrap: bool = Field(
        default=False, description="whether this arm bootstraps its own promotion, per policy"
    )
    promotion_source: str = Field(
        default="",
        description="where this recipe was promoted from, for provenance only — "
        "never hashed into the spec (`ArmSpec.spec` excludes it, per §3.1)",
    )
    notes: str = Field(
        default="",
        description="a free-text clarifying comment, provenance only, never hashed "
        "into the spec — an edited note must not orphan the arm's score series",
    )

    @model_validator(mode="before")
    @classmethod
    def _the_five_pre_registration_fields_are_present(cls, data: object) -> object:
        """§9.1: an arm declares slot, recipe and registration date before its first score.

        A `mode="before"` check so one message names every missing field, and so `params: {}` is
        refused the same way as no `params`.
        """
        if not isinstance(data, dict):
            return data
        missing = [f for f in ARM_RECIPE_REQUIRED_FIELDS if not data.get(f)]
        if missing:
            raise ValueError(
                f"arm recipe is missing required field(s) {missing}. §9.1 "
                "pre-registration: an arm declares its slot, recipe and registration date "
                "before its first score, and a recipe that leaves one blank produces a "
                "verdict that cannot answer for itself. Note that `metric`, `horizon` and "
                "`benchmark` are deliberately NOT arm fields — they are the SLOT's, so "
                "every arm is scored on the same axis (policy §4)."
            )
        return data


# ── The arena cycle artifact ───────────────────────────────────────────────


class ArenaCycleDocument(BaseModel):
    """The `arena_cycle` artifact, read back with typed top-level fields
    (`champion-challenger-policy.md` §11).

    `extra` is allowed because the contract is `nousergon_lib`'s own schema, which
    `crucible.arena_io.validate_arena_cycle` checks on every read and write. The nested parts
    stay `dict` so that this is not a second copy of the library's shapes.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: int = Field(description="the library contract's own version, currently 1")
    slot: str = Field(min_length=1)
    slot_kind: str = Field(min_length=1)
    benchmark: str = Field(
        min_length=1,
        description="the population an arm is graded against, e.g. 'population'",
    )
    as_of: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="the trading day this cycle was scored as of",
    )
    scored_arms: list[str] = Field(default_factory=list)
    active_arms: list[str] = Field(default_factory=list)
    ladders: list[dict[str, Any]] = Field(
        default_factory=list,
        description="per-arm score ladders; shape owned and validated by the library schema",
    )
    ranking: dict[str, Any] | None = Field(
        default=None, description="the Condorcet ranking, if the cycle produced one"
    )
    decision: dict[str, Any] = Field(description="the pointer decision for this cycle")
    retirements: list[dict[str, Any]] = Field(default_factory=list)


# ── The LLM call-site registry ─────────────────────────────────────────────


class LlmCallSiteRow(_Strict):
    """One row of ``callsites:`` in `llm_callsites.yaml` (plan §4.8)."""

    purpose: str = Field(min_length=1, description="what this call site asks a model for")
    capability_class: str = Field(
        min_length=1,
        description="the router GROUP or capability class asked for — never a provider "
        "model id, a base url or an SDK client (principle 8). Membership against the "
        "live router+allowlist union is checked at load time, not by this schema, because "
        "the router's own groups are not knowable from this document alone.",
    )
    max_usd_per_call: float = Field(gt=0, description="this site's own ceiling, under the cap")
    owner: str = Field(min_length=1, description="the module that holds the call")
    # alpha-engine-config-I12312: the LLM traces arc.
    trace_capture: Literal["hash_only", "off"] = Field(
        description="what this call site's `llm_trace.v1` row may retain once the trace "
        "sink is deployed (llm-platform-policy § Call trace record). "
        "REQUIRED, with no default: krepis traces at `full` the moment a sink environment "
        "appears unless the call site declares otherwise, and a v2 prompt carries vendor "
        "market data. `full` is deliberately not admitted — adding it is a schema edit that "
        "names the licensing basis, never a row edit."
    )
    trace_capture_reason: str = Field(
        min_length=1, description="why this call site's trace_capture is what it is"
    )


class LlmCallsiteRegistryDocument(_Strict):
    """``llm_callsites.yaml`` (plan §4.8).

    `crucible.llm` also checks each capability class and group against `krepis.router`'s live
    tier groups, which a document model cannot know.
    """

    schema_version: Literal["llm_callsite_registry.v1"] = Field(
        description="Version of THIS schema. The real file already declares it "
        "(unlike the arm recipe boundary, this is not a migration default)."
    )
    capability_classes: list[str] = Field(
        description="the allowlist `crucible.llm.call` admits against, beyond the router's "
        "bare tiers. An empty registry still declares this key, as `[]` — its absence is a "
        "broken build, not an empty allowlist."
    )
    callsites: dict[str, LlmCallSiteRow] = Field(
        description="every LLM call site this package can reach a model from, by id. "
        "Empty is the correct state before any LLM arm exists, and is written `{}`."
    )

    @model_validator(mode="after")
    def _capability_classes_are_non_empty_strings(self) -> LlmCallsiteRegistryDocument:
        bad = [c for c in self.capability_classes if not isinstance(c, str) or not c]
        if bad:
            raise ValueError(
                f"`capability_classes` must be a list of non-empty strings; found {bad!r}"
            )
        return self


# ── The release pointer and provenance ─────────────────────────────────────


class ReleasePointerDocument(_Strict):
    """`releases/current` (:data:`crucible.release.POINTER_KEY`), the one mutable object of the
    release layout (plan §4.11).

    For strict reads only. `crucible.deploy._record` reads the pointer without this model,
    because it must turn a corrupt pointer into a `failed` manifest and never raise
    (`alpha-engine-config-I9945`).
    """

    model_config = ConfigDict(extra="forbid")

    sha: GitSha = Field(
        description="The release this pointer serves. Content-addresses "
        "releases/{sha}/ -- everything else about the pointed build (the wheel, "
        "release.json, provenance) is looked up from this alone."
    )
    target: Literal["current", "trader"] = Field(
        description="Which of the two pointers this document is — `crucible.release."
        "PIN_TARGETS`, restated as a closed set rather than a bare `str` because a "
        "third target is a design change, the same reason `RunManifestV2.job` is closed."
    )
    pinned_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$",
        description="UTC instant this pointer was written, for provenance only.",
    )


class TraderReleasePinDocument(_Strict):
    """`trader/release_pin` (:data:`crucible.keys.TRADER_PIN_KEY`), the trader's own release
    pointer (plan §4.11, `alpha-engine-config-I10649`).

    Its own model because a trader pin moves only on a passing `trader.smoke` for its sha
    (`crucible.release.pin_trader`), so the pin carries that evidence: the smoke run, its
    status and its manifest key. `smoke_status` is `Literal["ok"]` and `smoke_manifest_key`
    must parse as a `trader.smoke` key, so a pin cannot cite another job's run.
    """

    model_config = ConfigDict(extra="forbid")

    sha: GitSha = Field(description="The release the trader installs at session start.")
    target: Literal["trader"] = Field(
        description="Always `trader`: this document lives only at `trader/release_pin`."
    )
    pinned_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$",
        description="UTC instant the pin was written.",
    )
    smoke_run_id: str = Field(
        min_length=1,
        description="`run_id` of the `trader.smoke` manifest this pin was gated on.",
    )
    smoke_status: Literal["ok"] = Field(
        description="That manifest's status. Only `ok` is ever written; see the class docstring."
    )
    smoke_manifest_key: str = Field(
        description="Store key of that manifest: "
        "`runs/trader.smoke/{day}/{discriminator}/run.json`."
    )

    @model_validator(mode="after")
    def _smoke_manifest_is_a_trader_smoke_run(self) -> TraderReleasePinDocument:
        from crucible.keys import parse_manifest_key  # noqa: PLC0415 - keys stays import-light

        parsed = parse_manifest_key(self.smoke_manifest_key)
        if parsed is None or parsed[0] != "trader.smoke":
            raise ValueError(
                f"smoke_manifest_key {self.smoke_manifest_key!r} is not a `trader.smoke` "
                "run-manifest key; a trader pin cites the trader's own smoke or nothing"
            )
        return self


class TraderPinRequestDocument(_Strict):
    """`trader/pin_request.json` (:data:`crucible.keys.TRADER_PIN_REQUEST_KEY`): a request to
    move the trader's pin, never read as a pin (`alpha-engine-config-I11545`).

    `crucible release.pin_apply` reads it and tries `crucible.release.pin_trader`, which
    still needs the off-market window and a passing `trader.smoke`.

    A request is done when the pin names ``sha``, and STALE when the pin no longer names
    ``from_sha``: applying it then would undo somebody's later move. ``from_sha`` is ``None``
    when nothing had been pinned yet.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["trader_pin_request.v1"]
    sha: GitSha = Field(description="The release the trader should be pinned to.")
    from_sha: GitSha | None = Field(
        description="`trader/release_pin`'s sha when the request was written; null if unset."
    )
    requested_by: str = Field(min_length=1, description="Who queued it (the dispatching actor).")
    requested_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$",
        description="UTC instant the request was written.",
    )
    run_url: str | None = Field(
        description="The workflow run that wrote it; null when written outside Actions."
    )


#: How long after its sealed instant a drill may fire and still match the seal
#: (`alpha-engine-config-I10761`). The operator fires by hand; ten minutes admits a slow
#: gateway connect and no more.
FIRE_DRILL_SEAL_TOLERANCE_SECONDS = 600

#: The one commitment scheme a `fire_drill_schedule.v1` document may name.
FIRE_DRILL_COMMITMENT_SCHEME = "sha256(fire_instant || nonce)"

_FIRE_INSTANT_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$"
_NONCE_PATTERN = r"^[0-9a-f]{64}$"
_SCHEDULE_ID_PATTERN = r"^[0-9a-f]{32}$"


def fire_drill_commitment(fire_instant: str, nonce: str) -> str:
    """`sha256(fire_instant || nonce)`, hex: the one implementation of the seal.

    ``fire_instant`` is `YYYY-MM-DDTHH:MM:SSZ` in UTC and ``nonce`` is 64 lowercase hex
    characters, UTF-8 encoded and joined with no separator. The nonce hides the instant: a
    session has only about 23,400 seconds, so a hash of the instant alone could be guessed.
    The sealer in crucible-trader and the gate both call this.
    """
    import hashlib  # noqa: PLC0415 - models stays import-light

    return hashlib.sha256(f"{fire_instant}{nonce}".encode()).hexdigest()


class FireDrillScheduleDocument(_Strict):
    """`fire_drill_schedule.v1`: a drill SEALED before it fires
    (`crucible.keys.trader_fire_drill_schedule_key`, `alpha-engine-config-I10761`).

    It holds a commitment to the fire instant, never the instant or the nonce, which the
    trader's session identity cannot read. No field records when the seal was written,
    because a writer controls every field; the gate reads the object's store-set write time.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["fire_drill_schedule.v1"]
    schedule_id: str = Field(pattern=_SCHEDULE_ID_PATTERN)
    window_start: IsoDate
    window_end: IsoDate
    commitment_scheme: Literal["sha256(fire_instant || nonce)"]
    commitment: Sha256

    @model_validator(mode="after")
    def _window_is_ordered(self) -> FireDrillScheduleDocument:
        if self.window_end < self.window_start:
            raise ValueError(f"window {self.window_start}..{self.window_end} ends before it starts")
        return self


class FireDrillScheduleReveal(_Strict):
    """What an unannounced drill reveals after firing: its schedule, the sealed instant and the
    nonce that opens the commitment (`alpha-engine-config-I10761`).
    """

    model_config = ConfigDict(extra="forbid")

    schedule_id: str = Field(pattern=_SCHEDULE_ID_PATTERN)
    window_start: IsoDate
    window_end: IsoDate
    fire_instant: str = Field(pattern=_FIRE_INSTANT_PATTERN)
    nonce: str = Field(pattern=_NONCE_PATTERN)


class FireDrillDocument(_Strict):
    """`fire_drill.v1`, at `trader/fire_drills/{trading_day}/{run_id}.json`, written by the
    TRADER's `trader.fire_drill` run (`alpha-engine-config-I10650`, plan §9.5).

    `passed` is the producer's own verdict and is never trusted alone: the gate re-derives it
    with :meth:`evidence_passed`.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["fire_drill.v1"]
    kind: Literal["kill_switch_flatten", "kill_switch_freeze", "hold_book"]
    announced: bool = Field(
        description="Self-reported by whoever fired the drill. `false` is a CLAIM the gate "
        "honours only with a verified `schedule` reveal."
    )
    run_id: str = Field(min_length=1)
    trading_day: IsoDate
    account: str = Field(min_length=1)
    mode: Literal["flatten", "freeze", "hold"]
    fired_at: str = Field(min_length=1)
    settled_at: str | None
    settle_seconds: float | None
    bound_seconds: float = Field(gt=0)
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    orders_accepted_after_fire: list[dict[str, Any]]
    hold_decision: str | None
    passed: bool
    schedule: FireDrillScheduleReveal | None = Field(
        default=None,
        description="The reveal of the sealed schedule this drill fired under. "
        "Required for the drill to count as unannounced; "
        "refused on an announced drill, which was never sealed.",
    )

    @model_validator(mode="after")
    def _an_announced_drill_reveals_no_seal(self) -> FireDrillDocument:
        if self.announced and self.schedule is not None:
            raise ValueError(
                "an announced drill carries a `schedule` reveal; a sealed schedule exists only "
                "to make an UNANNOUNCED claim checkable, so the two together contradict"
            )
        return self

    def evidence_passed(self) -> bool:
        """Whether the evidence fields, not the `passed` flag, say the drill passed."""
        return (
            self.passed
            and self.settled_at is not None
            and self.settle_seconds is not None
            and self.settle_seconds <= self.bound_seconds
            and not self.orders_accepted_after_fire
        )


class WheelhouseWheel(_Strict):
    """One dependency wheel in a release's wheelhouse."""

    filename: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._+!-]*\.whl$",
        description="The wheel's object name under releases/{sha}/wheelhouse/. No path "
        "separator: the box interpolates it into a local path.",
    )
    sha256: Sha256 = Field(description="The wheel's own hash, over the bytes published.")


class WheelhouseManifestDocument(_Strict):
    """The `wheelhouse` object of a release.v4 `release.json` (I10812).

    Validated whole on construction: the digest must be the one
    `crucible.wheelhouse.wheelhouse_digest` computes from the wheels and the
    lock hash, and the wheels are sorted and unique, so two records describing
    the same wheelhouse are byte-identical (`assert_immutable_write`).
    """

    lock_filename: Literal["requirements.lock.txt"] = Field(
        description="The `uv export` lock, with hashes, at "
        "releases/{sha}/wheelhouse/requirements.lock.txt. A literal so a record cannot "
        "point the box's `-r` at another object."
    )
    lock_sha256: Sha256 = Field(description="The lock file's own hash.")
    extras: list[Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$")]] = Field(
        description="The crucible extras the lock was exported with, and the box installs "
        "the crucible wheel with. Read from pyproject.toml at build time."
    )
    platform: str = Field(
        min_length=1,
        description="What the wheels were resolved for: the box's OS image, architecture "
        "and interpreter tag.",
    )
    wheels: list[WheelhouseWheel] = Field(
        min_length=1,
        description="Every dependency wheel, sorted by filename. Excludes the crucible "
        "wheel itself, which the record names in wheel_filename/wheel_sha256.",
    )
    digest: Sha256 = Field(
        description="sha256 over sha256sum-format lines for every wheel (sorted) then the "
        "lock. The value a run manifest records as wheelhouse_digest."
    )

    @model_validator(mode="after")
    def _digest_and_order_hold(self) -> WheelhouseManifestDocument:
        from crucible.wheelhouse import wheelhouse_digest  # noqa: PLC0415 - leaf module

        names = [w.filename for w in self.wheels]
        if names != sorted(names) or len(set(names)) != len(names):
            raise ValueError("wheelhouse.wheels must be sorted by filename and unique")
        if self.extras != sorted(set(self.extras)):
            raise ValueError("wheelhouse.extras must be sorted and unique")
        expected = wheelhouse_digest(self.lock_sha256, [w.model_dump() for w in self.wheels])
        if self.digest != expected:
            raise ValueError(
                f"wheelhouse.digest is {self.digest}, but its wheels and lock hash to "
                f"{expected}. A digest that does not describe its own manifest makes every "
                "run manifest that records it name a dependency set nobody installed."
            )
        return self


class ReleaseRecordDocument(_Strict):
    """`release.json` (release.v4), at `releases/{sha}/release.json` (plan §4.11).

    `crucible.release.ReleaseRecord` validates its own payload against this model. Nothing
    here may differ between two builds of one commit, because
    `crucible.release.assert_immutable_write` compares bytes (`alpha-engine-config-I9786`).
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://github.com/nousergon/crucible/schemas/release.v4.json",
            "title": "Crucible release identity, v4",
            "description": (
                "What release.json carries at releases/{sha}/release.json. "
                "Deterministic across every rebuild of the same commit "
                "(I9786) -- nothing in this document can differ "
                "between two builds of the same sha, which is what makes "
                "assert_immutable_write's byte comparison a correctness check rather "
                "than a false-alarm generator. v3 replaces v2 (I9908): "
                "adds wheel_filename, the PEP-440-legal name the wheel was actually "
                "published under. Every release published before I9908 was named "
                "crucible-{sha}-py3-none-any.whl, which pip refuses outright (a 40-hex "
                "git sha is not a PEP 440 version) -- no wheel this pipeline ever "
                "published was installable. v3's wheel_filename lets a bash bootstrap on "
                "a spot box download the exact object by name without reimplementing "
                "crucible.release.wheel_filename_for's version derivation. "
                "v4 replaces v3 (I10812): adds wheelhouse, the hash-locked dependency set "
                "a box installs offline from releases/{sha}/wheelhouse/ with no index access. "
                "A v3 release carries none, and a box refuses it rather than resolving from "
                "PyPI. "
                "additionalProperties: false because a field a reader does not "
                "understand is a field the producer expected it to act on."
            ),
        },
    )

    schema_version: Literal["release.v4"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    sha: GitSha = Field(
        description="The commit this release is built from. Content-addresses the release prefix."
    )
    lockfile_sha256: Sha256 = Field(
        description="The resolved dependency tree's hash. The wheel does not pin its "
        "own transitive tree, so two wheels from one commit against two lockfiles are "
        "two different artifacts, and only this says which."
    )
    wheel_sha256: Sha256 = Field(
        description="The wheel's own hash, checked against the bytes actually uploaded "
        "by both the publisher and the smoke."
    )
    wheel_filename: str = Field(
        pattern=r"^crucible-.+-py3-none-any\.whl$",
        description="The exact object name the wheel is published under, at "
        "releases/{sha}/{wheel_filename}. PEP-440-legal "
        "(crucible-{version}-py3-none-any.whl), so pip can install it by name -- "
        "unlike every release published before I9908, which pip "
        "refused under both the download name and the store's own filename.",
    )
    python_requires: str = Field(
        min_length=1, description="The interpreter constraint this wheel was built against."
    )
    wheelhouse: WheelhouseManifestDocument = Field(
        description="Every dependency wheel this release installs, for the box platform, "
        "with the lock pinning them by hash. Required: a release without one cannot be "
        "installed without an index, and I10812 removed index access from the box."
    )
    extra: dict[str, Any] = Field(
        description="Reserved for future identity-bearing fields. Empty on every "
        "release today -- anything that would vary per run belongs in "
        "release_provenance.v1, not here."
    )


class ReleaseRecordV3Document(_Strict):
    """`release.json` as published before the wheelhouse existed. READ only.

    Keeps older releases readable for rollback (`alpha-engine-config-I10812`). A box refuses
    to install one.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://github.com/nousergon/crucible/schemas/release.v3.json",
            "title": "Crucible release identity, v3",
            "description": (
                "What release.json carries at releases/{sha}/release.json. "
                "Deterministic across every rebuild of the same commit "
                "(I9786) -- nothing in this document can differ "
                "between two builds of the same sha, which is what makes "
                "assert_immutable_write's byte comparison a correctness check rather "
                "than a false-alarm generator. v3 replaces v2 (I9908): "
                "adds wheel_filename, the PEP-440-legal name the wheel was actually "
                "published under. Every release published before I9908 was named "
                "crucible-{sha}-py3-none-any.whl, which pip refuses outright (a 40-hex "
                "git sha is not a PEP 440 version) -- no wheel this pipeline ever "
                "published was installable. v3's wheel_filename lets a bash bootstrap on "
                "a spot box download the exact object by name without reimplementing "
                "crucible.release.wheel_filename_for's version derivation. "
                "additionalProperties: false because a field a reader does not "
                "understand is a field the producer expected it to act on."
            ),
        },
    )

    schema_version: Literal["release.v3"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    sha: GitSha = Field(
        description="The commit this release is built from. Content-addresses the release prefix."
    )
    lockfile_sha256: Sha256 = Field(
        description="The resolved dependency tree's hash. The wheel does not pin its "
        "own transitive tree, so two wheels from one commit against two lockfiles are "
        "two different artifacts, and only this says which."
    )
    wheel_sha256: Sha256 = Field(
        description="The wheel's own hash, checked against the bytes actually uploaded "
        "by both the publisher and the smoke."
    )
    wheel_filename: str = Field(
        pattern=r"^crucible-.+-py3-none-any\.whl$",
        description="The exact object name the wheel is published under, at "
        "releases/{sha}/{wheel_filename}. PEP-440-legal "
        "(crucible-{version}-py3-none-any.whl), so pip can install it by name -- "
        "unlike every release published before I9908, which pip "
        "refused under both the download name and the store's own filename.",
    )
    python_requires: str = Field(
        min_length=1, description="The interpreter constraint this wheel was built against."
    )
    extra: dict[str, Any] = Field(
        description="Reserved for future identity-bearing fields. Empty on every "
        "release today -- anything that would vary per run belongs in "
        "release_provenance.v1, not here."
    )


class ReleaseProvenanceDocument(_Strict):
    """`releases/{sha}/provenance/{run_id}-{run_attempt}.json` (plan §4.11).

    A second attempt for a published sha is its own record. Two writes naming the SAME
    attempt with different bytes are refused (`alpha-engine-config-I9817`).
    """

    # No issue numbers in these descriptions: they reach `model_json_schema()`, which
    # `tests/test_no_stale_tracker_literals.py` scans.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://github.com/nousergon/crucible/schemas/release_provenance.v1.json",
            "title": "Crucible release provenance, v1",
            "description": (
                "One publish ATTEMPT for a release, at "
                "releases/{sha}/provenance/{run_id}-{run_attempt}.json. Split out of "
                "release.json by I9786: these three fields move on "
                "every rebuild of the same commit, so keeping them in the immutable "
                "identity record made a re-run of an unchanged commit an unconditional "
                "ReleaseImmutabilityError. Immutable-checked only WITHIN one attempt's "
                "own key: a second, distinct run_id/run_attempt for an "
                "already-published sha is EXPECTED to differ here and is written as "
                "its own durable record; two writes naming the SAME run_id/run_attempt "
                "with differing bytes are refused."
            ),
        },
    )

    schema_version: Literal["release_provenance.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    sha: GitSha = Field(
        description="The commit this attempt built. Must match the release.json this "
        "attempt accompanies."
    )
    run_id: str = Field(
        min_length=1,
        description="The CI run that produced this attempt (GitHub's GITHUB_RUN_ID). "
        "Part of this document's own key.",
    )
    run_attempt: str = Field(
        min_length=1,
        description="Distinguishes a 're-run failed jobs' retry that reuses the same "
        "run_id. Part of this document's own key.",
    )
    # `deploy.yml` fills this from repository metadata, not from the build instant
    # (`alpha-engine-config-I9817`).
    built_at: UtcTimestamp = Field(
        description="When this attempt ran. Gotcha (I9786): sourced from "
        "github.event.repository.updated_at in deploy.yml, which is repository "
        "metadata, not the build instant -- deploy.yml should source this from "
        "github.run_started_at instead."
    )
    workflow_run_url: str = Field(
        description="The specific workflow run this attempt is. Different on every "
        "attempt by construction."
    )
    test_summary: str = Field(
        description="The foundation-test line this attempt printed. Free text; not "
        "parsed by anything downstream."
    )


# ── The champion pointer ───────────────────────────────────────────────────


class ChampionEvidence(BaseModel):
    """`evidence` on the champion pointer — why this arm, plan §3/§9.1.

    Deliberately NOT `_Strict`: the published schema's `evidence` object
    carries no `additionalProperties: false`, because "a decision's evidence
    is slot-specific" (schema description) — an operator-revert evidence
    blob and an evidence-promotion blob share none of these named fields.
    `extra="allow"` matches that open shape exactly; forbidding extras here
    would refuse every operator-revert pointer ever written.
    """

    model_config = ConfigDict(extra="allow")

    incumbent: str | None = None
    status: str | None = None
    reason: str | None = None
    moved: bool | None = None
    paired_dates: Annotated[int, Field(ge=0)] | None = None
    window_start: str | None = None
    window_end: str | None = None
    mean_diff: float | None = None
    confidence_sequence: dict[str, Any] | None = None
    promote_min_weeks: Annotated[int, Field(ge=1)] | None = None
    #: The slot's serving evidence bar, from `nousergon_lib.arena.engine.ArenaConfig`. Optional
    #: because pointers written before the field existed and operator reverts carry none, never
    #: because a promotion may omit it (`alpha-engine-config-I10547`).
    promote_evidence: Literal["anytime_valid", "point"] | None = None
    #: WHO the promoted arm had to beat, from the same config. Pointers without it were decided
    #: against the incumbent alone (`alpha-engine-config#11849`).
    promote_against: Literal["incumbent", "every_arm"] | None = None
    paired_dates_required: Annotated[int, Field(ge=1)] | None = None
    operator: str | None = None
    eligible_arms: list[str] | None = None


class ChampionAttestation(_Strict):
    """The contamination attestation, plan §9.1. Mandatory in EFFECT for the
    S slot (the reader refuses an S champion whose status is not PASS) and
    null elsewhere — not `required` at the top level because a null
    attestation on U/R/M is correct, and the refusal belongs to the reader,
    which can see which slot it is reading.
    """

    kind: Literal["pit_parity"]
    status: Literal["PASS", "FAIL", "PARTIAL", "UNKNOWN"]
    key: str | None = None
    reason: str | None = None


def _champion_pointer_json_schema_extra(schema: dict[str, object]) -> None:
    """Sets `champion_pointer.v1.json`'s metadata and mirrors the placeholder-sha refusal into
    its `not`, as :func:`_run_manifest_v2_json_schema_extra` does.
    """
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/nousergon/crucible/schemas/champion_pointer.v1.json"
    schema["title"] = "Crucible champion pointer, v1"
    schema["description"] = (
        "The single artifact coupling the harness to the trader (plan §3). "
        "Written at champions/{slot}/current.json by `crucible promote`, read "
        "by the trader before it sizes anything. Versioned because a second "
        "implementation of the trader must be able to consume it from this "
        "document alone; additionalProperties: false because a field this "
        "reader does not understand is a field the producer expected it to "
        "act on."
    )
    schema["not"] = {
        "description": (
            "code_sha is never the all-zero placeholder: it validates the same "
            "pattern as a real commit sha and answers nothing. Mirrors "
            "`ChampionPointerDocument._code_sha_is_not_the_placeholder`."
        ),
        "properties": {"code_sha": {"const": "0" * 40}},
        "required": ["code_sha"],
    }


class ChampionPointerDocument(_Strict):
    """`champions/{slot}/current.json`, the contract the trader reads
    (plan §3/§4.4/§9.1, `champion-challenger-policy.md` §11).

    `crucible.champion.ChampionPointer.from_dict` validates against it.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_champion_pointer_json_schema_extra,
    )

    schema_version: Literal["champion_pointer.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    slot: Literal["u", "r", "m", "s"] = Field(
        description="Which decision this pointer governs. Closed set: the four slots "
        "of champion-challenger-policy.md §2."
    )
    arm_id: str = Field(
        min_length=1,
        description="The serving arm. Its id encodes its own spec hash (policy §3.1), "
        "so an edited recipe cannot reuse it and the trader can always tell which "
        "recipe it is running.",
    )
    as_of: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="The NYSE trading day whose cycle produced this decision (§4.12). "
        "Never a wall-clock date.",
    )
    decided_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$",
        description="UTC instant the pointer was written, for provenance only.",
    )
    run_id: str = Field(
        pattern=r"^[0-9A-HJKMNP-TV-Z]{26}$",
        description="The run that wrote this pointer. Correlates the decision with "
        "its manifest, its logs and its cost row (§9.2).",
    )
    # Refuses the all-zero placeholder, see `_code_sha_is_not_the_placeholder` below.
    code_sha: GitSha = Field(
        description="The commit that decided. A producer that cannot measure it "
        "for real refuses to write a pointer at all, rather than substituting "
        "the all-zero placeholder."
    )
    promotion_source: Literal["evidence", "operator_bootstrap", "bootstrap"] = Field(
        description="How this pointer came to be. `evidence` = the anytime-valid "
        "sequence supported the lead; `operator_bootstrap` = a human placed it; "
        "`bootstrap` = the engine's §9.1 cold start. Carried so that a pointer which "
        "has never moved on evidence renders as the finding it is (policy §11) "
        "rather than as a stable system."
    )
    manifest_key: str = Field(
        min_length=1,
        description="The run manifest of the job that wrote this pointer. The reader "
        "re-derives that run's status from it and refuses a champion produced by a "
        "run that did not finish `ok`.",
    )
    evidence: ChampionEvidence = Field(
        description="Why this arm. For an evidence promotion: the incumbent it "
        "passed, the paired window it passed on, and the confidence-sequence bound. "
        "For an operator revert: who reverted and why. Free-form beyond the named "
        "fields because a decision's evidence is slot-specific, but never empty -- "
        "an unexplained pointer cannot be reviewed (principles.md §2.1)."
    )
    attestation: ChampionAttestation | None = Field(
        default=None,
        description="The contamination attestation (plan §9.1). Mandatory in EFFECT "
        "for the S slot -- the reader refuses an S champion whose status is not PASS "
        "-- and null elsewhere. Not `required` in the schema because a null "
        "attestation on U/R/M is correct; the refusal is on the reader, where it can "
        "see which slot it is reading.",
    )

    @model_validator(mode="after")
    def _code_sha_is_not_the_placeholder(self) -> ChampionPointerDocument:
        """Refuses :data:`_PLACEHOLDER_GIT_SHA`, so that every promotion names the commit that
        decided it (`alpha-engine-config-I10506`). Mirrored into the published schema's `not`.
        """
        if self.code_sha == _PLACEHOLDER_GIT_SHA:
            raise ValueError(
                f"code_sha is the all-zero placeholder ({_PLACEHOLDER_GIT_SHA!r}). It "
                "validates the same pattern as a real commit sha and answers nothing — "
                "half of 'why did this promote' would be silently absent. A producer "
                "that cannot measure code_sha for real must refuse to write a pointer "
                "at all, never substitute this value."
            )
        return self


# ── The feature registry ───────────────────────────────────────────────────

_FEATURE_NAME_PATTERN = r"^[a-z0-9]+(_[a-z0-9]+)*(_raw|_ratio|_pct|_zscore|_log_return)$"

#: Suffix -> the ONE unit it may declare. Mirrors `crucible.features.registry`, which
#: imports this module.
_NORMALIZED_UNIT_BY_SUFFIX: dict[str, str] = {
    "_ratio": "ratio",
    "_pct": "pct",
    "_zscore": "zscore",
    "_log_return": "log_return",
}


def _feature_row_json_schema_extra(schema: dict[str, object]) -> None:
    """Mirrors `FeatureRow._suffix_and_unit_agree` into ``allOf``: one `if`/`then` per
    normalized suffix plus the `_raw` exclusion.
    """
    schema["allOf"] = [
        {
            "if": {"properties": {"name": {"pattern": "_ratio$"}}, "required": ["name"]},
            "then": {"properties": {"unit": {"const": "ratio"}}},
        },
        {
            "if": {"properties": {"name": {"pattern": "_pct$"}}, "required": ["name"]},
            "then": {"properties": {"unit": {"const": "pct"}}},
        },
        {
            "if": {"properties": {"name": {"pattern": "_zscore$"}}, "required": ["name"]},
            "then": {"properties": {"unit": {"const": "zscore"}}},
        },
        {
            "if": {"properties": {"name": {"pattern": "_log_return$"}}, "required": ["name"]},
            "then": {"properties": {"unit": {"const": "log_return"}}},
        },
        {
            "if": {"properties": {"name": {"pattern": "_raw$"}}, "required": ["name"]},
            "then": {
                "properties": {
                    "unit": {
                        "description": (
                            "A `_raw` column may not claim a NORMALIZED unit: the name "
                            "promises the consumer an unnormalized value and the declared "
                            "unit would say otherwise. That is the avg_volume_20d defect "
                            "in the other direction."
                        ),
                        "not": {"enum": ["ratio", "pct", "zscore", "log_return"]},
                    }
                }
            },
        },
    ]


class FeatureRow(_Strict):
    """One column of `features/{version}/registry.json`'s `features` array —
    plan §10 component 4.

    `crucible.features.registry.FeatureSpec` (a frozen dataclass; unchanged
    by this PR — its `to_dict()` is domain behaviour this module does not
    carry) keeps its own `__post_init__` cross-field checks, exercised on
    every `CATALOG` entry at IMPORT time. This model validates the same
    rules a second time, at the DOCUMENT boundary — `crucible.features.
    registry.validate_registry_payload` — the way `RunManifestV2._status_and_
    reason_agree` and its schema `allOf` twin both enforce one rule rather
    than the model deferring to `FeatureSpec`'s check.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra=_feature_row_json_schema_extra)

    name: str = Field(
        pattern=_FEATURE_NAME_PATTERN,
        description="The column name. The units suffix is MANDATORY and is enforced by "
        "the pattern: avg_volume_20d was emitted as a normalized ratio and consumed as "
        "raw shares, and 901 of 903 tickers silently failed the scanner liquidity gate "
        "for months. There is no grandfather list -- this layer has no history to "
        "grandfather.",
    )
    unit: Literal[
        "USD",
        "beta",
        "funds",
        "gics_sector_label",
        "indicator",
        "log_return",
        "pct",
        "ratio",
        "zscore",
    ] = Field(
        description="The concrete unit, from a CLOSED vocabulary. Pinned by the suffix "
        "for every NORMALIZED suffix (see the allOf below: ratio, pct, zscore, "
        "log_return); the _raw set is open in MEANING but still enumerated rather than "
        "a free string, so a variant spelling of a normalized word (Ratio, RATIO, "
        "'ratio ') cannot pass the allOf not/enum check below by evading exact-string "
        'matching (I9815 -- avg_volume_20d_raw declaring unit: "Ratio" validated '
        "before this enum existed, the exact defect the suffix-unit agreement check "
        "exists to catch). Extend deliberately, by adding both the enum member here "
        "and a FeatureSpec in registry.py::CATALOG that uses it -- never widen this to "
        "a free string again.",
    )
    expression: str = Field(
        min_length=1,
        description="How the column is computed, as the registry states it. Lineage "
        "is a field, not a comment.",
    )
    description: str = Field(
        min_length=1,
        description="What the column means and why it is shaped that way. Empty is "
        "refused: a column nobody can read the intent of rots without anyone noticing "
        "it stopped being computed correctly.",
    )
    inputs: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1,
        description="The panel or feature columns this feature reads. At least one, "
        "always: a column with no lineage cannot be traced back to the data that "
        "produced it (principle 1), which is what explain answers 'the signal "
        "degraded or the feature changed' from.",
    )
    window_trading_days: Annotated[int, Field(ge=1)] | None = Field(
        description="The column's total history requirement, as a count of SESSIONS "
        "(§4.12), never calendar days. Null for a point-in-time column reading only "
        "the current row. Zero and negative are refused -- a window is at least one "
        "session."
    )
    economic_window_trading_days: Annotated[int, Field(ge=1)] | None = Field(
        default=None,
        description="The economic window named by a _<N>d_ name segment when it "
        "differs from the total history requirement. When absent, the name's window "
        "is checked against window_trading_days.",
    )
    cross_sectional: bool = Field(
        description="True when the column is computed across one day's cross-section "
        "(a z-score or a rank) rather than along one ticker's history."
    )
    #: Optional because documents written before the field existed must still validate
    #: (`alpha-engine-config-I10114`).
    market_wide: bool | None = Field(
        default=None,
        description="True when the column's VALUE is one value repeated identically "
        "across every ticker on a day, by construction (e.g. "
        "market_return_1d_log_return); false when it varies across the "
        "cross-section. Declared, never inferred from variance at runtime. ADDITIVE "
        "OPTIONAL (I10114): not in required because a document written before this "
        "field existed (schema_version: feature_registry.v1, same as today) lacks it "
        "and must keep validating against this schema -- the same additive-optional "
        "shape as window_trading_days joining an earlier revision. The current "
        "producer (crucible.features.registry.FeatureSpec.to_dict) always emits it "
        "for every catalogue column; a reader of an OLDER document falls back to "
        "treating an absent market_wide as unknown rather than assuming a value.",
    )

    @model_validator(mode="after")
    def _suffix_and_unit_agree(self) -> FeatureRow:
        """A feature's suffix and unit agree, in both directions.

        Mirrors `FeatureSpec.__post_init__`, and is mirrored by `_feature_row_json_schema_extra`.
        """
        matched = [
            suffix
            for suffix in ("_raw", "_ratio", "_pct", "_zscore", "_log_return")
            if self.name.endswith(suffix)
        ]
        suffix = max(matched, key=len)
        if suffix in _NORMALIZED_UNIT_BY_SUFFIX:
            expected_unit = _NORMALIZED_UNIT_BY_SUFFIX[suffix]
            if self.unit != expected_unit:
                raise ValueError(
                    f"feature {self.name!r} carries suffix {suffix!r} but declares "
                    f"unit={self.unit!r}; suffix {suffix!r} means unit={expected_unit!r} "
                    "and nothing else. A suffix that disagrees with the declared unit is "
                    "the `avg_volume_20d` defect: emitted as a ratio, consumed as raw "
                    "shares, and 901 of 903 tickers silently failed the liquidity gate "
                    "for months."
                )
        elif self.unit in _NORMALIZED_UNIT_BY_SUFFIX.values():
            raise ValueError(
                f"feature {self.name!r} carries suffix '_raw' but declares "
                f"unit={self.unit!r}, which is a NORMALIZED unit. '_raw' means "
                "unnormalized — a raw column claiming a normalized unit is the same "
                "defect in the other direction: the name promises the consumer an "
                "unnormalized value and the declared unit says otherwise."
            )
        return self

    @model_validator(mode="after")
    def _named_window_agrees_with_declared_window(self) -> FeatureRow:
        """Make a name-embedded economic window part of the contract."""
        match = re.search(r"_(\d+)d_", self.name)
        if match is None:
            return self
        named_window = int(match.group(1))
        declared_window = (
            self.economic_window_trading_days
            if self.economic_window_trading_days is not None
            else self.window_trading_days
        )
        if declared_window != named_window:
            raise ValueError(
                f"feature {self.name!r} names an economic window of {named_window} "
                f"sessions but declares {declared_window!r}"
            )
        return self


class FeatureRegistryDocument(_Strict):
    """`features/{version}/registry.json`, the feature layer's contract (plan §10 component 4)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://github.com/nousergon/crucible/schemas/feature_registry.v1.json",
            "title": "Crucible feature registry, v1",
            "description": (
                "The document written to features/{version}/registry.json beside "
                "every day's feature parquet (plan §10 component 4). It is the "
                "PRODUCER/CONSUMER CONTRACT of the feature layer: the producer "
                "(crucible.features) may not emit a payload this schema refuses, and "
                "the consumer (crucible.slots.model.FeatureLayerSource) resolves a "
                "recipe's declared columns against exactly the names listed here. "
                "Interfaces reconciled by I9772 / -I9765; the schema exists so the "
                "next disagreement between the two tracks is a validation failure "
                "rather than two correct readings of an undeclared interface."
            ),
        },
    )

    schema_version: Literal["feature_registry.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    feature_version: str = Field(
        pattern=r"^v[0-9a-f]{12}$",
        description="The layer version, DERIVED by hashing this catalogue "
        "(crucible.features.feature_version) and never hand-written. A hand-written "
        "string lets an edited recipe overwrite the layer an earlier verdict was "
        "computed from, and nothing would show it; the pattern makes a hand-written "
        "'v1' a validation failure rather than a convention someone remembers "
        "(I9772, disagreement 2).",
    )
    features: list[FeatureRow] = Field(
        min_length=1,
        description="Every column this version produces, in catalogue order. A "
        "consumer naming a column absent from this list must fail at load, never "
        "train on a silently substituted zero (the 2026-08-28 "
        "seven-hard-zeroed-features condition).",
    )


# ── The phase ladder and closing reading ───────────────────────────────────

_TRACKER_ISSUE_PATTERN = r"^alpha-engine-config-I[0-9]+$"
_PHASE_ID_PATTERN = r"^phase[0-5]$"


class PhaseLatchRef(_Strict):
    """The closing record that latches a phase MET (`crucible.gate.read_phase_latch`)."""

    key: str = Field(
        pattern=r"^gates/phase[0-5]/closing\.json$",
        description="crucible.keys.closing_record_key for the phase.",
    )
    trading_day: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    commit: str = Field(pattern=r"^[0-9a-f]{12,40}$")
    clauses_met: Annotated[int, Field(ge=1)]
    clauses_total: Annotated[int, Field(ge=1)]


class PhaseLadderRow(_Strict):
    """One phase row of `gates/ladder.json`'s `phases` array, plan §6."""

    decision_id: str = Field(
        pattern=_TRACKER_ISSUE_PATTERN,
        description="`console-policy` §2.1: the identifier IS the tracker ref, so a "
        "`git-host` claim about the same issue merges onto this row.",
    )
    phase: str = Field(pattern=_PHASE_ID_PATTERN)
    number: Annotated[int, Field(ge=0, le=5)]
    title: str = Field(min_length=1)
    tracker: str = Field(pattern=_TRACKER_ISSUE_PATTERN)
    tracker_url: str
    gate: str | None = Field(
        description="The registered gate name, or null when no gate has been written "
        "for this phase yet."
    )
    state: Literal["MET", "UNMET", "UNMEASURED", "UNMEASURABLE", "OUT_OF_ORDER"] = Field(
        description="crucible.gate.LADDER_STATES: MET | UNMET | UNMEASURED | "
        "UNMEASURABLE | OUT_OF_ORDER. Closed set."
    )
    console_state: Literal["HEALTHY", "DEGRADED", "UNREPORTED", "FAILED"] = Field(
        description="crucible.gate.LADDER_CONSOLE_STATE's rendering, in "
        "observability-policy §8.3's vocabulary."
    )
    gate_state: Literal["MET", "UNMET", "UNMEASURED", "UNMEASURABLE"]
    detail: str
    clauses_met: Annotated[int, Field(ge=0)] | None = Field(
        description="null when the phase has never been graded at all (no registered gate)."
    )
    clauses_total: Annotated[int, Field(ge=0)] | None
    clauses_unmeasurable: Annotated[int, Field(ge=0)] | None = Field(
        description="Count of this phase's clauses that read UNMEASURABLE (a store "
        "access failure, distinct from a clause that was read and found unmet). null "
        "exactly where clauses_total is null (no registered gate)."
    )
    met_ratio: Annotated[float, Field(ge=0, le=1)] | None = Field(
        description="null when nothing was measured (no clauses). Never 0.0 for an "
        "unmeasured reading -- 0.0 is a real measurement of zero clauses met out of a "
        "nonzero total (principle 7, I9824)."
    )
    read_on: str | None = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="The last trading day this gate was read, or null when never.",
    )
    blocked_by: str | None = Field(
        description="The earlier unmet phase id blocking this one, when state is "
        "OUT_OF_ORDER; null otherwise.",
    )
    latched_by: PhaseLatchRef | None = Field(
        default=None,
        description="The valid closing record holding this phase MET, or null when the "
        "phase is graded live (no record, a refused record, or an explicit reopen "
        "record newer than it). A latched phase counts as met for ordering.",
    )
    regressions: list[str] = Field(
        default_factory=list,
        description="Clauses of a LATCHED phase that are not met on today's reading. "
        "A regression is rendered red on the board and never un-latches the phase; "
        "always empty for a phase graded live.",
    )
    held_at_exit: list[str] = Field(
        default_factory=list,
        description="One-time exit-evidence clauses of a LATCHED phase "
        "(crucible.gate.EXIT_ANCHORED_CLAUSES) that today's rolling window no longer "
        "contains, graded from the closing record, which lists each one met. Never a "
        "regression; always empty for a phase graded live.",
    )
    generated_utc: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")


class PhaseLadderDocument(_Strict):
    """`gates/ladder.json`, plan §6's phase ladder."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://github.com/nousergon/crucible/schemas/phase_ladder.v1.json",
            "title": "Crucible plan §6 phase ladder, v1",
            "description": (
                "The record at gates/ladder.json, produced by "
                "crucible.gate.build_ladder/ladder_payload and published by exactly ONE "
                "writer: crucible gate --publish / crucible gate.close "
                "(crucible/track_f.py::gate_handler). crucible console was a second "
                "publisher until I10575 and re-evaluated every gate under its own "
                "environment, republishing a false phase0 UNMEASURABLE ladder over the "
                "gate publisher's phase2 reading; it now READS this key and embeds it. "
                "Versioned because the fleet console reads this key through an "
                "s3-records adapter, a cross-repo consumer; additionalProperties: false "
                "because a field this reader does not understand is a field the producer "
                "expected it to act on (I9825)."
            ),
        },
    )

    schema_version: Literal["phase_ladder.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    trading_day: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="The NYSE trading day the ladder was built for (§4.12). Never a "
        "wall-clock date.",
    )
    generated_utc: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
    current_phase: str = Field(
        description="The lowest phase whose gate is not met, or `complete`. Not the "
        "highest phase with work in it."
    )
    phases_total: Annotated[int, Field(ge=0)]
    phases_met: Annotated[int, Field(ge=0)]
    unmeasured: Annotated[int, Field(ge=0)] = Field(
        description="Count of rows whose gate_state is UNMEASURED. Published rather "
        "than left for a reader to derive."
    )
    out_of_order: list[str] = Field(
        description="Phase ids currently graded ahead of an earlier unmet phase."
    )
    phases: list[PhaseLadderRow]


class ClosingReadingClauseRow(_Strict):
    """One clause verdict inside a `phase_closing_reading.v1` block."""

    name: str = Field(min_length=1)
    met: bool
    unmeasurable: bool
    detail: str


class PhaseClosingReadingDocument(_Strict):
    """The `phase_closing_reading.v1` block pasted into a phase-closing comment (plan §6 rule 2)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://nousergon.ai/crucible/schemas/phase_closing_reading.v1.json",
            "title": "phase_closing_reading.v1",
            "description": (
                "The gate reading that justifies CLOSING a phase issue, pasted into "
                "the closing comment on the tracker (plan §6 rule 2; I9967 deliverable "
                "3). It is a TRANSCRIPT of one crucible gate --gate phaseN reading, not "
                "a claim: it carries the store it was read from, the commit of the "
                "code that read it, the trading day it was keyed to, the durable gate "
                "artifact the same run wrote, and every clause with its own verdict. A "
                "reader who doubts it can fetch gate_artifact from store and compare. "
                "Its consumer is alpha-engine-config's phase-tracker consistency "
                "sweep, which refuses a CLOSED phase issue that carries no such block "
                "or one that does not read MET -- so the fields below are a contract, "
                "not a rendering convenience, and additionalProperties is false in "
                "both directions."
            ),
        },
    )

    schema_version: Literal["phase_closing_reading.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    phase: str = Field(
        pattern=r"^phase[0-9]+$",
        description="The plan §6 rung this reading closes, as crucible.gate.Phase.id.",
    )
    tracker: str = Field(
        pattern=_TRACKER_ISSUE_PATTERN,
        description="The phase issue this block belongs on, derived from "
        "crucible.gate.PHASES -- never typed. A block pasted onto a different issue "
        "is detectable because this field names the one it was rendered for.",
    )
    tracker_url: str = Field(min_length=1)
    gate: str = Field(min_length=1, description="The registered gate name that was read.")
    gate_state: Literal["MET", "UNMET", "UNMEASURABLE"] = Field(
        description="MET, UNMET or UNMEASURABLE -- crucible.gate.gate_state_for, the "
        "same function the ladder row uses, so a block and the ladder beside it cannot "
        "disagree. OUT_OF_ORDER is deliberately absent: it is a fact about the LADDER "
        "(a later phase graded ahead of an earlier one), not about this gate's own "
        "clauses, and the sweep that reads this block checks phase ordering from the "
        "tracker states it already holds.",
    )
    clauses_met: Annotated[int, Field(ge=0)]
    clauses_total: Annotated[int, Field(ge=0)]
    clauses_unmeasurable: Annotated[int, Field(ge=0)]
    met_ratio: Annotated[float, Field(ge=0, le=1)] | None = Field(
        description="Met clauses over total, or null when nothing was measured or any "
        "clause was unmeasurable -- GateResult.met_ratio, not re-derived. null, never "
        "0.0: zero is a measurement and absence is not."
    )
    coverage: str | None = Field(
        description="How much of the phase issue's declared deliverable list this "
        "gate grades, or null when the gate declares no deliverable list. Carried "
        "onto the block on purpose: a phase whose gate grades a SUBSET of its "
        "deliverables reads MET, and the closing comment is the last surface where "
        "that can still be seen."
    )
    trading_day: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    generated_utc: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
    store: str = Field(
        min_length=1,
        description="The store URI this reading was taken against. Provenance, and "
        "the half that makes the block falsifiable: without it gate_artifact names a "
        "key in no particular bucket.",
    )
    commit: str = Field(
        pattern=r"^[0-9a-f]{12,40}$",
        description="The commit of the crucible tree whose clause list produced this "
        "reading. At least 12 lowercase hex characters. A reading with no commit "
        "cannot be re-run against the same clause definitions, which is the whole "
        "point of recording it.",
    )
    gate_artifact: str = Field(
        min_length=1,
        description="The durable, never-overwritten key the same run wrote under "
        "gates/{gate}/{trading_day}/gate.json. The block is a copy; this is the "
        "original.",
    )
    clauses: list[ClosingReadingClauseRow]


# ── The trial ledger ───────────────────────────────────────────────────────


class TrialRow(BaseModel):
    """One row of `trials/ledger.jsonl`, the DSR multiplicity denominator (plan §9.1 row 2).

    `extra` is allowed and there is no published schema: `trial.v1` is additive, and readers
    ignore unknown keys. Only the writer, `crucible.ledger.trial_rows`, uses this model.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["trial.v1"] = "trial.v1"
    slot: str = Field(min_length=1)
    arm_id: str = Field(min_length=1)
    as_of: IsoDate
    control: bool
    active: bool
    benchmark: str = Field(min_length=1)
    n_dates_scored: Annotated[int, Field(ge=0)]
    first_date: str | None = None
    last_date: str | None = None
    mean_score_ratio: float | None = None
    lineage: dict[str, list[str]] = Field(default_factory=dict)
    run_id: str = Field(min_length=1)
    arena_cycle_key: str = Field(min_length=1)
    written_at_utc: str = Field(pattern=_UTC_TIMESTAMP_PATTERN)


# ── The declared universe ──────────────────────────────────────────────────


class DeclaredUniverseDocument(_Strict):
    """`declared_universe.v1`, written at `declared/{trading_day}/universe.json`.

    Not the membership document `load_declared_universe` reads to build it: another system
    writes that one, so it stays untyped here.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$id": "declared_universe.v1",
            "title": "Crucible declared universe, v1",
            "description": (
                "The resolved membership a data job's coverage floor was measured "
                "against, written beside the run so crucible explain can name the "
                "exact denominator. Plan §12 rule 5."
            ),
        },
    )

    schema_version: Literal["declared_universe.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    trading_day: IsoDate
    source_uri: str = Field(
        min_length=1,
        description="Where the membership came from: a URI or path, or argv:--symbols.",
    )
    source_sha256: Sha256 = Field(
        description="sha256 of the source document's bytes (or of the argv literal)."
    )
    origin: str = Field(
        min_length=1,
        description="Settings.origins-style provenance: argument / environ:....",
    )
    count: Annotated[int, Field(ge=0)]
    symbols: list[Annotated[str, Field(min_length=1)]]

    @model_validator(mode="after")
    def _count_matches_the_symbol_list(self) -> DeclaredUniverseDocument:
        """`count` equals `len(symbols)`, or the denominator cannot be trusted."""
        if self.count != len(self.symbols):
            raise ValueError(
                f"count={self.count} does not match len(symbols)={len(self.symbols)}. "
                "A declared universe whose own count disagrees with its own list is "
                "not a denominator anyone can trust."
            )
        return self


# ── The board declaration ──────────────────────────────────────────────────


class BoardDeclarationRow(_Strict):
    """One row body of `board.yaml`'s `objectives`/`cutover` sections.

    Types the raw shape only. `crucible.board.Declaration` holds the cross-field rules, and
    `crucible.board` checks `reader` against its live registry.
    """

    statement: str
    surface: str
    reader: str | None = None
    artifact: str
    means_when_red: str
    section: str = ""
    clause_class: str = ""
    planned_because: str = ""


# ── The rendered board ─────────────────────────────────────────────────────
# `board/current.json`, which the next render reads back as the PREVIOUS board. The
# declaration above is its input.


class BoardCurrentRowDocument(_Strict):
    """One entry of `board/current.json`'s `rows`, as `crucible.board.BoardRow.to_dict()` writes
    it.
    """

    id: str
    source: str
    section: str = ""
    title: str
    state: str
    console_state: str
    detail: str
    surface: str
    artifact: str
    means_when_red: str
    last_read: str | None = None
    #: `None` = no reading taken; `[]` = read, no clauses. Both legal.
    clauses: list[dict[str, Any]] | None = None
    setback: dict[str, Any] | None = None
    #: The classifier state behind a component row. Defaulted, because older boards must still
    #: validate as a `previous` (`alpha-engine-config-I10872`).
    component_state: str | None = None


class BoardCurrentHumanTouchDocument(_Strict):
    """`crucible.board.HumanTouchReading.to_dict()`'s shape."""

    month: str
    count: int
    measured: bool
    detail: str
    actions: list[dict[str, Any]]


class BoardCurrentDocument(_Strict):
    """`board/current.json` (`crucible.board.BOARD_CURRENT_KEY`), as
    `crucible.board.Board.to_dict()` writes it (`alpha-engine-config-I10697`).

    `crucible.board.board_delta` and `pointer_may_move` validate the previous board with it.
    `crucible.track_c._read_previous_board` does not, because it must return `None` for an
    absent key.
    """

    schema_version: str
    trading_day: str
    generated_at: str
    counts: dict[str, int]
    red_count: int
    row_count: int
    rows: list[BoardCurrentRowDocument]
    human_touch_count: BoardCurrentHumanTouchDocument | None = None


# ── The CloudTrail partition payload ───────────────────────────────────────


class CloudTrailSessionIssuer(BaseModel):
    """`userIdentity.sessionContext.sessionIssuer`: the assumed ROLE, not the session.

    `extra="allow"` on every CloudTrail model, because AWS owns the shape.
    """

    model_config = ConfigDict(extra="allow")

    userName: str | None = None


class CloudTrailSessionContext(BaseModel):
    model_config = ConfigDict(extra="allow")

    sessionIssuer: CloudTrailSessionIssuer | None = None


class CloudTrailUserIdentity(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = "Unknown"
    userName: str | None = None
    arn: str | None = None
    sessionContext: CloudTrailSessionContext | None = None


class CloudTrailRecord(BaseModel):
    """One CloudTrail event record, for the autonomy gate's count of human mutating calls
    (plan §2 row 1, §11 risk 8).

    Only the records `crucible.autonomy` KEEPS are validated. The scan over the archive,
    hundreds of thousands of records a day, stays on raw dicts
    (`alpha-engine-config-I11448`).
    """

    model_config = ConfigDict(extra="allow")

    userIdentity: CloudTrailUserIdentity = Field(default_factory=CloudTrailUserIdentity)
    eventTime: str = ""
    eventName: str = ""
    eventSource: str = ""
    requestID: str = ""
    readOnly: bool | None = None


# ── The review artifact ────────────────────────────────────────────────────


class GitHubCommitIdentity(BaseModel):
    """`commit.author`/`commit.committer` on a commits-API row: the git identity, not the GitHub
    account. `extra="allow"` on every GitHub model, because GitHub owns the shape.
    """

    model_config = ConfigDict(extra="allow")

    email: str | None = None


class GitHubCommitDetail(BaseModel):
    model_config = ConfigDict(extra="allow")

    message: str = ""
    author: GitHubCommitIdentity | None = None
    committer: GitHubCommitIdentity | None = None


class GitHubUser(BaseModel):
    """The top-level `author`/`committer` on a commit row: the GitHub ACCOUNT. `None` for a
    commit GitHub cannot associate with one.
    """

    model_config = ConfigDict(extra="allow")

    login: str | None = None


class GitHubCommit(BaseModel):
    """One row of `GET /pulls/{n}/commits`, from which `crucible.review.author_identities`
    derives reviewer independence (plan §11 risk 1).
    """

    model_config = ConfigDict(extra="allow")

    commit: GitHubCommitDetail = Field(default_factory=GitHubCommitDetail)
    author: GitHubUser | None = None
    committer: GitHubUser | None = None


class ReviewDocument(_Strict):
    """`review.v1`, at `reviews/{phase}/{trading_day}/{reviewer}/{verdict}.json`
    (plan §11 risk 1).

    A last check inside `crucible.review.review_document`, after its own. The reader,
    `crucible.gate._review_problem`, checks by hand because a gate clause must report
    UNMEASURABLE and never raise.
    """

    schema_version: Literal["review.v1"]
    phase: str = Field(min_length=1)
    verdict: Literal["pass", "fail"]
    reviewer: str = Field(pattern=r"^session_[A-Za-z0-9]{8,}$")
    authors: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)
    pr_number: int
    head_sha: GitSha
    summary: str
    reviewed_at: str = Field(min_length=1)


# ── Promotion event logs ───────────────────────────────────────────────────


class RetirementLogRow(_Strict):
    """One row of `retirements/{slot}.jsonl`. Every active arm gets one, survivors included,
    because a list of retirements alone cannot be audited (policy §6.1).

    Beyond `as_of` and `slot` it is `nousergon_lib.arena.RetirementVerdict.to_dict()`.
    `event_id` is not here: `crucible.promote._append_events` stamps it after validation.
    """

    as_of: IsoDate
    slot: str = Field(min_length=1)
    arm_id: str = Field(min_length=1)
    retire: bool
    reason: str
    age_weeks: Annotated[int, Field(ge=0)]
    pairwise_losses: Annotated[int, Field(ge=0)]
    is_champion: bool


class _ExperimentEventBase(_Strict):
    slot: str = Field(min_length=1)
    as_of: IsoDate


class PromotionEventRow(_ExperimentEventBase):
    """One `experiments/{as_of}.jsonl` row: a challenger moved the pointer."""

    kind: Literal["promotion"]
    arm_id: str = Field(min_length=1)
    incumbent: str | None
    status: str
    reason: str
    window: dict[str, Any]


class NegativeResultEventRow(_ExperimentEventBase):
    """A challenger that was measured and did not win (plan §9.1)."""

    kind: Literal["negative_result"]
    arm_id: str = Field(min_length=1)
    incumbent: str | None
    status: str
    reason: str
    window: dict[str, Any]
    confidence_sequence: dict[str, Any] | None


class EligibilityHoldEventRow(_ExperimentEventBase):
    kind: Literal["eligibility_hold"]
    reason: str
    promote_min_weeks: Annotated[int, Field(ge=1)]
    #: Which bar the hold was measured against. Optional so older rows still validate; the
    #: writer always sets it (`alpha-engine-config-I10547`).
    promote_evidence: Literal["anytime_valid", "point"] | None = None
    #: Who a held leader had to beat. Optional for the same reason
    #: (`alpha-engine-config#11849`).
    promote_against: Literal["incumbent", "every_arm"] | None = None
    paired_dates_required: Annotated[int, Field(ge=1)]


class RetirementEventRow(_ExperimentEventBase):
    """A cycle's RETIRED verdicts, repeated on the experiments feed so that one place answers
    "why did nothing happen this week".
    """

    kind: Literal["retirement"]
    arm_id: str = Field(min_length=1)
    reason: str


class NoComparisonEventRow(_ExperimentEventBase):
    """A cycle with no comparisons still emits a row, because a silent feed looks like a cycle
    that never ran.
    """

    kind: Literal["no_comparison"]
    status: str
    reason: str


ExperimentEventRow = Annotated[
    PromotionEventRow
    | NegativeResultEventRow
    | EligibilityHoldEventRow
    | RetirementEventRow
    | NoComparisonEventRow,
    Field(discriminator="kind"),
]

#: The one adapter for the `kind` union above, so an unknown `kind` is refused naming the
#: legal values.
EXPERIMENT_EVENT_ROW_ADAPTER: TypeAdapter[ExperimentEventRow] = TypeAdapter(ExperimentEventRow)


# ── The fault-injection record ─────────────────────────────────────────────


class ClosedPathRow(_Strict):
    """One machine-executed probe showing one path into an `unreachable`
    fault's state is closed (`alpha-engine-config-I10327`).

    **This row is the reason `unreachable` is the HARDER record to write,
    not the easier one.** A fault whose state cannot arise has no failed run
    to name, so the `run_id` refusal that guards `induced` cannot guard it;
    without positive evidence, `unreachable` would degrade into an
    attestation a human types, which is precisely the
    assertion-by-having-looked plan §10.7 exists to remove. So the producer
    RUNS a probe per closed path against the real store and records what it
    observed: `crucible.faults` refuses the record unless every declared
    probe actually observed its `expected` outcome.

    `expected` and `observed` are separate fields on purpose. A single
    "result" field collapses "we required a refusal and got one" into "it
    said no", and a reader cannot then tell a probe that verified something
    from a probe whose failure was recorded as prose.
    """

    path: str = Field(
        min_length=1,
        description="The path into the fault's state that this probe shows is closed.",
    )
    mechanism: str = Field(
        min_length=1,
        description="The code that closes it — a dotted symbol, so a reader can go and "
        "read the refusal rather than trust this sentence.",
    )
    probe: str = Field(
        min_length=1,
        description="The machine check `crucible.faults` executed. A named probe, "
        "registered in `crucible.faults.UNREACHABLE_PROBES` — never free text a "
        "caller supplies, which would make the evidence an assertion again.",
    )
    expected: str = Field(
        min_length=1,
        description="What the probe REQUIRED to observe for the path to count as closed.",
    )
    observed: str = Field(
        min_length=1,
        description="What the probe actually observed. Recorded verbatim: a record "
        "whose observation is missing is not evidence of anything.",
    )
    checked_at_utc: UtcTimestamp = Field(
        description="RFC 3339, UTC, `Z` suffix. When the probe ran — a probe result "
        "with no instant cannot be told from one copied out of an older record."
    )


class FaultRecordDocument(_Strict):
    """`fault_record.v1`, written at `faults/{trading_day}/{fault_id}.json` by
    `crucible.faults.record_fault` (plan §10.7), which also checks that `fault_id` is one of
    `crucible.gate.SCRIPTED_FAULTS`.

    `outcome` decides which other fields are legal, and none is optional
    (`alpha-engine-config-I10327`):

    +----------------+-----------+-----------+---------------+
    | field          | induced   | absorbed  | unreachable   |
    +================+===========+===========+===============+
    | `run_id`       | required  | required  | **null**      |
    | `manifest_key` | required  | required  | **null**      |
    | `bus_key`      | required  | **null**  | **null**      |
    | `attempt`      | **null**  | required  | **null**      |
    | `closed_paths` | **null**  | **null**  | required      |
    +----------------+-----------+-----------+---------------+

    An `induced` fault must have paged, and a page on an `absorbed` one means the retry did
    not work, so `bus_key` is never optional.

    The gate excuses a failed manifest ONLY when an `induced` record names its exact `run_id`
    (`alpha-engine-config-I10322`), never by trading day. Widening either condition would let
    a fault record turn any red clause green.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$id": "fault_record.v1",
            "title": "Crucible fault-injection record, v1",
            "description": (
                "One durable record per scripted fault exercised against the real "
                "scheduled path (plan §10.7). `outcome` says how the fault ended and "
                "decides which evidence fields are legal: an induced fault names the "
                "failed manifest and the page it produced, an absorbed one names the "
                "ok manifest and the transient-class retry that made it ok, and an "
                "unreachable one names neither and carries a machine-executed probe "
                "per closed path — so 'we ran fault injection' is a reading rather "
                "than a sentence in a session transcript."
            ),
        },
    )

    schema_version: Literal["fault_record.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    fault_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]{1,64}$",
        description="One of `crucible.gate.SCRIPTED_FAULTS`, enforced at write time by "
        "`crucible.faults.record_fault` rather than here (see class docstring).",
    )
    outcome: Literal[FAULT_OUTCOME_VALUES] = Field(  # type: ignore[valid-type]
        description="How the fault ended: `induced` (the job failed), `absorbed` (the "
        "declared transient class handled it and the run succeeded) or `unreachable` "
        "(the state cannot be entered). Decides which other fields are legal — see the "
        "class docstring's table."
    )
    trading_day: IsoDate
    run_id: str | None = Field(
        pattern=r"^[0-9A-HJKMNP-TV-Z]{26}$",
        description="The run_id of the manifest this record describes. ULID. Required "
        "for `induced` and `absorbed`; NULL for `unreachable`, which has no run and "
        "must therefore be structurally incapable of excusing one. Required and "
        "nullable rather than optional: an omitted field is indistinguishable from a "
        "forgotten one.",
    )
    manifest_key: str | None = Field(
        min_length=1,
        description="The store key of the manifest named by run_id, which "
        "`crucible.faults.record_fault` looked up and verified reads the status this "
        "`outcome` requires before this record could be written. NULL for "
        "`unreachable`.",
    )
    bus_key: str | None = Field(
        min_length=1,
        description="The alert bus row this fault produced (alerts/{day}/{incident}.json). "
        "REQUIRED for `induced` — a fault that paged nobody is half of §10.7's exercise. "
        "FORBIDDEN for `absorbed` and `unreachable`: a page on an absorbed fault would "
        "mean the retry did not work, and there is no run to page about at all when the "
        "state is unreachable.",
    )
    attempt: AttemptRow | None = Field(
        description="For `absorbed`, the `attempts[]` row from the named manifest that "
        "records the declared-transient-class retry — copied out of the manifest the "
        "producer verified, so the record says WHICH transient class absorbed the fault "
        "rather than merely that one did. NULL for every other outcome.",
    )
    closed_paths: list[ClosedPathRow] | None = Field(
        description="For `unreachable`, one machine-executed probe per closed path, "
        "never empty. NULL for every other outcome — a record that both excuses a run "
        "and claims the state is unreachable is claiming two contradictory things.",
    )
    recorded_at_utc: UtcTimestamp = Field(
        description="RFC 3339, UTC, `Z` suffix. When the injection procedure filed this "
        "record, distinct from trading_day — a fault is exercised against a trading "
        "day's scheduled path, but the record is filed at the wall-clock instant of the "
        "exercise."
    )

    #: Per outcome, the fields that must be non-null and those that must be null. Data, so that
    #: `tests/test_typed_boundary_fault_record.py` can check every cell of the table above.
    _REQUIRED_BY_OUTCOME: ClassVar[dict[str, tuple[str, ...]]] = {
        "induced": ("run_id", "manifest_key", "bus_key"),
        "absorbed": ("run_id", "manifest_key", "attempt"),
        "unreachable": ("closed_paths",),
    }
    _EVIDENCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "run_id",
        "manifest_key",
        "bus_key",
        "attempt",
        "closed_paths",
    )

    @model_validator(mode="after")
    def _the_outcome_carries_exactly_its_own_evidence(self) -> FaultRecordDocument:
        required = self._REQUIRED_BY_OUTCOME[self.outcome]
        for field in self._EVIDENCE_FIELDS:
            value = getattr(self, field)
            if field in required and value is None:
                raise ValueError(
                    f"a {self.outcome!r} fault record requires `{field}` and this one "
                    f"has none. Required for {self.outcome!r}: {list(required)}."
                )
            if field not in required and value is not None:
                raise ValueError(
                    f"a {self.outcome!r} fault record must not carry `{field}`, and this "
                    f"one names {value!r}. Only {list(required)} are legal evidence for "
                    f"{self.outcome!r}; a field borrowed from another outcome's shape is "
                    "how a record stops being evidence of what it claims."
                )
        if self.closed_paths is not None and not self.closed_paths:
            raise ValueError(
                "an `unreachable` fault record with an EMPTY `closed_paths` claims a "
                "state cannot be entered and names not one closed path — the shape this "
                "outcome exists to forbid."
            )
        if self.attempt is not None and self.attempt.reason == "initial":
            raise ValueError(
                "an `absorbed` fault record's `attempt` must be the RETRY that absorbed "
                "the fault, not the initial attempt: `reason: initial` is every run's "
                "first attempt and says nothing about a fault being handled."
            )
        if self.attempt is not None and self.attempt.n < 2:
            raise ValueError(
                f"an `absorbed` fault record's `attempt` is the retry, so its `n` is at "
                f"least 2; this one reads {self.attempt.n}."
            )
        return self


# ── The M champion's serving feed ──────────────────────────────────────────
# The second half of the contract the trader reads, beside `champions/{slot}/current.json`
# (`alpha-engine-config-I10129`).


def _predictions_feed_json_schema_extra(schema: dict[str, object]) -> None:
    """Sets `predictions_feed.v1.json`'s metadata. It mirrors no validator because this document
    has no cross-field rule.
    """
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/nousergon/crucible/schemas/predictions_feed.v1.json"
    schema["title"] = "Crucible champion predictions feed, v1"
    schema["description"] = (
        "The M champion's serving feed for one NYSE trading day, written at "
        "predictions/{trading_day}.json and read by the trader beside "
        "champions/m/current.json (plan §3). It is a REPUBLICATION of exactly "
        "one arm_predictions.v1 document — the one the champion pointer "
        "resolves to — never an independently computed cross-section: the "
        "serving path resolves the pointer, it never imports a ranking "
        "function directly. `source_key` names the document republished so "
        "the trader's read and the harness's grade are provably the same "
        "numbers. additionalProperties: false because a field this reader "
        "does not understand is a field the producer expected it to act on."
    )


class PredictionsFeedDocument(_Strict):
    """`predictions/{trading_day}.json`, what the trader serves (plan §3/§4.4).

    Its own schema and not a `feed.v*` variant: R's and U's `feed.v1` carries `members`, a
    SELECTION, and this carries a predicted-alpha CROSS-SECTION
    (`alpha-engine-config-I10129`).
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_predictions_feed_json_schema_extra,
    )

    schema_version: Literal["predictions_feed.v1"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing."
    )
    slot: Literal["m"] = Field(
        description="The slot whose champion this feed serves. Closed to `m`: "
        "`predictions/{trading_day}.json` is the M contract specifically, and R's and "
        "U's champions serve their own keys (`signals_key`, `universe_members_key`)."
    )
    trading_day: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="The NYSE trading day this cross-section is for (§4.12). Repeated "
        "in the body as well as in the key so a misfiled feed is detectable by the "
        "reader rather than only by the path it was found at.",
    )
    champion: str = Field(
        min_length=1,
        description="The arm the pointer named when this feed was written. Its id "
        "encodes its own spec hash (policy §3.1), so the trader can always tell which "
        "recipe produced the numbers it is about to size.",
    )
    feature_version: str = Field(
        min_length=1,
        description="The feature-layer vintage the champion's fit read, carried "
        "through from the republished arm_predictions.v1 document. Without it a feed "
        "cannot be reproduced from the store it was written against.",
    )
    source_key: str = Field(
        min_length=1,
        description="The arm_predictions.v1 key this feed republishes. The hop "
        "`crucible explain` walks from the trader's read back to the arm's own "
        "artifact and from there to the run that fitted it.",
    )
    predicted_alpha: dict[str, float] = Field(
        min_length=1,
        description="Name -> predicted alpha, the champion's cross-section for this "
        "session. Never empty: a feed with no names is not an empty opinion, it is a "
        "producer that failed and wrote anyway, and the trader must page rather than "
        "flatten the book on it.",
    )
    # Carried through from arm_predictions.v1, never computed here. Optional because older
    # documents lack it; the trader decides that a champion without a std is a failure
    # (`alpha-engine-config-I11791`).
    predicted_alpha_std: dict[str, Annotated[float, Field(gt=0)]] | None = Field(
        default=None,
        description="Name -> TOTAL predictive std of the champion's label, "
        "sqrt(aleatoric + epistemic) when both are known — the executor's "
        "conviction-gate input. Absent, never zeroed, when the champion's fit has no "
        "honest figure; `predicted_alpha_std_method` then says `omitted`.",
    )
    predicted_alpha_std_aleatoric: dict[str, Annotated[float, Field(gt=0)]] | None = Field(
        default=None,
        description="Name -> sqrt(1/alpha_), the learned-noise std. Bayesian fits only.",
    )
    predicted_alpha_std_epistemic: dict[str, Annotated[float, Field(ge=0)]] | None = Field(
        default=None,
        description="Name -> sqrt(x^T Sigma_w x), the estimation-error std. Bayesian "
        "fits only; the only vector the executor's GUW Omega may be built from.",
    )
    predicted_alpha_std_method: (
        Literal["bayesian_posterior_predictive", "purged_kfold_oos_residual", "omitted"] | None
    ) = Field(
        default=None,
        description="How predicted_alpha_std was produced, carried through from the "
        "republished document.",
    )
    predicted_alpha_std_note: str | None = Field(
        default=None,
        min_length=1,
        description="The method's detail or, under `omitted`, why no std exists.",
    )


# ── alpha-engine-config-I9847 (wave 2): the dispatcher's absence-input ────


class DispatchRecordDocument(BaseModel):
    """`runs/_dispatch/{job}/{dispatch_id}.json`: the dispatcher's record of a launch, written
    before its launch call returns and read by `crucible.alerts.evaluate_dispatch_absence`.

    `extra="allow"` because the dispatcher is outside this package. Every field is optional,
    because a partly written record must not stop the absence page. A field of the WRONG TYPE
    is still refused.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str | None = None
    job: str | None = None
    args: str = ""
    instance_id: str | None = None
    requested_by: str | None = None
    dispatched_at_utc: str | None = None


# ── The trader's consumer evidence ─────────────────────────────────────────
# The trader writes it and the phase 4 gate reads it (`alpha-engine-config-I10648`), since
# the harness may not reach into the trader (plan §3). Its integrity comes from the
# money-path hash chain, `crucible.explain.verify_money_path_chain`.


#: How the trader served a day. `shadow`: resolved the champion, built the book, sent no
#: order. `live`: the same, with orders routed to the (paper) broker. `simulated`: the same,
#: filled on paper at the close by a router that cannot reach a broker. STAGING ONLY
#: (`alpha-engine-config-I12685`).
SessionModeLiteral = Literal["shadow", "live", "simulated"]

#: The modes that make a trading day a SERVED day in production, which `trading_days` counts
#: and phase 4's `trader_one_week_on_v2_champion` grades. A shadow session counts
#: (`alpha-engine-config-I11545`), and `session_modes` records which days were shadow. A
#: simulated fill never counts here (`alpha-engine-config-I12685`).
SERVED_SESSION_MODES: tuple[str, ...] = ("shadow", "live")

#: The fleet's environment selector (`nousergon_lib.env.ENV_VAR`), read only to choose which
#: session modes count as served.
SESSION_ENVIRONMENT_VAR = "NE_ENV"
#: The environment whose trader may only shadow or simulate (S-19).
STAGING_ENVIRONMENT = "staging"

#: The modes that make a day served IN STAGING (`alpha-engine-config-I12685`). `live` is
#: absent because staging never routes an order.
STAGING_SERVED_SESSION_MODES: tuple[str, ...] = ("shadow", "simulated")


def served_session_modes(environment: str | None) -> tuple[str, ...]:
    """The session modes that count as a served day in ``environment``.

    Anything but staging (case and spaces ignored) gets production's set, so a missing or
    misspelled selector leaves a simulated day UNCOUNTED.
    """
    if environment is not None and environment.strip().lower() == STAGING_ENVIRONMENT:
        return STAGING_SERVED_SESSION_MODES
    return SERVED_SESSION_MODES


def _trader_evidence_json_schema_extra(schema: dict[str, object]) -> None:
    """Sets `trader_evidence.v2.json`'s metadata and states its cross-field rules.

    `trading_days` equals `len(days_served)` and `session_modes` keys exactly those days. JSON
    Schema cannot express that, so it goes in `description` and `$comment` for a second
    implementation of the trader.
    """
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/nousergon/crucible/schemas/trader_evidence.v2.json"
    schema["title"] = "Crucible trader consumer evidence, v2"
    schema["$comment"] = (
        "trading_days MUST equal the number of distinct entries in days_served, "
        "days_served MUST be strictly increasing, session_modes MUST key exactly "
        "the days in days_served, and session_modes MUST NOT carry both `live` and "
        "`simulated` (one is prod-only, the other staging-only). JSON Schema cannot "
        "state any of the four, so a consumer validating against this file alone "
        "must check them itself."
    )
    schema["description"] = (
        "The trader's rolling account of the trading days it served on the v2 "
        "champion, written at the key `crucible.keys.TRADER_EVIDENCE_KEY` and read "
        "by the phase-4 gate clause `trader_one_week_on_v2_champion`. Cumulative, "
        "not dated: the question the clause asks is cumulative, and a dated artifact "
        "would make the gate reconstruct the count by listing — a second "
        "implementation of a number the trader already knows. "
        "additionalProperties: false because a field this reader does not understand "
        "is a field the producer expected it to act on."
    )


class TraderEvidenceBench(_Strict):
    """The ruled bench a run of served days was served under (`alpha-engine-config-I12024`).

    Part of the run's IDENTITY, beside `champion`: a day served with the M
    champion's alpha at weight zero is not a day served on that champion's
    forecast, so a bench filed, re-filed or lifted ends a run of days exactly
    as a promotion does.
    """

    key: str = Field(
        pattern=r"^slots/[a-z]/bench\.json$",
        description="The bench record's store key, `crucible.keys.slot_bench_key`.",
    )
    digest: str = Field(
        pattern=r"^sha256:[0-9a-f]{64}$",
        description="The record's content address (`crucible.bench.SlotBench.digest`) "
        "when the days were served. A different digest is a different bench.",
    )


class TraderEvidenceDocument(_Strict):
    """`trader/evidence.json` — the trader's own record, and the gate's evidence."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_trader_evidence_json_schema_extra,
    )

    schema_version: Literal["trader_evidence.v2"] = Field(
        description="Version of THIS schema. A consumer that cannot read the version "
        "refuses the document rather than guessing. v2 added the REQUIRED "
        "`session_modes`; no v1 document was ever written to the "
        "production store, so nothing reads v1."
    )
    slot: Literal["m"] = Field(
        description="The slot whose champion was served. Closed to `m`: "
        "`predictions/{trading_day}.json` is the M contract specifically, and the R "
        "and U champions serve their own keys."
    )
    champion: str = Field(
        min_length=1,
        description="The arm id served across `days_served`. A promotion ENDS a run of "
        "days: the trader starts a new count under the new arm rather than carrying the "
        "old one forward, because 'a week on the v2 champion' is a week on ONE champion.",
    )
    trading_days: int = Field(
        ge=0,
        description="Count of NYSE trading days served on this champion (§4.12) — five "
        "to a week, and a holiday week is still one week. The field the gate reads. It "
        "is required to equal len(days_served), so it cannot be inflated without "
        "inventing the days to support it.",
    )
    days_served: list[str] = Field(
        description="The trading days themselves, strictly increasing. Carried beside "
        "the count so the count is checkable rather than asserted — the "
        "shape of a suite that only ever tests the happy path, one contract out.",
    )
    session_modes: dict[str, SessionModeLiteral] = Field(
        description="How each day in `days_served` was served: `shadow` (champion "
        "resolved, book built, day recorded, no order sent), `live` (the same, "
        "with orders routed) or `simulated` (staging only: the same book filled at "
        "the session close by a router that cannot reach a broker). Keys are "
        "exactly `days_served`. In production shadow and live count as served "
        "(`crucible.models.SERVED_SESSION_MODES`, Brian's ruling of 2026-09-24 on "
        "the trader-runtime decision) and simulated never does; in staging shadow "
        "and simulated count and live never does "
        "(`crucible.models.STAGING_SERVED_SESSION_MODES`). The mode is recorded so "
        "the gate can report how the counted days were served rather than let the "
        "count blur them.",
    )
    calendar_date: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="Wall-clock date this document was last written. Provenance only, "
        "never a key (§4.12).",
    )
    alpha_bench: TraderEvidenceBench | None = Field(
        default=None,
        description="The ruled bench (`slots/{slot}/bench.json`) every day in "
        "`days_served` was served under, with the M champion's alpha at weight zero "
        "by ruling. OMITTED when the days were served on the "
        "champion's own forecast. Additive and optional, so every document written "
        "before it existed still reads as v2; a writer omits it rather than writing "
        "null, so a reader that predates it refuses only a benched document — the one "
        "it could not grade.",
    )

    def shadow_days(self) -> list[str]:
        """The served days that were shadow sessions, in `days_served` order."""
        return [day for day in self.days_served if self.session_modes[day] == "shadow"]

    def simulated_days(self) -> list[str]:
        """The days filled by the staging simulated router, in `days_served` order."""
        return [day for day in self.days_served if self.session_modes[day] == "simulated"]

    @model_validator(mode="after")
    def _count_is_supported_by_the_days(self) -> TraderEvidenceDocument:
        """The count and the day list agree, and the days are real and ordered."""
        for day in self.days_served:
            try:
                dt.date.fromisoformat(day)
            except ValueError as exc:
                # Re-raised to name WHICH entry is malformed; `fromisoformat` does not.
                raise ValueError(
                    f"days_served carries {day!r}, which is not a calendar date. Every "
                    "entry is a NYSE trading day (§4.12), and a shape-only check would "
                    "accept 2026-02-31."
                ) from exc
        if len(set(self.days_served)) != len(self.days_served):
            raise ValueError(
                "days_served repeats a trading day. A session served twice is one day, "
                "and counting it twice is how a four-day week reads as five."
            )
        if list(self.days_served) != sorted(self.days_served):
            raise ValueError(
                "days_served is not strictly increasing. An out-of-order list is either "
                "a merge of two records or a hand edit, and neither is evidence."
            )
        if self.trading_days != len(self.days_served):
            raise ValueError(
                f"trading_days={self.trading_days} but days_served carries "
                f"{len(self.days_served)} day(s). The count the gate reads must be "
                "supported by the days that produced it."
            )
        unmoded = sorted(set(self.days_served) - set(self.session_modes))
        stray = sorted(set(self.session_modes) - set(self.days_served))
        if unmoded or stray:
            raise ValueError(
                f"session_modes must key exactly days_served: no mode for {unmoded}, a "
                f"mode for {stray} which was not served. A day with no recorded mode "
                "cannot say whether an order left the trader on it."
            )
        recorded = set(self.session_modes.values())
        if {"live", "simulated"} <= recorded:
            raise ValueError(
                "session_modes carries both `live` and `simulated` days. A live day is "
                "routed, which only production does; a simulated day is filled by a "
                "router that cannot reach a broker, which only staging does. One record "
                "holding both is two environments' evidence merged, and a simulated fill "
                "must never be read beside a routed one."
            )
        return self


# ── metron_consumers.yaml (alpha-engine-config-I10739) ─────────────────────


#: The schedule owners a producer can run under, as symbols: this repository holds no
#: infrastructure names. `v1_orchestration` is the only one phase 4 tears down
#: (`alpha-engine-config-I9760`).
ScheduleOwnerLiteral = Literal[
    # The v1 Step Functions, which PHASE 4 DISABLES. An artifact whose only producer runs here
    # is what this register exists to catch.
    "v1_orchestration",
    # The standalone data-collection stack that nousergon-data owns.
    "data_collection_stack",
    # A systemd timer on the shared application host. Outside every stack.
    "host_timer",
    # The trader's own box (component 3), which keeps running past phase 4.
    "trader_host",
    # This harness's own scheduler (component 2).
    "v2_dispatcher",
    # A trigger outside the v1 stack that is administratively disabled. Phase 4 neither causes
    # nor fixes that, so it does not fail the clause, which names every paused row.
    "paused_outside_v1",
    # Nothing starts it.
    "none",
]

#: What phase 4 leaves behind for one Metron-read artifact.
Phase4DispositionLiteral = Literal[
    # Its producer schedule is not in `v1_orchestration` and never was.
    "survives",
    # Its schedule moved to the surviving owner that `schedule_owner` names.
    "rehomed",
    # The Metron feature retires instead (`architecture.d/146` rule 4). Requires `ruling`.
    "retired_by_ruling",
    # Undecided, which FAILS the gate. Every new row starts here.
    "unresolved",
]

#: The owners phase 4 disables.
PHASE4_RETIRED_SCHEDULE_OWNERS: frozenset[str] = frozenset({"v1_orchestration"})


class MetronConsumerRow(_Strict):
    """One artifact Metron reads, and what produces it.

    A declaration, because this package cannot enumerate another repository's readers.
    `reader` cites the Metron file and line, and the document carries the commit swept.
    """

    object_key: str = Field(
        description="the object key Metron reads, relative to the shared research "
        "bucket. The BUCKET is never named here (`AGENTS.md`, 'Visibility')."
    )
    reader: str = Field(
        description="the Metron `path:line` that reads it — the provenance a later "
        "reader re-verifies the row against."
    )
    producer: str = Field(
        description="`repo:path` of the code that writes it, or the empty string when "
        "the sweep found no writer at all."
    )
    schedule_owner: ScheduleOwnerLiteral = Field(
        description="WHO starts the producer, as a symbol. `none` is a legitimate "
        "value and is not the same as an unresolved disposition."
    )
    phase4_disposition: Phase4DispositionLiteral = Field(
        description="what phase 4 leaves behind for this artifact."
    )
    ruling: str = Field(
        default="",
        description="the ruling that retired the feature. Required when "
        "`phase4_disposition` is `retired_by_ruling`, because a retirement nobody "
        "can trace back to Brian is an agent retiring a product feature.",
    )
    note: str = Field(default="", description="anything a later reader would need.")

    @model_validator(mode="after")
    def _disposition_agrees_with_owner(self) -> MetronConsumerRow:
        if self.phase4_disposition == "retired_by_ruling" and not self.ruling.strip():
            raise ValueError(
                f"{self.object_key!r} is `retired_by_ruling` with no `ruling`. Retiring "
                "a Metron feature is Brian's call (`architecture.d/146` rule 4); a row "
                "may not clear this gate by asserting a ruling it cannot name."
            )
        if self.phase4_disposition == "rehomed" and self.schedule_owner in (
            PHASE4_RETIRED_SCHEDULE_OWNERS | {"none"}
        ):
            raise ValueError(
                f"{self.object_key!r} is `rehomed` but `schedule_owner` is "
                f"{self.schedule_owner!r}. Rehomed means the schedule moved to an owner "
                "phase 4 leaves running; this row says it did not move."
            )
        if self.phase4_disposition == "survives" and self.schedule_owner in (
            PHASE4_RETIRED_SCHEDULE_OWNERS
        ):
            raise ValueError(
                f"{self.object_key!r} is `survives` but its schedule owner "
                f"{self.schedule_owner!r} is one phase 4 disables."
            )
        return self


class MetronConsumerRegisterDocument(_Strict):
    """``metron_consumers.yaml`` (`alpha-engine-config-I10739`).

    Graded by phase 4's `metron_read_artifacts_have_surviving_producer` clause.
    """

    schema_version: Literal["metron_consumer_register.v1"] = Field(
        description="version of THIS schema."
    )
    reviewed_on: dt.date = Field(
        description="the date the sweep behind these rows was taken. Reported in the "
        "clause detail so a reading is never separated from the age of what it read."
    )
    metron_commit: str = Field(
        min_length=7,
        description="the Metron commit the `reader` citations were resolved against. "
        "Without it a row's provenance is unverifiable and the register is prose.",
    )
    inventory_doc: str = Field(
        min_length=1,
        description="the private-docs inventory this register is the machine-readable "
        "half of. The analysis lives there; only what the gate reads lives here.",
    )
    reads: list[MetronConsumerRow] = Field(
        description="every artifact Metron reads. WRITES are out of scope: Metron's own "
        "writes cannot be orphaned by phase 4."
    )

    @model_validator(mode="after")
    def _non_empty_and_unique(self) -> MetronConsumerRegisterDocument:
        # Metron does read things, so an empty register is a broken build.
        if not self.reads:
            raise ValueError(
                "the Metron consumer register is empty. A property over an empty set "
                "is vacuously true, which is precisely how this guard would read green "
                "over the gap it exists for."
            )
        seen: set[str] = set()
        for row in self.reads:
            if row.object_key in seen:
                raise ValueError(f"duplicate row for {row.object_key!r}")
            seen.add(row.object_key)
        return self


# ── The dispatch's terminal record ─────────────────────────────────────────
# How the request in `DispatchRecordDocument` ENDED, written by the box's own exit path
# (`alpha-engine-config-I11050`).


#: The closed `exit_class` vocabulary. `spot_reclaimed` means dispatch again; everything else
#: means investigate. `refused` is argparse's exit 2, a malformed DISPATCH. With
#: `bootstrap_failed` the box died before `crucible` was installed, so the shell writes it.
DISPATCH_EXIT_CLASSES: Final[tuple[str, ...]] = (
    "ok",
    "failed",
    "spot_reclaimed",
    "bootstrap_failed",
    "refused",
)

#: The one class for which another attempt is owed (`alpha-engine-config-I11051`). The box
#: writes no manifest because the dispatcher will relaunch; `redispatch_expected` records
#: that promise and `crucible.alerts` pages when it is not kept.
DISPATCH_EXIT_CLASS_RECLAIMED: Final[str] = "spot_reclaimed"

#: How much of the box console the record carries. Bounded because every sweep reads it; the
#: full console is in CloudWatch under `log_group`/`log_stream`.
DISPATCH_EXIT_CONSOLE_TAIL_MAX = 4000


class DispatchExitDocument(_Strict):
    """`dispatch_exit.v1`, at
    `runs/_dispatch/{job}/{dispatch_id}.exit.json` (`crucible.keys.
    dispatch_exit_key`), written by `crucible.dispatch_exit` from the box's
    EXIT trap — and by the bootstrap shell when the box died before the wheel
    was installed.

    **Why this document exists** (`alpha-engine-config-I11050`). An absence
    page could say *no manifest*; it could not say *why*, and it ended by
    telling a human to go and look at a box that EC2 had already purged. The
    evidence was never missing — every dispatched instance shipped a complete
    CloudWatch stream — but nothing joined the three surfaces that each knew
    the instance id. This is the join, written by the only party that knows
    its own exit code before the process ends.

    **It does not replace the manifest.** `crucible/AGENTS.md` rule 1
    ("manifest or it did not happen") is unchanged: a run that produced
    something writes a manifest, and `manifest_written` here RECORDS whether
    it did rather than standing in for it. The one path that deliberately
    writes no manifest — a spot-reclaimed attempt, suppressed so two attempts
    cannot both claim one key — is exactly the path this document makes
    honest.

    Every field is required and nullable rather than optional with a default,
    the same rule `SignalsRow` states: an omitted field is indistinguishable
    from a forgotten one.
    """

    schema_version: Literal["dispatch_exit.v1"]
    dispatch_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description="the dispatch this record terminates — the same path segment "
        "`crucible.keys.dispatch_key` writes the REQUEST under, which is what joins "
        "the two documents.",
    )
    instance_id: str = Field(
        min_length=1,
        description="the box. It is also the CloudWatch stream name, which is how a "
        "reader gets from this record to the full console without deriving anything.",
    )
    job: str = Field(min_length=1)
    argv: str = Field(
        description="what the box was actually told to run, verbatim. Empty is legal "
        "(a handler taking no arguments); absent is not."
    )
    exit_code: int = Field(
        description="the process exit status the trap observed. 143 is a signal exit "
        "(128+SIGTERM), which on this substrate is a reclaim or a shutdown."
    )
    exit_class: Literal["ok", "failed", "spot_reclaimed", "bootstrap_failed", "refused"]
    last_error_line: str | None = Field(
        description="the last line of the console that names a failure, or `null` when "
        "the box exited clean. This is what an absence page renders, so a page names a "
        "cause in the words the box used rather than in the detector's."
    )
    console_tail: str | None = Field(
        description="the last "
        f"{DISPATCH_EXIT_CONSOLE_TAIL_MAX} characters of the box console, or `null` "
        "when there was none. Bounded — see DISPATCH_EXIT_CONSOLE_TAIL_MAX."
    )
    log_group: str | None
    log_stream: str | None
    expected_manifest_key: str | None = Field(
        # Written by the box, because a second derivation once graded a job against a key nothing
        # writes (`alpha-engine-config-I11048`).
        description="the key this dispatch's manifest binds to, as the BOX resolved it "
        "— the authoritative answer to 'which manifest', written by the party that "
        "actually wrote (or did not write) it."
    )
    manifest_written: bool = Field(
        description="did this attempt write its manifest? `false` with "
        "`exit_class: spot_reclaimed` is the DECLARED suppression; `false` with any "
        "other class is a run that died before it could record itself."
    )
    redispatch_expected: bool = Field(
        # Without it an unkept promise looks like a successful re-dispatch
        # (`alpha-engine-config-I11051`).
        description="did this attempt end declaring that another attempt is owed? A "
        "reclaimed attempt writes no manifest because another one will; this is that "
        "promise, recorded where a detector can check whether it was kept."
    )
    next_attempt_dispatch_id: str | None = Field(
        description="the dispatch id the successor attempt will be recorded under when "
        "`redispatch_expected` is true and this attempt could name it, else `null`. A "
        "detector that has it checks one key instead of listing a prefix."
    )
    attempts: list[AttemptRow] | None = Field(
        description="this dispatch's attempt ladder as the box was told it "
        "(`CRUCIBLE_DISPATCH_ATTEMPTS`), or `null` on a bootstrap failure that never "
        "read it."
    )
    finished_at_utc: str = Field(
        pattern=_UTC_TIMESTAMP_PATTERN,
        description="RFC 3339, UTC, `Z`. When the trap ran — which is the only instant "
        "a reader can age this record against.",
    )

    @model_validator(mode="after")
    def _the_class_and_the_code_must_agree(self) -> DispatchExitDocument:
        # Every consumer splits on `exit_class`, so an `ok` with a non-zero code would silence a
        # page for a failed run. Raised, never repaired.
        if self.exit_class == "ok" and self.exit_code != 0:
            raise ValueError(
                f"exit_class 'ok' with exit_code {self.exit_code}: an exit record whose "
                "class contradicts its code cannot be graded, and every consumer splits "
                "on the class."
            )
        if self.exit_class != "ok" and self.exit_code == 0:
            raise ValueError(
                f"exit_class {self.exit_class!r} with exit_code 0: same contradiction, "
                "the other way round."
            )
        if self.exit_class == "refused" and self.exit_code != 2:
            raise ValueError(
                "exit_class 'refused' is argparse's usage exit and is exit_code 2; "
                f"got {self.exit_code}."
            )
        if self.redispatch_expected and self.exit_class != DISPATCH_EXIT_CLASS_RECLAIMED:
            raise ValueError(
                "redispatch_expected is true only on the reclaimed path: it is the "
                "promise the manifest suppression is made on, and declaring it "
                f"anywhere else would owe an attempt nothing launches. Class was "
                f"{self.exit_class!r}."
            )
        # `ok` with `manifest_written: false` is deliberately NOT refused
        # (`alpha-engine-config-I11050`). The clauses above are contradictions within the document;
        # this is a real state of the world, and refusing it means no record is written at all.
        # `crucible.alerts._exit_record_classification` pages on it.
        return self
