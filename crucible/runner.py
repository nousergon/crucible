"""The job wrapper. Every job in the system runs through :func:`run_job` (plan §4.2, §4.6,
§9.2).

The one guarantee: **a job writes its manifest, whether it succeeds or dies.** The write
sits in a ``finally``, never behind an ``except``, so a failure is recorded and then still
propagates to the scheduler.

There are exactly two statuses, derived from whether the callable returned or raised. A
job cannot ask for another one (§11.1). The manifest is validated before it is written.

`nousergon_lib.run_manifest` is a sibling of this module, not a replacement: it has
another schema, a third status, identifies outputs by S3 ETag and lacks the retry ladder,
the spot guard and the fallback manifest. Only the contract-neutral
`nousergon_lib.run_identity` is imported here (`alpha-engine-config-I10810`).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import resource as posix_resource
import shutil
import signal
import sys
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from nousergon_lib import run_identity as _run_identity

from crucible.calendar import assert_trading_day, resolve_trading_day
from crucible.keys import calendar_day_discriminator
from crucible.manifest import (
    RUN_MANIFEST_SCHEMA_VERSION,
    STATUSES,
    ManifestValidationError,
    load_schema,
    manifest_key,
    validate,
    write_manifest,
)
from crucible.runmode import resolve_run_mode
from crucible.store import Store, capture_ledger_of, is_capturing, sha256_hex

__all__ = [
    "MAX_ATTEMPTS",
    "CODE_SHA_ENV",
    "CodeShaError",
    "DISPATCH_ATTEMPTS_ENV",
    "DispatchAttemptsError",
    "EXPECTED_MANIFEST_KEY_FILE",
    "RELEASE_MANIFEST_ENV",
    "ReleaseManifestError",
    "RunContext",
    "STATE_DIR_ENV",
    "SPOT_INTERRUPTION_REASON",
    "SpotInterruptionError",
    "TRANSIENT_CLASSIFIERS",
    "TURNOVER_TOLERANCE",
    "classify_transient",
    "invocation_discriminator",
    "rebind_trading_day",
    "resolve_dispatch_attempts",
    "resolve_code_sha",
    "resolve_release_manifest",
    "run_job",
    "spot_interruption_guard",
]

#: One retry, never a loop (§11 risk 2). A transient fault that survives a fresh attempt is
#: not transient.
MAX_ATTEMPTS = 2


class SpotInterruptionError(BaseException):
    """The instance is being reclaimed.

    A BaseException, so that a job's own `except Exception` cannot swallow the reclamation
    and keep writing to a machine that is about to disappear.
    """


@contextmanager
def spot_interruption_guard() -> Iterator[None]:
    """Turn SIGTERM into :class:`SpotInterruptionError` for the duration.

    Without this the process dies with no manifest. AWS announces a reclamation on IMDS and
    sends no signal; the box's own shell polls IMDS and signals this process
    (`alpha-engine-config-I10438`). What the raise leads to on a dispatched box is in
    :func:`run_job`.

    Restores the previous handler on exit. Signal handlers can only be installed on the main
    thread; elsewhere this does nothing rather than refuse the job.
    """

    def _handler(signum: int, frame: Any) -> None:
        raise SpotInterruptionError(
            f"spot_interruption: received signal {signum}; the instance is being reclaimed"
        )

    try:
        previous = signal.signal(signal.SIGTERM, _handler)
    except ValueError:
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


#: The declared transient class (§11 risk 2): (reason, exception type names, message
#: substrings), where a match on either claims the failure. Anything else pages at once.
#: The reasons are the manifest schema's `attempts[].reason` enum. This tuple grows only by
#: PR, with the failure named: a class that is easy to widen ends up hiding a real defect.
SPOT_INTERRUPTION_REASON = "spot_interruption"

TRANSIENT_CLASSIFIERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        SPOT_INTERRUPTION_REASON,
        ("SpotInterruptionError",),
        ("spot_interruption", "instance is being reclaimed"),
    ),
    (
        "provider_timeout",
        ("ReadTimeout", "ConnectTimeout", "ReadTimeoutError", "TimeoutError"),
        ("provider_timeout", "read timeout", "connection timed out"),
    ),
    (
        "provider_5xx",
        (),
        (
            "provider_5xx",
            " 500",
            " 502",
            " 503",
            " 504",
            "internal server error",
            "bad gateway",
            "service unavailable",
        ),
    ),
    (
        "s3_throttling",
        ("SlowDown",),
        ("s3_throttling", "slowdown", "requestlimitexceeded", "reduce your request rate"),
    ),
)


def classify_transient(exc: BaseException) -> str | None:
    """The declared transient class of ``exc``, or None, which pages immediately."""
    names = {type(exc).__name__, *(b.__name__ for b in type(exc).__mro__)}
    haystack = f"{type(exc).__name__}: {exc}".lower()
    for reason, types, needles in TRANSIENT_CLASSIFIERS:
        if names & set(types):
            return reason
        if any(n in haystack for n in needles):
            return reason
    return None


#: The attempt ladder of this dispatch, exported by the box shell as JSON:
#: `[{"n": 1, "reason": "initial"}]` first, with a `spot_interruption` row added on the box
#: that replaces a reclaimed one (`alpha-engine-config-I10732`). Its presence also says that
#: the dispatcher re-launches a reclaimed box, so :func:`run_job` does not retry a spot
#: interruption itself. Absent on a laptop and in CI.
DISPATCH_ATTEMPTS_ENV = "CRUCIBLE_DISPATCH_ATTEMPTS"


class DispatchAttemptsError(RuntimeError):
    """`$CRUCIBLE_DISPATCH_ATTEMPTS` is set but is not a well-formed ladder.

    Raised before the job body runs, so no guessed history reaches `attempts[]`.
    """


def resolve_dispatch_attempts() -> list[dict[str, Any]] | None:
    """The attempt rows the dispatcher declared for this box, or None without a dispatcher.

    Checked against the manifest's `AttemptRow` shape: `n` counts from 1 without a gap,
    `initial` first, a declared transient class after, at most :data:`MAX_ATTEMPTS` rows.
    """
    raw = os.environ.get(DISPATCH_ATTEMPTS_ENV)
    if raw is None:
        return None
    try:
        rows = json.loads(raw)
    except ValueError as exc:
        raise DispatchAttemptsError(f"{DISPATCH_ATTEMPTS_ENV}={raw!r} is not JSON: {exc}") from exc
    declared = {reason for reason, _types, _needles in TRANSIENT_CLASSIFIERS}
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ATTEMPTS:
        raise DispatchAttemptsError(
            f"{DISPATCH_ATTEMPTS_ENV}={raw!r} must be a list of 1..{MAX_ATTEMPTS} attempt rows"
        )
    for n, row in enumerate(rows, start=1):
        well_formed = (
            isinstance(row, dict)
            and set(row) == {"n", "reason"}
            and row["n"] == n
            and (row["reason"] == "initial" if n == 1 else row["reason"] in declared)
        )
        if not well_formed:
            raise DispatchAttemptsError(
                f"{DISPATCH_ATTEMPTS_ENV}={raw!r}: row {n} is {row!r}; expected "
                f"{{'n': {n}, 'reason': "
                + ("'initial'" if n == 1 else f"one of {sorted(declared)}")
                + "}"
            )
    return [dict(row) for row in rows]


#: The commit the installed wheel was built from. The box exports it from the release,
#: because a wheel install has no git checkout to read.
CODE_SHA_ENV = "CRUCIBLE_CODE_SHA"

#: The digest of the hash-locked wheelhouse this process was installed from
#: (`crucible.wheelhouse.wheelhouse_digest`), so a manifest names its dependencies and not
#: only its code (`alpha-engine-config-I10812`).
WHEELHOUSE_DIGEST_ENV = "CRUCIBLE_WHEELHOUSE_DIGEST"

#: The slack `RunContext.record_turnover` allows above a budget, relative and absolute. The
#: same slack `crucible.portfolio` puts on the turnover constraint.
TURNOVER_TOLERANCE = 1e-6

#: The `release_manifest.v1` digest this run executes under, exported by the box from its
#: environment's release pointer. The soak gate counts a staging run toward a digest only
#: when the run's manifest names it (`alpha-engine-config-I12517`).
RELEASE_MANIFEST_ENV = "CRUCIBLE_RELEASE_MANIFEST"


class ReleaseManifestError(ValueError):
    """`$CRUCIBLE_RELEASE_MANIFEST` is set but is not a sha256 hex digest."""


def resolve_release_manifest() -> str | None:
    """The release manifest digest this run executes under, or ``None`` when none was set.

    A malformed value is refused before any work: in the manifest it would fail validation on
    the primary write and on the fallback, and the run would leave no manifest at all.
    """
    value = os.environ.get(RELEASE_MANIFEST_ENV, "")
    if not value:
        return None
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ReleaseManifestError(
            f"${RELEASE_MANIFEST_ENV}={value!r} is not a sha256 hex digest (64 lowercase hex "
            "characters); the bootstrap exports it from the release pointer's `digest`"
        )
    return value


#: Raised when `code_sha` is not a real, measured commit: never defaulted around, and raised
#: before `run_job` writes anything. The library's own class, so this name and
#: `resolve_code_sha` agree on what they raise.
CodeShaError = _run_identity.CodeShaError


def resolve_code_sha() -> str:
    """The commit of the running crucible tree, or raise :class:`CodeShaError`.

    `$CRUCIBLE_CODE_SHA` wins when set; otherwise `git rev-parse HEAD` in the tree this
    module ships from. Anything but a real 40-character sha is refused.
    """
    return _run_identity.resolve_code_sha(
        env_var=CODE_SHA_ENV,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )


def _utc(now: dt.datetime) -> str:
    return now.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


#: What EC2's `instance-life-cycle` metadata can answer.
_LIFECYCLE_VALUES = ("spot", "on-demand")


def _spot_lifecycle() -> tuple[bool, bool]:
    """``(spot, escalated_to_on_demand)`` from `$CRUCIBLE_LIFECYCLE`, set by the box shell.

    Every dispatch asks for spot first and takes on-demand only on a capacity error, so
    `on-demand` always means an escalation (`alpha-engine-config-I10328`).

    Unset means no box shell ran this process (a laptop, CI) and reads as ``(False, False)``.
    Any other unknown value raises: both fields are required booleans, so a default would
    claim a measurement nobody took.
    """
    lifecycle = os.environ.get("CRUCIBLE_LIFECYCLE")
    if lifecycle is None:
        return False, False
    if lifecycle not in _LIFECYCLE_VALUES:
        raise RuntimeError(
            f"CRUCIBLE_LIFECYCLE={lifecycle!r} is not one of {_LIFECYCLE_VALUES}. The box "
            "shell's IMDS read for /latest/meta-data/instance-life-cycle failed or returned "
            "something crucible.runner does not recognise, and resource.spot/"
            "resource.escalated_to_on_demand cannot be defaulted without asserting a "
            "measurement nobody took (repo rule 5) — the run fails rather than files a "
            "manifest that claims to know."
        )
    return lifecycle == "spot", lifecycle == "on-demand"


def _measured_mem_peak_mb() -> float:
    """Peak resident set size of this process so far, in MB.

    `ru_maxrss` is a running maximum, in kilobytes on Linux and in bytes on Darwin.
    """
    peak = posix_resource.getrusage(posix_resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(peak / divisor, 3)


def _measured_disk_free_mb(path: str = "/") -> float:
    """Free space on the filesystem ``path`` lives on, in MB."""
    return round(shutil.disk_usage(path).free / (1024.0 * 1024.0), 3)


def _initial_resource() -> dict[str, Any]:
    """The `resource` block's starting values. `_write_manifest` overwrites
    `mem_peak_mb` and `disk_free_mb` with measurements at write time.
    """
    spot, escalated = _spot_lifecycle()
    return {
        "instance_type": os.environ.get("CRUCIBLE_INSTANCE_TYPE", "local"),
        "spot": spot,
        "escalated_to_on_demand": escalated,
        "interruptions": 0,
        "mem_peak_mb": 0.0,
        "disk_free_mb": 0.0,
    }


@dataclass
class RunContext:
    """What a job is handed, and the only way it contributes to its manifest.

    Every method here adds telemetry. None of them can change the status.
    """

    run_id: str
    job: str
    trading_day: dt.date
    calendar_date: dt.date
    store: Store
    seed: int
    started: dt.datetime

    #: `live` or `replay`, set by `run_job` from the invocation, never from a date and never by
    #: the job body. The empty default is no legal value: a context that never got a mode fails
    #: validation.
    run_mode: str = ""

    #: Set by `run_job` from its own `discriminator` argument. None for a job that writes at
    #: most one manifest per trading day.
    discriminator: str | None = None

    #: Set by `run_job`: an operator override of the instant the job's own logic reasons from
    #: (`alpha-engine-config-I10125`). `started` and `finished` stay the real clock. None is
    #: omitted from the manifest, not written as null.
    now_override: dt.datetime | None = None

    #: Set by `run_job`: the capability class every LLM call of this run is redirected to, for
    #: an induced router fault (plan §10.7 fault 3, `alpha-engine-config-I10343`). It is on the
    #: manifest, so an induced failure is never mistaken for a real one.
    fault_capability_class: str | None = None
    #: The provider-call ledger of a rehearsal, or `None` on a real run
    #: (`alpha-engine-config-I11012`). Set by `run_job` when the store is a capturing one;
    #: `crucible.llm.call` then builds a client that cannot reach a provider. Typed `Any` so
    #: that this module does not import `crucible.llm`.
    provider_capture: Any = None

    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    rows_in: int = 0
    rows_out: int = 0
    rows_rejected: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float = 0.0
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    #: The arm the next `record_llm_call` is attributed to. Set only through `scoring_arm`,
    #: which also restores it, so a job cannot forget to clear it.
    _current_arm_id: str | None = field(default=None, repr=False)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    #: Set at most once, through `record_turnover`, by a job that moves a book. None is omitted
    #: from the manifest.
    turnover: dict[str, float | bool] | None = None
    attempts: list[dict[str, Any]] = field(default_factory=lambda: [{"n": 1, "reason": "initial"}])
    #: True when this attempt itself ended on a spot interruption and will not be retried, so
    #: that no row in `attempts[]` counts it (`alpha-engine-config-I10520`). `_write_manifest`
    #: adds it to the count taken from `attempts[]`.
    spot_interruption_observed: bool = False
    #: `mem_peak_mb` and `disk_free_mb` are placeholders until `_write_manifest` measures them.
    resource: dict[str, Any] = field(default_factory=_initial_resource)

    def set_status(self, status: str) -> None:
        """Always raises, so that an attempt to declare a status is loud and easy to find."""
        raise ValueError(
            f"a job cannot set its own status (asked for {status!r}). The status is "
            f"derived from whether the job returned or raised, and is one of {STATUSES}. "
            "A job with nothing to do still produced a complete, correct result — that "
            "is `ok` — and a job that could not do its work raises."
        )

    def record_input(self, key: str, payload: bytes, schema_version: str = "v1") -> None:
        self.inputs.append(
            {"key": key, "sha256": sha256_hex(payload), "schema_version": schema_version}
        )

    def record_output(self, key: str, payload: bytes, schema_version: str = "v1") -> None:
        """Write ``payload`` to the store and record it as an output."""
        # Hashed here: what a store write returns is not promised to be a content digest (see
        # `record_output_cas`).
        self.store.put_bytes(key, payload)
        self.outputs.append(
            {"key": key, "sha256": sha256_hex(payload), "schema_version": schema_version}
        )

    def record_rows(self, *, rows_in: int, rows_out: int) -> None:
        self.rows_in = rows_in
        self.rows_out = rows_out

    def record_rejected(self, reason: str, count: int) -> None:
        """Record rejected rows with their reason, always (§9.2 class 4).

        An over-long reason raises here instead of being cut. The job wrote it and can shorten
        it; past the schema's cap the manifest would fail validation and the fallback would drop
        every field the job contributed (`alpha-engine-config-I10484`).
        """
        if not reason:
            raise ValueError("a rejected-row entry needs a reason; a bare count is unactionable")
        cap = _schema_max_length("reason", defs="RejectedRow")
        if cap is not None and len(reason) > cap:
            raise ValueError(
                f"a rejected-row reason may be at most {cap} characters and this one is "
                f"{len(reason)}. Shorten it here — over the cap the manifest fails "
                "validation at write time and the fallback drops every job-contributed "
                f"field. Reason began: {reason[:120]!r}"
            )
        self.rows_rejected.append({"reason": reason, "count": count})

    def record_cost(self, usd: float) -> None:
        self.cost_usd += usd

    def record_llm_call(self, call: dict[str, Any]) -> None:
        """Record one LLM call and add its `usd` to the run's cost (§9.2 class 2).

        `arm_id` comes from the surrounding `scoring_arm`; a caller that sets it is refused.
        """
        if "arm_id" in call:
            raise ValueError(
                f"llm_calls row already carries arm_id={call['arm_id']!r}; "
                "record_llm_call derives it from the ambient `scoring_arm` scope and does "
                "not accept a caller-supplied value."
            )
        self.llm_calls.append({**call, "arm_id": self._current_arm_id})
        self.cost_usd += float(call.get("usd", 0.0))

    @contextmanager
    def scoring_arm(self, arm_id: str) -> Iterator[None]:
        """Attribute every `llm_calls[]` row recorded inside this block to `arm_id`.

        Two arms can share one call site, so the call site alone cannot say which arm spent.
        Nestable: the previous arm is restored on exit (`alpha-engine-config-I9920`).
        """
        if not arm_id:
            raise ValueError("scoring_arm needs a non-empty arm_id")
        previous = self._current_arm_id
        self._current_arm_id = arm_id
        try:
            yield
        finally:
            self._current_arm_id = previous

    def record_metric(self, metric: dict[str, Any]) -> None:
        """Record one MetricRecord (§9.2 class 5)."""
        self.metrics.append(metric)

    def record_turnover(self, *, value: float, budget: float) -> None:
        """Record the book turnover this run traded and the budget it had, at most once.

        ``breached`` is derived, so it cannot disagree with the two numbers. It uses the solver's
        own slack: a book exactly on its cap is not a breach (`alpha-engine-config-I13305`).
        """
        if self.turnover is not None:
            raise ValueError(f"run {self.run_id} ({self.job}) already recorded its turnover")
        if not (math.isfinite(value) and math.isfinite(budget)) or value < 0 or budget < 0:
            raise ValueError(
                f"turnover value {value!r} and budget {budget!r} must be finite and non-negative"
            )
        self.turnover = {
            "value": float(value),
            "budget": float(budget),
            "breached": bool(value > budget * (1.0 + TURNOVER_TOLERANCE) + TURNOVER_TOLERANCE),
        }

    def record_output_cas(
        self, key: str, expected: str, payload: bytes, schema_version: str = "v1"
    ) -> str:
        """Write ``payload`` at ``key`` by compare-and-swap, and record it as an output.

        For a pointer that more than one actor can write, such as a champion pointer:
        :meth:`record_output` would let the last writer win, and a bare `compare_and_swap` would
        leave the write out of `outputs[]`.

        Raises :class:`~crucible.store.PointerConflictError` on a lost race and never retries:
        the caller re-reads and decides. Returns the store's new version token, which is the
        `expected` of the caller's next conditional write.
        """
        version = self.store.compare_and_swap(key, expected, payload)
        # The content digest, never the version token `compare_and_swap` returned: on S3 that is
        # an ETag, which is not a sha256 (`alpha-engine-config-I9967`).
        self.outputs.append(
            {"key": key, "sha256": sha256_hex(payload), "schema_version": schema_version}
        )
        return version


def invocation_discriminator(ctx: RunContext) -> str:
    """The manifest discriminator of an on-demand job: one key per invocation.

    A job without a `dispatch` in `components.yaml` can run several times on one trading day,
    and each run would overwrite the last one's manifest (`alpha-engine-config-I11033`).

    Pass the function itself: ``run_job(..., discriminator=invocation_discriminator)``. It is
    resolved per attempt, so a retried run is filed under the attempt that wrote it.

    The key cannot be known before the run starts, so a reader lists
    :func:`crucible.keys.manifest_prefix`. Within one calendar day the keys sort in run order.
    """
    return calendar_day_discriminator(ctx.calendar_date, suffix=ctx.run_id)


def rebind_trading_day(ctx: RunContext, day: dt.date) -> RunContext:
    """A view of ``ctx`` bound to another session, sharing its telemetry lists.

    A range job (`data.heal`, `experiment.backfill`) writes one manifest, while each session
    in the range keys its artifacts to its own trading day.
    """
    return replace(ctx, trading_day=day)


#: Where the box's bootstrap keeps its per-run scratch files. Unset everywhere else.
STATE_DIR_ENV = "CRUCIBLE_STATE_DIR"

#: The file name `crucible.dispatch_exit` reads back out of that directory.
EXPECTED_MANIFEST_KEY_FILE = "manifest-key"


def _record_expected_manifest_key(ctx: RunContext) -> None:
    """Leave the key this attempt will write where the box's exit trap can read it.

    Does nothing off a box (`alpha-engine-config-I11050`).

    **A recorded swallow** (`crucible/AGENTS.md` rule 5). (a) Swallowed: the note could not be
    written, because the state dir is full or read-only. (b) The primary deliverable
    survives: the job still writes its manifest, and `crucible.alerts` derives the key from
    argv instead. (c) Recorded on stderr, which the box ships to its log stream.
    """
    state_dir = os.environ.get(STATE_DIR_ENV)
    if not state_dir:
        return
    key = manifest_key(ctx.job, ctx.trading_day.isoformat(), discriminator=ctx.discriminator)
    try:
        Path(state_dir).mkdir(parents=True, exist_ok=True)
        (Path(state_dir) / EXPECTED_MANIFEST_KEY_FILE).write_text(key, encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 - see docstring
        print(
            f"could not record the expected manifest key at {state_dir}: {exc!r}; the "
            "exit record will carry no expected_manifest_key and the absence detector "
            "will derive it from argv",
            file=sys.stderr,
        )


def run_job(
    job: str,
    fn: Callable[[RunContext], Any],
    *,
    store: Store,
    trading_day: dt.date | None = None,
    now: dt.datetime | None = None,
    seed: int | None = None,
    release_sha: str | None = None,
    transient_retry: bool = True,
    discriminator: str | Callable[[RunContext], str] | None = None,
    dry_run: bool = False,
    write_manifest: bool = True,
    run_mode: str | None = None,
    now_override: dt.datetime | None = None,
    fault_capability_class: str | None = None,
) -> RunContext:
    """Run ``fn`` as job ``job`` and write its manifest, whatever happens.

    Returns the :class:`RunContext` on success and re-raises on failure, after the manifest
    is written.

    ``trading_day`` is asserted when passed, never corrected; when omitted it is resolved
    from ``now``.

    ``discriminator`` separates several manifests of one job on one trading day. Pass a
    string when it is known up front, or a callable taking the fresh :class:`RunContext`.

    ``run_mode`` is `live` or `replay` and has no default: when omitted, ``$CRUCIBLE_RUN_MODE``
    must say it. It cannot be told from the date, and gates count live runs from this field
    (`alpha-engine-config-I9918`).

    **One retry, for the declared transient class** (:func:`classify_transient`), with a fresh
    context. One manifest is written either way, with both attempts in ``attempts[]``. This
    rests on jobs being idempotent. ``transient_retry=False`` turns the retry off.

    **A spot interruption on a dispatched spot box** is not retried here and writes no
    manifest while the ladder has room, whatever ``transient_retry`` says. The dispatcher
    re-launches the job on another box, and that box's manifest carries both attempts
    (`alpha-engine-config-I10732`).

    ``dry_run=True`` writes nothing for real. With a capturing store
    (`crucible.store.capturing`, what every CLI `--dry-run` resolves) the manifest is built,
    validated and recorded like every other write, so the reported keys equal those of a real
    run. With any other store no manifest is built and one line is printed. ``fn`` must
    itself avoid side effects outside ``store`` (`alpha-engine-config-I11012`).

    ``write_manifest=False`` is for a run that publishes nothing, such as `crucible gate`
    without `--publish`: it has no lineage to record, and the write would itself count as a
    human touch (`alpha-engine-config-I10576`).

    ``now_override`` is only recorded here; the job body gets it separately. It sets a run
    with an operator-chosen clock apart from a natural one (`alpha-engine-config-I10125`).

    ``fault_capability_class`` redirects this run's LLM calls to a class that never serves,
    and records it, to induce a router fault (`alpha-engine-config-I10343`).
    """
    started = now or dt.datetime.now(dt.UTC)
    # These four are resolved before any work, while refusing is still free. Raised later, they
    # would collide with the promise that every run leaves a manifest.
    resolved_run_mode = resolve_run_mode(run_mode)
    resolved_code_sha = resolve_code_sha()
    dispatch_attempts = resolve_dispatch_attempts()
    resolve_release_manifest()
    if trading_day is None:
        trading_day = resolve_trading_day(started)
    else:
        assert_trading_day(trading_day, context=manifest_key(job, trading_day.isoformat()))

    resolved_seed = seed if seed is not None else int(trading_day.strftime("%Y%m%d"))
    attempts: list[dict[str, Any]] = (
        dispatch_attempts if dispatch_attempts is not None else [{"n": 1, "reason": "initial"}]
    )

    while True:
        ctx = RunContext(
            run_id=_run_identity.new_run_id(dt.datetime.now(dt.UTC) if now is None else now),
            job=job,
            trading_day=trading_day,
            calendar_date=started.date(),
            store=store,
            seed=resolved_seed,
            started=started,
            run_mode=resolved_run_mode,
        )
        ctx.attempts = [dict(a) for a in attempts]
        ctx.discriminator = discriminator(ctx) if callable(discriminator) else discriminator
        ctx.now_override = now_override
        ctx.fault_capability_class = fault_capability_class
        # Keyed off the store, not off `dry_run`, so that a rehearsal's writes and its provider
        # calls are always captured together (`alpha-engine-config-I11012`).
        if is_capturing(store):
            # Imported here so that a job without a model does not load the LLM package.
            from crucible.llm import begin_provider_capture

            ctx.provider_capture = begin_provider_capture()

        # The cost sink files every row under this id. It must be set before `fn(ctx)` runs,
        # because the sink is cached at its first use, and again for every attempt, because each
        # has its own `run_id` (`alpha-engine-config-I9986`).
        os.environ["KREPIS_RUN_ID"] = ctx.run_id

        _record_expected_manifest_key(ctx)

        status = "ok"
        reason = ""
        transient: str | None = None
        redispatched = False
        try:
            # Installed here and not by each caller, so that no job can run unguarded.
            with spot_interruption_guard():
                fn(ctx)
        except BaseException as exc:
            # BaseException, because a spot reclamation arrives as one and needs its manifest too.
            status = "failed"
            reason = _reason_from(exc)
            exc_class = classify_transient(exc)
            if (
                exc_class == SPOT_INTERRUPTION_REASON
                and dispatch_attempts is not None
                and ctx.resource["spot"]
                and len(attempts) < MAX_ATTEMPTS
            ):
                # The dispatcher re-launches exactly this case: a spot box with room on the ladder.
                # So exactly one of the two writes the manifest (`alpha-engine-config-I10732`).
                redispatched = True
            elif transient_retry and len(attempts) < MAX_ATTEMPTS:
                transient = exc_class
            elif exc_class == SPOT_INTERRUPTION_REASON:
                # Terminal: no later attempt will add a row to `attempts[]` for this failure.
                ctx.spot_interruption_observed = True
            if transient is None:
                raise
        finally:
            # Written on both paths, except when another attempt will write it: two manifests at one
            # key would leave the answer to write ordering.
            if redispatched:
                print(
                    f"spot_interruption: {job} {ctx.trading_day.isoformat()} attempt "
                    f"{len(attempts)} was reclaimed on a spot box; no manifest written by "
                    f"this attempt — the dispatcher re-launches it ({DISPATCH_ATTEMPTS_ENV})",
                    file=sys.stderr,
                )
            elif transient is None:
                if dry_run and is_capturing(store):
                    # The same call a real run makes, so assembly, validation and the fallback are
                    # rehearsed too. The capturing store records the write
                    # (`alpha-engine-config-I11012`).
                    _write_manifest(
                        ctx,
                        store=store,
                        status=status,
                        reason=reason,
                        started=started,
                        now=now,
                        release_sha=release_sha,
                        code_sha=resolved_code_sha,
                    )
                    # One line and not the ledger, which `crucible.cli.main` renders once per
                    # invocation: a `weekly` arc runs many stages through here.
                    print(
                        f"dry_run: {job} {ctx.trading_day.isoformat()} — nothing written "
                        f"(status would have been {status!r}); "
                        f"{len(capture_ledger_of(store).writes)} write(s) captured so far"
                    )
                elif dry_run:
                    # A direct `run_job(dry_run=True)` with a plain store, from library code or a
                    # test.
                    print(
                        f"dry_run: {job} {ctx.trading_day.isoformat()} — no manifest written, "
                        f"no outputs recorded (status would have been {status!r})"
                    )
                elif not write_manifest:
                    # A real run that published nothing, so the line must not call it a dry run
                    # (`alpha-engine-config-I10576`).
                    print(
                        f"read-only: {job} {ctx.trading_day.isoformat()} — no manifest written "
                        f"(this invocation published nothing; status {status!r})"
                    )
                else:
                    _write_manifest(
                        ctx,
                        store=store,
                        status=status,
                        reason=reason,
                        started=started,
                        now=now,
                        release_sha=release_sha,
                        code_sha=resolved_code_sha,
                    )

        if transient is None:
            return ctx
        attempts.append({"n": len(attempts) + 1, "reason": transient})


def _write_manifest(
    ctx: RunContext,
    *,
    store: Store,
    status: str,
    reason: str,
    started: dt.datetime,
    now: dt.datetime | None,
    release_sha: str | None,
    code_sha: str,
) -> dict[str, Any]:
    """Assemble, validate and write one manifest. The single writer."""
    finished = dt.datetime.now(dt.UTC) if now is None else now
    # Measured now, after the job has done its work.
    ctx.resource["mem_peak_mb"] = _measured_mem_peak_mb()
    ctx.resource["disk_free_mb"] = _measured_disk_free_mb()
    # Derived, never a separate counter. `attempts[]` holds what caused a retry; the flag adds
    # an interruption that ended this attempt for good, so nothing is counted twice
    # (`alpha-engine-config-I10463`, `-I10520`).
    ctx.resource["interruptions"] = sum(
        1 for attempt in ctx.attempts if attempt.get("reason") == SPOT_INTERRUPTION_REASON
    ) + (1 if ctx.spot_interruption_observed else 0)
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": ctx.run_id,
        "job": ctx.job,
        "run_mode": ctx.run_mode,
        "trading_day": ctx.trading_day.isoformat(),
        "calendar_date": ctx.calendar_date.isoformat(),
        "status": status,
        # Fitted here because the runner renders it from an exception it cannot bound. Unfitted it
        # would fail validation, and the fallback would drop everything the job contributed.
        "reason": _fit(reason, _schema_max_length("reason")),
        "started": _utc(started),
        "finished": _utc(finished),
        "code_sha": code_sha,
        "release_sha": release_sha or os.environ.get("CRUCIBLE_RELEASE_SHA") or code_sha,
        "seed": ctx.seed,
        "inputs": ctx.inputs,
        "outputs": ctx.outputs,
        "rows_in": ctx.rows_in,
        "rows_out": ctx.rows_out,
        "rows_rejected": ctx.rows_rejected,
        "cost_usd": round(ctx.cost_usd, 6),
        "llm_calls": ctx.llm_calls,
        "resource": ctx.resource,
        "metrics": ctx.metrics,
        "attempts": ctx.attempts,
    }
    if ctx.discriminator is not None:
        # This field and those below are left out when unset, not written as null: the schema
        # declares them optional, not nullable.
        manifest["discriminator"] = ctx.discriminator
    if ctx.now_override is not None:
        manifest["now_override_utc"] = _utc(ctx.now_override)
    wheelhouse_digest = os.environ.get(WHEELHOUSE_DIGEST_ENV, "")
    if wheelhouse_digest:
        manifest["wheelhouse_digest"] = wheelhouse_digest
    release_manifest = resolve_release_manifest()
    if release_manifest is not None:
        manifest["release_manifest"] = release_manifest
    if ctx.turnover is not None:
        manifest["turnover"] = ctx.turnover
    if ctx.fault_capability_class is not None:
        manifest["fault_capability_class"] = ctx.fault_capability_class
    # The schema promises this but cannot check one field against another. It fails only if a
    # job's own bookkeeping, such as a negative `record_cost`, pulled the total down.
    llm_usd_total = round(sum(float(call.get("usd", 0.0)) for call in ctx.llm_calls), 6)
    if manifest["cost_usd"] + 1e-9 < llm_usd_total:
        raise ValueError(
            f"cost_usd ({manifest['cost_usd']}) is less than the sum of llm_calls[].usd "
            f"({llm_usd_total}) for run {ctx.run_id} ({ctx.job}). The schema's own "
            "description promises the runner asserts this; it must never be false."
        )
    key = manifest_key(ctx.job, ctx.trading_day.isoformat(), discriminator=ctx.discriminator)
    try:
        validate(manifest)
    except ManifestValidationError as exc:
        # A rejected manifest must still leave a record. See :func:`_minimal_failed_manifest`.
        manifest = _minimal_failed_manifest(
            ctx,
            status=status,
            reason=reason,
            started=started,
            finished=finished,
            detail=str(exc),
            code_sha=code_sha,
            release_sha=release_sha or os.environ.get("CRUCIBLE_RELEASE_SHA") or code_sha,
        )
        validate(manifest)
    # It adds the money-path chain link and validates again, so the bytes that land are the
    # bytes that were checked (`alpha-engine-config-I10414`).
    return write_manifest(store, key, manifest)


#: Everything a job contributes. The fallback drops all of it, because one of these is what
#: the validator rejected.
_FALLBACK_DROPPED_FIELDS = (
    "inputs",
    "outputs",
    "metrics",
    "llm_calls",
    "rows_in",
    "rows_out",
    "rows_rejected",
)


def _schema_max_length(field: str, *, defs: str | None = None) -> int | None:
    """The declared `maxLength` of a manifest field, or None. Read from the schema, so that the
    cap has one home.

    ``defs`` names a `$defs` entry to read from instead of the document root.
    """
    schema = load_schema()
    root = schema.get("$defs", {}).get(defs, {}) if defs else schema
    prop = root.get("properties", {}).get(field, {})
    cap = prop.get("maxLength")
    return int(cap) if isinstance(cap, int) else None


def _fit(text: str, cap: int | None) -> str:
    """``text`` shortened to ``cap``, with a visible marker where it was cut."""
    if cap is None or len(text) <= cap:
        return text
    marker = f" …[truncated to the schema's {cap}-character limit]"
    return text[: max(0, cap - len(marker))] + marker


def _minimal_failed_manifest(
    ctx: RunContext,
    *,
    status: str,
    reason: str,
    started: dt.datetime,
    finished: dt.datetime,
    detail: str,
    code_sha: str,
    release_sha: str,
) -> dict[str, Any]:
    """The manifest written when the real one does not validate.

    A validator that could stop the write would leave a failed run looking like one that was
    never attempted (`alpha-engine-config-I10410`). This keeps only the fields the runner
    computes itself, and `status` is always `failed`: a run whose own account is malformed
    has not succeeded. `reason` carries both the original reason and the validator's
    complaint.
    """
    rebuilt: dict[str, Any] = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": ctx.run_id,
        "job": ctx.job,
        "run_mode": ctx.run_mode,
        "trading_day": ctx.trading_day.isoformat(),
        "calendar_date": ctx.calendar_date.isoformat(),
        "status": "failed",
        "reason": _fit(
            (
                f"the manifest this run assembled does not validate, so this minimal "
                f"record stands in its place — every job-contributed field "
                f"({', '.join(_FALLBACK_DROPPED_FIELDS)}) is dropped, because one of "
                f"them is what was rejected. The validator said: {detail}. The run's "
                f"own status was {status!r}"
                + (f" with reason {reason!r}" if reason else " with no reason recorded")
            ),
            _schema_max_length("reason"),
        ),
        "started": _utc(started),
        "finished": _utc(finished),
        "code_sha": code_sha,
        "release_sha": release_sha,
        "seed": ctx.seed,
        "inputs": [],
        "outputs": [],
        "rows_in": 0,
        "rows_out": 0,
        "rows_rejected": [],
        "cost_usd": 0.0,
        "llm_calls": [],
        "resource": ctx.resource,
        "metrics": [],
        "attempts": ctx.attempts,
    }
    if ctx.discriminator is not None:
        rebuilt["discriminator"] = ctx.discriminator
    if ctx.now_override is not None:
        rebuilt["now_override_utc"] = _utc(ctx.now_override)
    wheelhouse_digest = os.environ.get(WHEELHOUSE_DIGEST_ENV, "")
    if wheelhouse_digest:
        rebuilt["wheelhouse_digest"] = wheelhouse_digest
    release_manifest = resolve_release_manifest()
    if release_manifest is not None:
        rebuilt["release_manifest"] = release_manifest
    if ctx.fault_capability_class is not None:
        rebuilt["fault_capability_class"] = ctx.fault_capability_class
    return rebuilt


def _reason_from(exc: BaseException) -> str:
    """An operator-readable cause that is never empty: type, message and innermost line."""
    kind = type(exc).__name__
    message = str(exc).strip()
    tb = exc.__traceback__
    location = ""
    if tb is not None:
        frames = traceback.extract_tb(tb)
        if frames:
            last = frames[-1]
            location = f" at {os.path.basename(last.filename)}:{last.lineno}"
    if message:
        return f"{kind}: {message}{location}"
    return f"{kind} raised with no message{location}"
