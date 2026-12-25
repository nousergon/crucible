"""Every store key shape, in one place.

Every dated artifact is keyed by an NYSE trading day (plan §4.12);
`crucible.store.Store.assert_keys_bind_to_trading_days` walks the store and refuses
any other date. No other module builds a key from a literal.

Arm ids look like ``{slot}:{name}:{spec_hash}``. A colon is legal in an S3 key but
breaks local paths, `aws s3 cp` and URLs, so :func:`arm_key_segment` translates it
and :func:`arm_id_from_segment` is its inverse.

A `*_prefix` function returns what every matching `*_key` starts with, for readers that
list instead of guessing a day. They refuse an empty segment: a listing of
`runs//` returns nothing, which reads as "no data" instead of as the caller's bug.
A `parse_*` function is the inverse of its key function and returns ``None`` for a key
of another shape; the caller decides whether that is an error.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import cast

from crucible.calendar import ISO_DATE_RE, assert_trading_day

__all__ = [
    "ACCEPTANCE_REQUIRED_FIELDS",
    "ALERTS_ROOT",
    "ARM_PREDICTIONS_PREFIX",
    "ARM_SEGMENT_SEPARATOR",
    "ATTEMPTS_PREFIX",
    "AcceptanceReading",
    "BOARD_CURRENT_KEY",
    "BOARD_HTML_KEY",
    "CONSOLE_JSON_KEY",
    "CONSOLE_KEY",
    "DAILY_CHAIN_LOCK_KEY",
    "DATA_BUCKET_KEY_HELPERS",
    "DISPATCH_EXIT_SUFFIX",
    "DISPATCH_ROOT",
    "DRIFT_INPUTS",
    "EXPERIMENTS_ROOT",
    "FAULT_INJECTION_ROOT",
    "INTEGRATION_STORE_SUBPREFIX",
    "MANIFEST_BASENAME",
    "MIGRATIONS_ROOT",
    "MONEY_PATH_CLAIMS_PREFIX",
    "POINTER_KEY",
    "PREDICTIONS_PREFIX",
    "PUBLIC_JSON_KEY",
    "PUBLIC_KEY",
    "RANGE_BOUND_JOBS",
    "RELEASES_ROOT",
    "REVIEWER_PATTERN",
    "RUNS_ROOT",
    "TRADER_BROKER_STATEMENTS_PREFIX",
    "TRADER_EVIDENCE_KEY",
    "TRADER_EXECUTION_SHORTFALL_PREFIX",
    "TRADER_FIRE_DRILLS_PREFIX",
    "TRADER_FIRE_DRILL_SCHEDULE_PREFIX",
    "TRADER_KILL_SWITCH_EVENTS_PREFIX",
    "TRADER_KILL_SWITCH_KEY",
    "TRADER_PAPER_SMOKE_PREFIX",
    "TRADER_PIN_KEY",
    "TRADER_PIN_REQUEST_KEY",
    "TRADER_RECONCILIATION_PREFIX",
    "TRADER_SHADOW_BOOKS_PREFIX",
    "TRIGGER_RE",
    "TRIGGER_UNKNOWN",
    "WEEKLY_ARC_LOCK_KEY",
    "WEEKLY_BACKSTOP_EXHAUSTED_NAME",
    "WEEKLY_BACKSTOP_ROOT",
    "acceptance_reading_key",
    "arena_cycle_key",
    "arm_id_from_segment",
    "arm_key_segment",
    "arm_predictions_key",
    "arm_register_key",
    "arm_series_key",
    "attempt_event_key",
    "attribution_key",
    "backfill_key",
    "board_key",
    "calendar_day_discriminator",
    "champion_key",
    "closing_record_key",
    "constituents_key",
    "coverage_key",
    "cross_section_key",
    "cross_section_settled_key",
    "data_panel_key",
    "declared_universe_key",
    "declared_universe_prefix",
    "dispatch_attempts_prefix",
    "dispatch_exit_key",
    "dispatch_key",
    "dispatch_prefix",
    "drift_input_key",
    "drift_metrics_key",
    "edgar_fundamentals_session_key",
    "execution_shortfall_key",
    "experiments_key",
    "experiments_prefix",
    "fault_injection_key",
    "feature_registry_key",
    "features_key",
    "features_prefix",
    "fundamental_snapshot_key",
    "gate_key",
    "gate_prefix",
    "heal_key",
    "holdout_unseal_key",
    "holdout_unseal_prefix",
    "iac_conformance_key",
    "inst_ownership_key",
    "integration_store_key",
    "is_manifest_key",
    "ledger_key",
    "legacy_dead_lambdas_key",
    "legacy_weekly_executions_key",
    "legacy_weekly_ruling_key",
    "manifest_calendar_day",
    "manifest_key",
    "manifest_prefix",
    "manifest_ran_on",
    "migration_key",
    "money_path_claim_key",
    "morning_history_row_key",
    "morning_report_key",
    "morning_trigger_key",
    "morning_update_key",
    "parse_acceptance_reading",
    "parse_bus_key",
    "parse_dispatch_exit_key",
    "parse_dispatch_key",
    "parse_fault_injection_key",
    "parse_manifest_key",
    "parse_migration_key",
    "parse_weekly_backstop_exhausted_key",
    "predictions_key",
    "reopen_record_key",
    "retirement_log_key",
    "review_key",
    "review_prefix",
    "runs_prefix",
    "session_inputs_key",
    "shadow_books_key",
    "shadow_key",
    "signals_key",
    "slot_bench_key",
    "strategy_arm_key",
    "strategy_arms_prefix",
    "strategy_holdout_key",
    "strategy_ledger_key",
    "strategy_slot_key",
    "strategy_slots_prefix",
    "trader_broker_statement_key",
    "trader_fire_drill_key",
    "trader_fire_drill_schedule_key",
    "trader_kill_switch_event_key",
    "trader_paper_smoke_key",
    "trader_reconciliation_key",
    "universe_members_key",
    "verdict_key",
    "weekly_backstop_exhausted_key",
    "weekly_backstop_prefix",
]

#: `:` is legal in an S3 key and hostile in every path-shaped tool that
#: reads one. `~` is legal in both and appears in no arm name.
ARM_SEGMENT_SEPARATOR = "~"

#: Root of every run manifest. List it only to scan all jobs and days.
RUNS_ROOT = "runs/"

#: Root of every dated arm artifact. List it only to scan all slots and arms.
EXPERIMENTS_ROOT = "experiments/"

#: The basename of every run manifest. A manifest prefix can hold other files too
#: (`report.morning` files its message there), so narrow a listing with
#: :func:`is_manifest_key` before parsing (`alpha-engine-config-I9900`).
MANIFEST_BASENAME = "run.json"

#: Where the nightly integration store sits under the production store's root.
#: `CRUCIBLE_INTEGRATION_STORE_URI` is that root plus this prefix.
INTEGRATION_STORE_SUBPREFIX = "integration/"


def integration_store_key(relative_key: str) -> str:
    """The production-store key of an integration-store key or prefix."""
    return f"{INTEGRATION_STORE_SUBPREFIX}{relative_key}"


#: Root of every alert bus row. `crucible.alerts.bus_key` builds the keys.
ALERTS_ROOT = "alerts/"


def parse_bus_key(key: str) -> tuple[str, str] | None:
    """The inverse of `crucible.alerts.bus_key`: ``(trading_day, incident_id)``."""
    if not key.startswith(ALERTS_ROOT) or not key.endswith(".json"):
        return None
    parts = key.split("/")
    if len(parts) != 3:
        return None
    _, trading_day, filename = parts
    return trading_day, filename[: -len(".json")]


#: Root of the fault-injection records (plan §10.7): one per scripted fault, naming the
#: manifest and the bus row it produced. Not under :data:`RUNS_ROOT`, because a record is
#: evidence about a run and not a run. No producer files one yet; this declares the
#: shape its reader looks for.
FAULT_INJECTION_ROOT = "faults/"


def fault_injection_key(fault_id: str, trading_day: str) -> str:
    """`faults/{trading_day}/{fault_id}.json`: one record per fault and trading day.

    Inducing the same fault again on the same day overwrites the record.
    """
    assert_trading_day(trading_day, context=f"fault_injection_key({fault_id!r})")
    if not _DISCRIMINATOR_RE.match(fault_id):
        raise ValueError(
            f"fault_id {fault_id!r} must be 1-64 characters of [A-Za-z0-9_.-] — it is a "
            "path segment, and this is the one place that is enforced."
        )
    return f"{FAULT_INJECTION_ROOT}{trading_day}/{fault_id}.json"


def parse_fault_injection_key(key: str) -> tuple[str, str] | None:
    """The inverse of :func:`fault_injection_key`: ``(trading_day, fault_id)``."""
    if not key.startswith(FAULT_INJECTION_ROOT) or not key.endswith(".json"):
        return None
    parts = key.split("/")
    if len(parts) != 3:
        return None
    _, trading_day, filename = parts
    return trading_day, filename[: -len(".json")]


#: Root of the dispatch records: proof that a job was explicitly dispatched, written before
#: the machine starts, so a sweep can find "requested but never completed". A dispatch
#: record is not a manifest, and :func:`parse_manifest_key` refuses it.
DISPATCH_ROOT = "runs/_dispatch/"


def dispatch_prefix(job: str) -> str:
    """Every dispatch record of ``job``, across every attempt and day."""
    if not job:
        raise ValueError(
            "job must be non-empty — a blank job would list every job's dispatch "
            "records under one empty-segment prefix, and `store.list_keys("
            "'runs/_dispatch//')` returning nothing reads as 'no data' rather than "
            "the caller's own bug."
        )
    return f"{DISPATCH_ROOT}{job}/"


def dispatch_key(job: str, dispatch_id: str) -> str:
    """`runs/_dispatch/{job}/{dispatch_id}.json`: the request record of one attempt."""
    if not _DISCRIMINATOR_RE.match(dispatch_id):
        raise ValueError(
            f"dispatch_id {dispatch_id!r} must be 1-64 characters of [A-Za-z0-9_.-] "
            "— it is a path segment, and this is the one place that is enforced."
        )
    return f"{dispatch_prefix(job)}{dispatch_id}.json"


def dispatch_attempts_prefix(job: str, dispatch_id: str) -> str:
    """Every record of one dispatch, its relaunch's (`{dispatch_id}-r2`) included."""
    return dispatch_key(job, dispatch_id).removesuffix(".json")


#: Tells a dispatch's exit record from its request record; both share the prefix and end in
#: `.json`. :func:`parse_dispatch_key` must refuse it, or every exit record would read as a
#: dispatch that never completed.
DISPATCH_EXIT_SUFFIX = ".exit.json"


def dispatch_exit_key(job: str, dispatch_id: str) -> str:
    """`runs/_dispatch/{job}/{dispatch_id}.exit.json`: how this dispatch ended.

    Written by the machine's exit trap. It is the only durable account of an exit that
    leaves no manifest, and `crucible.alerts` reads it to name a cause in an absence page.
    """
    if not _DISCRIMINATOR_RE.match(dispatch_id):
        raise ValueError(
            f"dispatch_id {dispatch_id!r} must be 1-64 characters of [A-Za-z0-9_.-] "
            "— it is a path segment, and this is the one place that is enforced."
        )
    return f"{dispatch_prefix(job)}{dispatch_id}{DISPATCH_EXIT_SUFFIX}"


def parse_dispatch_key(key: str) -> tuple[str, str] | None:
    """The inverse of :func:`dispatch_key`: ``(job, dispatch_id)``; ``None`` for an exit record."""
    if not key.startswith(DISPATCH_ROOT) or not key.endswith(".json"):
        return None
    if key.endswith(DISPATCH_EXIT_SUFFIX):
        return None
    parts = key.split("/")
    if len(parts) != 4:
        return None
    _, _, job, filename = parts
    return job, filename[: -len(".json")]


def parse_dispatch_exit_key(key: str) -> tuple[str, str] | None:
    """The inverse of :func:`dispatch_exit_key`: ``(job, dispatch_id)``."""
    if not key.startswith(DISPATCH_ROOT) or not key.endswith(DISPATCH_EXIT_SUFFIX):
        return None
    parts = key.split("/")
    if len(parts) != 4:
        return None
    _, _, job, filename = parts
    return job, filename[: -len(DISPATCH_EXIT_SUFFIX)]


#: The dispatcher's weekly backstop keeps its append-only markers here
#: (`alpha-engine-config-I13712`): one directory per owed week, with `attempt-<n>.json` per
#: relaunch and one `exhausted.json` when it has stopped. Both dispatch parsers refuse
#: every key under it, because it is one segment deeper.
WEEKLY_BACKSTOP_ROOT = f"{DISPATCH_ROOT}weekly-backstop/"
WEEKLY_BACKSTOP_EXHAUSTED_NAME = "exhausted.json"


def _is_iso_date(value: str) -> bool:
    try:
        return dt.date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def daily_notice_marker_key(trading_day: dt.date) -> str:
    """The marker the daily notice reserves (create-only) before it sends, so no rerun sends
    the same day twice.
    """
    return f"alerts/daily-notice/{trading_day.isoformat()}.json"


def weekly_backstop_prefix() -> str:
    """`runs/_dispatch/weekly-backstop/`: every week's backstop markers."""
    return WEEKLY_BACKSTOP_ROOT


def weekly_backstop_exhausted_key(week: str) -> str:
    """The marker the backstop writes once per week, after its last relaunch."""
    if not _is_iso_date(week):
        raise ValueError(f"week {week!r} must be an ISO date (YYYY-MM-DD)")
    return f"{WEEKLY_BACKSTOP_ROOT}{week}/{WEEKLY_BACKSTOP_EXHAUSTED_NAME}"


def parse_weekly_backstop_exhausted_key(key: str) -> str | None:
    """The inverse of :func:`weekly_backstop_exhausted_key`: the week."""
    if not key.startswith(WEEKLY_BACKSTOP_ROOT):
        return None
    parts = key[len(WEEKLY_BACKSTOP_ROOT) :].split("/")
    if len(parts) != 2 or parts[1] != WEEKLY_BACKSTOP_EXHAUSTED_NAME or not _is_iso_date(parts[0]):
        return None
    return parts[0]


def arm_key_segment(arm_id: str) -> str:
    """`u:momentum_sleeve:ab12cd` -> `u~momentum_sleeve~ab12cd`."""
    if not arm_id:
        raise ValueError("arm_id must be non-empty")
    if ARM_SEGMENT_SEPARATOR in arm_id:
        raise ValueError(
            f"arm_id {arm_id!r} already contains {ARM_SEGMENT_SEPARATOR!r}, which is "
            "this module's separator; the round trip would not be invertible and two "
            "distinct arms could collide onto one key."
        )
    return arm_id.replace(":", ARM_SEGMENT_SEPARATOR)


def arm_id_from_segment(segment: str) -> str:
    """The inverse of :func:`arm_key_segment`."""
    if not segment:
        raise ValueError("segment must be non-empty")
    return segment.replace(ARM_SEGMENT_SEPARATOR, ":")


#: The champion's serving feed: one object per trading day. The trader reads this and
#: `champions/{slot}/current.json`, and nothing else of the harness's daily output.
PREDICTIONS_PREFIX = "predictions/"

#: What one arm predicted. Never under `predictions/`: a consumer listing that prefix must
#: see only the serving feed (`alpha-engine-config-I9822`).
ARM_PREDICTIONS_PREFIX = "arm_predictions/"


def predictions_key(trading_day: str) -> str:
    """The champion's serving feed for one trading day: what the trader reads.

    Written by :func:`crucible.serving.publish_predictions_feed`, which republishes the
    `arm_predictions.v1` document the M champion points to. It is never computed separately.
    """
    return f"{PREDICTIONS_PREFIX}{trading_day}.json"


def arm_predictions_key(arm_id: str, trading_day: str) -> str:
    """What one arm predicted on one trading day.

    A stacked arm must read this and never :func:`predictions_key`: that feed changes
    identity with the champion, and would be a self-reference once the stacked arm won.
    """
    return f"{ARM_PREDICTIONS_PREFIX}{arm_key_segment(arm_id)}/{trading_day}.json"


# -- data layer -------------------------------------------------------------


def data_panel_key(trading_day: str) -> str:
    """The day's compiled price panel."""
    return f"data/{trading_day}/panel.parquet"


def coverage_key(trading_day: str) -> str:
    """The day's coverage record: what was read, from where, and how much."""
    return f"data/{trading_day}/coverage.json"


# -- feature layer ----------------------------------------------------------


def features_key(version: str, trading_day: str) -> str:
    """One compiled feature layer: the only layer between data and slots (§10.4)."""
    return f"features/{version}/{trading_day}.parquet"


def feature_registry_key(version: str) -> str:
    """The registry that names, units and dates every column of a version."""
    return f"features/{version}/registry.json"


def features_prefix(version: str) -> str:
    """Every trading day's compiled feature layer for ``version``."""
    if not version:
        raise ValueError(
            "version must be non-empty — a blank version would list every version's "
            "features under one empty-segment prefix, and `store.list_keys('features//')` "
            "returning nothing reads as 'no data' rather than the caller's own bug."
        )
    return f"features/{version}/"


# -- arms and slots ---------------------------------------------------------


def strategy_arm_key(slot: str, name: str) -> str:
    """An arm recipe inside the synced strategy tree (plan §4.11)."""
    return f"strategy/current/arms/{slot}/{name}.yaml"


def arm_register_key(slot: str) -> str:
    """The append-only arm event log for one slot, folded to state on read."""
    return f"arms/{slot}/register.jsonl"


def strategy_arms_prefix(slot: str) -> str:
    """Every arm recipe for ``slot`` in the synced strategy tree."""
    if not slot:
        raise ValueError(
            "slot must be non-empty — a blank slot would list every slot's arms under "
            "one empty-segment prefix, and `store.list_keys('strategy/current/arms//')` "
            "returning nothing reads as 'no data' rather than the caller's own bug."
        )
    return f"strategy/current/arms/{slot}/"


def strategy_slot_key(slot: str) -> str:
    """A slot's portfolio-construction parameters (plan §4.4): one file per slot.

    The document is `crucible.portfolio.PortfolioParams` (`alpha-engine-config-I10511`).
    """
    if not slot:
        raise ValueError(
            "slot must be non-empty — a blank slot would resolve to a key indistinguishable "
            "from a real one and every reader would be one string away from reading the "
            "wrong slot's parameters."
        )
    return f"strategy/current/slots/{slot}.yaml"


def strategy_slots_prefix() -> str:
    """Every slot's parameter file. The publisher in alpha-engine-config lists it to find
    files that are retired from the repository but still in the store.
    """
    return "strategy/current/slots/"


#: A discriminator is one path segment that every path-shaped tool must accept.
_DISCRIMINATOR_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def manifest_key(job: str, trading_day: str, *, discriminator: str | None = None) -> str:
    """The store key of a run manifest.

    The date is always the TRADING day the run is about, also for an on-demand run given
    `--trading-day`; see "Which day a manifest key encodes" below.

    ``discriminator`` separates the manifests of a job that writes several per trading day:
    the slot letter for `experiment.run`, the calendar date for `alerts.sweep`. It is not
    folded into ``job``, because `job` is a closed enum that keys `components.yaml`
    (alpha-engine-config-I9781).
    """
    if not job:
        raise ValueError("job must be non-empty")
    if not trading_day:
        raise ValueError("trading_day must be non-empty")
    if discriminator is None:
        return f"runs/{job}/{trading_day}/{MANIFEST_BASENAME}"
    if not _DISCRIMINATOR_RE.match(discriminator):
        raise ValueError(
            f"discriminator {discriminator!r} must be 1-64 characters of "
            "[A-Za-z0-9_.-] — it is a path segment, and this is the one place "
            "that is enforced so a future writer cannot orphan a manifest under "
            "a key no path-shaped tool can address."
        )
    return f"runs/{job}/{trading_day}/{discriminator}/{MANIFEST_BASENAME}"


#: Jobs whose one manifest is filed under the END of their range, not under `--date`
#: (`alpha-engine-config-I11048`). Every dispatch carries `--date`, so the flags cannot tell.
#: `tests/test_range_bound_jobs_contract.py` derives this set from `crucible/track_a.py`.
RANGE_BOUND_JOBS: frozenset[str] = frozenset({"data.heal", "experiment.backfill"})


def manifest_prefix(job: str, trading_day: str) -> str:
    """Every manifest of ``job`` on ``trading_day``, with or without a discriminator."""
    if not job:
        raise ValueError("job must be non-empty")
    if not trading_day:
        raise ValueError("trading_day must be non-empty")
    return f"runs/{job}/{trading_day}/"


def parse_manifest_key(key: str) -> tuple[str, str, str | None] | None:
    """The inverse of :func:`manifest_key`: ``(job, trading_day, discriminator)``.

    A manifest key has four segments, or five with a discriminator. Parse with this and never
    with an arity check: ``len(parts) != 4`` silently drops every discriminated manifest
    (alpha-engine-config-I9879).
    """
    if not key.startswith(RUNS_ROOT) or not key.endswith(f"/{MANIFEST_BASENAME}"):
        return None
    parts = key.split("/")
    if len(parts) == 4:
        _, job, trading_day, _ = parts
        return job, trading_day, None
    if len(parts) == 5:
        _, job, trading_day, discriminator, _ = parts
        return job, trading_day, discriminator
    return None


# ── Which day a manifest key encodes (alpha-engine-config-I10999) ───────────
#
# A manifest has two days: `trading_day` (what the run is about) and `calendar_date` (when
# it ran). The date SEGMENT is the trading day for every job. `crucible.alerts` grades
# absence by looking under `runs/{job}/{trading_day}/`; a scheduled job filed anywhere else
# would blind it silently.
#
# An on-demand job given `--trading-day` would then hide the day it ran. Nothing grades
# its absence, so it also puts the calendar day first in its discriminator
# (:func:`calendar_day_discriminator`), where :func:`manifest_ran_on` finds it. A scheduled
# job must not do that.


def calendar_day_discriminator(calendar_date: dt.date, *, suffix: str | None = None) -> str:
    """The discriminator of an ON-DEMAND run: the calendar day it ran, then ``suffix``.

    Only for a job with no `schedule` and no `deadline`; the block above says why.
    ``suffix`` is whatever else keeps two runs of one day apart, such as `experiment.new`'s
    `{slot}-{run_id}`.
    """
    day = calendar_date.isoformat()
    return f"{day}-{suffix}" if suffix else day


def manifest_calendar_day(key: str) -> dt.date | None:
    """The calendar day the key says its run happened on, or ``None``.

    ``None`` means the key does not state one, not that the run has none: every manifest
    body carries it. :func:`manifest_ran_on` turns that into an answer.
    """
    parsed = parse_manifest_key(key)
    if parsed is None:
        return None
    _job, _trading_day, discriminator = parsed
    if discriminator is None:
        return None
    candidate = discriminator[:10]
    if not ISO_DATE_RE.fullmatch(candidate):
        return None
    if len(discriminator) > 10 and discriminator[10] != "-":
        # `2026-09-1x...` — a ten-character prefix that parses but is not a
        # whole segment. Reading it as the calendar day would invent a fact
        # out of a discriminator that never claimed one.
        return None
    try:
        return dt.date.fromisoformat(candidate)
    except ValueError:
        # `2026-13-45` satisfies the shape and is not a date. The key states
        # no calendar day, which is what `None` says — reading it as one
        # would invent a fact out of a malformed segment.
        return None


def manifest_ran_on(key: str, calendar_date: dt.date) -> bool:
    """Whether ``key`` names a run that happened on ``calendar_date``, from the key alone.

    A key that states no calendar day is taken to have run on its own trading day. That is
    wrong for one case: a scheduled job backfilled with `--trading-day`. Its key stays as it
    is, because `crucible.alerts` looks for it there.
    """
    stated = manifest_calendar_day(key)
    if stated is not None:
        return stated == calendar_date
    parsed = parse_manifest_key(key)
    if parsed is None:
        return False
    _job, trading_day, _discriminator = parsed
    try:
        return dt.date.fromisoformat(trading_day) == calendar_date
    except ValueError:
        return False


def is_manifest_key(key: str) -> bool:
    """Whether ``key`` is a run manifest: root, basename and arity.

    Every consumer that lists a manifest prefix narrows the listing with this before it reads.
    """
    return parse_manifest_key(key) is not None


def runs_prefix(job: str) -> str:
    """Every trading day's manifests of ``job``."""
    if not job:
        raise ValueError("job must be non-empty")
    return f"runs/{job}/"


def shadow_key(arm_id: str, trading_day: str) -> str:
    """What an arm SELECTED on a trading day, before any outcome is known.

    Separate from the verdict, which cannot exist until the horizon settles. One document for
    both is how a look-ahead gets into a production artifact.
    """
    return f"experiments/{arm_key_segment(arm_id)}/{trading_day}/shadow.json"


def verdict_key(arm_id: str, trading_day: str) -> str:
    """What that selection turned out to be worth, once the horizon settled."""
    return f"experiments/{arm_key_segment(arm_id)}/{trading_day}/verdict.json"


def cross_section_key(arm_id: str, trading_day: str) -> str:
    """The full scored cross-section an arm produced on ``trading_day``."""
    return f"experiments/{arm_key_segment(arm_id)}/{trading_day}/cross_section.json"


def cross_section_settled_key(arm_id: str, trading_day: str) -> str:
    """The same cross-section joined with the realized forward return. Never written before
    ``trading_day``'s horizon has settled.
    """
    return f"experiments/{arm_key_segment(arm_id)}/{trading_day}/cross_section_settled.json"


def session_inputs_key(arm_id: str, trading_day: str) -> str:
    """The POINT-IN-TIME construction inputs one S arm saw on ``trading_day``.

    An S arm's grade replays its sessions through `crucible.portfolio`. It must read the
    alpha vector, eligibility mask and caps the session had, written on that session. Reading
    them at grade time would let any later revision re-price the arm's whole history.
    """
    return f"experiments/{arm_key_segment(arm_id)}/{trading_day}/session_inputs.json"


def experiments_prefix(arm_id: str) -> str:
    """Every dated artifact of ``arm_id``: shadow, verdict, cross-sections, session inputs."""
    return f"experiments/{arm_key_segment(arm_id)}/"


def v1_carryover_key() -> str:
    """The v1 carry-over ledger: one row per v1 arm and slot (`carried`/`excluded`/`pending`).

    Authored in the private strategy tree and read by `crucible.carryover.parse_ledger`
    (`alpha-engine-config-I10716`).
    """
    return "strategy/current/v1_carryover.yaml"


def strategy_ledger_key(name: str) -> str:
    """A trader ledger declaration, inside the synced strategy tree.

    It names broker events by ticker and amount, so it is private.
    `crucible.ledger_declarations` reads it.
    """
    return f"strategy/current/ledger/{name}.json"


def strategy_holdout_key() -> str:
    """The sealed holdout document, inside the synced strategy tree (plan §9.4).

    Which sessions are held out is strategy, so it is authored in the private tree. Dateless:
    it is a standing reservation, and ``sealed_trading_day`` inside it says when it was sealed.
    There is one for the harness, not one per slot, so no slot can choose the reservation
    it is graded against (`alpha-engine-config-I10502`).
    """
    return "strategy/current/holdout.json"


def holdout_unseal_prefix() -> str:
    """Every holdout unseal record. The `sealed_holdout` gate clause lists it."""
    return "holdout/unseal/"


def holdout_unseal_key(trading_day: str, ruling: str) -> str:
    """One unseal record: who ruled, on which session, unsealing what.

    A second unseal under the same ruling and session lands on the same key; two rulings on
    one day are two records. `crucible.holdout.assert_ruling_reference` validates ``ruling``.
    """
    assert_trading_day(trading_day, context=f"holdout_unseal_key({ruling!r})")
    if not ruling:
        raise ValueError(
            "an unseal record needs a ruling reference — the whole point of the "
            "record is naming the human decision that authorised the read, and a "
            "blank segment would file it at a key indistinguishable from any other "
            "unauthorised unseal's."
        )
    return f"{holdout_unseal_prefix()}{trading_day}/{ruling}.json"


def retirement_log_key(slot: str) -> str:
    """The append-only retirement event log for ``slot``. Dateless: it spans every cycle."""
    return f"retirements/{slot}/events.jsonl"


#: A reviewer is a Claude session id. Every agent shares one GitHub login, so only the
#: session tells a reviewer from an author, and each commit's `Claude-Session:` trailer
#: carries the author's (alpha-engine-config-I9873). `tests/test_adversarial_review.py` holds
#: this pattern and its flags equal to `.github/scripts/adversarial_review.py`'s.
REVIEWER_PATTERN = r"^session_[A-Za-z0-9]{8,}$"
_REVIEWER_RE = re.compile(REVIEWER_PATTERN, re.IGNORECASE)


def _reviewer_segment(reviewer: str) -> str:
    """``reviewer`` as one lower-cased key segment, or raise.

    Lower-cased because every comparison downstream is; two spellings would be two reviewers.
    """
    if not _REVIEWER_RE.match(reviewer):
        raise ValueError(
            f"reviewer {reviewer!r} is not a Claude session id (`session_<alnum>`). "
            "Independence is measured between session identities, which is the only "
            "identity that differs between two agents in this fleet"
        )
    return reviewer.lower()


def review_prefix(phase: str) -> str:
    """Every independent review filed against ``phase``, across sessions and reviewers."""
    return f"reviews/{phase}/"


def review_key(phase: str, trading_day: str, reviewer: str, verdict: str) -> str:
    """One reviewer's verdict on ``phase``, filed on ``trading_day``.

    Two segments carry identity rather than living only in the body, and each
    closes a different overwrite.

    **The reviewer**, because one key per ``(phase, trading_day)`` would make
    two reviewers on the same session a last-writer-wins race whose survivor is
    whichever execution finished second — the shape that gave a cycle's verdict
    to its worst-informed author.

    **The verdict**, because otherwise a reviewer could erase its own adverse
    finding by re-recording a `pass` on the same session: one write, no code
    change, and the phase gate goes green on a change nobody re-reviewed. With
    the verdict in the key the two are different objects and `put_bytes` cannot
    make one replace the other — under ANY caller, including an `aws s3 cp`
    that never imports `crucible.review`. The review-writer role carries
    `PutObject`/`GetObject` and no `DeleteObject`, so a recorded finding cannot
    be removed by the party it was recorded against either.

    How a fail is legitimately superseded is a question for the reader, not the
    key, and `crucible.gate._clause_independently_reviewed` states its rule:
    an independent `pass` naming a DIFFERENT head sha, filed no earlier than
    the fail.
    """
    if verdict not in ("pass", "fail"):
        raise ValueError(
            f"verdict {verdict!r} is not 'pass' or 'fail'. A third verdict would be a "
            "third key shape the gate clause has never agreed to read"
        )
    return f"{review_prefix(phase)}{trading_day}/{_reviewer_segment(reviewer)}/{verdict}.json"


def experiments_key(trading_day: str) -> str:
    """The generated `EXPERIMENTS` feed for one trading day (plan §9.1), never hand-written."""
    return f"experiments/{trading_day}/events.jsonl"


def arm_series_key(slot: str, arm_id: str) -> str:
    """One arm's per-date score series, as produced by `experiment.grade`.

    The scores are already relative to the SLOT's benchmark; the arena applies none.
    """
    return f"scores/{slot}/{arm_key_segment(arm_id)}/series.json"


def arena_cycle_key(slot: str, trading_day: str) -> str:
    """The durable cycle artifact (§4.4), one per slot and cycle. The slot comes first so that
    a slot's whole history lists under one prefix.
    """
    if not slot:
        raise ValueError("slot must be non-empty")
    assert_trading_day(trading_day, context=f"arena_cycle key for slot {slot!r}")
    return f"arena/{slot}/{trading_day}/arena_cycle.json"


def champion_key(slot: str) -> str:
    """``slot``'s champion pointer, which the trader reads. Dateless: it is not a record."""
    if slot not in ("u", "r", "m", "s"):
        raise KeyError(f"unknown slot {slot!r}; the four slots are ['m', 'r', 's', 'u']")
    return f"champions/{slot}/current.json"


def slot_bench_key(slot: str) -> str:
    """The ruled bench record for ``slot`` (`slot_bench.v1`, `crucible.bench`).

    Dateless: a standing ruling, whose `effective_trading_day` says which sessions it covers.
    Not under `champions/`, which the box runtime writes: an identity that can be benched must
    not be able to clear its own bench (`alpha-engine-config-I12024`).
    """
    if slot not in ("u", "r", "m", "s"):
        raise KeyError(f"unknown slot {slot!r}; the four slots are ['m', 'r', 's', 'u']")
    return f"slots/{slot}/bench.json"


# -- slot outputs the rest of the system consumes ---------------------------


def attribution_key(trading_day: str) -> str:
    """The week's report card."""
    return f"report/{trading_day}/attribution.json"


def weekly_summary_key(trading_day: str) -> str:
    """One document per weekly arc, successful or failed, for the console's weekly page.

    The box's write grant must cover the `weekly/` prefix.
    """
    assert_trading_day(trading_day, context="weekly summary key")
    return f"weekly/{trading_day}/summary.json"


def gate_key(gate: str, trading_day: str) -> str:
    """Where a gate reading is filed."""
    return f"gates/{gate}/{trading_day}/gate.json"


def closing_record_key(phase: str) -> str:
    """The ONE record that a phase's gate was read MET at its exit.

    Written once, against an absent key, and never overwritten. Not keyed by trading day: a
    phase exits once. Its name and depth differ from a dated reading's so that
    `crucible.gate.last_read` skips it (`alpha-engine-config-I9967`).
    """
    if not phase:
        raise ValueError(
            "phase must be non-empty — a blank phase would file every phase's closing "
            "record at one key, which is the single-answer-per-phase property this key "
            "shape exists to guarantee."
        )
    return f"gates/{phase}/closing.json"


def reopen_record_key(phase: str) -> str:
    """The ruling that reopens a LATCHED phase.

    A phase with a valid :func:`closing_record_key` reads `MET` for good, and a clause that
    later fails shows as a regression. Only this record, newer than the closing record and
    with a reason and a name on it, brings back live grading.
    """
    if not phase:
        raise ValueError(
            "phase must be non-empty — a blank phase would put every phase's reopen "
            "ruling at one key."
        )
    return f"gates/{phase}/reopen.json"


def gate_prefix(gate: str) -> str:
    """Every trading day's reading of ``gate``."""
    if not gate:
        raise ValueError(
            "gate must be non-empty — a blank gate would list every gate's readings "
            "under one empty-segment prefix, and `store.list_keys('gates//')` "
            "returning nothing reads as 'no data' rather than the caller's own bug."
        )
    return f"gates/{gate}/"


def universe_members_key(trading_day: str) -> str:
    """The U champion's feed: the eligibility mask S builds the book inside.

    Read by `crucible.slots.strategy` alone; M never reads it
    (`alpha-engine-config-I12691`, `tests/test_u_feed_reach.py`).
    """
    return f"universe/{trading_day}/members.json"


def declared_universe_key(trading_day: str) -> str:
    """The universe a data job graded ``trading_day``'s coverage against.

    This is what the data layer must COVER. :func:`universe_members_key` is what the U arms
    SELECT from it. Using one for the other would grade selection against itself.
    """
    if not trading_day:
        raise ValueError("trading_day must be non-empty")
    return f"{declared_universe_prefix()}{trading_day}/members.json"


def declared_universe_prefix() -> str:
    """Every :func:`declared_universe_key`. `crucible.data.daily` lists it, because a name that
    left the universe keeps its panel history only through an earlier session's declaration
    (`alpha-engine-config-I12287`).
    """
    return "universe/declared/"


def signals_key(trading_day: str) -> str:
    """The R champion's feed: how names were scored."""
    return f"signals/{trading_day}/signals.json"


# -- drift ------------------------------------------------------------------


DRIFT_INPUTS = ("features", "predictions", "ic")


def drift_input_key(name: str, trading_day: str) -> str:
    """One of the three artifacts `crucible.track_c.drift_handler` needs before it computes."""
    if name not in DRIFT_INPUTS:
        raise ValueError(f"unknown drift input {name!r}; the three inputs are {DRIFT_INPUTS}")
    return f"drift/{trading_day}/input_{name}.json"


def drift_metrics_key(trading_day: str) -> str:
    """The cycle's three drift `MetricRecord`s, also in the run manifest."""
    return f"drift/{trading_day}/metrics.json"


def iac_conformance_key(trading_day: str) -> str:
    """Both `crucible.iac_conformance` readings, account against template and template against
    the declared inventory; also in the run manifest.
    """
    return f"iac/{trading_day}/conformance.json"


# -- one-shot / repair jobs --------------------------------------------------

#: Root of every :func:`migration_key` record. For the jobs in
#: `crucible.cli.NON_JOB_HANDLERS` it is the only durable record: they write no manifest
#: (`alpha-engine-config-I11022`).
MIGRATIONS_ROOT = "migrations/"


def migration_key(trading_day: str, run_id: str) -> str:
    """One result per attempt of `crucible migrate.history`. Keyed by `run_id` too, so a rerun
    on the same day keeps the first attempt's record.
    """
    if not run_id:
        raise ValueError("run_id must be non-empty — see manifest_key's discriminator for why.")
    return f"{MIGRATIONS_ROOT}{trading_day}/{run_id}.json"


def parse_migration_key(key: str) -> tuple[str, str] | None:
    """The inverse of :func:`migration_key`: ``(trading_day, run_id)``."""
    if not key.startswith(MIGRATIONS_ROOT) or not key.endswith(".json"):
        return None
    parts = key.split("/")
    if len(parts) != 3:
        return None
    _, trading_day, filename = parts
    return trading_day, filename[: -len(".json")]


def heal_key(trading_day: str, run_id: str) -> str:
    """One result per attempt of `crucible data.heal`: sessions repaired or already present."""
    if not run_id:
        raise ValueError("run_id must be non-empty — see manifest_key's discriminator for why.")
    return f"heals/{trading_day}/{run_id}.json"


def backfill_key(trading_day: str, run_id: str) -> str:
    """One result per attempt of `crucible experiment.backfill`: sessions produced, already
    present, or refused.
    """
    if not run_id:
        raise ValueError("run_id must be non-empty — see manifest_key's discriminator for why.")
    return f"backfills/{trading_day}/{run_id}.json"


# -- the money-path chain's index claims (alpha-engine-config-I12020) --------

#: Where a money-path writer claims its chain index before it writes. Under `runs/` because
#: every identity that writes a money-path manifest already has that grant. A claim is not a
#: manifest, so the chain listing skips it.
MONEY_PATH_CLAIMS_PREFIX = "runs/_money_path/claims/"


#: The one lease every `data.daily` and `serve.daily` run holds while it decides and writes.
#: They have several starters, and two that decide "not done yet" together would be two
#: writers of one session. Dateless: the chain they extend is one sequence, not one per day.
DAILY_CHAIN_LOCK_KEY = "runs/_locks/daily_chain.json"

#: The lease a `weekly` arc holds for its whole length; it has several starters too
#: (`alpha-engine-config-I13712`). Not :data:`DAILY_CHAIN_LOCK_KEY`: an arc runs for hours
#: and must never hold up a session's serving.
WEEKLY_ARC_LOCK_KEY = "runs/_locks/weekly_arc.json"


def money_path_claim_key(index: object) -> str:
    """The claim object for money-path chain index ``index``.

    Created once by `crucible.manifest.write_manifest` against an absent key; whoever
    creates it owns the index. Zero-padded, so a listing sorts in chain order.
    """
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"a money-path chain index is a non-negative int, not {index!r}")
    return f"{MONEY_PATH_CLAIMS_PREFIX}{index:08d}.json"


# -- fleet ledger -----------------------------------------------------------


def ledger_key() -> str:
    """The fleet's trial ledger (§9.1): one append-only log across every slot and cycle."""
    return "ledger/trials.jsonl"


#: Every experiment ATTEMPT's lifecycle events (`alpha-engine-config-I12563`). The trial
#: ledger counts graded arm-cycles; this counts every configuration that was dispatched,
#: also when it failed, stopped early or never reported back.
ATTEMPTS_PREFIX = "ledger/attempts/"

#: One create-only object per phase, so neither can be overwritten.
ATTEMPT_PHASES = ("dispatched", "terminal")


def attempt_event_key(attempt_id: str, phase: str) -> str:
    """One create-only object per (attempt, phase).

    Not one appended log: a create-only PUT is atomic, so two workers can never lose each
    other's event (`alpha-engine-config-I12562`).
    """
    if phase not in ATTEMPT_PHASES:
        raise ValueError(f"attempt phase is one of {ATTEMPT_PHASES}, not {phase!r}")
    if not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        raise ValueError(f"attempt id is 32 lowercase hex characters, not {attempt_id!r}")
    return f"{ATTEMPTS_PREFIX}{attempt_id}/{phase}.json"


# -- the declared board (alpha-engine-config-I9837) --------------------------


#: The pointer the fleet console reads, and the served page.
BOARD_CURRENT_KEY = "board/current.json"

BOARD_HTML_KEY = "board/index.html"

#: The console's page and the same content as JSON, for agents (`console-policy`).
CONSOLE_KEY = "console/index.html"
CONSOLE_JSON_KEY = "console/index.json"

#: The PUBLIC page and its JSON. A prefix of its own because the serving boundary is drawn on
#: the prefix: CloudFront may read `public/*` and nothing else in the bucket.
#: `crucible.console.public` is the one producer (`alpha-engine-config-I10223`).
PUBLIC_KEY = "public/index.html"
PUBLIC_JSON_KEY = "public/index.json"

#: Every published release (`releases/{sha}/...`, `crucible.release.release_prefix`) and the
#: `releases/current` pointer.
RELEASES_ROOT = "releases/"

#: The pointer every job follows, and the only mutable object under `releases/`.
POINTER_KEY = f"{RELEASES_ROOT}current"

#: The trader's own pin. Never the pointer above: that would promote the trader on every
#: merge, and promoting it is an explicit step outside market hours (plan §4.11).
TRADER_PIN_KEY = "trader/release_pin"

#: The queued trader pin (`trader_pin_request.v1`, `alpha-engine-config-I11545`): one
#: rolling document. The next clean post-close smokes the sha and pins it. It is done when
#: the pin names its sha, stale when the pin moved away from its `from_sha`, and cancelled by
#: requesting the current pin. Written by `crucible release.pin_request`; read by
#: `crucible release.pin_apply` and by crucible-trader's `scripts/trader_pin_request_smoke.sh`.
TRADER_PIN_REQUEST_KEY = "trader/pin_request.json"

#: The trader's consumer-evidence document (`alpha-engine-config-I10648`): one rolling
#: document, because the gate's question, whether the trader ran a week on the v2 champion,
#: is cumulative. The trader writes it under its own identity; the harness only reads it.
#:
#: A constant and not a key function on purpose: nous-ergon-ops derives the box role's write
#: grants from the key functions here, and the box must not write this key.
TRADER_EVIDENCE_KEY = "trader/evidence.json"

#: Written by the trader per session, read by `crucible.execution`:
#: `execution_shortfall.v1` and `shadow_books.v1`. A shadow BOOK is not
#: :func:`shadow_key`, which is an arm's selection.
TRADER_EXECUTION_SHORTFALL_PREFIX = "trader/execution_shortfall/"
TRADER_SHADOW_BOOKS_PREFIX = "trader/shadow_books/"

#: The trader's daily `broker_reconciliation.v1` and the `broker_statement.v1` it reconciled.
#: The statement is also the next session's anchor: the trader reads the newest one strictly
#: before the session, so it is a dated key and never overwritten.
TRADER_RECONCILIATION_PREFIX = "trader/reconciliation/"
TRADER_BROKER_STATEMENTS_PREFIX = "trader/broker_statements/"

#: The trader's safety artifacts (`alpha-engine-config-I10649`, `-I10650`):
#:
#: * paper smoke: `trader_paper_smoke.v1`, one per session and release sha;
#: * kill switch: `kill_switch.v1`, the one rolling halt document every trader session reads
#:   before it sends an order;
#: * kill switch events: `kill_switch_outcome.v1`, one per fire;
#: * fire drills: `fire_drill.v1`, one per drill, read by the phase gate.
TRADER_PAPER_SMOKE_PREFIX = "trader/paper_smoke/"
TRADER_KILL_SWITCH_KEY = "trader/kill_switch.json"
TRADER_KILL_SWITCH_EVENTS_PREFIX = "trader/kill_switch/events/"
TRADER_FIRE_DRILLS_PREFIX = "trader/fire_drills/"

#: `fire_drill_schedule.v1`: one SEALED drill schedule per document, written before the drill
#: by the operator. IAM denies the trader this write, or it could seal a drill a minute
#: before firing it. Under the drills' prefix so that both share one read grant; readers
#: of the drills skip it (`alpha-engine-config-I10761`).
TRADER_FIRE_DRILL_SCHEDULE_PREFIX = f"{TRADER_FIRE_DRILLS_PREFIX}schedule/"

_RELEASE_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _require_iso_day(trading_day: str) -> None:
    try:
        dt.date.fromisoformat(trading_day)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"trading_day {trading_day!r} is not an ISO calendar date; a key built from it "
            "would orphan the artifact under a path no reader lists (§4.12)"
        ) from exc


def _require_run_id(run_id: str) -> None:
    if not run_id or "/" in run_id:
        raise ValueError(
            f"run_id {run_id!r} must be one non-empty key segment; an empty or slashed id "
            "would collide with, or nest under, another run's artifact"
        )


def trader_paper_smoke_key(trading_day: str, sha: str) -> str:
    """One `trader_paper_smoke.v1` document: the smoke of release ``sha`` on a session."""
    _require_iso_day(trading_day)
    if not _RELEASE_SHA_RE.match(sha):
        raise ValueError(f"sha {sha!r} is not a 40-hex git sha")
    return f"trader/paper_smoke/{trading_day}/{sha}.json"


def trader_kill_switch_event_key(trading_day: str, run_id: str) -> str:
    """One `kill_switch_outcome.v1` document: what the book did after one fire."""
    _require_iso_day(trading_day)
    _require_run_id(run_id)
    return f"trader/kill_switch/events/{trading_day}/{run_id}.json"


def trader_fire_drill_key(trading_day: str, run_id: str) -> str:
    """One `fire_drill.v1` document, written by the `trader.fire_drill` run ``run_id``."""
    _require_iso_day(trading_day)
    _require_run_id(run_id)
    return f"trader/fire_drills/{trading_day}/{run_id}.json"


def trader_fire_drill_schedule_key(window_start: str, window_end: str, schedule_id: str) -> str:
    """One `fire_drill_schedule.v1` document: a drill sealed for ``[window_start, window_end]``.

    Both bounds are in the key, so a listing of one window finds every seal for it.
    """
    _require_iso_day(window_start)
    _require_iso_day(window_end)
    if window_end < window_start:
        raise ValueError(f"window {window_start}..{window_end} ends before it starts")
    if not schedule_id or "/" in schedule_id:
        raise ValueError(f"schedule_id {schedule_id!r} must be one non-empty key segment")
    return f"{TRADER_FIRE_DRILL_SCHEDULE_PREFIX}{window_start}_{window_end}/{schedule_id}.json"


def execution_shortfall_key(trading_day: str) -> str:
    """One session's `execution_shortfall.v1` document, written by the trader."""
    _require_iso_day(trading_day)
    return f"trader/execution_shortfall/{trading_day}.json"


def shadow_books_key(trading_day: str) -> str:
    """One session's `shadow_books.v1` document, written by the trader."""
    _require_iso_day(trading_day)
    return f"trader/shadow_books/{trading_day}.json"


def trader_reconciliation_key(trading_day: str) -> str:
    """One session's `broker_reconciliation.v1` result, written by `trader.reconcile`."""
    _require_iso_day(trading_day)
    return f"trader/reconciliation/{trading_day}.json"


def trader_broker_statement_key(trading_day: str) -> str:
    """One session's `broker_statement.v1` (the broker's positions and cash)."""
    _require_iso_day(trading_day)
    return f"trader/broker_statements/{trading_day}.json"


def board_key(trading_day: str) -> str:
    """Where one day's board is filed."""
    return f"board/{trading_day}/board.json"


# -- the v1 weekly pipeline, read by phase 0's exit gate --------------------


def legacy_weekly_executions_key(week_anchor: str) -> str:
    """The v1 weekly state machine's executions for one week.

    ``week_anchor`` is a :func:`weekly_anchor` session, never a raw render day. A producer in
    nous-ergon-ops counts and files `legacy-weekly-executions.v2`: name, start, stop, duration
    and status per execution. The gate only reads it, so a reading can be replayed and needs no
    AWS access. An absent document reads UNMET; a `v1` document reads UNMEASURABLE.
    `tests/test_legacy_weekly_executions_contract.py` holds both sides to one fixture.
    """
    return f"legacy/weekly/{week_anchor}/executions.json"


def legacy_weekly_ruling_key(week_anchor: str) -> str:
    """A human's recorded ruling that one v1 weekly cycle SUCCEEDED.

    Read only when that week's executions do not meet the success floor themselves, and shown
    beside the failed reading. It names who ruled, when, on what evidence and which exact
    executions it covers (`crucible.gate.legacy_weekly_ruling_refusals`). Written by an
    operator, never by the producer of the executions, which could else clear its own failure.
    """
    if not week_anchor:
        raise ValueError("week_anchor must be non-empty")
    return f"legacy/weekly/{week_anchor}/ruling.json"


def legacy_dead_lambdas_key(week_anchor: str) -> str:
    """The probe that six v1 Lambda functions are deleted (`legacy-dead-lambdas.v1`).

    A producer in nous-ergon-ops probes; the gate only reads. The probe is per EXACT name,
    never a prefix: four live functions share a prefix with a deleted one. The consumer refuses
    a document that does not cover every name.
    """
    return f"legacy/lambdas/{week_anchor}/probe.json"


# -- the 6am PT morning report (alpha-engine-config-I9896) ------------------


def morning_report_key(trading_day: str, calendar_date: str) -> str:
    """The exact message `report.morning` delivered, beside its manifest.

    Under the job's own manifest prefix, so no second write grant is needed.
    ``calendar_date`` is the firing: it runs every calendar day, and Saturday, Sunday and
    Monday share Friday's trading day, so without it they would overwrite each other.
    """
    return f"{manifest_prefix('report.morning', trading_day)}{calendar_date}/message.txt"


def morning_update_key(trading_day: str, calendar_date: str) -> str:
    """The FULL daily update `report.morning` also posts to the tracker, as filed here.

    The posted comment can be edited or deleted; this copy cannot (`alpha-engine-config-I10123`).
    """
    return f"{manifest_prefix('report.morning', trading_day)}{calendar_date}/update.md"


def morning_history_row_key(trading_day: str, calendar_date: str) -> str:
    """One delivery's facts as JSON, from which the tracker's history index is rebuilt.

    Fields: `trading_day`, `delivered_pt`, `phases`, `acceptance_met`, `acceptance_total`,
    `comment_url`.
    """
    return f"{manifest_prefix('report.morning', trading_day)}{calendar_date}/history_row.json"


#: A trigger name comes from an environment variable and becomes a key segment.
TRIGGER_RE = re.compile(r"^[a-z][a-z0-9_]*$")

#: Recorded when the invocation did not say what started it. It is written, not left out, and
#: never counts as a scheduled firing.
TRIGGER_UNKNOWN = "unknown"


def morning_trigger_key(trading_day: str, calendar_date: str, trigger: str) -> str:
    """Evidence of WHAT started this delivery, beside its manifest.

    The trigger is in the key so that a check for "a delivery no human dispatched" needs only
    an existence test: `runs/report.morning/*/*/trigger.schedule`. The manifest cannot say it:
    a scheduled run and a dispatched one are both `live`.
    """
    if not TRIGGER_RE.match(trigger):
        raise ValueError(
            f"{trigger!r} is not a trigger name. It becomes a key segment, so it is "
            f"constrained to {TRIGGER_RE.pattern} rather than trusted — an environment "
            "variable concatenated into an S3 key is a path the caller chooses."
        )
    return f"{manifest_prefix('report.morning', trading_day)}{calendar_date}/trigger.{trigger}"


# -- the acceptance suite's reading, filed as an artifact (I9902) -----------


def acceptance_reading_key(trading_day: str) -> str:
    """Where `main`'s plan §2 acceptance reading is filed: the only progress figure (§12 rule 3).

    The document :func:`parse_acceptance_reading` reads::

        {"met": int, "unmet": int, "unmeasurable": int,
         "commit": str, "measured_at": str,
         "met_clauses": [str],
         "unmet_clauses": [str], "unmeasurable_clauses": [str],
         "store_versioning": str}

    The three clause lists and `store_versioning` are optional. An absent list means "not
    filed", never "there are none", so a gate clause that asks about one id reads UNMEASURABLE
    without it (`alpha-engine-config-I9964`). `store_versioning` is the bucket's `Status`
    verbatim, absent when the read failed. `unmeasurable` ("we could not ask") is never folded
    into `unmet`, and `commit` is the sha the reading was taken at.
    """
    if not trading_day:
        raise ValueError("trading_day must be non-empty")
    return f"report/acceptance/{trading_day}.json"


#: The fields a reading must carry before anything quotes a figure from it.
ACCEPTANCE_REQUIRED_FIELDS: tuple[str, ...] = ("met", "unmet", "unmeasurable", "commit")


@dataclass(frozen=True)
class AcceptanceReading:
    """One parsed §2 acceptance reading. Complete by construction: a document with a required
    field missing parses to `None`, never to a partial instance.
    """

    met: int
    unmet: int
    unmeasurable: int
    commit: str
    measured_at: str | None
    #: `None` in any list below means the producer filed none, never "there are none".
    unmet_clauses: tuple[str, ...] | None
    unmeasurable_clauses: tuple[str, ...] | None
    met_clauses: tuple[str, ...] | None = None
    #: The bucket's versioning `Status` verbatim. `None` is never `Suspended`.
    store_versioning: str | None = None

    @property
    def total(self) -> int:
        return self.met + self.unmet + self.unmeasurable


def _clause_ids(document: dict[str, object], field_name: str) -> tuple[str, ...] | None:
    named = document.get(field_name)
    if not isinstance(named, list) or not named:
        return None
    # Runtime list checks cannot recover the element type from an untyped JSON document.
    return tuple(str(cid) for cid in cast("list[object]", named))


def parse_acceptance_reading(document: object) -> AcceptanceReading | None:
    """The one reader of an acceptance artifact. `None` when it is not one.

    `crucible.morning` and `crucible.board` both use it, so the message and the page it links
    to cannot disagree about what counts as a reading. All four required fields must be
    present: three real integers (a `bool` is not one) and a non-empty `commit`. The caller
    handles an absent or unreadable key.
    """
    if not isinstance(document, dict):
        return None
    # JSON decoding enters through an untyped mapping; validation below narrows every field.
    document = cast("dict[str, object]", document)
    counts: list[int] = []
    for field_name in ("met", "unmet", "unmeasurable"):
        value = document.get(field_name)
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        counts.append(value)
    commit = document.get("commit")
    if not isinstance(commit, str) or not commit:
        return None
    measured_at = document.get("measured_at")
    versioning = document.get("store_versioning")
    return AcceptanceReading(
        met=counts[0],
        unmet=counts[1],
        unmeasurable=counts[2],
        commit=commit,
        measured_at=measured_at if isinstance(measured_at, str) and measured_at else None,
        unmet_clauses=_clause_ids(document, "unmet_clauses"),
        unmeasurable_clauses=_clause_ids(document, "unmeasurable_clauses"),
        met_clauses=_clause_ids(document, "met_clauses"),
        store_versioning=versioning if isinstance(versioning, str) and versioning else None,
    )


# -- v1 point-in-time snapshots in the DATA bucket -------------------------


#: Helpers that name objects in the DATA bucket (`CRUCIBLE_ARCTIC_BUCKET`), not in this store.
#: Crucible only reads them, as point-in-time feature inputs. The store-prefix grant guard
#: in nous-ergon-ops skips the names listed here and fails on one that is not a function.
DATA_BUCKET_KEY_HELPERS: tuple[str, ...] = (
    "fundamental_snapshot_key",
    "constituents_key",
    "inst_ownership_key",
    "edgar_fundamentals_session_key",
)


def fundamental_snapshot_key(label: dt.date) -> str:
    return f"features/{label.isoformat()}/fundamental.parquet"


def constituents_key(label: dt.date) -> str:
    return f"market_data/weekly/{label.isoformat()}/constituents.json"


def inst_ownership_key(year: int, quarter: int) -> str:
    return f"data/inst_ownership/{year}Q{quarter}/latest.parquet"


def edgar_fundamentals_session_key(label: dt.date) -> str:
    """One session of fundamentals from SEC EDGAR companyfacts, admissible the day after ``label``.

    Read by `crucible.data.point_in_time.FilingDatePointInTimeSource`. The older
    `features/{date}/` tree stays for the manifests written against it
    (`alpha-engine-config-I10733`).
    """
    return f"fundamentals_pit/edgar/v1/sessions/{label.isoformat()}.parquet"
