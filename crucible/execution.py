"""The trader's two measured artifacts, as the harness reads them.

Normative sources: plan §4.5 (the fifth attribution row, "execution shortfall
(trader, when present)"), §9.5 (execution-quality row; paper→live entry
condition 2, "the execution-shortfall row populated for every order over that
window, with a declared band"), §10.6 row 6 (shadow books per challenger on
paper); `alpha-engine-config-I10652`, `alpha-engine-config-I10653`.

**Why this module is in the PUBLIC harness.** The PRODUCER of both artifacts is
`nousergon/crucible-trader`, which is private. The consumers are here —
`crucible.report`'s fifth row, and the phase-4 gate clauses that read
presence/status and shadow-book coverage. A contract whose schema lived only
with its producer is a contract the consumer cannot check, so the schemas, the
keys and the validators live here and the trader imports them, exactly as
`trader_evidence.v2` does (`alpha-engine-config-I10648`, `-I11545`).

**The harness never reaches into the trader** (plan §3). Nothing here opens a
broker, a fill log or a trader database: each artifact is a document the trader
AGREED to write into the store, validated on read.

Two artifacts, two schemas:

    trader/execution_shortfall/{trading_day}.json   execution_shortfall.v1
    trader/shadow_books/{trading_day}.json          shadow_books.v1

**`shadow_books` is not `shadow.json`.** `crucible.keys.shadow_key` is an arm's
grading-cycle SELECTION; a shadow BOOK is a simulated position with P&L. Two
artifacts sharing one word under one prefix is how `predictions/` came to hold
two shapes distinguishable only by path depth (`alpha-engine-config-I9822`), so
the book lives under its own `trader/shadow_books/` prefix while both are empty.

**Keys live in `crucible.keys`** (`execution_shortfall_key`,
`shadow_books_key`), the one place every store key shape is expressed, and are
re-exported here so a producer imports one module. Both are under the existing
top-level `trader/` prefix the trader's own role writes; the per-key grant for
the two new documents is an IAM change in `nous-ergon-ops` and lands as one.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from crucible.documents import UnreadableDocumentError, load_store_document
from crucible.keys import (
    TRADER_EXECUTION_SHORTFALL_PREFIX,
    TRADER_SHADOW_BOOKS_PREFIX,
    arm_register_key,
    execution_shortfall_key,
    shadow_books_key,
)
from crucible.models import MetricRecordRow
from crucible.portfolio import COST_MODEL_KINDS, COST_MODELS
from crucible.slots.arms import read_register
from crucible.store import Store

__all__ = [
    "CONTROL_NON_BOOK_STATUS",
    "DECISION_PRICE_BASIS",
    "EXECUTION_METRIC_NAME",
    "EXECUTION_N_FLOOR",
    "EXECUTION_SHORTFALL_SCHEMA_VERSION",
    "EXECUTION_SHORTFALL_SCHEMA_V1",
    "EXECUTION_SHORTFALL_SCHEMA_V2",
    "FILL_SOURCE_BROKER",
    "FILL_SOURCE_SIMULATED_CLOSE",
    "SHADOW_BOOKS_SCHEMA_VERSION",
    "SHADOW_BOOK_METRIC_NAME",
    "SHADOW_FILL_BASIS",
    "TRADER_EXECUTION_SHORTFALL_PREFIX",
    "TRADER_SHADOW_BOOKS_PREFIX",
    "ExecutionArtifactError",
    "ExecutionWindow",
    "ShadowCoverage",
    "execution_shortfall_key",
    "reduce_execution_window",
    "shadow_book_coverage",
    "shadow_books_key",
    "validate_execution_shortfall",
    "validate_shadow_books",
    "weighted_shortfall_ci",
]

EXECUTION_SHORTFALL_SCHEMA_V1 = "execution_shortfall.v1"
EXECUTION_SHORTFALL_SCHEMA_V2 = "execution_shortfall.v2"
# Existing trader producers still write v1-shaped documents.
EXECUTION_SHORTFALL_SCHEMA_VERSION = EXECUTION_SHORTFALL_SCHEMA_V1
SHADOW_BOOKS_SCHEMA_VERSION = "shadow_books.v1"

#: The only decision-price basis the artifact admits: the price at the instant
#: the sizing decision was taken. Recorded in the document, not implied by code.
DECISION_PRICE_BASIS = "sizing_decision"

#: The RULED non-book disposition of a control arm on `shadow_books.v1`
#: (Brian, 2026-10-05, `alpha-engine-config-I12021`). Plan §10.6 row 6 asks for
#: "a simulated book per registered challenger"; a control (`ArmRecord.control`)
#: is scored by the grade's seeded selection (`crucible.slots.grading`), has no
#: construction recipe, and — the planted control being look-ahead — could not
#: honestly be paper-traded. So every daily document LISTS each active control
#: with this status and a `non_book_reason`: never dropped, never a failed book,
#: and never admissible for an arm the register does not mark control.
CONTROL_NON_BOOK_STATUS = "control_scored_by_grade"

#: `execution_shortfall.v1`'s optional `fill_source` (`alpha-engine-config-I12685`).
#: Absent reads as `broker`: every document written before the field existed
#: was a broker's fills or none. `simulated_close` is the staging trader's
#: simulated router (S-19): a record of the plan, never a measured shortfall.
FILL_SOURCE_BROKER = "broker"
FILL_SOURCE_SIMULATED_CLOSE = "simulated_close"

#: Every simulated shadow fill is at the session close (plan §10.6 row 6).
SHADOW_FILL_BASIS = "close"

#: The row name — identical to `crucible.report.ROWS[-1].name`, asserted by test.
EXECUTION_METRIC_NAME = "execution_shortfall_bps"

#: Per-arm realized paper P&L metric on `shadow_books.v1`.
SHADOW_BOOK_METRIC_NAME = "shadow_book_cumulative_net_return_ratio"

#: Filled orders the fifth row needs over its window before its value is read
#: as a measurement. Twenty is one order per session per name for a four-name
#: book over the five-session window — the floor below which a notional-weighted
#: mean is dominated by one fill. Below half of it the row is N/A-LOW-N.
EXECUTION_N_FLOOR = 20

#: Float tolerance for re-derived quantities. Relative, because notional runs
#: to 1e6 and bps to 1e1 in the same document.
_REL_TOL = 1e-6
_ABS_TOL = 1e-6

_BOOTSTRAP_RESAMPLES = 2000
_BOOTSTRAP_SEED = 20260914

_SCHEMA_DIR = Path(__file__).parent / "schemas"


class ExecutionArtifactError(ValueError):
    """A trader artifact exists and does not honour its contract. RAISED, never skipped."""


def _validator(version: str) -> Draft202012Validator:
    return _checked_validator((_SCHEMA_DIR / f"{version}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _checked_validator(schema_text: str) -> Draft202012Validator:
    """Keyed on the schema TEXT, re-read on every call: an edited schema is
    re-checked, and only the repeat metaschema walk of an unchanged one is
    skipped."""
    schema = json.loads(schema_text)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _schema_errors(document: Mapping[str, Any], version: str, origin: str) -> None:
    errors = sorted(_validator(version).iter_errors(document), key=lambda e: list(e.path))
    if errors:
        detail = "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors)
        raise ExecutionArtifactError(f"{origin} does not conform to {version}: {detail}")


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_REL_TOL, abs_tol=_ABS_TOL)


def _metric_rows(document: Mapping[str, Any], origin: str) -> list[dict[str, Any]]:
    rows = list(document["metrics"])
    for row in rows:
        try:
            MetricRecordRow.model_validate(row)
        except ValidationError as exc:
            raise ExecutionArtifactError(
                f"{origin}: metric {row.get('name')!r} is not a MetricRecordRow: {exc}"
            ) from exc
    return rows


def _load(store: Store, key: str) -> dict[str, Any]:
    """One present artifact through the package's single strict reader.

    A document that is not a JSON object raises, naming the key — never read
    as absent, because a truncated artifact is a producer defect, not a
    session the trader did not run.
    """
    try:
        return load_store_document(store, key)
    except UnreadableDocumentError as exc:
        raise ExecutionArtifactError(f"{key} is not readable JSON: {exc}") from exc


def _utc(stamp: str) -> dt.datetime:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))


# -- execution_shortfall.v1 ------------------------------------------------------


def validate_execution_shortfall(
    document: Mapping[str, Any], *, origin: str = EXECUTION_SHORTFALL_SCHEMA_VERSION
) -> dict[str, Any]:
    """Validate a declared v1 or v2 shortfall document and its cross-field rules.

    The single validator both sides call: the trader before it writes, the
    report before it reduces. Returns the document as a plain dict.
    """
    version = document.get("schema_version")
    if version not in (EXECUTION_SHORTFALL_SCHEMA_V1, EXECUTION_SHORTFALL_SCHEMA_V2):
        raise ExecutionArtifactError(
            f"{origin}: unsupported execution-shortfall version {version!r}"
        )
    _schema_errors(document, str(version), origin)
    if version == EXECUTION_SHORTFALL_SCHEMA_V2:
        return _validate_execution_shortfall_v2(document, origin)
    doc = dict(document)
    outcome = doc["outcome"]
    orders = doc["orders"]
    band = doc["band"]
    if not band["upper_bps"] > band["baseline_bps"]:
        raise ExecutionArtifactError(
            f"{origin}: band upper_bps {band['upper_bps']} does not exceed baseline_bps "
            f"{band['baseline_bps']}; a band with no width cannot tell an acceptable fill "
            "from a breach"
        )

    if outcome == "computed":
        if doc["outcome_reason"] is not None:
            raise ExecutionArtifactError(f"{origin}: a computed document carries no outcome_reason")
        if not orders:
            raise ExecutionArtifactError(
                f"{origin}: outcome 'computed' with zero orders. A session with no orders is "
                "'no_orders' — a fact — and must say so rather than read as a measured zero"
            )
    else:
        if not (doc["outcome_reason"] or "").strip():
            raise ExecutionArtifactError(
                f"{origin}: outcome {outcome!r} must name its reason; an unexplained "
                "not-measured state is indistinguishable from a silent one"
            )
    if outcome == "no_orders" and orders:
        raise ExecutionArtifactError(
            f"{origin}: outcome 'no_orders' carries {len(orders)} order(s)"
        )

    seen: set[str] = set()
    for order in orders:
        _validate_order(order, origin)
        if order["order_id"] in seen:
            raise ExecutionArtifactError(
                f"{origin}: order_id {order['order_id']!r} appears twice; a duplicated fill "
                "double-counts its shortfall"
            )
        seen.add(order["order_id"])

    summary = doc["summary"]
    metrics = _metric_rows(doc, origin)
    if outcome == "not_computed":
        if summary is not None:
            raise ExecutionArtifactError(
                f"{origin}: a not_computed document carries a summary; a figure beside a "
                "producer failure is a figure nobody measured"
            )
        return doc
    if summary is None:
        raise ExecutionArtifactError(f"{origin}: outcome {outcome!r} requires a summary")

    filled = [o for o in orders if o["filled_quantity"] > 0]
    notional = sum(o["notional_usd"] for o in orders)
    decision_notional = sum(o["decision_notional_usd"] for o in orders)
    shortfall_usd = sum(o["shortfall_usd"] for o in orders)
    expected = {
        "n_orders": len(orders),
        "n_filled": len(filled),
    }
    for name, value in expected.items():
        if summary[name] != value:
            raise ExecutionArtifactError(
                f"{origin}: summary.{name} is {summary[name]} but the orders give {value}"
            )
    if not _close(summary["notional_usd"], notional):
        raise ExecutionArtifactError(
            f"{origin}: summary.notional_usd {summary['notional_usd']} != sum of orders {notional}"
        )
    if not _close(summary["decision_notional_usd"], decision_notional):
        raise ExecutionArtifactError(
            f"{origin}: summary.decision_notional_usd {summary['decision_notional_usd']} != "
            f"sum of orders {decision_notional}"
        )
    if not _close(summary["shortfall_usd"], shortfall_usd):
        raise ExecutionArtifactError(
            f"{origin}: summary.shortfall_usd {summary['shortfall_usd']} != sum of orders "
            f"{shortfall_usd}"
        )
    weighted = summary["shortfall_bps_notional_weighted"]
    if decision_notional > 0:
        derived = shortfall_usd / decision_notional * 1e4
        if weighted is None or not _close(weighted, derived):
            raise ExecutionArtifactError(
                f"{origin}: summary.shortfall_bps_notional_weighted {weighted} != "
                f"shortfall_usd / decision_notional_usd × 1e4 = {derived}"
            )
    elif weighted is not None:
        raise ExecutionArtifactError(
            f"{origin}: zero filled notional cannot carry a weighted shortfall ({weighted})"
        )

    named = [m for m in metrics if m["name"] == EXECUTION_METRIC_NAME]
    if outcome == "computed":
        if len(named) != 1:
            raise ExecutionArtifactError(
                f"{origin}: a computed document carries {len(named)} "
                f"{EXECUTION_METRIC_NAME!r} metric(s), exactly one required — the row "
                "arrives as a MetricRecord the way every other producer's rows do"
            )
        value = named[0].get("value")
        if weighted is None:
            if value is not None:
                raise ExecutionArtifactError(
                    f"{origin}: metric value {value} on a session with no filled notional"
                )
        elif value is None or not _close(float(value), weighted):
            raise ExecutionArtifactError(
                f"{origin}: metric {EXECUTION_METRIC_NAME!r} value {value} != summary "
                f"shortfall_bps_notional_weighted {weighted}"
            )
    return doc


def _validate_execution_shortfall_v2(
    document: Mapping[str, Any],  # pyright: ignore[reportExplicitAny]
    origin: str,
) -> dict[str, Any]:  # pyright: ignore[reportExplicitAny]
    """Validate the complete, execution-level v2 implementation-shortfall contract."""
    doc = dict(document)
    seen_orders: set[str] = set()
    seen_executions: set[str] = set()
    totals = {
        name: 0.0
        for name in (
            "intended_decision_notional_usd",
            "delay_usd",
            "execution_usd",
            "fees_usd",
            "unfilled_opportunity_usd",
            "gross_shortfall_usd",
            "net_shortfall_usd",
        )
    }
    for order in doc["orders"]:
        oid = order["order_id"]
        if oid in seen_orders:
            raise ExecutionArtifactError(f"{origin}: order_id {oid!r} appears twice")
        seen_orders.add(oid)
        if order["decision_id"] != doc["decision_id"]:
            raise ExecutionArtifactError(f"{origin}: order {oid!r} has an inconsistent decision_id")
        if _utc(order["submitted_at_utc"]) < _utc(order["decided_at_utc"]):
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} was submitted before its decision"
            )
        executions = order["executions"]
        filled = sum(float(execution["quantity"]) for execution in executions)
        fee_values = [execution["fee_usd"] for execution in executions]
        fees = sum(float(fee) for fee in fee_values if fee is not None)
        for execution in executions:
            eid = execution["execution_id"]
            if eid in seen_executions:
                raise ExecutionArtifactError(f"{origin}: execution_id {eid!r} appears twice")
            seen_executions.add(eid)
            if execution["order_id"] != oid:
                raise ExecutionArtifactError(f"{origin}: execution {eid!r} names another order")
        if not _close(filled, float(order["filled_quantity"])) or filled > order[
            "intended_quantity"
        ] * (1 + _REL_TOL):
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} filled quantity disagrees with its executions "
                "or intention"
            )
        if (None in fee_values) != (order["fees_usd"] is None) or (
            order["fees_usd"] is not None and not _close(fees, float(order["fees_usd"]))
        ):
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} fees_usd disagrees with its executions"
            )
        status = order["status"]
        intended_quantity = float(order["intended_quantity"])
        status_ok = (
            (status == "filled" and _close(filled, intended_quantity))
            or (status == "partially_filled" and 0 < filled < intended_quantity)
            or (status == "cancelled" and filled < intended_quantity)
            or (status == "rejected" and filled == 0)
        )
        if not status_ok:
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} status is inconsistent with its quantities"
            )

        unavailable = (
            order["arrival_price"] is None
            or doc["terminal_mark"]["price"] is None
            or None in fee_values
        )
        components = order["components"]
        if unavailable:
            if any(components[name] is not None for name in components):
                raise ExecutionArtifactError(
                    f"{origin}: order {oid!r} with missing observations carries cost components"
                )
            continue
        sign = 1.0 if order["side"] == "buy" else -1.0
        intended = float(order["intended_quantity"])
        decision = float(order["decision_price"])
        arrival = float(order["arrival_price"])
        terminal = float(doc["terminal_mark"]["price"])
        # Paper-minus-actual portfolio cost: filled price slippage plus unfilled
        # terminal opportunity. Delay applies to filled quantity only, otherwise
        # arrival delay on unfilled shares is counted again in opportunity.
        delay = sign * (arrival - decision) * filled
        execution_cost = sum(
            sign * (float(e["price"]) - arrival) * float(e["quantity"]) for e in executions
        )
        opportunity = sign * (terminal - decision) * (intended - filled)
        gross = delay + execution_cost + opportunity
        expected = {
            "delay_usd": delay,
            "execution_usd": execution_cost,
            "fees_usd": fees,
            "unfilled_opportunity_usd": opportunity,
            "gross_shortfall_usd": gross,
            "net_shortfall_usd": gross + fees,
        }
        for name, value in expected.items():
            if components[name] is None or not _close(float(components[name]), value):
                raise ExecutionArtifactError(
                    f"{origin}: order {oid!r} component {name} is inconsistent"
                )
            totals[name] += value
        totals["intended_decision_notional_usd"] += intended * decision

    summary = doc["summary"]
    complete = not doc["orders"] or (
        all(
            o["arrival_price"] is not None
            and all(e["fee_usd"] is not None for e in o["executions"])
            for o in doc["orders"]
        )
        and doc["terminal_mark"]["price"] is not None
    )
    if bool(summary["complete"]) != complete:
        raise ExecutionArtifactError(
            f"{origin}: summary.complete is inconsistent with unavailable inputs"
        )
    if not complete:
        if any(summary[name] is not None for name in totals):
            raise ExecutionArtifactError(
                f"{origin}: incomplete inputs cannot carry summary cost totals"
            )
        return doc
    for name, value in totals.items():
        if summary[name] is None or not _close(float(summary[name]), value):
            raise ExecutionArtifactError(f"{origin}: summary.{name} disagrees with its orders")
    denominator = totals["intended_decision_notional_usd"]
    for name, dollars in (
        ("gross_shortfall_bps", totals["gross_shortfall_usd"]),
        ("net_shortfall_bps", totals["net_shortfall_usd"]),
    ):
        derived = dollars / denominator * 1e4 if denominator else None
        if (derived is None and summary[name] is not None) or (
            derived is not None
            and (summary[name] is None or not _close(float(summary[name]), derived))
        ):
            raise ExecutionArtifactError(f"{origin}: summary.{name} is inconsistent")
    return doc


def _validate_order(order: Mapping[str, Any], origin: str) -> None:
    oid = order["order_id"]
    if _utc(order["submitted_at_utc"]) < _utc(order["decided_at_utc"]):
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} submitted at {order['submitted_at_utc']} before its "
            f"sizing decision at {order['decided_at_utc']}. The decision price is the price "
            "at the decision instant; an order that predates its decision was not sized by it"
        )
    if order["filled_quantity"] > order["quantity"] * (1 + _REL_TOL):
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} filled {order['filled_quantity']} of {order['quantity']}"
        )
    sign = 1.0 if order["side"] == "buy" else -1.0
    if order["filled_quantity"] == 0:
        if order["fill_price"] is not None or order["shortfall_bps"] is not None:
            raise ExecutionArtifactError(
                f"{origin}: unfilled order {oid!r} carries a fill price or shortfall"
            )
        if (
            order["notional_usd"] != 0
            or order["decision_notional_usd"] != 0
            or order["shortfall_usd"] != 0
        ):
            raise ExecutionArtifactError(
                f"{origin}: unfilled order {oid!r} carries non-zero notional or shortfall_usd"
            )
        return
    if order["fill_price"] is None or order["shortfall_bps"] is None:
        raise ExecutionArtifactError(
            f"{origin}: filled order {oid!r} carries no fill price or no shortfall — orders "
            "placed and shortfall not computed is a producer failure ('not_computed')"
        )
    decision = order["decision_price"]
    fill = order["fill_price"]
    qty = order["filled_quantity"]
    checks = {
        "notional_usd": qty * fill,
        "decision_notional_usd": qty * decision,
        "shortfall_bps": sign * (fill - decision) / decision * 1e4,
        "shortfall_usd": sign * (fill - decision) * qty,
    }
    for name, derived in checks.items():
        if not _close(float(order[name]), derived):
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} {name} {order[name]} != {derived} re-derived from "
                "side, decision_price, fill_price and filled_quantity"
            )


@dataclass(frozen=True)
class ExecutionWindow:
    """What the trader filed over a window of sessions, reduced but not graded."""

    sessions: tuple[str, ...]
    sources: tuple[str, ...]
    missing: tuple[str, ...]
    no_orders: tuple[str, ...]
    not_computed: tuple[tuple[str, str], ...]
    order_bps: tuple[float, ...]
    order_notional: tuple[float, ...]
    order_day: tuple[str, ...]
    notional_usd: float
    decision_notional_usd: float
    shortfall_usd: float
    band: dict[str, Any] | None
    gross_shortfall_usd: float = field(default=0.0)
    fees_usd: float = field(default=0.0)
    delay_usd: float = field(default=0.0)
    execution_usd: float = field(default=0.0)
    unfilled_opportunity_usd: float = field(default=0.0)
    complete: bool = field(default=True)
    legacy_v1: tuple[str, ...] = field(default=())
    v2_sessions: tuple[str, ...] = field(default=())
    complete_v2_sessions: tuple[str, ...] = field(default=())
    filled_order_count: int | None = field(default=None)
    legacy_shortfall_usd: float = field(default=0.0)
    legacy_decision_notional_usd: float = field(default=0.0)
    placeholder_band: bool = field(default=False)
    #: Sessions whose `computed` document says `fill_source: simulated_close`.
    #: Named, and never pooled into the orders above (`alpha-engine-config-I12685`).
    simulated: tuple[str, ...] = field(default=())

    @property
    def filed_any(self) -> bool:
        return bool(self.sources)

    @property
    def n_filled(self) -> int:
        return len(self.order_bps) if self.filled_order_count is None else self.filled_order_count

    @property
    def weighted_bps(self) -> float | None:
        if self.decision_notional_usd <= 0:
            return None
        return self.shortfall_usd / self.decision_notional_usd * 1e4


def reduce_execution_window(store: Store, sessions: Sequence[str]) -> ExecutionWindow:
    """Read each session and reduce costs on one explicit measurement basis.

    V2 uses net cost / intended notional, including unfilled orders. V1 uses
    price-only cost / filled notional and remains a separate disclosure when
    any v2 document is present. The bootstrap samples the same order costs
    as the reported ratio, clustered by day; executions never inflate N.

    Absence is per session and named (``missing``); a corrupt or
    non-conforming artifact RAISES, naming the key — a truncated document must
    not read as a session the trader simply did not run. Bands must agree
    across the window: pooling shortfall graded against two different red
    lines produces a status measured against neither.

    A `computed` session whose fills are `simulated_close` (the staging
    trader's simulated router, `alpha-engine-config-I12685`) is named in
    ``simulated`` and its orders are NEVER pooled: a fill at the close with
    declared zero slippage is the plan restated, not an execution measured.
    """
    sources: list[str] = []
    missing: list[str] = []
    no_orders: list[str] = []
    not_computed: list[tuple[str, str]] = []
    simulated: list[str] = []
    bps: list[float] = []
    notional: list[float] = []
    order_day: list[str] = []
    total_notional = 0.0
    total_decision_notional = 0.0
    total_shortfall = 0.0
    total_gross = total_fees = total_delay = total_execution = total_opportunity = 0.0
    complete = True
    legacy_v1: list[str] = []
    band: dict[str, Any] | None = None
    documents = {
        day: validate_execution_shortfall(
            _load(store, execution_shortfall_key(day)), origin=execution_shortfall_key(day)
        )
        for day in sessions
        if store.exists(execution_shortfall_key(day))
    }
    v2_sessions = tuple(
        day
        for day, doc in documents.items()
        if doc["schema_version"] == EXECUTION_SHORTFALL_SCHEMA_V2
    )
    filled_order_count = 0
    legacy_shortfall = legacy_notional = 0.0
    for day in sessions:
        key = execution_shortfall_key(day)
        if day not in documents:
            missing.append(day)
            continue
        doc = documents[day]
        if doc["trading_day"] != day:
            raise ExecutionArtifactError(
                f"{key} declares trading_day {doc['trading_day']}; an artifact misfiled under "
                "another session's key would grade that session with this one's fills"
            )
        sources.append(key)
        if band is None:
            band = dict(doc["band"])
        elif dict(doc["band"]) != band:
            raise ExecutionArtifactError(
                f"{key} declares band {doc['band']} but an earlier session in the window "
                f"declared {band}; one row cannot be graded against two red lines"
            )
        if doc["schema_version"] == EXECUTION_SHORTFALL_SCHEMA_V2:
            summary = doc["summary"]
            if not summary["complete"]:
                complete = False
                not_computed.append((day, "complete execution-cost inputs are unavailable"))
                continue
            if not doc["orders"]:
                no_orders.append(day)
            for order in doc["orders"]:
                intended_notional = float(order["intended_quantity"]) * float(
                    order["decision_price"]
                )
                bps.append(
                    float(order["components"]["net_shortfall_usd"]) / intended_notional * 1e4
                )
                notional.append(intended_notional)
                order_day.append(day)
                filled_order_count += int(order["filled_quantity"] > 0)
            total_decision_notional += float(summary["intended_decision_notional_usd"])
            total_notional += sum(
                float(e["quantity"]) * float(e["price"])
                for o in doc["orders"]
                for e in o["executions"]
            )
            total_gross += float(summary["gross_shortfall_usd"])
            total_fees += float(summary["fees_usd"])
            total_delay += float(summary["delay_usd"])
            total_execution += float(summary["execution_usd"])
            total_opportunity += float(summary["unfilled_opportunity_usd"])
            total_shortfall += float(summary["net_shortfall_usd"])
            continue
        legacy_v1.append(day)
        complete = False
        if doc["outcome"] == "no_orders":
            no_orders.append(day)
            continue
        if doc["outcome"] == "not_computed":
            not_computed.append((day, str(doc["outcome_reason"])))
            continue
        if doc.get("fill_source", FILL_SOURCE_BROKER) == FILL_SOURCE_SIMULATED_CLOSE:
            simulated.append(day)
            continue
        legacy_shortfall += float(doc["summary"]["shortfall_usd"])
        legacy_notional += float(doc["summary"]["decision_notional_usd"])
        if v2_sessions:
            continue  # v1 price-only cost is disclosed separately, never pooled with v2 net cost.
        for order in doc["orders"]:
            if order["filled_quantity"] > 0:
                filled_order_count += 1
                bps.append(float(order["shortfall_bps"]))
                notional.append(float(order["decision_notional_usd"]))
                order_day.append(day)
        total_notional += float(doc["summary"]["notional_usd"])
        total_decision_notional += float(doc["summary"]["decision_notional_usd"])
        total_shortfall += float(doc["summary"]["shortfall_usd"])
        total_gross += float(doc["summary"]["shortfall_usd"])
        total_execution += float(doc["summary"]["shortfall_usd"])
    return ExecutionWindow(
        sessions=tuple(sessions),
        sources=tuple(sources),
        missing=tuple(missing),
        no_orders=tuple(no_orders),
        not_computed=tuple(not_computed),
        order_bps=tuple(bps),
        order_notional=tuple(notional),
        order_day=tuple(order_day),
        notional_usd=total_notional,
        decision_notional_usd=total_decision_notional,
        shortfall_usd=total_shortfall,
        gross_shortfall_usd=total_gross,
        fees_usd=total_fees,
        delay_usd=total_delay,
        execution_usd=total_execution,
        unfilled_opportunity_usd=total_opportunity,
        complete=complete,
        legacy_v1=tuple(legacy_v1),
        v2_sessions=v2_sessions,
        complete_v2_sessions=tuple(
            day for day in v2_sessions if documents[day]["summary"]["complete"]
        ),
        filled_order_count=filled_order_count,
        legacy_shortfall_usd=legacy_shortfall,
        legacy_decision_notional_usd=legacy_notional,
        band=band,
        placeholder_band=bool(band and band["placeholder"]),
        simulated=tuple(simulated),
    )


def weighted_shortfall_ci(
    order_bps: Sequence[float],
    order_notional: Sequence[float],
    order_day: Sequence[str],
) -> tuple[float | None, float | None]:
    """A seeded 95% percentile BLOCK bootstrap of the NOTIONAL-WEIGHTED mean shortfall.

    Orders are not independent: every order filled on the same trading day
    shares that day's decision-to-fill market move, a common factor in all of
    their shortfalls. Resampling orders i.i.d. treats a day of N correlated
    orders as N independent observations and understates the interval width
    by roughly sqrt(orders per day) — on a ~40-name book, close to 6x too
    tight. This resamples whole TRADING DAYS with replacement instead: each
    draw picks k = the number of distinct trading days in the window (with
    replacement), takes every drawn day's orders as one block, and recomputes
    the notional-weighted ratio over the pooled block. That keeps the
    correlation structure inside a day intact across every draw, so the
    interval reflects the actual number of independent observations — trading
    days, not orders.

    ``order_day`` is REQUIRED, not optional: a default would let a call site
    keep resampling orders i.i.d. by omission, silently reintroducing the
    defect this replaces. Fewer than two DISTINCT trading days, or a
    degenerate zero-width result, is no interval (None), never certainty —
    many orders crowded onto a single day is still one observation of that
    day's common factor, not evidence of precision.
    """
    n = len(order_bps)
    if n != len(order_notional) or n != len(order_day):
        raise ValueError(
            f"{n} shortfalls against {len(order_notional)} notionals and "
            f"{len(order_day)} day labels"
        )
    by_day: dict[str, list[int]] = {}
    for i, day in enumerate(order_day):
        by_day.setdefault(day, []).append(i)
    days = sorted(by_day)
    k = len(days)
    if k < 2:
        return (None, None)
    rng = random.Random(_BOOTSTRAP_SEED)
    draws: list[float] = []
    for _ in range(_BOOTSTRAP_RESAMPLES):
        drawn_days = [days[rng.randrange(k)] for _ in range(k)]
        idx = [i for day in drawn_days for i in by_day[day]]
        w = sum(order_notional[i] for i in idx)
        if w <= 0:
            continue
        draws.append(sum(order_bps[i] * order_notional[i] for i in idx) / w)
    if len(draws) < _BOOTSTRAP_RESAMPLES // 2:
        return (None, None)
    draws.sort()
    low = draws[int(0.025 * len(draws))]
    high = draws[int(0.975 * len(draws)) - 1]
    if low == high:
        return (None, None)
    return (low, high)


# -- shadow_books.v1 -------------------------------------------------------------


def validate_shadow_books(
    document: Mapping[str, Any], *, origin: str = SHADOW_BOOKS_SCHEMA_VERSION
) -> dict[str, Any]:
    """Validate one `shadow_books.v1` document, schema AND cross-field rules.

    The cost-model check is the "same cost model the S grade charges" contract
    at the harness boundary: a book's model must be a name in
    `crucible.portfolio.COST_MODELS`, of the kind `COST_MODEL_KINDS` assigns it,
    carrying exactly that model's declared parameters. A shadow book charged by
    anything else measures a different object from the grade.
    """
    _schema_errors(document, SHADOW_BOOKS_SCHEMA_VERSION, origin)
    doc = dict(document)
    active = list(doc["active_arms"])
    if len(set(active)) != len(active):
        raise ExecutionArtifactError(f"{origin}: active_arms lists an arm twice")
    arms = [b["arm_id"] for b in doc["books"]]
    if len(set(arms)) != len(arms):
        raise ExecutionArtifactError(f"{origin}: an arm carries two books")
    uncovered = sorted(set(active) - set(arms))
    if uncovered:
        raise ExecutionArtifactError(
            f"{origin}: active arm(s) {uncovered} carry no book, not even a failed one. An arm "
            "with no shadow book is a finding and is recorded as a failed book — a collection "
            "that quietly shrinks is the min_active_arms defect"
        )
    unregistered = sorted(set(arms) - set(active))
    if unregistered:
        raise ExecutionArtifactError(
            f"{origin}: book(s) for {unregistered}, which are not active in the register read"
        )

    metrics = _metric_rows(doc, origin)
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for m in metrics:
        if m["name"] == SHADOW_BOOK_METRIC_NAME:
            by_arm.setdefault(str(m.get("arm_id")), []).append(m)

    for book in doc["books"]:
        _validate_book(book, doc["trading_day"], origin)
        rows = by_arm.get(book["arm_id"], [])
        if book["status"] == CONTROL_NON_BOOK_STATUS and rows:
            raise ExecutionArtifactError(
                f"{origin}: control {book['arm_id']!r} is recorded as "
                f"{CONTROL_NON_BOOK_STATUS!r} yet carries {len(rows)} "
                f"{SHADOW_BOOK_METRIC_NAME!r} metric(s); a non-book earned nothing anyone measured"
            )
        if book["status"] == "advanced":
            if len(rows) != 1:
                raise ExecutionArtifactError(
                    f"{origin}: advanced book {book['arm_id']!r} carries {len(rows)} "
                    f"{SHADOW_BOOK_METRIC_NAME!r} metric(s), exactly one required"
                )
            value = rows[0].get("value")
            if value is None or not _close(float(value), book["cumulative_net_return_ratio"]):
                raise ExecutionArtifactError(
                    f"{origin}: {book['arm_id']!r} metric value {value} != "
                    f"cumulative_net_return_ratio {book['cumulative_net_return_ratio']}"
                )
    return doc


def _validate_book(book: Mapping[str, Any], trading_day: str, origin: str) -> None:
    arm = book["arm_id"]
    days = list(book["days_advanced"])
    if book["sessions"] != len(days):
        raise ExecutionArtifactError(
            f"{origin}: {arm!r} sessions {book['sessions']} != len(days_advanced) {len(days)}"
        )
    if days != sorted(set(days)):
        raise ExecutionArtifactError(f"{origin}: {arm!r} days_advanced is not strictly increasing")
    numeric = (
        "portfolio_notional_usd",
        "gross_return_ratio",
        "cost_bps",
        "net_return_ratio",
        "cumulative_net_return_ratio",
        "turnover_one_way_ratio",
    )
    non_book_reason = book.get("non_book_reason")
    if book["status"] == CONTROL_NON_BOOK_STATUS:
        if not (non_book_reason or "").strip():
            raise ExecutionArtifactError(
                f"{origin}: control {arm!r} is recorded as {CONTROL_NON_BOOK_STATUS!r} with no "
                "non_book_reason; the ruled disposition is a status AND a reason"
            )
        if book["failure_reason"] is not None:
            raise ExecutionArtifactError(
                f"{origin}: control {arm!r} is recorded as {CONTROL_NON_BOOK_STATUS!r} and also "
                "carries a failure_reason; a control is either the ruled non-book or a failure"
            )
        if (
            any(book[name] is not None for name in numeric)
            or book["cost_model"] is not None
            or book["inception_trading_day"] is not None
            or days
            or book["weights"]
        ):
            raise ExecutionArtifactError(
                f"{origin}: control {arm!r} is recorded as {CONTROL_NON_BOOK_STATUS!r} but carries "
                "book content (a figure, cost model, inception, advanced day or weight); a "
                "non-book holds nothing"
            )
        return
    if non_book_reason is not None:
        raise ExecutionArtifactError(
            f"{origin}: {book['status']} book {arm!r} carries a non_book_reason, which only a "
            f"{CONTROL_NON_BOOK_STATUS!r} control entry may"
        )
    if book["status"] == "failed":
        if not (book["failure_reason"] or "").strip():
            raise ExecutionArtifactError(f"{origin}: failed book {arm!r} names no failure_reason")
        if any(book[name] is not None for name in numeric):
            raise ExecutionArtifactError(
                f"{origin}: failed book {arm!r} carries a return figure; a book that did not "
                "advance earned nothing anyone measured"
            )
        return
    if book["failure_reason"] is not None:
        raise ExecutionArtifactError(f"{origin}: advanced book {arm!r} carries a failure_reason")
    missing = [name for name in numeric if book[name] is None]
    if missing or book["cost_model"] is None or book["inception_trading_day"] is None:
        raise ExecutionArtifactError(
            f"{origin}: advanced book {arm!r} is missing {missing or ['cost_model/inception']}"
        )
    if not days or days[-1] != trading_day or days[0] != book["inception_trading_day"]:
        raise ExecutionArtifactError(
            f"{origin}: advanced book {arm!r} days_advanced must run from its inception "
            f"{book['inception_trading_day']} to this session {trading_day}; got "
            f"{days[:1]}..{days[-1:]}"
        )
    model = book["cost_model"]
    name = model["name"]
    if name not in COST_MODELS:
        raise ExecutionArtifactError(
            f"{origin}: {arm!r} is charged by cost model {name!r}, which is not in "
            f"crucible.portfolio.COST_MODELS {sorted(COST_MODELS)}; a shadow book charged "
            "differently from the S grade measures a different object"
        )
    if model["kind"] != COST_MODEL_KINDS[name]:
        raise ExecutionArtifactError(
            f"{origin}: {arm!r} cost model {name!r} recorded as kind {model['kind']!r}; "
            f"the registry says {COST_MODEL_KINDS[name]!r}"
        )
    if set(model["params"]) != set(COST_MODELS[name]):
        raise ExecutionArtifactError(
            f"{origin}: {arm!r} cost model {name!r} declares {sorted(model['params'])}; "
            f"the registry requires exactly {sorted(COST_MODELS[name])}"
        )
    derived_net = book["gross_return_ratio"] - book["cost_bps"] / 1e4
    if not _close(book["net_return_ratio"], derived_net):
        raise ExecutionArtifactError(
            f"{origin}: {arm!r} net_return_ratio {book['net_return_ratio']} != gross − "
            f"cost_bps/1e4 = {derived_net}"
        )


@dataclass(frozen=True)
class ShadowCoverage:
    """A gate-readable reading of shadow-book coverage for one session."""

    met: bool
    detail: str
    sources: tuple[str, ...]


def shadow_book_coverage(
    store: Store,
    trading_day: str,
    *,
    days_served: Sequence[str] | None = None,
) -> ShadowCoverage:
    """Does every active CHALLENGER carry an advanced shadow book, over every served day?

    The reading a phase-4 clause returns MET/UNMET from (I10653 deliverable 4).
    Plan §10.6 row 6 asks for "a simulated book per registered challenger"; a
    control arm is instead held to its RULED non-book disposition
    (`CONTROL_NON_BOOK_STATUS`, `alpha-engine-config-I12021`).

    Which arms are controls is read from the REGISTER the document names
    (`arms/{slot}/register.jsonl`, `ArmRecord.control`), never from the
    document's own say-so: a producer that could mark a challenger
    `control_scored_by_grade` would excuse any book it failed to build.

    UNMET, with the reason, when: the session's artifact is absent; the
    register is unreadable; the document lists no active challenger; any
    challenger's book failed or is recorded as a control non-book; any control
    carries any status but the ruled one; a control the register held active
    on ``trading_day`` is missing from the document; or — given the trader's
    own ``days_served`` — an advanced book on or after its inception is
    missing a day the trader served. A non-conforming artifact RAISES rather
    than reading UNMET, because a corrupt document is a producer defect, not a
    coverage gap.
    """
    key = shadow_books_key(trading_day)
    if not store.exists(key):
        return ShadowCoverage(
            False,
            f"{key} is absent — the trader filed no shadow books for {trading_day}",
            (key,),
        )
    doc = validate_shadow_books(_load(store, key), origin=key)
    register_key = arm_register_key(doc["slot"])
    sources = (key, register_key)
    try:
        register = read_register(store, doc["slot"])
    except Exception as exc:
        # Failure mode swallowed: the register log is unreadable or does not
        # fold. Recording surface: this UNMET reading, which names the key and
        # the error — without the register no control can be told from a
        # challenger, so nothing is excused.
        return ShadowCoverage(
            False,
            f"{register_key} is unreadable ({type(exc).__name__}: {exc}); without the register "
            "no control can be told from a challenger",
            sources,
        )

    def is_control(arm_id: str) -> bool:
        return arm_id in register and register.state(arm_id).record.control

    challengers = [a for a in doc["active_arms"] if not is_control(a)]
    if not challengers:
        return ShadowCoverage(
            False,
            f"{key}: the register the trader read lists no active challenger, so no shadow book "
            "measures anything",
            sources,
        )
    findings: list[str] = []
    listed = set(doc["active_arms"])
    dropped = [
        a for a in register.active_arms(as_of=trading_day) if is_control(a) and a not in listed
    ]
    if dropped:
        findings.append(
            f"control(s) {dropped} active in {register_key} on {trading_day} are missing from the "
            f"document; a control is listed as {CONTROL_NON_BOOK_STATUS!r}, never dropped"
        )
    for book in doc["books"]:
        arm = book["arm_id"]
        if is_control(arm):
            if book["status"] != CONTROL_NON_BOOK_STATUS:
                findings.append(
                    f"{arm}: control recorded as {book['status']!r}"
                    + (f" ({book['failure_reason']})" if book["failure_reason"] else "")
                    + f"; the ruled disposition is {CONTROL_NON_BOOK_STATUS!r}"
                )
            continue
        if book["status"] == CONTROL_NON_BOOK_STATUS:
            findings.append(
                f"{arm}: recorded as {CONTROL_NON_BOOK_STATUS!r} but {register_key} does not mark "
                "it a control; a challenger needs an advanced book"
            )
            continue
        if book["status"] == "failed":
            findings.append(f"{arm}: failed ({book['failure_reason']})")
            continue
        if days_served is not None:
            inception = book["inception_trading_day"]
            advanced = set(book["days_advanced"])
            gap = [d for d in days_served if d >= inception and d not in advanced]
            if gap:
                findings.append(f"{arm}: not advanced on served day(s) {gap}")
    if findings:
        return ShadowCoverage(False, f"{key}: " + "; ".join(findings), sources)
    controls = len(doc["active_arms"]) - len(challengers)
    return ShadowCoverage(
        True,
        f"{key}: {len(challengers)} active challenger(s), every book advanced"
        + ("" if days_served is None else f" on all {len(days_served)} served day(s)")
        + (
            "" if not controls else f"; {controls} control(s) listed as {CONTROL_NON_BOOK_STATUS!r}"
        ),
        sources,
    )
