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
    "EXECUTION_SHORTFALL_SCHEMA_VERSIONS",
    "EXECUTION_SHORTFALL_V2_SCHEMA_VERSION",
    "COST_COMPONENTS",
    "ExecutionCost",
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

EXECUTION_SHORTFALL_SCHEMA_VERSION = "execution_shortfall.v1"
#: The decomposed contract: arrival, per-execution fees, terminal mark and
#: unfilled opportunity, against the intended decision notional. v1 stays
#: readable with its limited scope (filled quantity versus decision price).
EXECUTION_SHORTFALL_V2_SCHEMA_VERSION = "execution_shortfall.v2"
EXECUTION_SHORTFALL_SCHEMA_VERSIONS = (
    EXECUTION_SHORTFALL_SCHEMA_VERSION,
    EXECUTION_SHORTFALL_V2_SCHEMA_VERSION,
)
COST_COMPONENTS = ("delay", "execution", "fee", "unfilled_opportunity")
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
    """Validate one `execution_shortfall` document (v1 or v2), schema AND cross-field rules.

    The single validator both sides call: the trader before it writes, the
    report before it reduces. Dispatches on ``schema_version``; any other
    version is refused rather than guessed at. Returns the document as a plain
    dict.
    """
    version = document.get("schema_version")
    if version == EXECUTION_SHORTFALL_V2_SCHEMA_VERSION:
        return _validate_execution_shortfall_v2(document, origin)
    if version != EXECUTION_SHORTFALL_SCHEMA_VERSION:
        raise ExecutionArtifactError(
            f"{origin}: unreadable execution_shortfall schema_version {version!r}; readable "
            f"versions are {EXECUTION_SHORTFALL_SCHEMA_VERSION!r} and "
            f"{EXECUTION_SHORTFALL_V2_SCHEMA_VERSION!r}"
        )
    return _validate_execution_shortfall_v1(document, origin)


def _validate_execution_shortfall_v1(document: Mapping[str, Any], origin: str) -> dict[str, Any]:
    _schema_errors(document, EXECUTION_SHORTFALL_SCHEMA_VERSION, origin)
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


# -- execution_shortfall.v2 ------------------------------------------------------


def _opt_sum(values: Sequence[float | None]) -> float | None:
    """A sum that stays UNAVAILABLE when any term is: a missing input is never zero."""
    total = 0.0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def _same(actual: float | None, derived: float | None) -> bool:
    if actual is None or derived is None:
        return actual is None and derived is None
    return _close(float(actual), derived)


def _derive_order_v2(order: Mapping[str, Any]) -> dict[str, Any]:
    """Every figure an order's own inputs determine; `None` where an input is missing."""
    sign = 1.0 if order["side"] == "buy" else -1.0
    intended = float(order["intended_quantity"])
    decision = float(order["decision_price"])
    executions = order["executions"]
    filled = float(sum(e["quantity"] for e in executions))
    filled_notional = float(sum(e["quantity"] * e["price"] for e in executions))
    arrival = order["arrival"]["price"]
    mark = order["terminal_mark_price"]
    unfilled = intended - filled
    delay: float | None
    execution: float | None
    fee: float | None
    if filled == 0:
        delay = execution = fee = 0.0
    else:
        delay = None if arrival is None else sign * (arrival - decision) * filled
        execution = None if arrival is None else sign * (filled_notional - arrival * filled)
        fee = _opt_sum([e["fee_usd"] for e in executions])
    if unfilled <= intended * _REL_TOL:
        opportunity: float | None = 0.0
    else:
        opportunity = None if mark is None else sign * (mark - decision) * unfilled
    gross = _opt_sum([delay, execution, opportunity])
    net = None if gross is None or fee is None else gross + fee
    return {
        "sign": sign,
        "filled_quantity": filled,
        "filled_notional": filled_notional,
        "filled_decision_notional": filled * decision,
        "intended_decision_notional": intended * decision,
        "filled_shortfall_usd": sign * (filled_notional - filled * decision),
        "components_usd": {
            "delay": delay,
            "execution": execution,
            "fee": fee,
            "unfilled_opportunity": opportunity,
        },
        "gross_shortfall_usd": gross,
        "net_shortfall_usd": net,
    }


def _validate_order_v2(order: Mapping[str, Any], origin: str) -> dict[str, Any]:
    oid = order["order_id"]
    decided = _utc(order["decided_at_utc"])
    submitted = _utc(order["submitted_at_utc"])
    if submitted < decided:
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} submitted at {order['submitted_at_utc']} before its "
            f"sizing decision at {order['decided_at_utc']}"
        )
    arrival = order["arrival"]
    if (arrival["price"] is None) != (arrival["observed_at_utc"] is None):
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} arrival carries a price without an observation time (or "
            "the reverse); an arrival is observed or it is unavailable"
        )
    if arrival["observed_at_utc"] is not None and _utc(arrival["observed_at_utc"]) < decided:
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} arrival observed before its sizing decision"
        )
    seen: set[str] = set()
    for execution in order["executions"]:
        if execution["execution_id"] in seen:
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} lists execution {execution['execution_id']!r} twice"
            )
        seen.add(execution["execution_id"])
        if _utc(execution["executed_at_utc"]) < submitted:
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} execution {execution['execution_id']!r} precedes "
                "its submission"
            )
    derived = _derive_order_v2(order)
    filled = derived["filled_quantity"]
    intended = float(order["intended_quantity"])
    if filled > intended * (1 + _REL_TOL):
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} executions total {filled} of {intended} intended"
        )
    if not _close(float(order["filled_quantity"]), filled):
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} filled_quantity {order['filled_quantity']} != sum of its "
            f"executions {filled}"
        )
    status = order["status"]
    fully = filled >= intended * (1 - _REL_TOL)
    if status == "filled" and not fully:
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} is 'filled' but executed {filled} of {intended}"
        )
    if status == "partial" and (filled == 0 or fully):
        raise ExecutionArtifactError(
            f"{origin}: order {oid!r} is 'partial' but executed {filled} of {intended}"
        )
    if status in ("rejected", "no_fill") and filled != 0:
        raise ExecutionArtifactError(f"{origin}: {status} order {oid!r} carries executions")
    if status == "cancelled" and fully:
        raise ExecutionArtifactError(f"{origin}: cancelled order {oid!r} is fully executed")
    needs_reason = status in ("rejected", "cancelled", "no_fill")
    if needs_reason and not (order["status_reason"] or "").strip():
        raise ExecutionArtifactError(f"{origin}: {status} order {oid!r} names no status_reason")
    if not needs_reason and order["status_reason"] is not None:
        raise ExecutionArtifactError(f"{origin}: {status} order {oid!r} carries a status_reason")
    for name in COST_COMPONENTS:
        if not _same(order["components_usd"][name], derived["components_usd"][name]):
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} component {name} {order['components_usd'][name]} != "
                f"{derived['components_usd'][name]} re-derived from its inputs (a missing input "
                "is null, never zero)"
            )
    for name in ("gross_shortfall_usd", "net_shortfall_usd"):
        if not _same(order[name], derived[name]):
            raise ExecutionArtifactError(
                f"{origin}: order {oid!r} {name} {order[name]} != {derived[name]} re-derived "
                "from its components"
            )
    return derived


def _validate_execution_shortfall_v2(document: Mapping[str, Any], origin: str) -> dict[str, Any]:
    _schema_errors(document, EXECUTION_SHORTFALL_V2_SCHEMA_VERSION, origin)
    doc = dict(document)
    outcome = doc["outcome"]
    orders = doc["orders"]
    band = doc["band"]
    if not band["upper_bps"] > band["baseline_bps"]:
        raise ExecutionArtifactError(
            f"{origin}: band upper_bps {band['upper_bps']} does not exceed baseline_bps "
            f"{band['baseline_bps']}"
        )
    if outcome == "computed":
        if doc["outcome_reason"] is not None:
            raise ExecutionArtifactError(f"{origin}: a computed document carries no outcome_reason")
        if not orders:
            raise ExecutionArtifactError(
                f"{origin}: outcome 'computed' with zero orders; that is 'no_orders'"
            )
    elif not (doc["outcome_reason"] or "").strip():
        raise ExecutionArtifactError(f"{origin}: outcome {outcome!r} must name its reason")
    if outcome == "no_orders" and orders:
        raise ExecutionArtifactError(
            f"{origin}: outcome 'no_orders' carries {len(orders)} order(s)"
        )

    order_ids: set[str] = set()
    execution_ids: set[str] = set()
    derived_orders: list[dict[str, Any]] = []
    evaluation = doc["evaluation"]
    for order in orders:
        if order["order_id"] in order_ids:
            raise ExecutionArtifactError(f"{origin}: order_id {order['order_id']!r} appears twice")
        order_ids.add(order["order_id"])
        for execution in order["executions"]:
            if execution["execution_id"] in execution_ids:
                raise ExecutionArtifactError(
                    f"{origin}: execution_id {execution['execution_id']!r} appears twice in the "
                    "document; a duplicated execution double-counts its fill and fee"
                )
            execution_ids.add(execution["execution_id"])
        derived_orders.append(_validate_order_v2(order, origin))
        if order["terminal_mark_price"] is not None:
            marked_at = evaluation["terminal_mark_at_utc"]
            if marked_at is None:
                raise ExecutionArtifactError(
                    f"{origin}: order {order['order_id']!r} carries a terminal mark but the "
                    "evaluation names no terminal_mark_at_utc"
                )
            if _utc(marked_at) < _utc(order["submitted_at_utc"]):
                raise ExecutionArtifactError(
                    f"{origin}: terminal mark for {order['order_id']!r} predates its submission"
                )

    summary = doc["summary"]
    metrics = _metric_rows(doc, origin)
    if outcome == "not_computed":
        if summary is not None:
            raise ExecutionArtifactError(f"{origin}: a not_computed document carries a summary")
        return doc
    if summary is None:
        raise ExecutionArtifactError(f"{origin}: outcome {outcome!r} requires a summary")

    intended_notional = sum(d["intended_decision_notional"] for d in derived_orders)
    filled_decision = sum(d["filled_decision_notional"] for d in derived_orders)
    filled_shortfall = sum(d["filled_shortfall_usd"] for d in derived_orders)
    components = {
        name: _opt_sum([d["components_usd"][name] for d in derived_orders])
        for name in COST_COMPONENTS
    }
    gross = _opt_sum([d["gross_shortfall_usd"] for d in derived_orders])
    net = _opt_sum([d["net_shortfall_usd"] for d in derived_orders])
    n_complete = sum(1 for d in derived_orders if d["net_shortfall_usd"] is not None)
    weighted = filled_shortfall / filled_decision * 1e4 if filled_decision > 0 else None
    exact = {
        "n_orders": len(orders),
        "n_filled": sum(1 for d in derived_orders if d["filled_quantity"] > 0),
        "n_complete": n_complete,
        "complete": n_complete == len(orders),
    }
    for name, value in exact.items():
        if summary[name] != value:
            raise ExecutionArtifactError(
                f"{origin}: summary.{name} is {summary[name]} but the orders give {value}"
            )
    approx: dict[str, float | None] = {
        "intended_decision_notional_usd": intended_notional,
        "filled_decision_notional_usd": filled_decision,
        "filled_notional_usd": sum(d["filled_notional"] for d in derived_orders),
        "filled_shortfall_usd": filled_shortfall,
        "filled_shortfall_bps_notional_weighted": weighted,
        "gross_shortfall_usd": gross,
        "net_shortfall_usd": net,
        "gross_shortfall_bps": None
        if gross is None or intended_notional <= 0
        else gross / intended_notional * 1e4,
        "net_shortfall_bps": None
        if net is None or intended_notional <= 0
        else net / intended_notional * 1e4,
    }
    for name, derived_value in approx.items():
        if not _same(summary[name], derived_value):
            raise ExecutionArtifactError(
                f"{origin}: summary.{name} {summary[name]} != {derived_value} derived from the "
                "orders (an unavailable input keeps the total null, never zero)"
            )
    for name in COST_COMPONENTS:
        if not _same(summary["components_usd"][name], components[name]):
            raise ExecutionArtifactError(
                f"{origin}: summary.components_usd.{name} {summary['components_usd'][name]} != "
                f"{components[name]} summed from the orders"
            )

    if outcome == "computed":
        named = [m for m in metrics if m["name"] == EXECUTION_METRIC_NAME]
        if len(named) != 1:
            raise ExecutionArtifactError(
                f"{origin}: a computed document carries {len(named)} "
                f"{EXECUTION_METRIC_NAME!r} metric(s), exactly one required"
            )
        value = named[0].get("value")
        if not _same(None if value is None else float(value), weighted):
            raise ExecutionArtifactError(
                f"{origin}: metric {EXECUTION_METRIC_NAME!r} value {value} != summary "
                f"filled_shortfall_bps_notional_weighted {weighted}"
            )
    return doc


@dataclass(frozen=True)
class ExecutionCost:
    """The decomposed cost over a window's v2 sessions, against intended decision notional.

    A component is ``None`` when ANY contributing input was unavailable;
    ``complete`` is True only when every order, in every session of the window,
    carried all four components. v1 sessions, missing sessions, producer
    failures and simulated fills each make it False and are named in
    ``incomplete_reasons``.
    """

    n_orders: int
    n_complete: int
    intended_decision_notional_usd: float
    components_usd: dict[str, float | None]
    gross_usd: float | None
    net_usd: float | None
    incomplete_reasons: tuple[str, ...]
    #: Complete orders only: net bps against the order's intended notional, its
    #: weight (that notional) and its trading day — the CI clusters on the day.
    order_net_bps: tuple[float, ...]
    order_weight: tuple[float, ...]
    order_day: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return self.n_orders > 0 and not self.incomplete_reasons

    def _bps(self, usd: float | None) -> float | None:
        if usd is None or self.intended_decision_notional_usd <= 0:
            return None
        return usd / self.intended_decision_notional_usd * 1e4

    @property
    def gross_bps(self) -> float | None:
        return self._bps(self.gross_usd)

    @property
    def net_bps(self) -> float | None:
        return self._bps(self.net_usd)

    @property
    def components_bps(self) -> dict[str, float | None]:
        return {name: self._bps(value) for name, value in self.components_usd.items()}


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
    placeholder_band: bool = field(default=False)
    #: Sessions whose `computed` document says `fill_source: simulated_close`.
    #: Named, and never pooled into the orders above (`alpha-engine-config-I12685`).
    simulated: tuple[str, ...] = field(default=())
    #: Sessions by contract version actually read (`no_orders` and `not_computed` included).
    v1_sessions: tuple[str, ...] = field(default=())
    v2_sessions: tuple[str, ...] = field(default=())
    #: The decomposed cost over the v2 sessions; None when the window holds no v2 document.
    cost: ExecutionCost | None = field(default=None)

    @property
    def filed_any(self) -> bool:
        return bool(self.sources)

    @property
    def n_filled(self) -> int:
        return len(self.order_bps)

    @property
    def weighted_bps(self) -> float | None:
        if self.decision_notional_usd <= 0:
            return None
        return self.shortfall_usd / self.decision_notional_usd * 1e4


def reduce_execution_window(store: Store, sessions: Sequence[str]) -> ExecutionWindow:
    """Read every session's `execution_shortfall.v1` and pool the orders.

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
    band: dict[str, Any] | None = None
    v1_days: list[str] = []
    v2_days: list[str] = []
    reasons: list[str] = []
    cost_orders = 0
    cost_complete = 0
    cost_intended = 0.0
    cost_parts: dict[str, list[float | None]] = {name: [] for name in COST_COMPONENTS}
    cost_gross: list[float | None] = []
    cost_net: list[float | None] = []
    cost_bps: list[float] = []
    cost_weight: list[float] = []
    cost_day: list[str] = []
    for day in sessions:
        key = execution_shortfall_key(day)
        if not store.exists(key):
            missing.append(day)
            continue
        doc = validate_execution_shortfall(_load(store, key), origin=key)
        if doc["trading_day"] != day:
            raise ExecutionArtifactError(
                f"{key} declares trading_day {doc['trading_day']}; an artifact misfiled under "
                "another session's key would grade that session with this one's fills"
            )
        sources.append(key)
        is_v2 = doc["schema_version"] == EXECUTION_SHORTFALL_V2_SCHEMA_VERSION
        (v2_days if is_v2 else v1_days).append(day)
        if band is None:
            band = dict(doc["band"])
        elif dict(doc["band"]) != band:
            raise ExecutionArtifactError(
                f"{key} declares band {doc['band']} but an earlier session in the window "
                f"declared {band}; one row cannot be graded against two red lines"
            )
        if doc["outcome"] == "no_orders":
            no_orders.append(day)
            continue
        if doc["outcome"] == "not_computed":
            not_computed.append((day, str(doc["outcome_reason"])))
            reasons.append(f"{day}: shortfall was not computed")
            continue
        if doc.get("fill_source", FILL_SOURCE_BROKER) == FILL_SOURCE_SIMULATED_CLOSE:
            simulated.append(day)
            reasons.append(f"{day}: fills were simulated, not measured")
            continue
        if is_v2:
            for order in doc["orders"]:
                derived = _derive_order_v2(order)
                intended_o = derived["intended_decision_notional"]
                cost_orders += 1
                cost_intended += intended_o
                for name in COST_COMPONENTS:
                    cost_parts[name].append(order["components_usd"][name])
                    if order["components_usd"][name] is None:
                        reasons.append(f"{day}/{order['order_id']}: {name} unavailable")
                cost_gross.append(order["gross_shortfall_usd"])
                cost_net.append(order["net_shortfall_usd"])
                net_o = order["net_shortfall_usd"]
                if net_o is not None:
                    cost_complete += 1
                    cost_bps.append(float(net_o) / intended_o * 1e4)
                    cost_weight.append(intended_o)
                    cost_day.append(day)
                if derived["filled_quantity"] > 0:
                    bps.append(
                        derived["filled_shortfall_usd"] / derived["filled_decision_notional"] * 1e4
                    )
                    notional.append(derived["filled_decision_notional"])
                    order_day.append(day)
            summary = doc["summary"]
            total_notional += float(summary["filled_notional_usd"])
            total_decision_notional += float(summary["filled_decision_notional_usd"])
            total_shortfall += float(summary["filled_shortfall_usd"])
            continue
        for order in doc["orders"]:
            if order["filled_quantity"] > 0:
                bps.append(float(order["shortfall_bps"]))
                notional.append(float(order["decision_notional_usd"]))
                order_day.append(day)
        total_notional += float(doc["summary"]["notional_usd"])
        total_decision_notional += float(doc["summary"]["decision_notional_usd"])
        total_shortfall += float(doc["summary"]["shortfall_usd"])
    cost: ExecutionCost | None = None
    if v2_days:
        if v1_days:
            reasons.append(
                f"{v1_days}: execution_shortfall.v1 documents carry no arrival, fee or "
                "terminal-mark inputs, so no cost component exists for them"
            )
        if missing:
            reasons.append(f"{missing}: no artifact filed")
        cost = ExecutionCost(
            n_orders=cost_orders,
            n_complete=cost_complete,
            intended_decision_notional_usd=cost_intended,
            components_usd={name: _opt_sum(cost_parts[name]) for name in COST_COMPONENTS},
            gross_usd=_opt_sum(cost_gross),
            net_usd=_opt_sum(cost_net),
            incomplete_reasons=tuple(reasons),
            order_net_bps=tuple(cost_bps),
            order_weight=tuple(cost_weight),
            order_day=tuple(cost_day),
        )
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
        band=band,
        placeholder_band=bool(band and band["placeholder"]),
        simulated=tuple(simulated),
        v1_sessions=tuple(v1_days),
        v2_sessions=tuple(v2_days),
        cost=cost,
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
