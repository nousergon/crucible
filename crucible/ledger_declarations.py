"""The trader's ledger declarations: dividends settled by ruling, read from the store.

Three documents in the private strategy tree, each a ruling about broker cash
that the reconcile cannot derive on its own. They hold tickers, exact amounts
and rulings, so they are authored privately and published under
`strategy/current/ledger/` (:func:`crucible.keys.strategy_ledger_key`), never
shipped in a public package. This module is their one reader: the trader's
reconcile calls it, and so does :mod:`crucible.strategy_check` before the tree
is published, so a file the reconcile would refuse never reaches the store.

- ``dividend_entitlements``: shares held at a record session that predates
  the trader's first stored statement, DERIVED and marked ``estimated``. The
  broker's credit cross-checks it.
- ``dividend_waivers``: an owed dividend the broker will never credit, named
  by ticker, pay date and EXACT amount.
- ``early_dividend_credits``: a dividend the broker credited BEFORE its pay
  date, so the pay date must not expect the cash a second time.

Every reader raises :class:`LedgerDeclarationError` on a malformed document
and on an absent one. Absent is unknown, never "none": a lost entitlements
file would drop a dividend the broker still owes from the owed list, and the
reconcile would then report clean cash while that dividend went unpaid. A
tree with nothing to declare publishes the document with an empty list.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from typing import cast

from crucible.keys import strategy_ledger_key
from crucible.store import Store

__all__ = [
    "DIVIDEND_ENTITLEMENTS",
    "DIVIDEND_WAIVERS",
    "EARLY_DIVIDEND_CREDITS",
    "DeclaredEarlyCredit",
    "DeclaredEntitlement",
    "DeclaredWaiver",
    "LedgerDeclarationError",
    "parse_early_credits",
    "parse_entitlements",
    "parse_waivers",
    "read_early_credits",
    "read_entitlements",
    "read_waivers",
]

DIVIDEND_ENTITLEMENTS = "dividend_entitlements"
DIVIDEND_WAIVERS = "dividend_waivers"
EARLY_DIVIDEND_CREDITS = "early_dividend_credits"


class LedgerDeclarationError(ValueError):
    """A ledger declaration cannot be read. Raised, never skipped."""


@dataclasses.dataclass(frozen=True)
class DeclaredEntitlement:
    """Shares held at a record session no stored statement covers, derived."""

    ticker: str
    pay_date: str
    record_session: str
    entitled_shares: int
    amount_per_share: float
    source: str
    ruling: str

    @property
    def dividend(self) -> tuple[str, str]:
        """The dividend it names: ``(ticker, pay_date)``."""
        return (self.ticker, self.pay_date)


@dataclasses.dataclass(frozen=True)
class DeclaredWaiver:
    """An owed dividend the broker will never credit, waived by ruling."""

    ticker: str
    pay_date: str
    amount_usd: float
    ruling: str
    ruled_on: str
    evidence: tuple[str, ...]

    @property
    def dividend(self) -> tuple[str, str]:
        """The dividend it names: ``(ticker, pay_date)``."""
        return (self.ticker, self.pay_date)


@dataclasses.dataclass(frozen=True)
class DeclaredEarlyCredit:
    """A dividend the broker credited before its pay date, declared by ruling."""

    ticker: str
    pay_date: str
    amount_usd: float
    credited_on: str
    ruling: str
    evidence: tuple[str, ...]

    @property
    def dividend(self) -> tuple[str, str]:
        """The dividend it names: ``(ticker, pay_date)``."""
        return (self.ticker, self.pay_date)


def _entries(raw: bytes, source: str, list_key: str) -> list[tuple[str, dict[str, object]]]:
    """Each ``(where, entry)`` of a schema_version 1 object's ``list_key`` list."""
    try:
        document = cast("object", json.loads(raw))
    except ValueError as exc:
        raise LedgerDeclarationError(f"{source}: not JSON ({exc})") from exc
    if not isinstance(document, dict):
        raise LedgerDeclarationError(f"{source}: not a JSON object")
    top = cast("dict[str, object]", document)
    if top.get("schema_version") != 1:
        raise LedgerDeclarationError(f"{source}: not a schema_version 1 document")
    entries = top.get(list_key)
    if not isinstance(entries, list):
        raise LedgerDeclarationError(f"{source}: `{list_key}` is not a list")
    checked: list[tuple[str, dict[str, object]]] = []
    for index, item in enumerate(cast("list[object]", entries)):
        where = f"{source} {list_key}[{index}]"
        if not isinstance(item, dict):
            raise LedgerDeclarationError(f"{where}: not an object")
        checked.append((where, cast("dict[str, object]", item)))
    return checked


def _text(where: str, entry: dict[str, object], field: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LedgerDeclarationError(f"{where}: `{field}` must be a non-empty string")
    return value


def _date(where: str, entry: dict[str, object], field: str) -> dt.date:
    text = _text(where, entry, field)
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise LedgerDeclarationError(f"{where}: `{field}` is not a date: {text!r}") from exc


def _cents(where: str, entry: dict[str, object]) -> float:
    amount = entry.get("amount_usd")
    if isinstance(amount, bool) or not isinstance(amount, int | float) or amount <= 0:
        raise LedgerDeclarationError(f"{where}: `amount_usd` must be positive")
    if abs(amount * 100 - round(amount * 100)) > 1e-6:
        raise LedgerDeclarationError(f"{where}: `amount_usd` must be whole cents")
    return float(amount)


def _evidence(where: str, entry: dict[str, object]) -> tuple[str, ...]:
    evidence = entry.get("evidence")
    if (
        not isinstance(evidence, list)
        or not evidence
        or not all(isinstance(e, str) and e.strip() for e in cast("list[object]", evidence))
    ):
        raise LedgerDeclarationError(
            f"{where}: `evidence` must be a non-empty list of non-empty strings"
        )
    return tuple(cast("list[str]", evidence))


def _unique[T: (DeclaredEntitlement, DeclaredWaiver, DeclaredEarlyCredit)](
    items: list[tuple[str, T]], kind: str
) -> tuple[T, ...]:
    seen: set[tuple[str, str]] = set()
    for where, item in items:
        if item.dividend in seen:
            raise LedgerDeclarationError(f"{where}: a second {kind} for {item.dividend}")
        seen.add(item.dividend)
    return tuple(item for _, item in items)


def parse_entitlements(raw: bytes, *, source: str) -> tuple[DeclaredEntitlement, ...]:
    """The declared entitlements in ``raw``; a malformed document is raised."""
    items: list[tuple[str, DeclaredEntitlement]] = []
    for where, entry in _entries(raw, source, "entitlements"):
        for field in ("ticker", "source", "ruling"):
            _text(where, entry, field)
        shares, per_share = entry.get("entitled_shares"), entry.get("amount_per_share")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares < 0:
            raise LedgerDeclarationError(f"{where}: `entitled_shares` must be a whole count")
        if isinstance(per_share, bool) or not isinstance(per_share, int | float) or per_share <= 0:
            raise LedgerDeclarationError(f"{where}: `amount_per_share` must be positive")
        if entry.get("estimated") is not True:
            raise LedgerDeclarationError(
                f"{where}: a declared entitlement is derived, so `estimated` must be true"
            )
        item = DeclaredEntitlement(
            ticker=str(entry["ticker"]),
            pay_date=_date(where, entry, "pay_date").isoformat(),
            record_session=_date(where, entry, "record_session").isoformat(),
            entitled_shares=shares,
            amount_per_share=float(per_share),
            source=str(entry["source"]),
            ruling=str(entry["ruling"]),
        )
        items.append((where, item))
    return _unique(items, "entitlement")


def parse_waivers(raw: bytes, *, source: str) -> tuple[DeclaredWaiver, ...]:
    """The declared dividend waivers in ``raw``; a malformed document is raised."""
    items: list[tuple[str, DeclaredWaiver]] = []
    for where, entry in _entries(raw, source, "waivers"):
        item = DeclaredWaiver(
            ticker=_text(where, entry, "ticker"),
            pay_date=_date(where, entry, "pay_date").isoformat(),
            amount_usd=_cents(where, entry),
            ruling=_text(where, entry, "ruling"),
            ruled_on=_date(where, entry, "ruled_on").isoformat(),
            evidence=_evidence(where, entry),
        )
        items.append((where, item))
    return _unique(items, "waiver")


def parse_early_credits(raw: bytes, *, source: str) -> tuple[DeclaredEarlyCredit, ...]:
    """The declared early credits in ``raw``; a malformed document is raised."""
    items: list[tuple[str, DeclaredEarlyCredit]] = []
    for where, entry in _entries(raw, source, "early_credits"):
        pay_date = _date(where, entry, "pay_date")
        credited_on = _date(where, entry, "credited_on")
        if credited_on >= pay_date:
            raise LedgerDeclarationError(
                f"{where}: credited on {credited_on} is not before the pay date {pay_date}"
            )
        item = DeclaredEarlyCredit(
            ticker=_text(where, entry, "ticker"),
            pay_date=pay_date.isoformat(),
            amount_usd=_cents(where, entry),
            credited_on=credited_on.isoformat(),
            ruling=_text(where, entry, "ruling"),
            evidence=_evidence(where, entry),
        )
        items.append((where, item))
    return _unique(items, "early credit")


def _required(store: Store, key: str) -> bytes:
    if not store.exists(key):
        raise LedgerDeclarationError(
            f"{key}: absent. A declaration with nothing to declare is published "
            "with an empty list; a missing one is unknown, never none"
        )
    return store.get_bytes(key)


def read_entitlements(store: Store) -> tuple[DeclaredEntitlement, ...]:
    key = strategy_ledger_key(DIVIDEND_ENTITLEMENTS)
    return parse_entitlements(_required(store, key), source=key)


def read_waivers(store: Store) -> tuple[DeclaredWaiver, ...]:
    key = strategy_ledger_key(DIVIDEND_WAIVERS)
    return parse_waivers(_required(store, key), source=key)


def read_early_credits(store: Store) -> tuple[DeclaredEarlyCredit, ...]:
    key = strategy_ledger_key(EARLY_DIVIDEND_CREDITS)
    return parse_early_credits(_required(store, key), source=key)
