"""The trader's ledger declarations: every malformed document is refused, by name."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from crucible import ledger_declarations as ld
from crucible import strategy_check
from crucible.keys import strategy_ledger_key
from crucible.store import LocalStore

ENTITLEMENT: dict[str, object] = {
    "ticker": "AAA",
    "pay_date": "2026-10-30",
    "record_session": "2026-09-17",
    "entitled_shares": 10,
    "amount_per_share": 1.25,
    "estimated": True,
    "source": "statement 2026-10-09",
    "ruling": "a ruling",
}
WAIVER: dict[str, object] = {
    "ticker": "BBB",
    "pay_date": "2026-10-29",
    "amount_usd": 11.85,
    "ruling": "a ruling",
    "ruled_on": "2026-11-09",
    "evidence": ["cash agreed without it"],
}
EARLY: dict[str, object] = {
    "ticker": "CCC",
    "pay_date": "2027-01-06",
    "amount_usd": 12.34,
    "credited_on": "2026-12-04",
    "ruling": "a ruling",
    "evidence": ["credited early"],
}


def _doc(list_key: str, *entries: Mapping[str, object]) -> bytes:
    return json.dumps({"schema_version": 1, list_key: list(entries)}).encode()


def test_well_formed_documents_parse() -> None:
    (entitlement,) = ld.parse_entitlements(_doc("entitlements", ENTITLEMENT), source="e")
    assert entitlement.dividend == ("AAA", "2026-10-30")
    assert (entitlement.entitled_shares, entitlement.amount_per_share) == (10, 1.25)
    (waiver,) = ld.parse_waivers(_doc("waivers", WAIVER), source="w")
    assert (waiver.dividend, waiver.amount_usd, waiver.evidence) == (
        ("BBB", "2026-10-29"),
        11.85,
        ("cash agreed without it",),
    )
    (early,) = ld.parse_early_credits(_doc("early_credits", EARLY), source="c")
    assert (early.dividend, early.credited_on) == (("CCC", "2027-01-06"), "2026-12-04")
    assert ld.parse_waivers(_doc("waivers"), source="w") == ()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"{", "not JSON"),
        (b"[]", "not a JSON object"),
        (b'{"schema_version": 2, "waivers": []}', "schema_version 1"),
        (b'{"schema_version": 1, "waivers": {}}', "is not a list"),
        (b'{"schema_version": 1, "waivers": [1]}', "not an object"),
    ],
)
def test_a_malformed_document_is_refused(raw: bytes, message: str) -> None:
    with pytest.raises(ld.LedgerDeclarationError, match=message):
        ld.parse_waivers(raw, source="w")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ticker": " "}, "`ticker` must be a non-empty string"),
        ({"pay_date": "soon"}, "`pay_date` is not a date"),
        ({"amount_usd": 0}, "`amount_usd` must be positive"),
        ({"amount_usd": True}, "`amount_usd` must be positive"),
        ({"amount_usd": 1.234}, "whole cents"),
        ({"evidence": []}, "`evidence` must be"),
        ({"evidence": [""]}, "`evidence` must be"),
    ],
)
def test_a_bad_waiver_field_is_refused(change: dict[str, object], message: str) -> None:
    with pytest.raises(ld.LedgerDeclarationError, match=message):
        ld.parse_waivers(_doc("waivers", {**WAIVER, **change}), source="w")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"entitled_shares": -1}, "whole count"),
        ({"entitled_shares": True}, "whole count"),
        ({"amount_per_share": 0}, "must be positive"),
        ({"estimated": False}, "`estimated` must be true"),
        ({"record_session": "x"}, "`record_session` is not a date"),
        ({"source": ""}, "`source` must be a non-empty string"),
    ],
)
def test_a_bad_entitlement_field_is_refused(change: dict[str, object], message: str) -> None:
    with pytest.raises(ld.LedgerDeclarationError, match=message):
        ld.parse_entitlements(_doc("entitlements", {**ENTITLEMENT, **change}), source="e")


def test_an_early_credit_must_precede_its_pay_date() -> None:
    late = {**EARLY, "credited_on": EARLY["pay_date"]}
    with pytest.raises(ld.LedgerDeclarationError, match="is not before the pay date"):
        ld.parse_early_credits(_doc("early_credits", late), source="c")


@pytest.mark.parametrize(
    ("parse", "list_key", "entry", "kind"),
    [
        (ld.parse_entitlements, "entitlements", ENTITLEMENT, "entitlement"),
        (ld.parse_waivers, "waivers", WAIVER, "waiver"),
        (ld.parse_early_credits, "early_credits", EARLY, "early credit"),
    ],
)
def test_a_second_declaration_for_one_dividend_is_refused(
    parse: Callable[..., object], list_key: str, entry: dict[str, object], kind: str
) -> None:
    with pytest.raises(ld.LedgerDeclarationError, match=f"a second {kind}"):
        parse(_doc(list_key, entry, entry), source="x")


def test_the_readers_take_the_store_keys(tmp_path: Path) -> None:
    store = LocalStore(root=tmp_path)
    for read in (ld.read_entitlements, ld.read_waivers, ld.read_early_credits):
        with pytest.raises(ld.LedgerDeclarationError, match="absent"):
            read(store)
    for name, list_key, entry in (
        (ld.DIVIDEND_ENTITLEMENTS, "entitlements", ENTITLEMENT),
        (ld.DIVIDEND_WAIVERS, "waivers", WAIVER),
        (ld.EARLY_DIVIDEND_CREDITS, "early_credits", EARLY),
    ):
        path = tmp_path / strategy_ledger_key(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_doc(list_key, entry))
    assert [e.ticker for e in ld.read_entitlements(store)] == ["AAA"]
    assert [w.ticker for w in ld.read_waivers(store)] == ["BBB"]
    assert [c.ticker for c in ld.read_early_credits(store)] == ["CCC"]


def test_the_strategy_check_reads_each_declaration(strategy_dir: Path) -> None:
    ledger = strategy_dir / "ledger"
    ledger.mkdir()
    (ledger / "dividend_entitlements.json").write_bytes(_doc("entitlements", ENTITLEMENT))
    (ledger / "dividend_waivers.json").write_bytes(_doc("waivers", WAIVER))
    (ledger / "early_dividend_credits.json").write_bytes(
        _doc("early_credits", {**EARLY, "credited_on": EARLY["pay_date"]})
    )
    faults = [f for f in strategy_check.strategy_faults(strategy_dir) if f.startswith("ledger/")]
    assert faults == [
        "ledger/early_dividend_credits.json: LedgerDeclarationError: "
        "strategy/current/ledger/early_dividend_credits.json early_credits[0]: "
        "credited on 2027-01-06 is not before the pay date 2027-01-06"
    ]
