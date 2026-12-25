"""Every writer of `champion_key(slot)` writes a document `ChampionPointer.from_dict` accepts.

A scan of the package fails on any writer but the known one, whose real output is read back.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from crucible.champion import ChampionPointer, read_champion_etag, write_champion
from crucible.keys import champion_key
from crucible.store import LocalStore

REPO_ROOT = Path(__file__).resolve().parent.parent
CRUCIBLE_SRC = REPO_ROOT / "crucible"

#: `champion.py` holds `write_champion`. Any other file the scan finds is an unreviewed writer of
#: `champions/{slot}/current.json`.
KNOWN_WRITER_MODULES = frozenset({"champion.py"})

_WRITE_ATTRS = ("put_bytes", "compare_and_swap", "record_output_cas", "record_output")


def _champion_key_writers(source: str) -> set[str]:
    """Raw-write calls in ``source`` whose first argument is `champion_key(...)`, directly or
    through a local name in the same function.

    Traced per function, because several modules read a pointer in one function and write an
    unrelated key in another.
    """
    tree = ast.parse(source)
    hits: set[str] = set()

    def scan_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        champion_vars: set[str] = set()
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Assign)
                and len(child.targets) == 1
                and isinstance(child.targets[0], ast.Name)
                and isinstance(child.value, ast.Call)
                and isinstance(child.value.func, ast.Name)
                and child.value.func.id == "champion_key"
            ):
                champion_vars.add(child.targets[0].id)
        for child in ast.walk(node):
            if not (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr in _WRITE_ATTRS
                and child.args
            ):
                continue
            arg0 = child.args[0]
            is_champion_arg = (isinstance(arg0, ast.Name) and arg0.id in champion_vars) or (
                isinstance(arg0, ast.Call)
                and isinstance(arg0.func, ast.Name)
                and arg0.func.id == "champion_key"
            )
            if is_champion_arg:
                hits.add(child.func.attr)

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            scan_function(node)
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            scan_function(node)
            self.generic_visit(node)

    Visitor().visit(tree)
    return hits


class TestWriterInventoryIsExhaustive:
    def test_the_known_writer_set_matches_the_tree(self) -> None:
        found = {
            p.name
            for p in sorted(CRUCIBLE_SRC.rglob("*.py"))
            if _champion_key_writers(p.read_text())
        }
        assert found == set(KNOWN_WRITER_MODULES), (
            f"champion_key(...) is written from {sorted(found)}, not "
            f"{sorted(KNOWN_WRITER_MODULES)}. A new writer must go through "
            "`crucible.champion.write_champion` (safe by construction) or be added "
            "here with its own dynamic round-trip check below — never left as a bare "
            "put_bytes/compare_and_swap/record_output(_cas) on a champion_key()."
        )


def _from_dict_accepts(store: LocalStore, slot: str) -> ChampionPointer:
    payload: dict[str, Any] = json.loads(store.get_bytes(champion_key(slot)))
    assert payload.get("schema_version") == "champion_pointer.v1", payload.get("schema_version")
    assert "champion" not in payload, "the refused v1 shape must not reappear"
    assert "arm_id" in payload
    return ChampionPointer.from_dict(payload)


class TestKnownWritersRoundTrip:
    def test_write_champion_produces_a_document_from_dict_accepts(self, tmp_path) -> None:
        store = LocalStore(tmp_path / "store")
        pointer = ChampionPointer(
            slot="u",
            arm_id="u:momentum_sleeve:1",
            as_of="2026-08-28",
            decided_at="2026-08-28T21:00:00Z",
            run_id="01JG0000000000000000000000",
            code_sha="a" * 40,
            promotion_source="bootstrap",
            manifest_key="runs/experiment.grade/2026-08-28/run.json",
            evidence={"status": "bootstrap"},
        )
        write_champion(store, pointer, expected=read_champion_etag(store, "u"))
        round_tripped = _from_dict_accepts(store, "u")
        assert round_tripped.arm_id == "u:momentum_sleeve:1"
