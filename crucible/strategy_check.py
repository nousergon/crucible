"""`python -m crucible.strategy_check DIR`: does this strategy tree load?

The strategy tree is private and is published from another repository, so this
is the check that repository runs before a merge. It lays the tree out as the
store holds it and reads it back with the functions the jobs call, so there
is no second copy of their rules. `slots/regime.yaml` has no job reading it
yet; its own loader checks it. Links to arms already in the live register
(`supersedes` in U and R) are not checked: that needs the store.

It is not a job: it writes nothing to a store and needs no credentials.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import cast

import yaml

from crucible.attribution import load_attribution_params_from_store
from crucible.calendar import resolve_trading_day
from crucible.carryover import parse_ledger
from crucible.config import STRATEGY_PREFIX
from crucible.holdout import read_sealed_holdout
from crucible.keys import strategy_slot_key, v1_carryover_key
from crucible.ledger_declarations import read_early_credits, read_entitlements, read_waivers
from crucible.portfolio import load_portfolio_params_from_store
from crucible.regime import RegimeParams
from crucible.registration import load_registrable_recipes
from crucible.slots import SLOTS
from crucible.store import LocalStore, Store

__all__ = ["main", "strategy_faults"]


def _regime(store: Store) -> object:
    key = strategy_slot_key("regime")
    payload = cast(object, yaml.safe_load(store.get_bytes(key)))
    if not isinstance(payload, Mapping) or set(cast(Mapping[object, object], payload)) != {
        "regime"
    }:
        raise ValueError(f"{key}: expected a mapping with one block, 'regime'")
    return RegimeParams.from_mapping(
        cast(Mapping[str, Mapping[str, object]], payload)["regime"], source=key
    )


#: Every document outside `arms/`, and the function that reads it.
_DOCUMENTS: dict[str, Callable[[Store], object]] = {
    "holdout.json": read_sealed_holdout,
    "ledger/dividend_entitlements.json": read_entitlements,
    "ledger/dividend_waivers.json": read_waivers,
    "ledger/early_dividend_credits.json": read_early_credits,
    "slots/attribution.yaml": lambda store: load_attribution_params_from_store(store=store),
    "slots/regime.yaml": _regime,
    "slots/s.yaml": lambda store: load_portfolio_params_from_store("s", store=store),
    "v1_carryover.yaml": lambda store: parse_ledger(
        store.get_bytes(v1_carryover_key()), source=v1_carryover_key()
    ),
}


def strategy_faults(directory: Path, *, refused: Collection[str] = ()) -> list[str]:
    """Every reason ``directory`` is not a tree the jobs can read, or ``[]``.

    ``refused`` names the arms (``m/some_arm``) known not to register. Any
    other refusal is a fault, and so is a named arm that registers after all:
    a new broken arm must not hide behind a known one.
    """
    faults: list[str] = []
    refusals: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as root:
        shutil.copytree(directory, Path(root) / STRATEGY_PREFIX)
        store = LocalStore(root=Path(root))
        today = resolve_trading_day().isoformat()
        for slot in SLOTS:
            try:
                load = load_registrable_recipes(slot, store=store, today=today)
            except Exception as exc:  # noqa: BLE001 - reported below; the exit code is the record
                faults.append(f"arms/{slot}: {type(exc).__name__}: {exc}")
            else:
                if not load.n_read:
                    faults.append(f"arms/{slot}: no recipes")
                refusals |= {f"{slot}/{item.arm}": item.reason for item in load.refusals}
                arms = {*load.names, *load.refused_names}
                files = {path.stem for path in directory.glob(f"arms/{slot}/*.yaml")}
                if arms != files:
                    faults.append(f"arms/{slot}: file and arm names differ: {sorted(arms ^ files)}")
                if strays := sorted(spec.name for spec in load.specs if spec.slot != slot):
                    faults.append(f"arms/{slot}: declared for another slot: {strays}")
        for name, read in _DOCUMENTS.items():
            try:
                read(store)
            except Exception as exc:  # noqa: BLE001 - reported below; the exit code is the record
                faults.append(f"{name}: {type(exc).__name__}: {exc}")
    faults += [f"arms/{arm}: {refusals[arm]}" for arm in sorted(set(refusals) - set(refused))]
    faults += [f"arms/{arm}: was not refused" for arm in sorted(set(refused) - set(refusals))]
    recipes = {path for slot in SLOTS for path in directory.glob(f"arms/{slot}/*.yaml")}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        name = path.relative_to(directory).as_posix()
        if path not in recipes and name not in _DOCUMENTS:
            faults.append(f"{name}: not a file this tree holds")
    return faults


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crucible.strategy_check", description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--refused",
        action="append",
        default=[],
        metavar="SLOT/ARM",
        help="an arm known not to register; repeat for more",
    )
    args = parser.parse_args(argv)
    directory = cast(Path, args.directory)
    if not directory.is_dir():
        parser.error(f"{directory} is not a directory")
    faults = strategy_faults(directory, refused=cast(list[str], args.refused))
    for fault in faults:
        print(fault, file=sys.stderr)
    print(f"{directory}: {'FAILED' if faults else 'ok'}")
    return 1 if faults else 0


if __name__ == "__main__":
    raise SystemExit(main())
