"""No slot input or model function is declared and then left unwired.

* Every public callable in the inputs module is reachable from production code outside it.
* Every kind the grammar admits has a resolver that the panel builder uses.

`crucible/slots/model.py` gets the first check too, with its known exceptions pinned.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from crucible.slots import inputs as inputs_module
from crucible.slots.inputs import (
    INPUT_KINDS,
    INPUT_RESOLVERS,
    InputRef,
    UnproducibleInputError,
    resolve_declared_inputs,
    write_arm_predictions,
)
from crucible.slots.model import FeaturePanel, load_model_recipes
from crucible.store import LocalStore

PACKAGE = Path(inputs_module.__file__).resolve().parent.parent


def _referenced_names(tree: ast.AST) -> set[str]:
    """Every bare name and attribute used anywhere under ``tree``.

    Parsed, not grepped, because a name in a docstring or a comment is not wiring.
    """
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
    return used


def _module_paths(root: Path, module: Path) -> tuple[str, str, str]:
    """`crucible/slots/model.py` -> (`crucible.slots.model`, `crucible.slots`, `model`).

    A file can import the module by any of the three.
    """
    parts = (root.name, *module.resolve().relative_to(root.resolve()).with_suffix("").parts)
    return ".".join(parts), ".".join(parts[:-1]), parts[-1]


def _names_bound_from(tree: ast.AST, paths: tuple[str, str, str]) -> set[str]:
    """The names a file binds from the module, and the aliases it binds the module under.

    A name defined in the file or imported from elsewhere is not counted.
    """
    dotted, parent, stem = paths
    bound: set[str] = set()
    aliased = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {dotted, stem}:
            bound |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module == parent:
            aliased = aliased or any(alias.name == stem for alias in node.names)
        elif isinstance(node, ast.Import):
            aliased = aliased or any(alias.name == dotted for alias in node.names)
    if aliased:
        # An alias reaches every public name. The caller intersects this with the module's exports.
        bound |= {"*"}
    return bound


def _entry_points(root: Path, *, module: Path) -> set[str]:
    """Names of ``module`` that production code outside it actually references.

    Resolved from each file's imports, because two modules can define the same name: the S and M
    slots each have a `grade_arm`.
    """
    paths = _module_paths(root, module)
    used: set[str] = set()
    for path in sorted(root.rglob("*.py")):
        if path.resolve() == module.resolve():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bound = _names_bound_from(tree, paths)
        if not bound:
            continue
        referenced = _referenced_names(tree)
        used |= referenced if "*" in bound else (referenced & bound)
    return used


def _definition_graph(module: Path) -> dict[str, set[str]]:
    """`{top-level definition: the names its body references}`.

    Classes and assignments are nodes too: :data:`INPUT_RESOLVERS` reaches a resolver by holding
    it.
    """
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    graph: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            graph.setdefault(node.name, set()).update(_referenced_names(node) - {node.name})
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    graph.setdefault(target.id, set()).update(_referenced_names(node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                graph.setdefault(node.target.id, set()).update(_referenced_names(node.value))
    return graph


def _reachable(graph: dict[str, set[str]], seeds: set[str]) -> set[str]:
    """Transitive closure of ``seeds`` over ``graph``."""
    seen: set[str] = set()
    stack = [s for s in seeds if s in graph]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(n for n in graph.get(name, ()) if n not in seen)
    return seen


def _exported_callables(module_obj: object) -> list[str]:
    return sorted(
        name
        for name in module_obj.__all__  # type: ignore[attr-defined]
        if inspect.isfunction(getattr(module_obj, name))
    )


def _orphan_callables(module_obj: object) -> list[str]:
    """Every callable that ``module_obj`` exports and no production code reaches.

    A re-export is an import alias and an `__all__` string, so it does not count as wiring.
    """
    module = Path(module_obj.__file__)  # type: ignore[attr-defined]
    graph = _definition_graph(module)
    seeds = _entry_points(PACKAGE, module=module)
    reachable = _reachable(graph, seeds)
    exported = _exported_callables(module_obj)
    assert exported, f"{module_obj!r} exports no callables; the check would be vacuous"
    return sorted(n for n in exported if n not in reachable)


class TestNothingIsDeclaredAndLeftUnwired:
    def test_every_exported_callable_is_reachable_from_production_code(self) -> None:
        """Checks reachability, not a list of call sites, so a function wired through a table or a
        decorator counts too.
        """
        module = Path(inputs_module.__file__)
        graph = _definition_graph(module)
        seeds = _entry_points(PACKAGE, module=module)
        assert seeds & set(graph), "no production code references this module at all"
        orphans = _orphan_callables(inputs_module)
        assert orphans == [], (
            f"{orphans} are exported by `crucible.slots.inputs` and are not reachable "
            "from anything `crucible/` references. A producer with no production caller "
            "is the shape of the stacked-arm defect: an arm registers against "
            "machinery that never runs, and the failure surfaces at training as somebody "
            "else's KeyError."
        )

    def test_the_reachability_check_fails_on_an_orphan(self) -> None:
        """The detector, made to fire. A guard nobody has failed is unproven."""
        graph = {"wired": {"helper"}, "helper": set(), "orphan": set()}
        reachable = _reachable(graph, {"wired"})
        assert "helper" in reachable
        assert "orphan" not in reachable

    def test_the_producer_half_is_reached_from_the_module_that_fits_arms(self) -> None:
        """Named explicitly, because it is the half a stacked arm depends on."""
        source = Path(inputs_module.__file__).parent / "model.py"
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(source))
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "write_arm_predictions" in called
        assert "resolve_declared_inputs" in called


class TestEveryDeclarableKindResolves:
    def test_the_resolver_table_is_total_over_the_grammar(self) -> None:
        assert set(INPUT_RESOLVERS) == set(INPUT_KINDS), (
            "a kind that can be declared and cannot be resolved registers an arm that "
            "dies when its design matrix is built"
        )

    def test_an_unwired_kind_is_refused_at_registration_naming_the_missing_producer(
        self, tmp_path, monkeypatch
    ) -> None:
        """The guard firing. A detector nobody has made fail is unproven."""
        monkeypatch.setattr(inputs_module, "INPUT_KINDS", (*INPUT_KINDS, "signals"))
        arms = tmp_path / "m"
        arms.mkdir()
        (arms / "meta.yaml").write_text(
            "\n".join(
                [
                    "slot: m",
                    "name: meta",
                    "spec:",
                    "  features: [mom_21d_ratio]",
                    "  inputs:",
                    "    - signals[thinktank_ratio]",
                    "  estimator: {kind: ridge, alpha: 1.0}",
                    "  label_horizon_trading_days: 21",
                    "  refit_cadence_trading_days: 5",
                    "  training_window: {kind: expanding, min_trading_days: 504}",
                    "  cpcv: {n_groups: 6, k_test: 2, embargo_trading_days: 2}",
                    "registered_at: '2026-06-01'",
                ]
            ),
            encoding="utf-8",
        )
        with pytest.raises(UnproducibleInputError, match="no producer wired for kind"):
            load_model_recipes(arms, feature_columns=("mom_21d_ratio",))

    def test_every_resolver_materialises_its_kind_through_the_one_seam(self, tmp_path) -> None:
        """Reads `INPUT_RESOLVERS`, so a new kind is tested without an edit here. A resolver that
        drops its columns fails.
        """
        store = LocalStore(tmp_path)
        base_id = "m:base:abc123"
        dates = ("2026-08-26", "2026-08-27")
        names = ("AAA", "BBB")
        for day in dates:
            write_arm_predictions(
                _Ctx(store),
                arm_id=base_id,
                trading_day=day,
                feature_version="v1",
                predicted_alpha=dict.fromkeys(names, 0.1),
            )
        panel = FeaturePanel(
            dates=dates,
            names=names,
            features={"mom_21d_ratio": np.zeros((len(dates), len(names)))},
            forward_returns=np.zeros((len(dates), len(names))),
            feature_version="v1",
        )
        refs = {
            "features": InputRef(kind="features", ref="mom_21d_ratio"),
            "predictions": InputRef(kind="predictions", ref="base"),
        }
        assert set(refs) == set(INPUT_RESOLVERS), (
            "this test enumerates one reference per declarable kind; a kind with no "
            "reference here is a kind whose resolver is never exercised"
        )
        resolved = resolve_declared_inputs(
            panel,
            store=store,
            recipe=_StubRecipe(tuple(refs.values())),
            base_arm_ids={"base": base_id},
        )
        for ref in refs.values():
            assert ref.column in resolved.features, ref.text
        assert set(resolved.resolved_inputs) == {r.text for r in refs.values()}


#: The M-slot callables that a static scan of `crucible/` cannot reach. Most run through
#: `dispatchable_slots()`. `evaluate_input_completeness` has no caller, because nothing produces the
#: `observed` mapping it grades.

#: Compared for equality: a new orphan fails, and so does one that has been wired but not removed.
#:
#: `dispatchable_slots()` reads `produce` and `grade` off the slot module at runtime, so a static
#: scan cannot see them or what only they reach. `tests/test_weekly.py::TestDerivation` checks that
#: dispatch on all four slots.
STILL_ORPHANED_M_CALLABLES: list[str] = [
    # Producers of the veto's inputs, reached only from `grade`.
    "calibrate_up_probability",
    "cpcv_oos_ic",
    "design_panel",
    "evaluate_behavioural_veto",
    "evaluate_input_completeness",
    # The `servable_as_of` serving precondition, reached only from `grade`.
    "evaluate_servable_as_of",
    # The `signed_target` serving precondition, reached only from `grade`.
    "evaluate_signed_target",
    # The std calibration check, reached from `grade_arm`, and the served std, reached from
    # `produce_arm_predictions`.
    "evaluate_uncertainty_calibration",
    # The factor-residual target's helpers, reached only from `design_panel`.
    "factor_residual_panel",
    "grade",
    "grade_arm",
    "neutralize_cross_section",
    "point_in_time_factor_betas",
    "predict_cross_section",
    "predict_uncertainty",
    "produce",
    "produce_arm_predictions",
    # The entry point of `experiment.backfill`, read off the module by `history_producer`. Tested in
    # `tests/test_backfill_serving_boundary.py`.
    "produce_history",
    "realized_hit_rate",
    # Returns the served cross-section with its `FeatureCompleteness`. Reached from `produce`.
    "score_cross_section",
    # The entry point of `serve.daily`, read off the module by `daily_servers()`. Tested in
    # `tests/test_serve_daily.py`.
    "serve_daily",
    "serving_metrics",
    "settled_training_days",
    "train_arm",
]


class TestTheModelPathIsNotDeclaredAndLeftUnwired:
    """The same check for `crucible/slots/model.py`.

    :data:`STILL_ORPHANED_M_CALLABLES` pins what only dynamic dispatch reaches.
    """

    def test_the_m_loader_is_reached_from_production_code(self) -> None:
        """If no job loads the slot, the refusal metrics of its arms land on no manifest.

        The scan can see this loader because `track_a._recipes_for_registration` calls it
        directly.
        """
        from crucible.slots import model as model_module  # noqa: PLC0415 - local to this class

        orphans = _orphan_callables(model_module)
        assert "load_model_recipes" not in orphans, (
            "`load_model_recipes` is unreachable from production code again, so the M "
            "slot has no caller and a refused arm's `unservable` row reaches no "
            "manifest — the defect this module's tracker was filed for, restored."
        )

    def test_the_orphan_set_is_exactly_the_pin(self) -> None:
        """Wiring a function without updating the pin fails, and so does adding an unwired one."""
        from crucible.slots import model as model_module  # noqa: PLC0415 - local to this class

        assert _orphan_callables(model_module) == STILL_ORPHANED_M_CALLABLES, (
            "the set of M-path callables with no production caller is no longer the "
            "pinned one. Re-state `STILL_ORPHANED_M_CALLABLES` to the measured set, in "
            "the same change that moved it."
        )

    def test_the_reachability_check_distinguishes_a_wired_loader_from_an_unwired_one(
        self, tmp_path
    ) -> None:
        """Runs the real scan over a two-file package whose sibling either calls the loader or only
        re-exports it. The two answers must differ.
        """

        def orphans_for(name: str, job_body: str) -> list[str]:
            root = tmp_path / name
            root.mkdir()
            module = root / "slot.py"
            module.write_text(
                "__all__ = ['load_recipes']\n\n\ndef load_recipes():\n    return ()\n",
                encoding="utf-8",
            )
            (root / "job.py").write_text(job_body, encoding="utf-8")
            graph = _definition_graph(module)
            reachable = _reachable(graph, _entry_points(root, module=module))
            return sorted(n for n in ["load_recipes"] if n not in reachable)

        # Imported and listed in `__all__`, but never called.
        reexport_only = orphans_for(
            "unwired", "from slot import load_recipes\n\n__all__ = ['load_recipes']\n"
        )
        # Deliverable 1: a job that loads the slot and records the refusals.
        wired = orphans_for(
            "wired",
            "from slot import load_recipes\n\n\ndef run(ctx):\n"
            "    loaded = load_recipes()\n    return loaded\n",
        )

        assert reexport_only == ["load_recipes"], (
            "a re-export was counted as production wiring — the guard would pass "
            "vacuously on exactly the condition it exists to catch"
        )
        assert wired == []
        assert reexport_only != wired, (
            "the detector reports the same verdict for a loader with a caller and a "
            "loader with only a re-export, so passing it proves nothing"
        )


class _Ctx:
    def __init__(self, store):
        self.store = store
        self.inputs: list[dict] = []
        self.outputs: list[dict] = []

    def record_input(self, key, payload, schema_version="v1") -> None:
        self.inputs.append({"key": key})

    def record_output(self, key, payload, schema_version="v1") -> None:
        self.store.put_bytes(key, payload)
        self.outputs.append({"key": key})


class _StubRecipe:
    def __init__(self, refs):
        self.name = "stub"
        self.inputs = refs


class TestTheImportTimeWiringGuardIsShownFiring:
    """`_check_every_kind_is_wired` runs at import; it used to be a bare `if`
    under `pragma: no cover` that no test could reach."""

    def test_a_kind_with_no_resolver_is_refused_by_name(self) -> None:
        with pytest.raises(RuntimeError, match=r"input kind\(s\) \['ghost'\]"):
            inputs_module._check_every_kind_is_wired(("features", "ghost"), {"features": object()})

    def test_the_committed_table_passes_its_own_guard(self) -> None:
        inputs_module._check_every_kind_is_wired(
            inputs_module.INPUT_KINDS, inputs_module.INPUT_RESOLVERS
        )
