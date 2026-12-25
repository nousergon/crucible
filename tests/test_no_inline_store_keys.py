"""No store or manifest call site builds its own key; only `crucible.keys` may.

The key argument of a `Store` or `RunContext` call must be an attribute, a call to a `*_key` or
`*_prefix` function, or a name that resolves to one. Anything else is a hit. This allows known
good shapes, because a list of forbidden syntaxes misses the next one.

Accepted without proof: names bound more than once, by a tuple target, `for`, `with ... as`, `+=`
or a walrus, and keys passed in as parameters. `tests/test_key_construction_placement.py` covers
the other side: where key functions may be defined.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from crucible.store import Store

_CRUCIBLE_ROOT = Path(__file__).resolve().parent.parent / "crucible"

#: Read from `Store`'s own lists, so a new method cannot escape this scan.
_STORE_METHODS = frozenset(Store.MUTATORS) | frozenset(Store.READERS)

#: `RunContext` declares no such list, so these are its methods that take a store key first, kept by
#: hand. A new key-writing method there must be added here.
_CONTEXT_METHODS = frozenset({"record_input", "record_output", "record_output_cas"})

#: The keyword names under which those methods accept their key.
_KEY_KEYWORDS = frozenset({"key", "prefix"})

#: `crucible/keys.py` builds the keys, so it is the one file not scanned.
_SELF_EXCLUDED = {_CRUCIBLE_ROOT / "keys.py"}

#: The key-function naming convention, identical to `_NAME_RE` in
#: `tests/test_key_construction_placement.py` so nothing satisfies one guard and evades the other.
#: A bare `key` or `prefix` covers methods such as `FeatureLayerSource.key(trading_day)`.
_KEY_CALLEE_RE = re.compile(r"^(?:[a-z][a-z0-9_]*_)?(key|prefix)$")

#: How many single-assignment hops a name is followed before it is accepted ungraded. The deepest
#: chain in the package is three; the limit stops a cycle.
_MAX_RESOLUTION_DEPTH = 8

_SCOPE_BOUNDARIES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


@dataclass
class _Scope:
    """One function's (or the module's) bindings. Nested functions, lambdas and classes are separate
    scopes.
    """

    params: frozenset[str]
    #: name -> every binding seen; `None` marks one whose value cannot be graded (tuple target,
    #: `for`, `with ... as`, `+=`, walrus).
    bindings: dict[str, list[ast.expr | None]] = field(default_factory=dict)
    calls: list[ast.Call] = field(default_factory=list)
    parent: _Scope | None = None

    def _bind(self, name: str, value: ast.expr | None) -> None:
        self.bindings.setdefault(name, []).append(value)

    def _bind_target(self, target: ast.expr, value: ast.expr | None) -> None:
        if isinstance(target, ast.Name):
            self._bind(target.id, value)
        elif isinstance(target, ast.Tuple | ast.List):
            for elt in target.elts:
                self._bind_target(elt, None)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, None)


def _params_of(node: ast.AST) -> frozenset[str]:
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
        return frozenset()
    a = node.args
    names = [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
    if a.vararg:
        names.append(a.vararg.arg)
    if a.kwarg:
        names.append(a.kwarg.arg)
    return frozenset(names)


def _collect_scope(owner: ast.AST, parent: _Scope | None) -> _Scope:
    scope = _Scope(params=_params_of(owner), parent=parent)
    if isinstance(owner, ast.Lambda):
        roots: list[ast.AST] = [owner.body]
    elif isinstance(owner, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        roots = list(owner.body)
    else:
        roots = []
    stack = list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_BOUNDARIES):
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                scope._bind_target(target, node.value)
        elif isinstance(node, ast.AnnAssign):
            scope._bind_target(node.target, node.value)
        elif isinstance(node, ast.AugAssign):
            scope._bind_target(node.target, None)
        elif isinstance(node, ast.NamedExpr):
            scope._bind_target(node.target, node.value)
        elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            scope._bind_target(node.target, None)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            scope._bind_target(node.optional_vars, None)
        elif isinstance(node, ast.Call):
            scope.calls.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return scope


def _callee_name(func: ast.expr) -> str | None:
    """`foo(...)` -> `foo`; `keys.foo(...)` / `release.foo(...)` -> `foo`;
    anything else (a call on a call, a subscript) -> None."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _lookup(scope: _Scope, name: str) -> tuple[str, ast.expr | None]:
    """How ``name`` reaches this scope: ('param', None), ('single', value),
    ('multi', None), ('unknowable', None) or ('unbound', None)."""
    current: _Scope | None = scope
    while current is not None:
        if name in current.params:
            return "param", None
        if name in current.bindings:
            values = current.bindings[name]
            if len(values) != 1:
                return "multi", None
            return ("single", values[0]) if values[0] is not None else ("unknowable", None)
        current = current.parent
    return "unbound", None


def _shape(arg: ast.expr, scope: _Scope, depth: int = 0) -> str | None:
    """`None` when ``arg`` is, or resolves to, an accepted key shape; otherwise a label for the
    rejected shape.
    """
    if isinstance(arg, ast.Attribute):
        return None
    if isinstance(arg, ast.Name):
        if depth >= _MAX_RESOLUTION_DEPTH:
            return None
        how, value = _lookup(scope, arg.id)
        if how != "single" or value is None:
            return None
        resolved = _shape(value, scope, depth + 1)
        return None if resolved is None else f"{arg.id} = {resolved}"
    if isinstance(arg, ast.Call):
        callee = _callee_name(arg.func)
        if callee is not None and _KEY_CALLEE_RE.match(callee):
            return None
        return f"call to {callee or '<expr>'}(...)"
    if isinstance(arg, ast.IfExp):
        # Both arms of a conditional are graded; the label names the first arm that failed.
        for arm in (arg.body, arg.orelse):
            resolved = _shape(arm, scope, depth + 1)
            if resolved is not None:
                return f"IfExp[{resolved}]"
        return None
    if isinstance(arg, ast.BoolOp):
        # `a or b` as a key: same rule, every operand must be an accepted shape.
        for operand in arg.values:
            resolved = _shape(operand, scope, depth + 1)
            if resolved is not None:
                return f"BoolOp[{resolved}]"
        return None
    if isinstance(arg, ast.JoinedStr):
        return "f-string"
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return f"literal {arg.value!r}"
    return type(arg).__name__


def _key_argument(node: ast.Call) -> ast.expr | None:
    if node.args:
        return node.args[0]
    for keyword in node.keywords:
        if keyword.arg in _KEY_KEYWORDS:
            return keyword.value
    return None


def _hits_in(path: Path) -> list[tuple[int, str, str]]:
    """(lineno, method, arg-shape) for every non-key-shaped key argument in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str, str]] = []
    # Every scope in the file with its lexical parent: the module, then every def, lambda and class.
    pending: list[tuple[ast.AST, _Scope | None]] = [(tree, None)]
    while pending:
        owner, parent = pending.pop()
        scope = _collect_scope(owner, parent)
        for node in scope.calls:
            if not isinstance(node.func, ast.Attribute):
                continue
            method = node.func.attr
            if method not in _STORE_METHODS and method not in _CONTEXT_METHODS:
                continue
            key = _key_argument(node)
            if key is None:
                continue
            shape = _shape(key, scope)
            if shape is not None:
                found.append((node.lineno, method, shape))
        # Stop at scope boundaries so each nested scope is visited once, with this one as its
        # parent.
        stack: list[ast.AST] = list(ast.iter_child_nodes(owner))
        while stack:
            child = stack.pop()
            if isinstance(child, _SCOPE_BOUNDARIES):
                pending.append((child, scope))
                continue
            stack.extend(ast.iter_child_nodes(child))
    return sorted(found)


def _walk() -> dict[Path, list[tuple[int, str, str]]]:
    results: dict[Path, list[tuple[int, str, str]]] = {}
    for path in sorted(_CRUCIBLE_ROOT.rglob("*.py")):
        if path in _SELF_EXCLUDED:
            continue
        hits = _hits_in(path)
        if hits:
            results[path] = hits
    return results


def _hits_for_source(tmp_path: Path, source: str) -> list[tuple[str, str]]:
    """Run the real `_hits_in` over ``source`` on disk; return (method, shape) pairs in source
    order.
    """
    path = tmp_path / "synthetic_module.py"
    path.write_text(source, encoding="utf-8")
    return [(method, shape) for _, method, shape in _hits_in(path)]


class TestNoInlineStoreKeyLiterals:
    def test_no_call_site_hardcodes_a_key_or_prefix(self) -> None:
        results = _walk()
        assert not results, (
            "a store or manifest call built its key at the call site instead of "
            "calling the crucible.keys function/constant that owns that shape: "
            + "; ".join(
                f"{path.relative_to(_CRUCIBLE_ROOT.parent)}:"
                + ",".join(f"{lineno}({method}:{shape})" for lineno, method, shape in hits)
                for path, hits in results.items()
            )
            + ". Move the shape into crucible/keys.py (a *_key/*_prefix function or a "
            "ROOT constant) and call it from here — or, if it is genuinely not a store "
            "key (a dedup identity, human-readable message text, unresolved template "
            "prose), it should not be the key argument to one of these methods at all."
        )

    def test_the_detector_fires_on_an_fstring_and_a_literal_but_not_a_name(
        self, tmp_path: Path
    ) -> None:
        """Calls the real `_hits_in`, so breaking the detector fails this test instead of leaving it
        green.
        """
        source = (
            "def f(store):\n"
            "    day = '2026-08-28'\n"
            "    store.get_bytes(f'drift/{day}/input_features.json')\n"
            "    store.exists('champions/current.json')\n"
            "    store.list_keys(RUNS_ROOT)\n"
        )
        assert _hits_for_source(tmp_path, source) == [
            ("get_bytes", "f-string"),
            ("exists", "literal 'champions/current.json'"),
        ]


class TestTheAllowlistIsOfShapesNotOfSyntaxes:
    """Each of these shapes would slip past a check that only knew string literals and f-strings."""

    def test_string_concatenation_is_a_hit(self, tmp_path: Path) -> None:
        source = "def f(store, gate):\n    store.list_keys('gates/' + gate + '/')\n"
        assert _hits_for_source(tmp_path, source) == [("list_keys", "BinOp")]

    def test_str_format_is_a_hit(self, tmp_path: Path) -> None:
        source = "def f(store, gate):\n    store.list_keys('gates/{}/'.format(gate))\n"
        assert _hits_for_source(tmp_path, source) == [("list_keys", "call to format(...)")]

    def test_os_path_join_is_a_hit(self, tmp_path: Path) -> None:
        source = (
            "import os\ndef f(store, gate):\n    store.list_keys(os.path.join('gates', gate))\n"
        )
        assert _hits_for_source(tmp_path, source) == [("list_keys", "call to join(...)")]

    def test_percent_formatting_and_str_wrapping_are_hits(self, tmp_path: Path) -> None:
        source = (
            "def f(store, gate, p):\n"
            "    store.list_keys('gates/%s/' % gate)\n"
            "    store.get_bytes(str(p))\n"
        )
        assert _hits_for_source(tmp_path, source) == [
            ("list_keys", "BinOp"),
            ("get_bytes", "call to str(...)"),
        ]

    def test_a_key_function_call_a_name_and_an_attribute_are_not_hits(self, tmp_path: Path) -> None:
        """The shapes a correct call site uses. `release.wheel_key(...)` is accepted by name,
        because the placement guard accounts for every `*_key` function.
        """
        source = (
            "def f(store, ctx, gate, day, published):\n"
            "    store.list_keys(gate_prefix(gate))\n"
            "    store.get_bytes(keys.gate_key(gate, day))\n"
            "    store.exists(release.wheel_key(sha))\n"
            "    ctx.record_output(published.wheel_key, b'')\n"
            "    ctx.record_input(BOARD_CURRENT_KEY, b'')\n"
        )
        assert _hits_for_source(tmp_path, source) == []

    def test_a_call_to_a_non_key_function_is_a_hit_even_when_it_returns_a_key(
        self, tmp_path: Path
    ) -> None:
        """`build_it(gate)` may return a correct key, but its name hides it from the placement
        guard.
        """
        source = "def f(store, gate):\n    store.list_keys(build_it(gate))\n"
        assert _hits_for_source(tmp_path, source) == [("list_keys", "call to build_it(...)")]

    def test_the_callee_convention_matches_the_placement_guards(self) -> None:
        """If the two patterns differed, a function could satisfy one guard and evade the other."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "test_key_construction_placement",
            Path(__file__).with_name("test_key_construction_placement.py"),
        )
        assert spec is not None and spec.loader is not None
        placement = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(placement)
        assert _KEY_CALLEE_RE.pattern == placement._NAME_RE.pattern


class TestANameIsResolvedNotTrusted:
    """Accepting every bare name would let `k = f'drift/{d}'` one line above the call go unseen;
    keys passed by keyword are checked too.
    """

    def test_a_keyword_passed_literal_is_a_hit(self, tmp_path: Path) -> None:
        source = (
            "def f(store):\n"
            "    store.get_bytes(key='champions/current.json')\n"
            "    store.list_keys(prefix=f'gates/{g}/')\n"
        )
        assert _hits_for_source(tmp_path, source) == [
            ("get_bytes", "literal 'champions/current.json'"),
            ("list_keys", "f-string"),
        ]

    def test_a_local_bound_once_to_an_fstring_is_a_hit_through_the_name(
        self, tmp_path: Path
    ) -> None:
        source = "def f(store, d):\n    k = f'drift/{d}/x.json'\n    store.get_bytes(k)\n"
        assert _hits_for_source(tmp_path, source) == [("get_bytes", "k = f-string")]

    def test_a_chain_of_single_bindings_is_followed(self, tmp_path: Path) -> None:
        source = (
            "def f(store, gate):\n"
            "    a = 'gates/' + gate + '/'\n"
            "    b = a\n"
            "    store.list_keys(b)\n"
        )
        assert _hits_for_source(tmp_path, source) == [("list_keys", "b = a = BinOp")]

    def test_a_conditional_expression_is_a_hit(self, tmp_path: Path) -> None:
        source = "def f(store, x):\n    k = 'a/b' if x else 'c/d'\n    store.exists(k)\n"
        assert _hits_for_source(tmp_path, source) == [("exists", "k = IfExp[literal 'a/b']")]

    def test_a_conditional_between_two_accepted_shapes_is_accepted(self, tmp_path: Path) -> None:
        """Both arms are names this scope never binds, as in `crucible/release.py::pin`."""
        source = (
            "def f(store, target):\n"
            "    key = POINTER_KEY if target == 'current' else TRADER_PIN_KEY\n"
            "    store.etag(key)\n"
            "    store.exists(keys.a_key(target) or keys.b_key(target))\n"
        )
        assert _hits_for_source(tmp_path, source) == []

    def test_a_local_bound_once_to_a_key_function_is_accepted(self, tmp_path: Path) -> None:
        source = "def f(store, gate):\n    k = gate_prefix(gate)\n    store.list_keys(k)\n"
        assert _hits_for_source(tmp_path, source) == []

    def test_a_parameter_is_accepted(self, tmp_path: Path) -> None:
        source = "def f(store, key):\n    store.get_bytes(key)\n"
        assert _hits_for_source(tmp_path, source) == []

    def test_a_name_bound_twice_is_accepted_and_that_is_the_named_residual(
        self, tmp_path: Path
    ) -> None:
        source = (
            "def f(store, x):\n"
            "    k = 'a/b'\n"
            "    if x:\n"
            "        k = gate_prefix(x)\n"
            "    store.exists(k)\n"
        )
        assert _hits_for_source(tmp_path, source) == []

    def test_a_loop_variable_and_a_with_target_are_accepted(self, tmp_path: Path) -> None:
        source = (
            "def f(store, keys, opener):\n"
            "    for k in keys:\n"
            "        store.exists(k)\n"
            "    with opener() as w:\n"
            "        store.exists(w)\n"
        )
        assert _hits_for_source(tmp_path, source) == []

    def test_a_module_level_literal_used_inside_a_function_is_a_hit(self, tmp_path: Path) -> None:
        """A literal moved to a module constant is still not a key owned by `crucible.keys`."""
        source = "_KEY = 'champions/x.json'\ndef f(store):\n    store.get_bytes(_KEY)\n"
        assert _hits_for_source(tmp_path, source) == [
            ("get_bytes", "_KEY = literal 'champions/x.json'")
        ]

    def test_a_nested_function_has_its_own_scope(self, tmp_path: Path) -> None:
        """The inner `k` shadows the outer: the inner call resolves to the
        inner binding (a hit), and the outer call to the outer (accepted)."""
        source = (
            "def outer(store, g):\n"
            "    k = gate_prefix(g)\n"
            "    def inner():\n"
            "        k = 'gates/x/'\n"
            "        store.list_keys(k)\n"
            "    store.list_keys(k)\n"
        )
        assert _hits_for_source(tmp_path, source) == [("list_keys", "k = literal 'gates/x/'")]
