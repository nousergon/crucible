"""Every store key function lives in `crucible/keys.py`, so no key format is restated elsewhere.

The check walks the AST for functions named `*_key` or `*_prefix` outside that module. Matching
string contents would be noisy, and a callable made by assignment is not caught. A hit is moved
into `crucible.keys` or, if it is not a store key or needs its own module's validator, listed in
`_KNOWN_ARCHITECTURAL_EXCEPTIONS` with a reason. There is deliberately no "not moved yet" list.
"""

from __future__ import annotations

import ast
import functools
import re
from pathlib import Path

import pytest

#: `..._key`, `..._prefix`, or a bare `key` / `prefix` method such as `FeatureLayerSource.key`.
#: `tests/test_no_inline_store_keys.py` asserts its `_KEY_CALLEE_RE` is identical.
_NAME_RE = re.compile(r"^(?:[a-z][a-z0-9_]*_)?(key|prefix)$")

_CRUCIBLE_ROOT = Path(__file__).resolve().parent.parent / "crucible"

#: Module (relative to `crucible/`) -> {function: why it correctly lives outside `crucible.keys`}.
#: Not a list of pending moves. The name starts that way on purpose: `tests/test_no_suppressions.py`
#: matches it and permits this one collection by name, so it cannot escape that scan.
_KNOWN_ARCHITECTURAL_EXCEPTIONS: dict[str, dict[str, str]] = {
    "config": {
        "Settings.cloudtrail_bucket_prefix": (
            "a Settings METHOD (bound to self, found only once the AST walk was "
            "widened to ast.walk for I9807's review) that splits a CloudTrail archive "
            "URI into (bucket, prefix) — returns a tuple, not a string, and is not "
            "the crucible store key grammar at all; unrelated AWS domain."
        ),
    },
    "autonomy": {
        "S3DayCache.key": (
            "the object name of a CloudTrail day-cache entry under an operator-CONFIGURED "
            "s3:// URI (CRUCIBLE_CLOUDTRAIL_DAY_CACHE), addressed with a raw S3 client, "
            "never through a Store — so it is not the crucible store key grammar. Its "
            "segments are the cache's own schema version and a hash of autonomy-local "
            "predicate scopes."
        ),
    },
    "migrate": {
        "V1Source.series_prefix": (
            "a v1 listing prefix — everything before the `{date}` placeholder in a "
            "declared v1 source key. The v1 layout is the migration's own, frozen, "
            "and deliberately literal in migrate.py (its docstring says why); "
            "crucible.keys is the v2 grammar and must not learn v1 shapes."
        ),
    },
    "slots.model": {
        "FeatureLayerSource.key": (
            "a METHOD that delegates to crucible.keys.features_key with the source's "
            "own version — the class-attribute form of the key function, not a second "
            "shape. Registered because the bare-`key` form is now walked."
        ),
    },
    "alerts": {
        "dedup_key": "a dedup IDENTITY string (condition, subject, day), not a store key.",
        "cause_key": "a dedup IDENTITY string derived from a Page, not a store key.",
        "incident_key": "a dedup IDENTITY string derived from a PageGroup, not a store key.",
        "bus_key": (
            "a real store key, but built from this module's own incident_id(group) — "
            "moving it alone would either duplicate that derivation in crucible.keys or "
            "make the generic key module import alert-domain logic (I9807 sweep)."
        ),
    },
    "release": {
        "release_prefix": (
            "wraps _assert_sha, a release-domain validator reused directly by other "
            "callers in this module (not just by the key functions below) — moving it "
            "would duplicate sha validation in crucible.keys (I9807 sweep)."
        ),
        "wheel_key": "built on release_prefix; same reason as release_prefix.",
        # Class-qualified, so a method cannot inherit the module-level `wheel_key` entry's reason.
        "ReleaseRecord.wheel_key": (
            "a property on the record that pairs ITS OWN sha with ITS OWN "
            "wheel_filename through wheel_key_for — the one pairing that cannot be "
            "handed the wrong sha. The shape it builds is wheel_key_for's, registered "
            "under release_prefix's reason; this entry only exists because a method "
            "is a def the walk sees."
        ),
        "published_wheel_key": (
            "not a key SHAPE at all — it takes a Store, READS that release's "
            "release.json and returns the shape wheel_key_for (already registered "
            "here) builds from the recorded wheel_filename. crucible.keys is pure "
            "string construction with no I/O and no imports from the release domain; "
            "moving this there would make the key module depend on Store and on "
            "parse_release_record, which is the inversion this whole test exists to "
            "prevent. Permanent, not 'not moved yet'."
        ),
        # The wheel filename is read from release.json, not derived from the sha.
        "release_json_key": "built on release_prefix; same reason as release_prefix.",
        "wheelhouse_object_key": "built on release_prefix; same reason as release_prefix.",
        "provenance_key": "built on release_prefix; same reason as release_prefix.",
    },
}


@functools.cache
def _module_level_key_functions() -> tuple[tuple[str, str], ...]:
    """(module, qualified name) for every `*_key`/`*_prefix` def under `crucible/` except `keys.py`.

    Covers nested and async defs. Names are class-qualified, and two defs with one qualified name
    are reported as a duplicate. Cached because parsing the whole package takes about 0.7 s per
    case.
    """
    hits: list[tuple[str, str]] = []
    for path in sorted(_CRUCIBLE_ROOT.rglob("*.py")):
        if path == _CRUCIBLE_ROOT / "keys.py":
            continue
        module = path.relative_to(_CRUCIBLE_ROOT).with_suffix("").as_posix().replace("/", ".")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        stack: list[tuple[ast.AST, tuple[str, ...]]] = [(tree, ())]
        while stack:
            node, classes = stack.pop()
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _NAME_RE.match(
                node.name
            ):
                hits.append((module, ".".join((*classes, node.name))))
            inner = (*classes, node.name) if isinstance(node, ast.ClassDef) else classes
            stack.extend((child, inner) for child in ast.iter_child_nodes(node))
    duplicates = sorted({hit for hit in hits if hits.count(hit) > 1})
    assert not duplicates, (
        "two *_key/*_prefix defs resolve to the same qualified name, so one registry "
        f"entry would cover both: {duplicates}"
    )
    return tuple(hits)


def _accounted_for(module: str, name: str) -> bool:
    return name in _KNOWN_ARCHITECTURAL_EXCEPTIONS.get(module, {})


class TestEveryKeyShapedFunctionIsAccountedFor:
    def test_every_hit_outside_keys_py_is_accounted_for_with_a_reason(self) -> None:
        hits = _module_level_key_functions()
        assert hits, (
            "the AST walk found zero *_key/*_prefix functions outside crucible/keys.py, "
            "which is suspicious given known ones (crucible.release.wheel_key at least) — "
            "the walk itself is probably broken, not the codebase."
        )
        unaccounted = [
            f"{module}::{name}" for module, name in hits if not _accounted_for(module, name)
        ]
        assert not unaccounted, (
            "a *_key/*_prefix function was added outside crucible/keys.py with no "
            "registry entry: " + ", ".join(unaccounted) + ". Move it into "
            "crucible/keys.py (crucible/keys.py's own rule: every store key shape, in "
            "one place) in the same change, or add it to _KNOWN_ARCHITECTURAL_EXCEPTIONS "
            "if it genuinely, permanently belongs outside crucible.keys — there is no "
            "'not moved yet' registry; that would be a suppression list (AGENTS.md rule 4) "
            "and shipping one is Brian's call, not this test's."
        )

    @pytest.mark.parametrize(
        ("registry_name", "module", "name"),
        [
            ("_KNOWN_ARCHITECTURAL_EXCEPTIONS", m, n)
            for m, entries in _KNOWN_ARCHITECTURAL_EXCEPTIONS.items()
            for n in entries
        ],
    )
    def test_no_stale_registry_entry(self, registry_name: str, module: str, name: str) -> None:
        """An entry for a function that moved or was deleted would silently excuse a later one."""
        matching = {n for m, n in _module_level_key_functions() if m == module}
        assert name in matching, (
            f"{registry_name} names {module}::{name}, but no such function exists in "
            "crucible/ any more. Remove the stale entry."
        )
