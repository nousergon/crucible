"""Every workflow that runs against the live store declares every environment variable the package
requires; a missing one stops the run or leaves a gate clause unmeasurable.

Both sides are derived: the variables from :func:`crucible.required.require_env` call sites, the
workflows from steps that run crucible with `--run-mode live`.
"""

from __future__ import annotations

import ast
import functools
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "crucible"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

#: The resolver whose call sites define "required to run at all".
RESOLVER = "require_env"

#: A workflow step that names this is talking to the production store.
LIVE_MARKER = "--run-mode live"


@functools.cache
def _required_variables() -> dict[str, list[str]]:
    """Variable name -> the ``crucible/`` files whose call sites require it.

    A call whose argument cannot be resolved to a literal fails the test, since that variable
    would otherwise slip through. Cached; a failing parse is not, so it fails every test that
    asks.
    """
    found: dict[str, list[str]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        constants = {
            target.id: node.value.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != RESOLVER or not node.args:
                continue
            argument = node.args[0]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                variable = argument.value
            elif isinstance(argument, ast.Name) and argument.id in constants:
                variable = constants[argument.id]
            else:
                pytest.fail(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} calls {RESOLVER}() with "
                    "a variable name this test cannot resolve to a literal, so it cannot "
                    "check that any workflow declares it. Pass a string literal or a "
                    "module-level constant assigned one."
                )
            if variable.startswith("CRUCIBLE_"):
                found.setdefault(variable, []).append(str(path.relative_to(REPO_ROOT)))
    return found


def _live_workflows() -> list[Path]:
    return sorted(p for p in WORKFLOWS.glob("*.yml") if LIVE_MARKER in p.read_text())


def _declared(text: str) -> set[str]:
    """Variables the workflow binds in an ``env:`` mapping, comments excluded.

    Read with a regex, so a name that appears only in a comment does not count.
    """
    stripped = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return set(re.findall(r"^\s*(CRUCIBLE_[A-Z0-9_]+):", stripped, flags=re.MULTILINE))


def test_a_required_variable_is_actually_found() -> None:
    """The derivation itself is load-bearing; an empty set would pass vacuously."""
    required = _required_variables()
    assert required, (
        f"no {RESOLVER}() call site was found under crucible/, so every assertion below "
        "would pass over an empty set. Either the resolver was renamed or the required "
        "values stopped going through it — both defeat this file."
    )
    assert _live_workflows(), (
        f"no workflow under .github/workflows/ contains {LIVE_MARKER!r}, so no workflow "
        "would be checked. The live jobs were renamed or removed."
    )


@pytest.mark.parametrize("workflow", _live_workflows(), ids=lambda p: p.name)
def test_live_workflow_declares_every_required_variable(workflow: Path) -> None:
    required = _required_variables()
    declared = _declared(workflow.read_text())
    missing = sorted(set(required) - declared)
    assert not missing, (
        f"{workflow.relative_to(REPO_ROOT)} runs a crucible command with {LIVE_MARKER!r} "
        f"but does not declare {', '.join(missing)}. The package REFUSES to run without "
        f"each of these (see crucible/required.py), so this job fails at the first call "
        "site, or — worse, and this is what actually happened on "
        "`CRUCIBLE_MACHINE_PRINCIPALS` — renders a gate clause UNMEASURABLE forever "
        "while exiting 0. Required by: "
        + "; ".join(f"{v} ({', '.join(required[v])})" for v in missing)
        + f". Fix: add `{missing[0]}: ${{{{ vars.{missing[0]} }}}}` to this workflow's "
        "top-level env, and set the repository variable if it does not exist."
    )
