"""A workflow that runs `crucible` against the live store declares the alert topic names.

`crucible.alerts._required_name` refuses to guess a topic. It raises only when a clause reads
UNMET against the live store, which CI never grades, so only the workflow files can be checked
early. The names come from `crucible.alerts` itself.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import yaml

from crucible import alerts

WORKFLOW_DIR = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows"
WORKFLOWS = sorted(p for p in WORKFLOW_DIR.glob("*.y*ml") if p.suffix in {".yml", ".yaml"})

#: Every `*_TOPIC_VAR` in `crucible.alerts`, so the set cannot drift from the code that raises.
REQUIRED_TOPIC_VARS = frozenset(
    value
    for name, value in vars(alerts).items()
    if name.endswith("_TOPIC_VAR") and isinstance(value, str)
)

#: `--store` marks a live call: a job that does not take it cannot reach an alert clause.
_LIVE_INVOCATION = re.compile(r"crucible\s+[\w.]+[^\n]*--store", re.M)


def _run_bodies(document: dict) -> str:
    out = []
    for job in (document.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            if isinstance(step, dict) and step.get("run"):
                out.append(str(step["run"]))
    return "\n".join(out)


def test_the_required_set_is_not_empty():
    """A derived set that derives nothing would make every assertion below vacuous."""
    assert REQUIRED_TOPIC_VARS, (
        "crucible.alerts declares no *_TOPIC_VAR — either the module was "
        "refactored and this guard now measures nothing, or the names moved "
        "somewhere this test cannot see them."
    )
    assert WORKFLOWS, "no workflows found — this guard is not measuring anything"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_a_workflow_reaching_the_live_store_declares_every_topic_name(path):
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not _LIVE_INVOCATION.search(_run_bodies(document)):
        return

    declared = set((document.get("env") or {}).keys())
    for job in (document.get("jobs") or {}).values():
        declared |= set((job.get("env") or {}).keys())
        for step in job.get("steps") or []:
            if isinstance(step, dict):
                declared |= set((step.get("env") or {}).keys())

    missing = sorted(REQUIRED_TOPIC_VARS - declared)
    assert not missing, (
        f"{path.name} runs `crucible ... --store` against the live store but "
        f"does not declare {missing}. `crucible.alerts._required_name` raises "
        "rather than guessing a topic name, and the raising branch is only "
        "reached against live state — so this workflow fails in production and "
        "in no CI job. Add the variable(s) to its `env:` block, reading from "
        "`${{ vars.<NAME> }}`; the repository variables already exist."
    )


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_the_topic_names_are_read_from_variables_and_never_written_as_literals(path):
    """A literal would pass the test above and publish the name: workflow files are public too."""
    text = path.read_text(encoding="utf-8")
    for var in sorted(REQUIRED_TOPIC_VARS):
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith(f"{var}:"):
                continue
            value = stripped.split(":", 1)[1].strip()
            assert value.startswith("${{") and "vars." in value, (
                f"{path.name} sets {var} to {value!r}. It must read "
                f"`${{{{ vars.{var} }}}}` — a literal topic name in a public "
                "repository is what the public-repo scrub removed (see the "
                "comment above)."
            )
