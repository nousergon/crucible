"""CI verifies that `uv.lock` agrees with `pyproject.toml`.

`uv sync --frozen` installs the locked versions and never notices a stale lockfile; only
`uv lock --check` does. This is a workflow assertion because `uv run pytest` re-locks first, so a
pytest comparison would rewrite the file it grades.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

CI_WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"

#: Pinned exactly: matching shell strings by pattern misses syntax nobody thought of.
LOCK_CHECK_COMMAND = "uv lock --check"

#: A CI run that resolves its own dependencies has not tested what ships.
FROZEN_INSTALL_COMMAND = "uv sync --frozen"

#: Anything that installs the environment; `uv run` does so on first use.
_INSTALLS = re.compile(r"\buv\s+(?:sync|run)\b")

#: Every `uv run`, so `--frozen` is checked per invocation, not per line.
_UV_RUN = re.compile(r"\buv\s+run\b")


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    document = yaml.safe_load(CI_WORKFLOW.read_text())
    assert isinstance(document, dict), f"{CI_WORKFLOW} did not parse to a mapping"
    return document


def _steps(workflow: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Every step in every job, tagged with its job name.

    Not read from one named job, so moving a step cannot silently remove the check.
    """
    found: list[tuple[str, dict[str, Any]]] = []
    for job_name, job in (workflow.get("jobs") or {}).items():
        for step in job.get("steps") or []:
            if isinstance(step, dict):
                found.append((job_name, step))
    return found


def test_the_parse_found_steps_at_all(workflow) -> None:
    """With no steps found, every assertion below would pass while checking nothing."""
    assert len(_steps(workflow)) >= 5


def test_ci_runs_uv_lock_check(workflow) -> None:
    running = [
        (job, step)
        for job, step in _steps(workflow)
        if LOCK_CHECK_COMMAND in (step.get("run") or "")
    ]
    assert running, (
        f"no step in ci.yml runs `{LOCK_CHECK_COMMAND}`. Without it, a dependency "
        "floor raised in pyproject.toml with no `uv lock` merges green and the "
        "lockfile quietly stops describing what pyproject.toml asks for — measured "
        "on this repository across seven Dependabot merges on 2026-09-02."
    )


def test_every_job_that_installs_also_checks_the_lockfile_first(workflow) -> None:
    """GitHub jobs share nothing, so each one that installs needs its own check, before the
    install.
    """
    for job_name, job in (workflow.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        steps = [s for s in (job.get("steps") or []) if isinstance(s, dict)]
        commands = [s.get("run") or "" for s in steps]
        # `uv run` counts too: a job whose only uv step is `uv run` still installs from the
        # lockfile.
        install_at = next((i for i, c in enumerate(commands) if _INSTALLS.search(c)), None)
        if install_at is None:
            continue
        check_at = next((i for i, c in enumerate(commands) if LOCK_CHECK_COMMAND in c), None)
        assert check_at is not None, (
            f"job {job_name!r} installs from the lockfile and never runs "
            f"`{LOCK_CHECK_COMMAND}`. It would install from a lockfile nothing verified "
            "against pyproject.toml."
        )
        assert check_at < install_at, (
            f"in job {job_name!r}, `{LOCK_CHECK_COMMAND}` runs at step {check_at} and "
            f"`{FROZEN_INSTALL_COMMAND}` at step {install_at}. The check must come "
            "first, or it grades a lockfile the job has already installed from."
        )


def test_every_install_is_frozen(workflow) -> None:
    """A bare `uv sync` would also rewrite a stale lockfile in the runner and hide the drift."""
    for job_name, step in _steps(workflow):
        command = step.get("run") or ""
        if "uv sync" not in command:
            continue
        assert FROZEN_INSTALL_COMMAND in command, (
            f"job {job_name!r} runs `uv sync` without `--frozen`: {command.strip()!r}"
        )


def test_every_uv_run_is_frozen(workflow) -> None:
    """An unfrozen `uv run` re-locks too: it changes the installed set and repairs the drift
    unseen.
    """
    for job_name, step in _steps(workflow):
        command = step.get("run") or ""
        for match in _UV_RUN.finditer(command):
            # Per occurrence: one `uv run --frozen` must not excuse a second, unfrozen one after
            # `&&`.
            following = command[match.end() : match.end() + 16]
            assert following.lstrip().startswith("--frozen"), (
                f"job {job_name!r} has a `uv run` that is not `uv run --frozen`: "
                f"{command[match.start() : match.start() + 60].strip()!r}. It would "
                "re-resolve, and rewrite uv.lock in the runner."
            )
