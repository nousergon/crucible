"""A pull request check grades the diff. A check of live state does not belong on a pull request.

Every job reachable on a pull request event counts as live-state until `PR_REACHABLE_JOBS` names
it with a reason. An allowlist, because a list of known-bad step text is always incomplete.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import re
import subprocess
import sys
from typing import NamedTuple

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from crucible.store import LocalStore

WORKFLOW_DIR = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows"
# GitHub accepts both suffixes; `test_no_suppressions.py` already scans both.
WORKFLOWS = sorted(p for p in WORKFLOW_DIR.glob("*.y*ml") if p.suffix in {".yml", ".yaml"})

# `pull_request_target` runs with the base repository's write-scoped secrets.
PR_EVENTS = frozenset({"pull_request", "pull_request_target"})

_BOTH = '!contains(fromJSON(\'["pull_request","pull_request_target"]\'), github.event_name)'


def _exclusions_for(events: frozenset[str]) -> set[str]:
    """`if:` expressions that keep a job off every pull request event present.

    An expression that names one event does not exclude the other.
    """
    single = {event: f"github.event_name != '{event}'" for event in sorted(events)}
    accepted = {_BOTH}
    if len(events) == 1:
        accepted.add(next(iter(single.values())))
    else:
        accepted.add(" && ".join(single[event] for event in sorted(events)))
    return accepted | {"${{ " + form + " }}" for form in accepted}


#: `<workflow>:<job>` pairs that may run on a pull request because they check the tree or the pull
#: request itself. Every entry says why.
PR_REACHABLE_JOBS: dict[str, str] = {
    "pyarrow-numpy-constraint.yml:check": (
        "checks out this tree and nousergon-data (public), pip-installs "
        "packaging and pyyaml, and runs nousergon-data's "
        "check_pyarrow_numpy_constraint.py against this checkout. "
        "`permissions: contents: read`, no cloud credential, no secret. Its "
        "subject is the diff itself: a pyarrow/numpy pin in this PR that "
        "disagrees with the shared declaration."
    ),
    "provider-linkage-guard.yml:guard": (
        "a job-level `uses:` of nousergon-lib's provider-linkage-guard.yml, "
        "pinned by SHA. That workflow checks out this tree and nousergon-lib, "
        "installs pyyaml and greps the checkout for direct provider linkage; "
        "it holds no cloud credential and receives no secret. Its subject is "
        "the diff itself. Target, pin and no-secrets are asserted by "
        "`test_the_provider_linkage_guard_job_calls_the_pinned_lib_guard_with_no_secrets`."
    ),
    "claude-md-guard.yml:claude-md-untracked": (
        "a job-level `uses:` of nousergon-lib's claude-md-guard.yml, pinned by "
        "SHA. That workflow checks out this tree and runs `git ls-files` and "
        "`git check-ignore` for AGENTS.md and CLAUDE.md; it holds no cloud "
        "credential and receives no secret. Its subject is the diff itself. "
        "Target, pin and no-secrets are asserted by "
        "`test_the_claude_md_guard_job_calls_the_pinned_lib_guard_with_no_secrets`."
    ),
    "ci.yml:test": (
        "lint, format, the foundation suite, `--collect-only` over "
        "tests/acceptance, and the TREE-ONLY "
        "acceptance reading graded by `check_reading.py --tree-only`. Every "
        "step reads the checkout and nothing else: the job holds no cloud "
        "credential (`test_the_pr_reachable_ci_test_job_holds_no_cloud_credential`), "
        "so a clause whose subject is live AWS reads UNMEASURABLE here by "
        "construction and `--tree-only` tolerates exactly that."
    ),
    "ci.yml:notify-main-failure": (
        "sends a notification; it grades nothing and posts no check. It also "
        "cannot run on a PR: it `needs: [acceptance]`, and that job is excluded "
        "from the PR path, so it is skipped. Its `if:` is a compound "
        "`failure() && ...` expression, which this guard deliberately refuses "
        "to read as an exclusion, so it is named here instead. The two "
        "properties that make it safe are asserted by "
        "`test_the_notify_job_still_depends_on_the_excluded_job`, because an "
        "allowlist keyed on a job NAME otherwise lets that job be repurposed "
        "into something else entirely."
    ),
    "dispatch-lockstep.yml:crucible-dispatch-lockstep-pr": (
        "runs on `pull_request_target`, which "
        "executes THIS workflow's definition from main, never the PR's. It "
        "checks out no PR ref (the self-checkout takes pull_request_target's "
        "default base ref), executes no PR-supplied code, and mints a "
        "GitHub App token narrowed with `repositories=['nous-ergon-ops']` "
        "(nousergon-lib-PR388) to read only the trusted ops test module. The "
        "PR content it reads — `crucible/components.yaml`, `crucible/keys.py` "
        "and `.github/workflows/` — arrives over the read-only Contents API as "
        "data and is parsed (YAML, or `ast.parse` for keys.py) by that trusted "
        "test, never imported or executed. "
        "`test_the_lockstep_pr_job_checks_out_no_pr_head_and_executes_no_pr_supplied_code` "
        "below is the structural guard that a later edit cannot quietly "
        "reintroduce a PR-head checkout or PR-code execution here."
    ),
    # Reads only the pull request's own labels and body.
    "gate-label-guard.yml:gate-label-guard": (
        "reads only `GITHUB_EVENT_PATH` -- the PR's own labels and body, "
        "already present in the triggering event payload -- and does no "
        "checkout, no AWS call and no network I/O of any kind. Its subject "
        "is the diff's own metadata, not live infrastructure, so "
        "scm-platform-policy.md section 3.1 places it squarely on the "
        "pull_request path rather than excluding it."
    ),
    "cost-gate.yml:cost-gate": (
        "runs `nousergon-cost-gate` over the checkout and the resolved "
        "base/head SHAs — a static read of the diff and the tree. It holds "
        "no cloud credential (`permissions: contents: read` only, no "
        "`id-token`), makes no AWS call, and its only network I/O is "
        "installing the SHA/tag-pinned `nousergon-cost-gate` package. Its "
        "subject is the diff, not live infrastructure, so "
        "scm-platform-policy.md section 3.1 places it on the pull_request "
        "path rather than excluding it."
    ),
    "cost-gate.yml:notify-main-failure": (
        "sends a notification; it grades nothing and posts no check. Its own "
        "`if:` is the compound `failure() && github.event_name != "
        "'pull_request'`, which excludes every PR event by construction but "
        "which this guard deliberately refuses to read as an exclusion (a "
        "compound string, not a bare one), so it is named here instead — "
        "mirroring `ci.yml:notify-main-failure`. The properties that make it "
        "safe are asserted by "
        "`test_the_cost_gate_notify_job_still_depends_on_the_excluded_job`."
    ),
}


#: Allowlisted jobs that are a job-level `uses:` and so have no steps to check here. Each maps to
#: the test that proves it safe, and
#: `test_every_reusable_workflow_exemption_has_a_property_test` requires that test to exist.
REUSABLE_WORKFLOW_JOBS: dict[str, str] = {
    # Guards from nousergon-lib, pinned by SHA. They read only the checkout and receive no secrets.
    "provider-linkage-guard.yml:guard": (
        "test_the_provider_linkage_guard_job_calls_the_pinned_lib_guard_with_no_secrets"
    ),
    "claude-md-guard.yml:claude-md-untracked": (
        "test_the_claude_md_guard_job_calls_the_pinned_lib_guard_with_no_secrets"
    ),
    # Only posts a notification, and cannot run on a pull request because it needs the excluded
    # `acceptance` job.
    "ci.yml:notify-main-failure": "test_the_notify_job_still_depends_on_the_excluded_job",
    # The same shape: it only runs on failure, and its own `if:` keeps it off pull requests.
    "cost-gate.yml:notify-main-failure": (
        "test_the_cost_gate_notify_job_still_depends_on_the_excluded_job"
    ),
}


class Job(BaseModel):
    """One job, as much of it as this guard reasons about."""

    model_config = ConfigDict(extra="allow")

    condition: str = Field(default="", alias="if")
    needs: list[str] = Field(default_factory=list)
    uses: str = ""
    steps: list[dict] = Field(default_factory=list)

    @field_validator("needs", mode="before")
    @classmethod
    def _needs_accepts_the_scalar_form(cls, value: object) -> object:
        """`needs: build` is as legal as `needs: [build]`, so it must not make the guard error
        out.
        """
        return [value] if isinstance(value, str) else value


class Workflow(BaseModel):
    """A GitHub Actions workflow, parsed into a model.

    PyYAML reads a bare `on` as the boolean True, so `workflow["on"]` would find no triggers and
    the guard would pass on every workflow.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    triggers: dict | list | str = Field(default_factory=dict)
    jobs: dict[str, Job] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalise_the_on_key(cls, data: object) -> object:
        """Accept `on:` as the boolean True or as the string.

        It raises when neither is present, because this guard did not understand such a document.
        """
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        for key in (True, "on"):
            if key in payload:
                payload["triggers"] = payload.pop(key)
                return payload
        if "triggers" in payload:
            return payload
        raise ValueError("workflow has no `on:` block — unparseable, not trigger-free")

    @property
    def events(self) -> set[str]:
        on = self.triggers
        if isinstance(on, str):
            return {on}
        return set(on)

    @classmethod
    def load(cls, path: pathlib.Path) -> Workflow:
        return cls.model_validate(yaml.safe_load(path.read_text()))


def _excluded(job: Job, pr_events: frozenset[str]) -> bool:
    # The whole string must match: `... != 'pull_request' || <anything>` does run on pull requests.
    return job.condition.strip() in _exclusions_for(pr_events)


def test_no_pull_request_target_job_checks_out_pr_authored_code() -> None:
    """`pull_request_target` is safe only while no job checks out the pull request's head.

    It runs with the base repository's secrets, so a checkout of the head would put them in reach
    of fork-authored code. Checking out a different, trusted repository is allowed.
    """
    checked = 0
    for path in WORKFLOWS:
        document = yaml.safe_load(path.read_text())
        triggers = document.get(True) or document.get("on") or {}
        if "pull_request_target" not in triggers:
            continue
        for name, job in (document.get("jobs") or {}).items():
            condition = str(job.get("if", ""))
            # A job that names the event only to exclude it does not run on it.
            excluded = "!contains" in condition or "!=" in condition
            affirmative = "pull_request_target" in condition and not excluded
            if condition and not affirmative:
                continue
            checked += 1
            for step in job.get("steps") or []:
                if "actions/checkout" not in str(step.get("uses", "")):
                    continue
                with_block = step.get("with") or {}
                supplied = " ".join(str(v) for v in with_block.values())
                assert "pull_request.head" not in supplied, (
                    f"{path.name}:{name} runs on pull_request_target AND checks out "
                    f"the PR head ({with_block}). That combination executes "
                    "fork-authored code with base-repo permissions and secrets in "
                    "scope. Read PR content as data over the Contents API instead, "
                    "as this job already does for components.yaml."
                )
    assert checked, (
        "no pull_request_target job was graded — the guard walked nothing, so its "
        "clean result means nothing. If the trigger was removed, remove this test "
        "deliberately rather than letting it pass vacuously."
    )


def test_at_least_one_workflow_is_scanned() -> None:
    # A guard that scanned nothing is dark, not green (principle 7).
    assert WORKFLOWS, "no workflows found — this guard is not measuring anything"


def test_every_reusable_workflow_exemption_has_a_property_test() -> None:
    """The exemption skips the step checks, so each member needs an existing test that proves it
    safe.
    """
    named = list(REUSABLE_WORKFLOW_JOBS.values())
    assert len(named) == len(set(named)), (
        "two members of REUSABLE_WORKFLOW_JOBS name the same test. Pointing a "
        "new member at an existing member's test is how the set grows without "
        "anything new being argued."
    )
    for key, test_name in REUSABLE_WORKFLOW_JOBS.items():
        test = globals().get(test_name)
        assert test is not None, (
            f"{key} is exempt from the step scan on the strength of "
            f"`{test_name}`, which does not exist in this module. Write it, or "
            "remove the exemption — an exemption nothing argues is a hole."
        )
        # The named test must be about this job, not just any test that exists.
        job = key.split(":", 1)[1]
        assert job in inspect.getsource(test), (
            f"`{test_name}` never mentions `{job}`, so it does not argue "
            f"{key}'s safety. An exemption is only as good as the property "
            "someone asserted about the thing exempted."
        )


def test_every_allowlisted_job_still_exists() -> None:
    """An allowlist entry for a deleted job is a hole waiting for a name collision."""
    present = set()
    for path in WORKFLOWS:
        for name in Workflow.load(path).jobs:
            present.add(f"{path.name}:{name}")
    stale = sorted(set(PR_REACHABLE_JOBS) - present)
    assert not stale, (
        f"PR_REACHABLE_JOBS names jobs that no longer exist: {stale}. "
        "Remove them — a stale allowlist entry silently exempts the next job "
        "that takes the same name."
    )


def test_the_notify_job_still_depends_on_the_excluded_job() -> None:
    """The allowlist keys on a job name, so a rewritten `notify-main-failure` would keep its
    exemption.

    This checks the properties the entry relies on: it needs an excluded job and runs only on
    failure.
    """
    job = Workflow.load(WORKFLOW_DIR / "ci.yml").jobs["notify-main-failure"]
    assert "acceptance" in job.needs, (
        "notify-main-failure no longer depends on `acceptance`, which is what "
        "keeps it off the PR path. Re-derive its allowlist entry."
    )
    condition = job.condition
    assert "failure()" in condition, (
        "notify-main-failure no longer runs only on failure; its allowlist entry claims it does."
    )
    # The step checks cannot see what this job calls, so its target is pinned.
    assert re.fullmatch(
        r"nousergon/nousergon-lib/\.github/workflows/notify-ci-failure\.yml@[0-9a-f]{40}",
        job.uses,
    ), (
        "notify-main-failure must call the nousergon-lib notification workflow "
        "pinned to a 40-character SHA. Its allowlist entry assumes that target, "
        "nothing here can scan a called workflow, and the job carries "
        "`secrets: inherit` — a moving ref like `@main` is a supply-chain hole, "
        "and a prefix check accepted one."
    )


def test_the_cost_gate_notify_job_still_depends_on_the_excluded_job() -> None:
    """The same properties for `cost-gate.yml:notify-main-failure`: it needs the `cost-gate` job,
    runs only on failure and stays off pull requests.
    """
    job = Workflow.load(WORKFLOW_DIR / "cost-gate.yml").jobs["notify-main-failure"]
    assert "cost-gate" in job.needs, (
        "notify-main-failure no longer depends on `cost-gate`. Re-derive its allowlist entry."
    )
    condition = job.condition
    assert "failure()" in condition, (
        "notify-main-failure no longer runs only on failure; its allowlist entry claims it does."
    )
    assert "pull_request" in condition, (
        "notify-main-failure no longer excludes pull_request in its own `if:`; "
        "its allowlist entry assumes that exclusion."
    )
    # The step checks cannot see what this job calls, so its target is pinned.
    assert re.fullmatch(
        r"nousergon/nousergon-lib/\.github/workflows/notify-ci-failure\.yml@[0-9a-f]{40}",
        job.uses,
    ), (
        "notify-main-failure must call the nousergon-lib notification workflow "
        "pinned to a 40-character SHA. Its allowlist entry assumes that target, "
        "nothing here can scan a called workflow, and the job carries "
        "`secrets: inherit` — a moving ref like `@main` is a supply-chain hole, "
        "and a prefix check accepted one."
    )


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_live_state_job_runs_on_the_pull_request_path(path: pathlib.Path) -> None:
    workflow = Workflow.load(path)
    pr_events = frozenset(workflow.events & PR_EVENTS)
    if not pr_events:
        return

    for name, job in workflow.jobs.items():
        key = f"{path.name}:{name}"
        if _excluded(job, pr_events):
            continue
        if key in PR_REACHABLE_JOBS:
            # A job-level `uses:` runs a workflow that this guard never reaches, so repointing an
            # allowlisted job at one could run live AWS on every pull request.
            assert not job.uses or key in REUSABLE_WORKFLOW_JOBS, (
                f"{key} is allowlisted but is now a job-level `uses:` calling "
                f"{job.uses!r}. The called workflow declares workflow_call, not "
                "a PR event, so nothing here scans it. Inline the steps, or remove "
                "the allowlist entry and take the job off the PR path."
            )
            assert job.steps or key in REUSABLE_WORKFLOW_JOBS, (
                f"{key} is allowlisted and has no steps. An allowlist entry names "
                "what a job does; a job that does nothing scannable cannot keep one."
            )
            continue
        pytest.fail(
            f"{key} can run on {sorted(pr_events)} and is not declared as grading "
            "the tree.\nscm-platform-policy.md §3.1: a "
            "check grades the diff; a check whose subject is live infrastructure "
            "does not belong on the pull_request path at all.\n"
            "Either move it to `push: [main]` plus a schedule, give the job one of "
            f"these exact `if:` expressions — {sorted(_exclusions_for(pr_events))} — "
            f"or, if its subject genuinely is the diff, add `{key}` to "
            "PR_REACHABLE_JOBS in this file with the reason."
        )


def _assert_tree_only_lib_guard(workflow_file: str, job_name: str, target: str) -> None:
    """A job that calls a nousergon-lib guard has a pinned target, no secrets and a read-only token.

    This guard cannot see the called workflow, so the allowlist entry rests on these three
    properties.
    """
    workflow = yaml.safe_load((WORKFLOW_DIR / workflow_file).read_text())
    assert workflow.get("permissions") == {"contents": "read"}, (
        f"{workflow_file} must grant the token `contents: read` and nothing else."
    )
    job = Workflow.load(WORKFLOW_DIR / workflow_file).jobs[job_name]
    assert re.fullmatch(
        rf"nousergon/nousergon-lib/\.github/workflows/{re.escape(target)}@[0-9a-f]{{40}}",
        job.uses,
    ), (
        f"{workflow_file}:{job_name} must call nousergon-lib's {target} pinned to a "
        f"40-character SHA; it calls {job.uses!r}. Repointing it is exactly the "
        "repurposing its allowlist entry exists to prevent."
    )
    raw = workflow["jobs"][job_name]
    assert "secrets" not in raw, f"{workflow_file}:{job_name} must pass no secrets"
    assert not raw.get("permissions"), f"{workflow_file}:{job_name} must not widen permissions"


def test_the_provider_linkage_guard_job_calls_the_pinned_lib_guard_with_no_secrets() -> None:
    _assert_tree_only_lib_guard("provider-linkage-guard.yml", "guard", "provider-linkage-guard.yml")


def test_the_claude_md_guard_job_calls_the_pinned_lib_guard_with_no_secrets() -> None:
    _assert_tree_only_lib_guard("claude-md-guard.yml", "claude-md-untracked", "claude-md-guard.yml")


def test_the_job_model_accepts_both_legal_needs_forms() -> None:
    """`needs: build` and `needs: [build]` are both legal GitHub syntax."""
    assert Job.model_validate({"needs": "build"}).needs == ["build"]
    assert Job.model_validate({"needs": ["build", "test"]}).needs == ["build", "test"]
    assert Job.model_validate({}).needs == []


def _lockstep_pr_job() -> Job:
    return Workflow.load(WORKFLOW_DIR / "dispatch-lockstep.yml").jobs[
        "crucible-dispatch-lockstep-pr"
    ]


def test_the_lockstep_pr_job_checks_out_no_pr_head_and_executes_no_pr_supplied_code() -> None:
    """This job runs on a pull request event with a live AWS credential. It is safe only because it
    neither checks out the head nor runs anything the pull request supplies.
    """
    job = _lockstep_pr_job()
    for step in job.steps:
        with_block = step.get("with") or {}
        ref = str(with_block.get("ref", ""))
        assert "pull_request" not in ref, (
            "a step checks out a PR-derived ref -- this job may only check "
            "out the implicit default (pull_request_target's base ref) or "
            "another trusted repository's own main branch"
        )
        body = step.get("run", "")
        assert "uv run" not in body and "pip install -e" not in body, (
            "a step executes tree-derived code -- this job must never run "
            "anything beyond the fixed pytest invocation against "
            "nous-ergon-ops main"
        )


def test_the_lockstep_pr_job_self_checkout_takes_the_implicit_base_ref() -> None:
    job = _lockstep_pr_job()
    self_checkouts = [
        step
        for step in job.steps
        if step.get("uses", "").startswith("actions/checkout@")
        and "repository" not in (step.get("with") or {})
    ]
    assert len(self_checkouts) == 1, self_checkouts
    assert "ref" not in (self_checkouts[0].get("with") or {}), (
        "the self-checkout must take the implicit default ref, not an explicit one"
    )


def test_the_lockstep_pr_job_fetches_components_yaml_as_data_not_via_checkout() -> None:
    job = _lockstep_pr_job()
    fetch_steps = [s for s in job.steps if "crucible/components.yaml" in s.get("run", "")]
    assert len(fetch_steps) == 1, fetch_steps
    body = fetch_steps[0]["run"]
    assert "repos/nousergon/crucible/contents/crucible/components.yaml" in body, body
    assert "base64 -d > crucible/components.yaml" in body, (
        "the fetched content must be decoded straight to a file, never piped "
        "into a shell or an interpreter"
    )
    for forbidden in ("| bash", "| sh", "| python", "eval "):
        assert forbidden not in body, forbidden


def test_the_lockstep_pr_job_fetches_keys_py_as_data_not_via_checkout() -> None:
    """The pull request's `crucible/keys.py` is only parsed. It is never imported, piped or
    executed.
    """
    job = _lockstep_pr_job()
    fetch_steps = [s for s in job.steps if "crucible/keys.py" in s.get("run", "")]
    assert len(fetch_steps) == 1, fetch_steps
    body = fetch_steps[0]["run"]
    assert "repos/nousergon/crucible/contents/crucible/keys.py" in body, body
    assert "base64 -d > crucible/keys.py" in body, (
        "the fetched keys.py must be decoded straight to a file, never piped "
        "into a shell or an interpreter"
    )
    for forbidden in ("| bash", "| sh", "| python", "eval ", "import crucible"):
        assert forbidden not in body, forbidden


@pytest.mark.parametrize(
    "job_name", ["crucible-dispatch-lockstep", "crucible-dispatch-lockstep-pr"]
)
def test_both_lockstep_jobs_run_the_store_prefix_grant_guard(job_name: str) -> None:
    """A new store prefix without a grant fails with AccessDenied on its first real job. Both paths
    must run the ops test module itself, not a copy of its extractor.
    """
    job = Workflow.load(WORKFLOW_DIR / "dispatch-lockstep.yml").jobs[job_name]
    guard_steps = [
        s
        for s in job.steps
        if "tests/crossrepo/test_crucible_store_prefix_grants.py" in s.get("run", "")
    ]
    assert len(guard_steps) == 1, guard_steps
    step = guard_steps[0]
    assert "cd nous-ergon-ops-checkout" in step["run"], step["run"]
    assert "pytest" in step["run"], step["run"]
    assert step.get("env", {}).get("CRUCIBLE_ROOT") == "${{ github.workspace }}", step


def test_the_lockstep_pr_job_mints_a_token_narrowed_to_nous_ergon_ops() -> None:
    job = _lockstep_pr_job()
    mint_steps = [s for s in job.steps if "installation_token(" in s.get("run", "")]
    assert len(mint_steps) == 1, mint_steps
    assert "repositories=['nous-ergon-ops']" in mint_steps[0]["run"], mint_steps[0]["run"]


def test_the_lockstep_pr_job_and_the_push_job_never_both_run() -> None:
    workflow = Workflow.load(WORKFLOW_DIR / "dispatch-lockstep.yml")
    push_job = workflow.jobs["crucible-dispatch-lockstep"]
    pr_job = workflow.jobs["crucible-dispatch-lockstep-pr"]
    assert push_job.condition.strip() in _exclusions_for(frozenset({"pull_request_target"}))
    assert pr_job.condition.strip() == "github.event_name == 'pull_request_target'"


# ---------------------------------------------------------------------------
# The tests above prove that the pull request job is safe. The tests below prove that it grades the
# pull request's tree and not main's. They run the two real fetch steps under bash against a fake
# `gh api` whose head tree differs from the base tree on disk, then check the files produced.


def _pr_job_step(name: str) -> str:
    job = Workflow.load(WORKFLOW_DIR / "dispatch-lockstep.yml").jobs[
        "crucible-dispatch-lockstep-pr"
    ]
    matches = [s["run"] for s in job.steps if s.get("name") == name and "run" in s]
    assert len(matches) == 1, f"expected exactly one {name!r} step, found {len(matches)}"
    return matches[0]


_FAKE_GH_CONTENTS_API = r"""#!/usr/bin/env bash
set -euo pipefail
if [ "$1" != "api" ]; then
  echo "unhandled fake gh invocation (not 'api'): $*" >&2
  exit 99
fi
shift
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    --jq) shift 2 ;;
    *) if [ -z "$url" ]; then url="$1"; fi; shift ;;
  esac
done
case "$url" in
  repos/nousergon/crucible/contents/crucible/components.yaml\?ref=*)
    cat "$FAKE_COMPONENTS_B64" ;;
  repos/nousergon/crucible/contents/crucible/keys.py\?ref=*)
    cat "$FAKE_KEYS_B64" ;;
  repos/nousergon/crucible/contents/.github/workflows\?ref=*)
    cat "$FAKE_LISTING" ;;
  repos/nousergon/crucible/contents/.github/workflows/*\?ref=*)
    rest="${url#repos/nousergon/crucible/contents/.github/workflows/}"
    name="${rest%%\?*}"
    fixture="$FAKE_WORKFLOWS_DIR/${name}.b64"
    if [ ! -f "$fixture" ]; then
      echo "unhandled fake gh endpoint (no fixture for ${name}): $url" >&2
      exit 99
    fi
    cat "$fixture" ;;
  *) echo "unhandled fake gh endpoint: $url" >&2; exit 99 ;;
esac
"""


def _b64(text: str) -> str:
    import base64

    return base64.b64encode(text.encode()).decode()


def _run_pr_job_data_fetch(
    tmp_path: pathlib.Path,
    *,
    base_workflows: dict[str, str],
    base_components: str,
    head_workflows: dict[str, str],
    head_components: str,
) -> subprocess.CompletedProcess:
    """Seed `tmp_path` as a base-ref checkout, then run the two real fetch steps against a fake
    Contents API that serves the head fixture. Returns the last step's `CompletedProcess`.
    """
    (tmp_path / "crucible").mkdir()
    (tmp_path / "crucible" / "components.yaml").write_text(base_components)
    workflows_dir = tmp_path / ".github" / "workflows"
    workflows_dir.mkdir(parents=True)
    for name, content in base_workflows.items():
        (workflows_dir / name).write_text(content)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(_FAKE_GH_CONTENTS_API)
    (bin_dir / "gh").chmod(0o755)

    fixtures_dir = tmp_path / "_fixtures"
    fixtures_dir.mkdir()
    components_fixture = fixtures_dir / "components.b64"
    components_fixture.write_text(_b64(head_components))
    listing_fixture = fixtures_dir / "listing.txt"
    listing_fixture.write_text("\n".join(sorted(head_workflows)) + "\n")
    workflows_fixture_dir = fixtures_dir / "workflows"
    workflows_fixture_dir.mkdir()
    for name, content in head_workflows.items():
        (workflows_fixture_dir / f"{name}.b64").write_text(_b64(content))

    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "GH_TOKEN": "fake-token",
        "HEAD_SHA": "d" * 40,
        "FAKE_COMPONENTS_B64": str(components_fixture),
        "FAKE_LISTING": str(listing_fixture),
        "FAKE_WORKFLOWS_DIR": str(workflows_fixture_dir),
    }
    result = None
    for step_name in (
        "Fetch the PR's components.yaml as data",
        "Mirror the PR's .github/workflows as data",
    ):
        result = subprocess.run(
            ["bash", "-c", _pr_job_step(step_name)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 0, (
            f"{step_name!r} exited {result.returncode}. "
            f"stdout={result.stdout!r} stderr={result.stderr!r}"
        )
    assert result is not None
    return result


def test_the_lockstep_pr_job_grades_the_prs_keys_py_not_mains(tmp_path: pathlib.Path) -> None:
    """Grading main's copy would pass a new store prefix on the pull request and fail only after
    merge.
    """
    base_keys = 'def run_key(job):\n    return f"runs/{job}/run.json"\n'
    head_keys = base_keys + (
        '\n\ndef ungranted_key(day):\n    return f"brand_new_prefix/{day}.json"\n'
    )
    (tmp_path / "crucible").mkdir()
    (tmp_path / "crucible" / "keys.py").write_text(base_keys)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(_FAKE_GH_CONTENTS_API)
    (bin_dir / "gh").chmod(0o755)
    keys_fixture = tmp_path / "keys.b64"
    keys_fixture.write_text(_b64(head_keys))
    result = subprocess.run(
        ["bash", "-c", _pr_job_step("Fetch the PR's keys.py as data")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "GH_TOKEN": "fake-token",
            "HEAD_SHA": "d" * 40,
            "FAKE_KEYS_B64": str(keys_fixture),
        },
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    graded = (tmp_path / "crucible" / "keys.py").read_text()
    assert graded == head_keys, "the guard must grade the PR's keys.py, not main's"
    assert 'f"brand_new_prefix/' in graded


_BASE_BOARD_YML = "name: Board\non:\n  workflow_dispatch:\n"
_HEAD_NEW_CRON_YML = "name: Integration Nightly\non:\n  schedule:\n    - cron: '0 6 * * *'\n"
_BASE_COMPONENTS = "components:\n  board:\n    dispatch: scheduler\n"


def test_the_lockstep_pr_job_mirrors_the_prs_tree_not_the_base_tree(
    tmp_path: pathlib.Path,
) -> None:
    """An added workflow appears, a deleted one does not survive, an unrelated one is unchanged, and
    `components.yaml` is the pull request's.
    """
    head_components = _BASE_COMPONENTS + (
        "  integration_nightly:\n"
        "    dispatch: github-actions\n"
        "    dispatch_workflow: integration-nightly.yml\n"
    )
    _run_pr_job_data_fetch(
        tmp_path,
        base_workflows={
            "board.yml": _BASE_BOARD_YML,
            "stale-cron.yml": "name: Stale\non:\n  schedule:\n    - cron: '0 0 * * *'\n",
        },
        base_components=_BASE_COMPONENTS,
        head_workflows={
            "board.yml": _BASE_BOARD_YML,  # unrelated — must survive unchanged
            "integration-nightly.yml": _HEAD_NEW_CRON_YML,  # added by the PR
            # stale-cron.yml omitted: the PR deleted it
        },
        head_components=head_components,
    )
    workflows_dir = tmp_path / ".github" / "workflows"
    assert (workflows_dir / "board.yml").read_text() == _BASE_BOARD_YML, (
        "an unrelated workflow must pass through the mirror unchanged"
    )
    assert (workflows_dir / "integration-nightly.yml").read_text() == _HEAD_NEW_CRON_YML, (
        "a workflow the PR adds must be present with the PR's own content, not absent "
        "the way a base-tree read would leave it"
    )
    assert not (workflows_dir / "stale-cron.yml").exists(), (
        "a workflow the PR deletes must not survive as base-tree leftover — leaving it "
        "would keep the guard failing over a file the PR already removed"
    )
    assert (tmp_path / "crucible" / "components.yaml").read_text() == head_components, (
        "components.yaml must be the PR's content, not main's — the other half of the "
        "same-commit-pair fix"
    )


@pytest.mark.parametrize(
    "declares_the_row,expect_named",
    [
        pytest.param(True, True, id="with-registry-row"),
        pytest.param(False, False, id="without-registry-row"),
    ],
)
def test_the_mirrored_tree_grades_a_new_cron_workflow_both_directions(
    tmp_path: pathlib.Path, declares_the_row: bool, expect_named: bool
) -> None:
    """A new cron workflow passes with its `components.yaml` row and fails without it.

    If the workflow were read from the base tree, the check would pass whether or not the row
    exists. The predicate is a minimal copy of the one in nous-ergon-ops'
    `tests/crossrepo/test_crucible_dispatch_lockstep.py`, so this test needs no checkout of that
    repository.
    """
    head_components = _BASE_COMPONENTS
    if declares_the_row:
        head_components += (
            "  integration_nightly:\n"
            "    dispatch: github-actions\n"
            "    dispatch_workflow: integration-nightly.yml\n"
        )
    _run_pr_job_data_fetch(
        tmp_path,
        base_workflows={"board.yml": _BASE_BOARD_YML},
        base_components=_BASE_COMPONENTS,
        head_workflows={
            "board.yml": _BASE_BOARD_YML,
            "integration-nightly.yml": _HEAD_NEW_CRON_YML,
        },
        head_components=head_components,
    )

    workflows_dir = tmp_path / ".github" / "workflows"
    cron_workflows = set()
    for path in workflows_dir.iterdir():
        parsed = yaml.safe_load(path.read_text())
        triggers = parsed.get(True, parsed.get("on"))
        if isinstance(triggers, dict) and triggers.get("schedule"):
            cron_workflows.add(path.name)
    assert cron_workflows == {"integration-nightly.yml"}, (
        "sanity: the mirrored tree must actually carry the new cron, or this test "
        "proves nothing about the row"
    )

    components = yaml.safe_load((tmp_path / "crucible" / "components.yaml").read_text())
    named = {
        row.get("dispatch_workflow")
        for row in components["components"].values()
        if row.get("dispatch") == "github-actions"
    }
    undeclared = cron_workflows - named
    is_named = "integration-nightly.yml" not in undeclared
    assert is_named == expect_named, (
        f"declares_the_row={declares_the_row}: expected "
        f"'integration-nightly.yml' named={expect_named}, got {is_named} "
        f"(named={named}, undeclared={undeclared})"
    )


# ---------------------------------------------------------------------------
# The workflow that records an adversarial review.
#
# These tests cover its shape, its step order, and that its shell reaches `crucible/review.py`. The
# independence comparison itself is tested in `tests/test_review.py`.
# ---------------------------------------------------------------------------

RECORD_WORKFLOW = WORKFLOW_DIR / "adversarial-review-record.yml"


def _record() -> Workflow:
    return Workflow.load(RECORD_WORKFLOW)


def _record_job() -> Job:
    return _record().jobs["record-verdict"]


def _record_steps() -> list[str]:
    return [step["run"] for step in _record_job().steps if "run" in step]


def _record_step(name_fragment: str) -> str:
    """One step's `run:` body, selected by name, because an index moves when a step is inserted."""
    matches = [
        step["run"]
        for step in _record_job().steps
        if name_fragment.lower() in step.get("name", "").lower() and "run" in step
    ]
    assert len(matches) == 1, f"{name_fragment!r} matched {len(matches)} steps, expected 1"
    return matches[0]


def test_no_workflow_posts_a_check_run_or_a_commit_status() -> None:
    """A review is recorded, never made a blocking check, in any workflow.

    A job skipped by `if:` still posts a check-run that counts as success, so a required check
    could turn an unreviewed pull request green.
    """
    for path in WORKFLOWS:
        workflow = Workflow.load(path)
        for name, job in workflow.jobs.items():
            granted = job.model_extra.get("permissions") or {}
            assert "checks" not in granted, f"{path.name}:{name}"
            assert "statuses" not in granted, f"{path.name}:{name}"
            for step in job.steps:
                body = step.get("run", "")
                assert "/check-runs" not in body, f"{path.name}:{name}"
                assert "/statuses/" not in body, f"{path.name}:{name}"


def test_the_recording_workflow_never_runs_on_a_pull_request() -> None:
    """A `pull_request` trigger would put a red check on every unreviewed pull request, which is a
    normal state.
    """
    assert _record().events == {"workflow_dispatch"}


def test_the_recording_job_carries_no_if_condition() -> None:
    """An `if:` here would mean that a second trigger was added, and a skipped job counts as
    success.
    """
    assert _record_job().condition == ""


def test_the_dispatch_has_no_author_input() -> None:
    """The authors come from the commits, never from the session asking to be passed."""
    inputs = _record().triggers["workflow_dispatch"]["inputs"]
    assert "author" not in inputs
    assert "reviewer" in inputs


def test_the_dispatch_requires_head_sha() -> None:
    """The reviewer supplies the reviewed sha, so a later push cannot receive the verdict."""
    inputs = _record().triggers["workflow_dispatch"]["inputs"]
    assert inputs.get("head_sha", {}).get("required") is True


def test_the_head_sha_mismatch_guard_runs_before_the_draft_check() -> None:
    """A stale sha is refused before the step does any other work."""
    script = _record_step("refuse a self-review")
    assert script.index('"$HEAD_SHA" != "$live_sha"') < script.index('"$is_draft" = "True"')


def test_the_workflow_calls_crucible_review_rather_than_reimplementing_it() -> None:
    """The gate clause imports the same module, so producer and consumer cannot drift apart."""
    script = "\n".join(_record_steps())
    assert "python -m crucible.review check" in script
    # Filing is a registered job, so it writes a run manifest. The `check` half stays on
    # `python -m crucible.review` because it writes nothing and runs before the credential step.
    assert "crucible review.record" in script
    assert "python -m crucible.review record" not in script


def test_the_self_review_refusal_runs_before_any_credential_is_issued() -> None:
    """A session that may not record a verdict must not hold a token that could write one."""
    steps = _record_job().steps
    checked = next(i for i, s in enumerate(steps) if "crucible.review check" in s.get("run", ""))
    credentials = next(
        i for i, s in enumerate(steps) if "configure-aws-credentials" in s.get("uses", "")
    )
    assert checked < credentials


def test_the_dispatch_is_refused_off_main() -> None:
    """The review role trusts only main, so a dispatch from a branch would fail later with an opaque
    STS error. The guard is the first step, and its message names the remedy.
    """
    first = _record_job().steps[0]
    assert "github.ref != 'refs/heads/main'" in first.get("if", "")
    assert "--ref main" in first.get("run", "")
    # The cheap static half. `test_the_off_main_guard_actually_exits_non_zero` runs this body under
    # bash.
    assert "exit 1" in first.get("run", "")


def test_the_job_holds_no_write_permission_beyond_the_oidc_token() -> None:
    granted = _record_job().model_extra["permissions"]
    assert granted == {"contents": "read", "pull-requests": "read", "id-token": "write"}


def test_the_job_verifies_the_lockfile_before_installing() -> None:
    """`uv sync --frozen` does not compare the lockfile with pyproject.toml, so drift would be
    invisible.
    """
    script = "\n".join(_record_steps())
    assert "uv lock --check" in script
    assert script.index("uv lock --check") < script.index("uv sync --frozen")


def test_a_verdict_write_is_never_cancelled_by_an_in_flight_dispatch() -> None:
    """A durable verdict write should queue behind another verdict write,
    never be discarded mid-flight."""
    assert _record().model_extra["concurrency"]["cancel-in-progress"] is False


# `<workflow>:<job>` pairs that carry the "Repository variables are set" guard. Each guard is run
# under real bash: with the variables empty it must fail and name the `gh variable set` remedy, and
# with them set it must succeed.
#
# Keyed by job, because `gate-close.yml` has two AWS-touching jobs.
VARIABLE_GUARD_JOBS: dict[str, str] = {
    "board.yml:board": "board",
    "gate-close.yml:gate-publish": "gate-publish",
    "gate-close.yml:gate-close": "gate-close",
    "ci.yml:acceptance": "acceptance",
    "deploy.yml:release": "release",
    "morning-report.yml:report": "report",
    "adversarial-review-record.yml:record-verdict": "record-verdict",
}


def _variable_guard_run(workflow_file: str, job_name: str) -> str:
    workflow = Workflow.load(WORKFLOW_DIR / workflow_file)
    job = workflow.jobs[job_name]
    matches = [
        step["run"]
        for step in job.steps
        if step.get("name") == "Repository variables are set" and "run" in step
    ]
    assert len(matches) == 1, (
        f"{workflow_file}:{job_name} — expected exactly one "
        f"'Repository variables are set' step, found {len(matches)}"
    )
    return matches[0]


def test_deploy_smoke_gate_installs_and_imports_the_arcticdb_extra() -> None:
    """A release smoked without the `[arcticdb]` extra can pass and then fail on its first real job.

    The build job records every extra that pyproject.toml declares on release.json. The
    install-proof step installs from that record offline and imports the modules before the smoke
    runs.
    """
    workflow = Workflow.load(WORKFLOW_DIR / "deploy.yml")
    build = next(
        s for s in workflow.jobs["build"].steps if "crucible.wheelhouse" in s.get("run", "")
    )
    assert "tomllib" in build["run"] and "optional-dependencies" in build["run"], (
        "the extra names must be read out of pyproject.toml's own "
        "[project.optional-dependencies], not hardcoded in the workflow"
    )
    assert "[arcticdb]" not in build["run"]
    steps = workflow.jobs["release"].steps
    proof = next(s for s in steps if "pip install" in s.get("run", ""))
    script = proof["run"]
    assert '["extras"]' in script, "the proof installs the extras the release RECORDS"
    assert "[arcticdb]" not in script
    assert "nousergon_lib.arcticdb, arcticdb" in script, (
        "the proof must actually import the module the data layer needs"
    )
    smoke = next(i for i, s in enumerate(steps) if "crucible smoke" in s.get("run", ""))
    assert steps.index(proof) < smoke, (
        "the extras must be proven before the smoke that gates the flip runs"
    )


def test_every_variable_guard_job_still_exists() -> None:
    """A renamed job would leave a stale entry whose guard is no longer run."""
    for label, job_name in VARIABLE_GUARD_JOBS.items():
        workflow_file = label.split(":", 1)[0]
        workflow = Workflow.load(WORKFLOW_DIR / workflow_file)
        assert job_name in workflow.jobs, f"{label} no longer exists"


@pytest.mark.parametrize("label,job_name", sorted(VARIABLE_GUARD_JOBS.items()))
def test_the_variable_guard_actually_exits_non_zero_when_unset(
    tmp_path: pathlib.Path, label: str, job_name: str
) -> None:
    workflow_file = label.split(":", 1)[0]
    script = _variable_guard_run(workflow_file, job_name)
    env = {"PATH": "/usr/bin:/bin", "AWS_ACCOUNT_ID": "", "STORE_URI": ""}
    result = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, env=env
    )
    assert result.returncode != 0, (
        f"{label} 'Repository variables are set' step exited "
        f"0 with both variables unset. stdout={result.stdout!r}"
    )
    assert "gh variable set" in result.stdout, result.stdout


@pytest.mark.parametrize("label,job_name", sorted(VARIABLE_GUARD_JOBS.items()))
def test_the_variable_guard_passes_when_both_variables_are_set(
    tmp_path: pathlib.Path, label: str, job_name: str
) -> None:
    workflow_file = label.split(":", 1)[0]
    script = _variable_guard_run(workflow_file, job_name)
    env = {
        "PATH": "/usr/bin:/bin",
        "AWS_ACCOUNT_ID": "111111111111",
        "STORE_URI": "s3://fake-bucket/prefix",
        # Only ci.yml:acceptance reads this one. The other guards ignore it.
        "CFN_TEMPLATE_BUCKET": "fake-cfn-bucket",
    }
    result = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, (
        f"{label} 'Repository variables are set' step failed "
        f"with both variables set. stdout={result.stdout!r} stderr={result.stderr!r}"
    )


def test_the_off_main_guard_actually_exits_non_zero(tmp_path: pathlib.Path) -> None:
    """Runs the guard, because a step can contain the string `exit 1` and still not fail."""
    first = _record_job().steps[0]
    # GitHub replaces `${{ github.ref }}` before bash sees the script, so the test does the same.
    script = first["run"].replace("${{ github.ref }}", "refs/heads/feat/some-branch")
    env = {"PATH": "/usr/bin:/bin"}
    result = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, env=env
    )
    assert result.returncode != 0, (
        f"off-main guard exited 0 for a dispatch off main. stdout={result.stdout!r}"
    )
    assert "dispatched from" in result.stdout


_FAKE_GH = """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\0' "$*" >> "$CALL_LOG"
if [ "$1" != "api" ]; then
  echo "unhandled fake gh invocation (not 'api'): $*" >&2
  exit 99
fi
shift
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    --paginate) shift ;;
    -X|--jq|-q|-f) shift 2 ;;
    *) if [ -z "$url" ]; then url="$1"; fi; shift ;;
  esac
done
# Routed on the URL, and anything unrecognised exits 99 rather than being
# answered by whichever branch happens to match. A stub that quietly answers an
# endpoint the script never really called proves nothing about the script;
# `test_the_fake_gh_stub_rejects_an_unrecognised_endpoint` holds that property.
case "$url" in
  */pulls/*/commits) cat "$FAKE_COMMITS" ;;
  */pulls/*) cat "$FAKE_PR" ;;
  *) echo "unhandled fake gh endpoint: $url" >&2; exit 99 ;;
esac
"""

_AUTHOR_SESSION = "session_01AuthorAAAAAAAA"
_REVIEWER_SESSION = "session_01ReviewerBBBBB"
_HEAD_SHA = "c" * 40
_COMMITS = [
    {
        "commit": {
            "message": (
                f"fix: a thing\n\nClaude-Session: https://claude.ai/code/{_AUTHOR_SESSION}\n"
            ),
            "author": {"email": "someone@example.invalid"},
            "committer": {"email": "someone@example.invalid"},
        },
        "author": {"login": "cipher813"},
        "committer": {"login": "cipher813"},
    }
]


class _StepResult(NamedTuple):
    result: subprocess.CompletedProcess
    calls: list[str]
    exported: str


def _run_step(
    tmp_path: pathlib.Path,
    script: str | list[str],
    overrides: dict[str, str],
    *,
    draft: bool = False,
) -> _StepResult:
    """Execute workflow steps' real `run:` bodies under bash, with `gh` stubbed.

    `uv` is stubbed to exec its argument, so the real `crucible.review` runs. Several steps run
    in order in one directory with `GITHUB_ENV` carried forward, so their handoffs are real. The
    run stops at the first non-zero exit, as GitHub would, and the last step's result is
    returned.
    """
    scripts = [script] if isinstance(script, str) else script
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(_FAKE_GH)
    (bin_dir / "gh").chmod(0o755)
    # The flags between `run` and the command are `uv`'s own, so the stub drops them.
    (bin_dir / "uv").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        '[ "$1" = "run" ] || exit 0\n'
        "shift\n"
        'while [ $# -gt 0 ] && [ "${1#-}" != "$1" ]; do shift; done\n'
        'exec "$@"\n'
    )
    (bin_dir / "uv").chmod(0o755)
    # The `crucible` console script that CI has.
    (bin_dir / "crucible").write_text(
        f'#!/usr/bin/env bash\nexec {sys.executable!r} -m crucible.cli "$@"\n'
    )
    (bin_dir / "crucible").chmod(0o755)
    # The workflow calls `python`, and a host may have only `python3`, so the harness supplies one
    # that points at the running interpreter.
    (bin_dir / "python").write_text(f'#!/usr/bin/env bash\nexec {sys.executable!r} "$@"\n')
    (bin_dir / "python").chmod(0o755)

    def _dump(name: str, payload: object) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    call_log = tmp_path / "call_log"
    call_log.write_text("")
    github_env = tmp_path / "github_env"
    github_env.write_text("")
    step_summary = tmp_path / "step_summary"
    step_summary.write_text("")

    root = pathlib.Path(__file__).resolve().parents[1]
    variables = {
        "PATH": f"{bin_dir}:{pathlib.Path(sys.executable).parent}:/usr/bin:/bin",
        "PYTHONPATH": str(root),
        "CALL_LOG": str(call_log),
        "GITHUB_ENV": str(github_env),
        "GITHUB_STEP_SUMMARY": str(step_summary),
        "FAKE_PR": _dump("pr.json.fixture", {"head": {"sha": _HEAD_SHA}, "draft": draft}),
        "FAKE_COMMITS": _dump("commits.json.fixture", _COMMITS),
        "GH_TOKEN": "fake-token",
        "REPO": "nousergon/crucible",
        "PR_NUM": "48",
        "REVIEWER": _REVIEWER_SESSION,
        "HEAD_SHA": _HEAD_SHA,
        "PHASE": "phase1",
        "VERDICT": "pass",
        "SUMMARY": "no findings against plan section 2",
        "STORE_URI": str(tmp_path / "store"),
    }
    variables.update(overrides)
    for body in scripts:
        result = subprocess.run(
            ["bash", "-c", body],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env=variables,
        )
        # Replayed from the file, so a step that stops exporting what the next one reads fails.
        for line in github_env.read_text().splitlines():
            if "=" in line:
                name, _, value = line.partition("=")
                variables[name] = value
        if result.returncode != 0:
            break
    return _StepResult(
        result,
        [c for c in call_log.read_text().split("\0") if c],
        github_env.read_text(),
    )


def _assert_step_refused_for_the_reason_under_test(step: _StepResult) -> None:
    """Fail when the step died before it reached the control under test.

    A missing interpreter or a shell error also exits non-zero. Every intended refusal prints an
    `::error::` line, so its absence means the guard never ran.
    """
    combined = step.result.stdout + step.result.stderr
    assert "::error::" in combined, (
        "the step exited without an `::error::`-marked message — it died "
        "before reaching the guard this test asserts on, not because the "
        f"guard refused it. stdout={step.result.stdout!r} "
        f"stderr={step.result.stderr!r}"
    )


def test_the_reached_its_subject_guard_actually_fires_on_a_dead_shell(
    tmp_path: pathlib.Path,
) -> None:
    """A step that dies in the shell before any `::error::` line must trip the helper."""
    step = _run_step(tmp_path, 'echo "no error marker here" >&2; exit 1', {})
    with pytest.raises(AssertionError, match="died before reaching the guard"):
        _assert_step_refused_for_the_reason_under_test(step)


def test_the_fake_gh_stub_rejects_an_unrecognised_endpoint(tmp_path: pathlib.Path) -> None:
    """A stub that answered any path would hide a step that calls the wrong endpoint."""
    step = _run_step(tmp_path, 'gh api "/repos/$REPO/bogus-endpoint"', {})
    assert step.result.returncode == 99, step.result.stdout


def test_the_authoring_session_cannot_record_a_verdict_on_its_own_change(
    tmp_path: pathlib.Path,
) -> None:
    """The one structural control this workflow exists for, executed through
    the real shell and the real module rather than read off the file."""
    step = _run_step(tmp_path, _record_step("refuse a self-review"), {"REVIEWER": _AUTHOR_SESSION})
    assert step.result.returncode != 0, step.result.stdout
    _assert_step_refused_for_the_reason_under_test(step)
    assert "independent of the author" in step.result.stderr


def test_free_text_is_not_accepted_as_a_reviewer_identity(tmp_path: pathlib.Path) -> None:
    step = _run_step(
        tmp_path, _record_step("refuse a self-review"), {"REVIEWER": "the reviewing agent"}
    )
    assert step.result.returncode != 0
    _assert_step_refused_for_the_reason_under_test(step)
    assert "not a Claude session id" in step.result.stderr


def test_a_verdict_is_refused_against_a_draft_pr(tmp_path: pathlib.Path) -> None:
    """The author is still editing a draft, and its verdict would count as soon as it is marked
    ready.
    """
    step = _run_step(tmp_path, _record_step("refuse a self-review"), {}, draft=True)
    assert step.result.returncode != 0
    _assert_step_refused_for_the_reason_under_test(step)
    assert "draft" in step.result.stdout.lower() + step.result.stderr.lower()


def test_a_verdict_is_refused_when_the_pr_moved_under_review(tmp_path: pathlib.Path) -> None:
    """A push between the review and the dispatch must not put the verdict on unreviewed code.
    `_HEAD_SHA` is the fake pull request's live head, and the dispatch names a different sha.
    """
    stale_sha = "d" * 40
    step = _run_step(tmp_path, _record_step("refuse a self-review"), {"HEAD_SHA": stale_sha})
    assert step.result.returncode != 0, step.result.stdout
    _assert_step_refused_for_the_reason_under_test(step)
    combined = step.result.stdout + step.result.stderr
    assert stale_sha in combined, combined
    assert _HEAD_SHA in combined, combined
    assert "re-review" in combined.lower(), combined
    assert "re-dispatch" in combined.lower(), combined


def test_an_independent_session_passes_the_check_and_exports_the_sha(
    tmp_path: pathlib.Path,
) -> None:
    """The check must not refuse everyone. It also exports `REVIEW_SHA`, which the filing step
    reads.
    """
    step = _run_step(tmp_path, _record_step("refuse a self-review"), {})
    assert step.result.returncode == 0, step.result.stderr
    assert f"REVIEW_SHA={_HEAD_SHA}" in step.exported


def test_the_filing_step_writes_the_artifact_the_gate_clause_reads(
    tmp_path: pathlib.Path,
) -> None:
    """Runs the filing step end to end into a real store."""
    step = _run_step(
        tmp_path,
        [_record_step("refuse a self-review"), _record_step("File the review artifact")],
        {},
    )
    assert step.result.returncode == 0, step.result.stdout + step.result.stderr
    store = LocalStore(tmp_path / "store")
    filed = sorted(store.list_keys("reviews/"))
    assert len(filed) == 1, filed
    assert filed[0].startswith("reviews/phase1/")
    assert filed[0].endswith(f"/{_REVIEWER_SESSION.lower()}/pass.json")
    # The run that filed the verdict also filed a manifest that names it.
    manifests = sorted(store.list_keys("runs/review.record/"))
    assert len(manifests) == 1, manifests
    manifest = json.loads(store.get_bytes(manifests[0]))
    assert manifest["status"] == "ok"
    assert [row["key"] for row in manifest["outputs"]] == filed


def test_the_filing_step_records_a_fail_under_its_own_key(tmp_path: pathlib.Path) -> None:
    """Recording a later pass must not erase a reviewer's earlier fail."""
    _run_step(
        tmp_path,
        [_record_step("refuse a self-review"), _record_step("File the review artifact")],
        {"VERDICT": "fail"},
    )
    filed = sorted(LocalStore(tmp_path / "store").list_keys("reviews/"))
    assert filed and filed[0].endswith("/fail.json"), filed


def test_the_pr_reachable_ci_test_job_holds_no_cloud_credential() -> None:
    """`ci.yml:test` runs the tree-only acceptance reading on every pull request, which is allowed
    only while it cannot reach AWS. `id-token` or any write would make it a live-state check.
    """
    job = Workflow.load(WORKFLOW_DIR / "ci.yml").jobs["test"]
    granted = job.model_extra.get("permissions")
    assert granted == {"contents": "read"}, (
        f"ci.yml:test now holds permissions {granted!r}. It runs the acceptance "
        "clauses on pull_request under `--tree-only`, which is only sound while "
        "the job holds no credential (no `id-token`). Move any credentialed step "
        "to the push-only `acceptance` job instead."
    )
    runs = "\n".join(str(step.get("run", "")) for step in job.steps)
    assert "--tree-only" in runs, (
        "ci.yml:test no longer grades the acceptance reading with --tree-only; "
        "a tree-only MET clause can again regress with every PR check green."
    )
    uses = [str(step.get("uses", "")) for step in job.steps]
    assert not any("configure-aws-credentials" in u for u in uses), (
        "ci.yml:test configures AWS credentials; the tree-only reading's "
        "tolerance for UNMEASURABLE clauses assumes it cannot."
    )
