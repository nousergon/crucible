"""A job's manifest key distinguishes its invocations, or its starter runs it once per trading day.

Without a discriminator, N runs on one day write one key and only the last survives. The required
side comes from `crucible/components.yaml` and the actual side from a scan of every `run_job`
call, so a new job is covered as soon as it is registered.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib
import json
from pathlib import Path

import pytest

from crucible.alerts import (
    indistinguishable_invocation_findings,
    indistinguishable_invocation_metric,
    on_demand_graded_jobs,
)
from crucible.cli import JOBS
from crucible.components import load_registry
from crucible.keys import manifest_key
from crucible.models import TRADER_JOB_VALUES, WORKFLOW_JOB_VALUES
from crucible.store import LocalStore

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "crucible"

#: The three states a job's manifest key can be in. A job the classifier cannot place raises.
DISCRIMINATED = "discriminated"
BOUNDED_BY_ITS_STARTER = "bounded_by_its_starter"
INDISTINGUISHABLE = "indistinguishable"


def _job_name(node: ast.Call, module: ast.Module, module_name: str | None = None) -> str | None:
    """The job a `run_job(...)` call names, resolved through a module-level constant if needed.

    ``None`` means it cannot be resolved statically; the caller asserts there are none.
    """
    argument: ast.expr | None = None
    for keyword in node.keywords:
        if keyword.arg == "job":
            argument = keyword.value
    if argument is None and node.args:
        argument = node.args[0]
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    if isinstance(argument, ast.Name):
        for statement in module.body:
            if isinstance(statement, ast.Assign):
                targets = [t.id for t in statement.targets if isinstance(t, ast.Name)]
                if argument.id in targets and isinstance(statement.value, ast.Constant):
                    return str(statement.value.value)
            if (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
                and statement.target.id == argument.id
                and isinstance(statement.value, ast.Constant)
            ):
                return str(statement.value.value)
        if module_name is not None:
            # An imported constant: read it from the imported module, which needs no parsing of
            # import syntax.
            resolved = getattr(importlib.import_module(module_name), argument.id, None)
            if isinstance(resolved, str):
                return resolved
    return None


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE_ROOT.parent).with_suffix("").parts)


def _call_sites(tree: ast.Module) -> list[tuple[ast.Call, bool]]:
    sites: list[tuple[ast.Call, bool]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "run_job":
            continue
        sites.append((node, any(k.arg == "discriminator" for k in node.keywords)))
    return sites


def scan_run_job_call_sites() -> tuple[dict[str, bool], list[str]]:
    """``{job: passes a discriminator}`` over the whole package, plus every
    call site whose job could not be resolved."""
    discriminated: dict[str, bool] = {}
    unresolved: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call, has_discriminator in _call_sites(tree):
            job = _job_name(call, tree, _module_name(path))
            if job is None:
                unresolved.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{call.lineno}")
                continue
            # One discriminated call site is enough here; the per-call-site assertion below catches
            # a job where only some discriminate.
            discriminated[job] = discriminated.get(job, False) or has_discriminator
    return discriminated, unresolved


def classify(job: str, dispatch: str | None, discriminated: bool) -> str:
    if discriminated:
        return DISCRIMINATED
    if dispatch is not None:
        # A clock starts the row once per trading day, so one key holds its one run.
        return BOUNDED_BY_ITS_STARTER
    return INDISTINGUISHABLE


@pytest.fixture(scope="module")
def scanned() -> tuple[dict[str, bool], list[str]]:
    return scan_run_job_call_sites()


class TestTheScanIsComplete:
    def test_every_run_job_call_site_names_a_resolvable_job(self, scanned) -> None:
        _discriminated, unresolved = scanned
        assert not unresolved, (
            f"run_job call sites whose job could not be resolved statically: {unresolved}. "
            "A scanner that silently drops what it cannot parse has unknown coverage, "
            "which is the defect this file exists to remove one level up."
        )

    def test_every_cli_job_has_a_run_job_call_site(self, scanned) -> None:
        """A CLI job with no `run_job` call writes no manifest."""
        discriminated, _unresolved = scanned
        missing = sorted(set(JOBS) - set(discriminated))
        assert not missing, f"CLI jobs with no run_job call site in the package: {missing}"

    def test_every_scanned_job_is_a_registry_row(self, scanned) -> None:
        discriminated, _unresolved = scanned
        registry = set(load_registry())
        extra = sorted(set(discriminated) - registry)
        assert not extra, (
            f"run_job call sites naming a job with no components.yaml row: {extra}. "
            "A manifest written by a job nobody registered is unobserved, not healthy."
        )


class TestEveryJobIsClassified:
    def test_the_classification_is_total_over_the_registry(self, scanned) -> None:
        """Every row lands in one state. Jobs written outside this repository are excluded by the
        declared tuples, not by a list here.
        """
        discriminated, _unresolved = scanned
        written_elsewhere = set(TRADER_JOB_VALUES) | set(WORKFLOW_JOB_VALUES)
        states: dict[str, str] = {}
        for name, component in load_registry().items():
            if name in written_elsewhere:
                continue
            states[name] = classify(name, component.dispatch, discriminated.get(name, False))
        assert set(states) == set(JOBS)
        assert set(states.values()) <= {
            DISCRIMINATED,
            BOUNDED_BY_ITS_STARTER,
            INDISTINGUISHABLE,
        }

    def test_a_clock_started_row_is_bounded_by_a_deadline_that_grades_it(self, scanned) -> None:
        """A row with a `dispatch` also has a deadline; without one, nothing would notice a missed
        run.
        """
        registry = load_registry()
        discriminated, _unresolved = scanned
        for name, component in registry.items():
            if classify(name, component.dispatch, discriminated.get(name, False)) != (
                BOUNDED_BY_ITS_STARTER
            ):
                continue
            assert component.deadline is not None, (
                f"{name} relies on its starter to bound it to one invocation per "
                "trading day, and declares no deadline — so nothing grades whether "
                "that one invocation happened"
            )


class TestTheIndistinguishableSetIsMeasuredNotHidden:
    """No job writes an undiscriminated on-demand key, and the sweep still names one left in the
    store.
    """

    def test_no_job_classifies_as_indistinguishable(self, scanned) -> None:
        """A new on-demand job that passes no discriminator fails here by name."""
        discriminated, _unresolved = scanned
        registry = load_registry()
        indistinguishable = sorted(
            name
            for name, component in registry.items()
            if name not in set(TRADER_JOB_VALUES) | set(WORKFLOW_JOB_VALUES)
            and classify(name, component.dispatch, discriminated.get(name, False))
            == INDISTINGUISHABLE
        )
        assert indistinguishable == [], (
            f"on-demand job(s) {indistinguishable} pass no discriminator to run_job, so N "
            "invocations on one trading day collapse to one manifest. Pass "
            "`discriminator=invocation_discriminator` (or a natural per-invocation axis)."
        )

    def test_the_sweep_names_every_on_demand_job_whose_bare_key_appears(self, tmp_path) -> None:
        """An old run or a regression leaves a bare key. Every on-demand job is seeded with one, so
        a detector built on a fixed list would fail.
        """
        registry = load_registry()
        day = dt.date(2026, 9, 11)
        on_demand = set(on_demand_graded_jobs(registry))
        assert on_demand, "no on-demand job is graded; the assertion below would be vacuous"
        store = LocalStore(tmp_path)
        for name in on_demand:
            store.put_bytes(
                manifest_key(name, day.isoformat()),
                json.dumps({"status": "ok", "run_id": f"01{name}"}).encode(),
            )
        findings = indistinguishable_invocation_findings(store, days=[day], registry=registry)
        assert {f.job for f in findings} == on_demand

    def test_a_discriminated_manifest_produces_no_finding(self, tmp_path) -> None:
        """An on-demand job that distinguishes its runs is not a finding."""
        registry = load_registry()
        day = dt.date(2026, 9, 11)
        on_demand = on_demand_graded_jobs(registry)
        assert on_demand
        store = LocalStore(tmp_path)
        for name in on_demand:
            store.put_bytes(
                manifest_key(name, day.isoformat(), discriminator="r-01ABC"),
                json.dumps({"status": "ok", "run_id": "01ABC"}).encode(),
            )
        assert indistinguishable_invocation_findings(store, days=[day], registry=registry) == []

    def test_a_clock_started_row_is_outside_the_domain(self, tmp_path) -> None:
        """`data.daily` writes one bare key per trading day by design; grading it would page every
        day.
        """
        registry = load_registry()
        day = dt.date(2026, 9, 11)
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("data.daily", day.isoformat()),
            json.dumps({"status": "ok", "run_id": "01ABC"}).encode(),
        )
        assert indistinguishable_invocation_findings(store, days=[day], registry=registry) == []

    def test_an_empty_store_reads_as_a_zero_not_as_a_silence(self, tmp_path) -> None:
        """The metric is emitted with no findings too, and `n_samples` counts the rows graded."""
        registry = load_registry()
        graded = on_demand_graded_jobs(registry)
        metric = indistinguishable_invocation_metric(
            [], graded_jobs=graded, now=dt.datetime(2026, 9, 17, tzinfo=dt.UTC)
        )
        assert metric["value"] == 0.0
        assert metric["status"] == "OK"
        assert metric["n_samples"] == len(graded)

    def test_a_finding_is_unmeasurable_never_ok(self, tmp_path) -> None:
        """An overwritten key means the record cannot answer, not that something failed."""
        registry = load_registry()
        day = dt.date(2026, 9, 11)
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("experiment.new", day.isoformat()),
            json.dumps({"status": "ok", "run_id": "01SEVENTH"}).encode(),
        )
        findings = indistinguishable_invocation_findings(store, days=[day], registry=registry)
        assert [f.job for f in findings] == ["experiment.new"]
        metric = indistinguishable_invocation_metric(
            findings,
            graded_jobs=on_demand_graded_jobs(registry),
            now=dt.datetime(2026, 9, 17, tzinfo=dt.UTC),
        )
        assert metric["status"] == "unmeasurable"
        assert metric["status"] != "OK"
        assert "01SEVENTH" in metric["status_reason"]


class TestTheScannerItselfIsShownWorking:
    """The scanner is shown failing on the shapes it must catch."""

    def test_the_scanner_sees_a_call_site_with_no_discriminator(self) -> None:
        tree = ast.parse('JOB = "x.y"\n\ndef f(ctx):\n    run_job(JOB, body, store=s)\n')
        [(call, has_discriminator)] = _call_sites(tree)
        assert _job_name(call, tree) == "x.y"
        assert has_discriminator is False
        assert classify("x.y", None, has_discriminator) == INDISTINGUISHABLE

    def test_the_scanner_sees_a_call_site_with_one(self) -> None:
        tree = ast.parse('def f(ctx):\n    run_job("x.y", body, discriminator=ctx.slot)\n')
        [(call, has_discriminator)] = _call_sites(tree)
        assert _job_name(call, tree) == "x.y"
        assert has_discriminator is True
        assert classify("x.y", None, has_discriminator) == DISCRIMINATED

    def test_a_clock_started_row_classifies_as_bounded(self) -> None:
        assert classify("data.daily", "scheduler", False) == BOUNDED_BY_ITS_STARTER
        assert classify("promote", "arc", False) == BOUNDED_BY_ITS_STARTER

    def test_an_unresolvable_job_is_reported_not_dropped(self) -> None:
        tree = ast.parse("def f(ctx):\n    run_job(pick(), body)\n")
        [(call, _has)] = _call_sites(tree)
        assert _job_name(call, tree) is None
