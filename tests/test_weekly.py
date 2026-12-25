"""The weekly arc is derived from the registry and runs the real CLI, so a component scheduled
weekly cannot be watched for absence while nothing starts it.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import re
from pathlib import Path

import pytest

from crucible.components import (
    DISPATCH_VERIFIERS,
    DISPATCHES,
    Component,
    Deadline,
    load_registry,
)
from crucible.keys import champion_key
from crucible.runmode import RUN_MODE_ENV, RUN_MODE_LIVE, RUN_MODE_REPLAY
from crucible.slots import SLOTS, dispatchable_slots, get_slot
from crucible.slots.arms import control_specs, load_arm_specs
from crucible.slots.producibility import UnproducibleChampionError
from crucible.store import LocalStore
from crucible.weekly import (
    ARC_SLOT_JOBS,
    ARCTIC_LIBRARY_JOBS,
    PREFLIGHT_REFUSED_EXIT_CODE,
    ArcStageFailed,
    Stage,
    arc_stages,
    arc_trading_day,
    failed_stage_job,
    preflight,
    resumable_stages,
    run_arc,
)

FRIDAY = dt.date(2026, 8, 28)


def _assert_dispatch_verifiers(
    dispatches: tuple[str, ...], verifiers: dict[str, tuple[str, ...]]
) -> None:
    """Guard the vocabulary at its extension point."""
    assert set(verifiers) == set(dispatches)
    for dispatch, identifiers in verifiers.items():
        assert identifiers, f"{dispatch} has no verifier"
        for identifier in identifiers:
            parts = identifier.split("::")
            assert len(parts) in (2, 3), f"{dispatch}: {identifier!r} is not a pytest node id"
            assert parts[0].endswith(".py") and all(parts[1:]), (
                f"{dispatch}: {identifier!r} is not a fully qualified test identifier"
            )


def _assert_crucible_test_resolves(identifier: str) -> None:
    path_text, *names = identifier.split("::")
    tree = ast.parse(Path(path_text).read_text())
    body = tree.body
    for name in names:
        node = next(
            (
                item
                for item in body
                if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == name
            ),
            None,
        )
        assert node is not None, f"{identifier!r} does not resolve at {name!r}"
        body = node.body


class TestDispatchVerifierCoverage:
    def test_every_dispatch_has_a_named_verifier(self) -> None:
        """Every dispatch value names the test that verifies it.

        Only this repository's node ids are resolved below; the `nous-ergon-ops` ones are not
        available in this CI.
        """
        _assert_dispatch_verifiers(DISPATCHES, DISPATCH_VERIFIERS)
        for identifiers in DISPATCH_VERIFIERS.values():
            for identifier in identifiers:
                if not identifier.startswith("nous-ergon-ops/"):
                    _assert_crucible_test_resolves(identifier)

    def test_an_unverified_dispatch_fails_the_guard(self) -> None:
        """A vocabulary extension without evidence must make this guard red."""
        with pytest.raises(AssertionError):
            _assert_dispatch_verifiers(DISPATCHES + ("manual",), DISPATCH_VERIFIERS)


@pytest.fixture(autouse=True)
def _a_store_the_preflight_can_read(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the arc an empty store: `run_arc` reads champion pointers before stage 1, and tests
    passing `store=None` only exercise argv. `TestChampionsAreProducibleBeforeStageOne` tests
    that check.
    """
    monkeypatch.setenv("CRUCIBLE_STORE", str(tmp_path / "empty-v2-store"))
    monkeypatch.delenv("CRUCIBLE_STRATEGY_DIR", raising=False)


def _expected_stage_count() -> int:
    """How many stages the arc must dispatch, derived from the registry: one per unscoped row, and
    one per dispatchable slot for a row in `ARC_SLOT_JOBS`.
    """
    arc_rows = [
        name
        for name, row in load_registry().items()
        if row.dispatch == "arc" and row.lifecycle == "ACTIVE"
    ]
    scoped = [name for name in arc_rows if name in ARC_SLOT_JOBS]
    return (len(arc_rows) - len(scoped)) + len(scoped) * len(dispatchable_slots())


class TestDerivation:
    def test_the_arc_is_every_row_that_declares_it(self) -> None:
        """Not a list in this file, and not a list in `weekly.py`. Both would
        be written from the jobs someone remembered."""
        registry = load_registry()
        declared = {name for name, row in registry.items() if row.dispatch == "arc"}
        assert {stage.job for stage in arc_stages(FRIDAY)} == declared

    def test_every_weekly_component_is_started_by_something(self) -> None:
        """A scheduled row that nothing dispatches pages every cycle for work nobody would run.
        Derived from `DISPATCHES`, so a value added or removed cannot pass unnoticed.
        """
        for name, row in load_registry().items():
            if row.scheduled:
                assert row.dispatch in DISPATCHES, f"{name} is scheduled and nothing starts it"

    def test_the_order_is_the_deadline_order(self) -> None:
        """Deadline order is dependency order: later stages read what earlier ones wrote."""
        stages = arc_stages(FRIDAY)
        assert [s.due_at for s in stages] == sorted(s.due_at for s in stages)
        names = [s.job for s in stages]
        assert names.index("data.weekly") < names.index("experiment.run")
        assert names.index("experiment.grade") < names.index("report")
        assert names.index("report") < names.index("console")

    def test_a_slot_scoped_job_expands_to_every_dispatchable_slot_in_dependency_order(
        self,
    ) -> None:
        """Exactly the slots the CLI can run, in `SLOTS` order, because the universe cut feeds the
        signal, the signal the model, and the model the strategy.
        """
        expected = [slot for slot in SLOTS if slot in dispatchable_slots()]
        assert expected == ["u", "r", "m", "s"], expected
        for job in ARC_SLOT_JOBS:
            slots = [s.slot for s in arc_stages(FRIDAY) if s.job == job]
            assert slots == expected, f"{job} must run for every dispatchable slot, in SLOTS order"

    def test_a_slot_without_entry_points_is_not_a_stage(self, monkeypatch) -> None:
        """Removing `grade` from a slot's module takes its stages out of the arc."""
        from crucible.slots import research

        monkeypatch.delattr(research, "grade")
        assert "r" not in dispatchable_slots()
        slots = {s.slot for s in arc_stages(FRIDAY) if s.job in ARC_SLOT_JOBS}
        assert slots == {"u", "m", "s"}

    def test_the_dispatch_table_and_the_arc_read_one_source(self) -> None:
        """Both derive from `dispatchable_slots`, so the arc cannot schedule a stage the CLI will
        refuse.
        """
        from crucible.track_a import _SLOT_MODULES

        assert set(_SLOT_MODULES) == set(dispatchable_slots())
        assert set(_SLOT_MODULES) == {s.slot for s in arc_stages(FRIDAY) if s.slot}

    def test_an_empty_arc_raises_rather_than_reporting_a_quiet_week(self) -> None:
        """A registry in which nothing declares `dispatch: arc` would make the
        weekly job succeed having run nothing at all."""
        registry = {
            name: Component(
                name=name,
                description="x",
                lifecycle="ACTIVE",
                signals={},
                log_location="/x",
                log_retention_days=1,
                alert_channel="none",
                console_surface="x",
                artifact_retention="forever",
                schedule=None,
                deadline=None,
                dispatch=None,
            )
            for name in ("a", "b")
        }
        with pytest.raises(ValueError, match="dispatch: arc"):
            arc_stages(FRIDAY, registry)

    def test_a_retired_arc_row_is_not_run(self) -> None:
        """A retired stage that still ran would be work nobody watches."""
        registry = dict(load_registry())
        victim = next(n for n, c in registry.items() if c.dispatch == "arc")
        row = registry[victim]
        registry[victim] = Component(
            name=row.name,
            description=row.description,
            lifecycle="RETIRED",
            signals=row.signals,
            log_location=row.log_location,
            log_retention_days=row.log_retention_days,
            alert_channel=row.alert_channel,
            console_surface=row.console_surface,
            artifact_retention=row.artifact_retention,
            schedule=row.schedule,
            deadline=row.deadline,
            dispatch=row.dispatch,
        )
        assert victim not in {s.job for s in arc_stages(FRIDAY, registry)}


class TestRunsTheRealCommand:
    def test_the_default_runner_is_the_cli_entry_point(self) -> None:
        """With any other default, the tests below could pass while the real path is broken."""
        import inspect

        from crucible import cli

        source = inspect.getsource(run_arc)
        assert "from crucible.cli import main as cli_main" in source
        assert callable(cli.main)

    def test_each_stage_is_invoked_as_the_argv_an_operator_would_type(self) -> None:
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(FRIDAY, store="/tmp/store", run_mode=RUN_MODE_LIVE, main=fake_main)
        assert seen[0][:7] == [
            "data.weekly",
            "--date",
            FRIDAY.isoformat(),
            "--run-mode",
            RUN_MODE_LIVE,
            "--store",
            "/tmp/store",
        ]
        assert all("--date" in argv and FRIDAY.isoformat() in argv for argv in seen)
        # Every stage resolves its own mode, so one missing the flag would fall back to the
        # environment and could disagree with the arc.
        for argv in seen:
            assert "--run-mode" in argv, argv
            assert argv[argv.index("--run-mode") + 1] == RUN_MODE_LIVE, argv
        slot_calls = [a for a in seen if a[0] in ARC_SLOT_JOBS]
        assert all("--slot" in a for a in slot_calls)

    def test_a_replay_arc_names_no_stage_live_even_when_the_environment_does(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The dispatcher exports `CRUCIBLE_RUN_MODE=live`; if a replay's stages picked that up,
        they would file live manifests, and `_clause_replays_ok` reads the stage manifests.
        """
        monkeypatch.setenv(RUN_MODE_ENV, RUN_MODE_LIVE)
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(FRIDAY, store=None, run_mode=RUN_MODE_REPLAY, main=fake_main)
        assert seen, "the arc ran no stages, so this asserts nothing"
        for argv in seen:
            assert RUN_MODE_LIVE not in argv, argv
            assert argv[argv.index("--run-mode") + 1] == RUN_MODE_REPLAY, argv

    def test_a_dry_run_arc_puts_dry_run_on_every_stage(self) -> None:
        """Each stage is its own CLI invocation, so one missing `--dry-run` would run for real."""
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(FRIDAY, store="/tmp/store", run_mode=RUN_MODE_REPLAY, main=fake_main, dry_run=True)
        # Both terms are derived, so a job joining the arc does not break this count.
        assert len(seen) == _expected_stage_count()
        for argv in seen:
            assert "--dry-run" in argv, argv
            assert "--run-mode" in argv, argv
            assert argv[argv.index("--run-mode") + 1] == RUN_MODE_REPLAY, argv

    def test_a_real_arc_puts_dry_run_on_no_stage(self) -> None:
        """A leaked `--dry-run` would make a real arc write nothing."""
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(FRIDAY, store="/tmp/store", run_mode=RUN_MODE_REPLAY, main=fake_main, dry_run=False)
        assert len(seen) == _expected_stage_count()
        for argv in seen:
            assert "--dry-run" not in argv, argv

    def test_the_explain_stage_carries_select_newest_verdict_and_no_target(self) -> None:
        """The arc names no target for `explain`; the flag makes the selection deterministic
        instead.
        """
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(FRIDAY, store="/tmp/store", run_mode=RUN_MODE_REPLAY, main=fake_main)
        explain_calls = [a for a in seen if a[0] == "explain"]
        assert len(explain_calls) == 1, explain_calls
        argv = explain_calls[0]
        assert "--select-newest-verdict" in argv, argv
        # Every other token must be the job name, a flag or a flag's value.
        flags = {"--date", "--run-mode", "--store", "--select-newest-verdict", "--dry-run"}
        i = 1
        while i < len(argv):
            token = argv[i]
            assert token in flags, f"unexpected positional {token!r} in {argv}"
            if token != "--select-newest-verdict" and token != "--dry-run":
                i += 1  # skip the flag's value
            i += 1

    def test_a_failed_stage_stops_the_arc_and_names_itself(self) -> None:
        """Later stages read what the failed one was to write, so running them would report on
        absent input.
        """
        seen: list[str] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv[0])
            return 0 if argv[0] == "data.weekly" else 3

        # Derived, not named: a stage inserted earlier in the arc would otherwise leave this
        # asserting on a stage the arc never reached.
        first_failing = next(s for s in arc_stages(FRIDAY) if s.job != "data.weekly")

        with pytest.raises(ArcStageFailed, match=re.escape(first_failing.label)):
            run_arc(FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main)
        assert "report" not in seen, "the arc must not continue past a failed stage"

    def test_a_stage_raising_propagates_rather_than_being_swallowed(self) -> None:
        def fake_main(argv: list[str]) -> int:
            raise RuntimeError("provider_5xx: the source is down")

        with pytest.raises(RuntimeError, match="provider_5xx"):
            run_arc(FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main)


class TestFailedStageJobReadsBackWhatRunArcWrote:
    """`failed_stage_job` parses the reason `run_arc` writes; going through the real `run_arc` keeps
    the two from drifting apart.
    """

    def test_an_exited_stage_reads_back_as_its_job(self) -> None:
        first = next(s for s in arc_stages(FRIDAY) if s.job != "data.weekly")

        def fake_main(argv: list[str]) -> int:
            return 0 if argv[0] == "data.weekly" else 3

        with pytest.raises(ArcStageFailed) as caught:
            run_arc(FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main)
        assert failed_stage_job(f"ArcStageFailed: {caught.value}") == first.job

    def test_a_raising_slot_stage_reads_back_as_its_job_without_the_slot(self) -> None:
        stage = next(s for s in arc_stages(FRIDAY) if s.slot)

        def fake_main(argv: list[str]) -> int:
            if argv[0] == stage.job and stage.slot in argv:
                raise ValueError("need >= 8 observations for 6 factors, got 1")
            return 0

        with pytest.raises(ArcStageFailed) as caught:
            run_arc(FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main)
        assert f"{stage.job}[{stage.slot}]" in str(caught.value)
        assert failed_stage_job(f"ArcStageFailed: {caught.value}") == stage.job

    @pytest.mark.parametrize(
        "reason",
        [
            "ValueError: need >= 8 observations for 6 factors, got 1",
            "MissingArtifactError: weekly arc for 2026-10-02 refused before stage 1",
            "",
        ],
    )
    def test_a_reason_that_is_not_a_stage_failure_reads_as_none(self, reason: str) -> None:
        assert failed_stage_job(reason) is None


class TestArcticLibraryThreading:
    """Without `--arctic-library` on the stages' argv, an integration run of the arc would silently
    use the production `universe` library.
    """

    def test_stage_argv_omits_the_flag_when_no_library_is_given(self) -> None:
        stages = arc_stages(FRIDAY)
        weekly_stage = next(s for s in stages if s.job == "data.weekly")
        argv = weekly_stage.argv(trading_day=FRIDAY, store=None, run_mode=RUN_MODE_LIVE)
        assert "--arctic-library" not in argv, argv

    def test_stage_argv_appends_the_flag_for_an_arctic_library_job(self) -> None:
        stages = arc_stages(FRIDAY)
        weekly_stage = next(s for s in stages if s.job == "data.weekly")
        argv = weekly_stage.argv(
            trading_day=FRIDAY, store=None, run_mode=RUN_MODE_LIVE, arctic_library="integration-lib"
        )
        assert argv[argv.index("--arctic-library") + 1] == "integration-lib", argv

    def test_stage_argv_never_puts_the_flag_on_a_non_arctic_stage(self) -> None:
        """`report` does not declare the flag and would refuse it."""
        stages = arc_stages(FRIDAY)
        report_stage = next(s for s in stages if s.job == "report")
        argv = report_stage.argv(
            trading_day=FRIDAY, store=None, run_mode=RUN_MODE_LIVE, arctic_library="integration-lib"
        )
        assert "--arctic-library" not in argv, argv

    def test_run_arc_threads_the_library_onto_every_arctic_library_stage_only(self) -> None:
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(
            FRIDAY,
            store="/tmp/store",
            run_mode=RUN_MODE_LIVE,
            main=fake_main,
            arctic_library="integration-lib",
        )
        for argv in seen:
            job = argv[0]
            if job in ARCTIC_LIBRARY_JOBS:
                assert argv[argv.index("--arctic-library") + 1] == "integration-lib", argv
            else:
                assert "--arctic-library" not in argv, argv

    def test_run_arc_omits_the_flag_from_every_stage_when_not_given(self) -> None:
        """Production passes no library, so its argv must not change."""
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        run_arc(FRIDAY, store="/tmp/store", run_mode=RUN_MODE_LIVE, main=fake_main)
        for argv in seen:
            assert "--arctic-library" not in argv, argv


class TestDeadlineOfTheArcItself:
    def test_the_arc_deadline_is_later_than_every_stage_it_runs(self) -> None:
        """An arc deadline earlier than one of its own stages would page for a
        run that was still working."""
        registry = load_registry()
        arc_due = registry["weekly"].deadline
        assert isinstance(arc_due, Deadline)
        latest = max(s.due_at for s in arc_stages(FRIDAY, registry))
        assert arc_due.due_at(FRIDAY) > latest


# `scanner_predictor_direct` ranks on `predicted_alpha_ratio`, which no phase-1 feature produces,
# so `experiment.run` refuses it; `no_agent_quant` is fully expressible.
_R_RECIPES = {
    "scanner_predictor_direct": (
        "name: scanner_predictor_direct\nslot: r\nranker: predicted_alpha_direct\n"
        "registered_at: '2026-07-13'\nparams:\n  top_n: 10\n"
    ),
    "no_agent_quant": (
        "name: no_agent_quant\nslot: r\nranker: quant_composite\n"
        "registered_at: '2026-06-15'\nparams:\n  top_n: 12\n  momentum_weight: 0.4\n"
        "  trend_weight: 0.4\n  reversal_weight: 0.2\n"
    ),
}


class TestChampionsAreProducibleBeforeStageOne:
    """A champion pointer naming an arm whose recipe is refused must fail the arc before stage 1,
    naming the slot, the arm and the reason.
    """

    @pytest.fixture
    def v2(self, tmp_path) -> LocalStore:
        store = LocalStore(tmp_path / "v2")
        for name, body in _R_RECIPES.items():
            store.put_bytes(f"strategy/current/arms/r/{name}.yaml", body.encode())
        return store

    @staticmethod
    def _arm_id(store: LocalStore, name: str) -> str:
        return next(s.arm_id for s in load_arm_specs("r", store=store) if s.name == name)

    @staticmethod
    def _point_r_at(store: LocalStore, arm_id: str) -> None:
        store.put_bytes(champion_key("r"), json.dumps({"arm_id": arm_id}).encode())

    def _run(self, store: LocalStore, *, dry_run: bool = False) -> list[list[str]]:
        seen: list[list[str]] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(argv)
            return 0

        self.seen = seen
        run_arc(
            FRIDAY,
            store=str(store.root),
            run_mode=RUN_MODE_LIVE,
            main=fake_main,
            dry_run=dry_run,
        )
        return seen

    @pytest.mark.parametrize("dry_run", [False, True])
    def test_a_pointer_at_an_arm_the_release_refuses_fails_before_stage_one(
        self, v2: LocalStore, dry_run: bool
    ) -> None:
        refused = self._arm_id(v2, "scanner_predictor_direct")
        self._point_r_at(v2, refused)
        with pytest.raises(UnproducibleChampionError) as excinfo:
            self._run(v2, dry_run=dry_run)
        assert self.seen == [], "no stage may run once a served slot is known to have no feed"
        message = str(excinfo.value)
        assert "slot 'r'" in message
        assert refused in message
        assert "predicted_alpha_ratio" in message, "the reason must say WHY it cannot produce"
        assert self._arm_id(v2, "no_agent_quant") in message, (
            "the message must name what the operator can re-point to"
        )
        assert "--revert-to" in message

    def test_a_pointer_at_a_producible_arm_runs_every_stage(self, v2: LocalStore) -> None:
        self._point_r_at(v2, self._arm_id(v2, "no_agent_quant"))
        assert len(self._run(v2)) == _expected_stage_count()

    def test_no_pointer_is_not_a_refusal(self, v2: LocalStore) -> None:
        """A slot that has never promoted serves nothing and says so; that is
        `_serve_champion_feed`'s `(None, None)`, not a failure."""
        assert len(self._run(v2)) == _expected_stage_count()

    def test_a_pointer_at_a_control_arm_is_refused(self, v2: LocalStore) -> None:
        control = control_specs(get_slot("r"))[0].arm_id
        self._point_r_at(v2, control)
        with pytest.raises(UnproducibleChampionError, match="control arm"):
            self._run(v2)
        assert self.seen == []

    def test_a_pointer_at_a_superseded_spec_hash_is_refused(self, v2: LocalStore) -> None:
        """The name exists but the recipe now hashes elsewhere: nothing will
        ever write a shadow under the id the pointer names."""
        current = self._arm_id(v2, "no_agent_quant")
        stale = current.rsplit(":", 1)[0] + ":000000000000"
        self._point_r_at(v2, stale)
        with pytest.raises(UnproducibleChampionError, match=re.escape(current)):
            self._run(v2)
        assert self.seen == []

    def test_a_pointer_at_an_arm_no_recipe_declares_is_refused(self, v2: LocalStore) -> None:
        self._point_r_at(v2, "r:thinktank_coverage:557ccb7e7988")
        with pytest.raises(UnproducibleChampionError, match="no recipe named 'thinktank_coverage'"):
            self._run(v2)
        assert self.seen == []


class TestPreflightAsksTheArcsOwnRefusal:
    """`crucible weekly --preflight` lets a probe see the arc's refusal before a launch spends
    money. It must answer as `run_arc` would, run no stage and write nothing.
    """

    @pytest.fixture
    def v2(self, tmp_path) -> LocalStore:
        store = LocalStore(tmp_path / "v2")
        for name, body in _R_RECIPES.items():
            store.put_bytes(f"strategy/current/arms/r/{name}.yaml", body.encode())
        return store

    @staticmethod
    def _point_r_at(store: LocalStore, name: str) -> str:
        arm_id = next(s.arm_id for s in load_arm_specs("r", store=store) if s.name == name)
        store.put_bytes(champion_key("r"), json.dumps({"arm_id": arm_id}).encode())
        return arm_id

    def _cli(self, store: LocalStore, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
        from crucible.cli import main  # noqa: PLC0415 - mirrors the arc's own lazy import

        before = sorted(store.list_keys())
        code = main(
            [
                "weekly",
                "--preflight",
                "--date",
                FRIDAY.isoformat(),
                "--store",
                str(store.root),
                "--run-mode",
                RUN_MODE_LIVE,
            ]
        )
        assert sorted(store.list_keys()) == before, "a preflight writes nothing, manifest included"
        return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    def test_a_producible_pointer_exits_zero_and_says_so(
        self, v2: LocalStore, capsys: pytest.CaptureFixture[str]
    ) -> None:
        arm_id = self._point_r_at(v2, "no_agent_quant")
        code, verdict = self._cli(v2, capsys)
        assert code == 0
        assert verdict["verdict"] == "producible"
        assert verdict["reason"] is None
        assert verdict["trading_day"] == FRIDAY.isoformat()
        assert "r" in verdict["slots"]
        assert verdict["stages"] == _expected_stage_count()
        assert verdict["pointers"]["r"] == arm_id

    def test_an_empty_store_reports_no_pointers_so_a_wrong_root_is_visible(
        self, tmp_path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """No pointer passes the refusal, so a probe aimed at the wrong root
        would read clean. The verdict says it looked at nothing."""
        code, verdict = self._cli(LocalStore(tmp_path / "wrong-root"), capsys)
        assert code == 0
        assert verdict["verdict"] == "producible"
        assert set(verdict["pointers"].values()) == {None}

    def test_a_refused_pointer_exits_the_refusal_code_naming_the_arm(
        self, v2: LocalStore, capsys: pytest.CaptureFixture[str]
    ) -> None:
        refused = self._point_r_at(v2, "scanner_predictor_direct")
        code, verdict = self._cli(v2, capsys)
        assert code == PREFLIGHT_REFUSED_EXIT_CODE
        assert verdict["verdict"] == "refused"
        assert refused in verdict["reason"]
        assert "predicted_alpha_ratio" in verdict["reason"]

    def test_the_refusal_code_is_neither_success_usage_nor_a_raise(self) -> None:
        """The probe reads 0 as clean, this code as refused and anything else as unmeasured, so
        sharing 1 (a raise) or 2 (usage) would confuse "could not look" with "refused".
        """
        from crucible.cli import USAGE_EXIT_CODE  # noqa: PLC0415

        assert PREFLIGHT_REFUSED_EXIT_CODE not in {0, 1, USAGE_EXIT_CODE}

    @pytest.mark.parametrize("name", ["no_agent_quant", "scanner_predictor_direct"])
    def test_the_verdict_matches_what_run_arc_does(self, v2: LocalStore, name: str) -> None:
        """One predicate, two callers: the preflight may never pass where the
        arc refuses, nor refuse where it runs."""
        self._point_r_at(v2, name)
        verdict = preflight(FRIDAY, store=str(v2.root))
        try:
            run_arc(FRIDAY, store=str(v2.root), run_mode=RUN_MODE_LIVE, main=lambda _argv: 0)
        except UnproducibleChampionError:
            assert verdict["verdict"] == "refused"
        else:
            assert verdict["verdict"] == "producible"

    def test_an_unreadable_pointer_raises_rather_than_passing(self, v2: LocalStore) -> None:
        v2.put_bytes(champion_key("r"), b"{not json")
        with pytest.raises(Exception):  # noqa: B017, PT011 - any raise; never a verdict
            preflight(FRIDAY, store=str(v2.root))


# -- the arc resumes, and finds a done week done ------------------------------


class TestArcTradingDay:
    """A retry fired on any morning binds to the week it is retrying."""

    @pytest.mark.parametrize(
        ("now", "expected"),
        [
            # The Saturday firing binds to Friday, exactly as it always has.
            (dt.datetime(2026, 11, 14, 7, 0), dt.date(2026, 11, 13)),
            # Sunday and Monday morning retries: still that Friday.
            (dt.datetime(2026, 11, 15, 7, 0), dt.date(2026, 11, 13)),
            (dt.datetime(2026, 11, 16, 7, 0), dt.date(2026, 11, 13)),
            # Tuesday: `resolve_trading_day` would say Monday, a different week.
            (dt.datetime(2026, 11, 17, 7, 0), dt.date(2026, 11, 13)),
            # On Friday, even after the close, the week that closes that day is not owed until
            # Saturday.
            (dt.datetime(2026, 11, 20, 7, 0), dt.date(2026, 11, 13)),
            (dt.datetime(2026, 11, 20, 17, 0), dt.date(2026, 11, 13)),
            # A Friday holiday closes the week on Thursday (2026-07-03, 2026-12-25).
            (dt.datetime(2026, 7, 4, 7, 0), dt.date(2026, 7, 2)),
            (dt.datetime(2026, 7, 7, 7, 0), dt.date(2026, 7, 2)),
            (dt.datetime(2026, 12, 26, 7, 0), dt.date(2026, 12, 24)),
            # The day after Thanksgiving is a half session, so still the Friday.
            (dt.datetime(2026, 11, 28, 7, 0), dt.date(2026, 11, 27)),
        ],
    )
    def test_binds_to_the_last_session_of_the_week_owed(
        self, now: dt.datetime, expected: dt.date
    ) -> None:
        assert arc_trading_day(now) == expected

    def test_an_aware_instant_is_read_on_the_exchange_calendar(self) -> None:
        # 03:00Z on a Saturday is still Friday evening in New York.
        assert arc_trading_day(dt.datetime(2026, 11, 14, 3, 0, tzinfo=dt.UTC)) == dt.date(
            2026, 11, 6
        )


def _file_manifest(store: LocalStore, stage_job: str, slot: str | None, *, ok: bool, mode: str):
    """A real, schema-valid stage manifest, written the way a stage writes it."""
    from crucible.runner import run_job

    def body(_ctx: object) -> None:
        if not ok:
            raise ValueError("the stage failed")

    try:
        run_job(
            stage_job,
            body,
            store=store,
            trading_day=FRIDAY,
            transient_retry=False,
            discriminator=slot,
            run_mode=mode,
        )
    except ValueError:
        assert not ok


class TestResumableStages:
    def test_the_leading_ok_stages_and_none_after_the_first_that_is_not(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        stages = arc_stages(FRIDAY)
        _file_manifest(store, stages[0].job, stages[0].slot, ok=True, mode=RUN_MODE_LIVE)
        _file_manifest(store, stages[1].job, stages[1].slot, ok=False, mode=RUN_MODE_LIVE)
        # An `ok` manifest after the failed stage came from inputs the rerun will replace, so it
        # reruns.
        _file_manifest(store, stages[2].job, stages[2].slot, ok=True, mode=RUN_MODE_LIVE)
        assert resumable_stages(FRIDAY, stages, store=store, run_mode=RUN_MODE_LIVE) == stages[:1]

    def test_a_stage_filed_under_another_run_mode_is_not_done(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        stages = arc_stages(FRIDAY)
        _file_manifest(store, stages[0].job, stages[0].slot, ok=True, mode=RUN_MODE_REPLAY)
        assert resumable_stages(FRIDAY, stages, store=store, run_mode=RUN_MODE_LIVE) == []

    def test_an_unreadable_manifest_is_not_done(self, tmp_path) -> None:
        from crucible.keys import manifest_key

        store = LocalStore(tmp_path)
        stages = arc_stages(FRIDAY)
        store.put_bytes(
            manifest_key(stages[0].job, FRIDAY.isoformat(), discriminator=stages[0].slot),
            b'{"status": "ok"}',
        )
        assert resumable_stages(FRIDAY, stages, store=store, run_mode=RUN_MODE_LIVE) == []


class TestRunArcResumes:
    def test_resumed_stages_are_not_run_and_are_returned_first(self) -> None:
        seen: list[str] = []

        def fake_main(argv: list[str]) -> int:
            seen.append(
                argv[0] + ("[" + argv[argv.index("--slot") + 1] + "]" if "--slot" in argv else "")
            )
            return 0

        stages = arc_stages(FRIDAY)
        done = run_arc(
            FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main, resumed=stages[:2]
        )
        assert done == stages
        assert seen == [stage.label for stage in stages[2:]]

    def test_a_resumed_set_that_is_not_a_prefix_is_refused_before_any_stage(self) -> None:
        def fake_main(argv: list[str]) -> int:
            raise AssertionError(f"no stage may run: {argv}")

        stages = arc_stages(FRIDAY)
        with pytest.raises(ValueError, match="not a prefix"):
            run_arc(FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main, resumed=stages[1:2])

    def test_a_failure_after_a_resume_names_the_stage_and_counts_the_resumed_as_completed(
        self,
    ) -> None:
        stages = arc_stages(FRIDAY)

        def fake_main(argv: list[str]) -> int:
            return 1

        with pytest.raises(ArcStageFailed) as caught:
            run_arc(FRIDAY, store=None, run_mode=RUN_MODE_LIVE, main=fake_main, resumed=stages[:1])
        assert caught.value.stage == stages[1]
        assert caught.value.completed == tuple(stages[:1])

    def test_the_producibility_precheck_still_runs_on_a_full_resume(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from crucible import weekly

        def refuse(*_a: object, **_k: object) -> None:
            raise UnproducibleChampionError("pointer names an arm this release cannot produce")

        monkeypatch.setattr(weekly, "assert_arc_champions_producible", refuse)
        stages = arc_stages(FRIDAY)
        with pytest.raises(UnproducibleChampionError):
            run_arc(
                FRIDAY,
                store=None,
                run_mode=RUN_MODE_LIVE,
                main=lambda _argv: 0,
                resumed=stages,
            )


class TestWeeklySkipIfOk:
    """`crucible weekly --skip-if-ok`, end to end through `crucible.cli.main`."""

    @pytest.fixture
    def arc(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> LocalStore:
        from crucible import track_f

        monkeypatch.setattr(track_f, "send_notice", lambda *_a, **_k: "")
        monkeypatch.setenv(RUN_MODE_ENV, RUN_MODE_LIVE)
        return LocalStore(tmp_path / "store")

    def _weekly(self, store: LocalStore, *extra: str) -> int:
        from crucible.cli import main

        return main(["weekly", "--store", str(store.root), "--skip-if-ok", *extra])

    def test_an_ok_week_dispatches_nothing_and_files_a_noop(
        self, monkeypatch: pytest.MonkeyPatch, arc: LocalStore
    ) -> None:
        from crucible import track_f
        from crucible.keys import manifest_key
        from crucible.runner import run_job

        run_job("weekly", lambda _ctx: None, store=arc, trading_day=FRIDAY, run_mode=RUN_MODE_LIVE)
        before = arc.get_bytes(manifest_key("weekly", FRIDAY.isoformat()))

        def no_arc(*_a: object, **_k: object) -> list[Stage]:
            raise AssertionError("an ok week must dispatch no stage")

        monkeypatch.setattr(track_f, "run_arc", no_arc)
        monkeypatch.setattr(track_f, "arc_trading_day", lambda: FRIDAY)
        assert self._weekly(arc) == 0
        assert arc.get_bytes(manifest_key("weekly", FRIDAY.isoformat())) == before
        noops = [
            k for k in arc.list_keys(f"runs/weekly/{FRIDAY.isoformat()}/") if "already-ok" in k
        ]
        assert len(noops) == 1, noops
        assert json.loads(arc.get_bytes(noops[0]))["status"] == "ok"

    def test_a_failed_week_resumes_from_the_first_stage_not_ok(
        self, monkeypatch: pytest.MonkeyPatch, arc: LocalStore
    ) -> None:
        from crucible import track_f
        from crucible.keys import manifest_key

        stages = arc_stages(FRIDAY)
        _file_manifest(arc, stages[0].job, stages[0].slot, ok=True, mode=RUN_MODE_LIVE)
        _file_manifest(arc, stages[1].job, stages[1].slot, ok=False, mode=RUN_MODE_LIVE)
        captured: dict[str, object] = {}

        def fake_run_arc(day: dt.date, **kwargs: object) -> list[Stage]:
            captured.update(kwargs)
            for stage in stages[1:]:
                _file_manifest(arc, stage.job, stage.slot, ok=True, mode=RUN_MODE_LIVE)
            return stages

        monkeypatch.setattr(track_f, "run_arc", fake_run_arc)
        assert self._weekly(arc, "--date", FRIDAY.isoformat()) == 0
        assert captured["resumed"] == stages[:1]
        manifest = json.loads(arc.get_bytes(manifest_key("weekly", FRIDAY.isoformat())))
        assert manifest["status"] == "ok"
        resumed = next(m for m in manifest["metrics"] if m["name"] == "arc_stages_resumed")
        assert resumed["value"] == 1.0
        assert stages[0].label in resumed["status_reason"]
        assert stages[1].label in resumed["status_reason"].split("ran:")[1]

    def test_an_arc_already_running_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch, arc: LocalStore
    ) -> None:
        from crucible import track_f
        from crucible.daily_chain import daily_chain_lock
        from crucible.keys import WEEKLY_ARC_LOCK_KEY

        def no_arc(*_a: object, **_k: object) -> list[Stage]:
            raise AssertionError("a second arc must not start while one holds the lease")

        monkeypatch.setattr(track_f, "run_arc", no_arc)
        with daily_chain_lock(
            arc, job="weekly", trading_day=FRIDAY.isoformat(), key=WEEKLY_ARC_LOCK_KEY
        ):
            assert self._weekly(arc, "--date", FRIDAY.isoformat()) == 0
        running = [
            k for k in arc.list_keys(f"runs/weekly/{FRIDAY.isoformat()}/") if "arc-running" in k
        ]
        assert len(running) == 1, running

    def test_the_weekly_lease_is_not_the_daily_chains(self) -> None:
        from crucible.keys import DAILY_CHAIN_LOCK_KEY, WEEKLY_ARC_LOCK_KEY

        assert WEEKLY_ARC_LOCK_KEY != DAILY_CHAIN_LOCK_KEY

    def test_without_the_flag_nothing_is_skipped(
        self, monkeypatch: pytest.MonkeyPatch, arc: LocalStore
    ) -> None:
        """An operator's deliberate rerun of an `ok` week still runs, in full."""
        from crucible import track_f
        from crucible.cli import main
        from crucible.runner import run_job

        run_job("weekly", lambda _ctx: None, store=arc, trading_day=FRIDAY, run_mode=RUN_MODE_LIVE)
        captured: dict[str, object] = {}

        def fake_run_arc(day: dt.date, **kwargs: object) -> list[Stage]:
            captured.update(kwargs)
            return []

        monkeypatch.setattr(track_f, "run_arc", fake_run_arc)
        monkeypatch.setattr(track_f, "arc_stages", lambda _day: [])
        assert main(["weekly", "--store", str(arc.root), "--date", FRIDAY.isoformat()]) == 0
        assert captured["resumed"] == []
