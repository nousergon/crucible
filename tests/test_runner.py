"""The runner's one guarantee: a job that dies still writes its manifest, with `status: failed`,
its spend and its cause. The failure path is the main subject.
"""

from __future__ import annotations

import datetime as dt
import json
import os

import pytest

from crucible.manifest import ManifestValidationError, manifest_key, validate
from crucible.runner import CodeShaError, ReleaseManifestError, RunContext, run_job
from crucible.store import LocalStore

TRADING_DAY = dt.date(2026, 8, 28)


def _read_manifest(store: LocalStore, job: str) -> dict:
    return json.loads(store.get_bytes(manifest_key(job, TRADING_DAY.isoformat())))


def _read_manifest_discriminated(store: LocalStore, job: str, discriminator: str) -> dict:
    return json.loads(
        store.get_bytes(manifest_key(job, TRADING_DAY.isoformat(), discriminator=discriminator))
    )


class TestSuccessPath:
    def test_a_clean_job_writes_an_ok_manifest(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            ctx.record_output("signals/2026-08-28/signals.json", b'{"names": []}')

        run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "experiment.run")
        validate(doc)
        assert doc["status"] == "ok"
        assert doc["reason"] == ""
        assert doc["outputs"][0]["key"] == "signals/2026-08-28/signals.json"

    def test_the_manifest_is_keyed_by_trading_day_not_calendar_date(self, tmp_path) -> None:
        """A Saturday run writes Friday's key and records Saturday only as provenance."""
        store = LocalStore(tmp_path)
        saturday = dt.datetime(2026, 8, 29, 10, 0)

        run_job("data.weekly", lambda ctx: None, store=store, now=saturday)

        doc = _read_manifest(store, "data.weekly")
        assert doc["trading_day"] == "2026-08-28"
        assert doc["calendar_date"] == "2026-08-29"
        assert store.exists("runs/data.weekly/2026-08-28/run.json")
        assert not store.exists("runs/data.weekly/2026-08-29/run.json")

    def test_run_id_is_the_same_on_the_manifest_and_the_context(self, tmp_path) -> None:
        """Logs, alerts and cost rows carry the context's run_id, so a mismatch breaks the
        correlation.
        """
        store = LocalStore(tmp_path)
        seen: list[str] = []

        run_job("smoke", lambda ctx: seen.append(ctx.run_id), store=store, trading_day=TRADING_DAY)

        assert _read_manifest(store, "smoke")["run_id"] == seen[0]


class TestResourceBlockIsMeasured:
    """`spot`, `escalated_to_on_demand`, `mem_peak_mb` and `disk_free_mb` must be measured from this
    run, never constants.
    """

    def test_no_field_is_the_old_unconditional_constant(self, tmp_path, monkeypatch) -> None:
        """The same job run on spot and then on on-demand must report different `resource`
        values.
        """
        store = LocalStore(tmp_path)

        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "spot")
        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY, discriminator="a")
        spot_doc = _read_manifest_discriminated(store, "smoke", "a")

        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "on-demand")
        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY, discriminator="b")
        escalated_doc = _read_manifest_discriminated(store, "smoke", "b")

        assert spot_doc["resource"]["spot"] is True
        assert spot_doc["resource"]["escalated_to_on_demand"] is False
        assert escalated_doc["resource"]["spot"] is False
        assert escalated_doc["resource"]["escalated_to_on_demand"] is True
        # A constant would make the two runs agree.
        assert spot_doc["resource"]["spot"] != escalated_doc["resource"]["spot"]
        assert (
            spot_doc["resource"]["escalated_to_on_demand"]
            != escalated_doc["resource"]["escalated_to_on_demand"]
        )

    def test_local_run_with_no_lifecycle_env_is_neither_spot_nor_escalated(
        self, tmp_path, monkeypatch
    ) -> None:
        """A laptop/CI run, where no box shell ever ran, is the one
        legitimate absence -- not a fabricated `unknown`."""
        store = LocalStore(tmp_path)
        monkeypatch.delenv("CRUCIBLE_LIFECYCLE", raising=False)

        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "smoke")
        assert doc["resource"]["spot"] is False
        assert doc["resource"]["escalated_to_on_demand"] is False

    def test_an_unreadable_lifecycle_fails_the_run_rather_than_defaulting(
        self, tmp_path, monkeypatch
    ) -> None:
        """`unknown` means the box could not read its own lifecycle. The schema requires both
        fields, so the run fails with no manifest instead of recording a made-up `False`.
        """
        store = LocalStore(tmp_path)
        monkeypatch.setenv("CRUCIBLE_LIFECYCLE", "unknown")

        with pytest.raises(RuntimeError, match="CRUCIBLE_LIFECYCLE"):
            run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        assert not store.exists(manifest_key("smoke", TRADING_DAY.isoformat()))

    def test_mem_and_disk_are_real_measurements_not_zero(self, tmp_path, monkeypatch) -> None:
        """A real machine always has nonzero peak memory and free disk, so `0.0` means nothing was
        read.
        """
        store = LocalStore(tmp_path)
        monkeypatch.delenv("CRUCIBLE_LIFECYCLE", raising=False)

        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "smoke")
        assert doc["resource"]["mem_peak_mb"] > 0.0
        assert doc["resource"]["disk_free_mb"] > 0.0


class TestCodeShaIsMeasuredNotPlaceholder:
    """`resolve_code_sha` refuses instead of defaulting: an all-zero `code_sha` validates and says
    nothing about which code ran.
    """

    def test_crucible_code_sha_env_is_used_when_set(self, tmp_path, monkeypatch) -> None:
        """A box runs an installed wheel with no git checkout, so the dispatcher exports the sha."""
        store = LocalStore(tmp_path)
        real_sha = "c" * 40
        monkeypatch.setenv("CRUCIBLE_CODE_SHA", real_sha)

        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "smoke")
        assert doc["code_sha"] == real_sha

    def test_an_all_zero_crucible_code_sha_env_is_refused_not_written(
        self, tmp_path, monkeypatch
    ) -> None:
        """The placeholder is refused even when it arrives through the variable meant for the real
        value.
        """
        store = LocalStore(tmp_path)
        monkeypatch.setenv("CRUCIBLE_CODE_SHA", "0" * 40)

        with pytest.raises(CodeShaError, match="CRUCIBLE_CODE_SHA"):
            run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        assert not store.exists(manifest_key("smoke", TRADING_DAY.isoformat()))

    def test_git_unavailable_and_no_env_refuses_the_run_rather_than_defaulting(
        self, tmp_path, monkeypatch
    ) -> None:
        """With no checkout and no variable, the run stops before writing any manifest."""
        store = LocalStore(tmp_path)
        monkeypatch.delenv("CRUCIBLE_CODE_SHA", raising=False)
        monkeypatch.setenv("PATH", str(tmp_path))  # a directory with no `git` in it

        with pytest.raises(CodeShaError, match="CRUCIBLE_CODE_SHA"):
            run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        assert not store.exists(manifest_key("smoke", TRADING_DAY.isoformat()))

    def test_git_is_used_when_the_env_var_is_absent(self, tmp_path, monkeypatch) -> None:
        """On a laptop or in CI, `git rev-parse HEAD` gives the real sha."""
        store = LocalStore(tmp_path)
        monkeypatch.delenv("CRUCIBLE_CODE_SHA", raising=False)

        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "smoke")
        assert doc["code_sha"] != "0" * 40
        assert len(doc["code_sha"]) == 40
        int(doc["code_sha"], 16)  # every character is real hex

    def test_a_failed_run_still_carries_a_real_code_sha(self, tmp_path, monkeypatch) -> None:
        """`_minimal_failed_manifest` must carry the already resolved sha, not compute it again."""
        store = LocalStore(tmp_path)
        real_sha = "d" * 40
        monkeypatch.setenv("CRUCIBLE_CODE_SHA", real_sha)

        def boom(ctx: RunContext) -> None:
            raise ValueError("deliberate")

        with pytest.raises(ValueError):
            run_job("smoke", boom, store=store, trading_day=TRADING_DAY, transient_retry=False)

        doc = _read_manifest(store, "smoke")
        assert doc["status"] == "failed"
        assert doc["code_sha"] == real_sha


class TestFailurePath:
    def test_an_exception_still_writes_a_failed_manifest_and_re_raises(self, tmp_path) -> None:
        """The manifest is written and the exception still propagates, so the scheduler sees a
        failure.
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            raise RuntimeError("ArcticDB library 'macro' returned zero rows")

        with pytest.raises(RuntimeError, match="zero rows"):
            run_job("data.daily", job, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "data.daily")
        validate(doc)
        assert doc["status"] == "failed"
        assert "zero rows" in doc["reason"]
        assert "RuntimeError" in doc["reason"]

    def test_the_reason_is_never_empty_on_failure(self, tmp_path) -> None:
        """`raise ValueError()` must not become `reason: ""`, which makes failures
        indistinguishable.
        """
        store = LocalStore(tmp_path)

        with pytest.raises(ValueError):
            run_job(
                "data.daily",
                lambda ctx: (_ for _ in ()).throw(ValueError()),
                store=store,
                trading_day=TRADING_DAY,
            )

        doc = _read_manifest(store, "data.daily")
        validate(doc)
        assert doc["status"] == "failed"
        assert doc["reason"].strip() != ""
        assert "ValueError" in doc["reason"]

    def test_partial_work_before_the_exception_is_still_recorded(self, tmp_path) -> None:
        """Losing the spend and rows recorded before the failure would leave its cost
        unattributed.
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            ctx.record_rows(rows_in=903, rows_out=0)
            ctx.record_rejected("stale_price_history", 12)
            ctx.record_cost(0.17)
            raise TimeoutError("router upstream timed out after 120s")

        with pytest.raises(TimeoutError):
            run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "experiment.run")
        validate(doc)
        assert doc["status"] == "failed"
        assert doc["rows_in"] == 903
        assert doc["rows_rejected"] == [{"reason": "stale_price_history", "count": 12}]
        assert doc["cost_usd"] == pytest.approx(0.17)

    def test_a_keyboard_interrupt_also_writes_the_manifest(self, tmp_path) -> None:
        """A spot reclamation arrives as a signal, so catching only `Exception` would leave no
        manifest.
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_job("data.weekly", job, store=store, trading_day=TRADING_DAY)

        doc = _read_manifest(store, "data.weekly")
        validate(doc)
        assert doc["status"] == "failed"
        assert "KeyboardInterrupt" in doc["reason"]


class TestNoThirdState:
    def test_the_runner_cannot_be_asked_for_a_third_status(self, tmp_path) -> None:
        """Status comes only from whether the callable returned or raised; no job can declare itself
        skipped or partial.
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            with pytest.raises(ValueError, match="ok|failed"):
                ctx.set_status("skipped")

        run_job("data.daily", job, store=store, trading_day=TRADING_DAY)
        assert _read_manifest(store, "data.daily")["status"] == "ok"

    def test_the_written_manifest_always_validates(self, tmp_path) -> None:
        """The runner validates before writing, on the failure path too."""
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            run_job("data.daily", job, store=store, trading_day=TRADING_DAY)

        try:
            validate(_read_manifest(store, "data.daily"))
        except ManifestValidationError as exc:
            pytest.fail(f"runner wrote a non-conformant manifest: {exc}")


class TestCostAssertion:
    def test_cost_usd_below_the_llm_call_total_is_refused(self, tmp_path) -> None:
        """A schema cannot compare two fields, so the runner must refuse a `cost_usd` below the
        total of `llm_calls[].usd`, for example after a refund is recorded as a negative cost.
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            ctx.record_llm_call(
                {
                    "callsite_id": "research.rank.v1",
                    "model_requested": "tier:high",
                    "model_served": "glm-4.6",
                    "route_degraded": False,
                    "fallback_used": False,
                    "served_deployment": "high-1",
                    "tokens_in": 100,
                    "tokens_out": 10,
                    "cache_read": 0,
                    "cache_write": 0,
                    "usd": 1.00,
                }
            )
            # Pulls cost_usd below the LLM total while staying non-negative, so the cross-check
            # fires and not the schema's `cost_usd >= 0` minimum.
            ctx.record_cost(-0.50)

        with pytest.raises(ValueError, match="less than the sum of llm_calls"):
            run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)


def _llm_call(**overrides) -> dict:
    call = {
        "callsite_id": "research.rank.v1",
        "model_requested": "tier:high",
        "model_served": "glm-4.6",
        "route_degraded": False,
        "fallback_used": False,
        "served_deployment": "high-1",
        "tokens_in": 100,
        "tokens_out": 10,
        "cache_read": 0,
        "cache_write": 0,
        "usd": 0.10,
    }
    call.update(overrides)
    return call


class TestArmAttribution:
    """Provider-side LLM spend must reconcile per arm; `record_llm_call` alone writes
    `llm_calls[].arm_id`, from the ambient `scoring_arm` scope.
    """

    def test_a_call_outside_scoring_arm_records_a_declared_null(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            ctx.record_llm_call(_llm_call())

        run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)
        manifest = _read_manifest(store, "experiment.run")
        assert manifest["llm_calls"][0]["arm_id"] is None

    def test_a_call_inside_scoring_arm_is_attributed(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            with ctx.scoring_arm("r:momentum_llm:abc123"):
                ctx.record_llm_call(_llm_call())

        run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)
        manifest = _read_manifest(store, "experiment.run")
        assert manifest["llm_calls"][0]["arm_id"] == "r:momentum_llm:abc123"

    def test_scoping_restores_the_previous_arm_on_exit_not_null(self, tmp_path) -> None:
        """After an inner `scoring_arm` block exits, calls belong to the outer arm again, not to
        none.
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            with ctx.scoring_arm("r:outer:1"):
                with ctx.scoring_arm("r:inner:2"):
                    ctx.record_llm_call(_llm_call(usd=0.01))
                ctx.record_llm_call(_llm_call(usd=0.02))
            ctx.record_llm_call(_llm_call(usd=0.03))

        run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)
        manifest = _read_manifest(store, "experiment.run")
        assert [c["arm_id"] for c in manifest["llm_calls"]] == [
            "r:inner:2",
            "r:outer:1",
            None,
        ]

    def test_scoring_arm_restores_the_previous_value_on_a_raise(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            with pytest.raises(RuntimeError):
                with ctx.scoring_arm("r:will_fail:1"):
                    raise RuntimeError("boom")
            ctx.record_llm_call(_llm_call())

        run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)
        manifest = _read_manifest(store, "experiment.run")
        assert manifest["llm_calls"][0]["arm_id"] is None

    def test_scoring_arm_refuses_an_empty_arm_id(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            with pytest.raises(ValueError, match="non-empty arm_id"):
                with ctx.scoring_arm(""):
                    pass

        run_job("experiment.run", job, store=store, trading_day=TRADING_DAY)

    def test_record_llm_call_refuses_a_caller_supplied_arm_id(self, tmp_path) -> None:
        """`arm_id` is derived; accepting one from the caller would allow two answers."""
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            ctx.record_llm_call(_llm_call(arm_id="r:sneaky:1"))

        with pytest.raises(ValueError, match="does not accept a caller-supplied value"):
            run_job(
                "experiment.run", job, store=store, trading_day=TRADING_DAY, transient_retry=False
            )


class TestDiscriminator:
    """A discriminator keeps repeated writers of the same job and trading day from colliding."""

    def test_two_slots_on_the_same_trading_day_write_two_manifests(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        run_job(
            "experiment.run",
            lambda ctx: ctx.record_output("u.json", b"{}"),
            store=store,
            trading_day=TRADING_DAY,
            discriminator="u",
        )
        run_job(
            "experiment.run",
            lambda ctx: ctx.record_output("r.json", b"{}"),
            store=store,
            trading_day=TRADING_DAY,
            discriminator="r",
        )

        iso = TRADING_DAY.isoformat()
        u_doc = json.loads(store.get_bytes(manifest_key("experiment.run", iso, discriminator="u")))
        r_doc = json.loads(store.get_bytes(manifest_key("experiment.run", iso, discriminator="r")))
        assert u_doc["discriminator"] == "u"
        assert r_doc["discriminator"] == "r"
        assert u_doc["outputs"][0]["key"] == "u.json"
        assert r_doc["outputs"][0]["key"] == "r.json"
        assert not store.exists(manifest_key("experiment.run", TRADING_DAY.isoformat()))

    def test_no_discriminator_writes_the_undiscriminated_key_with_no_field(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_job("data.daily", lambda ctx: None, store=store, trading_day=TRADING_DAY)
        doc = _read_manifest(store, "data.daily")
        assert "discriminator" not in doc
        validate(doc)

    def test_a_callable_discriminator_resolves_against_the_built_context(self, tmp_path) -> None:
        """`alerts.sweep`'s shape: the discriminator (`calendar_date`) is
        only known once the runner has resolved it, not at the call site."""
        store = LocalStore(tmp_path)
        friday_evening = dt.datetime(2026, 8, 28, 21, 0)
        saturday_evening = dt.datetime(2026, 8, 29, 21, 0)
        sunday_evening = dt.datetime(2026, 8, 30, 21, 0)

        for moment in (friday_evening, saturday_evening, sunday_evening):
            run_job(
                "alerts.sweep",
                lambda ctx: None,
                store=store,
                now=moment,
                discriminator=lambda ctx: ctx.calendar_date.isoformat(),
            )

        # All three resolve to Friday's trading day, and each firing keeps its own manifest.
        for calendar_date in ("2026-08-28", "2026-08-29", "2026-08-30"):
            doc = json.loads(
                store.get_bytes(
                    manifest_key("alerts.sweep", "2026-08-28", discriminator=calendar_date)
                )
            )
            assert doc["trading_day"] == "2026-08-28"
            assert doc["calendar_date"] == calendar_date
            assert doc["discriminator"] == calendar_date


class TestKeyRefusal:
    def test_the_runner_refuses_a_non_trading_day(self, tmp_path) -> None:
        """A caller passing a Saturday has a bug; quietly correcting the day would hide it."""
        from crucible.calendar import NonTradingDayKeyError

        store = LocalStore(tmp_path)
        with pytest.raises(NonTradingDayKeyError):
            run_job(
                "data.daily",
                lambda ctx: None,
                store=store,
                trading_day=dt.date(2026, 8, 29),
            )


class TestDryRun:
    """`run_job(dry_run=True)` writes no manifest; one would read as a genuine `ok` run to
    `alerts.sweep` and the board.
    """

    def test_dry_run_leaves_the_store_completely_empty(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        run_job("data.daily", lambda ctx: None, store=store, trading_day=TRADING_DAY, dry_run=True)

        assert list(store.list_keys()) == []

    def test_dry_run_false_writes_the_manifest_as_normal(self, tmp_path) -> None:
        """The control: the same job without `dry_run` does write."""
        store = LocalStore(tmp_path)

        run_job("data.daily", lambda ctx: None, store=store, trading_day=TRADING_DAY, dry_run=False)

        doc = _read_manifest(store, "data.daily")
        validate(doc)
        assert doc["status"] == "ok"

    def test_dry_run_still_runs_fn_but_records_nothing_from_it(self, tmp_path) -> None:
        """A caller such as `report.morning` needs the rendered result, so `fn` still runs."""
        store = LocalStore(tmp_path)
        called: list[bool] = []

        def job(ctx: RunContext) -> None:
            called.append(True)
            ctx.record_rows(rows_in=10, rows_out=10)
            ctx.record_cost(1.23)

        run_job("report", job, store=store, trading_day=TRADING_DAY, dry_run=True)

        assert called == [True]
        assert list(store.list_keys()) == []

    def test_dry_run_on_a_raising_job_still_reraises_and_still_writes_nothing(
        self, tmp_path
    ) -> None:
        """A failing dry run raises as usual and leaves no failed manifest."""
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            run_job("report", job, store=store, trading_day=TRADING_DAY, dry_run=True)

        assert list(store.list_keys()) == []

    def test_dry_run_alone_does_not_stop_fn_writing_through_a_real_store(self, tmp_path) -> None:
        """Pins a boundary: `dry_run` skips only the runner's own manifest, so `fn` can still write
        through a real store. The CLI prevents that by passing a `crucible.store.read_only` store
        (`tests/test_cli_and_alerts.py::TestDryRunNeverWrites`).
        """
        store = LocalStore(tmp_path)

        def job(ctx: RunContext) -> None:
            ctx.record_output("board/current.json", b"{}")

        run_job("board", job, store=store, trading_day=TRADING_DAY, dry_run=True)

        # The artifact was written although no manifest exists.
        assert store.exists("board/current.json")
        assert list(store.list_keys("runs/")) == []

    def test_dry_run_against_a_read_only_store_refuses_the_write_loudly(self, tmp_path) -> None:
        """With the wrapped store the CLI passes, the same body raises instead of writing."""
        from crucible.store import DryRunWriteRefusedError, read_only

        store = read_only(LocalStore(tmp_path))

        def job(ctx: RunContext) -> None:
            ctx.record_output("board/current.json", b"{}")

        with pytest.raises(DryRunWriteRefusedError, match="board/current.json"):
            run_job("board", job, store=store, trading_day=TRADING_DAY, dry_run=True)

        assert list(store.list_keys()) == []


class TestKrepisRunIdExport:
    """The cost sink keys rows by `KREPIS_RUN_ID`, or by a random id that joins to no manifest, so
    `run_job` exports its own `run_id` before the job body runs.
    """

    def test_krepis_run_id_is_set_to_the_manifest_run_id_before_the_body_runs(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.delenv("KREPIS_RUN_ID", raising=False)
        store = LocalStore(tmp_path)
        seen: list[str | None] = []

        def job(ctx: RunContext) -> None:
            # Read inside the job body: the cost sink is built on the first model call, so the
            # export must happen before `fn` runs.
            seen.append(os.environ.get("KREPIS_RUN_ID"))

        run_job("smoke", job, store=store, trading_day=TRADING_DAY)

        manifest_run_id = _read_manifest(store, "smoke")["run_id"]
        assert seen == [manifest_run_id]

    def test_a_retried_attempt_gets_its_own_run_id_exported(self, tmp_path, monkeypatch) -> None:
        """A retry gets a new `run_id`; without a new export its cost rows would join the first
        attempt.
        """
        monkeypatch.delenv("KREPIS_RUN_ID", raising=False)
        store = LocalStore(tmp_path)
        seen: list[str | None] = []
        attempt = {"n": 0}

        def job(ctx: RunContext) -> None:
            seen.append(os.environ.get("KREPIS_RUN_ID"))
            attempt["n"] += 1
            if attempt["n"] == 1:
                raise TimeoutError("read timeout")

        run_job("smoke", job, store=store, trading_day=TRADING_DAY)

        assert len(seen) == 2
        assert seen[0] != seen[1], "each attempt exports its OWN fresh run_id"
        manifest_run_id = _read_manifest(store, "smoke")["run_id"]
        assert seen[1] == manifest_run_id, "the WRITTEN manifest's run_id is the last attempt's"

    def test_an_operator_supplied_krepis_run_id_is_overwritten_by_the_harness(
        self, tmp_path, monkeypatch
    ) -> None:
        """A value left over from an earlier process must not win over the current run."""
        monkeypatch.setenv("KREPIS_RUN_ID", "stale-from-a-previous-process")
        store = LocalStore(tmp_path)
        seen: list[str | None] = []

        run_job(
            "smoke",
            lambda ctx: seen.append(os.environ.get("KREPIS_RUN_ID")),
            store=store,
            trading_day=TRADING_DAY,
        )

        manifest_run_id = _read_manifest(store, "smoke")["run_id"]
        assert seen == [manifest_run_id]
        assert seen[0] != "stale-from-a-previous-process"


class TestReleaseManifestBinding:
    """A run names the release manifest digest it ran under so the soak gate can count it. It is
    omitted when unset and refused before any work when malformed.
    """

    DIGEST = "ab" * 32

    def test_the_digest_from_the_environment_is_recorded(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        monkeypatch.setenv("CRUCIBLE_RELEASE_MANIFEST", self.DIGEST)
        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)
        doc = _read_manifest(store, "smoke")
        validate(doc)
        assert doc["release_manifest"] == self.DIGEST

    def test_unset_omits_the_field_entirely(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        monkeypatch.delenv("CRUCIBLE_RELEASE_MANIFEST", raising=False)
        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)
        assert "release_manifest" not in _read_manifest(store, "smoke")

    def test_a_failed_run_still_names_its_release(self, tmp_path, monkeypatch) -> None:
        store = LocalStore(tmp_path)
        monkeypatch.setenv("CRUCIBLE_RELEASE_MANIFEST", self.DIGEST)

        def boom(ctx: RunContext) -> None:
            raise ValueError("deliberate")

        with pytest.raises(ValueError, match="deliberate"):
            run_job("smoke", boom, store=store, trading_day=TRADING_DAY, transient_retry=False)
        doc = _read_manifest(store, "smoke")
        assert doc["status"] == "failed"
        assert doc["release_manifest"] == self.DIGEST

    def test_the_fallback_manifest_carries_it(self, tmp_path, monkeypatch) -> None:
        """Runner identity survives a job-contributed field the validator rejects."""
        store = LocalStore(tmp_path)
        monkeypatch.setenv("CRUCIBLE_RELEASE_MANIFEST", self.DIGEST)

        def job(ctx: RunContext) -> None:
            ctx.rows_in = -1  # schema minimum is 0: forces the fallback write

        run_job("smoke", job, store=store, trading_day=TRADING_DAY)
        doc = _read_manifest(store, "smoke")
        validate(doc)
        assert doc["status"] == "failed"
        assert doc["release_manifest"] == self.DIGEST

    @pytest.mark.parametrize("bad", ["AB" * 32, "ab" * 31, "not-a-digest", "g" * 64])
    def test_a_malformed_digest_is_refused_before_any_work(
        self, tmp_path, monkeypatch, bad
    ) -> None:
        store = LocalStore(tmp_path)
        monkeypatch.setenv("CRUCIBLE_RELEASE_MANIFEST", bad)
        ran: list[bool] = []
        with pytest.raises(ReleaseManifestError, match="CRUCIBLE_RELEASE_MANIFEST"):
            run_job("smoke", lambda ctx: ran.append(True), store=store, trading_day=TRADING_DAY)
        assert ran == []
        assert not store.exists(manifest_key("smoke", TRADING_DAY.isoformat()))


class TestTurnoverRecord:
    """A run that moves a book records its turnover and budget, and the runner derives `breached`.
    Other runs omit it.
    """

    def test_within_budget_is_recorded_unbreached(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_job(
            "smoke",
            lambda ctx: ctx.record_turnover(value=0.18, budget=0.2),
            store=store,
            trading_day=TRADING_DAY,
        )
        doc = _read_manifest(store, "smoke")
        validate(doc)
        assert doc["turnover"] == {"value": 0.18, "budget": 0.2, "breached": False}

    def test_over_budget_is_breached(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_job(
            "smoke",
            lambda ctx: ctx.record_turnover(value=0.97, budget=0.2),
            store=store,
            trading_day=TRADING_DAY,
        )
        doc = _read_manifest(store, "smoke")
        validate(doc)
        assert doc["turnover"]["breached"] is True

    def test_a_book_on_its_cap_within_solver_tolerance_is_not_breached(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_job(
            "smoke",
            lambda ctx: ctx.record_turnover(value=0.2 + 1e-8, budget=0.2),
            store=store,
            trading_day=TRADING_DAY,
        )
        assert _read_manifest(store, "smoke")["turnover"]["breached"] is False

    def test_a_job_that_moves_no_book_omits_the_field(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        run_job("smoke", lambda ctx: None, store=store, trading_day=TRADING_DAY)
        assert "turnover" not in _read_manifest(store, "smoke")

    def test_recording_twice_fails_the_run(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        def twice(ctx: RunContext) -> None:
            ctx.record_turnover(value=0.1, budget=0.2)
            ctx.record_turnover(value=0.1, budget=0.2)

        with pytest.raises(ValueError, match="already recorded"):
            run_job("smoke", twice, store=store, trading_day=TRADING_DAY, transient_retry=False)

    @pytest.mark.parametrize(("value", "budget"), [(-0.1, 0.2), (0.1, -0.2), (float("nan"), 0.2)])
    def test_a_negative_or_non_finite_number_fails_the_run(self, tmp_path, value, budget) -> None:
        store = LocalStore(tmp_path)
        with pytest.raises(ValueError, match="finite and non-negative"):
            run_job(
                "smoke",
                lambda ctx: ctx.record_turnover(value=value, budget=budget),
                store=store,
                trading_day=TRADING_DAY,
                transient_retry=False,
            )
