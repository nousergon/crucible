"""A phase gate measures artifacts, so merging a pull request can never meet it."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.gate import (
    ACCEPTANCE_RATCHET_PATH,
    GATE_DELIVERABLES,
    GATES,
    LADDER_KEY,
    LEGACY_DEAD_LAMBDA_NAMES,
    LEGACY_DEAD_LAMBDAS_SCHEMA_VERSION,
    LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
    LEGACY_WEEKLY_RULING_SCHEMA_VERSION,
    PHASE0_DELIVERABLES,
    PHASES,
    SOURCE_SCAN_SCOPE,
    V2_TAG_ACCEPTANCE_CLAUSE_ID,
    Deliverable,
    build_ladder,
    coverage_note,
    evaluate,
    gate_key,
    legacy_dead_lambdas_key,
    legacy_weekly_executions_key,
    legacy_weekly_ruling_refusals,
    muted_alerts_topic_name,
    weekly_anchor,
)
from crucible.keys import (
    acceptance_reading_key,
    arena_cycle_key,
    arm_register_key,
    gate_prefix,
    legacy_weekly_ruling_key,
    review_key,
    review_prefix,
    runs_prefix,
    strategy_arm_key,
    verdict_key,
)
from crucible.manifest import manifest_key
from crucible.report import attribution_key
from crucible.review import review_document
from crucible.slots import SLOTS
from crucible.store import LocalStore
from crucible.weekly import arc_stages

FRIDAY = dt.date(2026, 8, 28)
WINDOW = [FRIDAY - dt.timedelta(weeks=n) for n in reversed(range(5))]
#: A Wednesday, so that a render-keyed window differs from one anchored to weekly closes.
#: `weekly_window(RENDER_DAY, 5)` is exactly `WINDOW`, the five Friday closes strictly before it.
RENDER_DAY = dt.date(2026, 9, 2)
SHA = "a" * 40
REVIEWER = "session_01ReviewerBBBBB"


def _review() -> dict:
    """One independent review, built by the real producer so the fixture cannot drift from its
    shape.
    """
    return review_document(
        phase="phase1",
        verdict="pass",
        reviewer=REVIEWER,
        # The authors come from the commits, never from the session being reviewed.
        commits=[
            {
                "commit": {
                    "message": (
                        "fix: a thing\n\nClaude-Session: "
                        "https://claude.ai/code/session_01AuthorAAAAAAAA\n"
                    ),
                    "author": {"email": "someone@example.invalid"},
                    "committer": {"email": "someone@example.invalid"},
                },
                "author": {"login": "cipher813"},
                "committer": {"login": "cipher813"},
            }
        ],
        head_sha=SHA,
        pr_number=46,
        summary="no findings against plan section 2",
        reviewed_at=dt.datetime(2026, 8, 28, 18, 0, tzinfo=dt.UTC),
    )


def _put(store: LocalStore, key: str, document: dict) -> None:
    store.put_bytes(key, json.dumps(document).encode("utf-8"))


def _register_lines(slot: str, arms: list[tuple[str, str]]) -> bytes:
    """A real `ArmRegister` event log, in the shape `write_register` emits."""
    lines = []
    for name, spec_hash in arms:
        arm_id = f"{slot}:{name}:{spec_hash}"
        lines.append(
            json.dumps(
                {
                    "kind": "registered",
                    "arm_id": arm_id,
                    "date": "2026-01-02",
                    "reason": "",
                    "record": {
                        "arm_id": arm_id,
                        "slot": slot,
                        "name": name,
                        "spec_hash": spec_hash,
                        "created_date": "2026-01-02",
                    },
                },
                sort_keys=True,
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _manifest(status: str = "ok", **over) -> dict:
    document = {"status": status, "reason": "", "inputs": [], "outputs": [], "release_sha": SHA}
    document.update(over)
    return document


def _seed_met(tmp_path) -> LocalStore:
    """A store in which every phase-1 clause is satisfied."""
    store = LocalStore(tmp_path)
    for day in WINDOW:
        for stage in arc_stages(day):
            _put(
                store,
                manifest_key(stage.job, day.isoformat(), discriminator=stage.slot),
                _manifest(),
            )
        for slot, spec in SLOTS.items():
            # The registered id form `{slot}:{name}:{hash}`, which the control filter has to match.
            arms = [f"{slot}:alpha:abc123"] + [
                f"{slot}:{c.arm_id}:c0ffee" for c in spec.control_arms
            ]
            _put(
                store,
                arena_cycle_key(slot, day.isoformat()),
                {"scored_arms": arms, "active_arms": arms},
            )
        _put(
            store,
            manifest_key("explain", day.isoformat()),
            _manifest(inputs=[{"key": f"experiments/{slot}~alpha~abc123/{day}/verdict.json"}]),
        )
    for slot in SLOTS:
        store.put_bytes(arm_register_key(slot), _register_lines(slot, [("alpha", "abc123")]))
    _put(
        store,
        attribution_key(FRIDAY.isoformat()),
        {
            "rows": [
                {"name": f"row{n}", "value": 0.1, "status": "OK", "status_reason": "measured"}
                for n in range(5)
            ]
        },
    )
    _put(store, "releases/current", {"sha": SHA})
    _put(store, manifest_key("smoke", FRIDAY.isoformat()), _manifest())
    # Refusals of this clause are tested in `tests/test_gate_independent_review.py`. It is seeded
    # here so that `_seed_met` satisfies every phase-1 clause.
    _review_document = _review()
    _put(
        store,
        review_key("phase1", FRIDAY.isoformat(), REVIEWER, "pass"),
        _review_document,
    )
    return store


class TestVacuity:
    def test_an_empty_store_is_not_met(self, tmp_path) -> None:
        """An empty store meets no clause, and each clause names its missing artifact."""
        result = evaluate(LocalStore(tmp_path), gate="phase1", trading_day=RENDER_DAY)
        assert not result.met
        assert result.met_ratio == 0.0
        assert all(not c.met for c in result.clauses)
        assert all(c.detail for c in result.clauses)

    def test_a_gate_with_no_clauses_is_unmeasured_not_zero(self) -> None:
        """`all([])` is True, so an empty clause list must not pass. `met_ratio` is `None`, because
        `0.0` would say that we measured and nothing passed.
        """
        from crucible.gate import GateResult

        empty = GateResult(gate="phase1", trading_day=RENDER_DAY, window=WINDOW)
        assert empty.met_ratio is None
        assert empty.to_dict()["met_ratio"] is None
        assert not empty.met
        assert empty.to_dict()["met"] is False

    def test_an_unregistered_gate_raises_rather_than_passing(self) -> None:
        with pytest.raises(KeyError, match="phase1"):
            evaluate(LocalStore("/tmp"), gate="phase9", trading_day=FRIDAY)

    def test_a_window_of_zero_weeks_is_refused(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="measures nothing"):
            evaluate(LocalStore(tmp_path), gate="phase1", trading_day=RENDER_DAY, weeks=0)


class TestPhaseOne:
    def test_the_seeded_store_meets_every_clause(self, tmp_path) -> None:
        result = evaluate(_seed_met(tmp_path), gate="phase1", trading_day=RENDER_DAY)
        assert result.met, result.render()
        assert result.met_ratio == 1.0
        assert len(result.window) == GATES["phase1"][0]

    @pytest.mark.parametrize(
        "render_day",
        [
            dt.date(2026, 8, 31),  # Monday
            dt.date(2026, 9, 1),  # Tuesday
            dt.date(2026, 9, 2),  # Wednesday
            dt.date(2026, 9, 3),  # Thursday
            dt.date(2026, 9, 4),  # Friday — strictly before, so still 08-28
        ],
        ids=["mon", "tue", "wed", "thu", "fri"],
    )
    def test_every_render_weekday_reads_the_same_five_friday_closes(
        self, tmp_path, render_day: dt.date
    ) -> None:
        """The keys that are read must not depend on the weekday the board renders."""
        result = evaluate(_seed_met(tmp_path), gate="phase1", trading_day=render_day)
        assert result.window == WINDOW, result.render()
        assert result.trading_day == render_day
        assert result.met, result.render()

    def test_the_raw_render_window_is_not_what_the_gate_reads(self, tmp_path) -> None:
        """The negative half: manifests filed at the RENDER weekday's dates
        satisfy nothing, because no weekly run is ever keyed there."""
        store = LocalStore(tmp_path)
        for day in [RENDER_DAY - dt.timedelta(weeks=n) for n in reversed(range(5))]:
            for stage in arc_stages(day):
                _put(
                    store,
                    manifest_key(stage.job, day.isoformat(), discriminator=stage.slot),
                    _manifest(),
                )
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert "never ran" in clause.detail
        assert RENDER_DAY.isoformat() not in " ".join(result.to_dict()["window"])

    def test_a_review_filed_on_a_weekday_is_still_seen(self, tmp_path) -> None:
        """A review is keyed to the day it was written, so the clause reads every session in the
        span.
        """
        store = _seed_met(tmp_path)
        (tmp_path / review_key("phase1", FRIDAY.isoformat(), REVIEWER, "pass")).unlink()
        _put(
            store,
            review_key("phase1", dt.date(2026, 8, 26).isoformat(), REVIEWER, "pass"),
            _review(),
        )
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "independently_reviewed")
        assert clause.met, clause.detail

    def test_a_review_dated_after_the_render_does_not_satisfy_it(self, tmp_path) -> None:
        """A future review must not satisfy today's gate."""
        store = _seed_met(tmp_path)
        (tmp_path / review_key("phase1", FRIDAY.isoformat(), REVIEWER, "pass")).unlink()
        _put(
            store,
            review_key("phase1", dt.date(2026, 9, 3).isoformat(), REVIEWER, "pass"),
            _review(),
        )
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "independently_reviewed")
        assert not clause.met, clause.detail

    def test_a_window_that_collapses_onto_fewer_anchors_is_refused(self, monkeypatch) -> None:
        """A silently shortened window grades fewer weeks than the gate
        declares — the same refusal `_clause_old_weekly_within_cadence` makes."""
        from crucible import gate as gate_module

        monkeypatch.setattr(gate_module, "weekly_anchor", lambda day: FRIDAY)
        with pytest.raises(ValueError, match="collapsed onto 1 weekly anchor"):
            gate_module.weekly_window(RENDER_DAY, 5)

    def test_one_failed_stage_in_one_week_fails_the_gate(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        _put(
            store,
            manifest_key("report", WINDOW[2].isoformat()),
            _manifest("failed", reason="MissingSourceError: yfinance returned no rows"),
        )
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        assert not result.met
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert "yfinance" in clause.detail

    def test_one_missing_stage_manifest_fails_the_gate(self, tmp_path) -> None:
        """Absence and failure are different facts and both are unmet. An
        absent manifest read as `no news` is how five weeks of nothing pass."""
        store = _seed_met(tmp_path)
        (tmp_path / manifest_key("drift", WINDOW[0].isoformat())).unlink()
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert "never ran" in clause.detail

    def test_a_registered_arm_that_was_not_scored_fails_the_gate(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        store.put_bytes(
            arm_register_key("r"), _register_lines("r", [("alpha", "abc123"), ("beta", "def456")])
        )
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arms_all_scored")
        assert not clause.met
        assert "r:beta:def456" in clause.detail

    def test_a_cycle_with_no_control_arm_fails_the_gate(self, tmp_path) -> None:
        """§10.1: an unscored control is an unverified grader, and a cycle it
        did not run is a cycle whose verdicts are unbacked."""
        store = _seed_met(tmp_path)
        _put(
            store,
            arena_cycle_key("r", FRIDAY.isoformat()),
            {"scored_arms": ["m:alpha:abc123"], "active_arms": ["m:alpha:abc123"]},
        )
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arms_all_scored")
        assert not clause.met
        assert "control" in clause.detail

    def test_a_report_row_with_neither_value_nor_explanation_fails(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        rows = [
            {"name": f"row{n}", "value": 0.1, "status": "OK", "status_reason": "measured"}
            for n in range(4)
        ]
        rows.append({"name": "row4", "value": None, "status": "OK", "status_reason": ""})
        _put(store, attribution_key(FRIDAY.isoformat()), {"rows": rows})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        assert not next(c for c in result.clauses if c.name == "attribution_renders").met

    def test_an_explain_run_that_read_no_verdict_does_not_satisfy_the_walk(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        for day in WINDOW:
            _put(store, manifest_key("explain", day.isoformat()), _manifest(inputs=[]))
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        assert not next(c for c in result.clauses if c.name == "explain_walks_a_verdict").met

    def test_the_scheduled_explains_manifest_with_no_verdict_input_withholds_the_clause(
        self, tmp_path
    ) -> None:
        """With no settled verdict, the scheduled explain job files a `failed` manifest without
        `inputs`. That must not count as a walked verdict.
        """
        from crucible.cli import main
        from crucible.explain import NoSettledVerdictError

        store = _seed_met(tmp_path)
        # `_seed_met` records a verdict key in each manifest but writes no `verdict.json`, so the
        # real call finds none. Every window day is overwritten so that no other day can satisfy the
        # clause.
        for day in WINDOW:
            # `run_job` files the `failed` manifest and then re-raises.
            with pytest.raises(NoSettledVerdictError, match="no settled verdict.json"):
                main(
                    [
                        "explain",
                        "--date",
                        day.isoformat(),
                        "--run-mode",
                        "replay",
                        "--store",
                        str(store.root),
                        "--select-newest-verdict",
                    ]
                )
            manifest = json.loads(store.get_bytes(manifest_key("explain", day.isoformat())))
            assert manifest["status"] == "failed"
            assert manifest["inputs"] == []
            assert "no settled verdict.json" in manifest["reason"]

        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "explain_walks_a_verdict")
        assert not clause.met

    def test_a_pointer_with_no_matching_smoke_fails(self, tmp_path) -> None:
        """The pointer must have flipped ON a smoke. A pointer moved by hand
        and a pointer moved on evidence are the same bytes."""
        store = _seed_met(tmp_path)
        _put(store, "releases/current", {"sha": "b" * 40})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        assert not next(c for c in result.clauses if c.name == "pointer_flipped_on_smoke").met

    def test_a_failed_smoke_does_not_satisfy_the_pointer_clause(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        _put(store, manifest_key("smoke", FRIDAY.isoformat()), _manifest("failed", reason="boom"))
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        assert not next(c for c in result.clauses if c.name == "pointer_flipped_on_smoke").met


#: Every malformed shape that is not an object with fields.
MALFORMED_BODIES = [
    (b"{not json", "not readable JSON"),
    (b"[1, 2]", "parsed to list"),
    (b"null", "literal `null`"),
    (b'"a string"', "parsed to str"),
]
MALFORMED_IDS = ["truncated json", "a list", "literal null", "a bare string"]


class TestPhaseOneGuardedReads:
    """A malformed phase-1 document gives an unmet clause that names the key and the fault. It never
    raises, and it never reads as absent.
    """

    @pytest.mark.parametrize(("body", "expected"), MALFORMED_BODIES, ids=MALFORMED_IDS)
    def test_arc_runs_ok_malformed_manifest_is_a_red_reading(
        self, tmp_path, body: bytes, expected: str
    ) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        store.put_bytes(key, body)
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert key in clause.detail
        assert expected in clause.detail

    @pytest.mark.parametrize(("body", "expected"), MALFORMED_BODIES, ids=MALFORMED_IDS)
    def test_arms_all_scored_malformed_cycle_is_a_red_reading(
        self, tmp_path, body: bytes, expected: str
    ) -> None:
        store = _seed_met(tmp_path)
        key = arena_cycle_key("r", FRIDAY.isoformat())
        store.put_bytes(key, body)
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arms_all_scored")
        assert not clause.met
        assert key in clause.detail
        assert expected in clause.detail

    @pytest.mark.parametrize(("body", "expected"), MALFORMED_BODIES, ids=MALFORMED_IDS)
    def test_attribution_renders_malformed_document_is_a_red_reading(
        self, tmp_path, body: bytes, expected: str
    ) -> None:
        store = _seed_met(tmp_path)
        key = attribution_key(FRIDAY.isoformat())
        store.put_bytes(key, body)
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "attribution_renders")
        assert not clause.met
        assert key in clause.detail
        assert expected in clause.detail

    @pytest.mark.parametrize(("body", "expected"), MALFORMED_BODIES, ids=MALFORMED_IDS)
    def test_explain_walks_a_verdict_malformed_manifest_is_a_red_reading(
        self, tmp_path, body: bytes, expected: str
    ) -> None:
        """Every window day is corrupted, because one readable day would satisfy the clause."""
        store = _seed_met(tmp_path)
        key = manifest_key("explain", FRIDAY.isoformat())
        for day in WINDOW:
            store.put_bytes(manifest_key("explain", day.isoformat()), body)
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "explain_walks_a_verdict")
        assert not clause.met
        assert key in clause.detail
        assert expected in clause.detail

    @pytest.mark.parametrize(("body", "expected"), MALFORMED_BODIES, ids=MALFORMED_IDS)
    def test_pointer_malformed_is_a_red_reading(self, tmp_path, body: bytes, expected: str) -> None:
        store = _seed_met(tmp_path)
        store.put_bytes("releases/current", body)
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "pointer_flipped_on_smoke")
        assert not clause.met
        assert "releases/current" in clause.detail
        assert expected in clause.detail

    @pytest.mark.parametrize(("body", "expected"), MALFORMED_BODIES, ids=MALFORMED_IDS)
    def test_smoke_manifest_malformed_is_a_red_reading(
        self, tmp_path, body: bytes, expected: str
    ) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("smoke", FRIDAY.isoformat())
        store.put_bytes(key, body)
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "pointer_flipped_on_smoke")
        assert not clause.met
        assert key in clause.detail
        assert expected in clause.detail

    def test_arc_runs_ok_missing_status_field_is_malformed_not_absent(self, tmp_path) -> None:
        """The stage did run, so "never ran" would name the wrong remedy."""
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        _put(store, key, {"reason": ""})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert key in clause.detail
        assert "status" in clause.detail
        assert "never ran" not in clause.detail

    def test_arc_runs_ok_missing_reason_on_failure_is_malformed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        _put(store, key, {"status": "failed"})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert key in clause.detail
        assert "reason" in clause.detail

    def test_arms_all_scored_missing_scored_arms_field_is_malformed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = arena_cycle_key("r", FRIDAY.isoformat())
        _put(store, key, {"active_arms": []})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arms_all_scored")
        assert not clause.met
        assert key in clause.detail
        assert "scored_arms" in clause.detail

    def test_explain_missing_status_field_is_malformed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("explain", FRIDAY.isoformat())
        for day in WINDOW:
            _put(store, manifest_key("explain", day.isoformat()), {"inputs": []})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "explain_walks_a_verdict")
        assert not clause.met
        assert key in clause.detail
        assert "status" in clause.detail

    def test_smoke_missing_status_field_is_malformed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("smoke", FRIDAY.isoformat())
        _put(store, key, {"release_sha": SHA})
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "pointer_flipped_on_smoke")
        assert not clause.met
        assert key in clause.detail
        assert "status" in clause.detail

    def test_a_malformed_phase1_document_does_not_take_the_ladder_down_with_it(
        self, tmp_path
    ) -> None:
        """An unreadable input is a red reading on the ladder, never an exception that stops it
        rendering.
        """
        store = _seed_met(tmp_path)
        store.put_bytes(manifest_key("report", WINDOW[2].isoformat()), b"{not json")
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["state"] == "UNMET"
        assert rows["phase1"]["clauses_total"] == 6

    def test__read_json_is_retired(self) -> None:
        """One reader, not two with different failure semantics."""
        import crucible.gate as gate_module

        assert not hasattr(gate_module, "_read_json")


class _AccessDenied(LocalStore):
    """A store whose `get_bytes` is denied for one key while `exists` still answers, as S3 can
    do.
    """

    def __init__(self, root, denied_key: str) -> None:
        super().__init__(root)
        self._denied_key = denied_key

    def get_bytes(self, key: str) -> bytes:
        if key == self._denied_key:
            raise PermissionError(f"access denied: {key}")
        return super().get_bytes(key)


class _ListDenied(LocalStore):
    """A store whose `list_keys` is denied for one prefix."""

    def __init__(self, root, denied_prefix: str) -> None:
        super().__init__(root)
        self._denied_prefix = denied_prefix

    def list_keys(self, prefix: str = ""):
        if prefix == self._denied_prefix:
            raise PermissionError(f"access denied listing: {prefix}")
        return super().list_keys(prefix)


class TestPhaseOneGuardedReadsRound2:
    """The guarded reads cover the register, field types and the status vocabulary, and they keep an
    access failure apart from malformed content.
    """

    # -- the arm register ---------------------------------------------------------

    def test_a_malformed_register_line_is_a_red_reading_not_an_exception(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = arm_register_key("r")
        store.put_bytes(key, b"{not json\n")
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arms_all_scored")
        assert not clause.met
        assert key in clause.detail
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase1"]["clauses_total"] == 6

    def test_a_malformed_register_line_names_the_line_number(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = arm_register_key("r")
        store.put_bytes(key, b'{"kind": "registered"}\n[1, 2]\n')
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arms_all_scored"
        )
        assert not clause.met
        assert f"{key}:2" in clause.detail

    def test_the_register_can_still_be_read_via_the_cli_dry_run_path(
        self, tmp_path, capsys
    ) -> None:
        """`crucible gate ... --dry-run` over a malformed register must print the reading, not
        raise. It runs the real CLI, because `evaluate()` alone would not catch a refusal before
        the print.
        """
        from crucible.cli import main

        store = _seed_met(tmp_path)
        store.put_bytes(arm_register_key("r"), b"{not json\n")

        exit_code = main(
            [
                "gate",
                "--gate",
                "phase1",
                "--store",
                str(tmp_path),
                "--date",
                FRIDAY.isoformat(),
                "--dry-run",
            ]
        )

        assert exit_code == 1  # phase1 is not met -- the malformed register clause fails
        printed = capsys.readouterr().out
        assert "phase1" in printed
        assert "arms_all_scored" in printed
        # A dry run writes nothing.
        assert not store.exists(gate_key("phase1", RENDER_DAY.isoformat()))
        assert not store.exists(LADDER_KEY)

    # -- field types --------------------------------------------------------------

    def test_attribution_rows_field_wrong_type_is_a_red_reading(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = attribution_key(FRIDAY.isoformat())
        _put(store, key, {"rows": 5})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "attribution_renders"
        )
        assert not clause.met
        assert "rows" in clause.detail

    def test_attribution_row_element_wrong_type_is_a_red_reading(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = attribution_key(FRIDAY.isoformat())
        _put(store, key, {"rows": ["a", "b", "c", "d", "e"]})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "attribution_renders"
        )
        assert not clause.met

    def test_arena_cycle_scored_arms_element_wrong_type_is_a_red_reading(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = arena_cycle_key("r", FRIDAY.isoformat())
        _put(store, key, {"scored_arms": [{"a": 1}], "active_arms": []})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arms_all_scored"
        )
        assert not clause.met
        assert "scored_arms" in clause.detail

    def test_pointer_sha_wrong_type_is_a_red_reading(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        _put(store, "releases/current", {"sha": 12345})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "pointer_flipped_on_smoke"
        )
        assert not clause.met
        assert "sha" in clause.detail

    def test_pointer_sha_absent_is_a_red_reading_not_an_empty_string(self, tmp_path) -> None:
        """An absent `sha` is malformed. It must not become `""` and be compared with each
        `release_sha`.
        """
        store = _seed_met(tmp_path)
        _put(store, "releases/current", {})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "pointer_flipped_on_smoke"
        )
        assert not clause.met
        assert "releases/current" in clause.detail
        assert "missing required field" in clause.detail
        assert "sha" in clause.detail

    def test_explain_inputs_field_wrong_type_is_a_red_reading_not_a_typeerror(
        self, tmp_path
    ) -> None:
        """A non-iterable `inputs` must not raise out of `evaluate` and stop the ladder being
        published.
        """
        store = _seed_met(tmp_path)
        key = manifest_key("explain", FRIDAY.isoformat())
        for day in WINDOW:
            _put(store, manifest_key("explain", day.isoformat()), _manifest(inputs=5))
        result = evaluate(store, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "explain_walks_a_verdict")
        assert not clause.met
        assert key in clause.detail
        assert "inputs" in clause.detail

    # -- status vocabulary --------------------------------------------------------

    def test_a_status_outside_the_schema_vocabulary_is_malformed_not_failed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        _put(store, key, {"status": "degraded", "reason": ""})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arc_runs_ok"
        )
        assert not clause.met
        assert "degraded" in clause.detail
        assert "failed" not in clause.detail.split(":")[0]

    def test_a_non_string_status_is_malformed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        _put(store, key, {"status": 3, "reason": ""})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arc_runs_ok"
        )
        assert not clause.met
        assert key in clause.detail

    def test_status_ok_with_a_non_empty_reason_is_malformed(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        _put(store, key, {"status": "ok", "reason": "x"})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arc_runs_ok"
        )
        assert not clause.met, "status `ok` with a non-empty reason read MET"

    def test_a_null_status_is_malformed_not_failed_with_an_empty_cause(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("report", WINDOW[2].isoformat())
        _put(store, key, {"status": None, "reason": ""})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arc_runs_ok"
        )
        assert not clause.met
        assert key in clause.detail

    def test_the_status_vocabulary_check_applies_to_explain_too(self, tmp_path) -> None:
        """The clause would be unmet without the vocabulary check too, so the assertion that matters
        is that `degraded` is named.
        """
        store = _seed_met(tmp_path)
        key = manifest_key("explain", FRIDAY.isoformat())
        for day in WINDOW:
            _put(
                store,
                manifest_key("explain", day.isoformat()),
                {"status": "degraded", "reason": ""},
            )
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "explain_walks_a_verdict"
        )
        assert not clause.met
        assert key in clause.detail
        assert "degraded" in clause.detail

    def test_the_status_vocabulary_check_applies_to_smoke_too(self, tmp_path) -> None:
        store = _seed_met(tmp_path)
        key = manifest_key("smoke", FRIDAY.isoformat())
        _put(store, key, {"status": "degraded", "reason": ""})
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "pointer_flipped_on_smoke"
        )
        assert not clause.met
        assert key in clause.detail
        assert "degraded" in clause.detail

    # -- access failures read as unmeasurable, never as malformed -----------------

    def test_an_access_failure_reads_unmeasurable_not_malformed(self, tmp_path) -> None:
        key = manifest_key("report", WINDOW[2].isoformat())
        _seed_met(tmp_path)
        denied = _AccessDenied(tmp_path, denied_key=key)
        result = evaluate(denied, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert not clause.met
        assert clause.unmeasurable
        assert "access" in clause.detail
        # An unmeasurable clause is never met, and it is never dropped from the reading.
        assert not result.met

    def test_an_access_failure_does_not_take_the_ladder_down_with_it(self, tmp_path) -> None:
        key = manifest_key("report", WINDOW[2].isoformat())
        _seed_met(tmp_path)
        denied = _AccessDenied(tmp_path, denied_key=key)
        result = evaluate(denied, gate="phase1", trading_day=RENDER_DAY)
        clause = next(c for c in result.clauses if c.name == "arc_runs_ok")
        assert clause.unmeasurable
        rows = {
            r["phase"]: r for r in build_ladder(denied, trading_day=RENDER_DAY).to_dict()["phases"]
        }
        # One unmeasurable clause makes the row UNMEASURABLE, because "could not measure" is not
        # UNMET.
        assert rows["phase1"]["state"] == "UNMEASURABLE"
        assert rows["phase1"]["clauses_total"] == 6
        assert rows["phase1"]["clauses_unmeasurable"] == 1
        assert rows["phase1"]["met_ratio"] is None

    def test_an_access_failure_on_the_register_reads_unmeasurable(self, tmp_path) -> None:
        key = arm_register_key("r")
        _seed_met(tmp_path)
        denied = _AccessDenied(tmp_path, denied_key=key)
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arms_all_scored"
        )
        assert not clause.met
        assert clause.unmeasurable

    def test_clause_to_dict_carries_the_unmeasurable_flag(self, tmp_path) -> None:
        key = manifest_key("report", WINDOW[2].isoformat())
        _seed_met(tmp_path)
        denied = _AccessDenied(tmp_path, denied_key=key)
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arc_runs_ok"
        )
        assert clause.to_dict()["unmeasurable"] is True

    def test_a_met_clause_defaults_unmeasurable_false(self, tmp_path) -> None:
        result = evaluate(_seed_met(tmp_path), gate="phase1", trading_day=RENDER_DAY)
        assert all(not c.unmeasurable for c in result.clauses)


class TestPhaseOneGuardedReadsRound3:
    """A denied listing is unmeasurable, a real content gap outranks an access failure, and one bad
    register does not hide other gaps.
    """

    # -- finding 2: BLOCKING — `store.list_keys` unguarded at three sites. --

    def test_pointer_clause_smoke_listing_access_failure_is_unmeasurable(self, tmp_path) -> None:
        _seed_met(tmp_path)
        denied = _ListDenied(tmp_path, denied_prefix=runs_prefix("smoke"))
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "pointer_flipped_on_smoke"
        )
        assert not clause.met
        assert clause.unmeasurable
        # The main assertion is that `evaluate` returns at all.

    def test_independently_reviewed_listing_access_failure_is_unmeasurable(self, tmp_path) -> None:
        _seed_met(tmp_path)
        denied = _ListDenied(tmp_path, denied_prefix=review_prefix("phase1"))
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "independently_reviewed"
        )
        assert not clause.met
        assert clause.unmeasurable

    def test_last_read_reports_an_access_failure_distinct_from_never_read(self, tmp_path) -> None:
        from crucible.gate import last_read

        _seed_met(tmp_path)
        denied = _ListDenied(tmp_path, denied_prefix=gate_prefix("phase1"))
        assert last_read(denied, "phase1") == (None, True)
        # A gate that was never read has the same shape, with `access_problem` false.
        assert last_read(LocalStore(tmp_path / "empty"), "phase1") == (None, False)

    def test_a_listing_access_failure_does_not_take_the_ladder_down(self, tmp_path) -> None:
        _seed_met(tmp_path)
        denied = _ListDenied(tmp_path, denied_prefix=runs_prefix("smoke"))
        rows = {
            r["phase"]: r for r in build_ladder(denied, trading_day=RENDER_DAY).to_dict()["phases"]
        }
        assert rows["phase1"]["state"] == "UNMEASURABLE"

    # -- the independent-review clause --------------------------------------------

    def test_a_review_read_access_failure_is_unmeasurable_not_plain_unmet(self, tmp_path) -> None:
        _seed_met(tmp_path)
        key = review_key("phase1", FRIDAY.isoformat(), REVIEWER, "pass")
        denied = _AccessDenied(tmp_path, denied_key=key)
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "independently_reviewed"
        )
        assert not clause.met
        assert clause.unmeasurable

    # Precedence between a content gap and an access failure is tested on `arc_runs_ok` and
    # `arms_all_scored` below, where it could go wrong.

    # -- the register is read once per slot, not once per day ---------------------

    def test_a_malformed_register_and_a_missing_cycle_are_both_named(self, tmp_path) -> None:
        """The missing cycle is on the last window day, where repeats of the register problem would
        have filled `gaps[:4]` and cut it off.
        """
        store = _seed_met(tmp_path)
        register_key = arm_register_key("r")
        store.put_bytes(register_key, b"{not json\n")
        missing_key = arena_cycle_key("u", WINDOW[-1].isoformat())
        (tmp_path / missing_key).unlink()
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arms_all_scored"
        )
        assert not clause.met
        assert register_key in clause.detail
        assert f"u@{WINDOW[-1].isoformat()}" in clause.detail

    def test_the_malformed_register_is_named_only_once(self, tmp_path) -> None:
        """Repeats of one problem could crowd another finding out of `gaps[:4]`."""
        store = _seed_met(tmp_path)
        register_key = arm_register_key("r")
        store.put_bytes(register_key, b"{not json\n")
        clause = next(
            c
            for c in evaluate(store, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arms_all_scored"
        )
        assert clause.detail.count(register_key) == 1

    # -- a real content gap outranks an access failure ----------------------------

    def test_arc_runs_ok_content_gap_alongside_access_failure_is_not_unmeasurable(
        self, tmp_path
    ) -> None:
        store = _seed_met(tmp_path)
        denied_key = manifest_key("report", WINDOW[2].isoformat())
        malformed_key = manifest_key("drift", WINDOW[1].isoformat())
        _put(store, malformed_key, {"status": "degraded", "reason": ""})
        denied = _AccessDenied(tmp_path, denied_key=denied_key)
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arc_runs_ok"
        )
        assert not clause.met
        assert not clause.unmeasurable
        assert "access" in clause.detail or "could not be read" in clause.detail
        assert malformed_key in clause.detail

    def test_arms_all_scored_content_gap_alongside_access_failure_is_not_unmeasurable(
        self, tmp_path
    ) -> None:
        _seed_met(tmp_path)
        register_key = arm_register_key("r")
        denied = _AccessDenied(tmp_path, denied_key=register_key)
        missing_key = arena_cycle_key("u", WINDOW[0].isoformat())
        (tmp_path / missing_key).unlink()
        clause = next(
            c
            for c in evaluate(denied, gate="phase1", trading_day=RENDER_DAY).clauses
            if c.name == "arms_all_scored"
        )
        assert not clause.met
        assert not clause.unmeasurable


class TestArtifact:
    def test_the_reading_serializes_with_its_window_and_every_clause(self, tmp_path) -> None:
        document = evaluate(_seed_met(tmp_path), gate="phase1", trading_day=RENDER_DAY).to_dict()
        assert document["window"] == [d.isoformat() for d in WINDOW]
        assert document["met"] is True
        assert {c["name"] for c in document["clauses"]} == {
            "arc_runs_ok",
            "arms_all_scored",
            "attribution_renders",
            "explain_walks_a_verdict",
            "pointer_flipped_on_smoke",
            "independently_reviewed",
        }
        assert all(c["requirement"] and c["detail"] for c in document["clauses"])

    def test_the_key_is_the_trading_day_like_everything_else(self) -> None:
        assert (
            gate_key("phase1", FRIDAY.isoformat()) == f"gates/phase1/{FRIDAY.isoformat()}/gate.json"
        )

    def test_the_render_names_the_unmet_clauses(self, tmp_path) -> None:
        text = evaluate(LocalStore(tmp_path), gate="phase1", trading_day=RENDER_DAY).render()
        assert "NOT MET" in text
        assert "arc_runs_ok" in text


class TestTheGateJobPublishesAnHonestMetric:
    """An unmeasured gate publishes `gate_clauses_met_ratio` as N/A with a reason, never as
    `0.0`.
    """

    def test_an_empty_clause_list_publishes_NA_not_0_0(self, tmp_path, monkeypatch) -> None:
        import argparse

        from crucible.gate import GATE_DELIVERABLES, GATES
        from crucible.store import LocalStore
        from crucible.track_f import gate_handler

        monkeypatch.setitem(GATES, "phase1", (5, lambda *_a, **_k: []))
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        store_uri = str(tmp_path)
        args = argparse.Namespace(
            gate="phase1", trading_day=RENDER_DAY, weeks=None, store=store_uri, publish=True
        )
        exit_code = gate_handler(args)
        assert exit_code == 1  # unmet, per the fail-loud-on-exit-code invariant

        store = LocalStore(tmp_path)
        manifest = json.loads(store.get_bytes(f"runs/gate/{RENDER_DAY.isoformat()}/run.json"))
        (metric,) = [m for m in manifest["metrics"] if m["name"] == "gate_clauses_met_ratio"]
        assert metric["value"] is None
        assert metric["status"].startswith("N/A")
        assert metric["status_reason"]
        assert metric["status"] != "0.0"

        # Written only because the run above passed `publish=True`.
        gate_artifact = json.loads(store.get_bytes(gate_key("phase1", RENDER_DAY.isoformat())))
        assert gate_artifact["met_ratio"] is None

    def test_a_real_measurement_still_publishes_its_ratio_as_a_number(
        self, tmp_path, monkeypatch
    ) -> None:
        """A gate that measured something and met none of it reports `0.0`, not N/A."""
        import argparse

        from crucible.gate import GATE_DELIVERABLES, GATES, Clause
        from crucible.store import LocalStore
        from crucible.track_f import gate_handler

        monkeypatch.setitem(
            GATES,
            "phase1",
            (5, lambda *_a, **_k: [Clause("c", "req", False, "unmet", ())]),
        )
        monkeypatch.setitem(GATE_DELIVERABLES, "phase1", ())
        store_uri = str(tmp_path)
        # Only a publishing run writes the manifest that this test reads.
        args = argparse.Namespace(
            gate="phase1", trading_day=RENDER_DAY, weeks=None, store=store_uri, publish=True
        )
        gate_handler(args)

        store = LocalStore(tmp_path)
        manifest = json.loads(store.get_bytes(f"runs/gate/{RENDER_DAY.isoformat()}/run.json"))
        (metric,) = [m for m in manifest["metrics"] if m["name"] == "gate_clauses_met_ratio"]
        assert metric["value"] == 0.0
        assert not metric["status"].startswith("N/A")


#: One week, by ruling. A daily `trigger-undeclared` check covers what a second week would show.
PHASE0_WINDOW = [FRIDAY - dt.timedelta(weeks=n) for n in reversed(range(1))]


def _legacy_week(
    anchor: dt.date,
    *,
    runs: int = 1,
    skips: int = 2,
    topic: str | None = None,
    with_topic_field: bool = True,
    reruns: tuple[str, ...] = (),
    run_status: str = "SUCCEEDED",
) -> dict:
    """One filed week in the `legacy-weekly-executions.v2` shape.

    `skips` defaults to 2 because the live schedule fires three times a week and two of those
    stop at `WeeklyRunDayGate`. `topic` is the `sns_topic_arn` that every execution declared.
    `with_topic_field=False` drops the field, as in documents that predate it.
    """
    if topic is None:
        topic = f"arn:aws:sns:us-east-1:acct:{muted_alerts_topic_name()}"
    day = anchor.isoformat()
    executions = (
        [
            {
                "name": f"uuid_skip_{n}",
                "start": f"{day}T09:00:49+00:00",
                "stop": f"{day}T09:00:52+00:00",
                "duration_seconds": 3.0,
                "status": "SUCCEEDED",
            }
            for n in range(skips)
        ]
        + [
            {
                "name": f"uuid_run_{n}",
                "start": f"{day}T09:00:49+00:00",
                "stop": f"{day}T14:02:40+00:00",
                "duration_seconds": 18111.0,
                "status": run_status,
            }
            for n in range(runs)
        ]
        + [
            # Reruns carry the paging topic, as real ones do. Muted ones would let the routing
            # clause pass for the wrong reason.
            {
                "name": name,
                "start": f"{day}T09:00:49+00:00",
                "stop": f"{day}T09:35:00+00:00",
                "duration_seconds": 2100.0,
                "status": "FAILED",
                "sns_topic_arn": "arn:aws:sns:us-east-1:acct:test-unwatched-topic",
            }
            for name in reruns
        ]
    )
    if with_topic_field:
        for execution in executions:
            execution.setdefault("sns_topic_arn", topic)
    else:
        for execution in executions:
            execution.pop("sns_topic_arn", None)
    return {
        "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
        "executions_started": len(executions),
        "executions": executions,
        "source": "a filed record, not a live API call",
    }


def _dead_lambda_probe(
    *, alive: tuple[str, ...] = (), cover: tuple[str, ...] | None = None
) -> dict:
    """One filed probe in the `legacy-dead-lambdas.v1` shape.

    `alive` names the functions that still exist. `cover` limits which names the probe answered.
    """
    names = LEGACY_DEAD_LAMBDA_NAMES if cover is None else cover
    return {
        "schema_version": LEGACY_DEAD_LAMBDAS_SCHEMA_VERSION,
        "probed_at": "2026-08-29T15:00:00+00:00",
        "region": "us-east-1",
        "functions": [{"name": name, "present": name in alive} for name in names],
        "source": "a filed record, not a live API call",
    }


def _acceptance_document(
    *,
    tag_clause_met: bool = True,
    versioning: str | None = "Enabled",
    with_met_clauses: bool = True,
) -> dict:
    """One filed §2 acceptance reading in `acceptance_reading_key`'s shape."""
    met = ["TestAlerting::test_there_are_exactly_two_page_conditions"]
    unmet = []
    (met if tag_clause_met else unmet).append(V2_TAG_ACCEPTANCE_CLAUSE_ID)
    document: dict = {
        "met": len(met),
        "unmet": len(unmet),
        "unmeasurable": 0,
        "commit": "0" * 40,
        "measured_at": "2026-08-28T12:00:00+00:00",
        "unmet_clauses": sorted(unmet),
        "unmeasurable_clauses": [],
    }
    if with_met_clauses:
        document["met_clauses"] = sorted(met)
    if versioning is not None:
        document["store_versioning"] = versioning
    return document


def _seed_phase0_met(tmp_path, starts: int = 1) -> LocalStore:
    """A store that satisfies every phase-0 clause that reads the store.

    `starts` counts the executions that pass `WeeklyRunDayGate`, not raw starts. The
    acceptance-suite clause reads the committed ratchet instead of the store.
    """
    store = LocalStore(tmp_path)
    for day in PHASE0_WINDOW:
        anchor = weekly_anchor(day)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=starts),
        )
        _put(store, legacy_dead_lambdas_key(anchor.isoformat()), _dead_lambda_probe())
    _put(store, acceptance_reading_key(PHASE0_WINDOW[-1].isoformat()), _acceptance_document())
    return store


def _clause(result, name: str):
    return next(c for c in result.clauses if c.name == name)


class TestPhaseZeroIsRegisteredAtAll:
    """Without a phase-0 gate, phase 1 renders OUT_OF_ORDER and nothing can clear it."""

    def test_phase0_has_a_clause_list_and_the_ladder_rung_names_it(self) -> None:
        assert "phase0" in GATES
        assert PHASES[0].id == "phase0"
        assert PHASES[0].gate == "phase0"

    def test_the_window_is_the_one_week_brian_ruled_and_phase_four_keeps_two(
        self, tmp_path
    ) -> None:
        """Phase 0 asks whether a live pipeline is quiet, and phase 4 whether it is gone. Narrowing
        phase 0's window must not narrow phase 4's.
        """
        assert GATES["phase0"][0] == 1
        assert GATES["phase4"][0] == 2
        result = evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY)
        assert result.window == PHASE0_WINDOW


class TestPhaseZeroOldWeeklyCadence:
    def test_an_unfiled_count_is_unmet_with_the_missing_key_named(self, tmp_path) -> None:
        """A count that nobody filed is unmet and names its key. The gate makes no live call to get
        it.
        """
        result = evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert not clause.met
        assert legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat()) in clause.detail
        assert not result.met

    def test_two_quiet_weeks_meet_the_clause_and_the_gate(self, tmp_path, monkeypatch) -> None:
        from conftest import ActiveCostAllocationTag  # noqa: PLC0415 - local to the test

        import crucible.gate as gate_module  # noqa: PLC0415 - local to the test

        monkeypatch.setattr(gate_module, "_ce_client", lambda: ActiveCostAllocationTag())
        result = evaluate(_seed_phase0_met(tmp_path), gate="phase0", trading_day=FRIDAY)
        assert _clause(result, "old_weekly_within_cadence").met
        assert result.met, result.render()

    def test_a_week_of_failed_runs_is_unmet_until_one_succeeds(self, tmp_path) -> None:
        """Any number of failed runs is unmet and names them. One success among them meets the
        clause.
        """
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=3, run_status="FAILED"),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert not clause.met
        assert not clause.unmeasurable
        assert "3 gate-passing execution(s), 0 SUCCEEDED" in clause.detail
        assert "uuid_run_0: FAILED" in clause.detail
        assert "fix and rerun" in clause.detail
        assert not result.met

        document = _legacy_week(anchor, runs=3, run_status="FAILED")
        document["executions"].append(
            {
                "name": "manual-rerun-after-fix",
                "start": f"{anchor.isoformat()}T18:00:00+00:00",
                "stop": f"{anchor.isoformat()}T23:00:00+00:00",
                "duration_seconds": 18000.0,
                "status": "SUCCEEDED",
                "sns_topic_arn": f"arn:aws:sns:us-east-1:acct:{muted_alerts_topic_name()}",
            }
        )
        document["executions_started"] = len(document["executions"])
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert clause.met, clause.detail
        assert "at least 1 SUCCEEDED" in clause.detail
        assert ">= 1 gate-passing execution" in clause.detail

    @staticmethod
    def _partial_week(anchor: dt.date, *runs: tuple[str, str, dict, list[str]]) -> dict:
        """A week of failed gate-passing runs, each with a per-stage record."""
        document = _legacy_week(anchor, runs=0)
        for name, status, stages, flags in runs:
            document["executions"].append(
                {
                    "name": name,
                    "start": f"{anchor.isoformat()}T09:00:49+00:00",
                    "stop": f"{anchor.isoformat()}T12:00:00+00:00",
                    "duration_seconds": 10751.0,
                    "status": status,
                    "sns_topic_arn": f"arn:aws:sns:us-east-1:acct:{muted_alerts_topic_name()}",
                    "skip_flags": flags,
                    "stage_scope": {
                        "degraded": False,
                        "stages": {
                            stage: {"disposition": d, "disabled_by": by}
                            for stage, (d, by) in stages.items()
                        },
                    },
                }
            )
        document["executions_started"] = len(document["executions"])
        return document

    def test_partial_runs_that_together_complete_the_week_meet_it(self, tmp_path) -> None:
        """Runs that each stopped short but together completed every stage make a successful week.
        The preset `skip_parity` stage does not count against it.
        """
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        rerun = f"watch-rerun-{anchor.isoformat()}-1"
        document = self._partial_week(
            anchor,
            (
                "scheduled",
                "FAILED",
                {
                    "DataPhase1": ("ENABLED_COMPLETED", None),
                    "Backtester": ("ENABLED_FAILED", None),
                    "Evaluator": ("NOT_REACHED", None),
                    "Parity": ("DISABLED", "skip_parity"),
                },
                ["skip_parity"],
            ),
            (
                rerun,
                "FAILED",
                {
                    "DataPhase1": ("DISABLED", "skip_data_phase"),
                    "Backtester": ("ENABLED_COMPLETED", None),
                    "Evaluator": ("ENABLED_COMPLETED", None),
                    "Parity": ("DISABLED", "skip_parity"),
                },
                ["skip_parity", "skip_data_phase"],
            ),
        )
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert clause.met, clause.detail
        assert "partial runs complete the cycle: 3 stage(s) completed and 1 disabled" in (
            clause.detail
        )
        assert "TOGETHER completed every stage" in clause.requirement

    def test_a_stage_only_a_rerun_skipped_was_never_run_and_fails(self, tmp_path) -> None:
        """A stage that the scheduled run never reached and the rerun switched off was never run.
        The week stays unmet and names the stage.
        """
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        document = self._partial_week(
            anchor,
            (
                "scheduled",
                "FAILED",
                {"DataPhase1": ("ENABLED_FAILED", None), "Evaluator": ("NOT_REACHED", None)},
                [],
            ),
            (
                f"watch-rerun-{anchor.isoformat()}-1",
                "SUCCEEDED",
                {
                    "DataPhase1": ("DISABLED", "skip_data_phase"),
                    "Evaluator": ("ENABLED_COMPLETED", None),
                },
                ["skip_data_phase"],
            ),
        )
        # A rerun's success never stands in for the week: the scheduled run's failed stage was never
        # completed.
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met, clause.detail
        assert "DataPhase1 ENABLED_FAILED (scheduled)" in clause.detail

        document["executions"][-1]["status"] = "FAILED"
        document["executions"][-1]["stage_scope"]["stages"]["Evaluator"] = {
            "disposition": "ENABLED_COMPLETED",
            "disabled_by": None,
        }
        document["executions"][-1]["stage_scope"]["stages"]["Ranker"] = {
            "disposition": "DISABLED",
            "disabled_by": "skip_ranker",
        }
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert "0 SUCCEEDED" in clause.detail
        assert "DataPhase1 ENABLED_FAILED (scheduled)" in clause.detail
        assert "Ranker DISABLED by skip_ranker" in clause.detail

    def test_a_week_without_per_stage_records_cannot_be_combined(self, tmp_path) -> None:
        """Every week filed before the ruling carries no `stage_scope`. Such a
        week grades exactly as before, and says why it could not combine."""
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=2, run_status="FAILED"),
        )
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert "no per-stage record filed for uuid_run_0" in clause.detail

    def test_a_degraded_or_malformed_stage_record_is_never_combined(self, tmp_path) -> None:
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        document = self._partial_week(
            anchor, ("scheduled", "FAILED", {"Evaluator": ("ENABLED_COMPLETED", None)}, [])
        )
        document["executions"][-1]["stage_scope"]["degraded"] = True
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert "per-stage record is degraded for scheduled" in clause.detail

        document["executions"][-1]["stage_scope"] = {
            "degraded": False,
            "stages": {"Evaluator": {"disposition": "DONE"}},
        }
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert "disposition 'DONE' is outside" in clause.detail

    def test_a_succeeded_rerun_alone_is_not_a_successful_week(self, tmp_path) -> None:
        """A rerun can succeed with most stages skipped, so only the combined stage record
        counts.
        """
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        document = _legacy_week(anchor, runs=1, run_status="FAILED")
        document["executions"].append(
            {
                "name": f"watch-rerun-{anchor.isoformat()}-3",
                "start": f"{anchor.isoformat()}T18:00:00+00:00",
                "stop": f"{anchor.isoformat()}T18:40:00+00:00",
                "duration_seconds": 2400.0,
                "status": "SUCCEEDED",
                "sns_topic_arn": f"arn:aws:sns:us-east-1:acct:{muted_alerts_topic_name()}",
            }
        )
        document["executions_started"] = len(document["executions"])
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met, clause.detail
        assert "0 SUCCEEDED" in clause.detail
        assert "no per-stage record filed" in clause.detail

    def test_a_still_running_rerun_is_not_yet_a_success(self, tmp_path) -> None:
        """A RUNNING execution counts as a gate-passing run but not as a success."""
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        document = _legacy_week(anchor, runs=1, run_status="FAILED")
        document["executions"].append(
            {
                "name": "manual-rerun-in-flight",
                "start": f"{anchor.isoformat()}T18:00:00+00:00",
                "stop": None,
                "duration_seconds": None,
                "status": "RUNNING",
                "sns_topic_arn": f"arn:aws:sns:us-east-1:acct:{muted_alerts_topic_name()}",
            }
        )
        document["executions_started"] = len(document["executions"])
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert "2 gate-passing execution(s), 0 SUCCEEDED" in clause.detail
        assert "manual-rerun-in-flight: RUNNING" in clause.detail

    def test_the_sole_window_week_must_answer_the_ruled_question(self, tmp_path) -> None:
        """A `v1` document does not answer the question, so it is unmeasurable with the reason
        named.
        """
        store = LocalStore(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat()),
            {"executions_started": 1},
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert not clause.met
        assert clause.unmeasurable
        assert (
            legacy_weekly_executions_key(weekly_anchor(PHASE0_WINDOW[0]).isoformat())
            in clause.detail
        )

    def test_a_week_with_no_gate_passing_run_is_unmet_not_met(self, tmp_path) -> None:
        """A week in which the weekly pipeline never ran must not pass an "at most one" rule."""
        store = LocalStore(tmp_path)
        for day in PHASE0_WINDOW:
            anchor = weekly_anchor(day)
            _put(
                store,
                legacy_weekly_executions_key(anchor.isoformat()),
                _legacy_week(anchor, runs=0, skips=2),
            )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert not clause.met
        # Unmeasurable would hide a missing weekly run behind the symbol for an unreadable document.
        assert not clause.unmeasurable
        assert "did not run this week" in clause.detail
        assert not result.met

    def test_every_week_of_the_window_is_named_as_evidence(self, tmp_path) -> None:
        result = evaluate(_seed_phase0_met(tmp_path), gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert set(clause.evidence) == {
            legacy_weekly_executions_key(weekly_anchor(d).isoformat()) for d in PHASE0_WINDOW
        }

    def test_the_evidence_key_is_the_same_whatever_day_the_gate_is_read_on(self, tmp_path) -> None:
        """The ladder renders daily and the producer files weekly. A key from the raw day would be
        met on one weekday and unmet on the others.
        """
        store = LocalStore(tmp_path)
        readings = {
            day: _clause(
                evaluate(store, gate="phase0", trading_day=dt.date.fromisoformat(day)),
                "old_weekly_within_cadence",
            ).evidence
            for day in ("2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04")
        }
        assert len(set(readings.values())) == 1, readings

    def test_the_week_that_has_not_closed_yet_is_not_asked_for(self) -> None:
        """The anchor is strictly before the read day. The current week's document does not exist
        until its close has passed, so asking for it would make the clause flap.
        """
        assert weekly_anchor(dt.date(2026, 9, 4)) == dt.date(2026, 8, 28)
        assert weekly_anchor(dt.date(2026, 9, 5)) == dt.date(2026, 9, 4)

    def test_two_window_weeks_collapsing_onto_one_anchor_is_unmet(
        self, tmp_path, monkeypatch
    ) -> None:
        """One document graded twice is half the evidence the clause claims.

        It reads the clause at two weeks, which phase 4 uses, because phase 0's single week
        cannot collapse.
        """
        from crucible import gate as gate_module

        monkeypatch.setattr("crucible.gate.weekly_anchor", lambda day: FRIDAY)
        clause = gate_module._clause_old_weekly_within_cadence(
            LocalStore(tmp_path),
            [FRIDAY - dt.timedelta(weeks=n) for n in reversed(range(2))],
            minimum=0,
        )
        assert not clause.met
        assert "collapsed" in clause.detail

    def test_a_malformed_filed_count_is_a_red_reading_not_an_exception(self, tmp_path) -> None:
        """A producer outside this repository writes this document. A malformed one must not stop
        the gate, the ladder and the board from publishing.
        """
        store = _seed_phase0_met(tmp_path)
        key = legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat())
        _put(
            store,
            key,
            {
                "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
                "executions": [],
                "count": 1,
            },
        )
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert key in clause.detail
        assert "executions_started" in clause.detail

    def test_a_count_that_is_not_a_whole_number_of_starts_is_malformed(self, tmp_path) -> None:
        """`True` is an `int` in Python and would otherwise count as one start."""
        store = _seed_phase0_met(tmp_path)
        key = legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat())
        _put(
            store,
            key,
            {
                "schema_version": LEGACY_WEEKLY_EXECUTIONS_SCHEMA_VERSION,
                "executions": [],
                "executions_started": True,
            },
        )
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (b"{not json", "not readable JSON"),
            (b"[1, 2]", "parsed to list"),
            (b"null", "literal `null`"),
            (b'"1"', "parsed to str"),
        ],
        ids=["truncated json", "a list", "literal null", "a bare string"],
    )
    def test_every_malformed_body_is_a_red_reading_not_an_exception(
        self, tmp_path, body: bytes, expected: str
    ) -> None:
        """No malformed body may raise out of `evaluate`."""
        store = _seed_phase0_met(tmp_path)
        key = legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat())
        store.put_bytes(key, body)
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert not clause.met
        assert key in clause.detail
        assert expected in clause.detail

    def test_present_but_null_is_unreadable_not_absent(self, tmp_path) -> None:
        """The key exists, so "no filed count" would send the operator to build a producer that
        runs.
        """
        store = _seed_phase0_met(tmp_path)
        key = legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat())
        store.put_bytes(key, b"null")
        clause = _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )
        assert "no filed count" not in clause.detail
        assert "unreadable, not absent" in clause.detail

    def test_a_malformed_document_does_not_take_the_ladder_down_with_it(self, tmp_path) -> None:
        """The doctrine both modules state: an unreadable input is a red
        READING on the surface, never absence from it."""
        store = _seed_phase0_met(tmp_path)
        # Bytes that do not parse, not an object with a wrong field.
        store.put_bytes(
            legacy_weekly_executions_key(weekly_anchor(FRIDAY).isoformat()), b"{not json"
        )
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        # UNMEASURABLE because this key also feeds `old_alerts_muted`, which cannot ask its question
        # of an unparseable document. What matters is that the ladder renders and the row is not
        # MET.
        assert rows["phase0"]["state"] == "UNMEASURABLE"
        assert rows["phase0"]["clauses_total"] == 5


def _fake_acceptance_tree(
    tmp_path, monkeypatch, *, met: list[str], unmet: dict[str, str], define: list[str] | None = None
) -> None:
    """A ratchet and the suite it describes, both under `tmp_path`.

    Both globals are redirected, or the test would grade the real suite against a synthetic
    ratchet.
    """
    suite = tmp_path / "acceptance"
    suite.mkdir(exist_ok=True)
    defined = [*met, *unmet] if define is None else define
    body: list[str] = []
    for cid in defined:
        cls, method = cid.split("[", 1)[0].split("::")
        body.append(f"class {cls}:\n    def {method}(self):\n        raise AssertionError")
    (suite / "test_generated.py").write_text("\n\n".join(body) + "\n", encoding="utf-8")
    ratchet = suite / "ratchet.json"
    ratchet.write_text(json.dumps({"met": met, "unmet": unmet}), encoding="utf-8")
    monkeypatch.setattr("crucible.gate.ACCEPTANCE_RATCHET_PATH", ratchet)
    monkeypatch.setattr("crucible.gate.ACCEPTANCE_SUITE_DIR", suite)


class TestPhaseZeroAcceptanceSuite:
    def test_the_clause_reads_the_committed_ratchet_of_this_repository(self, tmp_path) -> None:
        """The clause reads the real `tests/acceptance/ratchet.json`."""
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert clause.met, clause.detail
        assert str(ACCEPTANCE_RATCHET_PATH) in clause.evidence
        committed = json.loads(ACCEPTANCE_RATCHET_PATH.read_text(encoding="utf-8"))
        assert f"{len(committed['met']) + len(committed['unmet'])} §2 clauses" in clause.detail

    def test_an_absent_ratchet_is_unmet_with_the_path_named(self, tmp_path, monkeypatch) -> None:
        """A wheel install ships no `tests/`. That is an absence, and an
        absence is never a pass."""
        missing = tmp_path / "nowhere" / "ratchet.json"
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_RATCHET_PATH", missing)
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert str(missing) in clause.detail

    def test_a_ratchet_naming_no_clauses_is_dark_not_green(self, tmp_path, monkeypatch) -> None:
        """`all([])` again: an empty clause set would otherwise satisfy every
        assertion about the clauses it contains."""
        _fake_acceptance_tree(tmp_path, monkeypatch, met=[], unmet={})
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "no clauses" in clause.detail

    def test_an_unmet_clause_with_no_stated_reason_fails(self, tmp_path, monkeypatch) -> None:
        """ "Failing honestly" is the requirement. A red board whose rows say
        nothing about why is the same absence as no board."""
        _fake_acceptance_tree(
            tmp_path, monkeypatch, met=["TestX::test_a"], unmet={"TestX::test_b": "   "}
        )
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "TestX::test_b" in clause.detail

    def test_a_suite_that_went_fully_green_still_meets_the_clause(
        self, tmp_path, monkeypatch
    ) -> None:
        """The clause asks that the acceptance clauses were written. Requiring red ones would make
        it unmet on the day the system satisfies them.
        """
        _fake_acceptance_tree(tmp_path, monkeypatch, met=["TestX::test_a"], unmet={})
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert clause.met, clause.detail

    def test_a_ratchet_beside_a_DELETED_suite_is_unmet(self, tmp_path, monkeypatch) -> None:
        """A ratchet that still parses must not meet the clause when the suite is gone."""
        _fake_acceptance_tree(
            tmp_path, monkeypatch, met=["TestX::test_a"], unmet={"TestX::test_b": "phase 3"}
        )
        for module in (tmp_path / "acceptance").glob("test_*.py"):
            module.unlink()
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "defined nowhere" in clause.detail
        assert "TestX::test_a" in clause.detail

    def test_a_clause_the_suite_defines_but_the_ratchet_omits_is_unmet(
        self, tmp_path, monkeypatch
    ) -> None:
        """The other direction, and the quieter one: a clause added to the
        suite and never recorded is a clause no reading is held to."""
        _fake_acceptance_tree(
            tmp_path,
            monkeypatch,
            met=["TestX::test_a"],
            unmet={},
            define=["TestX::test_a", "TestX::test_unrecorded"],
        )
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "TestX::test_unrecorded" in clause.detail

    def test_an_absent_suite_directory_is_unmet(self, tmp_path, monkeypatch) -> None:
        _fake_acceptance_tree(tmp_path, monkeypatch, met=["TestX::test_a"], unmet={})
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_SUITE_DIR", tmp_path / "gone")
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "not here" in clause.detail

    def test_a_parametrised_clause_id_matches_the_method_that_defines_it(
        self, tmp_path, monkeypatch
    ) -> None:
        """A source parse cannot see `[case]`, but the ratchet's ids carry it."""
        _fake_acceptance_tree(
            tmp_path,
            monkeypatch,
            met=["TestFault::test_each[a data source withheld]"],
            unmet={},
            define=["TestFault::test_each"],
        )
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert clause.met, clause.detail


class TestPhaseZeroSaysWhatItDoesNotGrade:
    """A gate that grades only some of its phase's deliverables must say so wherever its reading
    shows.
    """

    def test_the_coverage_line_is_on_the_reading_and_on_the_durable_artifact(
        self, tmp_path
    ) -> None:
        result = evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY)
        assert "5 of 5" in result.coverage, result.coverage
        assert "not gate-readable" not in result.coverage, result.coverage
        assert result.to_dict()["coverage"] == result.coverage
        assert result.coverage in result.render()
        for deliverable in PHASE0_DELIVERABLES:
            if deliverable.graded_by is None:
                assert deliverable.id in result.coverage

    def test_every_deliverable_has_a_clause_in_the_reading(self, tmp_path) -> None:
        """Every phase-0 deliverable is graded by a clause."""
        result = evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY)
        graded = {d.graded_by for d in PHASE0_DELIVERABLES}
        assert None not in graded
        assert graded <= {c.name for c in result.clauses}

    def test_the_ladder_row_detail_carries_the_full_coverage_claim(
        self, tmp_path, monkeypatch
    ) -> None:
        """The ladder row itself says how much of the phase the gate grades."""
        from conftest import ActiveCostAllocationTag  # noqa: PLC0415 - local to the test

        import crucible.gate as gate_module  # noqa: PLC0415 - local to the test

        monkeypatch.setattr(gate_module, "_ce_client", lambda: ActiveCostAllocationTag())
        store = _seed_phase0_met(tmp_path)
        rows = {r["phase"]: r for r in build_ladder(store, trading_day=FRIDAY).to_dict()["phases"]}
        assert rows["phase0"]["state"] == "MET", rows["phase0"]["detail"]
        assert "5 of 5" in rows["phase0"]["detail"]

    def test_a_gate_with_no_declared_deliverables_RAISES(self) -> None:
        """An undeclared gate must not look the same as one that grades everything."""
        with pytest.raises(ValueError, match="no entry in GATE_DELIVERABLES"):
            coverage_note("phase6_unregistered", [])

    def test_every_phase_in_PHASES_has_a_GATE_DELIVERABLES_entry(self) -> None:
        """A phase registered without a deliverables table fails here, not on a live reading."""
        gates = {p.gate for p in PHASES if p.gate is not None}
        assert gates == set(GATE_DELIVERABLES)

    @pytest.mark.parametrize("gate", ["phase1", "phase2", "phase3", "phase4", "phase5"])
    def test_every_registered_phases_deliverable_table_agrees_with_its_clause_list(
        self, tmp_path, monkeypatch, gate: str
    ) -> None:
        """`coverage_note` must not raise for any registered gate."""
        monkeypatch.setenv("CRUCIBLE_MUTED_TOPIC", "muted-test-topic")
        result = evaluate(LocalStore(tmp_path), gate=gate, trading_day=RENDER_DAY)
        assert result.coverage is not None
        tracker = next(p.tracker for p in PHASES if p.gate == gate)
        assert tracker in result.coverage
        for deliverable in GATE_DELIVERABLES[gate]:
            if deliverable.graded_by is None:
                assert deliverable.reason.strip(), deliverable.id
                assert deliverable.id in result.coverage
            else:
                assert not deliverable.reason
                assert deliverable.graded_by in {c.name for c in result.clauses}

    def test_a_deliverable_naming_a_clause_the_reading_lacks_RAISES(self) -> None:
        """Renaming or dropping a clause must not quietly shrink what the gate grades."""
        with pytest.raises(ValueError, match="old_weekly_once_per_week"):
            coverage_note("phase0", [])

    def test_a_deliverable_added_with_no_decision_RAISES(self, monkeypatch) -> None:
        monkeypatch.setitem(
            GATE_DELIVERABLES,
            "phase0",
            (*PHASE0_DELIVERABLES, Deliverable("a_sixth_thing", "unruled", None, "")),
        )
        with pytest.raises(ValueError, match="a_sixth_thing"):
            evaluate(LocalStore("/tmp"), gate="phase0", trading_day=FRIDAY)

    def test_every_ungraded_deliverable_carries_a_written_reason(self) -> None:
        for deliverable in PHASE0_DELIVERABLES:
            if deliverable.graded_by is None:
                assert deliverable.reason.strip(), deliverable.id
            else:
                assert not deliverable.reason


class TestTheAcceptanceReadIsAlsoGuarded:
    """The ratchet and the suite are edited by hand. A malformed one must not stop the ladder."""

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (b"{not json", "not readable JSON"),
            (b"[1, 2]", "parsed to list"),
            (b"null", "literal `null`"),
            (b'{"met": []}', "`unmet` is NoneType"),
            (b'{"met": [], "unmet": ["A::test_a"]}', "`unmet` is list"),
            (b'{"met": "A::test_a", "unmet": {}}', "`met` is str"),
        ],
        ids=[
            "truncated json",
            "a list",
            "literal null",
            "no unmet field",
            "unmet is a list",
            "met is a string",
        ],
    )
    def test_a_malformed_ratchet_is_a_red_clause_not_an_exception(
        self, tmp_path, monkeypatch, body: bytes, expected: str
    ) -> None:
        ratchet = tmp_path / "ratchet.json"
        ratchet.write_bytes(body)
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_RATCHET_PATH", ratchet)
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_SUITE_DIR", tmp_path)
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert expected in clause.detail

    def test_a_malformed_ratchet_does_not_take_the_ladder_down_with_it(
        self, tmp_path, monkeypatch
    ) -> None:
        ratchet = tmp_path / "ratchet.json"
        ratchet.write_bytes(b"{not json")
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_RATCHET_PATH", ratchet)
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_SUITE_DIR", tmp_path)
        rows = {
            r["phase"]: r
            for r in build_ladder(LocalStore(tmp_path), trading_day=FRIDAY).to_dict()["phases"]
        }
        # The store is empty, so the clauses that read it make the row UNMEASURABLE. It must never
        # be MET.
        assert rows["phase0"]["state"] == "UNMEASURABLE"
        assert rows["phase0"]["clauses_total"] == 5

    def test_a_suite_module_that_does_not_parse_is_a_red_clause(
        self, tmp_path, monkeypatch
    ) -> None:
        """A suite that does not parse is an unknown set of clauses, never an empty one."""
        _fake_acceptance_tree(tmp_path, monkeypatch, met=["TestX::test_a"], unmet={})
        (tmp_path / "acceptance" / "test_broken.py").write_text("class Test(:\n", encoding="utf-8")
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "test_broken.py could not be parsed" in clause.detail
        assert "SyntaxError" in clause.detail


class TestTheSourceScanSeesWhatPytestCollects:
    """A test that the scan misses gives a false UNMET, and the phase can then never exit."""

    def test_an_inherited_test_is_collected_under_the_CHILDS_name(
        self, tmp_path, monkeypatch
    ) -> None:
        """pytest collects `TestChild::test_inherited`, so the scan must report that name."""
        suite = tmp_path / "acceptance"
        suite.mkdir()
        (suite / "test_inherit.py").write_text(
            "class TestBase:\n"
            "    def test_inherited(self):\n"
            "        raise AssertionError\n"
            "\n"
            "\n"
            "class TestChild(TestBase):\n"
            "    def test_own(self):\n"
            "        raise AssertionError\n",
            encoding="utf-8",
        )
        ratchet = suite / "ratchet.json"
        ratchet.write_text(
            json.dumps(
                {
                    "met": [
                        "TestBase::test_inherited",
                        "TestChild::test_inherited",
                        "TestChild::test_own",
                    ],
                    "unmet": {},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_RATCHET_PATH", ratchet)
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_SUITE_DIR", suite)
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert clause.met, clause.detail

    def test_a_base_class_in_another_module_of_the_suite_is_resolved(
        self, tmp_path, monkeypatch
    ) -> None:
        suite = tmp_path / "acceptance"
        suite.mkdir()
        (suite / "test_base.py").write_text(
            "class TestShared:\n    def test_shared(self):\n        raise AssertionError\n",
            encoding="utf-8",
        )
        (suite / "test_child.py").write_text(
            "class TestUser(TestShared):\n    def test_own(self):\n        raise AssertionError\n",
            encoding="utf-8",
        )
        ratchet = suite / "ratchet.json"
        ratchet.write_text(
            json.dumps(
                {
                    "met": [
                        "TestShared::test_shared",
                        "TestUser::test_shared",
                        "TestUser::test_own",
                    ],
                    "unmet": {},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_RATCHET_PATH", ratchet)
        monkeypatch.setattr("crucible.gate.ACCEPTANCE_SUITE_DIR", suite)
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert clause.met, clause.detail

    def test_a_module_level_test_function_is_NAMED_not_invisible(
        self, tmp_path, monkeypatch
    ) -> None:
        """The ratchet's `Class::method` ids cannot record a module-level test, so the clause is
        unmet and names it.
        """
        _fake_acceptance_tree(tmp_path, monkeypatch, met=["TestX::test_a"], unmet={})
        (tmp_path / "acceptance" / "test_loose.py").write_text(
            "def test_loose():\n    raise AssertionError\n", encoding="utf-8"
        )
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert not clause.met
        assert "test_loose.py::test_loose" in clause.detail

    def test_the_requirement_states_exactly_what_the_scan_can_see(self, tmp_path) -> None:
        """The requirement names the one shape that a static parse cannot see."""
        clause = _clause(
            evaluate(LocalStore(tmp_path), gate="phase0", trading_day=FRIDAY),
            "acceptance_suite_committed",
        )
        assert SOURCE_SCAN_SCOPE in clause.requirement
        assert "inherit" in clause.requirement
        assert "setattr" in clause.requirement


class TestARerunIsGradedAgainstTheWeekItRetries:
    """A rerun often starts in the calendar week after the cycle it retries. It is assigned by the
    week in its name, so that it does not fail a week in which nothing went wrong.
    """

    def test_a_rerun_of_another_week_does_not_fail_this_weeks_cadence(self, tmp_path) -> None:
        anchor = weekly_anchor(FRIDAY)
        other = (anchor - dt.timedelta(weeks=1)).isoformat()
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(
                anchor, runs=1, reruns=(f"watch-rerun-{other}-1", f"watch-rerun-{other}-2")
            ),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert clause.met, clause.detail

    def test_it_is_named_on_the_reading_even_when_the_clause_is_met(self, tmp_path) -> None:
        """An execution that is not graded here must still be visible."""
        anchor = weekly_anchor(FRIDAY)
        other = (anchor - dt.timedelta(weeks=1)).isoformat()
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=1, reruns=(f"watch-rerun-{other}-1",)),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert clause.met
        assert other in clause.detail
        assert "attributed there" in clause.detail

    def test_a_rerun_of_THIS_week_is_permitted_at_phase_0_and_named(self, tmp_path) -> None:
        """A rerun in the graded week does not fail phase 0, but the reading names it."""
        anchor = weekly_anchor(FRIDAY)
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=1, reruns=(f"watch-rerun-{anchor.isoformat()}-1",)),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert clause.met, clause.detail
        assert "watch-rerun" in clause.detail
        assert "permitted" in clause.detail

    def test_a_rerun_of_THIS_week_still_fails_phase_4(self, tmp_path) -> None:
        """The narrowing is phase 0's alone. Phase 4 grades a decommissioned
        pipeline, where any execution — a rerun included — is the finding."""
        anchor = weekly_anchor(FRIDAY)
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=0, skips=0, reruns=(f"watch-rerun-{anchor.isoformat()}-1",)),
        )
        from crucible import gate as gate_module

        clause = gate_module._clause_old_weekly_within_cadence(
            store, [FRIDAY], maximum=0, minimum=0, skips_count_as_runs=True
        )
        assert not clause.met
        assert "a rerun issuer fails" in clause.detail

    def test_an_unparseable_rerun_name_is_attributed_to_the_week_it_was_filed_under(
        self, tmp_path
    ) -> None:
        """A rerun name without a week belongs to the week it was filed under, the only one sure to
        read it.
        """
        anchor = weekly_anchor(FRIDAY)
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=1, reruns=("watch-rerun-recovery",)),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_weekly_within_cadence")
        assert "watch-rerun-recovery" in clause.detail
        from crucible import gate as gate_module

        strict = gate_module._clause_old_weekly_within_cadence(
            store, [FRIDAY], maximum=None, minimum=1
        )
        assert not strict.met
        assert "watch-rerun-recovery" in strict.detail

    def test_a_rerun_of_another_week_does_not_fail_this_weeks_routing(self, tmp_path) -> None:
        """The cadence and routing clauses must agree about which executions belong to a week."""
        anchor = weekly_anchor(FRIDAY)
        other = (anchor - dt.timedelta(weeks=1)).isoformat()
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=1, reruns=(f"watch-rerun-{other}-1",)),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_alerts_muted")
        assert clause.met, clause.detail
        assert "attributed there" in clause.detail

    def test_a_rerun_of_THIS_week_still_fails_the_routing_clause(self, tmp_path) -> None:
        anchor = weekly_anchor(FRIDAY)
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=1, reruns=(f"watch-rerun-{anchor.isoformat()}-1",)),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_alerts_muted")
        assert not clause.met
        assert "test-unwatched-topic" in clause.detail

    def test_a_week_of_nothing_but_other_weeks_reruns_is_unmeasurable_for_routing(
        self, tmp_path
    ) -> None:
        """Not MET. The week declared no routing of its own, and routing can
        never be read from an absence — the same refusal an empty week gets."""
        anchor = weekly_anchor(FRIDAY)
        other = (anchor - dt.timedelta(weeks=1)).isoformat()
        store = _seed_phase0_met(tmp_path)
        _put(
            store,
            legacy_weekly_executions_key(anchor.isoformat()),
            _legacy_week(anchor, runs=0, skips=0, reruns=(f"watch-rerun-{other}-1",)),
        )
        result = evaluate(store, gate="phase0", trading_day=FRIDAY)
        clause = _clause(result, "old_alerts_muted")
        assert not clause.met
        assert clause.unmeasurable

    def test_the_two_clauses_share_one_attribution_implementation(self) -> None:
        """Both call `rerun_names_another_week`. A second copy is how the two
        readers drift into grading two different weeks under one anchor."""
        import inspect

        from crucible import gate as gate_module

        source = inspect.getsource(gate_module._clause_old_alerts_muted)
        assert "rerun_names_another_week(" in source
        assert "LEGACY_WEEKLY_RERUN_NAME_RE" not in source


class TestEveryLlmArmClauseIsControlArmIsRegisterBacked:
    """The registered control flag outranks a match on the control's name. Otherwise a real recipe
    that shares the name (``control_planted_r``) drops out of the LLM-arm join, and the clause
    reads UNMEASURABLE.
    """

    def _seed_collision(self, store: LocalStore, *, real_control: bool) -> str:
        """Register slot r's planted control beside a filed recipe that has the same bare name.

        ``real_control`` is the filed recipe's control flag. Only that recipe is synced to the
        strategy tree, and its arm id is returned.
        """
        from nousergon_lib.arena.arms import ArmRegister

        from crucible.slots import get_slot
        from crucible.slots.arms import ArmSpec, write_register

        spec = get_slot("r")
        collider_name = spec.control_arms[0].arm_id  # "control_planted_r"

        register = ArmRegister()
        # The planted control, registered as `register_arms` does in production.
        register, _ = register.register(
            slot="r",
            name="control_planted_r_actual",
            spec={"kind": "planted"},
            created_date="2026-01-02",
            filed_on="2026-01-02",
            control=True,
        )
        # The filed recipe with the same bare name.
        filed = ArmSpec(
            name=collider_name,
            slot="r",
            ranker="momentum_sleeve",
            params={"top_n": 8, "llm_callsite": "research.rank"},
            registered_at="2026-01-02",
            control=real_control,
        )
        register, _ = register.register(
            slot="r",
            name=filed.name,
            spec=filed.spec,
            created_date=filed.registered_at,
            filed_on=filed.registered_at,
            control=real_control,
        )
        write_register(store, "r", register)
        lines = [
            f"name: {filed.name}",
            "slot: r",
            "ranker: momentum_sleeve",
            "registered_at: '2026-01-02'",
            "params:",
            "  top_n: 8",
            "  llm_callsite: research.rank",
        ]
        store.put_bytes(
            strategy_arm_key("r", filed.name), ("\n".join(lines) + "\n").encode("utf-8")
        )
        return filed.arm_id

    def test_a_filed_collider_registered_non_control_is_joined_not_excluded(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import crucible.llm as llm_module
        from crucible import gate as gate_module

        monkeypatch.setattr(
            llm_module,
            "LLM_CALLSITE_REGISTRY",
            # A real `CallSite`, because `crucible.slots.arms` reads its `capability_class`.
            {
                "research.rank": llm_module.CallSite(
                    callsite_id="research.rank",
                    purpose="rank the day's candidates",
                    capability_class="high",
                    max_usd_per_call=0.25,
                    owner="tests.test_gate",
                )
            },
        )

        store = LocalStore(tmp_path)
        arm_id = self._seed_collision(store, real_control=False)
        _put(store, verdict_key(arm_id, FRIDAY.isoformat()), {"status": "ok"})

        clause = gate_module._clause_every_llm_arm_has_a_verdict(store, WINDOW)

        assert clause.met and not clause.unmeasurable, clause.detail
        assert any(verdict_key(arm_id, FRIDAY.isoformat()) == e for e in clause.evidence), (
            "the collider's own verdict key should be part of the reading, proving it "
            f"was joined rather than excluded as a control; got {clause.evidence}"
        )

    def test_a_real_control_registered_control_true_is_still_excluded(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A registered control stays excluded."""
        import crucible.llm as llm_module
        from crucible import gate as gate_module

        monkeypatch.setattr(
            llm_module,
            "LLM_CALLSITE_REGISTRY",
            # A real `CallSite`, because `crucible.slots.arms` reads its `capability_class`.
            {
                "research.rank": llm_module.CallSite(
                    callsite_id="research.rank",
                    purpose="rank the day's candidates",
                    capability_class="high",
                    max_usd_per_call=0.25,
                    owner="tests.test_gate",
                )
            },
        )

        store = LocalStore(tmp_path)
        arm_id = self._seed_collision(store, real_control=True)
        _put(store, verdict_key(arm_id, FRIDAY.isoformat()), {"status": "ok"})

        clause = gate_module._clause_every_llm_arm_has_a_verdict(store, WINDOW)

        # With the control excluded there is nothing left to grade, which must never be a pass.
        assert clause.unmeasurable and not clause.met, clause.detail


class TestARecordedWeeklyRulingIsHonouredAndNamed:
    """A recorded ruling (`legacy/weekly/{anchor}/ruling.json`) can meet the weekly clause.

    It must name who, when, where, on what evidence, and exactly which executions. The failed
    reading is still printed beside it.
    """

    RUNS = ("uuid_run_0", "weekly-rerun-2026-08-22-1")

    def _failed_week(self, store: LocalStore, anchor: dt.date) -> None:
        document = _legacy_week(anchor, runs=1, run_status="FAILED")
        document["executions"].append(
            {
                "name": self.RUNS[1],
                "start": f"{anchor.isoformat()}T13:44:45+00:00",
                "stop": f"{anchor.isoformat()}T17:36:10+00:00",
                "duration_seconds": 13885.0,
                "status": "FAILED",
                "sns_topic_arn": f"arn:aws:sns:us-east-1:acct:{muted_alerts_topic_name()}",
            }
        )
        document["executions_started"] = len(document["executions"])
        _put(store, legacy_weekly_executions_key(anchor.isoformat()), document)

    def _ruling(self, anchor: dt.date, **overrides) -> dict:
        document = {
            "schema_version": LEGACY_WEEKLY_RULING_SCHEMA_VERSION,
            "week": anchor.isoformat(),
            "verdict": "SUCCEEDED",
            "executions": list(self.RUNS),
            "ruled_by": "Brian",
            "ruled_at": f"{(anchor + dt.timedelta(days=1)).isoformat()}T19:11:00Z",
            "ruling_ref": "https://example.invalid/thread/ruling",
            "reason": "every stage ran across the combined reruns; the lock-only degrade counts",
            "evidence": ["acceptance/weekly-evidence.md"],
        }
        document.update(overrides)
        return document

    def _read(self, store: LocalStore):
        return _clause(
            evaluate(store, gate="phase0", trading_day=FRIDAY), "old_weekly_within_cadence"
        )

    def test_without_a_ruling_the_failed_week_is_unmet(self, tmp_path) -> None:
        store = _seed_phase0_met(tmp_path)
        self._failed_week(store, weekly_anchor(FRIDAY))
        clause = self._read(store)
        assert not clause.met
        assert "0 SUCCEEDED" in clause.detail
        assert "ruled SUCCEEDED" not in clause.detail

    def test_a_valid_ruling_meets_the_floor_and_names_itself(self, tmp_path) -> None:
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        self._failed_week(store, anchor)
        _put(store, legacy_weekly_ruling_key(anchor.isoformat()), self._ruling(anchor))
        clause = self._read(store)
        assert clause.met, clause.detail
        # Ruled, never cleared: the failed runs are still printed beside it.
        assert "0 SUCCEEDED (floor 1)" in clause.detail
        assert "uuid_run_0: FAILED" in clause.detail
        assert "ruled SUCCEEDED by Brian at" in clause.detail
        assert "https://example.invalid/thread/ruling" in clause.detail
        assert "evidence: acceptance/weekly-evidence.md" in clause.detail
        assert legacy_weekly_ruling_key(anchor.isoformat()) in clause.evidence
        assert "recorded ruling" in clause.requirement

    @pytest.mark.parametrize(
        ("overrides", "problem"),
        [
            ({"ruled_by": ""}, "field 'ruled_by' is missing or empty"),
            ({"ruling_ref": "a thread somewhere"}, "is not an https link"),
            ({"ruled_at": "yesterday"}, "is not a UTC"),
            ({"evidence": []}, "evidence is not a non-empty list"),
            ({"verdict": "FAILED"}, "verdict is 'FAILED'"),
            ({"week": "2026-08-14"}, "it rules on week '2026-08-14'"),
            ({"schema_version": "v0"}, "schema_version is 'v0'"),
            ({"executions": ["uuid_run_0"]}, "a ruling covers exactly the executions"),
        ],
    )
    def test_an_invalid_ruling_is_named_and_never_honoured(
        self, tmp_path, overrides: dict, problem: str
    ) -> None:
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        self._failed_week(store, anchor)
        _put(store, legacy_weekly_ruling_key(anchor.isoformat()), self._ruling(anchor, **overrides))
        clause = self._read(store)
        assert not clause.met
        assert not clause.unmeasurable
        assert "not honoured" in clause.detail
        assert problem in clause.detail
        assert "0 SUCCEEDED" in clause.detail

    def test_a_ruling_that_is_not_an_object_is_refused(self) -> None:
        assert legacy_weekly_ruling_refusals(
            ["a list"], anchor=weekly_anchor(FRIDAY), executions=[]
        ) == ["the ruling is not a JSON object"]

    def test_a_ruling_does_not_cover_an_execution_filed_after_it(self, tmp_path) -> None:
        """A third run filed under the week after the ruling was made is not
        covered by it, so the week reads UNMET until the ruling is re-made."""
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        self._failed_week(store, anchor)
        _put(store, legacy_weekly_ruling_key(anchor.isoformat()), self._ruling(anchor))
        key = legacy_weekly_executions_key(anchor.isoformat())
        document = json.loads(store.get_bytes(key))
        document["executions"].append(dict(document["executions"][-1], name="later-run"))
        document["executions_started"] += 1
        _put(store, key, document)
        clause = self._read(store)
        assert not clause.met
        assert "'later-run'" in clause.detail

    def test_an_unreadable_ruling_is_named_and_never_honoured(self, tmp_path) -> None:
        store = _seed_phase0_met(tmp_path)
        anchor = weekly_anchor(FRIDAY)
        self._failed_week(store, anchor)
        store.put_bytes(legacy_weekly_ruling_key(anchor.isoformat()), b"{not json")
        clause = self._read(store)
        assert not clause.met
        assert "not honoured" in clause.detail
