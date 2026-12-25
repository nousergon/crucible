"""Every manifest key `gate.py` reads is one a real writer writes. A fixture seeded with the
reader's own wrong key would hide a mismatch, so both sides run for real against one
`LocalStore` and no expected key is computed by hand.
"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import Any

import crucible.track_a as track_a
from crucible.cli import HANDLERS
from crucible.components import load_registry
from crucible.gate import _clause_arc_runs_ok
from crucible.manifest import manifest_key
from crucible.slots import SLOTS, dispatchable_slots
from crucible.store import LocalStore
from crucible.weekly import ARC_SLOT_JOBS, arc_stages

FRIDAY = dt.date(2026, 8, 28)


class _StubSlotModule:
    """Stands in for a slot module, so the real `experiment.run` and `experiment.grade` handlers
    write real manifests without Arctic or the arena engine.
    """

    def __init__(self, slot: str) -> None:
        self._slot = slot

    def produce(self, ctx: Any, *, settings: Any, arm_name: str | None) -> None:
        ctx.record_rows(rows_in=0, rows_out=0)

    def grade(self, ctx: Any, *, settings: Any) -> dict[str, Any]:
        """Claim the `arena_cycle` that `_seed_slot_for_promote` wrote.

        `crucible.promote.read_graded_cycle` refuses a cycle that grade's own manifest does not
        list among its outputs.
        """
        from crucible.champion import ATTESTED_SLOTS
        from crucible.keys import arena_cycle_key
        from crucible.promote import load_arm_register
        from tests.support.manifests import attestation_row

        ctx.record_rows(rows_in=0, rows_out=0)
        key = arena_cycle_key(self._slot, ctx.trading_day.isoformat())
        ctx.record_output(key, ctx.store.get_bytes(key), schema_version="arena_cycle.v1")
        if self._slot in ATTESTED_SLOTS:
            # The real S grade files one `pit_parity` row per arm, and `promote` reads it before
            # writing an S pointer.
            for arm_id in load_arm_register(ctx.store, self._slot).all_arms():
                ctx.record_metric(attestation_row(arm_id))
        return {"arena_cycle_key": key}


class _StubRecipeLoad:
    """Stands in for the strategy tree `experiment.register` reads, with nothing to register.

    A third arm would have no series and break `promote`, which reads the same register later.
    """

    specs: tuple[Any, ...] = ()
    refusals: tuple[Any, ...] = ()
    refusal_metrics: tuple[dict[str, Any], ...] = ()
    waiting: tuple[Any, ...] = ()
    n_read = 0

    def __init__(self, slot: str) -> None:
        self.slot = slot


def _experiment_args(job: str, slot: str, store_uri: str) -> argparse.Namespace:
    return argparse.Namespace(
        job=job,
        slot=slot,
        arm=None,
        dry_run=False,
        store=store_uri,
        strategy_dir=None,
        trading_day=FRIDAY,
        date=FRIDAY.isoformat(),
        revert_to=None,
        reason=None,
        operator=None,
        run_mode=None,
    )


def _seed_slot_for_promote(store: LocalStore, slot: str) -> None:
    """Everything `promote --slot <s>` reads: the arm register, each arm's series, the graded cycle
    and grade's claiming manifest. Written through the library's own writers so the real handler
    runs.
    """
    import json

    from nousergon_lib.arena import ArmRegister, ArmSeries
    from nousergon_lib.arena.engine import run_cycle

    from crucible.arena_io import write_arena_cycle
    from crucible.promote import arm_register_key, arm_series_key
    from crucible.slots import get_slot
    from tests.support.manifests import attestation_row, write_grade_manifest
    from tests.support.panels import trading_days
    from tests.support.servable import m_recipe, seed_arm_predictions

    spec = get_slot(slot)
    dates = trading_days(40, FRIDAY)
    register = ArmRegister()
    series_by_arm: dict[str, ArmSeries] = {}
    seeded = [(f"control_null_{slot}", 0.0), ("chal", 0.03)]
    baseline = ""
    for name, value in seeded:
        register, record = register.register(
            slot=slot,
            name=name,
            # An M arm under its recipe's own spec, because `promote` reads that recipe's signed
            # target.
            spec=m_recipe(name).spec if slot == "m" else {"name": name},
            created_date=dates[0],
            filed_on=dates[0],
        )
        if name.startswith("control_null_"):
            baseline = record.arm_id
        elif slot == "m":
            # `promote` refuses to seat an M arm that has no predictions for the session.
            seed_arm_predictions(store, record.arm_id, FRIDAY.isoformat())
        series = ArmSeries(arm_id=record.arm_id, scores={d: value for d in dates})
        series_by_arm[record.arm_id] = series
        store.put_bytes(
            arm_series_key(slot, record.arm_id),
            json.dumps({"arm_id": record.arm_id, "scores": series.scores, "misses": []}).encode(),
        )
    store.put_bytes(
        arm_register_key(slot),
        b"".join(json.dumps(e).encode() + b"\n" for e in register.to_dicts()),
    )
    # The cycle grade would have written, plus the manifest that claims it.
    write_arena_cycle(
        store,
        run_cycle(
            config=spec.arena,
            as_of=FRIDAY.isoformat(),
            register=register,
            series_by_arm=series_by_arm,
            incumbent=baseline,
        ),
    )
    write_grade_manifest(
        store,
        slot,
        FRIDAY.isoformat(),
        metrics=[attestation_row(arm_id) for arm_id in series_by_arm] if slot == "s" else None,
    )


def _seed_non_slot_stages(store: LocalStore, registry: dict[str, Any]) -> None:
    """Seed the arc stages that have no slot directly: they use the bare key, and
    `_clause_arc_runs_ok` needs the full arc.
    """
    for stage in arc_stages(FRIDAY, registry):
        if stage.slot is not None:
            continue
        store.put_bytes(
            manifest_key(stage.job, FRIDAY.isoformat()),
            b'{"status": "ok", "reason": "", "inputs": [], "outputs": [], '
            b'"release_sha": "' + b"a" * 40 + b'"}',
        )


class TestGateReadsWhatTheRealWriterWrote:
    def test_every_arc_slot_job_writes_where_the_gate_reads_it(self, tmp_path, monkeypatch) -> None:
        """Run the real handlers for every slot, then let the real clause read the same store."""
        assert ARC_SLOT_JOBS == frozenset(
            {"experiment.register", "experiment.run", "experiment.grade", "promote"}
        ), (
            "this test enumerates ARC_SLOT_JOBS explicitly below — a new "
            "slot-scoped job needs a writer added here too, or this test "
            "would silently stop covering the class it exists for"
        )
        monkeypatch.setattr(track_a, "_slot_module", lambda slot: _StubSlotModule(slot))
        monkeypatch.setattr(
            track_a,
            "load_registrable_recipes",
            lambda slot, **_: _StubRecipeLoad(slot),
        )
        store_uri = str(tmp_path)
        store = LocalStore(tmp_path)
        registry = load_registry()
        _seed_non_slot_stages(store, registry)
        for slot in SLOTS:
            _seed_slot_for_promote(store, slot)

        for job in sorted(ARC_SLOT_JOBS):
            for slot in SLOTS:
                args = _experiment_args(job, slot, store_uri)
                code = HANDLERS[job](args)
                assert code == 0

        clause = _clause_arc_runs_ok(store, [FRIDAY], registry)

        assert clause.met, clause.detail
        # The clause passed because the manifests are at the slot keys.
        for slot in SLOTS:
            for job in sorted(ARC_SLOT_JOBS):
                key = manifest_key(job, FRIDAY.isoformat(), discriminator=slot)
                assert store.exists(key), f"expected a real writer at {key}"

    def test_a_bare_undiscriminated_seed_is_correctly_reported_as_never_ran(self, tmp_path) -> None:
        """Four slots sharing one bare key overwrite each other, so a manifest there must not count
        as four runs.
        """
        store = LocalStore(tmp_path)
        registry = load_registry()
        for stage in arc_stages(FRIDAY, registry):
            store.put_bytes(
                manifest_key(stage.job, FRIDAY.isoformat()),
                b'{"status": "ok", "reason": "", "inputs": [], "outputs": [], '
                b'"release_sha": "' + b"a" * 40 + b'"}',
            )
        clause = _clause_arc_runs_ok(store, [FRIDAY], registry)
        assert not clause.met
        # Only the slot stages are missing; stages without a slot use the bare key.
        expected = len(ARC_SLOT_JOBS) * len(dispatchable_slots())
        assert f"{expected} never ran" in clause.detail, clause.detail

    def test_removing_the_discriminator_from_the_gate_read_reintroduces_the_defect(
        self, tmp_path, monkeypatch
    ) -> None:
        """If the clause read the bare key, a store written by the real writers must stop satisfying
        it.
        """
        monkeypatch.setattr(track_a, "_slot_module", lambda slot: _StubSlotModule(slot))
        monkeypatch.setattr(
            track_a,
            "load_registrable_recipes",
            lambda slot, **_: _StubRecipeLoad(slot),
        )
        store_uri = str(tmp_path)
        store = LocalStore(tmp_path)
        registry = load_registry()
        _seed_non_slot_stages(store, registry)
        for slot in SLOTS:
            _seed_slot_for_promote(store, slot)
        for job in sorted(ARC_SLOT_JOBS):
            for slot in SLOTS:
                assert HANDLERS[job](_experiment_args(job, slot, store_uri)) == 0

        def _bare_read(store: Any, window: list[dt.date], registry: Any) -> Any:
            from crucible.gate import Clause

            missing: list[str] = []
            for day in window:
                for stage in arc_stages(day, registry):
                    key = manifest_key(stage.job, day.isoformat())  # the OLD, broken read
                    if not store.exists(key):
                        missing.append(f"{stage.label}@{day.isoformat()}")
            return Clause(
                name="arc_runs_ok",
                requirement="x",
                met=not missing,
                detail=f"{len(missing)} never ran" if missing else "ok",
            )

        broken = _bare_read(store, [FRIDAY], registry)
        assert not broken.met, (
            "a bare-key read against a real discriminated writer must fail — "
            "if it passes, this test's own oracle is wrong"
        )
        real = _clause_arc_runs_ok(store, [FRIDAY], registry)
        assert real.met, real.detail


class TestThePromoteClauseReadsTheRealDiscriminatedWriter:
    """The phase-3 promotion clause must read `runs/promote/{day}/{slot}/run.json`, the key
    `promote` writes; on the bare key it would stay unmeasurable forever.
    """

    def test_the_clause_reads_the_real_promote_writer_as_met_or_unmet_not_unmeasurable(
        self, tmp_path, monkeypatch
    ) -> None:
        from crucible.gate import _clause_slot_promotion_or_non_promotion

        monkeypatch.setattr(track_a, "_slot_module", lambda slot: _StubSlotModule())
        store_uri = str(tmp_path)
        store = LocalStore(tmp_path)
        for slot in SLOTS:
            _seed_slot_for_promote(store, slot)
        for slot in SLOTS:
            args = _experiment_args("promote", slot, store_uri)
            assert HANDLERS["promote"](args) == 0
            key = manifest_key("promote", FRIDAY.isoformat(), discriminator=slot)
            assert store.exists(key), f"expected the real promote writer at {key}"

        for slot in SLOTS:
            clause = _clause_slot_promotion_or_non_promotion(store, slot, [FRIDAY])
            assert not clause.unmeasurable, (
                f"slot {slot!r}: a real promote manifest exists at the discriminated key "
                f"but the clause could not read it — {clause.detail}"
            )

    def test_a_manifest_filed_only_at_the_bare_key_is_not_consulted(self, tmp_path) -> None:
        """No real writer uses the bare key for `promote`, so a manifest there must not satisfy the
        clause.
        """
        from crucible.gate import _clause_slot_promotion_or_non_promotion
        from crucible.keys import arena_cycle_key

        store = LocalStore(tmp_path)
        bare_key = manifest_key("promote", FRIDAY.isoformat())
        store.put_bytes(
            bare_key,
            (
                b'{"status": "ok", "reason": "", "metrics": [{"name": "pointer_moved", '
                b'"source_path": "'
                + arena_cycle_key("r", FRIDAY.isoformat()).encode()
                + b'", "value": 0, "status_reason": "the challenger lost 3 of 4 paired '
                b'weeks"}]}'
            ),
        )
        clause = _clause_slot_promotion_or_non_promotion(store, "r", [FRIDAY])
        assert clause.unmeasurable and not clause.met, (
            "a manifest filed only at the bare key must read UNMEASURABLE — the clause "
            "must consult the slot-discriminated key, not the bare one"
        )
        discriminated_key = manifest_key("promote", FRIDAY.isoformat(), discriminator="r")
        assert discriminated_key in clause.evidence
        assert bare_key not in clause.evidence
