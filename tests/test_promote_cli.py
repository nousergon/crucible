"""`crucible promote --slot <s>` end to end, through the runner. The cycle, the pointer and the
retirement log are checked together, because a job can write one and still report success.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest
from nousergon_lib.arena import ArmRegister, ArmSeries

from crucible.arena_io import arena_cycle_key
from crucible.champion import champion_key, read_champion
from crucible.cli import main
from crucible.promote import (
    PromotionRefused,
    arm_register_key,
    arm_series_key,
    load_slot_inputs,
    retirement_log_key,
)
from crucible.store import LocalStore
from tests.support.manifests import write_grade_manifest
from tests.support.panels import trading_days
from tests.support.servable import m_recipe, seed_arm_predictions, seed_m_recipe

DAY = "2026-08-28"


#: The arms every fixture registers. `control_null_m` is the null control: it is graded every cycle
#: but does not stand in as the incumbent, so a slot with no champion still grades as a bootstrap.
_ARMS: tuple[tuple[str, float], ...] = (
    ("champ", 0.0),
    ("chal", 0.045),
    ("laggard", -0.02),
    ("control_null_m", 0.0),
)


def _seed(tmp_path, arms: tuple[tuple[str, float], ...]):
    """Register every arm and its series without grading, because `grade()` must read the champion
    pointer that `seat()` did or did not write.
    """
    store = LocalStore(tmp_path)
    dates = trading_days(40, dt.date.fromisoformat(DAY))
    register = ArmRegister()
    ids: dict[str, str] = {}
    for name, value in arms:
        register, record = register.register(
            slot="m",
            name=name,
            # The recipe's own spec: seating an M arm reads its recipe's target.
            spec=m_recipe(name).spec,
            created_date=dates[0],
            filed_on=dates[0],
        )
        seed_m_recipe(store, name)
        ids[name] = record.arm_id
        series = ArmSeries(arm_id=record.arm_id, scores={d: value for d in dates})
        store.put_bytes(
            arm_series_key("m", record.arm_id),
            json.dumps({"arm_id": record.arm_id, "scores": series.scores, "misses": []}).encode(),
        )
    store.put_bytes(
        arm_register_key("m"),
        b"".join(json.dumps(e).encode() + b"\n" for e in register.to_dicts()),
    )
    return store, register, ids, dates


def grade(store, register, ids, dates, *, preconditions: dict | None = None) -> None:
    """Write the `arena_cycle` and the claiming manifest `experiment.grade[m]` files before promote.

    The decision comes from the real `run_cycle`, never a hand-edited document, and the manifest
    is needed because `read_graded_cycle` refuses a cycle no grade run claims. The current
    champion pointer is the incumbent, so call `seat()` first for a seated slot, or not at all
    for a cold one.
    """
    import json as _json

    from nousergon_lib.arena.engine import run_cycle

    from crucible.arena_io import write_arena_cycle
    from crucible.champion import champion_key as _champion_key
    from crucible.documents import load_store_document as _load_store_document
    from crucible.slots import get_slot

    incumbent = None
    if store.exists(_champion_key("m")):
        incumbent = _load_store_document(store, _champion_key("m")).get("arm_id")

    series_by_arm = {
        arm_id: ArmSeries(
            arm_id=arm_id,
            scores=_json.loads(store.get_bytes(arm_series_key("m", arm_id)))["scores"],
        )
        for arm_id in ids.values()
    }
    cycle = run_cycle(
        config=get_slot("m").arena,
        as_of=DAY,
        register=register,
        series_by_arm=series_by_arm,
        incumbent=incumbent,
        preconditions=preconditions,
    )
    write_arena_cycle(store, cycle)
    write_grade_manifest(store, "m", DAY)


@pytest.fixture
def seeded(tmp_path):
    """Three arms plus the null control, 40 paired trading days each, not yet graded."""
    return _seed(tmp_path, _ARMS)


@pytest.fixture
def seeded_without_control(tmp_path):
    """The same slot without the null control: the cold-start case."""
    return _seed(tmp_path, tuple(a for a in _ARMS if not a[0].startswith("control_")))


def seat(store, ids, dates, arm: str = "champ") -> None:
    """Seat an incumbent as `operator_bootstrap`, so the first promotion won on evidence is tested
    as the transition it is.
    """
    from crucible.champion import ChampionPointer, read_champion_etag, write_champion

    prior = dates[-2]
    manifest_key = f"runs/promote/{prior}/m/run.json"
    store.put_bytes(
        manifest_key,
        json.dumps({"status": "ok", "job": "promote", "trading_day": prior, "reason": ""}).encode(),
    )
    write_champion(
        store,
        ChampionPointer(
            slot="m",
            arm_id=ids[arm],
            as_of=prior,
            decided_at="2026-08-27T21:00:00Z",
            run_id="0" * 26,
            code_sha="a" * 40,
            promotion_source="operator_bootstrap",
            manifest_key=manifest_key,
            evidence={"operator": "cipher813", "reason": "seeded by migrate.history"},
        ),
        expected=read_champion_etag(store, "m"),
    )


class TestLoadSlotInputs:
    def test_the_register_and_every_series_round_trip(self, seeded) -> None:
        store, register, ids, _ = seeded
        loaded = load_slot_inputs(store, "m")
        assert set(loaded.register.all_arms()) == set(register.all_arms())
        assert set(loaded.series_by_arm) == set(ids.values())

    def test_a_registered_arm_with_no_series_is_refused(self, seeded) -> None:
        store, _, ids, _ = seeded
        # A missing series is a defect; the loader must not quietly pass a smaller cohort.
        (store.root / arm_series_key("m", ids["laggard"])).unlink()
        with pytest.raises(KeyError, match="laggard"):
            load_slot_inputs(store, "m")


class TestPromoteCommand:
    def test_it_writes_the_cycle_the_pointer_and_the_retirement_log(
        self, seeded, monkeypatch
    ) -> None:
        store, register, ids, dates = seeded
        seat(store, ids, dates)
        grade(store, register, ids, dates)
        seed_arm_predictions(store, ids["chal"], DAY)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))

        assert main(["promote", "--slot", "m", "--date", DAY]) == 0

        cycle = json.loads(store.get_bytes(arena_cycle_key("m", DAY)))
        assert cycle["slot"] == "m"
        assert cycle["decision"]["champion"] == ids["chal"]

        pointer = read_champion(store, "m")
        assert pointer.arm_id == ids["chal"]
        assert pointer.promotion_source == "evidence"

        log = store.get_bytes(retirement_log_key("m")).decode().splitlines()
        assert len(log) == len(_ARMS), "every ACTIVE arm gets a verdict, survivors included"

        # Keyed by slot: with one shared key, the last slot to finish would erase the others'
        # manifests.
        manifest = json.loads(store.get_bytes(f"runs/promote/{DAY}/m/run.json"))
        assert manifest["status"] == "ok"
        assert any(o["key"] == champion_key("m") for o in manifest["outputs"])

    def test_a_day_older_than_the_live_pointer_decides_but_writes_nothing(
        self, seeded, monkeypatch
    ) -> None:
        """Replaying a past arc must not move today's pointer backwards. The cycle would promote
        ``chal``, but a pointer dated after ``DAY`` keeps ``champ`` and the manifest says why.
        """
        store, register, ids, dates = seeded
        seat(store, ids, dates)
        pointer_bytes = store.get_bytes(champion_key("m"))
        newer = json.loads(pointer_bytes)
        newer["as_of"] = "2026-09-04"
        store.put_bytes(champion_key("m"), json.dumps(newer).encode())
        pointer_bytes = store.get_bytes(champion_key("m"))
        grade(store, register, ids, dates)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))

        assert main(["promote", "--slot", "m", "--date", DAY, "--run-mode", "replay"]) == 0

        assert store.get_bytes(champion_key("m")) == pointer_bytes
        assert not store.exists(retirement_log_key("m"))
        manifest = json.loads(store.get_bytes(f"runs/promote/{DAY}/m/run.json"))
        assert manifest["status"] == "ok"
        names = {m["name"] for m in manifest["metrics"]}
        assert "pointer_write_superseded" in names
        assert "pointer_moved" not in names

    def test_a_cold_slot_bootstrap_cycle_is_refused_not_seated(self, seeded, monkeypatch) -> None:
        """With no incumbent the graded cycle is a bootstrap, and `promote` must refuse it because
        it would seat a champion on no evidence.
        """
        store, register, ids, dates = seeded
        grade(store, register, ids, dates)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        with pytest.raises(PromotionRefused, match="bootstrap"):
            main(["promote", "--slot", "m", "--date", DAY])
        assert not store.exists(champion_key("m"))

    def test_a_cold_slot_with_no_null_control_refuses_rather_than_bootstrapping(
        self, seeded_without_control, monkeypatch
    ) -> None:
        """It must raise: declining quietly would leave no pointer and an `ok` manifest, which looks
        like a legitimate non-promotion.
        """
        store, register, ids, dates = seeded_without_control
        grade(store, register, ids, dates)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        with pytest.raises(PromotionRefused, match="bootstrap"):
            main(["promote", "--slot", "m", "--date", DAY])
        assert not store.exists(champion_key("m"))

    def test_an_arm_grade_refused_to_serve_is_not_promoted_by_promote(
        self, seeded, monkeypatch
    ) -> None:
        """`promote` must honour the eligibility `experiment.grade` decided. A real incumbent is
        seated so the veto is tested apart from the cold-start refusal.
        """
        from nousergon_lib.arena import ServingPrecondition

        store, register, ids, dates = seeded
        seat(store, ids, dates, arm="champ")
        grade(
            store,
            register,
            ids,
            dates,
            preconditions={
                ids["chal"]: (
                    ServingPrecondition(
                        name="behavioural_veto",
                        passed=False,
                        reason="an uncomputed gate is not a pass",
                    ),
                )
            },
        )
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        assert main(["promote", "--slot", "m", "--date", DAY]) == 0
        # `chal` is the only arm that leads `champ`, so vetoing it leaves the incumbent held.
        assert read_champion(store, "m").arm_id == ids["champ"]

    def test_promote_refuses_when_the_graded_cycle_is_absent(self, seeded, monkeypatch) -> None:
        """Without grade's manifest nothing vouches for the cycle. This test simply never calls
        `grade()`.
        """
        store, _, _, _ = seeded
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        with pytest.raises(PromotionRefused, match="experiment.grade` run manifest"):
            main(["promote", "--slot", "m", "--date", DAY])

    def test_a_dry_run_decides_and_writes_nothing(self, seeded, monkeypatch) -> None:
        """A dry run must reach a decision and still write no pointer, cycle or run manifest."""
        from crucible.manifest import manifest_key

        store, register, ids, dates = seeded
        seat(store, ids, dates)
        grade(store, register, ids, dates)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        graded = store.get_bytes(arena_cycle_key("m", DAY))
        assert main(["promote", "--slot", "m", "--date", DAY, "--dry-run"]) == 0
        assert read_champion(store, "m").arm_id == ids["champ"], "the SEATED pointer, untouched"
        # The cycle promote reads is untouched, and no manifest was filed.
        assert store.get_bytes(arena_cycle_key("m", DAY)) == graded
        assert not store.exists(manifest_key("promote", DAY, discriminator="m"))

    def test_revert_records_the_operator(self, seeded, monkeypatch) -> None:
        store, _, ids, dates = seeded
        seat(store, ids, dates, arm="chal")
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        assert (
            main(
                [
                    "promote",
                    "--slot",
                    "m",
                    "--date",
                    DAY,
                    "--revert-to",
                    ids["champ"],
                    "--reason",
                    "challenger degraded live",
                ]
            )
            == 0
        )
        pointer = json.loads(store.get_bytes(champion_key("m")))
        assert pointer["arm_id"] == ids["champ"]
        assert pointer["promotion_source"] == "operator_bootstrap"
        assert pointer["evidence"]["reason"] == "challenger degraded live"

    def test_a_revert_does_not_need_score_series(self, seeded, monkeypatch) -> None:
        """A revert reads only the register, so an operator can leave a bad champion before any
        series exists.
        """
        store, _, ids, dates = seeded
        seat(store, ids, dates, arm="chal")
        for arm_id in ids.values():
            (store.root / arm_series_key("m", arm_id)).unlink()
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        assert (
            main(
                [
                    "promote",
                    "--slot",
                    "m",
                    "--date",
                    DAY,
                    "--revert-to",
                    ids["champ"],
                    "--reason",
                    "champion unservable",
                ]
            )
            == 0
        )
        assert json.loads(store.get_bytes(champion_key("m")))["arm_id"] == ids["champ"]

    def test_a_revert_under_dry_run_refuses_rather_than_reverting_for_real(
        self, seeded, monkeypatch
    ) -> None:
        """The combination is refused with both flags named, before the store is opened;
        `_resolve_store` is patched to raise to prove it.
        """
        import crucible.cli as cli_module

        store, _, ids, dates = seeded
        seat(store, ids, dates, arm="chal")
        before = json.loads(store.get_bytes(champion_key("m")))
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))

        def _store_must_not_be_opened(args):
            raise AssertionError("--revert-to --dry-run must be refused before the store opens")

        monkeypatch.setattr(cli_module, "_resolve_store", _store_must_not_be_opened)
        with pytest.raises(SystemExit, match="--revert-to is an operator action") as excinfo:
            main(
                [
                    "promote",
                    "--slot",
                    "m",
                    "--date",
                    DAY,
                    "--revert-to",
                    ids["champ"],
                    "--reason",
                    "challenger degraded live",
                    "--dry-run",
                ]
            )
        # A refusal is non-zero: `SystemExit(str)` carries exit status 1.
        assert excinfo.value.code != 0
        assert "--dry-run" in str(excinfo.value)
        # The pointer is byte-identical to what `seat()` wrote, so the revert never landed.
        assert json.loads(store.get_bytes(champion_key("m"))) == before

    def test_a_revert_without_a_reason_is_refused(self, seeded, monkeypatch) -> None:
        store, _, ids, _ = seeded
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))
        with pytest.raises(SystemExit):
            main(["promote", "--slot", "m", "--date", DAY, "--revert-to", ids["champ"]])


class TestABenchedSlotHoldsItsPointerWithAReason:
    """While M is benched, `promote[m]` still decides and records the verdict, but holds the pointer
    and files `pointer_moved = 0` naming the bench. The phase-3 gate clause reads that row.
    """

    def test_a_cycle_that_would_promote_is_held_and_names_the_bench(
        self, seeded, monkeypatch
    ) -> None:
        from crucible.gate import _clause_slot_promotion_or_non_promotion
        from crucible.keys import slot_bench_key
        from tests.support.bench import file_bench

        store, register, ids, dates = seeded
        seat(store, ids, dates)
        grade(store, register, ids, dates)
        seed_arm_predictions(store, ids["chal"], DAY)
        file_bench(store, ids["champ"], effective=DAY, filed_on=DAY)
        pointer_bytes = store.get_bytes(champion_key("m"))
        graded = store.get_bytes(arena_cycle_key("m", DAY))
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))

        assert main(["promote", "--slot", "m", "--date", DAY]) == 0

        assert store.get_bytes(champion_key("m")) == pointer_bytes, "the pointer is frozen"
        assert store.get_bytes(arena_cycle_key("m", DAY)) == graded
        assert not store.exists(retirement_log_key("m")), "a benched slot retires nothing"
        manifest = json.loads(store.get_bytes(f"runs/promote/{DAY}/m/run.json"))
        assert manifest["status"] == "ok"
        assert manifest["outputs"] == []
        assert [i["key"] for i in manifest["inputs"]].count(slot_bench_key("m")) == 1
        (moved,) = [m for m in manifest["metrics"] if m["name"] == "pointer_moved"]
        assert moved["value"] == 0.0
        assert moved["source_path"] == arena_cycle_key("m", DAY)
        reason = moved["status_reason"]
        assert "benched at zero weight" in reason
        assert "temporarily benched" in reason
        assert slot_bench_key("m") in reason
        assert "moved=True" in reason, "the decision the bench overrode is on the record"

        clause = _clause_slot_promotion_or_non_promotion(store, "m", [dt.date.fromisoformat(DAY)])
        assert clause.met, clause.detail
        assert "benched at zero weight" in clause.detail

    def test_a_bench_not_yet_in_effect_changes_nothing(self, seeded, monkeypatch) -> None:
        from tests.support.bench import file_bench

        store, register, ids, dates = seeded
        seat(store, ids, dates)
        grade(store, register, ids, dates)
        seed_arm_predictions(store, ids["chal"], DAY)
        file_bench(store, ids["champ"], effective="2026-09-01", filed_on=DAY)
        monkeypatch.setenv("CRUCIBLE_STORE", str(store.root))

        assert main(["promote", "--slot", "m", "--date", DAY]) == 0

        assert read_champion(store, "m").arm_id == ids["chal"]
