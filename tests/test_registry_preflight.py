"""`crucible.llm.registry_preflight`: the check a box runs before its job, so a missing or stale
model registry fails at bootstrap and not at the first LLM call. It makes no LLM call and says
nothing about whether a model answers. The bootstrap that calls it is tested where it lives.
"""

from __future__ import annotations

import socket

import pytest
import yaml

from crucible.llm import (
    EXEC_CONTEXT_ENV,
    FAULT_INJECTION_CAPABILITY_CLASSES,
    RegistryPreflightFailed,
    capability_group,
    registry_preflight,
)

REGISTRY_ENV = "LLM_MODEL_REGISTRY_PATH"


def _entry(model_id: str, **overrides) -> dict:
    """A minimal routable registry row with only the fields the preflight reads: `id`, `status` and
    `reachable_from`.
    """
    row = {"id": model_id, "reachable_from": ["ec2", "laptop"]}
    row.update(overrides)
    return row


def _write_registry(tmp_path, *, groups: dict, models: list[dict]):
    path = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    path.write_text(yaml.safe_dump({"models": models, "model_groups": groups}), encoding="utf-8")
    return path


@pytest.fixture
def routable(tmp_path, monkeypatch):
    """A registry in which every class this package can address resolves.

    The base groups are written out because `_capability_classes()` reads the registry file and
    so cannot help build it. Classes declared in `llm_callsites.yaml` are added automatically.
    """
    from krepis.router import TIER_GROUPS

    from crucible.llm import load_capability_classes

    registry_group_names = set(TIER_GROUPS.values()) | {"ultra"}
    groups = {}
    models = []
    for group in sorted(registry_group_names):
        model_id = f"model-for-{group}"
        groups[group] = [model_id]
        models.append(_entry(model_id))
    for capability_class in load_capability_classes():
        group = capability_group(capability_class)
        if group in groups:
            continue
        model_id = f"model-for-{group}"
        groups[group] = [model_id]
        models.append(_entry(model_id))
    path = _write_registry(tmp_path, groups=groups, models=models)
    monkeypatch.setenv(REGISTRY_ENV, str(path))
    monkeypatch.setenv(EXEC_CONTEXT_ENV, "ec2")
    return path


class TestTheKrepisSeamsExist:
    """`entry_reachable_from` is krepis' single rule for whether a box may route to an entry;
    importing it by its public name makes a rename fail in CI, not on a box.
    """

    def test_the_reachability_predicate_is_importable_and_honours_absence(self) -> None:
        from krepis.model_registry import entry_reachable_from

        assert entry_reachable_from({"reachable_from": ["ec2"]}, "ec2") is True
        assert entry_reachable_from({"reachable_from": ["laptop"]}, "ec2") is False
        # An entry with no `reachable_from` is reachable from nowhere, so an undeclared one is never
        # used.
        assert entry_reachable_from({}, "ec2") is False

    def test_the_registry_loader_is_the_one_krepis_router_uses(self) -> None:
        from krepis import model_registry

        assert hasattr(model_registry, "load_registry")
        assert hasattr(model_registry.Registry, "live_group_ids")
        assert hasattr(model_registry.Registry, "capability_rejections")

    def test_no_underscore_prefixed_krepis_symbol_is_imported(self) -> None:
        """An AST scan, not a grep, so a multi-line or aliased import cannot slip past."""
        import ast
        import inspect

        import crucible.llm as llm_module

        tree = ast.parse(inspect.getsource(llm_module))
        offenders = [
            f"{node.module}.{alias.name}"
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and "krepis" in node.module
            for alias in node.names
            if alias.name.startswith("_")
        ]
        assert not offenders, f"underscore-prefixed krepis import(s): {offenders}"


class TestTheTierMappingIsReadNotCopied:
    """A tier a call site may ask for must resolve to the group `krepis.router.TIER_GROUPS` names.
    `mid` is not a registry group, so the allowlist refuses it before this step.
    """

    def test_a_tier_resolves_to_the_group_krepis_names(self) -> None:
        from krepis.router import TIER_GROUPS

        for tier, group in TIER_GROUPS.items():
            assert capability_group(tier) == group

    def test_the_mapping_is_not_restated_in_this_package(self) -> None:
        """A copy in `CAPABILITY_CLASS_GROUPS` would drift and still decide what a box routes to."""
        from krepis.router import TIER_GROUPS

        from crucible.llm import CAPABILITY_CLASS_GROUPS

        assert not (set(CAPABILITY_CLASS_GROUPS) & set(TIER_GROUPS))

    def test_a_group_name_still_resolves_by_identity(self) -> None:
        assert capability_group("ultra") == "ultra"
        assert capability_group("chaos_probe") == "chaos_probe"


class TestTheHappyPathSaysWhatItProved:
    def test_it_names_the_registry_the_context_and_every_group(self, routable, monkeypatch) -> None:
        from crucible.llm import _capability_classes

        summary = registry_preflight()
        assert str(routable) in summary
        assert "'ec2'" in summary
        for capability_class in _capability_classes() - FAULT_INJECTION_CAPABILITY_CLASSES:
            assert f"{capability_class}->" in summary, capability_class

    def test_it_says_no_llm_call_was_made_because_none_was(self, routable) -> None:
        assert "no LLM call was made" in registry_preflight()

    def test_no_socket_is_opened(self, routable, monkeypatch) -> None:
        """A preflight that probed the network could shut a box down at boot over a brief outage."""

        def _refuse(*args, **kwargs):
            raise AssertionError("registry_preflight opened a socket")

        monkeypatch.setattr(socket, "socket", _refuse)
        monkeypatch.setattr(socket, "create_connection", _refuse)
        assert registry_preflight()

    def test_a_fault_injection_class_is_never_asserted(
        self, routable, tmp_path, monkeypatch
    ) -> None:
        """`chaos_probe` never serves by contract, so checking it proves nothing, and a valid edit
        to that group could stop every box at boot.
        """
        doc = yaml.safe_load(routable.read_text(encoding="utf-8"))
        for name in FAULT_INJECTION_CAPABILITY_CLASSES:
            doc["model_groups"][name] = ["a-model-that-is-not-declared"]
        routable.write_text(yaml.safe_dump(doc), encoding="utf-8")
        assert registry_preflight()


class TestTheMeasuredFailureIsCaughtBeforeTheJob:
    def test_an_absent_registry_names_the_variable_that_fixes_it(
        self, tmp_path, monkeypatch
    ) -> None:
        """krepis' own message suggests a repo checkout, which a box does not have, so this one
        names the fix that works there.
        """
        monkeypatch.setenv(EXEC_CONTEXT_ENV, "ec2")
        monkeypatch.delenv(REGISTRY_ENV, raising=False)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RegistryPreflightFailed) as excinfo:
            registry_preflight()
        message = str(excinfo.value)
        assert REGISTRY_ENV in message
        assert "checks out no repository" in message

    def test_a_registry_path_that_does_not_exist_is_the_same_finding(
        self, tmp_path, monkeypatch
    ) -> None:
        """This is what a mistyped bootstrap export produces."""
        monkeypatch.setenv(EXEC_CONTEXT_ENV, "ec2")
        monkeypatch.setenv(REGISTRY_ENV, str(tmp_path / "nope.yaml"))
        with pytest.raises(RegistryPreflightFailed):
            registry_preflight()

    def test_an_undeclared_exec_context_keeps_its_own_message(self, routable, monkeypatch) -> None:
        """Its own message names the variable and legal values; wrapping it as a registry failure
        would point at the wrong file.
        """
        monkeypatch.delenv(EXEC_CONTEXT_ENV, raising=False)
        with pytest.raises(ValueError) as excinfo:
            registry_preflight()
        assert EXEC_CONTEXT_ENV in str(excinfo.value)
        assert not isinstance(excinfo.value, RegistryPreflightFailed)


class TestAStaleRegistryIsCaughtNotJustAnAbsentOne:
    """The published copy can fall behind its source, and a presence check would pass every case
    below.
    """

    @staticmethod
    def _break_one_group(path, member: dict):
        """Replace the `low` group's only member with *member* and leave the other groups routable.

        The preflight raises on the first unroutable class in sorted order, so any other broken
        group could fail first.
        """
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        group = capability_group("low")
        doc["model_groups"][group] = [member["id"]]
        doc["models"] = [m for m in doc["models"] if m["id"] != f"model-for-{group}"]
        doc["models"].append(member)
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        return group

    def test_a_group_with_no_member_reachable_from_here_fails(self, routable) -> None:
        group = self._break_one_group(routable, _entry("laptop-only", reachable_from=["laptop"]))
        with pytest.raises(RegistryPreflightFailed) as excinfo:
            registry_preflight()
        message = str(excinfo.value)
        assert repr(group) in message
        assert "'ec2'" in message
        assert "laptop-only" in message
        assert "reachable_from=['laptop']" in message

    def test_a_group_whose_members_are_all_excluded_by_status_fails(self, routable) -> None:
        """The message must say status or reachability: a status can recover, while an unreachable
        member needs a registry edit.
        """
        self._break_one_group(routable, _entry("retired-model", status="deprecated"))
        with pytest.raises(RegistryPreflightFailed) as excinfo:
            registry_preflight()
        assert "deprecated" in str(excinfo.value)

    def test_a_group_absent_from_the_registry_is_simply_not_askable(
        self, tmp_path, monkeypatch
    ) -> None:
        """The allowlist is the registry's own declared groups, so an absent group cannot be asked
        for and must not fail the preflight.
        """
        path = _write_registry(tmp_path, groups={"low": ["m1"]}, models=[_entry("m1")])
        monkeypatch.setenv(REGISTRY_ENV, str(path))
        monkeypatch.setenv(EXEC_CONTEXT_ENV, "ec2")
        summary = registry_preflight()
        assert "low->" in summary
        assert "med" not in summary and "high" not in summary and "ultra" not in summary


class TestThePreflightRefusesToPassVacuously:
    def test_no_assertable_class_is_a_failure_not_a_pass(self, routable, monkeypatch) -> None:
        """With no class to check, a pass would report coverage of nothing."""
        import crucible.llm as llm

        monkeypatch.setattr(llm, "_capability_classes", lambda: FAULT_INJECTION_CAPABILITY_CLASSES)
        with pytest.raises(RegistryPreflightFailed) as excinfo:
            registry_preflight()
        assert "vacuously" in str(excinfo.value)
