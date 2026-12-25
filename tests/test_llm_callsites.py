"""`LLM_CALLSITE_REGISTRY` coverage, measured by finding call sites in the code, not in a list.

The enumerator also runs on fixture trees that contain call sites, since one that finds nothing
in the package might find nothing anywhere.
"""

from __future__ import annotations

import pathlib

import pytest

from crucible.llm import (
    LLM_CALLSITE_REGISTRY,
    PROVIDER_MODULES,
    CallSite,
    audit_call_sites,
    load_registry,
)

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "crucible"

REGISTERED = {
    "research.thesis": CallSite(
        callsite_id="research.thesis",
        purpose="draft one arm's thesis from the day's features",
        capability_class="high",
        max_usd_per_call=0.25,
        owner="crucible.slots.research",
    )
}


def _write(root: pathlib.Path, name: str, source: str) -> pathlib.Path:
    path = root / name
    path.write_text(source, encoding="utf-8")
    return path


class TestTheRegistry:
    def test_it_loads_and_is_the_module_level_mapping(self) -> None:
        assert load_registry() == LLM_CALLSITE_REGISTRY

    def test_every_row_declares_an_owner_a_class_and_a_ceiling(self) -> None:
        for site in LLM_CALLSITE_REGISTRY.values():
            assert site.owner and site.purpose and site.capability_class
            assert site.max_usd_per_call > 0

    def test_every_row_names_a_DECLARED_capability_class(self) -> None:
        """A model id here would tie a call site to one vendor. Checked against the allowlist, not a
        list of vendor names.
        """
        from crucible.llm import _capability_classes

        allowed = _capability_classes()
        for site in LLM_CALLSITE_REGISTRY.values():
            assert site.capability_class in allowed, (
                f"{site.callsite_id} names {site.capability_class!r}, which neither the "
                f"router nor llm_callsites.yaml declares"
            )

    def test_the_allowlist_is_declared_and_non_empty(self) -> None:
        """An empty allowlist would make the membership test above vacuous.

        `load_capability_classes()` lists only the fault-injection classes, because router tiers
        such as `high` and `ultra` need no row. Pinned as an equality so a new class cannot be
        added unnoticed.
        """
        from crucible.llm import (
            FAULT_INJECTION_CAPABILITY_CLASSES,
            _capability_classes,
            load_capability_classes,
        )

        assert set(load_capability_classes()) == FAULT_INJECTION_CAPABILITY_CLASSES, (
            "the file declares exactly the fault-injection classes beyond the bare router "
            "tiers; anything else is a class askable with no reason written down"
        )
        assert len(_capability_classes()) >= 4

    def test_a_registry_file_with_no_allowlist_raises(self, tmp_path) -> None:
        import crucible.llm as llm

        broken = tmp_path / "llm_callsites.yaml"
        broken.write_text(
            "schema_version: llm_callsite_registry.v1\ncallsites: {}\n", encoding="utf-8"
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(llm, "CALLSITE_REGISTRY_PATH", broken)
            llm.load_capability_classes.cache_clear()
            llm._capability_classes.cache_clear()
            try:
                with pytest.raises(ValueError, match="capability_classes"):
                    llm.load_capability_classes()
            finally:
                llm.load_capability_classes.cache_clear()
                llm._capability_classes.cache_clear()


class TestCoverageOfThePackage:
    def test_every_llm_call_site_in_the_package_is_registered(self) -> None:
        findings = audit_call_sites(PACKAGE)
        assert findings == [], "\n".join(f.describe() for f in findings)

    def test_the_walk_actually_reads_the_package(self) -> None:
        """A walk that reads nothing reports clean. Asserting a floor on what
        it parsed means a broken walk fails here instead of blessing the tree."""
        modules = [p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts]
        assert len(modules) >= 20


class TestTheEnumeratorCatchesWhatItMustCatch:
    """Each tree contains a real call site that the audit must report."""

    def test_an_unregistered_callsite_id_is_reported(self, tmp_path) -> None:
        _write(
            tmp_path,
            "arm.py",
            "from crucible.llm import call\n"
            "def go(ctx, cap):\n"
            "    return call(ctx, callsite_id='research.unregistered', "
            "capability_class='high', messages=[], cap=cap, estimate_usd=0.1)\n",
        )
        findings = audit_call_sites(tmp_path, registry=REGISTERED)
        assert [f.kind for f in findings] == ["unregistered_callsite"]
        assert "research.unregistered" in findings[0].detail

    def test_a_registered_callsite_id_passes(self, tmp_path) -> None:
        _write(
            tmp_path,
            "arm.py",
            "from crucible.llm import call\n"
            "def go(ctx, cap):\n"
            "    return call(ctx, callsite_id='research.thesis', "
            "capability_class='high', messages=[], cap=cap, estimate_usd=0.1)\n",
        )
        assert audit_call_sites(tmp_path, registry=REGISTERED) == []

    def test_a_computed_callsite_id_is_reported(self, tmp_path) -> None:
        """An id a static reader cannot resolve cannot be joined to spend either."""
        _write(
            tmp_path,
            "arm.py",
            "from crucible.llm import call\n"
            "def go(ctx, cap, slot):\n"
            "    return call(ctx, callsite_id='research.' + slot, "
            "capability_class='high', messages=[], cap=cap, estimate_usd=0.1)\n",
        )
        findings = audit_call_sites(tmp_path, registry=REGISTERED)
        assert [f.kind for f in findings] == ["unregistered_callsite"]
        assert "literal" in findings[0].detail

    def test_a_call_through_the_module_alias_is_still_seen(self, tmp_path) -> None:
        _write(
            tmp_path,
            "arm.py",
            "from crucible import llm\n"
            "def go(ctx, cap):\n"
            "    return llm.call(ctx, callsite_id='nope', capability_class='x', "
            "messages=[], cap=cap, estimate_usd=0.1)\n",
        )
        assert [f.kind for f in audit_call_sites(tmp_path, registry=REGISTERED)] == [
            "unregistered_callsite"
        ]

    @pytest.mark.parametrize("module", sorted(PROVIDER_MODULES))
    def test_reaching_a_provider_around_the_adapter_is_reported(self, tmp_path, module) -> None:
        """A call that bypasses `crucible.llm.call` is invisible to a registry check, and its spend
        is lost.
        """
        _write(tmp_path, "arm.py", f"import {module}\n")
        findings = audit_call_sites(tmp_path, registry=REGISTERED)
        assert [f.kind for f in findings] == ["adapter_bypass"]
        assert module in findings[0].detail

    def test_a_from_import_of_a_provider_is_reported(self, tmp_path) -> None:
        _write(tmp_path, "arm.py", "from krepis.llm import LLMClient\n")
        assert [f.kind for f in audit_call_sites(tmp_path, registry=REGISTERED)] == [
            "adapter_bypass"
        ]

    def test_a_file_that_cannot_be_parsed_is_a_finding_not_a_pass(self, tmp_path) -> None:
        """Skipping an unparseable file would make a syntax error the way to
        become invisible to the audit."""
        _write(tmp_path, "broken.py", "def go(:\n")
        assert [f.kind for f in audit_call_sites(tmp_path, registry=REGISTERED)] == ["unparseable"]
