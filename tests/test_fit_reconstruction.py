"""The M slot's fit-reconstruction proof: reproducible on any box, and a
refusal that names the element that actually failed.

`alpha-engine-config-I16381`: staging `serve.daily m` for 2026-12-17 refused
its feed with `FitReconstructionError`, naming SNDK (0.4751165893540237 vs
0.4751165891696871). That 1.8e-10 difference sits inside SNDK's own band
(``atol + rtol * |b|`` ~ 4.8e-10); the element that failed was a near-zero
prediction, whose band collapses to ``atol = 1e-12``. The tolerances are not
under test here and must not move — the fix is reproducibility plus a
correct diagnostic.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from crucible import NUMERIC_THREAD_ENV
from crucible.slots import model
from crucible.slots.model import _reconstruction_worst


class TestToleranceIsUnchanged:
    def test_the_reconstruction_tolerances_are_the_reviewed_values(self) -> None:
        """Loosening either one is a safety-guard weakening (red line 3)."""
        assert model._RECONSTRUCTION_RTOL == 1e-9
        assert model._RECONSTRUCTION_ATOL == 1e-12


class TestWorstElement:
    def _check(self, rederived: dict[str, float], published: dict[str, float]) -> bool:
        names = sorted(published)
        return bool(
            np.allclose(
                [rederived[n] for n in names],
                [published[n] for n in names],
                rtol=model._RECONSTRUCTION_RTOL,
                atol=model._RECONSTRUCTION_ATOL,
            )
        )

    def test_a_near_zero_drift_fails_the_check(self) -> None:
        """A 1e-10 drift on a near-zero prediction is past atol and fails —
        the guard is not loosened for it."""
        published = {"NEAR": 3e-13}
        rederived = {"NEAR": 3e-13 + 1e-10}
        assert not self._check(rederived, published)

    def test_the_failing_near_zero_name_is_named_not_the_largest_abs_diff(self) -> None:
        """The 2026-12-17 shape: SNDK has the largest absolute difference but is
        inside its own band; the near-zero name is the one over tolerance."""
        published = {"SNDK": 0.4751165891696871, "NEAR": 2e-12, "MID": 0.01}
        rederived = {"SNDK": 0.4751165893540237, "NEAR": 2e-12 + 1e-10, "MID": 0.01}
        assert not self._check(rederived, published)
        names = sorted(published)
        assert abs(rederived["SNDK"] - published["SNDK"]) > abs(
            rederived["NEAR"] - published["NEAR"]
        )

        message = _reconstruction_worst(names, rederived, published)

        assert message.startswith("worst over tolerance NEAR:")
        assert "SNDK" not in message
        expected_tolerance = model._RECONSTRUCTION_ATOL + model._RECONSTRUCTION_RTOL * 2e-12
        assert f"tolerance {expected_tolerance!r}" in message

    def test_the_element_with_the_largest_excess_is_named_among_several_failures(
        self,
    ) -> None:
        published = {"A": 1.0, "B": 0.0, "C": 0.5}
        # A: excess 5e-8 - ~1e-9; B: 1e-9 - 1e-12; C: 1e-7 - 5e-10 (largest).
        rederived = {"A": 1.0 + 5e-8, "B": 1e-9, "C": 0.5 + 1e-7}
        message = _reconstruction_worst(sorted(published), rederived, published)
        assert message.startswith("worst over tolerance C:")

    def test_a_nan_comparison_ranks_first(self) -> None:
        published = {"A": 1.0, "B": 0.25}
        rederived = {"A": 2.0, "B": float("nan")}
        message = _reconstruction_worst(sorted(published), rederived, published)
        assert message.startswith("worst over tolerance B:")


class TestNumericThreadPinning:
    def _child(self, env: dict[str, str], code: str) -> str:
        clean = {k: v for k, v in os.environ.items() if k not in NUMERIC_THREAD_ENV}
        clean.update(env)
        return subprocess.run(
            [sys.executable, "-c", code],
            env=clean,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def test_importing_crucible_pins_threads_before_numpy_loads(self) -> None:
        """Pinning after numpy (OpenBLAS) loads does nothing, so the package
        init must set the variables without importing numpy itself."""
        out = self._child(
            {},
            "import os, sys, crucible; "
            "print('numpy' in sys.modules, "
            "[os.environ[k] for k in sorted(crucible.NUMERIC_THREAD_ENV)])",
        )
        assert out == "False ['1', '1', '1']"

    def test_the_cli_entry_point_runs_with_pinned_threads(self) -> None:
        """`crucible = crucible.cli:main` is the fit and serve entry point."""
        out = self._child(
            {},
            "import os, crucible.cli; "
            "print(os.environ['OMP_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'])",
        )
        assert out == "1 1"

    @pytest.mark.parametrize("name", sorted(NUMERIC_THREAD_ENV))
    def test_an_explicit_operator_setting_wins(self, name: str) -> None:
        out = self._child({name: "4"}, f"import os, crucible; print(os.environ[{name!r}])")
        assert out == "4"
