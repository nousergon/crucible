"""crucible — the experiment harness.

**Numeric thread pinning lives here, and must stay above every other import**
(`alpha-engine-config-I16381`). The M slot's daily serve never persists
weights: it re-derives the fit of record and proves it by reproducing the
cross-section the fitting run published, to ``rtol=1e-9, atol=1e-12``
(`crucible.slots.model._carried_forward_fit`). That proof only holds if the
fit is bit-reproducible on whichever box runs it, and a multi-threaded BLAS or
OpenMP reduction sums in an order that depends on the thread count, so the
backfill box and the serve box disagreed by ~1e-10 — past ``atol`` on a
near-zero prediction — and staging `serve.daily m` refused its feed on
2026-12-17.

OpenBLAS and OpenMP read their thread count ONCE, when the shared library is
loaded, i.e. on the first ``import numpy`` (or lightgbm). Setting it any later
does nothing. Fit (`experiment.run`, `experiment.backfill`) and serve
(`serve.daily`) all enter through the one console script,
``crucible = crucible.cli:main``, and importing ``crucible.cli`` — or any
``python -m crucible.<module>`` — executes this package ``__init__`` before a
single line of the submodule, so this is the earliest crucible-owned code on
every path and the one place that cannot be bypassed by a new entry point.
This module therefore imports nothing but :mod:`os`.

``setdefault``, never assignment: an operator who exports a different value
on purpose still wins. MKL is not set to a reproducible-reduction mode
(``MKL_CBWR``) because nothing in the lock links MKL — numpy and scipy ship
OpenBLAS wheels; ``MKL_NUM_THREADS`` is pinned anyway so a future MKL build
inherits the single-thread rule.
"""

import os

#: Every thread-count variable a BLAS/OpenMP runtime on this stack reads at
#: load time, pinned to one thread so a reduction sums in one fixed order.
NUMERIC_THREAD_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def _pin_numeric_threads() -> None:
    for name, value in NUMERIC_THREAD_ENV.items():
        os.environ.setdefault(name, value)


_pin_numeric_threads()

__version__ = "0.1.0"
