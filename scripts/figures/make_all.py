"""Regenerate every figure in report/figures/.

The scripts are seeded and the PDFs carry no creation date, so running
this twice produces byte-identical files -- every one except ``timings``,
which measures wall-clock time and so depends on the machine and on what
else is running.  That is the check worth
making after changing any of them: if a figure moves when nothing was
meant to change, something is drawing on an unseeded generator.

Run:  .venv/bin/python scripts/figures/make_all.py
"""

from __future__ import annotations

import time

import em_cycle
import em_likelihood
import em_recovery
import misspecification
import timings

FIGURES = (
    ("em-cycle", em_cycle),
    ("em-likelihood", em_likelihood),
    ("em-recovery", em_recovery),
    ("misspecification", misspecification),
    ("timings", timings),
)


def main() -> None:
    for name, module in FIGURES:
        print(f"--- {name} " + "-" * (60 - len(name)))
        start = time.perf_counter()
        module.main()
        print(f"    {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
