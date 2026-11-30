"""Figure: EM recovers the parameters, and the spread shrinks with T.

Section 5 derives the M-step but says nothing about whether the answer is
any good, which is a question about sampling behaviour rather than
algebra.  This figure answers it the only way available: simulate from a
known model many times over, fit each replication by EM from the same
deliberately wrong starting point, and look at where the estimates land.

Only Q and R are estimated, with F and H held fixed at their true values.
That is not a convenience: Section 5.5 points out that F and H are
identified only up to a similarity transform, so fixing one of them is
the condition under which this question has a single answer at all.

Takes a few minutes -- it is a few hundred EM fits, the longest on
sequences of a thousand steps.

Run:  .venv/bin/python scripts/figures/em_recovery.py
"""

from __future__ import annotations

import time
import warnings

import numpy as np

# numpy 2.x on Apple's Accelerate BLAS raises spurious floating point flags
# in matmul, on finite well-conditioned input.  Not ours; see pyproject.toml.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

from lgssm import fit_em, simulate

from _models import local_level
from _style import COLOURS, TEXTWIDTH, save, use_report_style

SEED = 4711
T_VALUES = (50, 100, 200, 500, 1000)
N_REPS = 100

Q_TRUE, R_TRUE = 0.25, 1.0
# One starting point for every fit, and a poor one: four times the true Q
# and four times the true R.  Nothing here is handed the answer.
Q_START, R_START = 1.0, 4.0

MAX_ITER = 400
TOL = 1e-6

# The middle 80% of the replications, as a band, plus the median.
LOW, HIGH = 10, 90


def recover(n_steps: int, rng) -> np.ndarray:
    """Fit ``N_REPS`` independent sequences of length ``n_steps``.

    Returns an ``(N_REPS, 2)`` array of the estimated ``(Q, R)``.
    """
    truth = local_level(Q_TRUE, R_TRUE)
    out = np.empty((N_REPS, 2))
    stragglers = 0
    for rep in range(N_REPS):
        _, y = simulate(truth, n_steps, rng)
        fit = fit_em(local_level(Q_START, R_START), y, estimate=("Q", "R"),
                     max_iter=MAX_ITER, tol=TOL)
        out[rep] = (fit.model.Q[0, 0], fit.model.R[0, 0])
        stragglers += not fit.converged
    if stragglers:
        print(f"  warning: {stragglers} of {N_REPS} fits hit max_iter")
    return out


def main() -> None:
    use_report_style()
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED)
    estimates = {}
    for n_steps in T_VALUES:
        start = time.perf_counter()
        estimates[n_steps] = recover(n_steps, rng)
        median = np.median(estimates[n_steps], axis=0)
        print(f"T = {n_steps:5d}  median Q = {median[0]:.4f}, R = {median[1]:.4f}"
              f"   ({time.perf_counter() - start:.0f}s)")

    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), sharex=True)
    ts = np.array(T_VALUES, dtype=float)

    panels = (
        (axes[0], 0, Q_TRUE, r"$\widehat{Q}$", "blue"),
        (axes[1], 1, R_TRUE, r"$\widehat{R}$", "orange"),
    )
    for ax, column, truth, label, name in panels:
        values = np.array([estimates[t][:, column] for t in T_VALUES])
        lo = np.percentile(values, LOW, axis=1)
        hi = np.percentile(values, HIGH, axis=1)
        mid = np.median(values, axis=1)

        ax.fill_between(ts, lo, hi, color=COLOURS[name], alpha=0.2, linewidth=0)
        ax.plot(ts, mid, "o-", color=COLOURS[name], markersize=3.5)
        ax.axhline(truth, color="black", linewidth=0.9, linestyle=(0, (4, 3)))

        ax.set_xscale("log")
        ax.set_xticks(ts)
        ax.set_xticklabels([str(t) for t in T_VALUES])
        ax.minorticks_off()
        ax.set_xlabel(r"$T$")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0.0)

    axes[0].annotate("true value", (ts[-1], Q_TRUE), textcoords="offset points",
                     xytext=(-6, 6), ha="right", fontsize=8)
    fig.suptitle(f"median and middle {HIGH - LOW} per cent over {N_REPS} replications",
                 fontsize=9)

    save(fig, "em-recovery")


if __name__ == "__main__":
    main()
