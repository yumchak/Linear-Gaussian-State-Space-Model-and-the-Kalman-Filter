"""Figure: EM climbs the exact log-likelihood, from wherever it starts.

Two claims of Section 5 are claims about behaviour rather than algebra,
and this figure is the evidence for both.

The first is that for a linear-Gaussian model the integral in (5.1) is
available exactly -- the Kalman filter returns log p(y_{1:T}) as a
by-product -- so direct maximisation of the likelihood is a real baseline
and not a thought experiment.  The left panel draws that surface over the
two unknowns (Q, R) and finds its maximum on a grid.

The second is that EM's log-likelihood never decreases.  The left panel
overlays the EM iterates from four corners of the parameter space, all of
which walk up the surface to the same maximum the grid found; the right
panel plots the log-likelihood along the way.  Monotone, and slow: about
120 iterations to settle two numbers.

Run:  .venv/bin/python scripts/figures/em_likelihood.py
"""

from __future__ import annotations

import warnings

import numpy as np

# numpy 2.x on Apple's Accelerate BLAS raises spurious floating point flags
# in matmul, on finite well-conditioned input.  Not ours; see pyproject.toml.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

from lgssm import fit_em, kalman_filter, simulate

from _models import local_level
from _style import COLOURS, TEXTWIDTH, save, use_report_style

SEED = 20261130
T = 200
Q_TRUE, R_TRUE = 0.25, 1.0

# Four corners of the box the surface is drawn over, so that no start has
# the answer handed to it.
STARTS = ((0.03, 5.0), (2.5, 0.3), (2.5, 5.0), (0.03, 0.3))
START_COLOURS = ("blue", "orange", "green", "purple")

Q_GRID = np.geomspace(0.02, 3.0, 60)
R_GRID = np.geomspace(0.2, 6.0, 60)

MAX_ITER = 500
TOL = 1e-9


def em_path(q0: float, r0: float, y: np.ndarray):
    """The (Q, R) iterates and their log-likelihoods, one EM step at a time.

    ``fit_em`` reports the fitted model and the log-likelihood sequence but
    not the parameters in between, so we drive it one M-step at a time and
    collect them.  EM is deterministic, so chaining single steps gives
    exactly the path a single long call would have taken -- checked against
    one, to six decimal places, before this figure was written.
    """
    qs, rs, lls = [q0], [r0], []
    current = local_level(q0, r0)
    for _ in range(MAX_ITER):
        step = fit_em(current, y, estimate=("Q", "R"), max_iter=1)
        lls.append(float(step.loglik[0]))
        if step.loglik[-1] - step.loglik[0] <= TOL:
            break
        current = step.model
        qs.append(float(current.Q[0, 0]))
        rs.append(float(current.R[0, 0]))
    lls.append(float(kalman_filter(current, y).loglik))
    return np.array(qs), np.array(rs), np.array(lls)


def main() -> None:
    use_report_style()
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED)
    _, y = simulate(local_level(Q_TRUE, R_TRUE), T, rng)

    # The exact observed log-likelihood, on a grid.  This is the direct
    # numerical maximisation of (5.1) that Section 5.1 offers as the
    # baseline: no EM anywhere in it, just the filter's own loglik.
    surface = np.empty((R_GRID.size, Q_GRID.size))
    for i, r in enumerate(R_GRID):
        for j, q in enumerate(Q_GRID):
            surface[i, j] = kalman_filter(local_level(q, r), y).loglik
    i, j = np.unravel_index(np.argmax(surface), surface.shape)
    print(f"grid maximum at Q={Q_GRID[j]:.4f}, R={R_GRID[i]:.4f} "
          f"with loglik {surface[i, j]:.4f}")

    paths = [em_path(q0, r0, y) for q0, r0 in STARTS]
    for (q0, r0), (qs, rs, lls) in zip(STARTS, paths):
        increments = np.diff(lls)
        print(f"start ({q0:.2f}, {r0:.2f}) -> Q={qs[-1]:.4f}, R={rs[-1]:.4f} "
              f"after {qs.size - 1} steps, loglik {lls[-1]:.4f}, "
              f"smallest increment {increments.min():+.2e}")

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(TEXTWIDTH, 2.9), gridspec_kw={"width_ratios": [1.05, 1]}
    )

    # ------------------------------------------------- the surface and paths
    peak = surface[i, j]
    drops = np.array([80, 40, 20, 10, 5, 2, 1])
    contours = left.contour(Q_GRID, R_GRID, surface, levels=peak - drops,
                            colors=COLOURS["grey"], linewidths=0.5, alpha=0.9,
                            linestyles="solid")
    # Label the contours by how far below the maximum they are, in nats,
    # which is the only reading of an absolute log-likelihood that means
    # anything.
    left.clabel(contours, contours.levels[::2], inline=True, fontsize=7,
                fmt=lambda level: f"$-{peak - level:.0f}$")

    for (qs, rs, _), name in zip(paths, START_COLOURS):
        colour = COLOURS[name]
        left.plot(qs, rs, color=colour, linewidth=1.0, alpha=0.9, zorder=3)
        left.plot(qs[::4], rs[::4], ".", color=colour, markersize=2.5, zorder=3)
        left.plot(qs[0], rs[0], "o", color=colour, markersize=4,
                  markerfacecolor="white", markeredgewidth=1.0, zorder=4)

    left.plot(Q_GRID[j], R_GRID[i], "x", color="black", markersize=8,
              markeredgewidth=1.6, zorder=5)
    left.annotate("grid maximum", (Q_GRID[j], R_GRID[i]),
                  textcoords="offset points", xytext=(6, 7), fontsize=8)
    left.plot(Q_TRUE, R_TRUE, "o", color="black", markersize=5,
              markerfacecolor="none", markeredgewidth=1.2, zorder=5)
    left.annotate("truth", (Q_TRUE, R_TRUE),
                  textcoords="offset points", xytext=(7, -3), fontsize=8)

    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel(r"$Q$")
    left.set_ylabel(r"$R$")
    left.set_title(r"$\log p(y_{1:T})$ and the EM iterates", pad=6)
    left.grid(False)

    # ----------------------------------------------- the log-likelihood trace
    for (_, _, lls), name in zip(paths, START_COLOURS):
        right.plot(np.arange(lls.size), lls, color=COLOURS[name], linewidth=1.2)
    right.axhline(peak, color="black", linewidth=0.8, linestyle=(0, (4, 3)))
    right.set_xlabel("EM iteration")
    right.set_ylabel(r"$\log p(y_{1:T})$")
    right.set_title("the same four runs, step by step", pad=6)

    # The first iterations swamp the rest, so zoom the tail: still rising,
    # by less and less, which is the slow convergence EM is known for.
    inset = right.inset_axes((0.45, 0.22, 0.52, 0.48))
    for (_, _, lls), name in zip(paths, START_COLOURS):
        inset.plot(np.arange(lls.size), lls, color=COLOURS[name], linewidth=1.0)
    inset.axhline(peak, color="black", linewidth=0.8, linestyle=(0, (4, 3)))
    inset.set_xlim(10, max(lls.size for _, _, lls in paths))
    inset.set_ylim(peak - 1.2, peak + 0.25)
    inset.tick_params(labelsize=7)
    inset.set_title("tail, magnified", fontsize=7, pad=2)

    save(fig, "em-likelihood")


if __name__ == "__main__":
    main()
