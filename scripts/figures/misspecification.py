"""Figure: misspecify Q and the error bars break before the estimates do.

Section 5.6 asks what happens when the parameters we filter with are not
the ones that generated the data, and insists the answer be measured
rather than asserted.  So: simulate from the truth, filter with Q scaled
by a factor c, and watch two diagnostics disagree.

RMSE barely moves.  Over a 256-fold range of c the filter's tracking
error changes by less than half, because a Kalman gain that is somewhat
too large or too small still points the right way.  NEES moves by an
order of magnitude, and leaves its acceptance interval decisively in both
directions: too small a Q makes the filter trust its model and report
error bars far too narrow, too large a Q makes it trust the data and
report them far too wide.

The sweep is drawn as two stacked panels rather than on twin axes.  The
two quantities carry different units and span different ranges, and
nothing is gained by forcing them onto one frame; sharing the c-axis is
enough to read them against each other.

That is the point worth taking away from the section.  A filter can track
the state well and still be badly wrong about how sure it is, and only
one of these two numbers notices.

Run:  .venv/bin/python scripts/figures/misspecification.py
"""

from __future__ import annotations

import warnings

import numpy as np

# numpy 2.x on Apple's Accelerate BLAS raises spurious floating point flags
# in matmul, on finite well-conditioned input.  Not ours; see pyproject.toml.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

from lgssm import (
    consistency_interval,
    kalman_filter,
    monte_carlo_nees,
    nees,
    rmse,
    simulate,
)

from _models import drifting_object
from _style import COLOURS, TEXTWIDTH, save, use_report_style

SEED = 907
N_STEPS = 100
N_RUNS = 500          # for the NEES-over-time panel
N_SWEEP = 200         # replications per factor in the sweep panel
LEVEL = 0.95

Q_TRUE = 0.1 * np.eye(2)
R_TRUE = 1.0 * np.eye(2)
DOF = 2               # the state dimension: NEES is chi-squared on d

# Shown over time, as whole curves.
TRACKED = ((1.0, "green", "correct model"),
           (0.25, "orange", r"$Q$ too small, $c = 1/4$"),
           (4.0, "blue", r"$Q$ too large, $c = 4$"))

# Swept, as two summary numbers each.
FACTORS = np.geomspace(1 / 16, 16, 9)


def sweep(factor: float) -> tuple:
    """Mean RMSE and mean NEES when filtering with ``factor`` times Q.

    Every factor sees the same simulated data -- the generator is reseeded
    each time -- so the two curves differ because of the filter and not
    because of the draw.
    """
    truth = drifting_object(Q_TRUE, R_TRUE)
    wrong = drifting_object(factor * Q_TRUE, R_TRUE)
    rng = np.random.default_rng(SEED)

    errors = np.empty(N_SWEEP)
    averages = np.empty(N_SWEEP)
    for rep in range(N_SWEEP):
        states, y = simulate(truth, N_STEPS, rng)
        result = kalman_filter(wrong, y)
        errors[rep] = rmse(result.means, states[1:])
        averages[rep] = nees(result.means, result.covs, states[1:]).mean()
    return errors.mean(), averages.mean()


def main() -> None:
    use_report_style()
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    truth = drifting_object(Q_TRUE, R_TRUE)
    low, high = consistency_interval(DOF, N_RUNS, level=LEVEL)
    print(f"acceptance interval for {N_RUNS} runs at {LEVEL:.0%}: "
          f"({low:.3f}, {high:.3f})")

    over_time = {}
    for factor, _, _ in TRACKED:
        wrong = drifting_object(factor * Q_TRUE, R_TRUE)
        samples = monte_carlo_nees(truth, N_STEPS, N_RUNS, filter_model=wrong,
                                   rng=np.random.default_rng(SEED))
        over_time[factor] = samples.mean(axis=0)
        print(f"c = {factor:6.3f}: mean NEES over the second half = "
              f"{over_time[factor][N_STEPS // 2:].mean():.3f}")

    swept = np.array([sweep(c) for c in FACTORS])
    for c, (error, average) in zip(FACTORS, swept):
        print(f"c = {c:6.3f}: RMSE = {error:.4f}, mean NEES = {average:.3f}")

    # The left panel is a time series and the right two are a sweep, so they
    # share nothing: on twin axes the two sweep curves had to be read off
    # opposite sides against different scales.  Stacked, each keeps its own
    # y-axis and they still share the one axis that is common to them, c.
    fig = plt.figure(figsize=(TEXTWIDTH, 3.3))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.3, 1.0))
    left = fig.add_subplot(grid[:, 0])
    upper = fig.add_subplot(grid[0, 1])
    lower = fig.add_subplot(grid[1, 1], sharex=upper)

    # ------------------------------------------------------- NEES over time
    times = np.arange(1, N_STEPS + 1)
    left.axhspan(low, high, color=COLOURS["grey"], alpha=0.18, linewidth=0,
                 zorder=0)
    left.axhline(DOF, color="black", linewidth=0.8, linestyle=(0, (4, 3)),
                 zorder=1)
    for factor, name, label in TRACKED:
        left.plot(times, over_time[factor], color=COLOURS[name], label=label,
                  linewidth=1.2)
    left.annotate(f"{LEVEL:.0%} acceptance interval", (N_STEPS, high),
                  textcoords="offset points", xytext=(-2, 5), ha="right",
                  fontsize=7.5, color=COLOURS["grey"])
    left.set_xlabel(r"$t$")
    left.set_ylabel("mean NEES")
    left.set_xlim(1, N_STEPS)
    left.set_ylim(1.2, 7.0)
    left.legend(loc="upper left", fontsize=8)
    left.set_title(f"averaged over {N_RUNS} independent runs", pad=6)

    # ---------------------------------------------- RMSE and NEES, swept
    errors, averages = swept[:, 0], swept[:, 1]

    upper.plot(FACTORS, errors, "o-", color=COLOURS["purple"], markersize=3.5)
    upper.set_ylabel("filter RMSE")
    upper.set_ylim(0, 1.05 * errors.max())
    upper.tick_params(labelbottom=False)
    upper.set_title("the same experiment, as two summaries", pad=6)

    lower.plot(FACTORS, averages, "s-", color=COLOURS["yellow"], markersize=3.5)
    lower.axhspan(low, high, color=COLOURS["grey"], alpha=0.18, linewidth=0,
                  zorder=0)
    lower.axhline(DOF, color="black", linewidth=0.8, linestyle=(0, (4, 3)),
                  zorder=1)
    lower.set_yscale("log")
    # A log axis here defaults to a single decade tick, which says nothing.
    lower.set_yticks([1.5, 2, 3, 5, 10, 15])
    lower.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, _: f"{value:g}")
    )
    lower.yaxis.set_minor_formatter(mticker.NullFormatter())
    lower.set_ylabel("mean NEES")
    lower.annotate("acceptance interval", (FACTORS[0], high),
                   textcoords="offset points", xytext=(2, 3), fontsize=7.5,
                   color=COLOURS["grey"])

    # The one axis the two panels do share, labelled once underneath.  The
    # label has to fit a narrow column, so it is short and the caption
    # carries the rest.
    lower.set_xscale("log", base=2)
    lower.set_xlabel(r"$c$, where the filter uses $cQ$")
    lower.set_xticks([1 / 16, 1 / 4, 1, 4, 16])
    lower.set_xticklabels(["1/16", "1/4", "1", "4", "16"])
    lower.minorticks_off()
    for panel in (upper, lower):
        panel.axvline(1.0, color=COLOURS["grey"], linewidth=0.8,
                      linestyle=(0, (1, 2)), zorder=0)

    save(fig, "misspecification")


if __name__ == "__main__":
    main()
