"""Figure: the loop that one EM iteration closes.

Filtering feeds smoothing, smoothing feeds the M-step, and the M-step
returns the parameters the next filter pass runs with.  Every box is an
algorithm derived earlier in the report; EM adds only the instruction to
go round.

Nothing is computed here -- this is a diagram, drawn with the same fonts
and the same saving path as the figures that are.  Equation numbers are
deliberately absent from the drawing, since they would go stale the
moment an equation is added above; the caption in main.tex carries them
as \\eqref, which cannot.

Run:  .venv/bin/python scripts/figures/em_cycle.py
"""

from __future__ import annotations

from _style import COLOURS, TEXTWIDTH, save, use_report_style

# Box centres, in the arbitrary coordinates the axes are drawn in.
FILTER = (4.2, 4.3)
SMOOTHER = (8.8, 4.3)
MSTEP = (8.8, 1.5)
THETA = (4.2, 1.5)

BOX_W, BOX_H = 3.0, 1.0


def box(ax, centre, text):
    """A rounded box of fixed size, centred on ``centre``."""
    from matplotlib.patches import FancyBboxPatch

    x, y = centre
    patch = FancyBboxPatch(
        (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
        boxstyle="round,pad=0,rounding_size=0.15",
        linewidth=0.9, edgecolor="black", facecolor="white", zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=9, zorder=3)


def arrow(ax, start, end, dashed=False):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch(
        start, end,
        arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
        linestyle=(0, (3, 2)) if dashed else "solid",
        color="black", shrinkA=0, shrinkB=0, zorder=1,
    ))


def build():
    """Draw the diagram and return the figure, without saving it.

    Split out from ``main`` so that ``notebooks/chapter5_em.ipynb`` can show
    the same drawing inline rather than keeping a second copy of it.
    """
    use_report_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.05))
    ax.set_xlim(0, 12)
    ax.set_ylim(0.55, 5.05)
    ax.set_axis_off()
    ax.set_aspect("auto")

    box(ax, FILTER, "Kalman filter")
    box(ax, SMOOTHER, "RTS smoother")
    box(ax, MSTEP, "closed-form updates")
    box(ax, THETA, r"parameters $\theta_j$")

    # Clockwise round the loop, starting at the parameters.
    arrow(ax, (THETA[0], THETA[1] + BOX_H / 2), (FILTER[0], FILTER[1] - BOX_H / 2))
    arrow(ax, (FILTER[0] + BOX_W / 2, FILTER[1]),
          (SMOOTHER[0] - BOX_W / 2, SMOOTHER[1]))
    arrow(ax, (SMOOTHER[0], SMOOTHER[1] - BOX_H / 2),
          (MSTEP[0], MSTEP[1] + BOX_H / 2))
    arrow(ax, (MSTEP[0] - BOX_W / 2, MSTEP[1]), (THETA[0] + BOX_W / 2, THETA[1]))

    middle = (FILTER[0] + SMOOTHER[0]) / 2
    ax.text(middle, FILTER[1] + 0.32, "E-step", ha="center", va="bottom",
            fontsize=9, color=COLOURS["grey"])
    ax.text(middle, FILTER[1] - 0.32, r"$m_{t\mid t},\ P_{t\mid t}$",
            ha="center", va="top", fontsize=8)

    ax.text(MSTEP[0], MSTEP[1] - BOX_H / 2 - 0.3, "M-step", ha="center",
            va="top", fontsize=9, color=COLOURS["grey"])
    ax.text(MSTEP[0] + BOX_W / 2 - 1.3, (SMOOTHER[1] + MSTEP[1]) / 2,
            "$m_{t\\mid T},\\ P_{t\\mid T},$\n$P_{t,t+1\\mid T}$",
            ha="left", va="center", fontsize=8)
    ax.text(middle, THETA[1] - 0.3, r"$\theta_{j+1}$", ha="center", va="top",
            fontsize=8)

    # The log-likelihood comes out of the same forward pass, for nothing.
    arrow(ax, (FILTER[0] - BOX_W / 2, FILTER[1]), (2.1, FILTER[1]), dashed=True)
    ax.text(1.9, FILTER[1], r"$\log p(y_{1:T})$", ha="right", va="center",
            fontsize=8)

    return fig


def main() -> None:
    save(build(), "em-cycle")


if __name__ == "__main__":
    main()
