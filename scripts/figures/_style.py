"""Shared look for the report's figures, and a deterministic way to save them.

Everything here exists so that the figures look like they belong in
``report/main.tex`` rather than like matplotlib output pasted into it: the
same Computer Modern fonts, the same text width, and a colour-blind-safe
palette (Okabe and Ito) instead of matplotlib's default cycle.

``save`` strips the creation date out of the PDF, so re-running a figure
script produces a byte-identical file.  That is what makes "regenerate and
check nothing changed" a meaningful test of the seeds.
"""

from __future__ import annotations

import pathlib

import matplotlib

def _inside_a_kernel() -> bool:
    """True when imported from a Jupyter kernel rather than a script."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")


# The figure scripts only ever save, so they want a headless backend and no
# display.  A notebook wants whatever the kernel has already chosen, or its
# plots render to nothing -- so leave that case alone.
if not _inside_a_kernel():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

__all__ = ["COLOURS", "TEXTWIDTH", "use_report_style", "save"]

# \textwidth of an a4paper document with margin=2.5cm, in inches.
TEXTWIDTH = (21.0 - 2 * 2.5) / 2.54

# Okabe and Ito's qualitative palette: distinguishable under the common
# forms of colour blindness, and still distinguishable in greyscale print.
COLOURS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "grey": "#555555",
}

_FIGURES = pathlib.Path(__file__).resolve().parents[2] / "report" / "figures"


def use_report_style() -> None:
    """Match the report's fonts and sizes.  Call once, before plotting."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            # cmr10 ships with matplotlib, so this needs no LaTeX install;
            # it is the same face the report's body text uses.
            "font.serif": ["cmr10", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            # cmr10 has no Unicode minus glyph, so use the ASCII hyphen.
            "axes.unicode_minus": False,
            "axes.formatter.use_mathtext": True,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.4,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def save(fig, name: str) -> pathlib.Path:
    """Write ``fig`` to ``report/figures/<name>.pdf`` and report where."""
    _FIGURES.mkdir(parents=True, exist_ok=True)
    path = _FIGURES / f"{name}.pdf"
    # Dropping CreationDate makes the output reproducible run to run.
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote {path}")
    return path
