"""Figure: the cost of the recursion against the cost of the batch solution.

Section 4.5 states the gap as a proposition -- O(d^3 + k^3) per step for
the filter against O((Td)^3) for conditioning one dense joint Gaussian --
and promises timings.  These are the timings.

Two things worth knowing before reading the numbers.  First, the measured
exponents approach 3 from below rather than hitting it: BLAS parallelises
and vectorises, so a real machine beats the flop count, and the asymptotic
slope only shows at the large end.  Second, below about d = 64 the cost is
flat, because a Python loop over T steps costs more than the linear
algebra inside it.  Neither contradicts the proposition; both are worth a
sentence in the report, since a reader who times the code on a small model
will see no cubic at all.

Unlike the other figures here this one is NOT reproducible byte for byte:
it measures wall-clock time, so it depends on the machine and on what else
is running.  The shape is stable; the numbers are not.

Run:  .venv/bin/python scripts/figures/timings.py
"""

from __future__ import annotations

import time
import warnings

import numpy as np

# numpy 2.x on Apple's Accelerate BLAS raises spurious floating point flags
# in matmul and slogdet, on finite well-conditioned input.  Not ours; see
# pyproject.toml.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*encountered in slogdet.*")

from lgssm import LGSSM, batch_posterior, kalman_filter, simulate

from _style import COLOURS, TEXTWIDTH, save, use_report_style

SEED = 31337

# Per-step cost: short sequences, since it is the per-step cost we want.
STEPS = 20
SIZES = (16, 32, 64, 128, 256, 512, 1024)
FIXED_K = 2      # while d varies
FIXED_D = 8      # while k varies

# Cost against T: the filter against the dense oracle, both at d = k = 2.
LENGTHS = (40, 80, 160, 320, 640)

REPEATS = 3
SLOPE_OVER = 3   # fit the exponent on the largest few points only


def model(d: int, k: int, rng) -> LGSSM:
    """A well-conditioned model of the requested shape, and nothing more."""
    return LGSSM(
        F=0.95 * np.eye(d),
        Q=np.eye(d),
        H=rng.standard_normal((k, d)) / np.sqrt(d),
        R=np.eye(k),
        m0=np.zeros(d),
        P0=np.eye(d),
    )


def best_of(call, repeats: int = REPEATS) -> float:
    """Fastest of ``repeats`` runs, in seconds.

    The minimum, not the mean: every source of noise here -- the
    scheduler, other processes, power management -- adds time and none
    takes it away, so the fastest run is the least contaminated estimate
    of the cost.
    """
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def slope(sizes, times, over: int = SLOPE_OVER) -> float:
    """Fitted exponent on the largest ``over`` points."""
    x = np.log(np.asarray(sizes[-over:], dtype=float))
    y = np.log(np.asarray(times[-over:], dtype=float))
    return float(np.polyfit(x, y, 1)[0])


def measure_per_step(rng):
    """Per-step filter cost as d grows, and as k grows."""
    by_d, by_k = [], []
    for size in SIZES:
        m = model(size, FIXED_K, rng)
        _, y = simulate(m, STEPS, rng)
        by_d.append(best_of(lambda: kalman_filter(m, y)) / STEPS)

        m = model(FIXED_D, size, rng)
        _, y = simulate(m, STEPS, rng)
        by_k.append(best_of(lambda: kalman_filter(m, y)) / STEPS)

        print(f"  size {size:5d}   d-sweep {by_d[-1] * 1e6:9.1f} us/step"
              f"   k-sweep {by_k[-1] * 1e6:9.1f} us/step")
    return np.array(by_d), np.array(by_k)


def measure_against_length(rng):
    """Total cost of the recursion and of the dense solve, as T grows."""
    filtered, batched = [], []
    for n_steps in LENGTHS:
        m = model(2, 2, rng)
        _, y = simulate(m, n_steps, rng)
        filtered.append(best_of(lambda: kalman_filter(m, y)))
        # The dense solve is already slow; one run of it is plenty.
        batched.append(best_of(lambda: batch_posterior(m, y), repeats=1))
        print(f"  T {n_steps:5d}   filter {filtered[-1] * 1e3:8.2f} ms"
              f"   batch {batched[-1] * 1e3:9.1f} ms"
              f"   ratio {batched[-1] / filtered[-1]:6.0f}x")
    return np.array(filtered), np.array(batched)


def reference(ax, xs, anchor_x, anchor_y, power, label):
    """A dashed guide line of the given power, through one anchor point."""
    xs = np.asarray(xs, dtype=float)
    ys = anchor_y * (xs / anchor_x) ** power
    ax.plot(xs, ys, linestyle=(0, (4, 3)), linewidth=0.9,
            color=COLOURS["grey"], zorder=0)
    ax.annotate(label, (xs[-1], ys[-1]), textcoords="offset points",
                xytext=(-4, 4), ha="right", fontsize=7.5,
                color=COLOURS["grey"])


def main() -> None:
    use_report_style()
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED)
    print(f"per-step cost, T = {STEPS}, k = {FIXED_K} while d varies "
          f"and d = {FIXED_D} while k varies")
    by_d, by_k = measure_per_step(rng)
    print("filter against the dense batch solution, d = k = 2")
    filtered, batched = measure_against_length(rng)

    slope_d, slope_k = slope(SIZES, by_d), slope(SIZES, by_k)
    slope_f, slope_b = slope(LENGTHS, filtered), slope(LENGTHS, batched)
    print(f"fitted exponents over the largest {SLOPE_OVER} points: "
          f"d {slope_d:.2f}, k {slope_k:.2f}, filter in T {slope_f:.2f}, "
          f"batch in T {slope_b:.2f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9))

    # ------------------------------------------------ per-step cost
    left.plot(SIZES, by_d * 1e6, "o-", color=COLOURS["blue"], markersize=3.5,
              label=rf"vary $d$, $k = {FIXED_K}$  (slope {slope_d:.1f})")
    left.plot(SIZES, by_k * 1e6, "s-", color=COLOURS["orange"], markersize=3.5,
              label=rf"vary $k$, $d = {FIXED_D}$  (slope {slope_k:.1f})")
    reference(left, SIZES[2:], SIZES[-1], by_d[-1] * 1e6, 3.0, r"$\propto n^3$")

    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xlabel(r"state dimension $d$, or measurement dimension $k$")
    left.set_ylabel(r"time per step ($\mu$s)")
    left.legend(loc="upper left", fontsize=8)
    left.set_title("cost of one filter step", pad=6)

    # ------------------------------------- the recursion against the batch
    right.plot(LENGTHS, filtered * 1e3, "o-", color=COLOURS["green"],
               markersize=3.5,
               label=rf"Kalman filter  (slope {slope_f:.1f})")
    right.plot(LENGTHS, batched * 1e3, "s-", color=COLOURS["purple"],
               markersize=3.5,
               label=rf"dense batch solve  (slope {slope_b:.1f})")
    # Offset below the measured curve: at slope 1.00 the guide would sit
    # exactly on top of it and be invisible.
    reference(right, LENGTHS, LENGTHS[-1], filtered[-1] * 1e3 * 0.4, 1.0,
              r"$\propto T$")
    reference(right, LENGTHS, LENGTHS[-1], batched[-1] * 1e3, 3.0,
              r"$\propto T^3$")

    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xlabel(r"sequence length $T$")
    right.set_ylabel("total time (ms)")
    right.legend(loc="upper left", fontsize=8)
    right.set_title(r"whole sequence, $d = k = 2$", pad=6)

    for ax, ticks in ((left, SIZES), (right, LENGTHS)):
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()

    save(fig, "timings")


if __name__ == "__main__":
    main()
