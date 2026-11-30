"""Numerical check of the decoupling proposition for mean-field coupling.

The claim.  With N agents coupled only through their average,

    x^i_t = A x^i_{t-1} + B xbar_{t-1} + q^i_t,   q^i_t ~ N(0, Q) iid,
    y^i_t = H x^i_t + r^i_t,                      r^i_t ~ N(0, R) iid,

let U be any orthogonal N x N matrix whose first column is 1/sqrt(N), and
set z = (U' kron I_d) x.  Then the Nd-dimensional system splits into N
independent d-dimensional LGSSMs: the first with transition A + B, the
rest with transition A, all with noise Q.

This script checks that claim the only way worth trusting: it filters the
stacked Nd-dimensional model directly, filters the N small models
separately, maps the second result back, and compares.  Agreement must be
to machine precision, because the claim is an exact change of
coordinates and not an approximation.

Run:  .venv/bin/python scripts/verify_decoupling.py
"""

from __future__ import annotations

import time
import warnings

import numpy as np

# numpy 2.x on Apple's Accelerate BLAS raises spurious floating point flags
# in matmul, on finite well-conditioned input.  Not ours; see pyproject.toml.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

from lgssm import LGSSM, kalman_filter, simulate


# ---------------------------------------------------------------------------
# building the two views of the same model
# ---------------------------------------------------------------------------


def orthogonal_with_mean_first(n: int, rng: np.random.Generator) -> np.ndarray:
    """An orthogonal matrix whose first column is 1/sqrt(n) * ones."""
    first = np.ones((n, 1)) / np.sqrt(n)
    basis, _ = np.linalg.qr(np.hstack([first, rng.standard_normal((n, n - 1))]))
    # QR fixes the span but not the sign of the first column.
    if basis[0, 0] < 0:
        basis = -basis
    return basis


def stacked_model(A, B, Q, H, R, m0, P0, n_agents):
    """The Nd-dimensional LGSSM, with coupling through the group mean."""
    d = A.shape[0]
    identity = np.eye(n_agents)
    ones = np.ones((n_agents, n_agents)) / n_agents
    return LGSSM(
        F=np.kron(identity, A) + np.kron(ones, B),
        Q=np.kron(identity, Q),
        H=np.kron(identity, H),
        R=np.kron(identity, R),
        m0=np.tile(m0, n_agents) if m0.ndim == 1 else m0.reshape(-1),
        P0=np.kron(identity, P0),
    )


def mode_models(A, B, Q, H, R, mode_means, P0, n_agents):
    """The N independent d-dimensional models, one per orthogonal mode."""
    models = []
    for mode in range(n_agents):
        transition = A + B if mode == 0 else A
        models.append(
            LGSSM(F=transition, Q=Q, H=H, R=R, m0=mode_means[mode], P0=P0)
        )
    return models


# ---------------------------------------------------------------------------
# the check
# ---------------------------------------------------------------------------


def check_exactness(n_agents=5, d=2, k=2, n_steps=40, seed=0):
    rng = np.random.default_rng(seed)

    A = np.array([[0.85, 0.20], [-0.15, 0.80]])[:d, :d]
    B = np.array([[0.10, 0.05], [0.05, 0.10]])[:d, :d]
    Q = np.array([[0.30, 0.05], [0.05, 0.20]])[:d, :d]
    H = np.eye(d)[:k, :d]
    R = 0.4 * np.eye(k)
    P0 = np.array([[1.0, 0.2], [0.2, 0.8]])[:d, :d]
    m0_agent = np.array([0.5, -0.3])[:d]

    big = stacked_model(A, B, Q, H, R, m0_agent, P0, n_agents)
    states, obs = simulate(big, n_steps, rng)

    # One Nd-dimensional filter: the thing we want to avoid doing.
    direct = kalman_filter(big, obs)

    # N independent d-dimensional filters, in the transformed coordinates.
    basis = orthogonal_with_mean_first(n_agents, rng)
    lift = np.kron(basis, np.eye(d))          # modes -> agents
    project = lift.T                          # agents -> modes (orthogonal)
    obs_lift = np.kron(basis, np.eye(k))

    mode_obs = obs @ obs_lift                 # (T, N*k), transformed measurements
    mode_means = (project @ big.m0).reshape(n_agents, d)
    models = mode_models(A, B, Q, H, R, mode_means, P0, n_agents)

    results = [
        kalman_filter(m, mode_obs[:, mode * k : (mode + 1) * k])
        for mode, m in enumerate(models)
    ]

    # Map the mode-wise answer back to the agents.
    stacked_means = np.hstack([r.means for r in results])          # (T, N*d)
    rebuilt_means = stacked_means @ lift.T
    rebuilt_covs = np.empty_like(direct.covs)
    for t in range(n_steps):
        block = np.zeros((n_agents * d, n_agents * d))
        for mode, r in enumerate(results):
            block[mode * d : (mode + 1) * d, mode * d : (mode + 1) * d] = r.covs[t]
        rebuilt_covs[t] = lift @ block @ lift.T

    mean_err = np.abs(rebuilt_means - direct.means).max()
    cov_err = np.abs(rebuilt_covs - direct.covs).max()
    loglik_err = abs(sum(r.loglik for r in results) - direct.loglik)

    print(f"  N = {n_agents}, d = {d}, k = {k}, T = {n_steps}")
    print(f"    max |mean  difference| : {mean_err:.3e}")
    print(f"    max |cov   difference| : {cov_err:.3e}")
    print(f"    |log-likelihood diff|  : {loglik_err:.3e}")

    truth = states[1:]
    rmse = np.sqrt(np.mean((direct.means - truth) ** 2))
    print(f"    (filter RMSE against the truth: {rmse:.3f})")
    return max(mean_err, cov_err, loglik_err)


def check_scaling(sizes=(32, 64, 128, 256, 384, 512), d=2, n_steps=8, seed=1):
    """Time the two routes as the number of agents grows.

    The claim being tested is about arithmetic: one Nd-dimensional filter
    costs O((Nd)^3) per step, while N d-dimensional filters cost O(N d^3).
    That is a statement about flops, and it only shows up in wall-clock
    time once the arithmetic dominates the interpreter.  Below roughly a
    hundred agents the decoupled route is *slower* here, because it runs N
    separate Python loops over time while the stacked route runs one, and
    at those sizes the matrices are small enough that the loop costs more
    than the linear algebra.  The crossover is an implementation
    property, not a fact about the mathematics.
    """
    rng = np.random.default_rng(seed)
    A = np.array([[0.85, 0.20], [-0.15, 0.80]])
    B = np.array([[0.10, 0.05], [0.05, 0.10]])
    Q = np.array([[0.30, 0.05], [0.05, 0.20]])
    H = np.eye(d)
    R = 0.4 * np.eye(d)
    P0 = np.eye(d)
    m0_agent = np.zeros(d)

    print(f"\n  {'N':>5}  {'dim':>5}  {'stacked (s)':>12}  {'decoupled (s)':>14}  {'ratio':>8}")
    for n_agents in sizes:
        big = stacked_model(A, B, Q, H, R, m0_agent, P0, n_agents)
        _, obs = simulate(big, n_steps, rng)

        start = time.perf_counter()
        kalman_filter(big, obs)
        stacked_time = time.perf_counter() - start

        basis = orthogonal_with_mean_first(n_agents, rng)
        obs_lift = np.kron(basis, np.eye(d))
        mode_obs = obs @ obs_lift
        mode_means = (np.kron(basis.T, np.eye(d)) @ big.m0).reshape(n_agents, d)
        models = mode_models(A, B, Q, H, R, mode_means, P0, n_agents)

        start = time.perf_counter()
        for mode, m in enumerate(models):
            kalman_filter(m, mode_obs[:, mode * d : (mode + 1) * d])
        mode_time = time.perf_counter() - start

        print(
            f"  {n_agents:>5}  {n_agents * d:>5}  {stacked_time:>12.4f}"
            f"  {mode_time:>14.4f}  {stacked_time / mode_time:>7.1f}x"
        )


if __name__ == "__main__":
    print("Exactness of the decoupling (should be ~1e-12 or smaller):")
    worst = 0.0
    for n_agents in (2, 3, 5, 8):
        worst = max(worst, check_exactness(n_agents=n_agents))
    print(f"\n  worst disagreement over all runs: {worst:.3e}")

    print("\nCost, Nd-dimensional filter against N d-dimensional filters:")
    check_scaling()
