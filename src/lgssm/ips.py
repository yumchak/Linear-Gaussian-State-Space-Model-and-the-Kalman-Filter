"""Interacting particle systems: N agents coupled through their average.

The model is

    x^i_t = A x^i_{t-1} + B xbar_{t-1} + q^i_t,   q^i_t ~ N(0, Q) iid,
    y^i_t = H x^i_t + r^i_t,                      r^i_t ~ N(0, R) iid,

with xbar the group average.  Stacking the agents gives one LGSSM of
dimension Nd whose transition is M = I_N kron A + (1/N) 11' kron B, so
everything in :mod:`lgssm.kalman` applies unchanged -- at a cost of
O((Nd)^3) per step, which is cubic in the number of agents.

It need not be.  Let U be the Householder reflection that sends e_1 to
1/sqrt(N) * 1.  It is orthogonal, symmetric and its own inverse, and in
the coordinates z = (U kron I_d) x the transition becomes block diagonal:
the first mode evolves with A + B, every other mode with A, and all of
them with noise Q.  The measurements transform the same way.  So the
Nd-dimensional filter is N independent d-dimensional filters, which is
linear in N.  This is an exact change of coordinates, not an
approximation; ``scripts/verify_decoupling.py`` checks it numerically and
so do the tests.

Because U is a reflection, moving between agent and mode coordinates
costs O(Nm) rather than the O(N^2 m) a general basis would, and the same
function does both directions.

What is deliberately not done here: the per-mode covariance recursions do
not depend on the data, and only two distinct ones exist (A + B for mode
0, A for the rest), so they could be computed twice instead of N times.
That would improve the constant, not the order, and it would mean
reimplementing a recursion that :func:`lgssm.kalman_filter` already has
tested.  The order is the claim the report makes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .kalman import (
    LGSSM,
    FilterResult,
    SmootherResult,
    _as_obs_array,
    _symmetrise,
    kalman_filter,
    rts_smoother,
)

__all__ = [
    "MeanFieldIPS",
    "DecoupledFilterResult",
    "DecoupledSmootherResult",
    "mean_basis",
    "switch_basis",
    "decoupled_filter",
    "decoupled_smoother",
    "fit_mean_field",
    "fit_network",
    "network_model",
    "transition_mask",
]


# ---------------------------------------------------------------------------
# the change of coordinates
# ---------------------------------------------------------------------------


def _reflector(n_agents: int) -> np.ndarray:
    """Unit vector v with (I - 2vv') e_1 = 1/sqrt(n) * 1.

    The reflection that swaps the first coordinate axis for the direction
    of the group average.  Returning v rather than the matrix is what
    keeps :func:`switch_basis` linear in the number of agents.
    """
    if n_agents < 1:
        raise ValueError("n_agents must be at least 1")
    target = np.full(n_agents, 1.0 / np.sqrt(n_agents))
    v = target.copy()
    v[0] -= 1.0
    norm = np.linalg.norm(v)
    if norm < 1e-12:          # n_agents == 1: nothing to reflect
        return np.zeros(n_agents)
    return v / norm


def mean_basis(n_agents: int) -> np.ndarray:
    """The orthogonal matrix whose first column is 1/sqrt(n) * ones.

    Symmetric and equal to its own inverse, being a Householder
    reflection, so it maps agents to modes and modes back to agents.
    Formed explicitly here for tests and for exposition; the filter uses
    :func:`switch_basis`, which never builds it.
    """
    v = _reflector(n_agents)
    return np.eye(n_agents) - 2.0 * np.outer(v, v)


def switch_basis(values: np.ndarray, n_agents: int) -> np.ndarray:
    """Move between agent and mode coordinates, in either direction.

    ``values`` has shape ``(..., n_agents * m)`` and is treated as
    ``n_agents`` blocks of width ``m``.  The reflection is applied across
    blocks, which costs O(n_agents * m) rather than the O(n_agents^2 * m)
    of a matrix product -- the whole point of using a reflection.
    """
    values = np.asarray(values, dtype=float)
    width = values.shape[-1] // n_agents
    if width * n_agents != values.shape[-1]:
        raise ValueError(
            f"last axis of length {values.shape[-1]} does not split into "
            f"{n_agents} equal blocks"
        )
    v = _reflector(n_agents)
    blocks = values.reshape(*values.shape[:-1], n_agents, width)
    # (I - 2vv') applied across the block axis.
    projection = np.tensordot(blocks, v, axes=([-2], [0]))      # (..., width)
    return (blocks - 2.0 * projection[..., None, :] * v[:, None]).reshape(
        values.shape
    )


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeanFieldIPS:
    """N agents, each d-dimensional, coupled only through their average.

    Attributes
    ----------
    A, B : (d, d) arrays
        Own dynamics and the strength of the pull towards the group
        average, as in the model equation above.
    Q, R : (d, d) and (k, k) arrays
        Process and measurement noise, the same for every agent.
    H : (k, d) array
        Measurement matrix, the same for every agent.
    m0, P0 : (d,) and (d, d) arrays
        Prior for a single agent.  Agents start exchangeable and
        independent, which is what makes the initial covariance block
        diagonal in mode coordinates as well.
    n_agents : int
    """

    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: np.ndarray
    m0: np.ndarray
    P0: np.ndarray
    n_agents: int

    def __post_init__(self) -> None:
        for name in ("A", "B", "Q", "H", "R", "m0", "P0"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), float))
        if self.n_agents < 1:
            raise ValueError("n_agents must be at least 1")
        d, k = self.dim_x, self.dim_y
        for name, shape in (("A", (d, d)), ("B", (d, d)), ("Q", (d, d)),
                            ("H", (k, d)), ("R", (k, k)), ("m0", (d,)),
                            ("P0", (d, d))):
            if getattr(self, name).shape != shape:
                raise ValueError(
                    f"{name} has shape {getattr(self, name).shape}, expected {shape}"
                )

    @property
    def dim_x(self) -> int:
        """Dimension of one agent's state."""
        return self.A.shape[0]

    @property
    def dim_y(self) -> int:
        """Dimension of one agent's measurement."""
        return self.H.shape[0]

    def mode_transition(self, mode: int) -> np.ndarray:
        """A + B for the group-average mode, A for every deviation mode."""
        return self.A + self.B if mode == 0 else self.A

    def mode_model(self, mode: int, m0: np.ndarray) -> LGSSM:
        """The d-dimensional LGSSM governing one mode."""
        return LGSSM(
            F=self.mode_transition(mode), Q=self.Q, H=self.H, R=self.R,
            m0=m0, P0=self.P0,
        )

    def stacked(self) -> LGSSM:
        """The Nd-dimensional LGSSM: correct, and the thing to avoid running.

        Materialising this costs O((Nd)^2) memory and filtering it
        O((Nd)^3) per step.  It exists so that the decoupled route has
        something to be checked against.
        """
        n = self.n_agents
        identity = np.eye(n)
        averaging = np.full((n, n), 1.0 / n)
        return LGSSM(
            F=np.kron(identity, self.A) + np.kron(averaging, self.B),
            Q=np.kron(identity, self.Q),
            H=np.kron(identity, self.H),
            R=np.kron(identity, self.R),
            m0=np.tile(self.m0, n),
            P0=np.kron(identity, self.P0),
        )

    def mode_initial_means(self) -> np.ndarray:
        """Prior means in mode coordinates, shape ``(n_agents, d)``.

        Agents all start at ``m0``, so in mode coordinates the whole prior
        mean sits on the group-average mode and the deviation modes start
        at zero.
        """
        stacked = np.tile(self.m0, self.n_agents)
        return switch_basis(stacked, self.n_agents).reshape(self.n_agents, -1)

    def simulate(self, n_steps: int, rng=None):
        """Draw a trajectory, returning ``(states, obs)`` in agent coordinates.

        Shapes are ``(n_steps + 1, n_agents, d)`` and
        ``(n_steps, n_agents, k)``.
        """
        from .kalman import simulate as _simulate

        states, obs = _simulate(self.stacked(), n_steps, rng)
        return (states.reshape(n_steps + 1, self.n_agents, self.dim_x),
                obs.reshape(n_steps, self.n_agents, self.dim_y))


# ---------------------------------------------------------------------------
# filtering and smoothing, one mode at a time
# ---------------------------------------------------------------------------


def _flatten_obs(model: MeanFieldIPS, y) -> np.ndarray:
    """Accept ``(T, N, k)`` or ``(T, N*k)`` and return ``(T, N*k)``."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 3:
        if y.shape[1:] != (model.n_agents, model.dim_y):
            raise ValueError(
                f"y has shape {y.shape}, expected (T, {model.n_agents}, "
                f"{model.dim_y})"
            )
        y = y.reshape(y.shape[0], -1)
    if y.ndim != 2 or y.shape[1] != model.n_agents * model.dim_y:
        raise ValueError(
            f"y has shape {y.shape}, expected (T, {model.n_agents * model.dim_y})"
        )
    if np.isnan(y).any():
        raise NotImplementedError(
            "the decoupled filter needs every agent measured at every step; "
            "a gap in one agent couples the modes back together, so filter "
            "model.stacked() instead"
        )
    return y


@dataclass(frozen=True)
class DecoupledFilterResult:
    """Filtering distributions, held one mode at a time.

    The per-mode results are the whole answer: anything in agent
    coordinates is a rotation away, and the accessors below do that
    rotation on demand rather than storing an Nd x Nd covariance that the
    decoupling exists to avoid.

    Attributes
    ----------
    modes : list of FilterResult
        One per mode, each d-dimensional.  ``modes[0]`` is the group
        average.
    n_agents : int
    loglik : float
        log p(y_{1:T}).  The modes are independent given the parameters,
        so this is the sum of theirs -- and it equals the log-likelihood
        of the stacked model exactly, the transformation being orthogonal.
    """

    modes: List[FilterResult]
    n_agents: int
    loglik: float

    @property
    def mode_means(self) -> np.ndarray:
        """``(T, n_agents, d)``, indexed by mode rather than by agent."""
        return np.stack([m.means for m in self.modes], axis=1)

    def agent_means(self) -> np.ndarray:
        """``(T, n_agents, d)`` filtering means, one per agent.

        Costs O(T N d): a reflection, not a matrix product.
        """
        stacked = self.mode_means.reshape(self.mode_means.shape[0], -1)
        return switch_basis(stacked, self.n_agents).reshape(self.mode_means.shape)

    def agent_covs(self, agent: int) -> np.ndarray:
        """``(T, d, d)`` marginal covariance of one agent.

        The modes are independent, so agent i's covariance is the weighted
        sum of the mode covariances with weights U_ij^2 -- no Nd x Nd
        matrix anywhere.
        """
        if not 0 <= agent < self.n_agents:
            raise ValueError(f"agent must be in [0, {self.n_agents})")
        weights = mean_basis(self.n_agents)[agent] ** 2
        covs = np.stack([m.covs for m in self.modes])          # (N, T, d, d)
        return np.tensordot(weights, covs, axes=([0], [0]))

    def mean_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """Filtering distribution of the group average xbar_t.

        The average is the first mode divided by sqrt(N) -- which is the
        reason that mode is worth separating out in the first place.
        """
        scale = np.sqrt(self.n_agents)
        return self.modes[0].means / scale, self.modes[0].covs / self.n_agents

    def to_stacked(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(T, Nd)`` means and ``(T, Nd, Nd)`` covariances, for checking.

        Builds the dense covariance the decoupling exists to avoid, so it
        is O(T N^2 d^2) in memory.  Use it to verify, not to compute.
        """
        n, d = self.n_agents, self.modes[0].means.shape[1]
        steps = self.modes[0].means.shape[0]
        basis = np.kron(mean_basis(n), np.eye(d))
        means = self.mode_means.reshape(steps, -1) @ basis.T
        covs = np.empty((steps, n * d, n * d))
        block = np.zeros((n * d, n * d))
        for t in range(steps):
            block[:] = 0.0
            for mode, result in enumerate(self.modes):
                block[mode * d:(mode + 1) * d, mode * d:(mode + 1) * d] = result.covs[t]
            covs[t] = _symmetrise(basis @ block @ basis.T)
        return means, covs


@dataclass(frozen=True)
class DecoupledSmootherResult:
    """Smoothing distributions, held one mode at a time.

    Attributes
    ----------
    modes : list of SmootherResult
    n_agents : int
    """

    modes: List[SmootherResult]
    n_agents: int

    @property
    def mode_means(self) -> np.ndarray:
        return np.stack([m.means for m in self.modes], axis=1)

    def agent_means(self) -> np.ndarray:
        """``(T, n_agents, d)`` smoothing means, one per agent."""
        shape = self.mode_means.shape
        stacked = self.mode_means.reshape(shape[0], -1)
        return switch_basis(stacked, self.n_agents).reshape(shape)

    def mean_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """Smoothing distribution of the group average."""
        scale = np.sqrt(self.n_agents)
        return self.modes[0].means / scale, self.modes[0].covs / self.n_agents

    def to_stacked(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(T, Nd)`` means and ``(T, Nd, Nd)`` covariances, for checking."""
        n, d = self.n_agents, self.modes[0].means.shape[1]
        steps = self.modes[0].means.shape[0]
        basis = np.kron(mean_basis(n), np.eye(d))
        means = self.mode_means.reshape(steps, -1) @ basis.T
        covs = np.empty((steps, n * d, n * d))
        block = np.zeros((n * d, n * d))
        for t in range(steps):
            block[:] = 0.0
            for mode, result in enumerate(self.modes):
                block[mode * d:(mode + 1) * d, mode * d:(mode + 1) * d] = result.covs[t]
            covs[t] = _symmetrise(basis @ block @ basis.T)
        return means, covs


def decoupled_filter(model: MeanFieldIPS, y, form: str = "joseph"):
    """Filter an interacting particle system in O(N) per step.

    Rotates the measurements into mode coordinates, runs one
    d-dimensional Kalman filter per mode, and returns the modes.  The
    answer is exactly that of ``kalman_filter(model.stacked(), y)`` --
    the same distribution in a different basis -- at a cost linear in the
    number of agents rather than cubic.

    Parameters
    ----------
    model : MeanFieldIPS
    y : (T, n_agents, k) or (T, n_agents * k) array
        Measurements.  Missing values are not supported: a gap in one
        agent breaks the symmetry the decoupling rests on.
    form : str
        Passed through to :func:`lgssm.kalman_filter`.

    Returns
    -------
    DecoupledFilterResult
    """
    y = _flatten_obs(model, y)
    n, k = model.n_agents, model.dim_y
    mode_obs = switch_basis(y, n)
    initial = model.mode_initial_means()

    results = [
        kalman_filter(model.mode_model(mode, initial[mode]),
                      mode_obs[:, mode * k:(mode + 1) * k], form=form)
        for mode in range(n)
    ]
    return DecoupledFilterResult(
        modes=results, n_agents=n,
        loglik=float(sum(r.loglik for r in results)),
    )


def decoupled_smoother(model: MeanFieldIPS, result: DecoupledFilterResult):
    """Smooth each mode of a completed :func:`decoupled_filter` pass."""
    initial = model.mode_initial_means()
    return DecoupledSmootherResult(
        modes=[
            rts_smoother(model.mode_model(mode, initial[mode]), filtered)
            for mode, filtered in enumerate(result.modes)
        ],
        n_agents=result.n_agents,
    )


# ---------------------------------------------------------------------------
# estimating A and B, with the structure respected
# ---------------------------------------------------------------------------


def _mean_field_statistics(model: MeanFieldIPS, y, smoothed):
    """Sufficient statistics for the (A, B) regression, from the modes.

    The M-step regresses x^i_t on (x^i_{t-1}, xbar_{t-1}), so it needs
    sums over agents of second moments.  Those collapse onto the modes:
    the reflection is orthogonal, so sum_i U_ij U_il = delta_jl, and the
    average is mode 0 over sqrt(N).  Every sum below is therefore over
    modes, and the agent index never appears -- which is what keeps the
    E-step linear in N.
    """
    n, d = model.n_agents, model.dim_x
    steps = smoothed.modes[0].means.shape[0]

    # Mode-wise moments, with index 0 meaning x_0.
    means = np.stack([
        np.vstack([m.initial_mean[None, :], m.means]) for m in smoothed.modes
    ])                                                      # (N, T+1, d)
    covs = np.stack([
        np.concatenate([m.initial_cov[None, :, :], m.covs]) for m in smoothed.modes
    ])                                                      # (N, T+1, d, d)
    cross = np.stack([m.cross_covs for m in smoothed.modes])  # (N, T, d, d)

    # sum over modes of E[z_t z_t'], E[z_t z_{t-1}'], E[z_{t-1} z_{t-1}'].
    second = np.zeros((d, d))        # sum_i E[x^i_t x^i_t']
    cross_sum = np.zeros((d, d))     # sum_i E[x^i_t x^i_{t-1}']
    previous = np.zeros((d, d))      # sum_i E[x^i_{t-1} x^i_{t-1}']
    # the same three against the group average, which is mode 0 alone
    cross_bar = np.zeros((d, d))     # sum_i E[x^i_t xbar_{t-1}']
    prev_bar = np.zeros((d, d))      # sum_i E[x^i_{t-1} xbar_{t-1}']
    bar_bar = np.zeros((d, d))       # sum_i E[xbar_{t-1} xbar_{t-1}']

    for t in range(1, steps + 1):
        i = t - 1
        second += (covs[:, t] + means[:, t, :, None] * means[:, t, None, :]).sum(0)
        cross_sum += (cross[:, i].transpose(0, 2, 1)
                      + means[:, t, :, None] * means[:, t - 1, None, :]).sum(0)
        previous += (covs[:, t - 1]
                     + means[:, t - 1, :, None] * means[:, t - 1, None, :]).sum(0)
        # mode 0 carries the whole of the group average
        cross_bar += cross[0, i].T + np.outer(means[0, t], means[0, t - 1])
        prev_bar += covs[0, t - 1] + np.outer(means[0, t - 1], means[0, t - 1])
        bar_bar += covs[0, t - 1] + np.outer(means[0, t - 1], means[0, t - 1])

    # The (A, B) regression, in block form.
    rhs = np.hstack([cross_sum, cross_bar])                        # (d, 2d)
    gram = np.block([[previous, prev_bar], [prev_bar.T, bar_bar]])  # (2d, 2d)
    return second, rhs, gram, steps, n


def _mean_field_measurement_statistics(model, y, smoothed):
    """The two sums the R update needs, again without touching an agent."""
    n, k = model.n_agents, model.dim_y
    agent_means = smoothed.agent_means()                   # (T, N, d)
    residual = y.reshape(agent_means.shape[0], n, -1) - agent_means @ model.H.T
    outer = np.einsum("tni,tnj->ij", residual, residual)
    # sum_i Cov(x^i_t) = sum over modes of the mode covariance.
    cov_sum = sum(m.covs for m in smoothed.modes).sum(axis=0)
    return outer + model.H @ cov_sum @ model.H.T


@dataclass(frozen=True)
class MeanFieldFit:
    """Output of :func:`fit_mean_field`."""

    model: MeanFieldIPS
    loglik: np.ndarray
    n_iter: int
    converged: bool

    @property
    def loglik_increase(self) -> float:
        return float(self.loglik[-1] - self.loglik[0])


def fit_mean_field(
    model: MeanFieldIPS,
    y,
    estimate: Sequence[str] = ("A", "B", "Q", "R"),
    max_iter: int = 100,
    tol: float = 1e-6,
) -> MeanFieldFit:
    """Fit a mean-field system by EM, respecting the coupling structure.

    :func:`lgssm.fit_em` would estimate the Nd x Nd transition as a free
    matrix, which throws away everything known about the model and is not
    identifiable from one run.  Here the M-step solves for the d x d pair
    (A, B) instead, by regressing each agent's next state on its own
    state and on the group average -- one regression in 2d unknowns,
    whatever N is.

    ``H``, ``m0`` and ``P0`` are held fixed.  The E-step is
    :func:`decoupled_filter` followed by :func:`decoupled_smoother`, so
    the whole fit is linear in the number of agents.

    Parameters
    ----------
    model : MeanFieldIPS
        Starting parameters, and the statement of what is held fixed.
    y : (T, n_agents, k) or (T, n_agents * k) array
    estimate : sequence of str
        Any of ``"A"``, ``"B"``, ``"Q"``, ``"R"``.
    max_iter, tol : int, float
        As in :func:`lgssm.fit_em`.

    Returns
    -------
    MeanFieldFit
    """
    estimate = tuple(estimate)
    unknown = [name for name in estimate if name not in ("A", "B", "Q", "R")]
    if unknown:
        raise ValueError(f"cannot estimate {unknown}; choose from A, B, Q, R")

    y = _flatten_obs(model, y)
    history: List[float] = []
    current = model
    converged = False
    n_iter = 0

    for _ in range(max_iter):
        filtered = decoupled_filter(current, y)
        history.append(filtered.loglik)
        if len(history) >= 2 and history[-1] - history[-2] <= tol:
            converged = True
            break
        smoothed = decoupled_smoother(current, filtered)
        current = _mean_field_m_step(current, y, smoothed, estimate)
        n_iter += 1

    if not converged:
        history.append(decoupled_filter(current, y).loglik)

    return MeanFieldFit(model=current, loglik=np.asarray(history),
                        n_iter=n_iter, converged=converged)


def _mean_field_m_step(model, y, smoothed, estimate):
    second, rhs, gram, steps, n = _mean_field_statistics(model, y, smoothed)
    d = model.dim_x

    A, B = model.A, model.B
    if "A" in estimate or "B" in estimate:
        if "A" in estimate and "B" in estimate:
            solved = np.linalg.solve(gram, rhs.T).T                # (d, 2d)
            A, B = solved[:, :d], solved[:, d:]
        elif "A" in estimate:
            # B fixed: move its contribution to the other side.
            A = np.linalg.solve(gram[:d, :d],
                                (rhs[:, :d] - B @ gram[d:, :d]).T).T
        else:
            B = np.linalg.solve(gram[d:, d:],
                                (rhs[:, d:] - A @ gram[:d, d:]).T).T

    Q = model.Q
    if "Q" in estimate:
        coefficients = np.hstack([A, B])
        residual = (second - coefficients @ rhs.T - rhs @ coefficients.T
                    + coefficients @ gram @ coefficients.T)
        Q = _symmetrise(residual / (n * steps))

    R = model.R
    if "R" in estimate:
        updated = MeanFieldIPS(A=A, B=B, Q=Q, H=model.H, R=model.R,
                               m0=model.m0, P0=model.P0, n_agents=n)
        R = _symmetrise(
            _mean_field_measurement_statistics(updated, y, smoothed)
            / (n * steps)
        )

    return MeanFieldIPS(A=A, B=B, Q=Q, H=model.H, R=R, m0=model.m0,
                        P0=model.P0, n_agents=n)


# ---------------------------------------------------------------------------
# learning a general interaction network, with a sparsity penalty
# ---------------------------------------------------------------------------


def network_model(blocks: np.ndarray, Q, H, R, m0, P0) -> LGSSM:
    """Assemble the stacked LGSSM of a general interaction network.

    ``blocks`` has shape ``(N, N, d, d)``: ``blocks[i, j]`` is the d x d
    influence of agent j on agent i at the next step, with the diagonal
    holding each agent's own dynamics.  No mean-field structure is
    assumed, so nothing here decouples.
    """
    blocks = np.asarray(blocks, dtype=float)
    n, _, d, _ = blocks.shape
    identity = np.eye(n)
    return LGSSM(
        F=blocks.transpose(0, 2, 1, 3).reshape(n * d, n * d),
        Q=np.kron(identity, np.asarray(Q, float)),
        H=np.kron(identity, np.asarray(H, float)),
        R=np.kron(identity, np.asarray(R, float)),
        m0=np.tile(np.asarray(m0, float), n),
        P0=np.kron(identity, np.asarray(P0, float)),
    )


def transition_mask(
    n_agents: int,
    dim: int,
    edges: Optional[np.ndarray] = None,
    pattern: Optional[np.ndarray] = None,
    own_pattern: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a boolean mask saying which entries of the transition are free.

    ``True`` means estimate it, ``False`` means hold it at whatever the
    starting model has.  This is how a model is restricted rather than
    merely penalised, and on real data the restriction usually matters
    more: four agents with four state variables each give twelve
    off-diagonal blocks of sixteen entries, which is 192 interaction
    parameters to learn from eight observed channels.  Penalised EM on
    that returns noise.  Saying in advance that an interaction acts on
    velocity through position cuts it to 48.

    Parameters
    ----------
    n_agents, dim : int
        Agents, and the dimension of one agent's state.
    edges : (n_agents, n_agents) bool array, optional
        Which blocks may be non-zero at all -- the a priori network.
        The diagonal is ignored; use ``own_pattern`` for own dynamics.
        Default: every edge allowed.
    pattern : (dim, dim) bool array, optional
        Which entries within an allowed off-diagonal block are free.
        Default: all of them.
    own_pattern : (dim, dim) bool array, optional
        The same for the diagonal blocks, an agent's own dynamics.
        Default: all free.  Pass ``np.zeros((dim, dim), bool)`` to hold
        known dynamics fixed, as when the motion is constant-velocity by
        construction and only the coupling is in question.

    Returns
    -------
    (n_agents * dim, n_agents * dim) bool array

    Examples
    --------
    A back four whose own motion is known constant velocity, with state
    ``(x, y, vx, vy)``, and interactions allowed to act on a teammate's
    velocity through their position::

        pattern = np.zeros((4, 4), bool)
        pattern[2:, :2] = True              # velocity rows, position columns
        mask = transition_mask(4, 4, pattern=pattern,
                               own_pattern=np.zeros((4, 4), bool))
    """
    if n_agents < 1 or dim < 1:
        raise ValueError("n_agents and dim must be positive")

    if edges is None:
        edges = np.ones((n_agents, n_agents), dtype=bool)
    edges = np.asarray(edges, dtype=bool)
    if edges.shape != (n_agents, n_agents):
        raise ValueError(
            f"edges has shape {edges.shape}, expected {(n_agents, n_agents)}"
        )

    def square(value, name):
        if value is None:
            return np.ones((dim, dim), dtype=bool)
        value = np.asarray(value, dtype=bool)
        if value.shape != (dim, dim):
            raise ValueError(
                f"{name} has shape {value.shape}, expected {(dim, dim)}"
            )
        return value

    pattern = square(pattern, "pattern")
    own_pattern = square(own_pattern, "own_pattern")

    blocks = np.zeros((n_agents, n_agents, dim, dim), dtype=bool)
    for i in range(n_agents):
        for j in range(n_agents):
            if i == j:
                blocks[i, j] = own_pattern
            elif edges[i, j]:
                blocks[i, j] = pattern
    return _from_blocks(blocks.astype(float)).astype(bool)


def _blocks_of(F: np.ndarray, n_agents: int) -> np.ndarray:
    d = F.shape[0] // n_agents
    return F.reshape(n_agents, d, n_agents, d).transpose(0, 2, 1, 3)


def _from_blocks(blocks: np.ndarray) -> np.ndarray:
    n, _, d, _ = blocks.shape
    return blocks.transpose(0, 2, 1, 3).reshape(n * d, n * d)


PENALTIES = ("group", "entry")


def _off_diagonal_sizes(blocks: np.ndarray, kind: str,
                        free: Optional[np.ndarray] = None) -> np.ndarray:
    """``(N, N)`` penalty contribution of each block, before summing.

    Only the free entries count.  An entry held fixed by a mask is not a
    parameter, so penalising it would shrink the free entries of its
    block for no reason.
    """
    if free is not None:
        blocks = np.where(free, blocks, 0.0)
    if kind == "group":
        return np.linalg.norm(blocks, axis=(2, 3))
    if kind == "entry":
        return np.abs(blocks).sum(axis=(2, 3))
    raise ValueError(f"penalty_kind must be one of {PENALTIES}, not {kind!r}")


def _shrink_off_diagonal(blocks: np.ndarray, amount: float, kind: str,
                         free: Optional[np.ndarray] = None) -> np.ndarray:
    """Proximal operator of the off-diagonal penalty.

    ``"group"`` penalises ``sum_{i != j} ||B_ij||_F`` and shrinks each
    block as a whole, so an edge is kept or dropped entire.  That is
    almost always what is wanted of an interaction network: the question
    is whether agent j influences agent i at all, not which entries of
    that influence are non-zero.

    ``"entry"`` penalises ``sum_{i != j} ||B_ij||_1`` and thresholds
    entry by entry, which can leave a block with three zeros and one
    survivor -- sparser, but no longer a statement about edges.

    Either way the diagonal blocks are each agent's own dynamics and are
    not penalised, so they pass through untouched.
    """
    working = blocks if free is None else np.where(free, blocks, 0.0)
    if kind == "group":
        norms = np.linalg.norm(working, axis=(2, 3), keepdims=True)
        safe = np.where(norms > 0.0, norms, 1.0)
        scale = np.where(norms > 0.0, np.maximum(0.0, 1.0 - amount / safe), 0.0)
        out = working * scale
    elif kind == "entry":
        out = np.sign(working) * np.maximum(np.abs(working) - amount, 0.0)
    else:
        raise ValueError(f"penalty_kind must be one of {PENALTIES}, not {kind!r}")
    diagonal = np.arange(blocks.shape[0])
    out[diagonal, diagonal] = blocks[diagonal, diagonal]
    if free is not None:
        # An entry the mask holds fixed is not shrunk towards anything.
        out = np.where(free, out, blocks)
    return out


def _penalised_transition(
    S10: np.ndarray, S00: np.ndarray, Q: np.ndarray, n_agents: int,
    start: np.ndarray, penalty: float, kind: str, max_iter: int, tol: float,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Minimise the M-step objective plus an l1 penalty, by FISTA.

    The unpenalised M-step objective is, up to constants,

        (1/2) tr( Q^-1 (F S00 F' - 2 F S10') ),

    a smooth convex quadratic in F with gradient Q^-1 (F S00 - S10).
    Adding ``penalty * sum_{i != j} ||F_ij||_1`` keeps it convex but
    removes the closed form, so take proximal gradient steps with
    Nesterov acceleration: a gradient step on the quadratic, then a soft
    threshold on the off-diagonal blocks.

    At ``penalty = 0`` the shrinkage does nothing and this converges to
    the ordinary ``S10 S00^-1``, which the tests check.

    ``S10`` is expected to have had any known drift removed already; see
    :func:`fit_network`.
    """
    Q_inverse = np.linalg.inv(Q)
    # Lipschitz constant of the gradient, which sets the step length.
    lipschitz = float(np.linalg.norm(Q_inverse, 2) * np.linalg.norm(S00, 2))
    if lipschitz <= 0.0:
        return start
    step = 1.0 / lipschitz

    free = None if mask is None else _blocks_of(mask.astype(float), n_agents) > 0.5
    fixed = start.copy()

    current = start.copy()
    momentum = current.copy()
    weight = 1.0
    for _ in range(max_iter):
        gradient = Q_inverse @ (momentum @ S00 - S10)
        stepped = momentum - step * gradient
        if mask is not None:
            # Project back onto the subspace the mask defines before
            # shrinking, so the penalty sees only the free entries.
            stepped = np.where(mask, stepped, fixed)
        candidate = _from_blocks(_shrink_off_diagonal(
            _blocks_of(stepped, n_agents), step * penalty, kind, free=free,
        ))
        if mask is not None:
            candidate = np.where(mask, candidate, fixed)
        next_weight = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * weight ** 2))
        momentum = candidate + ((weight - 1.0) / next_weight) * (candidate - current)
        shift = np.abs(candidate - current).max()
        current, weight = candidate, next_weight
        if shift < tol:
            break
    return current


@dataclass(frozen=True)
class NetworkFit:
    """Output of :func:`fit_network`."""

    blocks: np.ndarray
    Q: np.ndarray
    model: LGSSM
    objective: np.ndarray
    n_iter: int
    converged: bool


def fit_network(
    model: LGSSM,
    y,
    n_agents: int,
    penalty: float = 0.0,
    penalty_kind: str = "entry",
    mask: Optional[np.ndarray] = None,
    estimate_Q: bool = True,
    max_iter: int = 100,
    tol: float = 1e-6,
    inner_iter: int = 500,
    inner_tol: float = 1e-10,
) -> NetworkFit:
    """Learn a sparse interaction network by penalised EM.

    Maximises ``log p(y) - penalty * sum_{i != j} size(B_ij)`` over the
    stacked transition, so that the data decides which agents influence
    which rather than the modeller deciding in advance.  Each agent's own
    dynamics, the diagonal blocks, are left unpenalised.

    The default ``size`` is the entrywise absolute sum, so the objective
    is the one the report states,

        max_theta  log p(y) - lambda * sum_{i != j} ||B_ij||_1,

    and the M-step is the lasso of Example 5.1 again.  Pass
    ``penalty_kind="group"`` for the Frobenius norm instead, which keeps
    or drops a whole edge rather than thresholding its entries one by
    one -- better suited to asking whether an edge exists at all, but a
    different objective from the one written down.

    A known drift ``u`` on the model is treated as known, exactly as
    :func:`lgssm.fit_em` treats it: the transition is fitted to
    ``x_t - u_t`` rather than to ``x_t``, so the dynamics are not asked
    to explain a displacement that was given.

    The E-step is the ordinary filter and smoother on the stacked model,
    which costs O((Nd)^3) per step: a general network has no structure to
    exploit, and that is exactly the price the mean-field case avoids.
    The M-step is proximal gradient on the penalised objective.

    Monotonicity still holds -- each half-step increases the penalised
    objective -- and ``objective`` records it so that a caller can check
    rather than trust.

    Parameters
    ----------
    model : LGSSM
        The stacked starting model, of dimension ``n_agents * d``.
    y : (T, n_agents * k) array
    n_agents : int
    penalty : float
        The lambda of the objective.  Zero recovers ordinary EM for F.
    penalty_kind : str
        ``"entry"`` (default, the report's objective) or ``"group"``;
        see above.
    mask : (N*d, N*d) bool array, optional
        Which entries of the transition are free.  Entries that are
        ``False`` stay at their value in ``model`` for the whole fit, so
        this is how an a priori network, or a restriction such as
        "interactions act on velocity through position", is imposed
        rather than merely encouraged.  See :func:`transition_mask`.
        Fixed entries are not penalised, since they are not parameters.
    estimate_Q : bool
        Whether to update the process noise alongside the network.
    max_iter, tol : int, float
        Outer EM iterations and their tolerance.
    inner_iter, inner_tol : int, float
        Proximal gradient iterations within one M-step, and theirs.

    Returns
    -------
    NetworkFit
    """
    if penalty < 0.0:
        raise ValueError("penalty must be non-negative")
    if penalty_kind not in PENALTIES:
        raise ValueError(
            f"penalty_kind must be one of {PENALTIES}, not {penalty_kind!r}"
        )
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != model.F.shape:
            raise ValueError(
                f"mask has shape {mask.shape}, expected {model.F.shape}"
            )
    free_blocks = None if mask is None else _blocks_of(
        mask.astype(float), n_agents) > 0.5
    y = _as_obs_array(model, y)
    if np.isnan(y).any():
        raise NotImplementedError("missing measurements are not supported here")

    def penalised(current: LGSSM, loglik: float) -> float:
        sizes = _off_diagonal_sizes(_blocks_of(current.F, n_agents),
                                    penalty_kind, free=free_blocks)
        diagonal = np.arange(n_agents)
        total = float(sizes.sum() - sizes[diagonal, diagonal].sum())
        return loglik - penalty * total

    history: List[float] = []
    current = model
    converged = False
    n_iter = 0

    for _ in range(max_iter):
        filtered = kalman_filter(current, y)
        history.append(penalised(current, filtered.loglik))
        if len(history) >= 2 and history[-1] - history[-2] <= tol:
            converged = True
            break
        smoothed = rts_smoother(current, filtered)

        means = np.vstack([smoothed.initial_mean[None, :], smoothed.means])
        covs = np.concatenate([smoothed.initial_cov[None, :, :], smoothed.covs])
        steps = smoothed.means.shape[0]
        S11 = np.zeros_like(current.F)
        S10 = np.zeros_like(current.F)
        S00 = np.zeros_like(current.F)
        # sum_t u_t m_{t-1}', the part of the cross moment the known
        # drift already accounts for.  Zero when there is no drift.
        drift_cross = np.zeros_like(current.F)
        for t in range(1, steps + 1):
            i = t - 1
            S11 += covs[t] + np.outer(means[t], means[t])
            S10 += smoothed.cross_covs[i].T + np.outer(means[t], means[t - 1])
            S00 += covs[t - 1] + np.outer(means[t - 1], means[t - 1])
            if current.u is not None:
                drift_cross += np.outer(current.u_at(i), means[t - 1])

        # Fit the transition to x_t - u_t: a displacement that was given
        # is not the dynamics' job to explain.  Taken per step, so a
        # time-varying drift is handled as well as a constant one.
        F = _penalised_transition(S10 - drift_cross, S00, current.Q, n_agents,
                                  current.F, penalty, penalty_kind,
                                  inner_iter, inner_tol, mask=mask)

        Q = current.Q
        if estimate_Q:
            residual = S11 - F @ S10.T - S10 @ F.T + F @ S00 @ F.T
            if current.u is not None:
                # Second moment of x_t - F x_{t-1} - u_t rather than of
                # x_t - F x_{t-1}; the cross terms do not vanish.
                for t in range(1, steps + 1):
                    u = current.u_at(t - 1)
                    gap = means[t] - F @ means[t - 1]
                    residual += (np.outer(u, u) - np.outer(u, gap)
                                 - np.outer(gap, u))
            Q = _symmetrise(residual / steps)

        current = LGSSM(F=F, Q=Q, H=current.H, R=current.R, m0=current.m0,
                        P0=current.P0, u=current.u)
        n_iter += 1

    if not converged:
        history.append(penalised(current, kalman_filter(current, y).loglik))

    return NetworkFit(
        blocks=_blocks_of(current.F, n_agents), Q=current.Q, model=current,
        objective=np.asarray(history), n_iter=n_iter, converged=converged,
    )
