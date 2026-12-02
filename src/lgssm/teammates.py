"""Section 8's teammate model: who helps predict a footballer's next position.

Ten outfield players.  Each has a hidden position and velocity on the
pitch, tracking gives noisy positions, and the velocity update responds
to three things: the player's own velocity, the ball, and the teammates.

    p_i,t+1 = p_i,t + dt v_i,t                          + w^p
    v_i,t+1 = rho v_i,t + dt [beta (b_t - p_i,t) + u_i,t] + w^v
    y_i,t   = p_i,t + r

The three models of Section 8 differ only in the teammate term u_i,t:
zero for the baseline, ``a (p_i - mean p)`` for the mean field, and
``sum_j A_ij (p_i - p_j)`` for the network.  Setting every A_ij = a/N
recovers the mean field exactly, so the three are nested and the forecast
comparison between them is a fair one.

**The sign convention is the thing to hold on to.**  The difference is
written ``p_i - p_j``, so a *negative* A_ij accelerates player i towards
teammate j.  Neither sign is "good": a positive coefficient can be a
full-back stepping away to press while someone covers behind him.

Why this module exists
----------------------
``fit_network`` in :mod:`lgssm.ips` maximises the same penalised
objective, but over free matrix entries under a boolean mask.  This model
needs something a mask cannot express: **one scalar per directed link,
controlling four entries at once**.  A_ij puts ``-dt A_ij`` on the block
mapping j's position into i's velocity and ``+dt A_ij`` at the same place
in i's own block -- the two halves of the relative position.  A mask says
which entries are *allowed*; it cannot say that four of them are *the
same number*.  With ten players that is the difference between 90
parameters and the 360 the best available mask can manage, against 20
observed channels per frame.

How the M-step works
--------------------
Write the velocity row for player i as a regression:

    v_i,t = rho * v_i,t-1
          + beta * dt (b_t-1 - p_i,t-1)
          + sum_j A_ij * dt (p_i,t-1 - p_j,t-1)
          + w^v .

Every regressor is a linear function of the latent state plus a known
multiple of the ball.  So the expected complete-data objective is a
quadratic in theta = (rho, beta, A) whose coefficients are *2x2 block
traces* of the smoother's moment sums -- the term that makes this EM
rather than regression on smoothed means is the posterior covariance
inside those sums.  The quadratic is assembled once per M-step, at a cost
independent of the passage length, and the L1 part is then solved by
coordinate descent, exactly, one coefficient at a time.

rho and beta are shared across all ten players; each A_ij belongs to one
player's row.  beta is the awkward one, because it appears in the
transition *and* in the ball input, so it is tied across the two.  That
is handled here by carrying the ball's contribution through the same
regressor machinery rather than treating the drift as wholly known.

Noise is updated conditionally (ECM): the coefficients move with the
variances held at their current values, then the variances move with the
new coefficients.  Each conditional step increases the penalised
objective, which ``fit_model`` records per iteration so that a caller can
check rather than trust.

Run the experiments from ``notebooks/chapter8_teammates.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kalman import LGSSM, kalman_filter, rts_smoother

__all__ = [
    "ROLES",
    "KINDS",
    "FORMATION",
    "TeammateParams",
    "Passage",
    "Moments",
    "TeammateFit",
    "model_matrices",
    "process_cov",
    "as_lgssm",
    "passage_prior",
    "planted_links",
    "simulate_passage",
    "rts_moments",
    "penalised_m_step",
    "kkt_violation",
    "fit_model",
    "forecast_1s",
    "forecast_errors",
    "selected_links",
    "spectral_radius",
    "coefficient_keys",
]

STATE = 4      # (x, y, vx, vy) per player
SPACE = 2      # the pitch is two-dimensional
KINDS = ("ball", "mean", "network")

#: The ten outfield roles, in column order.  The order is fixed here and
#: must be the same in every match, or a learned coefficient has no
#: consistent football meaning across fixtures.  These are the slots
#: :data:`lgssm.idsse.SLOTS` fills from the DFL position codes.
ROLES = ("LB", "LCB", "RCB", "RB", "LM", "CM", "RM", "LW", "ST", "RW")

#: A starting 4-3-3 shape in metres, on a pitch centred at the origin and
#: attacking towards +x.  Only used to place simulated passages.
FORMATION = np.array([
    [-30.0, -25.0],   # LB
    [-38.0,  -8.0],   # LCB
    [-38.0,   8.0],   # RCB
    [-30.0,  25.0],   # RB
    [-10.0, -15.0],   # LM
    [-12.0,   0.0],   # CM
    [-10.0,  15.0],   # RM
    [ 10.0, -22.0],   # LW
    [ 14.0,   0.0],   # ST
    [ 10.0,  22.0],   # RW
])

_VARIANCE_FLOOR = 1e-10


# ---------------------------------------------------------------------------
# state layout
# ---------------------------------------------------------------------------


def _pos(i: int) -> np.ndarray:
    """State indices holding player ``i``'s position."""
    return np.array([STATE * i, STATE * i + 1])


def _vel(i: int) -> np.ndarray:
    """State indices holding player ``i``'s velocity."""
    return np.array([STATE * i + 2, STATE * i + 3])


def _all_pos(n: int) -> np.ndarray:
    return np.concatenate([_pos(i) for i in range(n)])


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TeammateParams:
    """Movement parameters for a team of ``A.shape[0]`` players.

    Attributes
    ----------
    rho : float
        Velocity persistence per step.  Dimensionless.
    beta : float
        Response to the ball, in inverse seconds squared.
    A : (N, N) array
        Directed teammate coefficients, zero on the diagonal.  ``A[i, j]``
        is the arrow from source ``j`` to target ``i``, and a negative
        value accelerates ``i`` towards ``j``.
    sigma_p, sigma_v : float
        Process noise standard deviations, in metres and metres/second.
    sigma_r : float
        Measurement noise standard deviation, in metres.
    dt : float
        Seconds between frames.
    """

    rho: float
    beta: float
    A: np.ndarray
    sigma_p: float
    sigma_v: float
    sigma_r: float
    dt: float

    def __post_init__(self) -> None:
        A = np.asarray(self.A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"A must be square, got shape {A.shape}")
        if np.any(np.diag(A) != 0.0):
            raise ValueError("A must have a zero diagonal: no self-links")
        object.__setattr__(self, "A", A)
        for name in ("sigma_p", "sigma_v", "sigma_r", "dt"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    @property
    def n_players(self) -> int:
        return self.A.shape[0]

    @property
    def dim_x(self) -> int:
        return STATE * self.n_players

    def stable(self) -> bool:
        """Is the stacked transition's spectral radius below one?"""
        return spectral_radius(self) < 1.0


def model_matrices(params: TeammateParams) -> Tuple[np.ndarray, np.ndarray,
                                                    np.ndarray]:
    """Return ``(M, D, H)``: transition, ball input and observation.

    The same builder serves simulation, fitting and forecasting, so that
    the direction of every arrow stays consistent between them.  That is
    not a style preference: an arrow transposed in one of the three and
    not the others produces a study that looks fine and answers the
    reverse question.
    """
    n, dt = params.n_players, params.dt
    d = STATE * n
    eye = np.eye(SPACE)

    M = np.zeros((d, d))
    D = np.zeros((d, SPACE))
    H = np.zeros((SPACE * n, d))

    for i in range(n):
        P, V = _pos(i), _vel(i)
        total = params.A[i].sum()            # sigma_i; the diagonal is zero

        M[np.ix_(P, P)] = eye
        M[np.ix_(P, V)] = dt * eye
        # Own position enters i's velocity twice: once pulled by the ball,
        # once by the +dt A_ij half of every relative position.
        M[np.ix_(V, P)] = dt * (total - params.beta) * eye
        M[np.ix_(V, V)] = params.rho * eye

        for j in range(n):
            if i == j:
                continue
            M[np.ix_(V, _pos(j))] = -dt * params.A[i, j] * eye

        D[V, :] = dt * params.beta * eye
        H[np.ix_(np.array([SPACE * i, SPACE * i + 1]), P)] = eye

    return M, D, H


def process_cov(params: TeammateParams) -> np.ndarray:
    """Block-diagonal Q: independent position and velocity disturbances.

    Writing the two noises separately, rather than integrating a single
    acceleration over the step, is what keeps the velocity rows of the
    M-step separable from the position rows -- and the position rows
    carry no free parameters at all.
    """
    n = params.n_players
    diag = np.empty(STATE * n)
    for i in range(n):
        diag[_pos(i)] = params.sigma_p ** 2
        diag[_vel(i)] = params.sigma_v ** 2
    return np.diag(diag)


def spectral_radius(params: TeammateParams) -> float:
    """``max |eigenvalue|`` of the stacked transition.

    Section 8's plan derives, for the no-network case, that both roots of
    a player's own transition lie inside the unit circle exactly when
    ``beta > 0`` and ``rho + dt^2 beta < 1``.  With a network the
    effective anchor becomes ``beta - sigma_i``, so this is the number to
    report rather than the condition.
    """
    M, _, _ = model_matrices(params)
    return float(np.abs(np.linalg.eigvals(M)).max())


# ---------------------------------------------------------------------------
# passages
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Passage:
    """One uninterrupted stretch of play, at the working frequency.

    Frame 0 is used as the prior rather than as an observation, so a
    passage of ``n`` frames contributes ``n - 1`` transitions and ``n - 1``
    observations.  That avoids counting the first frame twice, once in the
    prior and once in the likelihood.

    Attributes
    ----------
    positions : (n_frames, n_players, 2) array
        Observed positions in metres.
    ball : (n_frames, 2) array
        Observed ball position in metres.
    true_states : (n_frames, 4 * n_players) array, optional
        Present for simulated passages only, and never shown to the
        estimator.
    label : str
        Free-form provenance, e.g. a match id and a passage number.
    possession : str
        ``"in"``, ``"out"`` or ``"unknown"`` at the passage start.
    """

    positions: np.ndarray
    ball: np.ndarray
    true_states: Optional[np.ndarray] = None
    label: str = ""
    possession: str = "unknown"

    def __post_init__(self) -> None:
        pos = np.asarray(self.positions, dtype=float)
        ball = np.asarray(self.ball, dtype=float)
        if pos.ndim != 3 or pos.shape[2] != SPACE:
            raise ValueError(
                f"positions must be (frames, players, 2), got {pos.shape}")
        if ball.shape != (pos.shape[0], SPACE):
            raise ValueError(
                f"ball must be ({pos.shape[0]}, 2), got {ball.shape}")
        if pos.shape[0] < 2:
            raise ValueError("a passage needs at least two frames")
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "ball", ball)

    @property
    def n_frames(self) -> int:
        return self.positions.shape[0]

    @property
    def n_players(self) -> int:
        return self.positions.shape[1]

    def observations(self) -> np.ndarray:
        """``(n_frames - 1, 2 * n_players)``: frames 1 onwards, flattened."""
        return self.positions[1:].reshape(self.n_frames - 1, -1)

    def drift_ball(self) -> np.ndarray:
        """``(n_frames - 1, 2)``: the ball at the start of each transition."""
        return self.ball[:-1]

    def true_positions(self) -> np.ndarray:
        """``(n_frames, n_players, 2)``: the noiseless positions.

        Simulated passages only.  Used to re-noise one set of player
        paths at several measurement-noise levels, so that a comparison
        across noise levels is not also a comparison across draws.
        """
        if self.true_states is None:
            raise ValueError("this passage carries no true states")
        return np.stack(
            [self.true_states[:, STATE * i:STATE * i + SPACE]
             for i in range(self.n_players)], axis=1)


def passage_prior(passage: Passage, params: TeammateParams,
                  speed_prior: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Prior for ``x_0``: frame 0's observation, and no velocity knowledge.

    Position starts at what was measured, with the measurement's own
    uncertainty.  Velocity starts at zero with a wide prior, since
    tracking never measures it -- ``speed_prior`` metres per second is the
    scale on which a player's velocity is unknown, not an estimate of it.
    """
    n = passage.n_players
    first = passage.positions[0]
    mean = np.zeros(STATE * n)
    diag = np.empty(STATE * n)
    for i in range(n):
        mean[_pos(i)] = first[i]
        diag[_pos(i)] = params.sigma_r ** 2
        diag[_vel(i)] = speed_prior ** 2
    return mean, np.diag(diag)


def as_lgssm(params: TeammateParams, passage: Passage,
             speed_prior: float = 4.0) -> LGSSM:
    """The stacked linear-Gaussian model for one passage.

    The ball enters as the known time-varying drift ``u_t = D b_t``, which
    ``LGSSM`` already supports, so no part of the filter or smoother
    needs changing to carry it.
    """
    M, D, H = model_matrices(params)
    mean, cov = passage_prior(passage, params, speed_prior)
    return LGSSM(
        F=M,
        Q=process_cov(params),
        H=H,
        R=params.sigma_r ** 2 * np.eye(SPACE * passage.n_players),
        m0=mean,
        P0=cov,
        u=passage.drift_ball() @ D.T,
    )


# ---------------------------------------------------------------------------
# simulation with known links
# ---------------------------------------------------------------------------


def planted_links(n_players: int = 10, strength: float = -0.07) -> np.ndarray:
    """Six directed links, designed so that recovery is a real test.

    ``strength`` scales the headline arrow, left-back to left winger,
    whose reverse is left at exactly zero -- the asymmetry the method
    claims to detect.  The rest are chosen to be awkward on purpose: one
    symmetric pair, where both directions are real, and one positive
    coefficient, so that a method which has quietly assumed attraction
    everywhere fails visibly.
    """
    index = {role: i for i, role in enumerate(ROLES)}
    A = np.zeros((n_players, n_players))

    def link(target: str, source: str, value: float) -> None:
        A[index[target], index[source]] = value

    link("LW", "LB", strength)          # the headline arrow ...
    #   ... and A[LB, LW] stays zero: the reverse is genuinely absent.
    link("RW", "RB", -0.06)
    link("LCB", "RCB", -0.05)           # a symmetric pair, both real
    link("RCB", "LCB", -0.05)
    link("ST", "CM", -0.04)
    link("CM", "ST", 0.03)              # positive: moving apart, not together
    return A


def _ball_path(n_frames: int, dt: float, rng: np.random.Generator,
               pitch: Tuple[float, float] = (105.0, 68.0)) -> np.ndarray:
    """A smooth ball path: a turning constant-speed curve, kept on the pitch.

    Smoothness matters more than realism here.  A jittery ball would give
    the estimator a strong, noisy regressor and flatter the ball term at
    the teammates' expense.
    """
    half_x, half_y = pitch[0] / 2.0, pitch[1] / 2.0
    position = np.array([rng.uniform(-30.0, 30.0), rng.uniform(-20.0, 20.0)])
    heading = rng.uniform(0.0, 2.0 * np.pi)
    speed = rng.uniform(4.0, 10.0)
    turn = rng.uniform(-0.25, 0.25)          # radians per second

    path = np.empty((n_frames, SPACE))
    for k in range(n_frames):
        path[k] = position
        heading += turn * dt
        position = position + speed * dt * np.array([np.cos(heading),
                                                     np.sin(heading)])
        position = np.clip(position, [-half_x, -half_y], [half_x, half_y])
    return path


def simulate_passage(params: TeammateParams, n_frames: int,
                     rng: np.random.Generator,
                     spread: float = 5.0,
                     speed: float = 1.5,
                     label: str = "") -> Passage:
    """One simulated passage: true states kept, noisy positions handed over.

    The estimator is given the noisy player positions, the ball path and
    the time step.  It is given neither the true velocities nor the links.
    """
    n = params.n_players
    M, D, _ = model_matrices(params)
    Q = process_cov(params)
    chol = np.linalg.cholesky(Q + 1e-15 * np.eye(Q.shape[0]))

    ball = _ball_path(n_frames, params.dt, rng)

    start = np.zeros(STATE * n)
    for i in range(n):
        start[_pos(i)] = FORMATION[i % FORMATION.shape[0]] + rng.normal(
            scale=spread, size=SPACE)
        start[_vel(i)] = rng.normal(scale=speed, size=SPACE)

    states = np.empty((n_frames, STATE * n))
    states[0] = start
    for k in range(n_frames - 1):
        noise = chol @ rng.standard_normal(STATE * n)
        states[k + 1] = M @ states[k] + D @ ball[k] + noise

    truth = np.array([[states[k][_pos(i)] for i in range(n)]
                      for k in range(n_frames)])
    observed = truth + params.sigma_r * rng.standard_normal(truth.shape)

    return Passage(positions=observed, ball=ball, true_states=states,
                   label=label)


# ---------------------------------------------------------------------------
# the E-step: moment sums
# ---------------------------------------------------------------------------


@dataclass
class Moments:
    """Sufficient statistics, summed over time and over passages.

    Everything the M-step needs is here, and nothing here grows with the
    passage length, so passages can be accumulated and then thrown away.
    """

    S00: np.ndarray          # sum_t E[x_{t-1} x_{t-1}']
    S10: np.ndarray          # sum_t E[x_t x_{t-1}']
    S11: np.ndarray          # sum_t E[x_t x_t']
    mb0: np.ndarray          # sum_t E[x_{t-1}] b_{t-1}'
    mb1: np.ndarray          # sum_t E[x_t] b_{t-1}'
    bb: float                # sum_t b_{t-1} . b_{t-1}
    obs_rss: float           # sum_t E||y_t - H x_t||^2
    n_trans: int
    n_obs: int
    loglik: float

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(
            S00=self.S00 + other.S00,
            S10=self.S10 + other.S10,
            S11=self.S11 + other.S11,
            mb0=self.mb0 + other.mb0,
            mb1=self.mb1 + other.mb1,
            bb=self.bb + other.bb,
            obs_rss=self.obs_rss + other.obs_rss,
            n_trans=self.n_trans + other.n_trans,
            n_obs=self.n_obs + other.n_obs,
            loglik=self.loglik + other.loglik,
        )


def rts_moments(passage: Passage, params: TeammateParams,
                speed_prior: float = 4.0) -> Moments:
    """Filter and smooth one passage, and return its moment sums.

    The posterior covariance inside ``S00``, ``S10`` and ``S11`` is the
    whole difference between EM and fitting to the smoothed means:
    ``E[x_t x_t' | y] = P_{t|T} + m_{t|T} m_{t|T}'``, and dropping the
    first term biases every coefficient towards zero.
    """
    y = passage.observations()
    ball = passage.drift_ball()
    model = as_lgssm(params, passage, speed_prior)

    filtered = kalman_filter(model, y)
    smoothed = rts_smoother(model, filtered)

    d = model.dim_x
    n_players = passage.n_players
    means = np.vstack([smoothed.initial_mean[None, :], smoothed.means])
    covs = np.concatenate([smoothed.initial_cov[None, :, :], smoothed.covs])
    steps = smoothed.means.shape[0]

    S00 = np.zeros((d, d))
    S10 = np.zeros((d, d))
    S11 = np.zeros((d, d))
    mb0 = np.zeros((d, SPACE))
    mb1 = np.zeros((d, SPACE))
    bb = 0.0

    for t in range(1, steps + 1):
        k = t - 1
        S11 += covs[t] + np.outer(means[t], means[t])
        S10 += smoothed.cross_covs[k].T + np.outer(means[t], means[t - 1])
        S00 += covs[t - 1] + np.outer(means[t - 1], means[t - 1])
        mb0 += np.outer(means[t - 1], ball[k])
        mb1 += np.outer(means[t], ball[k])
        bb += float(ball[k] @ ball[k])

    # H selects the position coordinates, so tr(H S H') is just their
    # diagonal: no need to multiply the 20x40 matrix through.
    pos_idx = _all_pos(n_players)
    obs_rss = 0.0
    for k in range(steps):
        t = k + 1
        predicted = means[t][pos_idx]
        obs_rss += float(
            y[k] @ y[k] - 2.0 * y[k] @ predicted
            + predicted @ predicted + covs[t][pos_idx, pos_idx].sum()
        )

    return Moments(S00=S00, S10=S10, S11=S11, mb0=mb0, mb1=mb1, bb=bb,
                   obs_rss=obs_rss, n_trans=steps, n_obs=steps,
                   loglik=float(filtered.loglik))


# ---------------------------------------------------------------------------
# the M-step: a quadratic in the coefficients, plus L1
# ---------------------------------------------------------------------------


def coefficient_keys(kind: str, n_players: int,
                     forbidden: Sequence[Tuple[int, int]] = ()
                     ) -> Tuple[List[object], Dict[object, int]]:
    """The free coefficients of one model, and their positions in theta.

    ``rho`` and ``beta`` come first in every model, so that the three are
    directly comparable and a fit of one can start from a fit of another.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    banned = {tuple(pair) for pair in forbidden}

    keys: List[object] = ["rho", "beta"]
    if kind == "mean":
        keys.append("a")
    elif kind == "network":
        for i in range(n_players):
            for j in range(n_players):
                if i != j and (i, j) not in banned:
                    keys.append(("A", i, j))
    return keys, {key: index for index, key in enumerate(keys)}


def _design(kind: str, params: TeammateParams, index: Dict[object, int]
            ) -> List[List[Tuple[int, List[Tuple[np.ndarray, float]], float]]]:
    """Per target player, the regressors of its velocity row.

    Each entry is ``(coefficient index, [(state indices, weight), ...],
    ball weight)``, so that the regressor is a weighted sum of 2-vectors
    taken from the state, plus a multiple of the ball.
    """
    n, dt = params.n_players, params.dt
    specs = []
    for i in range(n):
        entries: List[Tuple[int, List[Tuple[np.ndarray, float]], float]] = [
            (index["rho"], [(_vel(i), 1.0)], 0.0),
            # beta pulls towards the ball: -dt on own position in the
            # transition, +dt on the ball in the input.  One scalar, two
            # places, which is why the drift cannot be treated as known.
            (index["beta"], [(_pos(i), -dt)], dt),
        ]
        if kind == "mean":
            terms = [(_pos(i), dt * (1.0 - 1.0 / n))]
            terms += [(_pos(j), -dt / n) for j in range(n) if j != i]
            entries.append((index["a"], terms, 0.0))
        elif kind == "network":
            for j in range(n):
                key = ("A", i, j)
                if i != j and key in index:
                    entries.append(
                        (index[key], [(_pos(i), dt), (_pos(j), -dt)], 0.0))
        specs.append(entries)
    return specs


def _normal_equations(moments: Moments, specs, n_players: int, n_coef: int):
    """Assemble ``G``, ``h`` and the constant, for the velocity rows.

    The expected sum of squared velocity residuals is
    ``const - 2 theta'h + theta'G theta``.  Every entry is a 2x2 block
    trace of a moment sum, because each regressor is a 2-vector read off
    the state: ``x[a]'x[b]`` is the trace of ``E[x[a] x[b]']``.
    """
    S00, S10, S11 = moments.S00, moments.S10, moments.S11
    mb0, mb1, bb = moments.mb0, moments.mb1, moments.bb

    def btr(S: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        """tr of the 2x2 block ``S[a, b]``."""
        return S[a[0], b[0]] + S[a[1], b[1]]

    def bdot(MB: np.ndarray, a: np.ndarray) -> float:
        """sum_t E[x[a]] . b_t, read off a (d, 2) accumulator."""
        return MB[a[0], 0] + MB[a[1], 1]

    G = np.zeros((n_coef, n_coef))
    h = np.zeros(n_coef)
    const = 0.0

    for i, entries in enumerate(specs):
        V = _vel(i)
        const += btr(S11, V, V)
        for c, terms_c, ball_c in entries:
            h[c] += sum(w * btr(S10, V, idx) for idx, w in terms_c)
            h[c] += ball_c * bdot(mb1, V)
            for e, terms_e, ball_e in entries:
                total = 0.0
                for idx, w in terms_c:
                    for jdx, v in terms_e:
                        total += w * v * btr(S00, idx, jdx)
                    total += w * ball_e * bdot(mb0, idx)
                for jdx, v in terms_e:
                    total += ball_c * v * bdot(mb0, jdx)
                total += ball_c * ball_e * bb
                G[c, e] += total

    return 0.5 * (G + G.T), h, const


def _position_rss(moments: Moments, n_players: int, dt: float) -> float:
    """Expected ``sum ||p_t - p_{t-1} - dt v_{t-1}||^2``: no free parameters."""
    S00, S10, S11 = moments.S00, moments.S10, moments.S11

    def btr(S, a, b):
        return S[a[0], b[0]] + S[a[1], b[1]]

    total = 0.0
    for i in range(n_players):
        P, V = _pos(i), _vel(i)
        total += (btr(S11, P, P)
                  - 2.0 * btr(S10, P, P)
                  - 2.0 * dt * btr(S10, P, V)
                  + btr(S00, P, P)
                  + 2.0 * dt * btr(S00, P, V)
                  + dt ** 2 * btr(S00, V, V))
    return total


def _soft(value: float, amount: float) -> float:
    """Soft-thresholding: the proximal operator of ``amount * |.|``."""
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def kkt_violation(G: np.ndarray, h: np.ndarray, penalties: np.ndarray,
                  theta: np.ndarray) -> float:
    """How far ``theta`` is from optimal, in gradient units.

    At the minimum the gradient of the smooth part must sit inside the
    subdifferential of the penalty: equal to ``-penalty * sign`` where a
    coefficient is non-zero, and no larger than the penalty in magnitude
    where it is zero.  This returns the worst breach, which is zero to
    rounding at a true optimum -- so a caller can check the M-step rather
    than trust it.
    """
    gradient = h - G @ theta
    worst = 0.0
    for k in range(theta.size):
        if theta[k] != 0.0:
            breach = abs(gradient[k] - penalties[k] * np.sign(theta[k]))
        else:
            breach = max(0.0, abs(gradient[k]) - penalties[k])
        worst = max(worst, breach)
    return float(worst)


def _coordinate_descent(G: np.ndarray, h: np.ndarray, penalties: np.ndarray,
                        theta: np.ndarray, informative: np.ndarray,
                        sweeps: int, tol: float) -> np.ndarray:
    """Cyclic soft-thresholding, to find roughly the right active set.

    Each coordinate's update is exact -- a one-dimensional quadratic plus
    an absolute value -- but the link regressors are correlated by up to
    0.99, since ``p_i - p_j`` and ``p_i - p_k`` share ``p_i``, and on that
    coordinate descent crawls.  So this is used only to decide *which*
    coefficients are non-zero, and :func:`_active_set_solve` then gets
    their values exactly.
    """
    diagonal = np.diag(G)
    for _ in range(sweeps):
        shift = 0.0
        for k in range(theta.size):
            if not informative[k]:
                continue
            partial = h[k] - G[k] @ theta + diagonal[k] * theta[k]
            updated = _soft(partial, penalties[k]) / diagonal[k]
            shift = max(shift, abs(updated - theta[k]))
            theta[k] = updated
        if shift < tol:
            break
    return theta


def _active_set_solve(G: np.ndarray, h: np.ndarray, penalties: np.ndarray,
                      theta: np.ndarray, informative: np.ndarray,
                      rounds: int, atol: float) -> Tuple[np.ndarray, bool]:
    """Exact lasso by active sets: solve, drop sign flips, add KKT breaches.

    Given which coefficients are non-zero and with what signs, the
    minimum solves a linear system; the work is in getting that set
    right.  Each round solves on the current set, walks back to the first
    coefficient that would cross zero and drops it, and otherwise admits
    the coefficient whose optimality condition is worst breached.  For a
    problem this small -- at most 92 coefficients, G already in hand --
    that reaches machine precision in a few dozen solves, where
    coordinate descent needs tens of thousands of sweeps and still lands
    above the threshold used to call a link selected.
    """
    penalised = (penalties > 0.0) & informative
    active = informative & (~penalised | (theta != 0.0))
    scale = max(1.0, float(np.abs(h).max()))

    for _ in range(rounds):
        idx = np.flatnonzero(active)
        candidate = np.zeros_like(theta)
        signs = np.zeros_like(theta)

        if idx.size:
            gradient = h - G @ theta
            taken = np.sign(theta[idx])
            # A coefficient just admitted sits at zero, so its sign comes
            # from the direction the objective wants it to move.
            taken = np.where(taken != 0.0, taken, np.sign(gradient[idx]))
            taken = np.where(taken != 0.0, taken, 1.0)
            signs[idx] = taken
            try:
                candidate[idx] = np.linalg.solve(
                    G[np.ix_(idx, idx)], h[idx] - penalties[idx] * taken)
            except np.linalg.LinAlgError:
                return theta, False

        # Walk towards the candidate, stopping where a penalised
        # coefficient would change sign: that one leaves the set.
        step, crossing = 1.0, -1
        for k in idx:
            if not penalised[k] or theta[k] == 0.0:
                continue
            here, there = theta[k], candidate[k]
            if np.sign(there) != np.sign(here) and there != here:
                where = here / (here - there)
                if 0.0 <= where < step:
                    step, crossing = where, k
        if crossing >= 0:
            theta = theta + step * (candidate - theta)
            theta[crossing] = 0.0
            active[crossing] = False
            continue

        # A newly admitted coefficient that came back with the sign we did
        # not assume cannot stay: drop it and let KKT re-admit it.
        mismatch = [k for k in idx
                    if penalised[k] and candidate[k] != 0.0
                    and np.sign(candidate[k]) != signs[k]]
        if mismatch:
            active[mismatch[0]] = False
            theta[mismatch[0]] = 0.0
            continue

        theta = candidate
        gradient = h - G @ theta
        breach = np.abs(gradient) - penalties
        breach[active | ~informative] = -np.inf
        worst = int(np.argmax(breach))
        if breach[worst] > atol * scale:
            active[worst] = True
            continue
        return theta, True

    return theta, False


def penalised_m_step(G: np.ndarray, h: np.ndarray, penalties: np.ndarray,
                     start: np.ndarray, max_iter: int = 200,
                     tol: float = 1e-14, rounds: int = 500,
                     atol: float = 1e-12) -> np.ndarray:
    """Minimise ``0.5 theta'G theta - h'theta + sum_k penalties_k |theta_k|``.

    Coordinate descent first, to settle which coefficients are non-zero,
    then an exact active-set solve for their values.  With ``penalties``
    all zero the active set is everything and this reduces to a single
    linear solve, returning the weighted least squares answer ``G^-1 h``
    exactly -- the check the plan asks for, and one the tests make.

    Accuracy is not a detail here.  Experiment 1 calls a link selected at
    ``|A_ij| > 1e-5``, so a solver that converges to 1e-4 would report
    precision and recall driven by its own arithmetic rather than by the
    data.

    A coefficient whose diagonal is zero has an identically zero
    regressor over these passages -- no information at all -- and is
    pinned at zero rather than left to divide by it.
    """
    theta = np.asarray(start, dtype=float).copy()
    informative = np.diag(G) > 0.0
    theta[~informative] = 0.0

    theta = _coordinate_descent(G, h, penalties, theta, informative,
                                max_iter, tol)
    theta, _ = _active_set_solve(G, h, penalties, theta, informative,
                                 rounds, atol)
    return theta


# ---------------------------------------------------------------------------
# penalised EM
# ---------------------------------------------------------------------------


@dataclass
class TeammateFit:
    """Output of :func:`fit_model`."""

    params: TeammateParams
    kind: str
    penalty: float
    objective: np.ndarray        # penalised objective, one per iteration
    n_iter: int
    converged: bool
    n_trans: int

    @property
    def monotone(self) -> bool:
        """Did the recorded objective never fall?  Checked, not assumed."""
        if self.objective.size < 2:
            return True
        return bool(np.all(np.diff(self.objective) > -1e-8))


def _unpack(theta: np.ndarray, kind: str, keys, params: TeammateParams
            ) -> TeammateParams:
    """Turn a coefficient vector back into parameters."""
    n = params.n_players
    A = np.zeros((n, n))
    rho = float(theta[0])
    beta = float(theta[1])
    if kind == "mean":
        shared = float(theta[2])
        A = np.full((n, n), shared / n)
        np.fill_diagonal(A, 0.0)
    elif kind == "network":
        for position, key in enumerate(keys):
            if isinstance(key, tuple):
                _, i, j = key
                A[i, j] = theta[position]
    return replace(params, rho=rho, beta=beta, A=A)


def _pack(params: TeammateParams, kind: str, keys, index) -> np.ndarray:
    """The inverse of :func:`_unpack`, for warm starts."""
    theta = np.zeros(len(keys))
    theta[0] = params.rho
    theta[1] = params.beta
    if kind == "mean":
        n = params.n_players
        # A_ij = a / n for every pair, so any off-diagonal entry gives a.
        off = params.A[0, 1] if n > 1 else 0.0
        theta[2] = off * n
    elif kind == "network":
        for position, key in enumerate(keys):
            if isinstance(key, tuple):
                _, i, j = key
                theta[position] = params.A[i, j]
    return theta


def fit_model(passages: Sequence[Passage], kind: str, penalty: float,
              start: TeammateParams,
              forbidden: Sequence[Tuple[int, int]] = (),
              estimate_noise: bool = True,
              max_iter: int = 100, tol: float = 1e-7,
              speed_prior: float = 4.0,
              inner_iter: int = 5000) -> TeammateFit:
    """Fit one of the three models by penalised EM.

    Maximises

        (1 / n_transitions) * sum_passages log p(y | ball)
            - penalty * sum_{i != j} |A_ij| ,

    the likelihood normalised by the number of training transitions so
    that one ``penalty`` means the same thing across fits on different
    amounts of data.

    ``kind`` is ``"ball"`` (no teammate term), ``"mean"`` (one shared
    coefficient) or ``"network"`` (one per directed link).  ``forbidden``
    holds links at exactly zero for the whole fit -- how the single-link
    ablation of Section 8's follow-up is done, and different from
    penalising them, which only encourages zero.

    The own-motion and ball terms are estimated under the same rules for
    all three models and are never penalised, so the comparison between
    the models is a comparison of their teammate terms alone.
    """
    if not passages:
        raise ValueError("fit_model needs at least one passage")
    if penalty < 0.0:
        raise ValueError("penalty must be non-negative")
    n_players = passages[0].n_players
    if any(p.n_players != n_players for p in passages):
        raise ValueError("every passage must have the same players")

    keys, index = coefficient_keys(kind, n_players, forbidden)
    penalties = np.array(
        [penalty if isinstance(key, tuple) else 0.0 for key in keys])

    current = start
    history: List[float] = []
    converged = False
    n_iter = 0
    n_trans = sum(p.n_frames - 1 for p in passages)

    for _ in range(max_iter):
        # ---- E-step: one filter and smoother pass per passage ----------
        total: Optional[Moments] = None
        for passage in passages:
            piece = rts_moments(passage, current, speed_prior)
            total = piece if total is None else total + piece
        assert total is not None

        teammate_norm = float(np.abs(current.A).sum())
        objective = total.loglik / total.n_trans - penalty * teammate_norm
        history.append(objective)
        if len(history) >= 2 and abs(history[-1] - history[-2]) <= tol:
            converged = True
            break

        # ---- M-step: coefficients first, with the variances held ------
        specs = _design(kind, current, index)
        G, h, const = _normal_equations(total, specs, n_players, len(keys))
        scale = total.n_trans * current.sigma_v ** 2
        theta = penalised_m_step(G / scale, h / scale, penalties,
                                 _pack(current, kind, keys, index),
                                 max_iter=inner_iter)
        updated = _unpack(theta, kind, keys, current)

        # ---- then the variances, with the new coefficients ------------
        if estimate_noise:
            velocity_rss = const - 2.0 * theta @ h + theta @ G @ theta
            position_rss = _position_rss(total, n_players, current.dt)
            scale_n = SPACE * total.n_trans * n_players
            updated = replace(
                updated,
                sigma_v=float(np.sqrt(max(velocity_rss / scale_n,
                                          _VARIANCE_FLOOR))),
                sigma_p=float(np.sqrt(max(position_rss / scale_n,
                                          _VARIANCE_FLOOR))),
                sigma_r=float(np.sqrt(max(
                    total.obs_rss / (SPACE * total.n_obs * n_players),
                    _VARIANCE_FLOOR))),
            )

        current = updated
        n_iter += 1

    return TeammateFit(params=current, kind=kind, penalty=penalty,
                       objective=np.array(history), n_iter=n_iter,
                       converged=converged, n_trans=n_trans)


# ---------------------------------------------------------------------------
# forecasting and scoring
# ---------------------------------------------------------------------------


def forecast_1s(params: TeammateParams, filtered_mean: np.ndarray,
                ball_now: np.ndarray, steps: int = 5) -> np.ndarray:
    """Advance the filtered state ``steps`` steps and return the positions.

    The ball is held at ``ball_now`` for the whole horizon, in every
    model, so that the forecast uses only what was available when it was
    made.  Propagating the mean is enough: the models differ in their
    transition, not in how a mean is pushed through one.
    """
    M, D, _ = model_matrices(params)
    drift = D @ np.asarray(ball_now, dtype=float)
    mean = np.asarray(filtered_mean, dtype=float).copy()
    for _ in range(steps):
        mean = M @ mean + drift
    return np.array([mean[_pos(i)] for i in range(params.n_players)])


def forecast_errors(passages: Sequence[Passage], params: TeammateParams,
                    warmup: int = 10, horizon: int = 5,
                    speed_prior: float = 4.0
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                               np.ndarray]:
    """One-second forecast error, per passage, origin and player.

    For every eligible origin the state is filtered up to that frame and
    then propagated ``horizon`` steps with the ball held fixed and no
    later measurement used, and the forecast position is compared with
    the recorded one.  Returns four flat arrays -- passage index, origin
    frame, player, and error in metres -- which is the shape the role and
    phase breakdowns want.

    The filter, not the smoother, is what runs here: only the filter uses
    the information available at the moment a forecast is made.
    """
    which: List[int] = []
    where: List[int] = []
    who: List[int] = []
    far: List[float] = []

    for index, passage in enumerate(passages):
        model = as_lgssm(params, passage, speed_prior)
        filtered = kalman_filter(model, passage.observations())
        players = passage.n_players
        # filtered.means[k] is the state at frame k + 1, since frame 0 is
        # the prior rather than an observation.
        for origin in range(max(warmup, 1), passage.n_frames - horizon):
            predicted = forecast_1s(params, filtered.means[origin - 1],
                                    passage.ball[origin], horizon)
            gap = np.linalg.norm(
                predicted - passage.positions[origin + horizon], axis=1)
            which.extend([index] * players)
            where.extend([origin] * players)
            who.extend(range(players))
            far.extend(gap.tolist())

    return (np.array(which, dtype=int), np.array(where, dtype=int),
            np.array(who, dtype=int), np.array(far, dtype=float))


def selected_links(A: np.ndarray, threshold: float = 1e-5) -> np.ndarray:
    """Which coefficients count as non-zero.

    The threshold is a scoring decision and must be fixed before any
    recovery run, not chosen once the fitted matrices are in front of you.
    """
    picked = np.abs(A) > threshold
    np.fill_diagonal(picked, False)
    return picked
