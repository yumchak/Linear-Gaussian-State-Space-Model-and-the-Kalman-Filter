"""Tests for the structured teammate model of Section 8.

The three the plan asks for -- arrow direction and sign, translation
invariance, and the optimiser against weighted least squares -- plus the
one that underwrites the rest: the M-step's quadratic, assembled from
2x2 block traces of the moment sums, against a brute-force expectation
computed from the smoother output directly.  If that one passes, the
algebra behind every coefficient in Chapter 8 is right.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgssm.kalman import kalman_filter, rts_smoother
from lgssm.teammates import (
    FORMATION,
    ROLES,
    Passage,
    TeammateParams,
    as_lgssm,
    coefficient_keys,
    fit_model,
    forecast_1s,
    model_matrices,
    penalised_m_step,
    planted_links,
    process_cov,
    rts_moments,
    kkt_violation,
    selected_links,
    simulate_passage,
    spectral_radius,
)
from lgssm.teammates import _design, _normal_equations, _pos, _vel

DT = 0.2
SMALL = 4           # players, for the cheap tests


def params(n_players=SMALL, A=None, rho=0.9, beta=0.08,
           sigma_p=0.02, sigma_v=0.3, sigma_r=0.25):
    if A is None:
        A = np.zeros((n_players, n_players))
    return TeammateParams(rho=rho, beta=beta, A=A, sigma_p=sigma_p,
                          sigma_v=sigma_v, sigma_r=sigma_r, dt=DT)


# ---------------------------------------------------------------------------
# the model matrices
# ---------------------------------------------------------------------------


def test_zero_diagonal_is_required():
    A = np.zeros((3, 3))
    A[1, 1] = 0.5
    with pytest.raises(ValueError, match="zero diagonal"):
        params(3, A)


def test_one_link_lands_in_one_place_with_the_right_sign():
    """A_ij maps j's POSITION into i's VELOCITY, with a minus sign."""
    A = np.zeros((SMALL, SMALL))
    A[2, 0] = -0.07                      # target 2, source 0
    M, _, _ = model_matrices(params(SMALL, A))

    # j's position into i's velocity: -dt A_ij, so +dt * 0.07 here.
    assert np.allclose(M[np.ix_(_vel(2), _pos(0))], DT * 0.07 * np.eye(2))
    # and the reverse direction is untouched.
    assert np.allclose(M[np.ix_(_vel(0), _pos(2))], 0.0)
    # the other half of (p_i - p_j) lands on i's own position, against beta
    own = M[np.ix_(_vel(2), _pos(2))]
    assert np.allclose(own, DT * (-0.07 - 0.08) * np.eye(2))


def test_negative_coefficient_accelerates_towards_the_teammate():
    """The sign convention, as dynamics rather than as matrix entries."""
    A = np.zeros((2, 2))
    A[0, 1] = -0.5                       # player 0 pulled towards player 1
    model = params(2, A, beta=0.0)       # no ball, so only the link acts
    M, _, _ = model_matrices(model)

    state = np.zeros(8)
    state[_pos(0)] = [0.0, 0.0]
    state[_pos(1)] = [10.0, 0.0]         # player 1 is to the +x side
    nxt = M @ state

    # Player 0 should gain velocity towards +x, i.e. towards player 1.
    assert nxt[_vel(0)][0] > 0.0
    assert np.isclose(nxt[_vel(0)][1], 0.0)
    # Player 1 has no link, so it stays put.
    assert np.allclose(nxt[_vel(1)], 0.0)


def test_positive_coefficient_pushes_away():
    A = np.zeros((2, 2))
    A[0, 1] = +0.5
    M, _, _ = model_matrices(params(2, A, beta=0.0))
    state = np.zeros(8)
    state[_pos(1)] = [10.0, 0.0]
    assert (M @ state)[_vel(0)][0] < 0.0


def test_ball_term_pulls_towards_the_ball():
    model = params(2, beta=0.1)
    M, D, _ = model_matrices(model)
    state = np.zeros(8)
    state[_pos(0)] = [5.0, 0.0]
    ball = np.array([25.0, 0.0])         # ball is further along +x
    nxt = M @ state + D @ ball
    assert nxt[_vel(0)][0] > 0.0


def test_mean_field_is_the_equal_strength_network():
    """A_ij = a/N for every pair must give exactly a (p_i - mean p)."""
    n, a = 5, -0.3
    A = np.full((n, n), a / n)
    np.fill_diagonal(A, 0.0)
    M, _, _ = model_matrices(params(n, A, beta=0.0))

    rng = np.random.default_rng(0)
    state = np.zeros(4 * n)
    positions = rng.normal(scale=20.0, size=(n, 2))
    for i in range(n):
        state[_pos(i)] = positions[i]

    centre = positions.mean(axis=0)
    for i in range(n):
        expected = DT * a * (positions[i] - centre)
        assert np.allclose((M @ state)[_vel(i)], expected, atol=1e-12)


def test_observation_matrix_selects_positions():
    _, _, H = model_matrices(params(3))
    rng = np.random.default_rng(1)
    state = rng.normal(size=12)
    seen = H @ state
    for i in range(3):
        assert np.allclose(seen[2 * i:2 * i + 2], state[_pos(i)])


def test_stability_condition_matches_the_spectral_radius():
    """beta > 0 and rho + dt^2 beta < 1, as the plan derives."""
    for rho, beta in ((0.9, 0.08), (0.95, 1.0), (1.0, 0.5), (0.9984, 1.0)):
        model = params(SMALL, rho=rho, beta=beta)
        predicted = beta > 0.0 and rho + DT ** 2 * beta < 1.0
        assert model.stable() == predicted, (rho, beta)


def test_no_ball_leaves_a_unit_root():
    """beta = 0 is an unanchored integrator, stable for no rho at all."""
    for rho in (0.5, 0.9, 0.99):
        assert np.isclose(spectral_radius(params(SMALL, rho=rho, beta=0.0)),
                          1.0)


# ---------------------------------------------------------------------------
# the M-step quadratic, against brute force
# ---------------------------------------------------------------------------


def _brute_force_velocity_rss(passage, model, kind, theta, keys, index):
    """E sum_i sum_t ||v_i,t - Z theta||^2, from the smoother directly.

    Deliberately written the slow, obvious way: build the residual of each
    velocity row as a linear functional of (x_t, x_{t-1}) plus a known
    ball offset, and take its expectation with the per-step second
    moments.  No block traces, no accumulation tricks.
    """
    lg = as_lgssm(model, passage)
    filtered = kalman_filter(lg, passage.observations())
    smoothed = rts_smoother(lg, filtered)
    ball = passage.drift_ball()

    means = np.vstack([smoothed.initial_mean[None, :], smoothed.means])
    covs = np.concatenate([smoothed.initial_cov[None, :, :], smoothed.covs])
    steps = smoothed.means.shape[0]
    d = lg.dim_x
    n = passage.n_players
    specs = _design(kind, model, index)

    total = 0.0
    for i in range(n):
        L = np.zeros((2, d))
        L[0, _vel(i)[0]] = 1.0
        L[1, _vel(i)[1]] = 1.0

        Z = np.zeros((2, d))
        ball_weight = 0.0
        for c, terms, gamma in specs[i]:
            for idx, w in terms:
                Z[0, idx[0]] += theta[c] * w
                Z[1, idx[1]] += theta[c] * w
            ball_weight += theta[c] * gamma

        for t in range(1, steps + 1):
            k = t - 1
            S11 = covs[t] + np.outer(means[t], means[t])
            S10 = smoothed.cross_covs[k].T + np.outer(means[t], means[t - 1])
            S00 = covs[t - 1] + np.outer(means[t - 1], means[t - 1])
            offset = ball_weight * ball[k]

            total += (np.trace(L @ S11 @ L.T)
                      - 2.0 * np.trace(L @ S10 @ Z.T)
                      + np.trace(Z @ S00 @ Z.T)
                      - 2.0 * offset @ (L @ means[t])
                      + 2.0 * offset @ (Z @ means[t - 1])
                      + offset @ offset)
    return total


@pytest.mark.parametrize("kind", ["ball", "mean", "network"])
def test_normal_equations_match_brute_force(kind):
    """The whole M-step algebra, checked against the obvious computation."""
    rng = np.random.default_rng(7)
    A = np.zeros((SMALL, SMALL))
    A[1, 0], A[2, 3] = -0.06, 0.04
    model = params(SMALL, A)
    passage = simulate_passage(model, 30, rng)

    keys, index = coefficient_keys(kind, SMALL)
    moments = rts_moments(passage, model)
    specs = _design(kind, model, index)
    G, h, const = _normal_equations(moments, specs, SMALL, len(keys))

    for trial in range(3):
        theta = rng.normal(scale=0.3, size=len(keys))
        quick = const - 2.0 * theta @ h + theta @ G @ theta
        slow = _brute_force_velocity_rss(passage, model, kind, theta,
                                         keys, index)
        assert np.isclose(quick, slow, rtol=1e-9), (kind, trial, quick, slow)


def test_the_quadratic_is_a_genuine_minimum():
    """G must be positive definite, or the M-step has a direction to run."""
    rng = np.random.default_rng(11)
    model = params(SMALL)
    passage = simulate_passage(model, 60, rng)
    keys, index = coefficient_keys("network", SMALL)
    moments = rts_moments(passage, model)
    G, _, _ = _normal_equations(moments, _design("network", model, index),
                               SMALL, len(keys))
    assert np.linalg.eigvalsh(G).min() > 0.0


# ---------------------------------------------------------------------------
# the optimiser
# ---------------------------------------------------------------------------


def test_zero_penalty_is_weighted_least_squares():
    """The plan's check: at lambda = 0 the solver must reach G^-1 h."""
    rng = np.random.default_rng(3)
    model = params(SMALL)
    passage = simulate_passage(model, 50, rng)
    keys, index = coefficient_keys("network", SMALL)
    moments = rts_moments(passage, model)
    G, h, _ = _normal_equations(moments, _design("network", model, index),
                               SMALL, len(keys))

    exact = np.linalg.solve(G, h)
    found = penalised_m_step(G, h, np.zeros(len(keys)), np.zeros(len(keys)))
    assert np.allclose(found, exact, atol=1e-8)


def test_a_big_penalty_zeroes_every_link_but_not_rho_and_beta():
    rng = np.random.default_rng(4)
    model = params(SMALL)
    passage = simulate_passage(model, 50, rng)
    keys, index = coefficient_keys("network", SMALL)
    moments = rts_moments(passage, model)
    G, h, _ = _normal_equations(moments, _design("network", model, index),
                               SMALL, len(keys))

    penalties = np.array([0.0 if isinstance(k, str) else 1e9 for k in keys])
    theta = penalised_m_step(G, h, penalties, np.zeros(len(keys)))
    assert np.allclose(theta[2:], 0.0)
    assert not np.allclose(theta[:2], 0.0)


def test_soft_thresholding_shrinks_towards_zero():
    """A moderate penalty must move every link towards zero, never past it."""
    rng = np.random.default_rng(5)
    A = np.zeros((SMALL, SMALL))
    A[1, 0] = -0.1
    model = params(SMALL, A)
    passage = simulate_passage(model, 80, rng)
    keys, index = coefficient_keys("network", SMALL)
    moments = rts_moments(passage, model)
    G, h, _ = _normal_equations(moments, _design("network", model, index),
                               SMALL, len(keys))

    free = penalised_m_step(G, h, np.zeros(len(keys)), np.zeros(len(keys)))
    links = np.array([not isinstance(k, str) for k in keys])
    previous = np.abs(free[links]).sum()
    for penalty in (1e-4, 1e-3, 1e-2):
        penalties = np.where(links, penalty, 0.0)
        theta = penalised_m_step(G, h, penalties, np.zeros(len(keys)))
        total = np.abs(theta[links]).sum()
        assert total <= previous + 1e-12
        previous = total


# ---------------------------------------------------------------------------
# translation invariance
# ---------------------------------------------------------------------------


def test_fit_is_invariant_to_shifting_the_pitch():
    """Every regressor is a relative position, so a shift must change nothing.

    This catches a whole family of mistakes at once: an absolute position
    leaking into a regressor, the ball offset applied with the wrong sign,
    or the prior interacting with the coordinate origin.
    """
    rng = np.random.default_rng(13)
    A = np.zeros((SMALL, SMALL))
    A[1, 0] = -0.08
    truth = params(SMALL, A)
    passage = simulate_passage(truth, 60, rng)

    shift = np.array([17.0, -9.0])
    moved = Passage(positions=passage.positions + shift,
                    ball=passage.ball + shift)

    start = params(SMALL)
    here = fit_model([passage], "network", 0.0, start, max_iter=8)
    there = fit_model([moved], "network", 0.0, start, max_iter=8)

    assert np.allclose(here.params.A, there.params.A, atol=1e-7)
    assert np.isclose(here.params.rho, there.params.rho, atol=1e-7)
    assert np.isclose(here.params.beta, there.params.beta, atol=1e-7)


# ---------------------------------------------------------------------------
# EM behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ball", "mean", "network"])
def test_objective_is_monotone(kind):
    rng = np.random.default_rng(17)
    A = np.zeros((SMALL, SMALL))
    A[1, 0], A[3, 2] = -0.07, -0.05
    passages = [simulate_passage(params(SMALL, A), 40, rng) for _ in range(3)]
    fit = fit_model(passages, kind, 1e-4, params(SMALL), max_iter=15)
    assert fit.monotone, np.diff(fit.objective)
    assert fit.objective.size >= 2


def test_forbidden_links_stay_exactly_zero():
    rng = np.random.default_rng(19)
    A = np.zeros((SMALL, SMALL))
    A[1, 0] = -0.1
    passages = [simulate_passage(params(SMALL, A), 40, rng) for _ in range(2)]
    fit = fit_model(passages, "network", 0.0, params(SMALL),
                    forbidden=[(1, 0)], max_iter=6)
    assert fit.params.A[1, 0] == 0.0


def test_mean_field_fit_keeps_every_link_equal():
    rng = np.random.default_rng(23)
    passages = [simulate_passage(params(SMALL), 40, rng) for _ in range(2)]
    fit = fit_model(passages, "mean", 0.0, params(SMALL), max_iter=6)
    off = fit.params.A[~np.eye(SMALL, dtype=bool)]
    assert np.allclose(off, off[0])


def test_ball_model_learns_no_links():
    rng = np.random.default_rng(29)
    passages = [simulate_passage(params(SMALL), 40, rng) for _ in range(2)]
    fit = fit_model(passages, "ball", 0.0, params(SMALL), max_iter=6)
    assert np.allclose(fit.params.A, 0.0)


# ---------------------------------------------------------------------------
# recovery: the plan's milestone, on the real ten-player model
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_recovers_the_headline_arrow_and_not_its_reverse():
    """Plant left-back -> left winger, with the reverse genuinely absent."""
    rng = np.random.default_rng(31)
    A = planted_links(10)
    truth = params(10, A, sigma_r=0.25)
    assert truth.stable()

    passages = [simulate_passage(truth, 100, rng, label=f"sim{k}")
                for k in range(10)]
    fit = fit_model(passages, "network", 2e-5,
                    params(10, rho=0.85, beta=0.05), max_iter=40)

    winger, back = ROLES.index("LW"), ROLES.index("LB")
    found = fit.params.A

    assert found[winger, back] < -0.01, found[winger, back]
    assert abs(found[back, winger]) < abs(found[winger, back]) / 2.0
    assert fit.monotone


# ---------------------------------------------------------------------------
# forecasting
# ---------------------------------------------------------------------------


def test_forecast_advances_by_the_horizon():
    model = params(SMALL, beta=0.0)
    state = np.zeros(4 * SMALL)
    state[_vel(0)] = [5.0, 0.0]          # 5 m/s along +x
    predicted = forecast_1s(model, state, np.zeros(2), steps=5)

    # Five steps of 0.2 s with rho = 0.9: a geometric sum, not 5 m.
    travelled = DT * 5.0 * sum(0.9 ** k for k in range(5))
    assert np.isclose(predicted[0][0], travelled)


def test_forecast_ignores_everything_after_the_origin():
    """The horizon uses one ball position and no later measurement."""
    model = params(SMALL)
    rng = np.random.default_rng(37)
    state = rng.normal(size=4 * SMALL)
    ball = np.array([3.0, 4.0])
    first = forecast_1s(model, state, ball)
    second = forecast_1s(model, state, ball)
    assert np.allclose(first, second)


def test_selected_links_ignores_the_diagonal():
    A = np.eye(4) * 5.0
    A[1, 2] = 1.0
    picked = selected_links(A)
    assert picked.sum() == 1
    assert picked[1, 2]


def test_passage_shapes_are_checked():
    with pytest.raises(ValueError, match="positions must be"):
        Passage(positions=np.zeros((5, 3)), ball=np.zeros((5, 2)))
    with pytest.raises(ValueError, match="ball must be"):
        Passage(positions=np.zeros((5, 3, 2)), ball=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="at least two frames"):
        Passage(positions=np.zeros((1, 3, 2)), ball=np.zeros((1, 2)))


def test_m_step_satisfies_the_optimality_conditions():
    """Whatever the penalty, the M-step must land on a true optimum."""
    rng = np.random.default_rng(41)
    A = np.zeros((SMALL, SMALL))
    A[1, 0], A[2, 3] = -0.09, 0.05
    model = params(SMALL, A)
    passage = simulate_passage(model, 60, rng)
    keys, index = coefficient_keys("network", SMALL)
    moments = rts_moments(passage, model)
    G, h, _ = _normal_equations(moments, _design("network", model, index),
                               SMALL, len(keys))
    links = np.array([not isinstance(k, str) for k in keys])
    scale = max(1.0, float(np.abs(h).max()))

    for penalty in (0.0, 1e-3, 1e-1, 1e1, 1e3):
        penalties = np.where(links, penalty, 0.0)
        theta = penalised_m_step(G, h, penalties, np.zeros(len(keys)))
        assert kkt_violation(G, h, penalties, theta) < 1e-7 * scale, penalty
