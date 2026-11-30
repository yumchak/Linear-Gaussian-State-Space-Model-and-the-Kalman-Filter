"""Tests for interacting particle systems.

The decoupling is an exact change of coordinates, so the standard to hold
it to is machine precision against the stacked filter -- not "close
enough".  Everything in the first half of this file is that comparison,
made against code the decoupled route shares nothing with.

The estimation half is checked the same way wherever it can be: the
structured sufficient statistics against a brute-force sum over agents,
and the penalised M-step against the closed form it must reduce to when
the penalty is switched off.
"""

import numpy as np
import pytest

from lgssm import (
    LGSSM,
    MeanFieldIPS,
    decoupled_filter,
    decoupled_smoother,
    fit_em,
    fit_mean_field,
    fit_network,
    kalman_filter,
    mean_basis,
    network_model,
    rts_smoother,
    transition_mask,
    simulate,
    switch_basis,
)
from lgssm.ips import _mean_field_statistics

A_TRUE = np.array([[0.85, 0.20], [-0.15, 0.80]])
B_TRUE = np.array([[0.10, 0.05], [0.05, 0.10]])
Q_TRUE = np.array([[0.30, 0.05], [0.05, 0.20]])
R_TRUE = 0.4 * np.eye(2)


def ips(n_agents=5, A=None, B=None, Q=None, R=None):
    return MeanFieldIPS(
        A=A_TRUE if A is None else A,
        B=B_TRUE if B is None else B,
        Q=Q_TRUE if Q is None else Q,
        H=np.eye(2),
        R=R_TRUE if R is None else R,
        m0=np.array([0.5, -0.3]),
        P0=np.array([[1.0, 0.2], [0.2, 0.8]]),
        n_agents=n_agents,
    )


# ---------------------------------------------------------------------------
# the change of coordinates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_agents", [1, 2, 3, 5, 8])
def test_basis_is_an_orthogonal_reflection_onto_the_mean(n_agents):
    basis = mean_basis(n_agents)
    assert basis @ basis.T == pytest.approx(np.eye(n_agents), abs=1e-12)
    assert basis == pytest.approx(basis.T, abs=1e-12)
    assert basis[:, 0] == pytest.approx(
        np.full(n_agents, 1.0 / np.sqrt(n_agents)), abs=1e-12
    )


@pytest.mark.parametrize("n_agents", [2, 3, 5])
def test_switch_basis_is_the_kronecker_product_without_forming_it(n_agents):
    d = 3
    rng = np.random.default_rng(0)
    values = rng.standard_normal((7, n_agents * d))
    expected = values @ np.kron(mean_basis(n_agents), np.eye(d)).T
    assert switch_basis(values, n_agents) == pytest.approx(expected, abs=1e-12)


def test_switch_basis_is_its_own_inverse():
    rng = np.random.default_rng(1)
    values = rng.standard_normal((4, 12))
    assert switch_basis(switch_basis(values, 4), 4) == pytest.approx(values, abs=1e-12)


def test_switch_basis_rejects_a_ragged_last_axis():
    with pytest.raises(ValueError, match="does not split"):
        switch_basis(np.zeros((2, 7)), 3)


# ---------------------------------------------------------------------------
# exactness of the decoupled filter and smoother
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_agents", [1, 2, 5, 8])
def test_decoupled_filter_equals_the_stacked_filter(n_agents):
    """The claim the whole extension rests on, held to machine precision."""
    model = ips(n_agents)
    _, obs = model.simulate(30, np.random.default_rng(2))

    direct = kalman_filter(model.stacked(), obs.reshape(30, -1))
    decoupled = decoupled_filter(model, obs)
    means, covs = decoupled.to_stacked()

    assert means == pytest.approx(direct.means, abs=1e-10)
    assert covs == pytest.approx(direct.covs, abs=1e-10)
    assert decoupled.loglik == pytest.approx(direct.loglik, abs=1e-9)


@pytest.mark.parametrize("n_agents", [2, 5])
def test_decoupled_smoother_equals_the_stacked_smoother(n_agents):
    model = ips(n_agents)
    _, obs = model.simulate(30, np.random.default_rng(3))

    stacked = model.stacked()
    direct = rts_smoother(stacked, kalman_filter(stacked, obs.reshape(30, -1)))
    decoupled = decoupled_smoother(model, decoupled_filter(model, obs))
    means, covs = decoupled.to_stacked()

    assert means == pytest.approx(direct.means, abs=1e-10)
    assert covs == pytest.approx(direct.covs, abs=1e-10)


def test_agent_accessors_agree_with_the_dense_answer():
    """The point of the accessors is to avoid the Nd x Nd covariance, so
    check they give what taking a block out of it would have given."""
    model = ips(5)
    _, obs = model.simulate(25, np.random.default_rng(4))
    direct = kalman_filter(model.stacked(), obs.reshape(25, -1))
    decoupled = decoupled_filter(model, obs)

    assert decoupled.agent_means().reshape(25, -1) == pytest.approx(
        direct.means, abs=1e-10
    )
    for agent in range(5):
        block = direct.covs[:, agent * 2:(agent + 1) * 2, agent * 2:(agent + 1) * 2]
        assert decoupled.agent_covs(agent) == pytest.approx(block, abs=1e-10)


def test_mean_field_accessor_is_the_average_of_the_agents():
    model = ips(6)
    _, obs = model.simulate(20, np.random.default_rng(5))
    decoupled = decoupled_filter(model, obs)
    means, _ = decoupled.mean_field()
    assert means == pytest.approx(decoupled.agent_means().mean(axis=1), abs=1e-10)


def test_agent_covs_rejects_an_agent_out_of_range():
    model = ips(3)
    _, obs = model.simulate(5, np.random.default_rng(6))
    with pytest.raises(ValueError, match="agent must be"):
        decoupled_filter(model, obs).agent_covs(3)


def test_missing_measurements_are_refused_rather_than_mishandled():
    """A gap in one agent breaks the symmetry the decoupling needs, so the
    honest answer is to say so rather than return something plausible."""
    model = ips(4)
    _, obs = model.simulate(10, np.random.default_rng(7))
    obs[3, 1, 0] = np.nan
    with pytest.raises(NotImplementedError, match="every agent measured"):
        decoupled_filter(model, obs)


def test_wrongly_shaped_measurements_are_rejected():
    model = ips(4)
    with pytest.raises(ValueError, match="expected"):
        decoupled_filter(model, np.zeros((10, 3, 2)))


def test_model_validates_its_parameter_shapes():
    with pytest.raises(ValueError, match="B has shape"):
        MeanFieldIPS(A=np.eye(2), B=np.eye(3), Q=np.eye(2), H=np.eye(2),
                     R=np.eye(2), m0=np.zeros(2), P0=np.eye(2), n_agents=2)


# ---------------------------------------------------------------------------
# estimating A and B
# ---------------------------------------------------------------------------


def test_structured_statistics_match_a_brute_force_sum_over_agents():
    """The M-step statistics are assembled from the modes, on the strength
    of an orthogonality argument.  This is that argument, checked."""
    n_agents, d, steps = 4, 2, 30
    model = ips(n_agents)
    _, obs = model.simulate(steps, np.random.default_rng(8))
    flat = obs.reshape(steps, -1)

    smoothed = decoupled_smoother(model, decoupled_filter(model, obs))
    second, rhs, gram, _, _ = _mean_field_statistics(model, flat, smoothed)

    stacked = model.stacked()
    dense = rts_smoother(stacked, kalman_filter(stacked, flat))
    means = np.vstack([dense.initial_mean[None, :], dense.means])
    covs = np.concatenate([dense.initial_cov[None, :, :], dense.covs])
    average = np.kron(np.ones((1, n_agents)) / n_agents, np.eye(d))

    want_second = np.zeros((d, d))
    want_cross = np.zeros((d, d))
    want_prev = np.zeros((d, d))
    want_cross_bar = np.zeros((d, d))
    want_prev_bar = np.zeros((d, d))
    want_bar_bar = np.zeros((d, d))
    for t in range(1, steps + 1):
        now = covs[t] + np.outer(means[t], means[t])
        before = covs[t - 1] + np.outer(means[t - 1], means[t - 1])
        joint = dense.cross_covs[t - 1].T + np.outer(means[t], means[t - 1])
        for agent in range(n_agents):
            rows = slice(agent * d, (agent + 1) * d)
            want_second += now[rows, rows]
            want_cross += joint[rows, rows]
            want_prev += before[rows, rows]
            want_cross_bar += joint[rows, :] @ average.T
            want_prev_bar += before[rows, :] @ average.T
            want_bar_bar += average @ before @ average.T

    assert second == pytest.approx(want_second, abs=1e-9)
    assert rhs == pytest.approx(np.hstack([want_cross, want_cross_bar]), abs=1e-9)
    assert gram == pytest.approx(
        np.block([[want_prev, want_prev_bar], [want_prev_bar.T, want_bar_bar]]),
        abs=1e-9,
    )


def test_mean_field_loglik_never_decreases():
    model = ips(4)
    _, obs = model.simulate(200, np.random.default_rng(9))
    start = ips(4, A=0.5 * np.eye(2), B=np.zeros((2, 2)),
                Q=np.eye(2), R=np.eye(2))
    fit = fit_mean_field(start, obs, max_iter=30)
    assert np.all(np.diff(fit.loglik) >= -1e-8)


def test_mean_field_recovers_the_coupling():
    """The claim that matters: the d x d pair (A, B), from a wrong start.

    With the noise known this converges in a dozen or so iterations,
    because the M-step is one well-conditioned regression in 2d unknowns
    however many agents there are.
    """
    model = ips(5)
    _, obs = model.simulate(800, np.random.default_rng(10))
    start = ips(5, A=0.5 * np.eye(2), B=np.zeros((2, 2)))
    fit = fit_mean_field(start, obs, estimate=("A", "B"), max_iter=40, tol=1e-8)

    assert fit.converged
    assert fit.model.A == pytest.approx(A_TRUE, abs=0.05)
    assert fit.model.B == pytest.approx(B_TRUE, abs=0.05)


def test_mean_field_recovers_the_noise_as_well():
    """All four at once, which is slower to converge and worth its own run."""
    model = ips(5)
    _, obs = model.simulate(600, np.random.default_rng(10))
    start = ips(5, A=0.5 * np.eye(2), B=np.zeros((2, 2)),
                Q=np.eye(2), R=np.eye(2))
    fit = fit_mean_field(start, obs, estimate=("A", "B", "Q", "R"),
                         max_iter=60, tol=1e-8)

    assert fit.model.A == pytest.approx(A_TRUE, abs=0.06)
    assert fit.model.B == pytest.approx(B_TRUE, abs=0.06)
    assert fit.model.Q == pytest.approx(Q_TRUE, abs=0.06)
    assert fit.model.R == pytest.approx(R_TRUE, abs=0.06)


def test_holding_b_fixed_leaves_it_alone():
    model = ips(3)
    _, obs = model.simulate(120, np.random.default_rng(11))
    start = ips(3, A=0.5 * np.eye(2), B=np.full((2, 2), 0.3))
    fit = fit_mean_field(start, obs, estimate=("A",), max_iter=10)
    assert fit.model.B == pytest.approx(start.B, abs=0)
    assert fit.model.Q == pytest.approx(start.Q, abs=0)


def test_unknown_parameter_name_is_rejected():
    model = ips(2)
    _, obs = model.simulate(5, np.random.default_rng(12))
    with pytest.raises(ValueError, match="cannot estimate"):
        fit_mean_field(model, obs, estimate=("H",))


# ---------------------------------------------------------------------------
# learning a general interaction network
# ---------------------------------------------------------------------------


def sparse_network(n_agents=3, d=2):
    own = np.array([[0.7, 0.1], [0.0, 0.6]])
    blocks = np.zeros((n_agents, n_agents, d, d))
    for agent in range(n_agents):
        blocks[agent, agent] = own
    blocks[0, 1] = np.array([[0.30, 0.0], [0.0, 0.25]])   # one edge, and only one
    return blocks


def network_pair(n_agents=3, d=2, n_steps=300, seed=13):
    blocks = sparse_network(n_agents, d)
    truth = network_model(blocks, 0.2 * np.eye(d), np.eye(d), 0.3 * np.eye(d),
                          np.zeros(d), np.eye(d))
    _, y = simulate(truth, n_steps, np.random.default_rng(seed))
    start = LGSSM(F=0.3 * np.eye(n_agents * d), Q=truth.Q, H=truth.H,
                  R=truth.R, m0=truth.m0, P0=truth.P0)
    return blocks, truth, start, y


def test_network_model_places_the_blocks_where_it_says():
    blocks = sparse_network()
    model = network_model(blocks, np.eye(2), np.eye(2), np.eye(2),
                          np.zeros(2), np.eye(2))
    assert model.F[0:2, 2:4] == pytest.approx(blocks[0, 1])
    assert model.F[2:4, 0:2] == pytest.approx(np.zeros((2, 2)))


def test_zero_penalty_reproduces_the_closed_form_m_step():
    """With nothing to shrink, proximal gradient must find S10 S00^-1 --
    the update em.py already has in closed form."""
    _, _, start, y = network_pair()
    penalised = fit_network(start, y, n_agents=3, penalty=0.0, estimate_Q=False,
                            max_iter=1, inner_iter=20000, inner_tol=1e-14)
    closed = fit_em(start, y, estimate=("F",), max_iter=1)
    assert penalised.model.F == pytest.approx(closed.model.F, abs=1e-9)


def test_a_large_penalty_switches_every_edge_off_exactly():
    """Soft thresholding gives exact zeros, not small numbers."""
    _, _, start, y = network_pair()
    fit = fit_network(start, y, n_agents=3, penalty=500.0, estimate_Q=False,
                      max_iter=20)
    off_diagonal = fit.blocks.copy()
    off_diagonal[np.arange(3), np.arange(3)] = 0.0
    assert np.abs(off_diagonal).max() == 0.0


@pytest.mark.parametrize("penalty_kind", ["group", "entry"])
def test_penalised_objective_never_decreases(penalty_kind):
    _, _, start, y = network_pair()
    for penalty in (0.0, 5.0):
        fit = fit_network(start, y, n_agents=3, penalty=penalty,
                          penalty_kind=penalty_kind, max_iter=25)
        assert np.all(np.diff(fit.objective) >= -1e-7)


def partly_zero_blocks(blocks, n_agents, d):
    """Off-diagonal blocks with some entries zeroed and some not."""
    count = 0
    for i in range(n_agents):
        for j in range(n_agents):
            if i == j:
                continue
            zeros = int((np.abs(blocks[i, j]) == 0).sum())
            if 0 < zeros < d * d:
                count += 1
    return count


def test_the_group_penalty_keeps_or_drops_a_whole_edge():
    """An edge is one question, not d^2 of them.

    The group penalty shrinks each block by its Frobenius norm, so a
    block leaves entire or not at all.  The entrywise penalty does not,
    and on the same data it leaves blocks with some entries zeroed and
    others surviving -- sparser, but no longer a statement about who
    influences whom.
    """
    _, _, start, y = network_pair()
    kwargs = dict(n_agents=3, penalty=12.0, estimate_Q=False, max_iter=50)

    grouped = fit_network(start, y, penalty_kind="group", **kwargs)
    entrywise = fit_network(start, y, penalty_kind="entry", **kwargs)

    assert partly_zero_blocks(grouped.blocks, 3, 2) == 0
    assert partly_zero_blocks(entrywise.blocks, 3, 2) > 0


def test_penalty_kind_is_validated():
    _, _, start, y = network_pair(n_steps=20)
    with pytest.raises(ValueError, match="penalty_kind must be"):
        fit_network(start, y, n_agents=3, penalty_kind="lasso")


def test_a_known_drift_is_respected_by_the_m_step():
    """A displacement that was given is not the dynamics' job to explain.

    With no penalty the M-step must reproduce ``fit_em``, which handles
    the drift correctly and is tested separately.  Before this was
    fixed the transition absorbed the drift and came out wrong by about
    0.1 in the worst entry.
    """
    blocks, truth, _, _ = network_pair(n_steps=400)
    drift = np.array([0.4, -0.25] * 3)
    drifted = LGSSM(F=truth.F, Q=truth.Q, H=truth.H, R=truth.R,
                    m0=truth.m0, P0=truth.P0, u=drift)
    _, y = simulate(drifted, 400, np.random.default_rng(5))

    start = LGSSM(F=0.3 * np.eye(6), Q=truth.Q, H=truth.H, R=truth.R,
                  m0=truth.m0, P0=truth.P0, u=drift)
    penalised = fit_network(start, y, n_agents=3, penalty=0.0, max_iter=1,
                            inner_iter=20000, inner_tol=1e-14)
    closed = fit_em(start, y, estimate=("F", "Q"), max_iter=1)

    assert penalised.model.F == pytest.approx(closed.model.F, abs=1e-9)
    assert penalised.model.Q == pytest.approx(closed.model.Q, abs=1e-9)


def test_the_penalty_finds_the_edge_that_is_there():
    """The one real edge should survive a penalty that kills most others."""
    blocks, _, start, y = network_pair(n_steps=500, seed=14)
    fit = fit_network(start, y, n_agents=3, penalty=10.0, estimate_Q=False,
                      max_iter=60)

    off_diagonal = fit.blocks.copy()
    off_diagonal[np.arange(3), np.arange(3)] = 0.0
    strength = np.abs(off_diagonal).sum(axis=(2, 3))
    assert strength[0, 1] == max(strength.ravel())
    assert strength[0, 1] > 0.0


def test_a_negative_penalty_is_rejected():
    _, _, start, y = network_pair(n_steps=20)
    with pytest.raises(ValueError, match="non-negative"):
        fit_network(start, y, n_agents=3, penalty=-1.0)


# ---------------------------------------------------------------------------
# restricting the transition rather than merely penalising it
# ---------------------------------------------------------------------------


def test_an_all_true_mask_changes_nothing():
    _, _, start, y = network_pair()
    kwargs = dict(n_agents=3, penalty=3.0, estimate_Q=False, max_iter=20)
    free = fit_network(start, y, **kwargs)
    masked = fit_network(start, y, mask=np.ones((6, 6), bool), **kwargs)
    assert masked.model.F == pytest.approx(free.model.F, abs=0)


def test_a_forbidden_edge_is_never_estimated():
    """An a priori network: only the blocks the mask allows may move."""
    _, _, start, y = network_pair()
    edges = np.zeros((3, 3), bool)
    edges[0, 1] = True
    mask = transition_mask(3, 2, edges=edges)

    fit = fit_network(start, y, n_agents=3, penalty=0.0, estimate_Q=False,
                      max_iter=30, mask=mask)

    assert np.abs(fit.blocks[0, 1]).max() > 0.0          # the allowed edge lives
    for i in range(3):
        for j in range(3):
            if i != j and not edges[i, j]:
                assert np.abs(fit.blocks[i, j]).max() == 0.0


def test_a_fixed_entry_keeps_its_value_even_when_non_zero():
    """Held fixed means held at the starting value, not held at zero."""
    _, truth, _, y = network_pair()
    start_blocks = np.zeros((3, 3, 2, 2))
    for agent in range(3):
        start_blocks[agent, agent] = np.array([[0.7, 0.1], [0.0, 0.6]])
    start_blocks[2, 0] = np.array([[0.4, -0.2], [0.1, 0.3]])     # fixed, non-zero
    start = LGSSM(F=network_model(start_blocks, 0.2 * np.eye(2), np.eye(2),
                                  0.3 * np.eye(2), np.zeros(2), np.eye(2)).F,
                  Q=truth.Q, H=truth.H, R=truth.R, m0=truth.m0, P0=truth.P0)

    edges = np.ones((3, 3), bool)
    edges[2, 0] = False                                   # freeze that one
    mask = transition_mask(3, 2, edges=edges)
    fit = fit_network(start, y, n_agents=3, penalty=1.0, estimate_Q=False,
                      max_iter=20, mask=mask)

    assert fit.blocks[2, 0] == pytest.approx(start_blocks[2, 0], abs=0)


def test_masked_objective_never_decreases():
    _, _, start, y = network_pair()
    edges = np.zeros((3, 3), bool)
    edges[0, 1] = edges[1, 2] = True
    mask = transition_mask(3, 2, edges=edges)
    fit = fit_network(start, y, n_agents=3, penalty=4.0, max_iter=25, mask=mask)
    assert np.all(np.diff(fit.objective) >= -1e-7)


def test_transition_mask_counts_the_football_case():
    """Four defenders, state (x, y, vx, vy), interactions on velocity only.

    Twelve off-diagonal blocks of four free entries each: 48 parameters
    rather than the 192 an unrestricted fit would have to find from
    eight observed channels.
    """
    pattern = np.zeros((4, 4), bool)
    pattern[2:, :2] = True
    mask = transition_mask(4, 4, pattern=pattern,
                           own_pattern=np.zeros((4, 4), bool))

    assert mask.shape == (16, 16)
    assert mask.sum() == 48
    # own dynamics entirely fixed
    for agent in range(4):
        block = mask[agent * 4:(agent + 1) * 4, agent * 4:(agent + 1) * 4]
        assert not block.any()


def test_transition_mask_validates_its_shapes():
    with pytest.raises(ValueError, match="edges has shape"):
        transition_mask(3, 2, edges=np.ones((2, 2), bool))
    with pytest.raises(ValueError, match="pattern has shape"):
        transition_mask(3, 2, pattern=np.ones((3, 3), bool))


def test_a_mask_of_the_wrong_shape_is_rejected():
    _, _, start, y = network_pair(n_steps=20)
    with pytest.raises(ValueError, match="mask has shape"):
        fit_network(start, y, n_agents=3, mask=np.ones((4, 4), bool))
