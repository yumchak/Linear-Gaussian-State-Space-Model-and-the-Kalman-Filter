"""Kalman filtering for linear-Gaussian state space models.

    from lgssm import LGSSM, simulate, kalman_filter

    model = LGSSM(F=F, Q=Q, H=H, R=R, m0=m0, P0=P0)
    states, obs = simulate(model, 100, rng=np.random.default_rng(0))
    result = kalman_filter(model, obs)

``result.means`` and ``result.covs`` are the filtering distributions, and
``result.loglik`` the log-likelihood of the data under the model.  Passing
that result to ``rts_smoother(model, result)`` gives the smoothing
distributions p(x_t | y_{1:T}).
"""

from .batch import BatchResult, batch_posterior
from .diagnostics import (
    chi2_cdf,
    chi2_quantile,
    consistency_interval,
    coverage,
    joint_coverage,
    monte_carlo_nees,
    nees,
    nis,
    rmse,
)
from .em import EMResult, fit_em
from .football import (
    PITCH,
    Tracking,
    longest_complete_window,
    read_tracking,
    tracking_ips,
)
from .ips import (
    DecoupledFilterResult,
    DecoupledSmootherResult,
    MeanFieldFit,
    MeanFieldIPS,
    NetworkFit,
    decoupled_filter,
    decoupled_smoother,
    fit_mean_field,
    fit_network,
    mean_basis,
    network_model,
    switch_basis,
    transition_mask,
)
from .teammates import (
    FORMATION,
    KINDS,
    ROLES,
    Passage,
    TeammateFit,
    TeammateParams,
    fit_model,
    forecast_1s,
    forecast_errors,
    model_matrices,
    planted_links,
    rts_moments,
    selected_links,
    simulate_passage,
    spectral_radius,
)
from .kalman import (
    LGSSM,
    FilterResult,
    SmootherResult,
    forecast,
    kalman_filter,
    rts_smoother,
    simulate,
)

__all__ = [
    # Section 8: the teammate model.  lgssm.idsse holds its match loader,
    # imported on demand because it needs floodlight.
    "FORMATION",
    "KINDS",
    "ROLES",
    "Passage",
    "TeammateFit",
    "TeammateParams",
    "fit_model",
    "forecast_1s",
    "forecast_errors",
    "model_matrices",
    "planted_links",
    "rts_moments",
    "selected_links",
    "simulate_passage",
    "spectral_radius",
    "LGSSM",
    "FilterResult",
    "SmootherResult",
    "simulate",
    "kalman_filter",
    "rts_smoother",
    "forecast",
    "BatchResult",
    "batch_posterior",
    "EMResult",
    "fit_em",
    "MeanFieldIPS",
    "DecoupledFilterResult",
    "DecoupledSmootherResult",
    "MeanFieldFit",
    "NetworkFit",
    "mean_basis",
    "switch_basis",
    "decoupled_filter",
    "decoupled_smoother",
    "fit_mean_field",
    "fit_network",
    "network_model",
    "transition_mask",
    "Tracking",
    "read_tracking",
    "longest_complete_window",
    "tracking_ips",
    "PITCH",
    "rmse",
    "nees",
    "nis",
    "coverage",
    "joint_coverage",
    "consistency_interval",
    "monte_carlo_nees",
    "chi2_cdf",
    "chi2_quantile",
]

__version__ = "0.1.0"
