# Linear-Gaussian State Space Models and the Kalman Filter

Final-year group project, University of Bristol.
Victor Sze, Aseem Kulkarni, Nigel Prem Lim, Lozko Pilev — supervised by Dr Sam Power.

Started 1 October 2026, at the first supervision meeting; this repository was created on
14 October 2026.

A hidden state observed only through noisy measurements can never be known exactly, so Bayesian
filtering tracks a distribution for it instead, updated as each measurement arrives. The
linear-Gaussian case is the one setting where this can be solved exactly — by the Kalman filter —
which makes it the benchmark everything else here is tested against.

## Model

The hidden state $x_t \in \mathbb{R}^d$ and measurement $y_t \in \mathbb{R}^k$ satisfy

$$x_t = F x_{t-1} + q_t, \quad q_t \sim \mathcal{N}(0, Q),$$
$$y_t = H x_t + r_t, \quad r_t \sim \mathcal{N}(0, R),$$
$$x_0 \sim \mathcal{N}(m_0, P_0),$$

with $F, Q, H, R$ known at first; estimating them is a shared part of the project, not an
extension. A known constant drift $u$ can be added to the dynamics, which only shifts the
prediction mean.

The three inference tasks are **filtering** $p(x_t \mid y_{1:t})$, **prediction**
$p(x_{t+h} \mid y_{1:t})$ and **smoothing** $p(x_t \mid y_{1:T})$.

## Scope

Derive, prove and implement the two exact algorithms, then test them in a simulation study:

- the **Kalman filter** — forward recursion for filtering and prediction;
- the **RTS smoother** — backward pass that folds in future data.

Alongside the derivations: exactness and batch equivalence, minimum-mean-squared-error optimality,
stability, likelihood evaluation via the prediction-error decomposition, and the $O(d^3 + k^3)$
per-step cost against $O((Td)^3)$ for the batch solution.

## Code

A shared, tested Python package, reused by every extension. Install it editable, so the
extensions can `import lgssm` from wherever they live:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

```python
import numpy as np
from lgssm import LGSSM, simulate, kalman_filter, rts_smoother, fit_em

model = LGSSM(F=F, Q=Q, H=H, R=R, m0=m0, P0=P0)
states, obs = simulate(model, 100, rng=np.random.default_rng(0))

result = kalman_filter(model, obs)
result.means          # filtering distributions p(x_t | y_1:t)
result.covs
result.loglik         # log p(y_1:T), the hook for parameter estimation

smoothed = rts_smoother(model, result)
smoothed.means        # smoothing distributions p(x_t | y_1:T)
smoothed.covs
smoothed.cross_covs   # lag-one correlations, for the EM M-step

fit = fit_em(model, obs, estimate=("Q", "R"))
fit.model             # parameters fitted by maximum likelihood
fit.loglik            # one entry per iteration, guaranteed non-decreasing
```

`LGSSM` takes any of $F, Q, H, R$ as either a single matrix or a stack with a leading time axis,
so time-varying models need no separate code path. A `nan` in `y` marks a missing component and
is dropped from the update, so a fully missing measurement leaves a pure prediction step.
`kalman_filter` takes `form="standard" | "joseph" | "sqrt"` — the textbook update, the
symmetric-by-construction Joseph form, and a QR-based square-root filter that keeps the
covariance positive definite to machine precision.

**In the package now:** `kalman.py` (model, validation, simulation, filter, smoother,
forecasting), `em.py` (parameter estimation), `diagnostics.py` (accuracy and calibration),
`ips.py` (interacting particle systems) and `batch.py`, a deliberately slow $O((Td)^3)$ dense
posterior that exists only as a test oracle. **Still to come:** the worked examples.

### Interacting particle systems

`ips.py` carries the mean-field extension. `MeanFieldIPS` holds the per-agent parameters;
`decoupled_filter` and `decoupled_smoother` run it as $N$ independent $d$-dimensional problems
rather than one $Nd$-dimensional one, agreeing with `kalman_filter(model.stacked(), y)` to
machine precision. `fit_mean_field` estimates $(A, B, Q, R)$ by EM with the coupling structure
respected — one regression in $2d$ unknowns whatever $N$ is, rather than a free $Nd \times Nd$
transition. For a general network, `network_model` assembles the stacked model from its
$d \times d$ blocks and `fit_network` fits it by EM under the report's own objective,
$\log p_\theta(y_{1:T}) - \lambda\sum_{i \neq j}\lVert B_{ij}\rVert_1$, so the data chooses the
edges and the penalised M-step is the lasso of Example 5.1 again. Pass `penalty_kind="group"`
for the Frobenius variant, which keeps or drops a whole edge rather than thresholding entries
one at a time. A
known drift is treated as known, as in `fit_em`, so the transition is fitted to $x_t - u_t$; at
zero penalty the M-step reproduces the closed form exactly. `transition_mask` restricts which
entries are estimated at all — an a priori network, or a rule such as "interactions act on
velocity through position" — which is what keeps the parameter count sane: four agents with a
four-dimensional state give 48 free interaction parameters under that rule rather than 192.

`football.py` reads the application data: Metrica Sports' sample tracking CSVs (games 1 and 2;
game 3 is FIFA EPTS and is not handled). `read_tracking` returns positions in metres with the
centre spot at the origin, infers the frame rate from the time column rather than assuming one,
and turns the second half round so a constant-velocity model does not see every player teleport
at the break. `longest_complete_window` picks a stretch in which a chosen eleven are all tracked,
since the decoupled filter needs every agent measured at every step. `tracking_ips` builds the
starting model: position and velocity per player, position observed, velocities pulled towards
the team average. Nothing downloads anything — the Metrica repository states no licence and asks
that the source be acknowledged.

### Parameter estimation

Dropping the assumption that $F, Q, H, R$ are known, `fit_em` maximises the likelihood by
alternating maximisation of the free energy
$F(\theta, q) = \int q(x) \log \frac{p_\theta(x, y)}{q(x)}\,dx$: the E-step sets $q$ to the
posterior — a Kalman filter followed by an RTS smoother — and the M-step maximises the expected
complete-data log-likelihood in closed form. Because the complete-data log-likelihood contains
the cross term $x_t x_{t-1}^\top$, the M-step needs the smoother's lag-one correlations
$P_{t,t+1|T}$ as well as $m_{t|T}$ and $P_{t|T}$.

`estimate` says which parameters to fit, defaulting to the noise covariances $(Q, R)$. A
time-varying parameter cannot be estimated from one sequence, but may be *known*, as $H_t$ is in
a drifting regression — so those models fit fine. $F$ and $H$ are only jointly identified up to
a similarity transform; the docstring says so, and you should fix one of them.

EM guarantees the likelihood never decreases, which the tests assert on every fit rather than
taking on trust. The M-step updates are checked against ordinary least squares on models rigged
so the states are effectively known.

Tests double as numerical evidence for the theory:

1. **Exactness** — agreement with the batch posterior to machine precision, at every $t$, for the filter and the smoother alike. *Done.*
2. **Accuracy** — RMSE of filter and smoother against the true simulated state, via `rmse`. *Done.*
3. **Calibration** — credible interval coverage and NEES, via `coverage`, `joint_coverage`, `nees` and `nis`. *Done.*
4. **Scalability and robustness** — run time as $d$ and $k$ grow, missing observations, time-varying models. *Missing data and time-varying models done; timings still to come.*

### Notebook

`notebooks/chapter5_em.ipynb` runs every numerical claim of the parameter-estimation chapter
end to end — the monotonicity guarantee, the likelihood surface with EM's path across it, EM
against direct maximisation on a grid, parameter recovery as $T$ grows, and the
misspecification contrast between NEES and RMSE. It reimplements nothing; the filter, smoother,
EM and diagnostics all come from the package. `QUICK = True` at the top runs it in about ninety
seconds, `False` reproduces the report's settings. Jupyter is not a runtime dependency, so install the
extra that carries it:

```bash
.venv/bin/pip install -e ".[notebooks]"
```

### Diagnostics

Accuracy and calibration are separate questions: a filter can track the state well and still be
wrong about how sure it is. `rmse` answers the first. For the second, the normalised estimation
error squared

$$\epsilon_t = (x_t - m_t)^\top P_t^{-1} (x_t - m_t) \sim \chi^2_d$$

should average $d$ under a correct model, so a filter reporting much more than $d$ is
overconfident. `consistency_interval` gives the acceptance interval for the test, and
`monte_carlo_nees` runs the independent replications that make it exact — including the
misspecification experiment, where you simulate under one model and filter under another.

On real data there is no true state and NEES cannot be computed. `nis` is the substitute:
innovations are observable, and under a correct model they are white, so the same test applies
within a single run.

The chi-squared quantiles are computed from the regularised incomplete gamma function rather
than read from a table, and are tested against published values.

Running examples: a two-dimensional drifting object, vehicle tracking, and a drifting regression
coefficient such as a hedge ratio.

## Individual extensions

| Author | Extension |
| --- | --- |
| Aseem Kulkarni | **Pairs trading** — model the ratio between two related stocks as an LGSSM, backtest against simple benchmarks, possibly many pairs at once. |
| Victor Sze | **Interacting particle systems** — $N$ agents coupled through their mean, $x^{(i)}_t = A x^{(i)}_{t-1} + B \bar{x}_{t-1} + q^{(i)}_t$; a change of coordinates decouples the $Nd$-dimensional filter into independent $d$-dimensional ones, linear rather than cubic in $N$. |
| Nigel Prem Lim | **Footballers' market values** — true value as a hidden state, estimated from noisy irregular signals (on-pitch performance, published valuations, transfer fees). |
| Lozko Pilev | **Time-varying market beta** — model how a company's exposure to the wider stock market changes over time, as a drifting regression coefficient estimated from historical stock and market returns. |

## References

- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
- Rauch, H. E., Tung, F. and Striebel, C. T. (1965). Maximum likelihood estimates of linear dynamic systems. *AIAA Journal*, 3(8), 1445–1450.
- Särkkä, S. and Svensson, L. (2023). *Bayesian Filtering and Smoothing*. 2nd edn. Cambridge University Press.
- Sanz-Alonso, D., Stuart, A. M. and Taeb, A. (2023). *Inverse Problems and Data Assimilation*. Cambridge University Press.
- Bar-Shalom, Y., Li, X. R. and Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley.
