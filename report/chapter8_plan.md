# Chapter 8 — Does knowing *which* teammates matter improve a one-second forecast?

Working plan for Section 8 of the group report. It follows the section skeleton now
committed in [`report/main.tex`](main.tex) (§8, `sec:ips`), which replaced both the
original generic interacting-particle skeleton and this file's previous back-four plan.
Where this document and `main.tex` disagree, `main.tex` is right and this file is stale.

**Main question.** Can we forecast a footballer's position one second ahead more
accurately by learning which teammates matter than by using the team's average position?

Ten outfield players of one team. The ball and the player's own movement enter every
forecast, in all three models, so the comparison isolates the teammate term and nothing
else.

---

## 0. What changed from the previous plan

The previous version of this file planned a back four, four players, in- versus
out-of-possession coefficients, and a gap-closure-against-opponent-progression analysis.
That is superseded. The differences that cost work:

| | previous plan | this plan |
|---|---|---|
| Players | 4 (back four) | **10 outfield** |
| State | 16-dimensional | **40-dimensional**, 20 observed |
| Candidate links | 12 | **90** |
| Ball | absent | **a known input** $Db_t$ |
| Velocity | undamped | **persistence $\rho$** |
| Models compared | M0–M3, M3 vs M1 headline | **zero / mean-field / network** |
| Headline result | in- vs out-of-possession difference | **one-second forecast error, in metres** |
| Possession | the main comparison | demoted to a follow-up breakdown |

Two things carry over unchanged and both still matter: the **sign convention** (§1) and
the **structured-estimator gap** (§4), which is still the critical path.

---

## 1. The model

Per player $i$, state $x^i_t=((X^i_t)^\top,(V^i_t)^\top)^\top\in\mathbb R^4$ — position
and velocity on the pitch. $b_t\in\mathbb R^2$ is the observed ball position, $\Delta$ the
frame interval. Equation (8.1):

$$X^i_{t+1}=X^i_t+\Delta V^i_t+q^i_{x,t},\qquad
V^i_{t+1}=\rho V^i_t+\Delta\bigl\{\beta(b_t-X^i_t)+u^i_t\bigr\}+q^i_{v,t},\qquad
y^i_t=X^i_t+r^i_t.$$

Only position is measured; velocity is inferred. This is §2.5's drifting object, one copy
per player, plus a ball anchor and a teammate term.

### As matrices

Writing $\sigma_i=\sum_{j\neq i}A_{ij}$, the stacked transition $\mathbf M$ has blocks

$$\mathbf M_{ii}=\begin{pmatrix}I_2&\Delta I_2\\[2pt]\Delta(\sigma_i-\beta)I_2&\rho I_2\end{pmatrix},
\qquad
\mathbf M_{ij}=\begin{pmatrix}0&0\\[2pt]-\Delta A_{ij}I_2&0\end{pmatrix}\ (j\neq i),$$

and the ball enters as a **known additive drift**

$$u_t=Db_t,\qquad D=\mathbf 1_{10}\otimes\begin{pmatrix}0\\ \Delta\beta I_2\end{pmatrix}\in\mathbb R^{40\times 2}.$$

Two consequences worth stating in the report:

- The drift is **identical across players**. That is what makes §3's decoupling result work.
- $\beta$ appears in $\mathbf M$ *and* in $D$. It is one scalar tied across the transition
  matrix and the input matrix — see §4.

### Sign convention — fixed, and it matters everywhere

$u^i_t=\sum_{j\neq i}A_{ij}(X^i_t-X^j_t)$, with the difference written $X^i-X^j$. So

> **a negative $A_{ij}$ is acceleration towards player $j$.**

Every figure, table and sentence must agree with this. The report should also say that
neither sign is "good": a positive coefficient can be a full-back stepping away to press
while a teammate covers the space behind.

### The three models

| | $u^i_t$ | free teammate parameters |
|---|---|---|
| **Baseline** | $0$ | 0 |
| **Mean-field** | $a(X^i_t-\bar X_t)$ | 1 |
| **Network** | $\sum_{j\neq i}A_{ij}(X^i_t-X^j_t)$ | 90 |

$A_{ij}=a/N$ for every pair recovers the mean-field model exactly:
$\sum_{j\neq i}(a/N)(X^i-X^j)=a(X^i-\bar X)$. So the three models are nested, which is
what makes the error comparison in §8 a fair one.

---

## 2. Parameters, and which are tied

$\theta=(\rho,\ \beta,\ \{A_{ij}\}_{i\neq j},\ Q,\ R)$.

| parameter | entries of $(\mathbf M, D)$ it controls |
|---|---|
| $\rho$ | the $\rho I_2$ sub-block of all 10 diagonal blocks — 20 entries |
| $\beta$ | $-\Delta\beta$ in all 10 diagonal blocks **and** all of $D$ — 40 entries |
| each $A_{ij}$ | $-\Delta A_{ij}$ twice in block $(i,j)$, $+\Delta A_{ij}$ twice in block $(i,i)$ — 4 entries |

Count what the tying buys, at $N=10$:

| parametrisation | free off-diagonal parameters |
|---|---|
| unrestricted blocks | 90 × 16 = **1440** |
| `transition_mask(pattern=velocity rows × position columns)` | 90 × 4 = **360** |
| **this plan's structured form** | **90** |

Against 20 observed channels per frame. The structured form is a factor of four below the
best the existing mask can do and sixteen below unrestricted, and it is the only one of
the three in which a single number *is* one directed link.

---

## 3. Mean-field coupling and the decoupled filter (§8.2)

With $A_{ij}=a/N$ the model fits `MeanFieldIPS` exactly, which builds
$\mathbf M=I_N\otimes A+(\mathbf{1}\mathbf{1}^\top/N)\otimes B$:

$$A=\begin{pmatrix}I&\Delta I\\ \Delta(a-\beta)I&\rho I\end{pmatrix},
\qquad B=\begin{pmatrix}0&0\\ -\Delta a I&0\end{pmatrix}.$$

Check: the diagonal block is $A+B/N$, giving $\Delta(a-\beta)-\Delta a/N=
\Delta(a(N-1)/N-\beta)=\Delta(\sigma_i-\beta)$ ✓, and the off-diagonal is
$B/N$, giving $-\Delta a/N=-\Delta A_{ij}$ ✓. Confirmed to machine precision by
`scripts/check_ips_model.py`, which is worth keeping because the off-by-one-block mistake
here (reading the diagonal as $A$ rather than $A+B/N$) is silent and plausible.

### Sufficient conditions for exact decoupling

As §8.2's first bullet asks: common player dynamics ($A_i\equiv A$, $B_{ij}\equiv B/N$),
independent initial errors with a common covariance $P_0$ per player, disturbances with a
common $Q$ and independent across players, and simultaneous observations with the same
independent measurement law $(H,R)$ for every player. Under these, the orthogonal change
of coordinates with $\mathbf 1/\sqrt N$ first block-diagonalises $\mathbf M$ into one
team-average mode with transition $A+B$ and nine contrast modes each with transition $A$.

### The ball input does not break it — it drives only the team-average mode

$u_t=Db_t$ is the same vector for every player, so it is a multiple of $\mathbf 1_{10}$ in
the player index. The contrast rows of the basis are orthogonal to $\mathbf 1$, so

> the ball input projects **entirely onto mode 0**; the nine contrast modes have zero
> drift.

This is the nicest piece of theory available in §8.2 and it is cheap to state and check.
It also says something football-wise: under mean-field coupling the ball moves the team's
centre and nothing about its shape. **Confirmed**: in mode coordinates the drift is
$\sqrt N$ times the per-player drift on mode 0 and exactly zero on the nine contrast
modes (`scripts/check_ips_model.py`, claim 3).

**Implementation.** `MeanFieldIPS` has no drift field at all, so this needs adding
(§6). The test is the one §8.2's second bullet asks for: run the joint filter on the
stacked model with $u_t=Db_t$, run the decoupled filter with drift $\propto\Delta\beta b_t$
on mode 0 and zero elsewhere, transform back, and report the maximum difference in
filtered means and covariances. Agreement to numerical precision checks the derivation.

### Timing, linked to §6 of the report

`scripts/verify_decoupling.py` already sweeps $N$ at fixed $d$ and times both routes, so
the first half of §8.2's third bullet is done. The second half — *"report the cost of any
coordinate transformations separately"* — is not: the transform is currently timed inside
the decoupled total. Breaking it out is a small edit to that script.

---

## 4. The estimator — the critical path

`fit_network` maximises exactly the objective the report writes down,

$$\hat\theta=\arg\max_\theta\Bigl\{\log p_\theta(y_{1:T}\mid b_{1:T})-\lambda\sum_{i\neq j}|A_{ij}|\Bigr\},$$

by penalised EM with a proximal-gradient M-step, and it already handles a time-varying
known drift correctly, per step. **But it fits free matrix entries under a boolean mask,
and this model needs one scalar per directed link.** A mask says which entries are
*allowed*; it cannot say that four entries are *the same number*. So:

> `fit_network` cannot express equation (8.1). Every experiment downstream waits on a
> structured estimator.

What it has to do: parametrise the transition as

$$\mathbf M(\rho,\beta,A)=\mathbf M_0+\rho\,E_\rho+\beta\,E_\beta+\sum_{i\neq j}A_{ij}E_{ij},
\qquad D(\beta)=\beta\,D_1,$$

with fixed basis matrices, and run the penalised M-step in those coordinates instead. The
objective is unchanged — a scalar-controlled block has two non-zero entries, so
$\lVert B_{ij}\rVert_1=2\Delta|A_{ij}|$ and the entrywise penalty is the scalar penalty up
to the constant $2\Delta$, which is absorbed into $\lambda$. **§8.3 needs one sentence
pinning down that $\lVert\cdot\rVert_1$ means the entrywise sum on a block** before the
report can claim the two forms agree.

### $\beta$ is the awkward one

$\beta$ is tied across $\mathbf M$ and $D$, and nothing in the library ties a parameter
across the transition and the drift — the drift is treated as wholly known. Two routes:

1. **Profile it.** Fix $\beta$ on a small grid, fit everything else for each value, keep
   the best by held-out likelihood. Then $u_t$ stays known and `fit_network`'s drift
   handling applies untouched. *Recommended for the first pass* — it is the cheap route
   and $\beta$ is one scalar.
2. **Estimate it jointly** in the structured M-step, which needs the drift's dependence on
   $\theta$ carried through. More code, and only worth it if the profiled likelihood turns
   out to be flat in $\beta$.

### Three implementation tests before any interpretation

1. **Direction and sign.** Plant a single link $A_{12}<0$ in a two-player simulation.
   Player 1 must accelerate *towards* player 2, and the fitted coefficient must come back
   in the $(1,2)$ slot with a negative sign — not the $(2,1)$ slot.
2. **Translation.** Shift every player and the ball by a constant. All relative positions
   are unchanged, so the fitted $A$ and $\rho$ must be unchanged and only the initial mean
   should move.
3. **Optimisation.** With $\lambda=0$ the structured fit must reach a penalised objective
   no worse than `fit_network`'s masked fit on the same data, because the structured model
   is a restriction of the masked one. And the recorded objective must be monotone, which
   `NetworkFit.objective` lets a test check rather than trust.

---

## 5. Stability — re-derive, do not reuse the old number

The previous plan measured an unconditionally unstable model, $|\lambda|=\sqrt{1+\Delta^2\mu}>1$.
**That finding does not transfer.** This model has two stabilising terms the old one
lacked: velocity persistence $\rho$ and the ball anchor $-\Delta\beta X^i$.

For the baseline ($A=0$), each coordinate has transition
$\begin{pmatrix}1&\Delta\\-\Delta\beta&\rho\end{pmatrix}$, characteristic polynomial
$\lambda^2-(1+\rho)\lambda+(\rho+\Delta^2\beta)$. Both roots lie inside the unit circle iff

$$\beta>0 \quad\text{and}\quad \rho+\Delta^2\beta<1.$$

Both parts bind, and the first is the more interesting one. **With $\beta=0$ the
polynomial factors as $(\lambda-1)(\lambda-\rho)$: there is an exact unit root at every
$\rho$**, because position with no anchor is a driftless integrator. So the ball term is
not a refinement, it is what makes the model stable at all — worth a sentence in §8.1.

The second part is tight but narrow. The study samples at 5 Hz, so $\Delta=0.2$ and
$\Delta^2=0.04$: the condition reads $\rho<1-0.04\beta$, and with $\beta=1$ that is
$\rho<0.96$. **$\rho=1$ is unstable for every $\beta>0$**, since
$\rho+\Delta^2\beta=1+\Delta^2\beta>1$. A fitted $\rho$ at or above 1 is a result to
report, not to wave through. (At the native 25 fps the same bound is $\rho<0.9984$ — how
tight it is depends on the sampling rate, not on the players.)

### With a network: the whole spectrum from one matrix

Write the interaction term as $\sum_{j\neq i}A_{ij}(X^i-X^j)=(LX)_i$, where

$$L=\operatorname{diag}(\sigma_1,\dots,\sigma_N)-A_{\mathrm{off}},\qquad
\sigma_i=\sum_{j\neq i}A_{ij}.$$

Then the stacked transition is
$\mathbf M=\bigl(\begin{smallmatrix}I&\Delta I\\ \Delta(L-\beta I)&\rho I\end{smallmatrix}\bigr)\otimes I_2$,
so each eigenvalue $\mu$ of $L$ contributes one $2\times2$ block
$\bigl(\begin{smallmatrix}1&\Delta\\ \Delta(\mu-\beta)&\rho\end{smallmatrix}\bigr)$, and

$$\mathbf M \text{ is stable}\iff \beta-\mu>0 \ \text{ and }\ \rho+\Delta^2(\beta-\mu)<1
\quad\text{for every eigenvalue } \mu \text{ of } L.$$

$L$ is an interaction Laplacian: **its rows sum to zero by construction, so $\mu=0$ is
always an eigenvalue**, with eigenvector $\mathbf 1$. That is the consensus mode of §3 —
everyone moving together — and its block gives back exactly the no-network condition. So

> $\beta>0$ and $\rho+\Delta^2\beta<1$ are **necessary for every network**, whatever the
> links are; the remaining eigenvalues of $L$ (complex in general, since $A$ need not be
> symmetric) supply the rest.

This is the same consensus mode that §3 shows the ball input lands on, which is worth
saying once in §8.2 and pointing back to in §8.1.

**Correction to the earlier draft of this plan.** It claimed the network case "replaces
$\beta$ by $\beta-\sigma_i$". That is wrong: the row sums $\sigma_i$ are not what governs
stability, because the off-diagonal blocks couple the players — and the row sums that do
appear, those of $L$, are zero by construction. Applied to random networks the $\sigma_i$
rule misclassifies a few draws in a hundred, always calling an unstable model stable,
while the Laplacian condition misclassifies none. Still report the spectral radius of each
fitted $\mathbf M$ numerically — the condition tells you *why* a fit is unstable, not
whether you may skip measuring it.

**Confirmed numerically** by `scripts/check_ips_model.py`, $N=10$, over a grid of
$(\rho,\beta)$: the no-network condition agrees with $\max|\lambda(\mathbf M)|<1$ at every
point, and the boundary is exact — at $\Delta=1/25$ and $\beta=1$, $\rho=0.9984$ gives
$\max|\lambda|=1.000000000$, with $\rho=0.9983$ giving $0.999950$ and $\rho=0.9985$ giving
$1.000050$. The $\beta=0$ rows are where the first condition earns its place:
$\max|\lambda|=1$ exactly, for every $\rho$ tried.

The Laplacian form is confirmed by the same script over 4000 random networks with
$N\in\{3,\dots,6\}$: the radius computed from the $2\times2$ blocks of $L$'s eigenvalues
matches the radius of the full $4N\times4N$ $\mathbf M$ to $3.9\times10^{-13}$, with no
disagreement about stability, and $L$'s smallest eigenvalue modulus never exceeds
$5.5\times10^{-14}$ — the consensus mode, to machine precision.

---

## 6. Code

| item | state |
|---|---|
| `LGSSM` with time-varying known drift `u`; filter, smoother | **done** — covers $Db_t$ with no library change |
| `fit_network`: entrywise $\ell_1$, masking, per-step drift | **done** |
| `transition_mask`, `network_model` | **done** |
| `MeanFieldIPS`, `decoupled_filter`, `decoupled_smoother`, `fit_mean_field` | **done, but no drift support** — needed for §3 |
| `scripts/verify_decoupling.py` | **done**, general in $A$ and $B$; transform cost not broken out |
| **Structured estimator** $\mathbf M(\rho,\beta,A)$ | **missing — critical path** |
| `tracking_ips` default coupling | **wrong model**: couples velocity←velocity; (8.2) says velocity←position |
| `fit_em` F-update under a *time-varying* drift | **bug**: uses `u_at(0)` where it needs $\sum_t u_{t-1}m_{t-1}^\top$ |
| Metrica loader incl. ball, `on_pitch`, `longest_complete_window` | written, **never run on a real file** |
| Passage extraction: open play, role alignment, direction flip, substitution splits | nothing |
| One-second forecast harness, three models at common times | nothing |
| $\lambda$ selection on validation passages | nothing |
| Missing observations in `fit_network` | raises `NotImplementedError` |
| Figures | nothing |

Two notes on that table. The `fit_em` bug is **off §8's critical path** — §8 uses
`fit_network`, which gets the time-varying drift right — and it does not touch §5, which
only estimates $Q$ and $R$ and so never enters the F branch. It is still a real bug in
shared code and someone should fix it. The `tracking_ips` coupling is a one-line change
(`B[2:, :2]` rather than `B[2:, 2:]`) but it changes what the function *means*, so its
docstring and tests go with it.

---

## 7. Experiment 1 — can we recover known interactions? (§8.4.1)

Simulate passages from a known sparse network; withhold the true links *and the
velocities* from the estimator; supply the ball input.

- Include a **left-back → left-winger link with its reverse set to zero**, which is the
  asymmetry the whole method claims to detect.
- Repeat at **two measurement-noise levels** and across independent simulations.
- Include a **network with no links at all**, to measure false detections.

Report: fraction of true arrows recovered, fraction of selected arrows that are correct,
and the error in their strengths. Then use those numbers to say *which individual arrows
can be interpreted reliably* — this is the experiment that licenses, or refuses to
license, every per-arrow claim later.

**Figure 1.** True and fitted networks side by side.
**Figure 2.** Recovery against $\lambda$, or against noise level.

---

## 8. Experiment 2 — do teammate positions improve match forecasts? (§8.4.2)

The headline result.

**Data.** Name the dataset, team, matches, sampling interval and usable open-play
passages. Align roles and attacking direction, convert to metres, split at substitutions.
Hold out whole matches where feasible, contiguous passages otherwise.

**Settled on the data: three fixtures, not five.** IDSSE gives five Fortuna Düsseldorf
home matches, but the ten role slots this model needs only exist in three of them.
St. Pauli (an `IVZ` centre-back, no `LV`) and Kaiserslautern (`STL`+`STR`, no `ZO`) are
different formations; forcing them onto the same ten columns would put a striker in the
left-back's slot. So the rotation runs over **J03WPY (Nürnberg), J03WOH (Regensburg),
J03WOY (Hansa Rostock)** — 362 passages, 32 361 forecast times. This halves the
consistency evidence the experiment was designed to give, since "positive in $k$ of $m$
fixtures" now has $m=3$. **Report it as a limitation, do not quietly rotate over three.**

**Forecast protocol**, identical for all three models:

1. Filter to time $t$.
2. Propagate the transition $1/\Delta$ steps with no new observations.
3. **Hold the ball at $b_t$ throughout that second**, in every model, so the forecast uses
   only information available at its start.
4. Record the distance in metres between predicted and recorded position.

All three models forecast *the same ten players at the same times*, so the per-forecast
differences are paired.

**Reporting.** Three average errors. Then, per held-out passage,

$$\text{gain}=\text{error}(\text{mean-field})-\text{error}(\text{network}),$$

positive favouring the learned links, summarised across passages or matches with its
uncertainty. The answer to the main question is this number, in metres, with that
uncertainty.

**Figure 3.** The three errors with uncertainty, and the paired per-passage gain.

---

## 9. Follow-up — which players and phases account for the gain? (§8.4.3)

Reuses Experiment 2's forecasts, so it costs almost nothing once that exists.

- **By role**: wingers, strikers, others. **By phase**: passages beginning in and out of
  possession. Fitted on both phases together — this asks when a *pooled* network helps,
  not whether the network differs by phase. (The previous plan's phase-specific
  coefficients are not part of this plan.)
- **Single-link ablation**: pick one direction in advance, left-back → left winger. Refit
  with that one coefficient fixed to zero. Compare winger errors on the same passages.
  This measures the added predictive value of the left-back *while every other input is
  still available*, which is the only honest version of the claim.

**Figure 4.** Gain by role and phase.
**Figure 5.** The ablation.

---

## 9b. What the full run actually produced

Run of 2 December: `notebooks/chapter8_teammates.ipynb`, 37 cells, 0 errors, 2 h 42 min,
`QUICK=False`, seed 20261202, 70 passages per match, 150 EM iterations for reported fits.
Numbers below are from `notebooks/outputs/chapter8-numbers.json`; the three figures are
committed to `report/figures/` and the tables to `report/tables/`.

### Experiment 1 — recovery works for the scalars, not for the support

| truth | $\sigma$ | $\hat\rho$ | $\hat\beta$ | coef RMSE | recall | precision | selected |
|---|---|---|---|---|---|---|---|
| six links | 0.25 | 0.8991 | 0.0805 | 0.0048 | 0.99 | **0.18** | 41.2 |
| six links | 0.75 | 0.8986 | 0.0808 | 0.0054 | 0.98 | **0.24** | 36.2 |
| no links  | 0.25 | 0.8989 | 0.0807 | 0.0002 | — | 0.00 | **2.2** |
| no links  | 0.75 | 0.8979 | 0.0814 | 0.0002 | — | 0.00 | **3.25** |

True $\rho = 0.90$, $\beta = 0.08$: both are recovered to three decimals at either noise
level, and the planted coefficients to about 7 % of their size. **The support is the part
that fails.** The estimator finds essentially every true link (recall 0.98–0.99) but at the
plan's threshold $|\hat A_{ij}| > 10^{-5}$ it also selects roughly 35 arrows that are not
there, and on a network with *no* links at all it still returns 2–3. The right panel of
`recovery-network.pdf` shows this directly: the six planted cells are selected in every run,
against a background selected in roughly half of them — including the **reverse** of the
planted left-back $\to$ left-winger arrow, which is exactly zero in the truth.

This is the ordinary behaviour of a lasso whose $\lambda$ is chosen to minimise validation
*forecast error*: that criterion buys prediction, and says nothing about the false-positive
rate. It is a real result, not a bug, and §8.4.1 should state it plainly: **quote the fitted
coefficients, not the selected support**, and do not read an arrow off the fit as evidence
that two players interact. Recovering the support would need either a much higher threshold
or a different criterion for $\lambda$ — and a different criterion is a new method, so it is
Victor's call whether to raise it with Sam or report the limitation as it stands.

### Experiment 2 — the ordering holds on every fixture, and the gap is about 1 %

| held-out fixture | ball | team average | specific links |
|---|---|---|---|
| J03WPY (1. FC Nürnberg) | 0.77199 | 0.76938 | 0.76264 |
| J03WOH (SSV Jahn Regensburg) | 0.79939 | 0.79268 | 0.78816 |
| J03WOY (F.C. Hansa Rostock) | 0.80091 | 0.79607 | 0.78976 |

Network beats mean beats ball on all three fixtures, none of which its model was fitted on.
But read the scale before the ordering: $G_m$ (mean $-$ network) is 0.0045–0.0067 m and
ball $-$ network is 0.0093–0.0112 m, against forecast errors of 0.76–0.80 m. **Knowing which
teammates are where buys about 1 % of a one-second forecast.** `forecast-by-match.pdf` plots
a 0.765–0.800 m window, so the gaps look larger there than they are; whatever text cites that
figure must give the absolute error alongside.

The single-link ablation does not support the headline. Zeroing $\hat A_{\mathrm{LW},
\mathrm{LB}}$ changes winger forecasts by $-0.0011$, $-0.0017$ and $+0.0019$ m across the
three fixtures — **on two of three, removing the link makes forecasts better.** The sign is
not stable, so §8.4.3 cannot claim this particular arrow is doing work.

By role, the gain concentrates where the plan guessed it would: wide and defensive roles
(RW in possession 0.0118 m, RB 0.0113 m, LB 0.0095 m, both centre-backs 0.006–0.009 m) above
central ones (CM 0.0014 m, ST 0.0024–0.0047 m). Two cells are negative — LM in possession
$-0.0051$ m and LW out of possession $-0.0014$ m. The per-forecast spread is 0.05–0.10 m
everywhere, far larger than any gain, so this is a statement about means over ~18 000
forecasts and nothing stronger; the figure's caption says so.

### The fitted model is unstable, and the Laplacian says exactly why

The fitted network has spectral radius 1.01549 on the full $40 \times 40$ transition. §5's
decomposition locates it: the fitted $\beta = -0.0083$ is **negative**, so the first Schur
condition $\beta > 0$ fails, and the radius of the $\mu = 0$ consensus block alone is
1.0154945 — equal to the full matrix's radius to $2.8\times10^{-11}$.

> **The instability has nothing to do with the learned links.** It is the ball term fitted
> with the wrong sign, on the one mode that is present whether or not any player is
> connected to any other. At $\hat\rho = 0.9940$ stability would need $\beta \in (0,
> 0.1497)$; the fit puts it just below zero.

This is worth more than the bare radius, because it says what a reader should conclude: over
five steps a radius of 1.0155 compounds to about 1.08, so one-second forecasts are barely
affected, but the model should not be run forward much further, and the fitted $\beta$ should
be reported as "no detectable attraction to the ball at this frame rate" rather than as an
attraction strength. With $\hat\rho = 0.994$ the velocity is nearly a random walk, which is
also the simplest explanation of why every interaction effect above is so small: at 5 Hz over
one second, continuing in a straight line already explains most of the movement.

### Noise, held against estimated

Holding the noise parameters at their starting $\sigma_r = 0.25$ m converges (`True`, unlike
every estimated-noise fit) but forecasts far worse: **1.2951 m against 0.7819 m**. So the
boundary behaviour recorded in §10.0 is the data speaking rather than a pathology to
suppress, and the planned `estimate_noise=True` fits are the ones to quote. No deviation from
Sam's method was needed; the held-noise row is reported beside it so the report can say what
holding the noise would have cost.

---

## 10. Decisions still open

0. **EM does not converge on this data, and $\sigma_r$ runs to the boundary.** Measured on
   20 real passages, the network model at iteration caps 25 / 60 / 150 gives objectives
   $28.157 \to 28.958 \to 29.233$, `converged=False` every time, with the last step still
   $+1.1\times10^{-3}$ at 150. Over the same budgets $\sigma_r$ falls $0.0066 \to 0.0036
   \to 0.0021$ m and $\sigma_p$ falls $0.0104 \to 0.0037$ m: both are heading to zero, so
   the likelihood is being maximised on the boundary and **the fitted $\sigma_r$ is not an
   estimate of the tracking system's accuracy**. The likely cause is the vendor's own
   smoothing — at 5 Hz consecutive released positions are already nearly exactly consistent
   with a constant-velocity step. Three consequences, all of which the write-up must state:
   - the experiment compares models **fitted to a fixed budget**, not to convergence;
   - the budget must be the same for every model and large enough not to favour the model
     with the fewest coefficients to move (the notebook uses 150 for reported fits and 40
     for choosing $\lambda$, since the latter is a comparison within one model);
   - quote the fitted $\sigma_r$ as a diagnostic, never as a measurement accuracy.

   A sensitivity fit with the noise parameters **held** at their starting values is run on
   one fold and reported beside the estimated-noise fit. Holding them is a switch
   `fit_model` already has, not a new method, but it is a deviation from this plan and the
   report should say which fit it quotes. **Victor's call.**
1. **Dataset — blocks §8 onwards.** Metrica or IDSSE, neither verified. This plan needs
   **ball tracking as well as player tracking**, which narrows it: the Metrica loader is
   written against files with a ball column, but has never been run on a real one. The
   first deliverable here is small and concrete: load one match, plot one open-play
   passage with the ball, and produce a table of how many usable passages a match yields
   after the open-play, substitution and completeness filters. Do this **in parallel with
   the estimator** — simulation cannot tell you whether real matches contain enough clean
   passages.
2. **$\beta$: profiled or jointly estimated.** Start profiled (§4).
3. **Missing observations.** `fit_network` refuses NaN. The plan's "split at substitutions
   and use complete passages" may be enough; if it is not, the filter already supports
   gappy data and only `fit_network`'s guard would need lifting.
4. **Multi-horizon forecasting** (1–3 s) and a **switching model** for possession phases
   are both outside Sam's methods. They stay as future work unless the question itself
   changes.

---

## 11. Order of work

1. **Structured estimator** $\mathbf M(\rho,\beta,A)$ with $\beta$ profiled, plus the three
   implementation tests of §4. — *in parallel with* —
   **Dataset feasibility**: one passage plot with the ball, one passage-count table (§10.1).
2. **Stability check** (§5): confirm the no-network condition and the Laplacian form
   numerically — **done**, `scripts/check_ips_model.py` — and report $\rho(\mathbf M)$ per
   fitted network.
3. **Mean-field drift support** and the joint-vs-decoupled agreement check (§3), plus the
   transform-cost breakout in `verify_decoupling.py`.
4. **Experiment 1** — Figures 1–2. Nothing per-arrow may be claimed before this.
5. **Experiment 2** — Figure 3. The headline number.
6. **Follow-up** — Figures 4–5.
