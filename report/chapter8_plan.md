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

The second part is tight but narrow. At 25 fps, $\Delta^2=0.0016$, so $\rho<1-0.0016\beta$:
with $\beta=1$ that is $\rho<0.9984$, and **$\rho=1$ is unstable for every $\beta>0$**,
since $\rho+\Delta^2\beta=1+\Delta^2\beta>1$. A fitted $\rho$ at or above 1 is a result to
report, not to wave through.

With a network the diagonal argument replaces $\beta$ by $\beta-\sigma_i$, so attractive
links ($\sigma_i<0$) help and repulsive ones can cancel the anchor — but that is intuition
only, and the full $\mathbf M$ needs its spectral radius computed numerically for each
fitted network, reported per network.

**Confirmed numerically** by `scripts/check_ips_model.py`, $N=10$, $\Delta=1/25$, over a
grid of $(\rho,\beta)$: the condition agrees with $\max|\lambda(\mathbf M)|<1$ at every point, and the boundary is
exact — at $\beta=1$, $\rho=0.9984$ gives $\max|\lambda|=1.000000000$, with $\rho=0.9983$
giving $0.999950$ and $\rho=0.9985$ giving $1.000050$. The $\beta=0$ rows are where the
first condition earns its place: $\max|\lambda|=1$ exactly, for every $\rho$ tried.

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

## 10. Decisions still open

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
2. **Stability check** (§5): confirm $\rho+\Delta^2\beta<1$ numerically, and report
   $\rho(\mathbf M)$ per network.
3. **Mean-field drift support** and the joint-vs-decoupled agreement check (§3), plus the
   transform-cost breakout in `verify_decoupling.py`.
4. **Experiment 1** — Figures 1–2. Nothing per-arrow may be claimed before this.
5. **Experiment 2** — Figure 3. The headline number.
6. **Follow-up** — Figures 4–5.
