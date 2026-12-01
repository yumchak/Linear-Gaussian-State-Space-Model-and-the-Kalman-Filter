# Chapter 8 — Modelling coordination in a football back four

Victor Sze. Revised 1 December 2026.

**Main question.** Does a defender's movement depend on the positions of
neighbouring defenders differently when their team is in possession
versus out of possession?

**Football performance question.** After the team loses the ball, is
faster closing of the ball-side defensive gap associated with less
forward progress by the opponent?

The **six-link back-four model** is the centre of the chapter. It follows
Sam's whiteboard, gives every coefficient a tactical reading, and lets the
same players be compared across possession phases. The synthetic and
lasso experiments answer a supporting question: how reliably can those
interactions be estimated, and what happens if the data are allowed to
choose the neighbours?

---

## 1. The model, as on Sam's board

For defender $i$: true position $X^i_t \in \mathbb{R}^2$, velocity
$V^i_t \in \mathbb{R}^2$, observed tracking position $Y^i_t \in \mathbb{R}^2$.
One defender's hidden state is $(X^i_t, V^i_t) \in \mathbb{R}^4$.

$$X^i_t = X^i_{t-1} + \Delta t\, V^i_{t-1} + \varepsilon^i_{x,t},
\qquad \varepsilon^i_{x,t} \sim \mathcal{N}(0, \sigma_x^2 I_2)$$

$$V^i_t = V^i_{t-1} + \Delta t \sum_{j \neq i} A_{ij}\bigl(X^i_{t-1} - X^j_{t-1}\bigr) + \varepsilon^i_{v,t},
\qquad \varepsilon^i_{v,t} \sim \mathcal{N}(0, \sigma_v^2 I_2)$$

$$Y^i_t = X^i_t + \varepsilon^i_{y,t},
\qquad \varepsilon^i_{y,t} \sim \mathcal{N}(0, \sigma_y^2 I_2)$$

Errors independent across players, times and noise types in the baseline.
A back four gives a **16-dimensional hidden state** and **8 observed
coordinates per frame**.

### Sign convention — fixed, and it matters everywhere

The arrow is $j \to i$: player $j$'s position enters player $i$'s velocity
equation. Because Sam writes the difference as $X^i - X^j$, **attraction
is a negative coefficient.**

$$A_{\mathrm{LCB},\mathrm{LB}} < 0 \;\Longleftrightarrow\;
\text{the left-back's position contributes acceleration \emph{towards} the left-back.}$$

Illustratively: if the left-back is 10 m to the left of the left
centre-back and $A_{\mathrm{LCB},\mathrm{LB}} = -0.2\,\mathrm{s}^{-2}$,
that term contributes $2\,\mathrm{m/s^2}$ to the left, changing the
modelled velocity by $0.4\,\mathrm{m/s}$ over one step at 5 Hz. The
player's actual movement also depends on existing velocity, the other
neighbour and noise.

**Either sign can be tactical coordination.** A positive
$A_{\mathrm{LCB},\mathrm{LB}}$ means the left-back's position contributes
acceleration *away* from the left-back in the centre-back's equation. A
full-back moving out to press while the centre-back covers inside is one
possible reading of that; the pitch plot and the ball position are what
let you judge whether it fits a given passage. Do not treat negative as
"good" or positive as "uncoordinated".

(Conversion from the earlier draft of this plan: $A_{ij} = -\beta_{ij}$.
The arrow direction is unchanged; only the sign moves.)

### The four models

| | Allowed links | Free weights | Purpose |
| --- | --- | ---: | --- |
| **M0** Independent | all $A_{ij} = 0$ | 0 | how well does each defender's own motion predict his next position? |
| **M1** Adjacent, pooled | LB↔LCB, LCB↔RCB, RCB↔RB | 6 | local coordination, with the links specified in advance |
| **M2** Learned, pooled | all 12 directed links among the four | 12 | which links do the data support? |
| **M3** Adjacent, possession-specific | M1's six arrows, separate in/out weights | 12 | **the main question** |

Each also carries $\sigma_x^2, \sigma_v^2, \sigma_y^2$, initially shared
across players and phases. **M3 against M1 is the headline comparison.**
M2 against M1 answers a different question about choosing neighbours.

---

## 2. The estimator — fix it before interpreting any arrow

Write the stacked transition as

$$M(A) = M_0 + \sum_{i \neq j} A_{ij} E_{ij},$$

with $M_0$ holding the constant-velocity dynamics. For the arrow
$j \to i$, the pattern $E_{ij}$ adds $+\Delta t I_2$ from player $i$'s own
position into his velocity and $-\Delta t I_2$ from player $j$'s position
into that same velocity. **One scalar controls both coordinates and both
signs.**

A zero mask cannot express this — it says only *where* entries are
allowed, not that they are tied. `fit_network` currently estimates free
permitted entries, so it needs this structured parametrisation.

**E-step.** Joint Kalman filter and RTS smoother. Keep the smoothed
means, second moments and **lag-one cross-moments** — the last because the
velocity residual contains states at both $t$ and $t-1$.

**M-step.** With the noise covariance held fixed for the coefficient
update, the objective is

$$\min_a \;\; \tfrac12 a^\top G a - h^\top a + \lambda \sum_k |a_k|,$$

where $a$ lists the allowed $A_{ij}$. For M1 and M3 set $\lambda = 0$ and
solve the quadratic. For M2 use coordinate descent to a recorded
tolerance. Update the three noise variances from the expected squared
residuals, accounting for smoother uncertainty.

$\lVert h\rVert_\infty$ is the exact threshold above which every
coefficient is zero, which sets the scale of the $\lambda$ grid for a
fixed M-step. The final $\lambda$ is chosen on validation passages.

### Relation to equation (8.3)

**Conditional on how the norm is read.** `main.tex` writes
$\lambda\sum_{i\neq j}\lVert B_{ij}\rVert_1$ without defining
$\lVert\cdot\rVert_1$ on a matrix block. *If* it is the entrywise sum,
then a block fixed by one scalar has two non-zero entries, each
$\Delta t A_{ij}$, so $\lVert B_{ij}\rVert_1 = 2\Delta t\,|A_{ij}|$ and the
penalties agree up to rescaling $\lambda$ by $2\Delta t$. Under the
induced matrix 1-norm the factor differs. **Pin the definition down in
§8.3 before the report claims equivalence** — it is your section, so this
is a sentence you can simply write.

**And state the relation accurately.** $M(A) = M_0 + \sum A_{ij}E_{ij}$ is
an *affine* family, not a subspace, since $M_0$ is fixed. The football
model is therefore a **structured special case** of (8.3): the
$+\Delta t A_{ij}$ terms land in the *diagonal* blocks, tying their
position-to-velocity entries to the interaction weights. `main.tex` §8.1
writes the diagonal blocks $A_i$ as free, which is what makes "specialises
(8.3)" the right description. If the report were to fix the diagonal
blocks instead, the equivalence would change.

### Three implementation tests

1. **Direction and sign.** Two players at known positions, zero initial
   velocity, zero noise, only $A_{12} < 0$ active. Player 1 must
   accelerate towards player 2; player 2 must keep his velocity.
2. **Translation.** Add the same vector to every position. The predicted
   velocity changes must be identical.
3. **Optimisation.** At $\lambda = 0$ the coefficient update must match
   the direct least-squares solution on a full-rank example. At large
   $\lambda$ every allowed coefficient must go to zero.

---

## 3. Stability — measured, not assumed

The relative-position form does **not** make the model stable. For a
Laplacian eigenvalue $\mu > 0$ the mode is $1 \pm i\Delta t\sqrt{\mu}$, so

$$|\lambda| = \sqrt{1 + \Delta t^2 \mu} > 1 .$$

Explicit Euler on an undamped oscillator always grows, and **the spectrum
depends on which network is active**, so it must be reported per network.
Modes below are of the system after quotienting out the common
translation; $\Delta t = 0.2$ throughout.

**M1, the adjacent chain** — all six arrows LB↔LCB, LCB↔RCB, RCB↔RB at
$A_{ij} = -0.20$:

| $d$ | largest relative-mode modulus | raised to 50 |
| --- | --- | --- |
| **1.00** (Sam's board) | **1.013565** | **1.96** |
| 0.99 | 1.008620 | 1.54 |
| **0.95** | **0.988592** | 0.56 |

**The Experiment 1 recovery network** — only LCB↔RCB active, at $-0.20$
and $-0.25$, with **both full-backs isolated**:

| $d$ | largest relative-mode modulus | raised to 50 |
| --- | --- | --- |
| 1.00 | 1.008960 | 1.56 |
| 0.95 | **1.000000** | 1.00 |

Three things not to overstate:

- **×1.96 in ten seconds is not harmless.** It is the fastest mode's
  amplitude nearly doubling. It warrants a plot of simulated gaps and
  speeds, not a footnote. Independent short passages limit how long the
  growth compounds, which is *why* the design below uses many ten-second
  passages rather than one long run.
- **The "raised to 50" column describes modal decay, not trajectories.**
  It is the amplitude factor of the fastest relative mode over fifty
  steps. What actually happens to separations and speeds is what the
  gap-and-speed plots are for.
- **"Every relative mode is below one at $d = 0.95$" holds for M1 only.**
  In the recovery network both full-backs have no interaction at all, so a
  full-back displaced from the centre-backs neither decays nor grows: a
  relative mode at exactly 1, **at any damping**. Damping cannot fix an
  isolated player. Compute the spectrum separately for every network
  before quoting a bound, and note that the translation mode is exactly 1
  in all cases, so process noise still lets the whole line drift.

**Decision:** keep Sam's $d = 1$ as the main specification, report the
finite-horizon growth explicitly, and run $d = 0.95$ as a labelled
sensitivity check. Compare simulated gaps and speeds under both on the
same ten-second horizon, so there is evidence about whether the numerical
growth matters at the timescale of the football question.

---

## 4. Football feasibility — do this *alongside* the estimator

Synthetic recovery cannot tell you whether the dataset contains enough
identifiable turnovers.

1. **Inspect one match and one clear loss of possession.** Plot the ball
   and the four defenders from a few seconds before to a few seconds
   after. Check identities, pitch dimensions, attacking direction, and
   agreement between event time and tracking time.
2. **Identify back-four passages.** Record who played each role, how roles
   were assigned, and when substitutions or shape changes make the labels
   unreliable. **Keep role identities fixed within a passage** —
   re-sorting players by horizontal position each frame can silently swap
   two defenders during exactly the movement being studied.
3. **Define possession from the focal team's perspective.** Document the
   handling of disputed touches, loose balls, stoppages and restarts.
   Preserve the state trajectory across clear live turnovers.
4. **Metres and seconds.** 5 Hz, so $\Delta t = 0.2$ s. **Keep absolute
   pitch coordinates** and orient the pitch consistently — subtracting the
   back-four centroid every frame would remove the collective retreat that
   may be the thing worth describing.
5. **Count usable events.** Per team and match: back-four minutes, minutes
   in and out of possession, clear open-play losses, regains within two
   seconds, and events with measurable later progression.

**First deliverable: one annotated turnover pitch plot and one
feasibility table.** That is enough to choose the dataset before building
the pipeline.

---

## 5. Experiment 1 — recover a known network in simulation

Can the estimator recover magnitudes when the links are known? Can it
discover the links when all twelve are candidates?

- **Generate.** Four players, only the two centre-back arrows active, with
  **distinct** negative values in the two directions so a transposed
  implementation is detectable. Record the planted values, the three noise
  variances, initial positions and velocities, and $\Delta t$.
- **Vary the data.** 50 transitions per passage at 5 Hz, then 5, 10, 20
  and 40 independent passages — 250 to 2000 transitions with no trajectory
  longer than ten seconds (see §3). Vary starting positions across
  passages. Inspect separations and speeds over that horizon. Ten
  replications per condition, showing their spread.
- **Fit twice.** First with the correct two-arrow network, estimating its
  weights. Then with all twelve candidates under penalised EM, choosing
  $\lambda$ on independent validation passages by predictive likelihood.
  **Reserve the planted labels for evaluation only.**
- **Measure.** Signed estimation error per arrow for the known network.
  True arrows recovered out of two and false arrows selected out of ten
  for the learned one, with the selection threshold declared in advance.

**Figure 1 — recovery against sample size.** Panel A: estimated weights
against total transitions, with the planted values as horizontal lines.
Panel B: true and false selection rates, with variability across
replications.

**Figure 2 — regularisation path.** The twelve coefficients against
$\lambda$ for one prespecified simulation; the two planted arrows
coloured, the other ten grey, the validation choice marked.

**What this decides:** reliable known-link estimation with weak discovery
would still support the six-link football analysis — it would only limit
claims about links found by lasso.

---

## 6. Experiment 2 — does teammate position improve prediction?

Fit M0, M1, M2 on the same training passages; tune M2 on validation
passages. Keep whole passages together; same held-out frames,
initialisation and scoring for all models. With several matches, hold out
an entire match; with one, describe it as within-match generalisation.

Per test passage: mean one-step predictive log-likelihood per frame,
scored *before* that frame's observation is used; two-dimensional RMSE in
metres, defined identically across fits; paired improvement over M0 so
difficult passages are compared against themselves; and which arrows M2
selects, including which of the six adjacent ones recur across splits.

**Figure 3 — held-out improvement by passage.** One row per passage, two
points for M1's and M2's gain over M0, with a zero line. RMSE and
selected-link counts in an accompanying table.

A small gain is still interpretable: at 5 Hz a defender's current velocity
already predicts his next position closely.

---

## 7. Experiment 3 — coordination in and out of possession

**The main experiment.** With $S_{t-1} \in \{\text{in}, \text{out}\}$ the
possession state at the start of the transition,

$$V^i_t = V^i_{t-1} + \Delta t \sum_{j \in \mathcal{N}(i)} A^{S_{t-1}}_{ij}\bigl(X^i_{t-1} - X^j_{t-1}\bigr) + \varepsilon^i_{v,t},$$

with $\mathcal{N}(i)$ the adjacent defensive roles. The observed label
selects the transition matrix. Run the filter continuously through live
turnovers; share the three noise variances across phases initially.

**Two comparisons.**

1. **Predictive.** Does M3 beat M1 on held-out log-likelihood? Report
   overall and separately on in- and out-of-possession frames, with frame
   counts.
2. **Tactical.** Per arrow, $D_{ij} = \widehat{A}^{\text{out}}_{ij} - \widehat{A}^{\text{in}}_{ij}$.
   A negative difference means the fitted contribution shifts towards
   greater acceleration *towards* the neighbour at fixed displacement.
   Read it alongside both estimates, especially if either changes sign.

**Figure 4 — six arrows, two phases.** One directed arrow per row,
coefficient on the horizontal axis, two connected points for in and out.
Include zero; label units $\mathrm{s}^{-2}$. With enough independent
passages, resample whole passages and refit to show uncertainty;
preserve match or team grouping when pooling.

> *Caption.* Each row gives the effect of player $j$'s relative position
> on player $i$'s modelled acceleration ($j \to i$). Negative values
> indicate acceleration towards $j$; positive values indicate acceleration
> away from $j$.

**Priority sensitivity check:** add observed ball-relative position as a
predictor and repeat the comparison. Both defenders may move because the
ball moves. Report whether the direction and size of the phase differences
persist. This is more informative here than adding a fifth latent
"player" with its own ball dynamics.

---

## 8. Experiment 4 — gap closure against opponent progression

**One row per turnover.** A phase-level $\widehat{A}^{\text{out}}_{ij}$
describes a relationship across many events; this gives a separate
defensive response for each.

| At each turnover | Definition |
| --- | --- |
| **Time zero** | first clear open-play loss by the focal team; record ball position and pitch zone |
| **Defensive pair** | of LB–LCB, LCB–RCB, RCB–RB, the pair whose midpoint is closest to the ball at time zero; then held fixed |
| **Early response** | with $g(s)$ the absolute across-pitch separation at second $s$, closure $C = g(0) - g(2)$. $C = +3$ m means the gap narrowed by three metres |
| **Subsequent outcome** | for opponents still in possession at second two, signed forward ball displacement from second two to second eight or the end of the possession; record elapsed time and how it ended |
| **Early regains** | reported separately with counts and starting zones; stoppages and tracking loss recorded separately too |

Use **filtered** positions for the early response, so later opponent
movement cannot leak backwards into the estimated gap at second two.
Check against observed tracking gaps as a sensitivity analysis. Account
for the starting gap $g(0)$ and the turnover zone where counts allow — a
pair starting two metres apart has far less room to close than one
starting twelve metres apart.

**Figure 5 — two annotated turnovers.** Same pitch scale in both panels.
Defenders at seconds zero and two, the chosen pair, the ball at loss, the
opponent's subsequent path. Annotate starting gap, closure, progression
and duration. Choose the examples by a declared rule, such as the events
nearest the lower and upper quartiles of closure.

**Figure 6 — closure against progression.** One turnover per point,
closure horizontal, opponent forward metres vertical, coloured by starting
zone. Early-regain count beside the plot. Because possessions ending early
have less time to progress, repeat for those lasting the full window and
report how many remain. **If the sample is small, present the event-level
scatter and the pitch examples as a case study.**

The tactical reading can go either way. A centre-back stepping across may
close a central passing lane; near the touchline a full-back stepping wide
to confront the ball can widen the gap while delaying the attack. Those
two cases are why the pitch plots and starting zones matter.

---

## 9. Mean-field verification, kept separate

Retain the stacked-versus-decoupled comparison under the **specific
mean-field structure implemented in the code**. Report which filtered or
smoothed quantities are compared, the maximum absolute disagreement, and
runtime across $N$ from repeated timings at a common sequence length. A
two-panel accuracy-and-runtime figure is enough.

**Use the joint 16-dimensional filter for the football experiments**
unless exact decoupling is also established for that sparse network — a
back four with role-specific neighbours is not mean-field coupled.

---

## 10. Code

| | state |
| --- | --- |
| `MeanFieldIPS`, `decoupled_filter`, `decoupled_smoother` | done, exact to 1e-16 |
| `network_model`, stacked filtering, `fit_mean_field` | done |
| `fit_network` — free permitted entries, $\ell_1$, mask | done, **wrong parametrisation for this model** |
| **Structured $M(A) = M_0 + \sum A_{ij}E_{ij}$ estimator** | **missing — critical path** |
| The three implementation tests of §2 | missing |
| Metrica loader | done, never run on a real file |
| IDSSE loader | nothing |
| Passage splitter, held-out scorer | nothing |
| Turnover detection, gap-closure measure | nothing |
| Figures 1–6 | nothing |

---

## 11. Decisions still open

1. **Dataset** — Metrica or IDSSE. Neither verified. Blocks §4 onwards.
2. **Multi-horizon forecasting** — currently future work.
3. **Switching HMM** — currently future work, one sentence in the conclusion.

---

## 12. Order of work

1. **Build the structured estimator** and its three tests.
   **In parallel:** the §4 feasibility check — one turnover plot, one
   feasibility table. Synthetic recovery cannot answer whether the data
   contain enough events.
2. **Experiment 1**, synthetic recovery — Figures 1 and 2.
3. **Mean-field verification** — one two-panel figure.
4. **Experiment 2**, the pooled network comparison — Figure 3.
5. **Experiment 3**, possession — Figure 4.
6. **Experiment 4**, turnovers — Figures 5 and 6.

**Figures 4 to 6 get the most space.** They carry the argument the reader
should remember: how the same defenders coordinate across possession
phases, and what happens to the opponent's attack after those defenders
react.

**Attribution for the report:** "We adopt the relative-position
interaction model suggested by Sam and apply it to a back four with
possession-dependent interaction weights." The adjacent-role network, the
possession comparison and the turnover measure are design choices of this
chapter.

**Figures** as scripts in `scripts/figures/`, PDFs committed to
`report/figures/`, as in Chapter 5.
