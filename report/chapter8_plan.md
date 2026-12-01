# Chapter 8 — detailed plan

Interacting particle systems (Victor Sze). Revised 30 November 2026.

**Research question.** How does coordination between neighbouring
defenders change when their team is in possession versus out of it? And
after a turnover, is faster closing of the gap between the two defenders
nearest the ball associated with less forward progress by the opponent?

Two aims. The mathematical one is to fit the interacting-player model and
compare a network chosen in advance against one learned from data. The
football one is to study the same defensive unit across possession phases
and relate its movement to what happens next.

---

## 1. The model

Each defender $i$ has hidden position $p^{(i)}_t \in \mathbb{R}^2$ and
velocity $v^{(i)}_t \in \mathbb{R}^2$. Following the supervisor's
whiteboard form:

$$p^{(i)}_t = p^{(i)}_{t-1} + \Delta t\, v^{(i)}_{t-1} + \varepsilon^{(i)}_{p,t}$$

$$v^{(i)}_t = v^{(i)}_{t-1} + \Delta t \sum_{j \neq i} \beta_{ij}\bigl(p^{(j)}_{t-1} - p^{(i)}_{t-1}\bigr) + \varepsilon^{(i)}_{v,t}$$

$$y^{(i)}_t = p^{(i)}_t + \eta^{(i)}_t$$

**One scalar per directed arrow**, shared across both pitch coordinates,
multiplying the *relative* position. A positive $\beta_{\mathrm{LCB},\mathrm{LB}}$
means the left-back's relative position contributes an acceleration
towards the left-back in the left centre-back's equation. Both players may
be responding to the ball, so read a coefficient as a movement
association, not a cause.

Stacked state: 16 components. Observed per frame: 8. Shared
position-process, velocity-process and observation-noise variances to
begin with. $\Delta t$ fixed from the sampling rate. Main specification
has $d = 1$; damping is a labelled model variation, not the default.

### Why this is equation (8.3), not a departure from it

`main.tex` writes the general form, $B_{ij}$ as a $d \times d$ block and a
penalty $\lambda\sum_{i\neq j}\lVert B_{ij}\rVert_1$. The scalar model is
that, restricted: if $B_{ij}$ is determined by one scalar it has exactly
two non-zero entries, both $\Delta t\,\beta_{ij}$, so

$$\lambda\sum_{i \neq j}\lVert B_{ij}\rVert_1 = 2\Delta t\,\lambda\sum_{i \neq j}|\beta_{ij}|.$$

The two penalties agree up to a rescaling of $\lambda$. Adopting the
scalar form specialises the report's equation rather than contradicting
it, and the $-\Delta t\,\beta_{ij}$ terms land in the diagonal block
automatically, which is what keeps the model physical.

### Three consequences, all good

- **12 free weights**, not 192. Identifiable from a few thousand frames.
- **The balancing term is automatic.** Relative position cannot produce
  the runaway feedback that an unbalanced block can.
- **No stability constraint.** The model has a translation mode with
  eigenvalue exactly 1 — shift every player by the same vector and every
  gap, and so every force, is unchanged. $\rho(M) = 1$ is correct
  construction, and requiring $\rho(M) < 1$ would reject a valid model.

---

## 2. Three interaction networks

| Model | Interactions allowed | Free weights per phase | Estimation |
| --- | --- | --- | --- |
| **Independent** | none; each defender follows his own motion | 0 | EM for the noise parameters |
| **Adjacent** | LB ↔ LCB, LCB ↔ RCB, RCB ↔ RB | 6 | EM with the links fixed in advance |
| **Learned** | all 12 directed links among the four | 12 | penalised EM, $\ell_1$ on the weights |

**The adjacent network is the main football model.** It is what lets the
chapter ask whether the left centre-back responds differently to the
left-back when the team loses the ball. Each direction is estimated
separately; there is no symmetry assumption.

The learned network answers a different question — do the data support a
*different* set of neighbours from the ones chosen by role? Synthetic
recovery is what says how much to trust its answer.

---

## 3. Validation

### 3.1 Synthetic network recovery

Simulate four players with known interactions: the two directed links
between the centre-backs active, the other ten zero. Sampling at 5 Hz,
$T \in \{250, 500, 1000, 2000\}$, ten replications per length.

Report coefficient error, edge precision and recall, and a regularisation
path. **Select $\lambda$ without using the planted edge labels.**

Check the simulated separations and velocities stay plausible over the
intended horizon — a passage, not a half. With $d = 1$ nothing acts on the
whole line's velocity, so it random-walks; that is physically right for
players on a pitch but it does drift over long stretches.

### 3.2 Mean-field verification

Keep the stacked-versus-decoupled comparison as a separate *mathematical*
experiment. State the assumptions under which the two agree, rerun the
numerical checks, report the observed error and the runtime.

**Use the stacked filter for the four-player football network** unless the
decoupling assumptions are shown to hold there too — a back four with
role-specific neighbours is not mean-field coupled.

---

## 4. The football data

Choose between Metrica and IDSSE after checking that the *same match*
provides synchronised player tracks, ball tracks and events. The
feasibility test is three questions: can the back four be identified, can
possession be labelled reliably, and are there enough usable losses of
possession for the performance analysis?

- Convert to metres, orient attacks consistently.
- **Keep pitch coordinates**, so a collective retreat towards goal stays
  visible. (Centroid coordinates would hide exactly the movement of
  interest.)
- 5 Hz as the starting analysis rate.
- Split at stoppages, substitutions and formation changes.
- **Keep the filter running through a live turnover**, so the last
  in-possession frame connects naturally to the first out-of-possession
  one.
- Record disputed possessions and short spells explicitly. An immediate
  regain is a meaningful defensive outcome, not noise.

---

## 5. The football analysis

| Question | Comparison | What it tells us |
| --- | --- | --- |
| Do interactions help describe movement? | independent vs adjacent vs learned, on the same held-out passages, by one-step predictive log-likelihood | whether teammate positions improve movement prediction, and whether learning extra links adds anything |
| Does coordination change with possession? | one pooled six-link model, then six-link with separate $\beta^{\text{in}}_{ij}$ and $\beta^{\text{out}}_{ij}$; observed labels, noise shared across phases initially | how each directed pair changes, and whether the split improves held-out fit |
| Does gap closure relate to performance? | at each open-play loss take the adjacent pair whose midpoint is nearest the ball, hold it fixed, measure lateral gap closure in the first two seconds, then opponent forward progression over seconds two to eight | whether faster early closure goes with slower subsequent progression in comparable situations |

For the third: record the starting gap and the turnover location — a pair
already close together has little room to narrow. Report regains within
two seconds separately. Use only information available by second two to
estimate early closure. **If usable turnovers are few, show the individual
events with two contrasting pitch plots and present it as a case study**
rather than a regression.

Whole passages for training, validation and test. Tune $\lambda$ on
validation passages, compare final models on untouched ones. Sensitivity
check: add observed ball position as an input to each defender's equation
and see how the teammate coefficients move.

---

## 6. Code

| | state |
| --- | --- |
| `MeanFieldIPS`, `decoupled_filter`, `decoupled_smoother` | done, exact to 1e-16 |
| `network_model`, stacked filtering | done |
| `fit_mean_field` | done |
| `fit_network` — free blocks, $\ell_1$, mask | done, **but fits the wrong parametrisation** |
| **Scalar relative-position M-step** | **missing — the critical path** |
| Metrica loader | done, never run on a real file |
| IDSSE loader | nothing |
| Held-out passage splitter and scorer | nothing |
| Turnover detection and gap-closure measure | nothing |
| Figures for recovery and mean-field | nothing |

**The gap that matters.** `fit_network` estimates free blocks. The scalar
model ties one parameter across two matrix entries with opposite signs,
which the mask cannot express. Writing $M(\beta) = M_0 + \sum_k \beta_k E_k$
with fixed patterns $E_k$, the M-step objective stays quadratic:

$$\tfrac12 \beta^\top G \beta - h^\top \beta + \lambda\lVert\beta\rVert_1,
\qquad G_{kl} = \operatorname{tr}\!\left(Q^{-1} E_k S_{00} E_l^\top\right)$$

— a 12-dimensional lasso with an explicit Gram matrix, solvable exactly by
coordinate descent. Simpler than what exists, and it makes $\lambda$
interpretable against $G$ and $h$ instead of floating at an unguessable
scale.

---

## 7. Risks

**Live.**

1. **Ball confounding.** Two defenders moving together because both react
   to the ball is not an interaction. Mitigation: the ball as an input,
   run as a sensitivity check, reporting how the teammate coefficients
   move.
2. **Too few turnovers.** The performance analysis depends entirely on the
   count. Mitigation: **count them before writing any regression**; fall
   back to a case study.
3. **Dead-ball time.** The dynamics during a throw-in are not the dynamics
   of defending. Mitigation: segment into in-play spells, drop very short
   ones.
4. **Velocity drift with $d = 1$.** Nothing restrains the line's overall
   velocity. Mitigation: check simulated trajectories over a passage-length
   horizon; damping is available as a labelled variation.
5. **Lasso bias.** Penalised magnitudes are shrunk towards zero.
   Mitigation: refit unpenalised on the selected support before quoting
   numbers.

**Resolved by the scalar model, recorded so they are not reintroduced.**

- *192 free parameters* — now 12.
- *Unstable $B$ blowing the simulation up* — the balancing term is
  automatic.
- *Requiring $\rho(M) < 1$* — wrong; $\rho = 1$ is the translation mode
  and is correct.
- *$\lambda$ at an unguessable scale* — the explicit Gram matrix fixes it.

---

## 8. Decisions still open

1. **Dataset** — Metrica or IDSSE. Neither verified. Blocks everything
   needing data.
2. **Forecasting at 1–3 s** — a separate multi-horizon study, currently
   left as future work.
3. **Switching HMM** — currently future work, one sentence in the
   conclusion.
4. **Whether to include the ball as a fifth node** as well as an input.

---

## 9. Order of work

1. **Build the scalar M-step** and test it: at $\lambda = 0$ it must
   reproduce the unpenalised weighted least-squares solution.
2. **Synthetic recovery** on that estimator — the recovery plot and the
   regularisation path. Nothing before this means anything.
3. **Mean-field verification** — accuracy and timing. Mostly a figure;
   the checks exist.
4. **Dataset check.** Identify one genuine back-four passage, inspect a
   labelled turnover, and count usable events.
5. **Fit the three networks.** One held-out comparison table, one diagram
   of the estimated links.
6. **Possession and performance.** The six coefficients in and out of
   possession; gap closure against opponent progression, with examples.

Steps 1 to 3 need no football data and cannot be blocked.

**Attribution for the report:** "We adopt the relative-position
interaction model suggested by Sam and apply it to a back four with
possession-dependent interaction weights." The adjacent-role network, the
possession comparison and the turnover measure are design choices of this
chapter.

**Figures** as scripts in `scripts/figures/`, PDFs committed to
`report/figures/`, in the same arrangement as Chapter 5.
