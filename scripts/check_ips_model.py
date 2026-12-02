"""Check the three claims Section 8's plan makes about the model.

Section 8 writes down a stacked model in block form -- equations (8.1)
and (8.2) -- and then makes three assertions about it that are easy to
get wrong on paper and cheap to settle by computing.  This script settles
them, so that the plan and the report can cite a number rather than an
argument.

1. **The mean-field reading is the one the code implements.**  Setting
   every A_ij = a/N turns the network model into the mean-field model,
   and the plan claims the resulting per-agent A and B are

       A = [[I, dt I], [dt(a - beta) I, rho I]],
       B = [[0, 0], [-dt a I, 0]].

   ``MeanFieldIPS`` builds the stacked transition as
   ``kron(I, A) + kron(J/N, B)``, so the diagonal block is A + B/N and
   not A.  That off-by-one-block is the mistake to rule out, and the
   check is that the two routes agree to machine precision.

2. **Stability needs the ball.**  Both roots of the per-coordinate
   transition lie strictly inside the unit circle iff

       beta > 0   and   rho + dt^2 beta < 1.

   The first condition is the one worth knowing.  At beta = 0 the
   characteristic polynomial factors as (lambda - 1)(lambda - rho): an
   exact unit root at every rho, because an unanchored position is a
   driftless integrator.  So the ball term is not a refinement of the
   model, it is what makes it stable at all.  The second condition is
   tight but narrow -- at 25 frames per second it puts rho below
   1 - 0.0016 beta, so a fitted rho of 1 is a result to report rather
   than wave through.

3. **The ball input does not break the decoupling.**  The drift D b_t is
   the same vector for every player, so in mode coordinates it lands
   entirely on the team-average mode and the nine contrast modes see no
   drift at all.  Under mean-field coupling the ball moves the team's
   centre and nothing about its shape, which is why the decoupled filter
   of Section 8.2 survives the addition of a known input.

Run:  .venv/bin/python scripts/check_ips_model.py
"""

from __future__ import annotations

import warnings

import numpy as np

# numpy 2.x on Apple's Accelerate BLAS raises spurious floating point flags
# in matmul, on finite well-conditioned input.  Not ours; see pyproject.toml.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

from lgssm.ips import MeanFieldIPS, switch_basis

N_PLAYERS = 10
FRAME_RATE = 25.0
DT = 1.0 / FRAME_RATE

I2 = np.eye(2)
Z2 = np.zeros((2, 2))

# A deliberately unremarkable set of values: attraction, a real ball pull,
# and velocity persistence just inside the stability boundary.
A_STRENGTH = -0.30
BETA = 0.80
RHO = 0.97

TOLERANCE = 1e-12


def structured_transition(rho: float, beta: float, A: np.ndarray,
                          dt: float = DT) -> np.ndarray:
    """The stacked transition, straight from the block form of (8.1).

    Each scalar ``A[i, j]`` contributes ``-dt A_ij`` to the block mapping
    player ``j``'s position into player ``i``'s velocity, and ``+dt A_ij``
    to the same place in player ``i``'s own block -- the two halves of
    the relative position ``X^i - X^j``.  Writing it out this way, rather
    than assembling it from a mask, is the point: the four entries are
    one number.
    """
    n = A.shape[0]
    M = np.zeros((4 * n, 4 * n))
    for i in range(n):
        total = A[i].sum() - A[i, i]          # sigma_i, the row sum off-diagonal
        M[4 * i:4 * i + 4, 4 * i:4 * i + 4] = np.block([
            [I2, dt * I2],
            [dt * (total - beta) * I2, rho * I2],
        ])
        for j in range(n):
            if i == j:
                continue
            M[4 * i:4 * i + 4, 4 * j:4 * j + 4] = np.block([
                [Z2, Z2],
                [-dt * A[i, j] * I2, Z2],
            ])
    return M


def mean_field_network(a: float, n_agents: int) -> np.ndarray:
    """``A_ij = a / N`` off the diagonal: the mean-field special case."""
    A = np.full((n_agents, n_agents), a / n_agents)
    np.fill_diagonal(A, 0.0)
    return A


def check_mean_field() -> float:
    """Claim 1: the plan's A and B reproduce the structured transition."""
    A_agent = np.block([[I2, DT * I2],
                        [DT * (A_STRENGTH - BETA) * I2, RHO * I2]])
    B_agent = np.block([[Z2, Z2],
                        [-DT * A_STRENGTH * I2, Z2]])

    model = MeanFieldIPS(
        A=A_agent, B=B_agent, Q=np.eye(4), H=np.hstack([I2, Z2]), R=np.eye(2),
        m0=np.zeros(4), P0=np.eye(4), n_agents=N_PLAYERS,
    )
    structured = structured_transition(
        RHO, BETA, mean_field_network(A_STRENGTH, N_PLAYERS))
    return float(np.abs(model.stacked().F - structured).max())


def stable(rho: float, beta: float) -> bool:
    """The predicted answer: both Schur conditions, not just the second."""
    return beta > 0.0 and rho + DT ** 2 * beta < 1.0


def check_stability() -> int:
    """Claim 2: the condition agrees with the spectral radius. Returns failures."""
    free = np.zeros((N_PLAYERS, N_PLAYERS))      # the baseline, u^i = 0
    failures = 0

    print(f"  {'rho':>8}  {'beta':>6}  {'rho+dt^2 beta':>14}"
          f"  {'max |lambda|':>13}  predicted  actual")
    for rho in (0.90, 0.95, 0.9980, 0.9984, 0.9990, 1.0, 1.02):
        for beta in (0.0, 0.5, 1.0, 5.0, 50.0):
            radius = float(np.abs(np.linalg.eigvals(
                structured_transition(rho, beta, free))).max())
            predicted, actual = stable(rho, beta), radius < 1.0
            if predicted != actual:
                failures += 1
            print(f"  {rho:>8.4f}  {beta:>6.1f}  {rho + DT ** 2 * beta:>14.5f}"
                  f"  {radius:>13.9f}"
                  f"  {'stable' if predicted else 'unstable':>9}"
                  f"  {'stable' if actual else 'unstable'}"
                  f"{'   <-- MISMATCH' if predicted != actual else ''}")
    return failures


def interaction_laplacian(A: np.ndarray) -> np.ndarray:
    """``L`` with ``sum_j A_ij (X^i - X^j) = (L X)_i``.

    ``L = diag(row sums) - A_off``.  Its rows sum to zero by construction,
    so it always has the eigenvalue 0 with eigenvector ``1`` -- the
    consensus mode, the same one the ball input lands on in claim 3.
    """
    off = A - np.diag(np.diag(A))
    return np.diag(off.sum(axis=1)) - off


def radius_from_modes(rho: float, beta: float, A: np.ndarray,
                      dt: float = DT) -> float:
    """Spectral radius from the 2x2 block of each Laplacian eigenvalue."""
    worst = 0.0
    for mu in np.linalg.eigvals(interaction_laplacian(A)):
        block = np.array([[1.0, dt], [dt * (mu - beta), rho]])
        worst = max(worst, float(np.abs(np.linalg.eigvals(block)).max()))
    return worst


def check_laplacian(n_draws: int = 4000, seed: int = 11) -> tuple:
    """Claim 4: with links, the spectrum is one 2x2 block per mode of L.

    The stacked transition is ``[[I, dt I], [dt (L - beta I), rho I]]``, so
    every eigenvalue of the full ``4N x 4N`` matrix comes from one
    eigenvalue of ``L``.  That is what makes ``beta > 0`` *necessary* for
    every network: ``L`` always has the eigenvalue 0, and its block is
    exactly the no-network case.
    """
    rng = np.random.default_rng(seed)
    worst_gap, disagreements, smallest = 0.0, 0, 0.0
    for _ in range(n_draws):
        n = int(rng.integers(3, 7))
        A = np.zeros((n, n))
        off = ~np.eye(n, dtype=bool)
        A[off] = (rng.uniform(-0.25, 0.10, size=off.sum())
                  * (rng.random(off.sum()) < 0.5))
        rho, beta = rng.uniform(0.5, 1.05), rng.uniform(-0.3, 1.5)
        full = float(np.abs(np.linalg.eigvals(
            structured_transition(rho, beta, A))).max())
        modes = radius_from_modes(rho, beta, A)
        worst_gap = max(worst_gap, abs(full - modes))
        disagreements += (modes < 1.0) != (full < 1.0)
        smallest = max(smallest, float(
            np.abs(np.linalg.eigvals(interaction_laplacian(A))).min()))
    return worst_gap, disagreements, smallest


def check_boundary() -> None:
    """Claim 2, at the edge: rho = 1 - dt^2 beta should sit exactly on it."""
    free = np.zeros((N_PLAYERS, N_PLAYERS))
    edge = 1.0 - DT ** 2            # the boundary at beta = 1
    print(f"  boundary at beta = 1:  rho < 1 - dt^2 = {edge:.6f}")
    for rho in (edge - 1e-4, edge, edge + 1e-4):
        radius = np.abs(np.linalg.eigvals(
            structured_transition(rho, 1.0, free))).max()
        print(f"    rho = {rho:.4f}   max |lambda| = {radius:.9f}")


def check_ball_input() -> tuple:
    """Claim 3: the drift lands on mode 0 and nowhere else."""
    rng = np.random.default_rng(0)
    ball = rng.standard_normal(2) * 20.0

    # D b_t: the same acceleration towards the ball for every player, so
    # the stacked drift is a constant vector tiled N times.
    per_player = np.concatenate([np.zeros(2), DT * BETA * ball])
    modes = switch_basis(np.tile(per_player, N_PLAYERS),
                         N_PLAYERS).reshape(N_PLAYERS, 4)

    expected = np.sqrt(N_PLAYERS) * per_player
    leakage = float(np.abs(modes[1:]).max())
    scaling = float(np.abs(modes[0] - expected).max())
    return leakage, scaling, modes[0], expected


def main() -> None:
    print(f"Section 8's model, N = {N_PLAYERS} players at {FRAME_RATE:g} fps "
          f"(dt = {DT:g})\n")

    print("1. mean-field A and B against the structured transition")
    gap = check_mean_field()
    print(f"   max |difference| = {gap:.3e}\n")

    print("2. stability: beta > 0 and rho + dt^2 beta < 1")
    failures = check_stability()
    print()
    check_boundary()
    print()

    print("3. the ball input in mode coordinates")
    leakage, scaling, mode_zero, expected = check_ball_input()
    print(f"   mode 0                       = {np.round(mode_zero, 6)}")
    print(f"   sqrt(N) x per-player drift   = {np.round(expected, 6)}")
    print(f"   contrast modes, max |entry|  = {leakage:.3e}")
    print()

    print("4. with links: one 2x2 block per eigenvalue of the Laplacian L")
    mode_gap, disagreements, smallest = check_laplacian()
    print(f"   max |radius(M) - radius from L's modes| = {mode_gap:.3e}")
    print(f"   disagreements about stability           = {disagreements}")
    print(f"   max |smallest eigenvalue of L|          = {smallest:.3e}"
          "   (0 = the consensus mode)")
    print()

    assert gap < TOLERANCE, "the plan's A and B do not give the structured M"
    assert failures == 0, f"{failures} stability predictions were wrong"
    assert leakage < TOLERANCE, "the contrast modes picked up ball drift"
    assert scaling < TOLERANCE, "mode 0 is not sqrt(N) times the per-player drift"
    assert mode_gap < 1e-10, "the Laplacian modes do not give M's spectrum"
    assert disagreements == 0, f"{disagreements} stability calls disagreed"
    assert smallest < 1e-10, "L has no zero eigenvalue, so no consensus mode"
    print("all four claims hold")


if __name__ == "__main__":
    main()
