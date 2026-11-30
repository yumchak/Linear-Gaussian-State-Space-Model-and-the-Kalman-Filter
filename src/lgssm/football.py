"""Reading football tracking data into an interacting particle system.

The application of Section 8: the agents are the players of one team,
each agent's state is position and velocity on the pitch, and the
measurement is the tracking system's reported position.  The mean-field
coupling says that a player's next velocity is pulled towards the team's
average -- a team moves up and down the pitch together, which is exactly
the kind of structure :mod:`lgssm.ips` exploits.

The format read here is Metrica Sports' sample data, games 1 and 2, which
are the two released as CSV (game 3 is FIFA EPTS XML and is not handled).
Nothing in this module downloads anything; it reads files already on
disk.  The Metrica repository states no licence and asks that the source
be acknowledged if the data is used publicly, so acknowledge it.

The file layout is three header rows and then the frames:

    row 1:  ,,,Home,,,,...                 team name in the fourth cell
    row 2:  ,,,11,,25,,...                 one jersey number per player
    row 3:  Period,Frame,Time [s],Player11,,Player25,,...,Ball,
    row 4+: 1,1,0.04,0.00082,0.48238,...

Each player occupies two columns, x then y, with the jersey number given
once in row 2.  The last two columns are the ball.  Coordinates are
normalised to the unit square with the origin at the top left, and the
pitch is 105 by 68 metres.

Two things the format does not tell you and this module works out rather
than assumes.  The frame rate is read off the time column instead of
being hard-coded, because the sample data does not state it.  And the
direction of play swaps at half time, so the second period is reflected
to put both halves in the same frame.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .ips import MeanFieldIPS

__all__ = [
    "Tracking",
    "read_tracking",
    "longest_complete_window",
    "tracking_ips",
    "PITCH",
]

# Metres, as the Metrica README states for both CSV games.
PITCH = (105.0, 68.0)


@dataclass(frozen=True)
class Tracking:
    """One team's tracking data, in metres, on a pitch centred at the origin.

    Attributes
    ----------
    team : str
        As named in the first header row.
    jerseys : list of str
        Shirt numbers, in column order.  A team sheet with substitutes is
        longer than eleven, and a substitute's columns are empty while
        they are off the pitch.
    positions : (T, n_players, 2) array
        Player positions in metres, x along the length of the pitch and y
        across it, origin at the centre spot.  ``nan`` where a player was
        not on the pitch.
    ball : (T, 2) array
        The ball, in the same frame, ``nan`` when it is not tracked.
    frames : (T,) int array
    times : (T,) array
        Seconds, as given in the file.
    periods : (T,) int array
    frame_rate : float
        Frames per second, inferred from ``times``.
    """

    team: str
    jerseys: List[str]
    positions: np.ndarray
    ball: np.ndarray
    frames: np.ndarray
    times: np.ndarray
    periods: np.ndarray
    frame_rate: float

    @property
    def n_players(self) -> int:
        return len(self.jerseys)

    @property
    def n_frames(self) -> int:
        return self.positions.shape[0]

    def on_pitch(self) -> np.ndarray:
        """``(T, n_players)`` boolean: was this player tracked this frame."""
        return ~np.isnan(self.positions).any(axis=2)


def _header_index(names: Sequence[str], wanted: str) -> int:
    """Find a leading column by name, since the order is not guaranteed."""
    for index, name in enumerate(names[:3]):
        if wanted in name.strip().lower():
            return index
    raise ValueError(
        f"no column matching {wanted!r} among the first three headers {names[:3]}"
    )


def _infer_frame_rate(times: np.ndarray) -> float:
    """Frames per second, from the commonest gap between timestamps.

    The median rather than the mean: a period break leaves one enormous
    gap, and that must not be allowed to set the rate.
    """
    if times.size < 2:
        raise ValueError("need at least two frames to infer a frame rate")
    gaps = np.diff(times)
    step = float(np.median(gaps[gaps > 0]))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("could not infer a frame rate from the time column")
    return 1.0 / step


def read_tracking(
    path, pitch: Tuple[float, float] = PITCH, single_direction: bool = True
) -> Tracking:
    """Read one Metrica CSV tracking file.

    Parameters
    ----------
    path : str or Path
        One of ``Sample_Game_N_RawTrackingData_Home_Team.csv`` or the away
        equivalent.
    pitch : (length, width)
        Metres.  The normalised coordinates are scaled by this and shifted
        so that the centre spot is the origin; y is flipped, so that the
        pitch is right-handed rather than screen-handed.
    single_direction : bool
        Reflect the second period so that the team attacks the same way
        throughout.  Without this a constant-velocity model sees every
        player teleport at half time.

    Returns
    -------
    Tracking
    """
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        try:
            first = next(reader)
            jersey_row = next(reader)
            names = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{path} has fewer than three header rows") from exc
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if len(first) < 4:
        raise ValueError(f"{path}: expected a team name in the fourth cell of row 1")
    team = first[3].strip()
    jerseys = [cell.strip() for cell in jersey_row if cell.strip()]

    n_players = len(jerseys)
    expected = 3 + 2 * n_players + 2
    if not rows:
        raise ValueError(f"{path}: no data rows")
    if len(rows[0]) != expected:
        raise ValueError(
            f"{path}: row of {len(rows[0])} columns does not match "
            f"{n_players} players (expected {expected}: three leading "
            "columns, two per player, and two for the ball)"
        )

    period_at = _header_index(names, "period")
    frame_at = _header_index(names, "frame")
    time_at = _header_index(names, "time")

    table = np.array([[np.nan if cell.strip() == "" else float(cell)
                       for cell in row] for row in rows], dtype=float)

    periods = table[:, period_at].astype(int)
    frames = table[:, frame_at].astype(int)
    times = table[:, time_at]

    positions = table[:, 3:3 + 2 * n_players].reshape(-1, n_players, 2)
    ball = table[:, 3 + 2 * n_players:]

    length, width = pitch
    scale = np.array([length, -width])          # y flipped: top-left origin
    offset = np.array([0.5, 0.5])
    positions = (positions - offset) * scale
    ball = (ball - offset) * scale

    if single_direction:
        # The teams change ends at the break, so everything from the
        # second period onwards is rotated by half a turn.
        flip = periods > periods.min()
        positions[flip] *= -1.0
        ball[flip] *= -1.0

    return Tracking(
        team=team, jerseys=jerseys, positions=positions, ball=ball,
        frames=frames, times=times, periods=periods,
        frame_rate=_infer_frame_rate(times),
    )


def longest_complete_window(
    tracking: Tracking, players: Optional[Sequence[int]] = None
) -> Tuple[int, int, List[int]]:
    """The longest run of frames in which the chosen players are all tracked.

    The decoupled filter needs every agent measured at every step -- a gap
    in one player breaks the symmetry the whole construction rests on --
    and a football file is full of gaps, because players are substituted
    and because tracking drops out.  Rather than impute anything, pick a
    stretch where the question does not arise.

    Parameters
    ----------
    tracking : Tracking
    players : sequence of int, optional
        Column indices to require.  The default is the eleven players with
        the most tracked frames, which for a starting side is the eleven
        who started.

    Returns
    -------
    (start, stop, players)
        A half-open frame range and the player indices it applies to.
    """
    present = tracking.on_pitch()
    if players is None:
        order = np.argsort(present.sum(axis=0))[::-1]
        players = sorted(int(i) for i in order[:11])
    players = list(players)
    if not players:
        raise ValueError("need at least one player")

    complete = present[:, players].all(axis=1)
    best_start = best_stop = run_start = 0
    for index, ok in enumerate(complete):
        if not ok:
            run_start = index + 1
            continue
        if index + 1 - run_start > best_stop - best_start:
            best_start, best_stop = run_start, index + 1
    if best_stop == best_start:
        raise ValueError("those players are never all on the pitch at once")
    return best_start, best_stop, players


def tracking_ips(
    n_agents: int,
    frame_rate: float,
    pull: float = 0.05,
    process_noise: float = 0.5,
    measurement_noise: float = 0.1,
) -> MeanFieldIPS:
    """A starting model for a tracked team: position and velocity per player.

    Each agent's state is ``(x, y, vx, vy)`` and only position is
    measured, so the velocity is inferred -- the same structure as the
    vehicle-tracking example of Section 2.5, one copy per player.  The
    coupling pulls each player's velocity towards the team's average
    velocity, which is the mean-field reading of a team moving up and
    down the pitch together.

    These are starting values, not estimates; ``fit_mean_field`` is what
    turns them into estimates.

    Parameters
    ----------
    n_agents : int
        Players tracked.
    frame_rate : float
        Frames per second, from :class:`Tracking`.
    pull : float
        Initial strength of the pull towards the group average velocity.
    process_noise : float
        Acceleration scale, in metres per second squared.
    measurement_noise : float
        Standard deviation of the reported position, in metres.
    """
    if frame_rate <= 0:
        raise ValueError("frame_rate must be positive")
    step = 1.0 / frame_rate
    identity = np.eye(2)

    # Constant velocity, as in equation (2.5).
    A = np.block([[identity, step * identity],
                  [np.zeros((2, 2)), identity]])
    # Coupling on the velocity only: position is not pulled anywhere, the
    # player has to travel there.
    B = np.zeros((4, 4))
    B[2:, 2:] = pull * identity

    # Random acceleration integrated over one frame: the usual
    # constant-acceleration process noise.
    accel = process_noise ** 2
    Q = accel * np.block([
        [step ** 3 / 3 * identity, step ** 2 / 2 * identity],
        [step ** 2 / 2 * identity, step * identity],
    ])

    H = np.hstack([identity, np.zeros((2, 2))])
    R = measurement_noise ** 2 * identity

    return MeanFieldIPS(
        A=A, B=B, Q=Q, H=H, R=R,
        m0=np.zeros(4),
        P0=np.diag([60.0 ** 2, 40.0 ** 2, 8.0 ** 2, 8.0 ** 2]),
        n_agents=n_agents,
    )
