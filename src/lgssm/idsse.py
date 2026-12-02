"""Fortuna Düsseldorf's five home fixtures, from raw IDSSE XML to passages.

The data are the IDSSE release of synchronised DFL tracking and event data
(Bassek, Rein, Weber and Memmert, *Scientific Data* 12:195, 2025), CC BY
4.0, by permission of the DFL.  ``notebooks/chapter8_teammates.ipynb``
fetches them; this module turns them into the same arrays the simulation
produces, so that one estimator serves both.

What this has to get right
--------------------------
**Roles, not players.** A coefficient ``A[i, j]`` is only interpretable if
column ``j`` means the same thing in every match.  So the ten outfield
players are placed in ten fixed slots by their declared position, and a
frame counts only when all ten slots are filled exactly once.  That
handles substitutions for free -- a left-back replaced by a left-back
keeps the slot -- and refuses the frames where it cannot be done.

**Formations differ, and not every match can be used.**  Of the five
fixtures, three are the same 4-2-3-1; St Pauli is played with a back
three (``IVZ``, no ``LV``) and Kaiserslautern with two strikers and no
``ZO``.  Neither maps onto the same ten slots, and forcing them would put
a striker in the left-back's column.  :func:`prepare_passages` reports
zero eligible frames for those two rather than inventing a mapping, and
the audit table is where that shows up.

**Attacking direction.** Teams change ends at half time, so each half is
flipped if needed to put Düsseldorf's own goalkeeper at negative x.  The
ball is flipped with the players, never separately.

**No information from after a forecast.** Passages are maximal runs of
eligible frames; a gap ends a passage rather than being filled.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .teammates import Passage

__all__ = [
    "MATCHES",
    "SLOTS",
    "CODE_TO_SLOT",
    "TEAM",
    "NATIVE_RATE",
    "MatchData",
    "MatchAudit",
    "match_paths",
    "load_idsse_match",
    "prepare_passages",
]

#: The five home fixtures, newest-first in the dataset's own ordering.
MATCHES: Dict[str, str] = {
    "J03WPY": "1. FC Nürnberg",
    "J03WOH": "SSV Jahn Regensburg",
    "J03WQQ": "FC St. Pauli",
    "J03WOY": "F.C. Hansa Rostock",
    "J03WR9": "1. FC Kaiserslautern",
}

TEAM = "Fortuna Düsseldorf"
NATIVE_RATE = 25.0

#: The ten outfield slots, in column order.  Fixed for the whole study.
SLOTS: Tuple[str, ...] = (
    "LB", "LCB", "RCB", "RB", "LM", "CM", "RM", "LW", "ST", "RW",
)

#: DFL position codes to slots.  ``TW`` (goalkeeper) is deliberately absent:
#: the keeper is excluded, as the plan specifies.  Codes not listed make a
#: frame ineligible rather than being guessed at.
CODE_TO_SLOT: Dict[str, str] = {
    "LV": "LB",
    "IVL": "LCB",
    "IVR": "RCB",
    "RV": "RB",
    "DML": "LM",
    "DMR": "RM",
    "ZO": "CM",
    "OLM": "LW",
    "ORM": "RW",
    "STZ": "ST",
}


@dataclass
class MatchData:
    """One match, downsampled, direction-aligned and role-indexed.

    Attributes
    ----------
    match_id, opponent : str
    positions : (frames, 10, 2) array
        Düsseldorf's outfield players in slot order, metres, attacking
        towards +x.  ``nan`` where a slot was not filled.
    ball : (frames, 2) array
    eligible : (frames,) bool array
        Ball alive, possession known, all ten slots filled, ball tracked.
    in_possession : (frames,) bool array
    half : (frames,) int array
        1 or 2, so passages never straddle half time.
    frame_rate : float
        After downsampling.
    """

    match_id: str
    opponent: str
    positions: np.ndarray
    ball: np.ndarray
    eligible: np.ndarray
    in_possession: np.ndarray
    half: np.ndarray
    frame_rate: float
    native_rate: float
    slot_filled: np.ndarray          # (frames, 10) bool, for the audit
    occupant: np.ndarray             # (frames, 10) int, which player, -1 none

    @property
    def dt(self) -> float:
        return 1.0 / self.frame_rate


@dataclass
class MatchAudit:
    """One row per match: exactly which football the results describe."""

    match_id: str
    opponent: str
    native_rate: float
    frames: int
    live_minutes: float
    eligible_minutes: float
    passages: int
    forecast_times: int
    in_possession: int
    out_of_possession: int
    note: str = ""


def match_paths(match_id: str,
                data_dir: "pathlib.Path | str",
                ) -> Tuple[pathlib.Path, pathlib.Path]:
    """The positions and match-information files for one match id."""
    data_dir = pathlib.Path(data_dir)
    stem = f"DFL-COM-000002_DFL-MAT-{match_id}.xml"
    positions = data_dir / f"DFL_04_03_positions_raw_observed_{stem}"
    info = data_dir / f"DFL_02_01_matchinformation_{stem}"
    for path in (positions, info):
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} is missing from {data_dir}.  The notebook's "
                "download cell fetches it.")
    return positions, info


def _home_is_team(teamsheets) -> str:
    """Which of floodlight's 'Home'/'Away' keys is Düsseldorf."""
    for key in ("Home", "Away"):
        sheet = teamsheets[key].teamsheet
        if TEAM in set(sheet["team"].astype(str)):
            return key
    raise ValueError(f"{TEAM} appears in neither teamsheet")


def _slot_columns(sheet) -> Dict[str, List[int]]:
    """Slot name to the xID column indices of players declared for it."""
    columns: Dict[str, List[int]] = {slot: [] for slot in SLOTS}
    for _, row in sheet.iterrows():
        slot = CODE_TO_SLOT.get(str(row["position"]))
        if slot is not None:
            columns[slot].append(int(row["xID"]))
    return columns


def load_idsse_match(match_id: str, data_dir: pathlib.Path,
                     step: int = 5) -> MatchData:
    """Parse one match and reduce it to slot-indexed arrays at 5 Hz.

    ``step`` is the frame stride: the native rate is 25 Hz, so the default
    of 5 gives 5 Hz, one step of 0.2 s and a one-second forecast of five
    steps.  The native rate is read from the file rather than assumed, and
    a mismatch raises instead of silently rescaling time.
    """
    from floodlight.io.dfl import read_position_data_xml

    positions_path, info_path = match_paths(match_id, data_dir)
    xy, possession, ballstatus, teamsheets, _pitch = read_position_data_xml(
        str(positions_path), str(info_path))

    side = _home_is_team(teamsheets)
    sheet = teamsheets[side].teamsheet
    columns = _slot_columns(sheet)

    chunks: List[np.ndarray] = []
    ball_chunks: List[np.ndarray] = []
    alive_chunks: List[np.ndarray] = []
    poss_chunks: List[np.ndarray] = []
    half_chunks: List[np.ndarray] = []
    filled_chunks: List[np.ndarray] = []
    holder_chunks: List[np.ndarray] = []
    native: Optional[float] = None

    for number, segment in enumerate(("firstHalf", "secondHalf"), start=1):
        team_xy = xy[segment][side].xy
        ball_xy = xy[segment]["Ball"].xy[:, :2]
        rate = float(xy[segment][side].framerate)
        if native is None:
            native = rate
        if not np.isclose(rate, NATIVE_RATE):
            raise ValueError(
                f"{match_id} {segment} is at {rate} Hz, not {NATIVE_RATE} Hz; "
                "the 5 Hz grid and the five-step horizon assume 25 Hz")

        frames = team_xy.shape[0]
        # One column pair per slot.  Exactly one declared player for that
        # slot may be on the pitch at a time; more than one means the
        # lineup does not map onto the slots and the frame is dropped.
        slots = np.full((frames, len(SLOTS), 2), np.nan)
        filled = np.zeros((frames, len(SLOTS)), dtype=bool)
        holder = np.full((frames, len(SLOTS)), -1, dtype=int)
        for index, slot in enumerate(SLOTS):
            present = np.zeros(frames, dtype=int)
            for column in columns[slot]:
                pair = team_xy[:, 2 * column:2 * column + 2]
                here = ~np.isnan(pair).any(axis=1)
                present += here
                slots[here, index, :] = pair[here]
                holder[here, index] = column
            # Two players declared for one slot and both on the pitch:
            # ambiguous, so neither is used.
            slots[present != 1, index, :] = np.nan
            holder[present != 1, index] = -1
            filled[:, index] = present == 1

        alive = ballstatus[segment].code[:frames] == 1
        poss = possession[segment].code[:frames]
        is_home = side == "Home"
        mine = poss == (1 if is_home else 2)
        theirs = poss == (2 if is_home else 1)
        known = mine | theirs

        # Attacking direction: put our own goalkeeper behind us, at -x.
        keeper = [int(row["xID"]) for _, row in sheet.iterrows()
                  if str(row["position"]) == "TW"]
        keeper_x = np.concatenate(
            [team_xy[:, 2 * c][~np.isnan(team_xy[:, 2 * c])] for c in keeper]
        ) if keeper else np.array([-1.0])
        if keeper_x.size and keeper_x.mean() > 0.0:
            slots[:, :, 0] *= -1.0
            slots[:, :, 1] *= -1.0
            ball_xy = -ball_xy

        take = slice(None, None, step)
        chunks.append(slots[take])
        ball_chunks.append(ball_xy[:frames][take])
        alive_chunks.append((alive & known)[take])
        poss_chunks.append(mine[take])
        half_chunks.append(np.full(slots[take].shape[0], number))
        filled_chunks.append(filled[take])
        holder_chunks.append(holder[take])

    positions = np.concatenate(chunks)
    ball = np.concatenate(ball_chunks)
    slot_filled = np.concatenate(filled_chunks)
    occupant = np.concatenate(holder_chunks)
    eligible = (np.concatenate(alive_chunks)
                & slot_filled.all(axis=1)
                & ~np.isnan(positions).any(axis=(1, 2))
                & ~np.isnan(ball).any(axis=1))

    return MatchData(
        match_id=match_id,
        opponent=MATCHES.get(match_id, "?"),
        positions=positions,
        ball=ball,
        eligible=eligible,
        in_possession=np.concatenate(poss_chunks),
        half=np.concatenate(half_chunks),
        frame_rate=float(native) / step,
        native_rate=float(native),
        slot_filled=slot_filled,
        occupant=occupant,
    )


def _runs(flags: np.ndarray, boundary: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal runs of ``True`` in ``flags``, cut wherever ``boundary`` is set.

    ``boundary[i]`` means a passage may not continue *into* frame ``i``:
    half time, a slot changing hands, or a position jump no footballer
    could make.  The frame itself is still usable, as the start of the
    next passage.
    """
    spans: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for index in range(flags.size):
        if start is not None and (not flags[index] or boundary[index]):
            spans.append((start, index))
            start = index if flags[index] else None
        elif flags[index] and start is None:
            start = index
    if start is not None:
        spans.append((start, flags.size))
    return spans


def _boundaries(match: "MatchData", speed_gate: float
                ) -> Tuple[np.ndarray, int, int]:
    """Where a passage must be cut, and why.

    Three reasons.  Half time, because the teams change ends.  A slot
    changing hands, because a left-back replaced by another left-back
    keeps the slot but teleports: the position series is continuous in
    the column and discontinuous in reality.  And a step no player could
    take, which catches the tracking glitches that are not
    substitutions -- in these five fixtures the raw maximum step is over
    270 m/s, against a 99th percentile of 7.5 m/s.
    """
    frames = match.positions.shape[0]
    boundary = np.zeros(frames, dtype=bool)

    boundary[1:] |= match.half[1:] != match.half[:-1]
    boundary[1:] |= (match.occupant[1:] != match.occupant[:-1]).any(axis=1)
    handovers = int(((match.occupant[1:] != match.occupant[:-1]).any(axis=1)
                     & match.eligible[1:] & match.eligible[:-1]).sum())

    with np.errstate(invalid="ignore"):
        step = np.linalg.norm(np.diff(match.positions, axis=0), axis=2)
        fastest = np.nanmax(step, axis=1) * match.frame_rate
    jump = np.zeros(frames, dtype=bool)
    jump[1:] = np.nan_to_num(fastest, nan=0.0) > speed_gate
    # A jump across an ineligible stretch is not a glitch, just a gap.
    jump[1:] &= match.eligible[1:] & match.eligible[:-1]
    boundary |= jump

    return boundary, handovers, int(jump.sum())


def prepare_passages(match: MatchData, min_frames: int = 26,
                     max_frames: int = 150, warmup: int = 10,
                     horizon: int = 5, speed_gate: float = 12.0
                     ) -> Tuple[List[Passage], MatchAudit]:
    """Cut a match into passages, and report what was kept.

    A passage is a maximal run of eligible frames, cut at half time, at
    any slot changing hands, and at any step faster than ``speed_gate``
    metres per second -- 12 is above any human and far below the
    artefacts in the raw files.  Runs are then capped at ``max_frames``
    so one long stretch of play does not dominate the filter cost, and
    dropped below ``min_frames`` as too short to be worth a warm-up.

    ``warmup`` frames are excluded from scoring at the start of each
    passage, since the velocity prior needs a moment to settle, and the
    last ``horizon`` frames cannot be forecast origins because their
    endpoint one second later falls outside the passage.
    """
    boundary, handovers, jumps = _boundaries(match, speed_gate)
    spans = _runs(match.eligible, boundary)

    passages: List[Passage] = []
    origins = 0
    inside = 0
    outside = 0

    for start, stop in spans:
        for begin in range(start, stop, max_frames):
            end = min(begin + max_frames, stop)
            if end - begin < min_frames:
                continue
            passages.append(Passage(
                positions=match.positions[begin:end],
                ball=match.ball[begin:end],
                label=f"{match.match_id}:{begin}-{end}",
                possession="in" if match.in_possession[begin] else "out",
            ))
            for index in range(begin + warmup, end - horizon):
                origins += 1
                if match.in_possession[index]:
                    inside += 1
                else:
                    outside += 1

    minutes = 1.0 / match.frame_rate / 60.0
    note = ""
    if not passages:
        note = ("no frame maps onto the ten slots: this fixture's formation "
                "is not the 4-2-3-1 the slots are defined for")
    else:
        note = f"{handovers} slot handovers, {jumps} speed-gate cuts"

    audit = MatchAudit(
        match_id=match.match_id,
        opponent=match.opponent,
        native_rate=match.native_rate,
        frames=int(match.positions.shape[0]),
        live_minutes=float(match.positions.shape[0]) * minutes,
        eligible_minutes=float(match.eligible.sum()) * minutes,
        passages=len(passages),
        forecast_times=origins,
        in_possession=inside,
        out_of_possession=outside,
        note=note,
    )
    return passages, audit
