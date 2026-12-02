"""Tests for the IDSSE match preparation of Section 8.

The parsing itself needs the 1.7 GB of match XML, which is not in the
repository, so these tests cover the parts that decide what the study is
*about*: that the role slots are coherent, and that a passage is cut
wherever continuing it would be a lie -- half time, a slot changing
hands, or a step no footballer could take.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from lgssm.idsse import (
    CODE_TO_SLOT,
    MATCHES,
    SLOTS,
    MatchAudit,
    MatchData,
    match_paths,
    prepare_passages,
)
from lgssm.idsse import _boundaries, _runs
from lgssm.teammates import ROLES


# ---------------------------------------------------------------------------
# the slots
# ---------------------------------------------------------------------------


def test_slots_match_the_model_roles():
    """A column means the same thing in the loader and in the estimator."""
    assert SLOTS == ROLES


def test_every_code_maps_into_the_slots():
    assert set(CODE_TO_SLOT.values()) <= set(SLOTS)


def test_every_slot_has_a_code():
    assert set(CODE_TO_SLOT.values()) == set(SLOTS)


def test_the_mapping_is_one_to_one():
    """Two codes onto one slot would make a frame ambiguous, not richer."""
    values = list(CODE_TO_SLOT.values())
    assert len(values) == len(set(values))


def test_the_goalkeeper_is_excluded():
    assert "TW" not in CODE_TO_SLOT


def test_five_home_fixtures_are_named():
    assert len(MATCHES) == 5
    assert all(len(key) == 6 for key in MATCHES)


def test_missing_files_say_where_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="download cell"):
        match_paths("J03WPY", tmp_path)


# ---------------------------------------------------------------------------
# cutting passages
# ---------------------------------------------------------------------------


def test_runs_finds_maximal_stretches():
    flags = np.array([0, 1, 1, 1, 0, 0, 1, 1], dtype=bool)
    assert _runs(flags, np.zeros(8, dtype=bool)) == [(1, 4), (6, 8)]


def test_a_boundary_splits_a_run_without_losing_the_frame():
    flags = np.ones(6, dtype=bool)
    boundary = np.zeros(6, dtype=bool)
    boundary[3] = True
    assert _runs(flags, boundary) == [(0, 3), (3, 6)]


def test_runs_handles_the_empty_and_the_full_case():
    assert _runs(np.zeros(4, dtype=bool), np.zeros(4, dtype=bool)) == []
    assert _runs(np.ones(4, dtype=bool), np.zeros(4, dtype=bool)) == [(0, 4)]


def _match(frames=60, players=10, half_at=None, handover_at=None,
           jump_at=None, rate=5.0):
    """A synthetic MatchData: everyone walking slowly in a line."""
    positions = np.zeros((frames, players, 2))
    positions[:, :, 0] = np.arange(frames)[:, None] * 0.2     # 1 m/s
    positions[:, :, 1] = np.arange(players)[None, :] * 5.0
    ball = np.zeros((frames, 2))
    half = np.ones(frames, dtype=int)
    if half_at is not None:
        half[half_at:] = 2
    occupant = np.tile(np.arange(players)[None, :], (frames, 1))
    if handover_at is not None:
        occupant[handover_at:, 0] = players + 1
    if jump_at is not None:
        positions[jump_at:, 3, 0] += 40.0        # 200 m/s at 5 Hz
    return MatchData(
        match_id="TEST", opponent="nobody", positions=positions, ball=ball,
        eligible=np.ones(frames, dtype=bool),
        in_possession=np.ones(frames, dtype=bool), half=half,
        frame_rate=rate, native_rate=25.0,
        slot_filled=np.ones((frames, players), dtype=bool), occupant=occupant,
    )


def test_half_time_splits_a_passage():
    boundary, _, _ = _boundaries(_match(half_at=30), speed_gate=12.0)
    assert boundary[30]
    assert not boundary[29]


def test_a_slot_changing_hands_splits_a_passage():
    """A left-back replaced by a left-back keeps the column, not the player."""
    boundary, handovers, _ = _boundaries(_match(handover_at=20),
                                         speed_gate=12.0)
    assert boundary[20]
    assert handovers == 1


def test_an_impossible_step_splits_a_passage():
    boundary, _, jumps = _boundaries(_match(jump_at=40), speed_gate=12.0)
    assert boundary[40]
    assert jumps == 1


def test_a_plausible_sprint_does_not_split_a_passage():
    boundary, _, jumps = _boundaries(_match(), speed_gate=12.0)
    assert not boundary.any()
    assert jumps == 0


def test_passages_respect_the_length_bounds():
    passages, audit = prepare_passages(_match(frames=400), min_frames=26,
                                       max_frames=150, warmup=10, horizon=5)
    assert all(26 <= p.n_frames <= 150 for p in passages)
    assert audit.passages == len(passages)


def test_a_short_run_is_dropped():
    passages, audit = prepare_passages(_match(frames=20), min_frames=26)
    assert passages == []
    assert audit.passages == 0


def test_forecast_times_exclude_the_warmup_and_the_horizon():
    passages, audit = prepare_passages(_match(frames=60), min_frames=26,
                                       max_frames=150, warmup=10, horizon=5)
    assert len(passages) == 1
    assert audit.forecast_times == 60 - 10 - 5
    assert audit.in_possession + audit.out_of_possession == audit.forecast_times


def test_a_passage_never_straddles_half_time():
    passages, _ = prepare_passages(_match(frames=120, half_at=55),
                                   min_frames=26, max_frames=150)
    assert len(passages) == 2
    assert [p.n_frames for p in passages] == [55, 65]


def test_an_unusable_formation_is_reported_not_hidden():
    match = _match(frames=100)
    match.eligible[:] = False
    passages, audit = prepare_passages(match)
    assert passages == []
    assert "formation" in audit.note


def test_the_audit_names_the_cuts_it_made():
    passages, audit = prepare_passages(_match(frames=200, jump_at=100))
    assert passages
    assert "speed-gate" in audit.note


def test_match_paths_accepts_a_plain_string(tmp_path):
    """Scripts pass "data/idsse"; a str should not be a TypeError."""
    with pytest.raises(FileNotFoundError):
        match_paths("J03WPY", str(tmp_path))
