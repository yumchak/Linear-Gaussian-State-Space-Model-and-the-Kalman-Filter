"""Tests for the football tracking loader.

No data file is downloaded or committed here.  The fixtures below are
written in the Metrica sample-data layout -- three header rows, the team
name in the fourth cell of the first, one jersey number per player in the
second, then frames of normalised coordinates with the ball last -- so
the parser is exercised against the format it claims to read rather than
against a file nobody can check in.

What that buys is real but limited: it proves the parser does what this
file says the format is.  The first load of a genuine Metrica file is
still the test that matters, and it has not been run.
"""

import numpy as np
import pytest

from lgssm import (
    PITCH,
    decoupled_filter,
    longest_complete_window,
    read_tracking,
    tracking_ips,
)


def write_file(path, rows, jerseys=("11", "25"), team="Home", names=None):
    """Write a Metrica-shaped CSV: three header rows, then ``rows``."""
    width = 3 + 2 * len(jerseys) + 2
    first = [""] * width
    first[3] = team
    jersey_row = [""] * width
    for player, number in enumerate(jerseys):
        jersey_row[3 + 2 * player] = number
    if names is None:
        names = ["Period", "Frame", "Time [s]"]
        for number in jerseys:
            names += [f"Player{number}", ""]
        names += ["Ball", ""]
    lines = [first, jersey_row, names] + [list(row) for row in rows]
    path.write_text("\n".join(",".join(str(cell) for cell in line)
                              for line in lines) + "\n")
    return path


def frame(period, index, time, *values):
    return [period, index, time, *values]


@pytest.fixture
def simple(tmp_path):
    rows = [
        frame(1, 1, 0.04, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5),
        frame(1, 2, 0.08, 1.0, 1.0, 0.25, 0.75, 0.5, 0.5),
        frame(1, 3, 0.12, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    ]
    return write_file(tmp_path / "Sample_Game_1_RawTrackingData_Home_Team.csv", rows)


def test_reads_the_team_jerseys_and_shapes(simple):
    tracking = read_tracking(simple)
    assert tracking.team == "Home"
    assert tracking.jerseys == ["11", "25"]
    assert tracking.n_players == 2
    assert tracking.n_frames == 3
    assert tracking.positions.shape == (3, 2, 2)
    assert tracking.ball.shape == (3, 2)
    assert list(tracking.frames) == [1, 2, 3]
    assert list(tracking.periods) == [1, 1, 1]


def test_centre_spot_is_the_origin_and_y_points_up(simple):
    """(0.5, 0.5) is the kick-off spot, and the file's y grows downwards."""
    tracking = read_tracking(simple)
    length, width = PITCH

    assert tracking.positions[0, 0] == pytest.approx([0.0, 0.0])
    # (1, 1) is the bottom right of the screen: far end, negative y.
    assert tracking.positions[1, 0] == pytest.approx([length / 2, -width / 2])
    # (0, 0) is the top left: near end, positive y.
    assert tracking.positions[0, 1] == pytest.approx([-length / 2, width / 2])


def test_frame_rate_comes_from_the_time_column(simple):
    assert read_tracking(simple).frame_rate == pytest.approx(25.0)


def test_half_time_gap_does_not_distort_the_frame_rate(tmp_path):
    """One enormous gap at the break must not drag the inferred rate down."""
    rows = [
        frame(1, 1, 0.04, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        frame(1, 2, 0.08, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        frame(2, 3, 900.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        frame(2, 4, 900.04, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    ]
    tracking = read_tracking(write_file(tmp_path / "t.csv", rows))
    assert tracking.frame_rate == pytest.approx(25.0)


def test_the_second_half_is_turned_round(tmp_path):
    rows = [
        frame(1, 1, 0.04, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5),
        frame(2, 2, 0.08, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5),
    ]
    path = write_file(tmp_path / "t.csv", rows)

    turned = read_tracking(path)
    assert turned.positions[1, 0] == pytest.approx(-turned.positions[0, 0])

    raw = read_tracking(path, single_direction=False)
    assert raw.positions[1, 0] == pytest.approx(raw.positions[0, 0])


def test_an_untracked_player_is_nan_and_counted_as_off(tmp_path):
    rows = [
        frame(1, 1, 0.04, 0.5, 0.5, "", "", 0.5, 0.5),
        frame(1, 2, 0.08, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    ]
    tracking = read_tracking(write_file(tmp_path / "t.csv", rows))
    assert np.isnan(tracking.positions[0, 1]).all()
    assert tracking.on_pitch().tolist() == [[True, False], [True, True]]


def test_too_few_header_rows_is_rejected(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b,c,Home\n1,2,3,4\n")
    with pytest.raises(ValueError, match="three header rows"):
        read_tracking(path)


def test_a_row_of_the_wrong_width_is_rejected(tmp_path):
    path = write_file(tmp_path / "t.csv",
                      [frame(1, 1, 0.04, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)])
    text = path.read_text().splitlines()
    text[-1] = text[-1] + ",0.5"
    path.write_text("\n".join(text) + "\n")
    with pytest.raises(ValueError, match="does not match"):
        read_tracking(path)


def test_leading_columns_are_found_by_name_not_position(tmp_path):
    """The three leading columns are not guaranteed in any order."""
    names = ["Frame", "Period", "Time [s]", "Player11", "", "Player25", "",
             "Ball", ""]
    rows = [[7, 1, 0.04, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [8, 1, 0.08, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]
    tracking = read_tracking(write_file(tmp_path / "t.csv", rows, names=names))
    assert list(tracking.frames) == [7, 8]
    assert list(tracking.periods) == [1, 1]


def test_a_single_frame_cannot_give_a_frame_rate(tmp_path):
    """Better to say so than to invent one."""
    rows = [frame(1, 1, 0.04, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)]
    with pytest.raises(ValueError, match="at least two frames"):
        read_tracking(write_file(tmp_path / "t.csv", rows))


# ---------------------------------------------------------------------------
# choosing a stretch the decoupled filter can actually take
# ---------------------------------------------------------------------------


def test_longest_complete_window_finds_the_longest_unbroken_run(tmp_path):
    on, off = (0.5, 0.5), ("", "")
    pattern = [on, off, on, on, on, off, on]
    rows = [frame(1, i + 1, 0.04 * (i + 1), 0.5, 0.5, *state, 0.5, 0.5)
            for i, state in enumerate(pattern)]
    tracking = read_tracking(write_file(tmp_path / "t.csv", rows))

    start, stop, players = longest_complete_window(tracking, players=[0, 1])
    assert (start, stop) == (2, 5)
    assert players == [0, 1]


def test_longest_complete_window_defaults_to_the_starting_eleven(tmp_path):
    """Twelve in the file, eleven on the pitch: the substitute is dropped."""
    jerseys = [str(n) for n in range(1, 13)]
    on_pitch = [0.5, 0.5] * 11
    rows = [
        frame(1, 1, 0.04, *on_pitch, "", "", 0.5, 0.5),
        frame(1, 2, 0.08, *on_pitch, "", "", 0.5, 0.5),
    ]
    tracking = read_tracking(
        write_file(tmp_path / "t.csv", rows, jerseys=jerseys)
    )
    start, stop, players = longest_complete_window(tracking)
    assert players == list(range(11))          # the substitute, index 11, is out
    assert (start, stop) == (0, 2)


def test_a_player_never_on_the_pitch_is_reported_not_guessed(tmp_path):
    rows = [
        frame(1, 1, 0.04, 0.5, 0.5, "", "", 0.5, 0.5),
        frame(1, 2, 0.08, 0.5, 0.5, "", "", 0.5, 0.5),
    ]
    tracking = read_tracking(write_file(tmp_path / "t.csv", rows))
    with pytest.raises(ValueError, match="never all on the pitch"):
        longest_complete_window(tracking, players=[0, 1])


# ---------------------------------------------------------------------------
# the model the data feeds
# ---------------------------------------------------------------------------


def test_tracking_ips_is_constant_velocity_coupled_through_the_average():
    model = tracking_ips(n_agents=11, frame_rate=25.0, pull=0.05)
    step = 1.0 / 25.0

    assert model.dim_x == 4 and model.dim_y == 2
    assert model.A[:2, 2:] == pytest.approx(step * np.eye(2))
    assert model.A[2:, :2] == pytest.approx(np.zeros((2, 2)))
    # The pull acts on velocity only: a player has to travel to catch up.
    assert model.B[:2] == pytest.approx(np.zeros((2, 4)))
    assert model.B[2:, 2:] == pytest.approx(0.05 * np.eye(2))
    assert model.H == pytest.approx(np.hstack([np.eye(2), np.zeros((2, 2))]))


def test_tracking_ips_rejects_a_nonsense_frame_rate():
    with pytest.raises(ValueError, match="frame_rate must be positive"):
        tracking_ips(n_agents=11, frame_rate=0.0)


def test_the_football_model_runs_through_the_decoupled_filter():
    """End to end on simulated data: eleven agents, position observed."""
    model = tracking_ips(n_agents=11, frame_rate=25.0)
    states, obs = model.simulate(50, np.random.default_rng(0))
    result = decoupled_filter(model, obs)

    assert result.agent_means().shape == (50, 11, 4)
    assert np.isfinite(result.loglik)
    # Position is measured, so it should be tracked far better than the
    # velocity that is not.
    error = result.agent_means() - states[1:]
    assert np.abs(error[..., :2]).mean() < np.abs(error[..., 2:]).mean()
