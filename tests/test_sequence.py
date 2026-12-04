from __future__ import annotations

import pandas as pd
import pytest

from macaw.store.sequence import (
    EMPTY_STATE,
    SEQUENCE_COLUMNS,
    OVERLAP_STATE,
    export_state_sequence,
    floor_intervals,
    speaking_intervals,
    to_joint_sequence,
    to_state_sequence,
)


@pytest.fixture
def make_intervals():
    def build(rows, recording_id="rec1"):
        return pd.DataFrame(
            [
                {
                    "recording_id": recording_id,
                    "subject_id": subject,
                    "tier": tier,
                    "t_start": float(start),
                    "t_end": float(end),
                    "label": label,
                }
                for subject, tier, start, end, label in rows
            ]
        )

    return build


class TestSampling:
    def test_columns_and_step(self, make_intervals):
        frame = make_intervals([("parent", "act", 0.0, 2.0, "praise")])
        sequence = to_state_sequence(frame, step_s=1.0)
        assert list(sequence.columns) == list(SEQUENCE_COLUMNS)
        assert list(sequence["t"]) == [0.0, 1.0]
        assert set(sequence["state"]) == {"praise"}

    def test_a_gap_becomes_the_empty_state_not_a_missing_row(self, make_intervals):
        """A sequence with holes is not a sequence; recurrence analysis needs every step."""
        frame = make_intervals(
            [("parent", "act", 0.0, 1.0, "praise"), ("parent", "act", 3.0, 4.0, "directive")]
        )
        sequence = to_state_sequence(frame, step_s=1.0)
        assert list(sequence["state"]) == ["praise", EMPTY_STATE, EMPTY_STATE, "directive"]

    def test_the_cell_goes_to_whoever_covers_most_of_it(self, make_intervals):
        frame = make_intervals(
            [("parent", "act", 0.0, 0.3, "praise"), ("parent", "act", 0.3, 1.0, "directive")]
        )
        assert list(to_state_sequence(frame, step_s=1.0)["state"]) == ["directive"]

    def test_an_even_split_goes_alphabetically(self, make_intervals):
        frame = make_intervals(
            [("parent", "act", 0.0, 0.5, "zeta"), ("parent", "act", 0.5, 1.0, "alpha")]
        )
        assert list(to_state_sequence(frame, step_s=1.0)["state"]) == ["alpha"]

    def test_one_series_per_subject_and_tier(self, make_intervals):
        frame = make_intervals(
            [("parent", "act", 0.0, 1.0, "praise"), ("child", "act", 0.0, 1.0, "reply")]
        )
        sequence = to_state_sequence(frame, step_s=1.0)
        assert sorted(sequence["series"].unique()) == ["child|act", "parent|act"]

    def test_every_series_covers_the_same_grid(self, make_intervals):
        """Two sequences that do not line up cannot be compared to each other."""
        frame = make_intervals(
            [("parent", "act", 0.0, 1.0, "praise"), ("child", "act", 2.0, 3.0, "reply")]
        )
        sequence = to_state_sequence(frame, step_s=1.0)
        counts = sequence.groupby("series").size()
        assert set(counts) == {3}

    def test_an_explicit_window_wins_over_the_data(self, make_intervals):
        frame = make_intervals([("parent", "act", 1.0, 2.0, "praise")])
        sequence = to_state_sequence(frame, step_s=1.0, t_start=0.0, t_end=4.0)
        assert list(sequence["t"]) == [0.0, 1.0, 2.0, 3.0]
        assert sequence["state"].tolist() == [EMPTY_STATE, "praise", EMPTY_STATE, EMPTY_STATE]

    def test_the_speaker_can_be_the_state(self, make_intervals):
        """Turns resampled this way give the floor sequence, which is what the source is."""
        frame = make_intervals(
            [("parent", "turn", 0.0, 1.0, "x"), ("child", "turn", 1.0, 2.0, "x")]
        )
        sequence = to_state_sequence(
            frame, step_s=1.0, state_column="subject_id", series_columns=()
        )
        assert list(sequence["series"]) == ["all", "all"]
        assert list(sequence["state"]) == ["parent", "child"]

    def test_recordings_stay_apart(self, make_intervals):
        frame = pd.concat(
            [
                make_intervals([("parent", "act", 0.0, 1.0, "a")], recording_id="rec1"),
                make_intervals([("parent", "act", 0.0, 1.0, "b")], recording_id="rec2"),
            ],
            ignore_index=True,
        )
        sequence = to_state_sequence(frame, step_s=1.0)
        assert sorted(sequence["recording_id"].unique()) == ["rec1", "rec2"]

    def test_an_unlabelled_interval_is_dropped(self, make_intervals):
        frame = make_intervals([("parent", "act", 0.0, 1.0, None)])
        assert to_state_sequence(frame, step_s=1.0).empty

    def test_a_zero_width_interval_is_dropped(self, make_intervals):
        frame = make_intervals([("parent", "act", 1.0, 1.0, "praise")])
        assert to_state_sequence(frame, step_s=1.0).empty

    def test_an_empty_input_returns_an_empty_frame(self):
        sequence = to_state_sequence(pd.DataFrame(), step_s=1.0)
        assert sequence.empty
        assert list(sequence.columns) == list(SEQUENCE_COLUMNS)

    def test_a_non_positive_step_is_a_programming_error(self, make_intervals):
        with pytest.raises(ValueError):
            to_state_sequence(make_intervals([("parent", "act", 0.0, 1.0, "a")]), step_s=0.0)


class TestJointSequence:
    def test_two_series_concatenate_into_one_state(self, make_intervals):
        frame = make_intervals(
            [
                ("A", "floor", 0.0, 1.0, "A"),
                ("B", "floor", 0.0, 2.0, "B"),
                ("A", "floor", 2.0, 3.0, "A"),
            ]
        )
        joint = to_joint_sequence(to_state_sequence(frame, step_s=1.0))
        assert list(joint["state"]) == ["AB", f"{EMPTY_STATE}B", f"A{EMPTY_STATE}"]

    def test_the_series_order_is_the_same_at_every_step(self, make_intervals):
        frame = make_intervals(
            [("zeta", "f", 0.0, 2.0, "z"), ("alpha", "f", 1.0, 2.0, "a")]
        )
        joint = to_joint_sequence(to_state_sequence(frame, step_s=1.0))
        assert list(joint["state"]) == [f"{EMPTY_STATE}z", "az"]

    def test_a_separator_can_be_asked_for(self, make_intervals):
        frame = make_intervals([("A", "f", 0.0, 1.0, "A"), ("B", "f", 0.0, 1.0, "B")])
        joint = to_joint_sequence(to_state_sequence(frame, step_s=1.0), separator="-")
        assert list(joint["state"]) == ["A-B"]

    def test_an_empty_sequence_stays_empty(self):
        assert to_joint_sequence(pd.DataFrame()).empty


class TestExport:
    def test_csv_is_written_and_readable(self, make_intervals, tmp_path):
        sequence = to_state_sequence(make_intervals([("parent", "act", 0.0, 2.0, "a")]), step_s=1.0)
        path = export_state_sequence(sequence, tmp_path / "out" / "seq.csv")
        assert path.is_file()
        assert len(pd.read_csv(path)) == 2


def talk(rows):
    return pd.DataFrame(
        [{"recording_id": "rec1", "subject_id": who, "t_start": float(a), "t_end": float(b)} for who, a, b in rows]
    )


class TestTalk:
    def test_each_person_keeps_their_own_series_through_an_overlap(self):
        sequence = to_state_sequence(
            speaking_intervals(talk([("A", 0, 3), ("B", 2, 4)])), step_s=1.0, state_column="label",
            series_columns=("subject_id",), t_start=0.0, t_end=5.0,
        )
        states = sequence.pivot(index="t", columns="series", values="state")
        assert states["A"].tolist() == ["speaking"] * 3 + [EMPTY_STATE] * 2
        assert states["B"].tolist() == [EMPTY_STATE] * 2 + ["speaking"] * 2 + [EMPTY_STATE]

    def test_the_floor_names_the_overlap_instead_of_picking_someone(self):
        intervals = floor_intervals(talk([("A", 0, 3), ("B", 2, 4)]))
        assert list(zip(intervals.t_start, intervals.label)) == [(0.0, "A"), (2.0, OVERLAP_STATE), (3.0, "B")]
        sequence = to_state_sequence(intervals, step_s=1.0, state_column="label", series_columns=("series",),
                                     t_start=0.0, t_end=5.0)
        assert sequence.state.tolist() == ["A", "A", OVERLAP_STATE, "B", EMPTY_STATE]
        assert set(sequence.series) == {"floor"}

    def test_a_gap_between_turns_is_nobody(self):
        intervals = floor_intervals(talk([("A", 0, 1), ("B", 2, 3)]))
        assert intervals.label.tolist() == ["A", "B"]

    def test_no_turns_no_floor(self):
        assert floor_intervals(talk([])).empty


def test_each_recordings_annotations_are_sampled_over_its_own_analysed_part(make_intervals, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from macaw.cli import export
    from macaw.extractors import prep

    found = [("a", make_intervals([("p1", "act", 0.5, 1.5, "x")], "a")), ("b", make_intervals([("p1", "act", 100.0, 101.0, "y")], "b"))]
    monkeypatch.setattr(export, "_annotation_frames", lambda layout, ids: found)
    monkeypatch.setattr(export, "resolve_config", lambda path, recording_id=None: recording_id)
    windows = {"a": (0.0, 2.0), "b": (100.0, 3.0)}
    monkeypatch.setattr(prep, "load_prep", lambda config, rid: SimpleNamespace(cuts=[], t_origin_s=windows[rid][0], duration_s=windows[rid][1]))
    export._export_sequence("project.yaml", SimpleNamespace(recordings_dir=tmp_path, output_dir=tmp_path), ["a", "b"], 1.0, tmp_path / "s.csv")
    sequence = pd.read_csv(tmp_path / "s.csv")
    assert list(sequence.loc[sequence["recording_id"] == "a", "t"]) == [0.0, 1.0]
    assert list(sequence.loc[sequence["recording_id"] == "b", "t"]) == [100.0, 101.0, 102.0]


def test_a_recording_where_nobody_spoke_keeps_everyones_series():
    from macaw.cli.export import _with_silent_people
    from macaw.store.sequence import state_grid

    empty = to_state_sequence(pd.DataFrame(), step_s=1.0)
    filled = _with_silent_people(empty, ["p1", "p2"], "r", state_grid(10.0, 12.0, 1.0))
    assert len(filled) == 4 and set(filled["series"]) == {"p1", "p2"} and set(filled["state"]) == {EMPTY_STATE}
    assert list(filled.loc[filled["series"] == "p1", "t"]) == [10.0, 11.0]


def test_a_cell_mostly_cut_out_has_no_state():
    from macaw.store.sequence import to_joint_sequence, to_state_sequence

    talk = pd.DataFrame({"recording_id": "r", "subject_id": ["A", "B"], "t_start": [0.0, 0.0], "t_end": [6.0, 1.0], "label": "speaking"})
    sequence = to_state_sequence(talk, step_s=1.0, state_column="label", series_columns=("subject_id",), t_start=0.0, t_end=6.0, cuts=[(2.4, 4.0)])
    a = sequence[sequence["series"] == "A"]["state"]
    assert a.isna().tolist() == [False, False, True, True, False, False] and set(a.dropna()) == {"speaking"}
    joint = to_joint_sequence(sequence)["state"]
    assert joint[0] == "speakingspeaking" and pd.isna(joint[2]) and joint[4] == "speakingnone"
