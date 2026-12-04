"""Time cut out of the analysis is missing, not silence: denominators, turns, series and segments leave it out."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from macaw.config.schema import CodingSection, TextSection, TurnsSection
from macaw.project.cuts import by_piece, cut_seconds, frames_kept, in_cuts, kept_seconds, kept_spans, piece_of
from macaw.store.schema import Scale

CUT = [[20.0, 30.0]]


def _values(rows, scale=Scale.RECORDING.value):
    rows = rows[rows["scale"] == scale]
    return {
        (row.feature, row.subject_id if isinstance(row.subject_id, str) else None, row.subject_id_b if isinstance(row.subject_id_b, str) else None): row.value
        for row in rows.itertuples()
    }


class TestKeptTime:
    def test_the_pieces_kept_leave_out_each_cut_clipped_to_the_span(self):
        cuts = [(5.0, 8.0), (2.0, 3.0), (30.0, 40.0)]
        assert kept_spans(cuts, 0.0, 35.0) == [(0.0, 2.0), (3.0, 5.0), (8.0, 30.0)]
        assert kept_seconds(cuts, 0.0, 35.0) == pytest.approx(26.0)
        assert cut_seconds(cuts, 4.0, 35.0) == pytest.approx(3.0 + 5.0)
        assert kept_seconds([], 1.5, 4.0) == 2.5

    def test_a_time_belongs_to_the_piece_after_the_cuts_that_ended_before_it(self):
        times = [1.0, 2.0, 2.5, 3.0, 9.0]
        assert list(in_cuts(times, [(2.0, 3.0)])) == [False, True, True, False, False]
        assert list(piece_of(times, [(2.0, 3.0), (5.0, 6.0)])) == [0, 0, 0, 1, 2]
        frame = pd.DataFrame({"t_start": times})
        assert [list(part["t_start"]) for part in by_piece(frame, [(2.0, 3.0)])] == [[1.0, 2.0, 2.5], [3.0, 9.0]]

    def test_a_frame_worked_out_a_hair_below_a_cut_s_edge_falls_where_its_frame_counts(self):
        from types import SimpleNamespace

        from macaw.project.cuts import frames_cut

        # 30 fps from 0.37 s: frame 900 is at 30.37 s, where the cut ends, and frame 600 at 20.37 s, where it starts
        item = SimpleNamespace(fps=30.0, offset_s=0.37, span_s=None)
        cuts = [(20.37, 30.37)]
        times = np.array([599, 600, 899, 900]) / 30.0 + 0.37
        hair = np.array([0.0, -1e-12, 0.0, -1e-12])
        assert list(in_cuts(times + hair, cuts)) == [False, True, True, False]
        assert list(piece_of(times + hair, cuts)) == [0, 0, 0, 1]
        assert frames_cut(item, 0.0, 60.0, cuts) == 300

    def test_frames_kept_leave_out_those_in_a_cut(self):
        video = SimpleNamespace(fps=10.0, offset_s=0.0, span_s=None)
        assert frames_kept(video, 0.0, 10.0, [(2.0, 3.5)]) == 100 - 15
        assert frames_kept(video, 0.0, 10.0) == 100


class TestTurns:
    def test_a_turn_does_not_reach_across_a_cut(self, make_transcript):
        from macaw.turns.segmentation import utterances_to_turns

        said = make_transcript([("A", 0.0, 1.0, "a"), ("A", 1.5, 2.0, "b")])
        assert len(utterances_to_turns(said, TurnsSection())) == 1
        assert len(utterances_to_turns(said, TurnsSection(), [(1.1, 1.4)])) == 2

    def test_a_gap_with_a_cut_in_it_is_no_joint_silence(self, make_transcript):
        from macaw.turns.segmentation import silences

        said = make_transcript([("A", 0.0, 1.0, "a"), ("B", 5.0, 6.0, "b"), ("A", 9.0, 10.0, "c")])
        assert len(silences(said, min_s=1.0)) == 2
        quiet = silences(said, min_s=1.0, cuts=[(2.0, 4.0)])
        assert list(zip(quiet["t_start"], quiet["t_end"])) == [(6.0, 9.0)]

    def test_the_floor_does_not_pass_across_a_cut(self, make_turns):
        from macaw.turns.transitions import transition_matrix, transitions_from

        turns = make_turns([("A", 0.0, 5.0), ("B", 5.5, 10.0), ("A", 31.0, 35.0), ("B", 34.5, 40.0)])
        every = transitions_from(turns, TurnsSection())
        kept = transitions_from(turns, TurnsSection(), CUT)
        assert len(every) == 3 and len(kept) == 2 and list(kept["transition_index"]) == [0, 1]
        assert not ((kept["prev_end"] < 20.0) & (kept["next_start"] > 30.0)).any()
        assert transition_matrix(turns, ["A", "B"], CUT).loc["B", "A"] == 0
        assert transition_matrix(turns, ["A", "B"]).loc["B", "A"] == 1

    def test_rates_and_shares_are_per_time_kept(self, make_turns, make_recording, make_prep):
        from macaw.turns.segmentation import TurnStructureExtractor, silences

        turns = make_turns([("A", 0.0, 5.0), ("B", 7.0, 10.0), ("A", 31.0, 35.0), ("B", 37.0, 40.0)])
        step = TurnStructureExtractor(SimpleNamespace(turns=TurnsSection(), text=TextSection()))
        recording = make_recording(["A", "B"])
        whole = _values(step._rows(recording, turns, silences(turns, min_s=1.0), make_prep(0.0, 60.0)))
        prep = make_prep(0.0, 60.0, CUT)
        kept = _values(step._rows(recording, turns, silences(turns, min_s=1.0, cuts=CUT), prep))
        assert whole[("turns_per_minute", "A", None)] == pytest.approx(2.0) and kept[("turns_per_minute", "A", None)] == pytest.approx(2 / (50 / 60))
        # the 21 s from 10 to 31 s is no silence once a cut lies in it, and the share is of the 50 s kept
        assert whole[("joint_silence_total_s", None, None)] == pytest.approx(2 + 21 + 2)
        assert kept[("joint_silence_total_s", None, None)] == pytest.approx(4.0)
        assert kept[("joint_silence_fraction", None, None)] == pytest.approx(4.0 / 50.0)

    def test_entropy_windows_lie_within_each_piece(self, make_turns, make_recording, make_prep):
        from macaw.turns.entropy import EntropyExtractor

        step = EntropyExtractor(SimpleNamespace(turns=TurnsSection(window_s=10.0, window_hop_s=10.0), text=TextSection()))
        assert step._window_edges(make_prep(0.0, 60.0, [[15.0, 22.0]])) == [(0.0, 10.0), (22.0, 32.0), (32.0, 42.0), (42.0, 52.0)]
        assert len(step._window_edges(make_prep(0.0, 60.0))) == 6

    def test_entropy_counts_no_pair_across_a_cut(self, make_turns, make_recording):
        from macaw.turns.entropy import EntropyExtractor
        from macaw.turns.transitions import transitions_from

        turns = make_turns([("A", 0.0, 5.0), ("B", 5.5, 10.0), ("A", 31.0, 35.0), ("B", 35.5, 40.0), ("A", 40.5, 45.0)])
        step = EntropyExtractor(SimpleNamespace(turns=TurnsSection(), text=TextSection()))
        recording = make_recording(["A", "B"])

        def pairs(cuts):
            warnings = step._sample_warnings(recording, turns, transitions_from(turns, TurnsSection(), cuts), (0.0, 60.0), "x", cuts)
            return next(w.message for w in warnings if w.check == "entropy_few_transitions").split(" turn pairs")[0]

        # B to A across the cut is no pair
        assert pairs(()) == "4" and pairs(CUT) == "3"

    def test_the_pace_of_turns_leaves_out_the_time_cut_out(self, make_turns):
        from macaw.turns.entropy import turn_pace

        turns = make_turns([("A", 0.0, 5.0), ("B", 5.5, 10.0), ("A", 31.0, 35.0), ("B", 35.5, 40.0), ("A", 40.5, 45.0)])
        # 5.5 s between the first two starts and 9.5 s over the last three, not the 40.5 s across the cut
        assert turn_pace(turns) == pytest.approx(40.5 / 4) and turn_pace(turns, CUT) == pytest.approx(15.0 / 3)

    def test_a_backchannel_needs_the_floor_back_within_the_piece(self, make_turns):
        from macaw.coding.layer_a import code_backchannels

        turns = make_turns([("A", 0.0, 5.0), ("B", 5.2, 5.6), ("A", 31.0, 35.0)]).assign(text=["so", "yeah", "then"])
        cfg = CodingSection(backchannel_lexicon=["yeah"])
        assert len(code_backchannels(turns, cfg)) == 1
        assert code_backchannels(turns, cfg, CUT).empty


class TestText:
    def test_speech_fraction_is_of_the_time_kept(self, make_transcript, make_recording, make_prep):
        from macaw.extractors.audio.content.asr import ASRExtractor

        said = make_transcript([("A", 0.0, 5.0, "one two")]).assign(confidence=0.9)
        step = ASRExtractor(SimpleNamespace(text=TextSection()))
        assert _values(step._rows(make_recording(["A"]), said, make_prep(0.0, 60.0)))[("speech_fraction", "A", None)] == pytest.approx(5 / 60)
        assert _values(step._rows(make_recording(["A"]), said, make_prep(0.0, 60.0, CUT)))[("speech_fraction", "A", None)] == pytest.approx(5 / 50)

    def test_lines_recognised_in_a_cut_are_left_out_and_kept_aside(self, make_transcript, make_recording, make_prep):
        from macaw.extractors.audio.content.asr import ASRExtractor

        said = make_transcript([("A", 1.0, 2.0, "kept"), ("A", 24.0, 26.0, "thanks for watching")]).assign(utterance_index=[0, 1])
        words = pd.DataFrame({"subject_id": ["A", "A", "A"], "utterance_index": [0, 1, 1], "t_start": [1.0, 24.0, 25.0], "t_end": [2.0, 25.0, 26.0]})
        step, warnings = ASRExtractor(SimpleNamespace(text=TextSection())), []
        step._dropped = []
        # the prepared tracks start 10 s into the recording, so the cut lies 10 to 20 s into them
        kept, kept_words = step._without_cuts(make_recording(["A"]), said, words, make_prep(10.0, 60.0, [[30.0, 40.0]]), warnings)
        assert list(kept["text"]) == ["kept"] and list(kept_words["utterance_index"]) == [0]
        assert step._dropped[0]["reason"].tolist() == ["cut out"] and warnings[0].check == "asr_cut_out"

    def test_a_line_crossing_a_cut_is_cut_at_its_edges_keeping_its_words_outside(self):
        from macaw.extractors.audio.content.asr import split_at_cuts

        lines = pd.DataFrame({
            "subject_id": ["A", "A", "B", "A"], "utterance_index": [0, 1, 0, 2],
            "t_start": [5.0, 15.0, 22.0, 40.0], "t_end": [7.0, 32.0, 25.0, 41.0],
            "text": ["before", "one two three four", "inside", "after"], "n_words": [1, 4, 1, 1],
        })
        words = pd.DataFrame({
            "subject_id": ["A", "A", "A", "A", "A", "B", "A"], "utterance_index": [0, 1, 1, 1, 1, 0, 2],
            "t_start": [5.0, 15.0, 18.0, 21.0, 30.0, 22.0, 40.0], "t_end": [6.0, 16.0, 19.0, 22.0, 31.0, 23.0, 41.0],
            "word": ["before", "one", "two", "three", "four", "inside", "after"],
        })
        kept, kept_words, gone, crossed = split_at_cuts(lines, words, CUT)
        # 15 to 32 s crosses the cut from 20 to 30 s: 15 to 20 s keeps one and two, 30 to 32 s keeps four
        assert kept[["subject_id", "utterance_index", "t_start", "t_end", "text", "n_words"]].values.tolist() == [
            ["A", 0, 5.0, 7.0, "before", 1], ["A", 1, 15.0, 20.0, "one two", 2], ["A", 3, 30.0, 32.0, "four", 1], ["A", 2, 40.0, 41.0, "after", 1],
        ]
        assert kept_words.groupby("utterance_index")["word"].apply(list).to_dict() == {0: ["before"], 1: ["one", "two"], 2: ["after"], 3: ["four"]}
        assert gone["text"].tolist() == ["inside"] and crossed["text"].tolist() == ["one two three four"]

    def test_questions_per_minute_are_per_minute_kept(self, make_transcript):
        from macaw.extractors.audio.content.features import TextFeatureExtractor

        said = make_transcript([("A", 0.0, 2.0, "Where is it?"), ("A", 3.0, 4.0, "Is it here?")])
        recording = SimpleNamespace(recording_id="r", entities=lambda: {})
        step = TextFeatureExtractor(SimpleNamespace(text=TextSection(exclude_words="none")))
        assert _values(step._summary(recording, said, (0.0, 60.0)))[("questions_per_minute", "A", None)] == pytest.approx(2.0)
        assert _values(step._summary(recording, said, (0.0, 60.0), CUT))[("questions_per_minute", "A", None)] == pytest.approx(2 / (50 / 60))

    def test_no_word_overlap_or_following_across_a_cut(self, make_turns):
        from macaw.extractors.audio.content.features import lexical_overlap, semantic_following

        turns = make_turns([("A", 0.0, 5.0), ("B", 31.0, 35.0)]).assign(text=["red ball", "red ball"])
        assert len(lexical_overlap(turns, frozenset())) == 1 and lexical_overlap(turns, frozenset(), CUT).empty
        vectors = np.array([[1.0, 0.0], [1.0, 0.0]])
        assert semantic_following(["A", "B"], vectors) == {("B", "A"): pytest.approx(1.0)}
        assert semantic_following(["A", "B"], vectors, piece_of([1.0, 31.0], CUT)) == {}


def test_prosody_counts_no_frame_cut_out(tmp_path, monkeypatch):
    from macaw.extractors.audio.prosody import frame as module  # noqa: F401

    rate, step_s = 16000, 0.01
    t = np.arange(4 * rate) / rate
    audio = 0.3 * np.sin(2 * np.pi * 200 * t)
    measured = pd.DataFrame({"t_start": np.arange(400) * step_s, "f0_hz": np.where(np.arange(400) < 200, 200.0, np.nan),
                             "intensity_db": 60.0, "voiced": 1.0})
    prep = SimpleNamespace(cuts=[[1.0, 2.0]], t_origin_s=0.0, duration_s=4.0, tracks={})
    config = SimpleNamespace(prosody=SimpleNamespace(frame_step_s=step_s, fallback_chain=["praat"], min_voiced_fraction=0.0))
    monkeypatch.setattr(module, "load_prep", lambda config, rid: prep)
    monkeypatch.setattr(module, "prosody_sources", lambda config, recording, prep: {"A": ("room.wav", None)})
    monkeypatch.setattr(module, "load_audio", lambda path: (audio, rate))
    monkeypatch.setattr(module, "f0_range", lambda cfg, subject: (75.0, 500.0))
    step = module.FrameProsodyExtractor(config)
    monkeypatch.setattr(step, "backend", lambda: SimpleNamespace(name="praat", version="1"))
    monkeypatch.setattr(step, "_contours", lambda *args: measured.copy())
    monkeypatch.setattr(step, "_specs", lambda backend: [])
    recording = SimpleNamespace(recording_id="r", subjects=[SimpleNamespace(subject_id="A")], entities=lambda: {})
    rows = step.run(recording, tmp_path).rows
    # 100 of the 300 frames kept carry pitch; none of the rows lies in the cut
    assert _values(rows)[("voiced_fraction", "A", None)] == pytest.approx(100 / 300)
    frames = rows[rows["scale"] == Scale.FRAME.value]
    assert not in_cuts(frames["t_start"], prep.cuts).any()


def test_a_segment_tells_how_much_of_it_was_cut_out_and_one_wholly_cut_is_left_out(monkeypatch, make_recording, tmp_path):
    from macaw.extractors import segments as module
    from macaw.extractors.prep import PrepInfo
    from macaw.project.segments import Segment

    prep = PrepInfo(recording_id="r", t_origin_s=0.0, duration_s=60.0, sample_rate=16000, cuts=[[20.0, 30.0]])
    monkeypatch.setattr(module, "segments_of", lambda config, rid: [Segment("a", 10.0, 40.0), Segment("b", 21.0, 29.0), Segment("c", 40.0, 50.0)])
    monkeypatch.setattr(module, "load_prep", lambda config, rid: prep)
    (tmp_path / module.PREP_INFO_NAME).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "layout_for", lambda config, create=False: SimpleNamespace(artifacts_dir=lambda rid, step: tmp_path))
    step = module.SegmentSummaryExtractor(SimpleNamespace())
    kept, warnings = step._inside(make_recording(["A"]))
    assert [segment.name for segment in kept] == ["a", "c"]
    notes = {warning.details["segment"]: warning for warning in warnings if warning.check == "segment_cut_out"}
    assert notes["a"].severity == "info" and "10.0 s of segment a's 30.0 s" in notes["a"].message and "20.0 s kept" in notes["a"].message
    assert notes["b"].severity == "warn" and "left out" in notes["b"].message and "c" not in notes


def test_a_thing_is_neither_in_nor_out_of_view_in_a_cut():
    from macaw.extractors.video.objects.position import _coverage

    times = np.arange(10) * 1.0
    seen = np.array([1, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=float)
    common = dict(recording_id="r", source="objects.position", entities={}, subject_id=None)
    whole = _values(_coverage(times, {"ball_cam_in_view": seen}, common, (0.0, 10.0)))
    kept = _values(_coverage(times, {"ball_cam_in_view": seen}, common, (0.0, 10.0), [(3.0, 6.0)]))
    assert whole[("ball_cam_in_view_share", None, None)] == pytest.approx(0.3) and whole[("ball_cam_longest_gap_s", None, None)] == 7.0
    # the three frames cut out count for neither, and the time out of view stops at the cut
    assert kept[("ball_cam_in_view_share", None, None)] == pytest.approx(3 / 7) and kept[("ball_cam_longest_gap_s", None, None)] == 2.0
