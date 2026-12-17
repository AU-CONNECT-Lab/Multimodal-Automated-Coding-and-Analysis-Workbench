from __future__ import annotations

import wave
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from macaw.extractors.audio.content.asr import (
    ASRExtractor,
    BLEED_SCHEMA,
    FasterWhisperBackend,
    TRANSCRIPT_SCHEMA,
    WORD_SCHEMA,
    _concat,
    _keep_utterances,
    resolve_compute_type,
    within_track,
)
from macaw.store.schema import LONG_TABLE_SCHEMA, validate_frame


@pytest.mark.parametrize(
    "compute_type, device, expected",
    [
        ("float16", "cpu", "int8"),   # ctranslate2 refuses to load float16 on CPU
        ("float16", "cuda", "float16"),
        ("int8", "cpu", "int8"),
    ],
)
def test_compute_type_follows_the_device(compute_type, device, expected):
    assert resolve_compute_type(compute_type, device) == expected


class TestWordsFollowUtterances:
    @pytest.fixture
    def utterances(self):
        return pd.DataFrame(
            [
                {"subject_id": speaker, "utterance_index": index}
                for speaker, index in
                [("parent", 0), ("parent", 1), ("parent", 2), ("child", 0), ("child", 1)]
            ]
        )

    @pytest.fixture
    def words(self):
        return pd.DataFrame(
            [
                {"subject_id": speaker, "utterance_index": index, "word": f"{speaker}{index}"}
                for speaker, index in
                [("parent", 0), ("parent", 1), ("parent", 1), ("parent", 2), ("child", 0), ("child", 1)]
            ]
        )

    def test_dropped_utterances_take_their_words(self, utterances, words):
        kept = utterances.drop(index=[1, 3]).reset_index(drop=True)   # crosstalk removed these
        out = _keep_utterances(words, kept)
        assert sorted(out.word) == ["child1", "parent0", "parent2"]

    def test_indices_are_not_renumbered(self, utterances, words):
        """The two parquet files join on utterance_index, so gaps have to stay gaps."""
        kept = utterances.drop(index=[1, 3]).reset_index(drop=True)
        out = _keep_utterances(words, kept)
        assert sorted(zip(out.subject_id, out.utterance_index)) == [
            ("child", 1), ("parent", 0), ("parent", 2)
        ]

    def test_same_index_on_two_speakers_does_not_cross(self, utterances, words):
        out = _keep_utterances(words, utterances[utterances.subject_id == "child"])
        assert set(out.subject_id) == {"child"}

    def test_empty_words(self, utterances, words):
        assert len(_keep_utterances(words.iloc[:0], utterances)) == 0


class TestWithinTrack:
    def test_a_whole_session_transcript_is_cut_to_the_track(self):
        utterances = pd.DataFrame({"utterance_index": [0, 1, 2, 3], "t_start": [-2.0, 5.0, 9.0, 12.0], "t_end": [1.0, 6.0, 11.0, 13.0]})
        words = pd.DataFrame({"utterance_index": [0, 1, 2, 2, 3], "t_start": [-1.5, 5.0, 9.0, 10.5, 12.0], "t_end": [0.5, 6.0, 9.5, 11.0, 13.0]})
        kept, kept_words, outside = within_track(utterances, words, 10.0)
        assert outside.utterance_index.tolist() == [3]
        assert kept.utterance_index.tolist() == [0, 1, 2]
        assert kept.t_start.tolist() == [0.0, 5.0, 9.0] and kept.t_end.tolist() == [1.0, 6.0, 10.0]
        assert kept_words.t_start.tolist() == [0.0, 5.0, 9.0]

    def test_nothing_outside_changes_nothing(self):
        utterances = pd.DataFrame({"utterance_index": [0], "t_start": [1.0], "t_end": [2.0]})
        kept, words, outside = within_track(utterances, pd.DataFrame(), 10.0)
        assert outside.empty and kept.equals(utterances) and words.empty


class TestEmptyTranscript:
    def test_utterance_columns_survive(self):
        columns = _concat([], TRANSCRIPT_SCHEMA, drop={"n_words"}).columns
        assert list(columns) == [name for name in TRANSCRIPT_SCHEMA if name != "n_words"]

    def test_word_columns_survive(self):
        assert list(_concat([], WORD_SCHEMA).columns) == list(WORD_SCHEMA)


class TestOtherRecognisers:
    def test_columns_only_faster_whisper_gives_are_left_empty(self):
        from_csv = pd.DataFrame({"utterance_index": [0], "t_start": [1.0], "t_end": [2.0], "text": ["hi"],
                                 "confidence": [np.nan], "language": ["en"], "recording_id": ["r"], "subject_id": ["a"]})
        out = _concat([from_csv], TRANSCRIPT_SCHEMA, drop={"n_words"})
        assert list(out.columns) == [name for name in TRANSCRIPT_SCHEMA if name != "n_words"]
        assert out[["avg_logprob", "no_speech_prob"]].isna().all().all()

    def test_faster_whisper_is_handed_samples_not_a_path(self, tmp_path):
        """Its own decoder fails on newer PyAV, so the track is read here."""
        path = tmp_path / "track.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(np.zeros(16000, dtype="<i2").tobytes())
        seen = {}

        class Model:
            def transcribe(self, audio, **kwargs):
                seen["audio"] = audio
                return iter([]), SimpleNamespace(language="en")

        backend = FasterWhisperBackend("tiny", device="cpu")
        backend._model = Model()
        backend.transcribe(path, language="en", word_timestamps=True)
        assert isinstance(seen["audio"], np.ndarray) and seen["audio"].dtype == np.float32 and seen["audio"].size == 16000


class TestLongTableRows:
    @pytest.fixture
    def extractor(self):
        text = SimpleNamespace(asr_model="large-v3", language=None)
        return ASRExtractor(SimpleNamespace(text=text))

    @pytest.fixture
    def rows(self, extractor, make_recording, make_prep):
        transcript = pd.DataFrame(
            [
                {"subject_id": "parent", "t_start": 0.0, "t_end": 2.0, "n_words": 4, "confidence": 0.9},
                {"subject_id": "parent", "t_start": 5.0, "t_end": 9.0, "n_words": 8, "confidence": 0.7},
            ]
        )
        return extractor._rows(
            make_recording(["parent"]), transcript, make_prep(duration_s=120.0)
        )

    def test_schema(self, rows):
        validate_frame(rows, LONG_TABLE_SCHEMA, "long table")

    def test_manifest_and_rows_agree(self, extractor, rows):
        backend = SimpleNamespace(name="fake", version="0", model="m")
        assert {spec.name for spec in extractor._specs(backend)} == set(rows.feature)

    def test_utterance_rate(self, rows):
        rates = rows[rows.feature == "speech_rate_wps"].value
        assert list(rates) == pytest.approx([2.0, 2.0])

    def test_summaries(self, rows):
        def value(feature):
            return float(rows[rows.feature == feature].value.iloc[0])

        assert value("n_utterances") == pytest.approx(2.0)
        assert value("total_speech_s") == pytest.approx(6.0)
        assert value("speech_fraction") == pytest.approx(6.0 / 120.0)
        assert value("mean_utterance_s") == pytest.approx(3.0)

    def test_words_per_minute_counts_speaking_time_only(self, rows):
        """Not words per minute of the session: 12 words over 6 s of speech is 120."""
        assert float(rows[rows.feature == "words_per_minute"].value.iloc[0]) == pytest.approx(120.0)


class TestLowConfidence:
    """Each backend's confidence has its own scale, so the warning threshold is the backend's."""

    def warnings(self, low_confidence):
        extractor = ASRExtractor(SimpleNamespace(text=SimpleNamespace()))
        extractor._low_confidence = lambda: low_confidence
        recording = SimpleNamespace(recording_id="r", subjects=[SimpleNamespace(subject_id="parent")])
        prep = SimpleNamespace(cuts=[], t_origin_s=0.0, duration_s=60.0, tracks={"parent": "parent.wav"})
        utterances = pd.DataFrame([{"subject_id": "parent", "confidence": 0.41, "language": "en"}])
        return [warning.check for warning in extractor._quality_warnings(recording, utterances, prep)]

    def test_below_the_backends_threshold_warns(self):
        assert self.warnings(0.5) == ["asr_confidence"]

    def test_a_backend_without_a_measured_threshold_does_not(self):
        assert self.warnings(None) == []


class TestKeptRecords:
    """What the bleed checks and the track's edges leave out is kept with its numbers."""

    class Recogniser:
        def transcribe(self, path, *, language, word_timestamps):
            utterances = pd.DataFrame({
                "utterance_index": [0, 1, 2], "t_start": [1.0, 4.0, 30.0], "t_end": [2.0, 5.0, 31.0], "text": ["hi", "yes", "late"],
                "confidence": [0.9, 0.8, 0.7], "language": ["en"] * 3,
            })
            return utterances, pd.DataFrame(columns=["utterance_index", "t_start", "t_end", "word", "score"])

    def test_own_tracks_keep_every_check_and_what_lies_outside(self, monkeypatch):
        from macaw.extractors.audio.content import asr as asr_module

        class Diarizer:
            def attribute(self, segments, tracks, *, margin_db):
                return segments.assign(is_crosstalk=segments["utterance_index"] == 1, louder_on="child", louder_by_db=[-9.0, 8.0])

        monkeypatch.setattr(asr_module, "resolve_diarization", lambda recording, mode: Diarizer())
        text = SimpleNamespace(diarization="per_track", crosstalk_margin_db=6.0, language="en", word_timestamps=False)
        extractor = ASRExtractor(SimpleNamespace(text=text))
        recording = SimpleNamespace(recording_id="r", subjects=[SimpleNamespace(subject_id="parent")])
        prep = SimpleNamespace(duration_s=20.0, t_origin_s=0.0, tracks={"parent": "p.wav"}, track_path=lambda subject: f"{subject}.wav")
        warnings = []
        kept, _ = extractor._from_own_tracks(recording, prep, self.Recogniser(), warnings)
        assert kept["text"].tolist() == ["hi"]
        dropped = pd.concat(extractor._dropped, ignore_index=True)
        assert dropped[["text", "reason"]].values.tolist() == [["late", "outside track"], ["yes", "crosstalk"]]
        assert dropped.loc[1, "louder_by_db"] == 8.0 and dropped.loc[1, "louder_on"] == "child"
        checked = extractor._bleed_checks("r")
        assert list(checked.columns) == list(BLEED_SCHEMA)
        assert checked[["utterance_index", "louder_by_db"]].values.tolist() == [[0, -9.0], [1, 8.0]]
        assert checked["dropped_as"].fillna("").tolist() == ["", "crosstalk"]
        assert {warning.check for warning in warnings} == {"asr_outside_track", "asr_crosstalk"}

    def test_own_tracks_report_sentences_left_in_bare_words(self, monkeypatch):
        from macaw.extractors.audio.content import asr as asr_module

        class Recogniser(self.Recogniser):
            def transcribe(self, path, *, language, word_timestamps):
                utterances, words = super().transcribe(path, language=language, word_timestamps=word_timestamps)
                return utterances.assign(**{asr_module.BARE_WORDS: [False, True, False]}), words

        class Diarizer:
            def attribute(self, segments, tracks, *, margin_db):
                return segments.assign(is_crosstalk=False, louder_on=None, louder_by_db=np.nan)

        monkeypatch.setattr(asr_module, "resolve_diarization", lambda recording, mode: Diarizer())
        text = SimpleNamespace(diarization="per_track", crosstalk_margin_db=6.0, language="en", word_timestamps=True)
        extractor = ASRExtractor(SimpleNamespace(text=text))
        recording = SimpleNamespace(recording_id="r", subjects=[SimpleNamespace(subject_id="parent")])
        prep = SimpleNamespace(duration_s=20.0, t_origin_s=5.0, tracks={"parent": "p.wav"}, track_path=lambda subject: f"{subject}.wav")
        warnings = []
        kept, _ = extractor._from_own_tracks(recording, prep, Recogniser(), warnings)
        assert asr_module.BARE_WORDS not in kept.columns and kept["text"].tolist() == ["hi", "yes"]
        bare = [warning for warning in warnings if warning.check == "asr_bare_words"]
        assert [warning.subject_id for warning in bare] == ["parent"] and "1 of 2 sentence(s), the first at 9.0 s" in bare[0].message

    def test_the_room_check_joins_the_crosstalk_check(self):
        extractor = ASRExtractor(SimpleNamespace(text=SimpleNamespace()))
        extractor._crosstalk = [pd.DataFrame({"subject_id": ["parent"] * 2, "utterance_index": [0, 1], "t_start": [1.0, 4.0], "t_end": [2.0, 5.0],
                                              "louder_by_db": [-9.0, -7.0], "dropped_as": [None, None]})]
        extractor._room = [pd.DataFrame({"subject_id": ["parent"] * 2, "utterance_index": [0, 1], "room_voice": [None, "child"],
                                         "room_voice_share": [0.0, 0.9], "own_voice_share": [1.0, 0.1], "room": [False, True]})]
        checked = extractor._bleed_checks("r")
        assert checked[["room_voice", "dropped_as"]].fillna("").values.tolist() == [["", ""], ["child", "room bleed"]]
        assert checked["recording_id"].tolist() == ["r", "r"]
