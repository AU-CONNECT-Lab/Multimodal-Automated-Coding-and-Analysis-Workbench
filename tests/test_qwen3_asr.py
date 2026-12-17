from __future__ import annotations

import sys
import wave
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from macaw.config.schema import TextSection
from macaw.extractors.audio.content import asr as asr_module
from macaw.extractors.audio.content.asr import ASRExtractor, Qwen3ASRBackend, joined_stretches, sentences_of, track_language

ALIGNER_NAMES = "transformers.models.qwen3_asr.processing_qwen3_asr"


class TestPieces:
    def test_stretches_join_while_the_piece_stays_short_enough(self):
        assert joined_stretches([(0.0, 4.0), (6.0, 12.0), (20.0, 31.0), (33.0, 40.0)], 30.0) == [(0.0, 12.0), (20.0, 40.0)]

    def test_a_long_stretch_stands_alone(self):
        assert joined_stretches([(0.0, 5.0), (6.0, 36.0)], 30.0) == [(0.0, 5.0), (6.0, 36.0)]

    def test_no_speech_no_pieces(self):
        assert joined_stretches([]) == []


def word(text, start):
    return {"t_start": start, "t_end": start + 0.3, "word": text}


class TestSentences:
    def count(self, text):
        return len(text.split())

    def test_each_sentence_takes_its_own_words(self):
        words = [word("Hi", 0.0), word("there", 0.4), word("How", 2.0), word("are", 2.3), word("you", 2.6)]
        parts = sentences_of("Hi there. How are you?", words, self.count)
        assert [(text, [w["word"] for w in own]) for text, own in parts] == [("Hi there.", ["Hi", "there"]), ("How are you?", ["How", "are", "you"])]

    def test_words_that_do_not_add_up_keep_the_piece_whole(self):
        words = [word("Hi", 0.0), word("there", 0.4)]
        assert sentences_of("Hi there. Yes.", words, self.count) == [("Hi there. Yes.", words)]

    def test_full_width_marks_end_sentences_without_a_space(self):
        def characters(text):
            return len([c for c in text if c not in "。？！ "])

        words = [word(c, i * 0.3) for i, c in enumerate("你好今天怎样")]
        parts = sentences_of("你好。今天怎样？", words, characters)
        assert [(text, len(own)) for text, own in parts] == [("你好。", 2), ("今天怎样？", 4)]

    def test_marks_and_closing_quotes_stay_with_the_sentence_they_end(self):
        def characters(text):
            return len([c for c in text if c.isalpha()])

        words = [word(c, i * 0.3) for i, c in enumerate("本当うそ")]
        parts = sentences_of("本当？！うそ。", words, characters)
        assert [(text, len(own)) for text, own in parts] == [("本当？！", 2), ("うそ。", 2)]
        words = [word(c, i * 0.3) for i, c in enumerate("说好然后")]
        parts = sentences_of("说“好。”然后。", words, characters)
        assert [text for text, _ in parts] == ["说“好。”", "然后。"]
        words = [word(w, i * 0.3) for i, w in enumerate("He said Stop Then left".split())]
        parts = sentences_of('He said "Stop." Then left.', words, self.count)
        assert [text for text, _ in parts] == ['He said "Stop."', "Then left."]


def test_the_aligner_splits_words_by_the_language_name(monkeypatch):
    monkeypatch.setitem(sys.modules, ALIGNER_NAMES, SimpleNamespace(LANGUAGE_CODE_TO_NAME={"ko": "Korean", "en": "English"}))
    asked = []
    processor = SimpleNamespace(split_words_for_alignment=lambda text, language: asked.append(language) or text.split())
    assert asr_module.word_counter(processor, "ko")("an nyeong") == 2
    asr_module.word_counter(processor, "xx")("a")
    assert asked == ["Korean", "xx"]


def test_the_speech_detector_version_is_in_the_key(monkeypatch):
    monkeypatch.setattr(asr_module, "distribution_version", lambda name: {"transformers": "5.2", "faster-whisper": "1.2.1"}[name])
    assert Qwen3ASRBackend(None, device="cpu").key_version() == "5.2; faster-whisper 1.2.1"


class TestTranscribe:
    @pytest.fixture
    def track(self, tmp_path):
        path = tmp_path / "track.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(np.zeros(16000 * 40, dtype="<i2").tobytes())
        return path

    def test_pieces_become_sentences_with_their_word_times(self, track, monkeypatch):
        monkeypatch.setitem(sys.modules, ALIGNER_NAMES, SimpleNamespace(LANGUAGE_CODE_TO_NAME={"en": "English"}))
        monkeypatch.setattr(asr_module, "speech_pieces", lambda samples, joined=True: [(1.0, 5.0), (20.0, 26.0)])
        backend = Qwen3ASRBackend(None, device="cpu")
        monkeypatch.setattr(backend, "_recognise", lambda samples, pieces, language: [("Hello there. Fine.", "en"), ("Bye.", "en")])
        monkeypatch.setattr(backend, "_align", lambda samples, pieces, heard, name: [
            [word("Hello", 1.2), word("there", 1.6), word("Fine", 3.0)], [word("Bye", 21.0)]])
        backend._aligner = (SimpleNamespace(split_words_for_alignment=lambda text, language: text.replace(".", "").split()), None)
        lines, words = backend.transcribe(track, language="en", word_timestamps=True)
        assert lines["text"].tolist() == ["Hello there.", "Fine.", "Bye."]
        assert lines["t_start"].tolist() == [1.2, 3.0, 21.0] and lines["language"].tolist() == ["en"] * 3
        assert words.groupby("utterance_index")["word"].apply(list).tolist() == [["Hello", "there."], ["Fine."], ["Bye."]]

    def test_a_question_split_between_two_voices_keeps_its_marks(self, track, monkeypatch):
        monkeypatch.setitem(sys.modules, ALIGNER_NAMES, SimpleNamespace(LANGUAGE_CODE_TO_NAME={"en": "English"}))
        monkeypatch.setattr(asr_module, "speech_pieces", lambda samples, joined=True: [(1.0, 5.0)])
        backend = Qwen3ASRBackend(None, device="cpu")
        monkeypatch.setattr(backend, "_recognise", lambda samples, pieces, language: [("Okay, ready? Yes!", "en")])
        monkeypatch.setattr(backend, "_align", lambda samples, pieces, heard, name: [
            [word("Okay", 1.0), word("ready", 1.4), word("Yes", 3.0)]])
        backend._aligner = (SimpleNamespace(split_words_for_alignment=lambda text, language: text.split()), None)
        lines, words = backend.transcribe(track, language="en", word_timestamps=True)
        turns = pd.DataFrame({"t_start": [0.5, 1.2], "t_end": [1.2, 4.0], "label": ["A", "B"]})
        split, _, _ = asr_module.split_by_voice(lines, words, turns, {"A": "A", "B": "B"})
        assert split[["subject_id", "text"]].values.tolist() == [["A", "Okay,"], ["B", "ready?"], ["B", "Yes!"]]
        # the line of each voice says which of the recogniser's sentences it was cut from
        assert split["shared_index"].tolist() == [0, 0, 1]

    def test_sentences_whose_words_cannot_be_written_as_heard_are_marked(self, track, monkeypatch):
        monkeypatch.setitem(sys.modules, ALIGNER_NAMES, SimpleNamespace(LANGUAGE_CODE_TO_NAME={"en": "English"}))
        monkeypatch.setattr(asr_module, "speech_pieces", lambda samples, joined=True: [(1.0, 5.0)])
        backend = Qwen3ASRBackend(None, device="cpu")
        monkeypatch.setattr(backend, "_recognise", lambda samples, pieces, language: [("Ready? Okay then.", "en")])
        # the aligner changed a word of the second sentence, so its words cannot be put back into it
        monkeypatch.setattr(backend, "_align", lambda samples, pieces, heard, name: [[word("Ready", 1.0), word("OK", 2.0), word("then", 2.4)]])
        backend._aligner = (SimpleNamespace(split_words_for_alignment=lambda text, language: text.split()), None)
        lines, words = backend.transcribe(track, language="en", word_timestamps=True)
        assert lines[["text", asr_module.BARE_WORDS]].values.tolist() == [["Ready?", False], ["Okay then.", True]]
        assert words["word"].tolist() == ["Ready?", "OK", "then"]

    def test_without_word_times_each_stretch_of_speech_is_one_line(self, track, monkeypatch):
        stretches = [(1.0, 2.0), (25.0, 28.0)]
        monkeypatch.setattr(asr_module, "speech_pieces", lambda samples, joined=True: asr_module.joined_stretches(stretches) if joined else stretches)
        backend = Qwen3ASRBackend(None, device="cpu")
        monkeypatch.setattr(backend, "_recognise", lambda samples, pieces, language: [("Hello there.", "en"), ("Fine.", "en")][:len(pieces)])
        lines, words = backend.transcribe(track, language=None, word_timestamps=False)
        # the 23 s of silence between them is no part of either line
        assert lines[["t_start", "t_end", "text"]].values.tolist() == [[1.0, 2.0, "Hello there."], [25.0, 28.0, "Fine."]] and words.empty

    def test_silence_gives_empty_tables(self, track, monkeypatch):
        monkeypatch.setattr(asr_module, "speech_pieces", lambda samples, joined=True: [])
        lines, words = Qwen3ASRBackend(None, device="cpu").transcribe(track, language="en", word_timestamps=True)
        assert lines.empty and words.empty and "utterance_index" in lines.columns


class TestWordsAsWritten:
    def forms(self, text, *aligned):
        return [w["word"] for w in asr_module.words_as_written(text, [word(w, 0.0) for w in aligned])]

    def test_marks_go_to_the_word_they_follow_and_an_opening_quote_to_the_next(self):
        assert self.forms('¿Qué? "Stop," he said - no.', "Qué", "Stop", "he", "said", "no") == ["¿Qué?", '"Stop,"', "he", "said -", "no."]

    def test_marks_inside_a_word_are_kept(self):
        assert self.forms("A well-known U.S. city, isn’t it?", "A", "wellknown", "US", "city", "isnt", "it") == [
            "A", "well-known", "U.S.", "city,", "isn’t", "it?"]

    def test_without_spaces_an_opening_bracket_starts_the_next_word(self):
        assert self.forms("他说：「你好」。", "他", "说", "你", "好") == ["他", "说：", "「你", "好」。"]

    def test_words_the_text_does_not_hold_in_order_stay_as_the_aligner_gave_them(self):
        assert self.forms("Hello there.", "there", "Hello") == ["there", "Hello"]
        assert self.forms("Hello there friend.", "Hello", "there") == ["Hello", "there"]

    def test_words_spell_their_sentence_only_with_every_mark(self):
        assert asr_module.spells("Well — said “hi”.", [word("Well —", 0.0), word("said", 0.0), word("“hi”.", 0.0)])
        assert not asr_module.spells("Hello there.", [word("Hello", 0.0), word("there", 0.0)])


class TestBareWordsWarning:
    def test_counts_the_marked_sentences_and_gives_the_first_on_the_recording_clock(self):
        utterances = pd.DataFrame({"t_start": [1.0, 4.0, 2.5], "text": ["a.", "b?", "c."], asr_module.BARE_WORDS: [False, True, True]})
        kept, warnings = asr_module.bare_words_warnings(utterances, "r", "parent", 10.0)
        assert asr_module.BARE_WORDS not in kept and kept["text"].tolist() == ["a.", "b?", "c."]
        assert [(w.check, w.subject_id, w.severity) for w in warnings] == [("asr_bare_words", "parent", "warn")]
        assert "2 of 3 sentence(s), the first at 12.5 s" in warnings[0].message

    def test_nothing_marked_or_no_mark_at_all_says_nothing(self):
        utterances = pd.DataFrame({"t_start": [1.0], "text": ["a."]})
        assert asr_module.bare_words_warnings(utterances.assign(**{asr_module.BARE_WORDS: [False]}), "r", None, 0.0)[1] == []
        kept, warnings = asr_module.bare_words_warnings(utterances, "r", None, 0.0)
        assert warnings == [] and kept is utterances


class TestTrackLanguage:
    @pytest.fixture
    def backend(self, monkeypatch):
        backend = Qwen3ASRBackend(None, device="cpu")
        monkeypatch.setattr(backend, "_known_languages", lambda: {"en", "hi", "nl"})
        return backend

    def test_the_language_of_most_speech_wins(self):
        pieces = [(0.0, 20.0), (20.0, 45.0), (50.0, 60.0)]
        assert track_language(pieces, [("a", "en"), ("b", "nl"), ("c", "en")]) == "en"
        assert track_language(pieces, [("a", "en"), ("", "nl"), ("c", "nl")]) == "en"
        assert track_language(pieces, [("", "en")] * 3) is None

    def test_pieces_heard_as_another_language_are_heard_again_in_the_tracks(self, backend, monkeypatch):
        calls = []

        def heard(samples, pieces, indices, language):
            calls.append((indices, language))
            return [("Hello. Morning.", "en"), ("जी।", "hi"), ("", "nl"), ("Fine.", "en")] if language is None else [("Yes.", "en")]

        monkeypatch.setattr(backend, "_heard", heard)
        pieces = [(0.0, 20.0), (21.0, 22.0), (23.0, 24.0), (30.0, 40.0)]
        assert backend._recognise(None, pieces, None) == [("Hello. Morning.", "en"), ("Yes.", "en"), ("", "en"), ("Fine.", "en")]
        assert calls == [([0, 1, 2, 3], None), ([1], "en")]

    def test_a_given_language_is_heard_once(self, backend, monkeypatch):
        calls = []
        monkeypatch.setattr(backend, "_heard", lambda samples, pieces, indices, language: calls.append(language) or [("Hi.", "en")])
        assert backend._recognise(None, [(0.0, 5.0)], "en") == [("Hi.", "en")] and calls == ["en"]

    def test_a_language_the_model_cannot_be_told_is_not_asked_for(self, backend, monkeypatch):
        calls = []

        def heard(samples, pieces, indices, language):
            calls.append(language)
            return [("iyog", "Tagalog"), ("ok", "en")]

        monkeypatch.setattr(backend, "_heard", heard)
        assert backend._recognise(None, [(0.0, 9.0), (10.0, 11.0)], None) == [("iyog", "Tagalog"), ("ok", "Tagalog")] and calls == [None]


class TestWhichModel:
    def backend(self, **text):
        return ASRExtractor(SimpleNamespace(text=TextSection(**text)))._named_backend()

    def test_qwen3_by_default_with_its_own_model(self):
        backend = self.backend()
        assert isinstance(backend, Qwen3ASRBackend) and backend.model == "Qwen/Qwen3-ASR-1.7B-hf"

    def test_whisper_backends_take_large_v3(self):
        assert self.backend(asr_backend="faster_whisper").model == "large-v3"

    def test_a_named_model_is_used(self):
        assert self.backend(asr_model="Qwen/Qwen3-ASR-0.6B-hf").model == "Qwen/Qwen3-ASR-0.6B-hf"


def test_a_whisper_model_name_is_refused_with_what_to_write():
    from macaw.exceptions import BackendNotAvailableError

    with pytest.raises(BackendNotAvailableError, match="large-v3 is a Whisper model; with text.asr_backend qwen3 leave text.asr_model empty"):
        Qwen3ASRBackend("large-v3").check_available()


def test_the_old_shared_microphone_value_says_what_to_write():
    with pytest.raises(ValueError, match="write text.diarization: shared, and text.diarizer: pyannote"):
        TextSection(diarization="pyannote")


def test_only_lines_read_without_word_times_are_read_again():
    from types import SimpleNamespace

    timed = SimpleNamespace(text=SimpleNamespace(asr_backend="qwen3", word_timestamps=True))
    untimed = SimpleNamespace(text=SimpleNamespace(asr_backend="qwen3", word_timestamps=False))
    assert asr_module.untimed_lines_key(timed) == "" and asr_module.untimed_lines_key(untimed) != ""


def test_the_word_splitters_are_in_the_key_only_where_japanese_or_korean_may_be_split(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(asr_module, "distribution_version", lambda name: {"nagisa": "0.2.11", "soynlp": "not installed"}[name])

    def key(language, backend="qwen3", timed=True):
        return asr_module.qwen3_key(SimpleNamespace(text=SimpleNamespace(asr_backend=backend, word_timestamps=timed, language=language)))

    assert key("en") == "" and key("en", timed=False) == "lines are stretches of speech"
    assert key("ja") == key(None) == key("Korean") == "nagisa 0.2.11; soynlp not installed"
    assert key("ja", backend="faster_whisper") == ""


def test_fetching_the_weights_puts_the_files_in_the_cache_without_loading_the_models(monkeypatch, tmp_path):
    fetched = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda name: fetched.append(name)))
    backend = Qwen3ASRBackend(None, device="cpu")
    monkeypatch.setattr(backend, "_parts", lambda name: pytest.fail("the model was loaded"))
    backend.prefetch(language="en", align=True)
    assert fetched == [backend.model, backend.aligner_model]
    fetched.clear()
    backend.prefetch(language="en", align=False)
    assert fetched == [backend.model]
    # a model in a folder of its own is used where it is
    local = Qwen3ASRBackend(str(tmp_path), device="cpu")
    local.prefetch(language="en", align=False)
    assert fetched == [backend.model]
