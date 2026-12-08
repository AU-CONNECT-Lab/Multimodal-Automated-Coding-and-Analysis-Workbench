from __future__ import annotations

import wave
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("parselmouth")

from macaw.config.schema import ProsodySection, TextSection  # noqa: E402
from macaw.extractors.audio.prosody import voice_report as module  # noqa: E402
from macaw.extractors.audio.prosody.voice_report import (  # noqa: E402
    VoiceReportExtractor,
    f0_slope,
    pitch_statistics,
    voice_report,
)
from macaw.store.schema import LONG_TABLE_SCHEMA, validate_frame  # noqa: E402

RATE = 16000


def glide(seconds, start_hz, end_hz, *, jitter=0.0, seed=0):
    """A harmonic buzz whose pitch moves linearly, with optional cycle-to-cycle period noise."""
    n = int(seconds * RATE)
    hz = np.linspace(start_hz, end_hz, n)
    if jitter:
        periods = np.random.default_rng(seed).normal(1.0, jitter, n // 50 + 1)
        hz = hz / np.repeat(periods, 50)[:n]
    phase = 2 * np.pi * np.cumsum(hz) / RATE
    return sum(0.3 / k * np.sin(k * phase) for k in range(1, 12))


def report(audio, loud_level=None):
    loud = float(np.max(np.abs(audio))) if loud_level is None else loud_level
    return voice_report(audio, RATE, f0_min=75.0, f0_max=500.0, step_s=0.01, loud_level=loud)


class TestPitch:
    def test_a_rise_has_a_positive_slope_in_semitones(self):
        values = report(glide(1.0, 150.0, 200.0))
        assert values["turn_f0_slope_st_per_s"] == pytest.approx(12 * np.log2(200 / 150), rel=0.15)
        assert values["turn_f0_median_hz"] == pytest.approx(175.0, rel=0.05)
        assert values["turn_f0_range_st"] == pytest.approx(12 * np.log2(200 / 150), rel=0.15)

    def test_a_click_louder_than_the_voice_does_not_silence_the_turn(self):
        """A quiet turn with a knock on the mic: silence is judged against how loud the track usually gets."""
        audio = glide(1.0, 220.0, 220.0) * 0.01 / 0.4
        audio[8000:8040] = 0.95
        assert report(audio, loud_level=0.01)["turn_voiced_fraction"] > 0.8

    def test_solo_stretches_joined_end_to_end_keep_their_real_times_for_the_slope(self):
        """A turn falling a semitone a second, of which only its first and last second were the speaker's alone."""
        t = np.arange(4 * RATE) / RATE
        phase = 2 * np.pi * np.cumsum(200.0 * 2 ** (-t / 12)) / RATE
        audio = sum(0.3 / k * np.sin(k * phase) for k in range(1, 12))
        joined = np.concatenate([audio[:RATE], audio[3 * RATE:]])
        loud = float(np.max(np.abs(joined)))
        values = voice_report(joined, RATE, f0_min=75.0, f0_max=500.0, step_s=0.01, loud_level=loud, joins=[(0.0, 10.0), (1.0, 13.0)])
        assert values["turn_f0_slope_st_per_s"] == pytest.approx(-1.0, rel=0.1)

    def test_a_fall_has_a_negative_slope(self):
        assert report(glide(1.0, 220.0, 160.0))["turn_f0_slope_st_per_s"] < 0

    def test_unvoiced_frames_leave_the_statistics_and_count_against_voicing(self):
        f0 = np.array([0.0, 100.0, 100.0, 0.0, 200.0, np.nan])
        stats = pitch_statistics(f0, np.arange(6) * 0.01)
        assert stats["turn_voiced_fraction"] == pytest.approx(0.5)
        assert stats["turn_f0_min_hz"] == 100.0 and stats["turn_f0_max_hz"] == 200.0
        assert stats["turn_f0_range_st"] == pytest.approx(12.0)

    def test_too_few_voiced_frames_have_no_slope(self):
        assert np.isnan(f0_slope(np.array([0.0, 120.0, 130.0]), np.arange(3) * 0.01))


class TestVoiceQuality:
    def test_period_noise_raises_jitter(self):
        steady = report(glide(1.0, 150.0, 150.0))
        noisy = report(glide(1.0, 150.0, 150.0, jitter=0.02))
        assert noisy["jitter_local"] > 3 * steady["jitter_local"]
        assert noisy["jitter_ddp"] == pytest.approx(3 * noisy["jitter_rap"], rel=0.01)

    def test_added_noise_lowers_hnr_and_cpps(self):
        clean = glide(1.0, 150.0, 150.0)
        noisy = clean + np.random.default_rng(1).normal(0, 0.1, clean.size)
        a, b = report(clean), report(noisy)
        assert b["turn_hnr_db"] < a["turn_hnr_db"] - 5
        assert b["cpps_db"] < a["cpps_db"]
        assert b["shimmer_local"] > a["shimmer_local"]

    def test_twice_the_amplitude_is_six_decibels_louder(self):
        quiet, loud = report(0.25 * glide(1.0, 150.0, 150.0)), report(0.5 * glide(1.0, 150.0, 150.0))
        assert loud["turn_intensity_db"] - quiet["turn_intensity_db"] == pytest.approx(20 * np.log10(2), abs=0.05)

    def test_silence_and_a_sliver_measure_nothing(self):
        for audio in (np.zeros(RATE), glide(0.02, 150.0, 150.0)):
            values = report(audio)
            assert all(np.isnan(values[name]) for name in values if name != "turn_voiced_fraction")


def test_the_extractor_writes_one_row_per_turn_and_measure(tmp_path, monkeypatch):
    path = tmp_path / "parent.wav"
    audio = np.concatenate([glide(1.0, 150.0, 200.0), np.zeros(RATE), glide(1.0, 220.0, 160.0)])
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    prep = SimpleNamespace(cuts=[], t_origin_s=10.0, tracks={"parent": "parent.wav"}, track_path=lambda subject: path)
    turns = pd.DataFrame(
        {"subject_id": ["parent", "parent", "parent", "child"], "t_start": [10.0, 11.2, 12.0, 11.0], "t_end": [11.0, 11.8, 13.0, 12.0]}
    )
    monkeypatch.setattr(module, "load_prep", lambda config, rid: prep)
    monkeypatch.setattr(module, "load_turns", lambda config, rid: turns)
    words = pd.DataFrame({"t_start": [10.0, 11.2, 12.0], "t_end": [11.0, 11.5, 13.0]})
    monkeypatch.setattr("macaw.extractors.audio.prosody.frame.own_word_spans", lambda config, rid: {"parent": words})
    recording = SimpleNamespace(
        recording_id="r1",
        subjects=[SimpleNamespace(subject_id="parent", role="parent"), SimpleNamespace(subject_id="child", role="child")],
        entities=lambda: {"group_id": "1", "session_id": None, "task": None, "run": None},
    )
    result = VoiceReportExtractor(SimpleNamespace(prosody=ProsodySection(), text=TextSection())).run(recording, tmp_path)
    validate_frame(result.rows, LONG_TABLE_SCHEMA, "long table")
    assert {spec.name for spec in result.specs} == set(result.rows.feature)
    import parselmouth

    # the Praat that ran is recorded beside the settings, not among them
    assert all(spec.software["Praat"]["version"] == parselmouth.PRAAT_VERSION for spec in result.specs)
    assert all(set(spec.params) == {"frame_step_s"} for spec in result.specs)
    slope = result.rows[result.rows.feature == "turn_f0_slope_st_per_s"].sort_values("t_start")
    assert slope.t_start.tolist() == [10.0, 11.2, 12.0]
    assert slope.value.iloc[0] > 0 and np.isnan(slope.value.iloc[1]) and slope.value.iloc[2] < 0
    solo = result.rows[result.rows.feature == "turn_solo_share"]
    # on a microphone of one's own only the stretches of one's transcribed words are measured
    assert solo.sort_values("t_start").value.round(3).tolist() == [1.0, 0.5, 1.0]
    assert [w.message.startswith("1 of 3") for w in result.warnings] == [True]


def test_without_parselmouth_it_says_how_to_install(monkeypatch):
    import sys

    from macaw.exceptions import BackendNotAvailableError

    monkeypatch.setitem(sys.modules, "parselmouth", None)
    with pytest.raises(BackendNotAvailableError, match="parselmouth"):
        VoiceReportExtractor(SimpleNamespace(prosody=ProsodySection())).check_available()


def test_no_turn_measure_shares_a_name_with_a_frame_measure():
    from macaw.extractors.audio.prosody import frame

    assert not set(module._SPECS) & (set(frame._FRAME_SPECS) | set(frame._SUMMARY_SPECS))


def test_digital_silence_has_no_frame_intensity():
    from macaw.extractors.audio.prosody.backends import ParselmouthBackend

    sr = 16000
    t = np.arange(sr) / sr
    audio = np.concatenate([np.zeros(sr), 0.3 * np.sin(2 * np.pi * 200 * t)])
    values = ParselmouthBackend().intensity(audio, sr, 0.01)
    assert np.isnan(values[20:80]).all() and np.isfinite(values[120:180]).all()


def test_the_frame_step_records_the_praat_it_ran_beside_its_settings():
    import parselmouth

    from macaw.extractors.audio.prosody.frame import FrameProsodyExtractor

    backend = SimpleNamespace(name="parselmouth", version="0.4.7", supports=lambda what: True)
    specs = FrameProsodyExtractor(SimpleNamespace(prosody=ProsodySection()))._specs(backend)
    assert {spec.name for spec in specs} >= {"f0_hz", "f1_hz"}
    assert all(spec.software == {"Praat": {"version": parselmouth.PRAAT_VERSION, "date": parselmouth.PRAAT_VERSION_DATE}} for spec in specs)
    assert not any("praat" in key for spec in specs for key in spec.params)
