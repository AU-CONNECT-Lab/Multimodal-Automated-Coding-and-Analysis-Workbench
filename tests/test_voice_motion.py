from __future__ import annotations

import wave

import numpy as np
import pandas as pd

from macaw.extractors.video.pose.skeleton import STANDARD_JOINTS
from macaw.extractors.video.pose.track_repair import suggested_people
from macaw.extractors.video.pose.voice_motion import (
    HEAD_JOINTS,
    bin_edges,
    head_motion,
    match_voices,
    shift_z,
    speech_activity,
)

RNG = np.random.default_rng(7)
N_BINS = 240


def talking(n=N_BINS, share=0.3):
    return (RNG.random(n) < share).astype(float)


def moving_with(voice, coupling):
    return RNG.random(voice.size) + coupling * voice


class TestShiftZ:
    def test_a_head_that_moves_with_the_voice_stands_out(self):
        voice = talking()
        assert shift_z(voice, moving_with(voice, 1.0), 20) > 5

    def test_an_unrelated_head_does_not(self):
        assert abs(shift_z(talking(), RNG.random(N_BINS), 20)) < 3

    def test_a_silent_voice_says_nothing(self):
        assert np.isnan(shift_z(np.zeros(N_BINS), RNG.random(N_BINS), 20))


class TestMatch:
    def test_each_voice_goes_to_the_person_moving_with_it(self):
        voices = {"a": talking(), "b": talking(), "c": talking()}
        people = [moving_with(voices["c"], 1.0), moving_with(voices["a"], 1.0), moving_with(voices["b"], 1.0)]
        match = match_voices(voices, people)
        assert match.people == {"a": 1, "b": 2, "c": 0}
        assert sorted(match.clear) == ["a", "b", "c"]

    def test_a_weak_coupling_is_offered_but_not_clear(self):
        voices = {"a": talking()}
        match = match_voices(voices, [moving_with(voices["a"], 0.12), RNG.random(N_BINS)])
        assert match.clear == []

    def test_a_voice_that_never_talks_is_left_out(self):
        match = match_voices({"a": np.zeros(N_BINS)}, [RNG.random(N_BINS)])
        assert match.people == {}


def write_wav(path, samples, rate=16000):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


class TestSpeechActivity:
    def test_a_neighbour_heard_faintly_does_not_count_as_talking(self, tmp_path):
        rate, t = 16000, np.arange(16000 * 4) / 16000
        voice = np.where(t < 2, np.sin(2 * np.pi * 180 * t) * 0.5, 0.0)
        noise = RNG.normal(0, 1e-4, t.size)
        write_wav(tmp_path / "a.wav", voice + noise)
        write_wav(tmp_path / "b.wav", voice * 0.05 + noise)
        activity = speech_activity({"a": tmp_path / "a.wav", "b": tmp_path / "b.wav"}, 10.0, bin_edges(10.0, 14.0))
        assert activity["a"][:4].min() > 0.9 and activity["a"][4:].max() < 0.1
        assert activity["b"].max() < 0.1

    def test_a_stretch_cut_out_is_no_speech_and_no_part_of_the_quiet_level(self, tmp_path):
        rate, t = 16000, np.arange(16000 * 4) / 16000
        voice = np.where(t < 1, np.sin(2 * np.pi * 180 * t) * 0.5, 0.0)
        # the room's hum, silent where the tracks were cut out from 2 to 3.5 s
        hum = np.where((t >= 2) & (t < 3.5), 0.0, RNG.normal(0, 1e-2, t.size))
        write_wav(tmp_path / "a.wav", voice + hum)
        write_wav(tmp_path / "b.wav", voice * 0.05 + hum * 0.5)
        tracks, edges = {"a": tmp_path / "a.wav", "b": tmp_path / "b.wav"}, bin_edges(10.0, 14.0)
        activity = speech_activity(tracks, 10.0, edges, [[12.0, 13.5]])
        # bins of 0.5 s: talk in the first two, hum after, nothing known in the cut
        assert activity["a"][:2].min() > 0.9 and activity["a"][2:4].max() < 0.1 and np.isnan(activity["a"][4:7]).all()
        # without the cut the silence becomes the quiet level, and the hum reads as talk
        assert speech_activity(tracks, 10.0, edges)["a"][2:4].min() > 0.5


class TestHeadMotion:
    def test_speed_is_per_body_size_and_binned_on_the_recording_clock(self):
        rows = []
        for frame in range(50):
            for joint in HEAD_JOINTS + ("left_ankle",):
                y = 300.0 if joint == "left_ankle" else 100.0
                rows.append({"frame": frame, "t": 5.0 + frame / 25, "joint": joint, "x": 100.0 + 2.0 * frame, "y": y})
        speed = head_motion(pd.DataFrame(rows), bin_edges(5.0, 7.0))
        assert np.allclose(speed, 2.0 / 200.0)


def three_at_a_table(voices, fps=10, seconds=120.0):
    """Tracks 1, 2, 3 seated left to right; each head nods while the voice tied to it talks."""
    rows = []
    for frame in range(int(seconds * fps)):
        t = frame / fps
        for track, (x, voice) in enumerate(zip((100.0, 400.0, 700.0), voices), start=1):
            talking = voice[min(int(t / 0.5), voice.size - 1)] > 0
            nod = RNG.normal(0, 6.0 if talking else 0.5)
            for index, joint in enumerate(STANDARD_JOINTS):
                rows.append({"frame": frame, "t": t, "joint": joint, "x": x + (index % 5) * 10 + nod,
                             "y": 100.0 + (index // 5) * 30, "confidence": 0.9, "track_id": track})
    frame = pd.DataFrame(rows)
    frame["track_id"] = frame["track_id"].astype("Int64")
    return frame


class TestSuggestedPeople:
    def test_clear_voices_place_people_whatever_their_order_and_need_no_person(self):
        voices = {"a": talking(), "b": talking(), "c": talking()}
        keypoints = three_at_a_table([voices["c"], voices["a"], voices["b"]])
        choice = suggested_people(keypoints, ["a", "b", "c"], voices=voices, edges=bin_edges(0.0, 120.0))
        assert choice.people == {"a": [2], "b": [3], "c": [1]}
        assert choice.doubt is None
        # a suggestion nobody needs to check still keeps what it rested on
        pairing = choice.basis["pairings"]["a"]
        assert choice.basis["by"] == "their own microphone" and pairing["tracks"] == [2] and pairing["clear"] and pairing["z"] > pairing["runner_up_z"]

    def test_too_little_time_to_judge_places_no_one_and_says_so(self):
        voices = {"a": talking(), "b": talking(), "c": talking()}
        keypoints = three_at_a_table([voices["c"], voices["a"], voices["b"]], seconds=12.0)
        choice = suggested_people(keypoints, ["a", "b", "c"], voices={k: v[:24] for k, v in voices.items()}, edges=bin_edges(0.0, 12.0))
        assert choice.people == {}
        assert "by their own microphone" in choice.doubt and "a, b, c not placed" in choice.doubt and "not yet checked" in choice.doubt

    def test_without_evidence_nobody_is_placed(self):
        keypoints = three_at_a_table([talking(), talking(), talking()])
        choice = suggested_people(keypoints, ["a", "b", "c"])
        assert choice.people == {} and "nothing to suggest who is who from" in choice.doubt
