from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.extractors.audio.content import diarization as diarization_module
from macaw.extractors.audio.content.diarization import (
    DIARIZATION_NAME,
    FURTHER_NAME,
    HEARD_NAME,
    DiarizationExtractor,
    diarization_fingerprint,
    keep_decided_on,
    turns_fingerprint,
    turns_from_activity,
)
from macaw.extractors.prep import PrepInfo
from macaw.project.cuts import outside_cuts
from macaw.project.layout import layout_for
from macaw.project.recording import build_recording
from setup_helpers import EVERYONE, put, write_setup

ORIGIN_S = 10.0


def test_a_row_across_a_cut_is_split_and_one_inside_it_dropped():
    rows = pd.DataFrame({"t_start": [0.0, 5.0, 12.0, 20.0], "t_end": [4.0, 15.0, 13.0, 30.0], "label": list("abcd")})
    kept = outside_cuts(rows, [[10.0, 14.0], [25.0, 26.0]])
    assert kept.values.tolist() == [[0.0, 4.0, "a"], [5.0, 10.0, "b"], [14.0, 15.0, "b"], [20.0, 25.0, "d"], [26.0, 30.0, "d"]]
    assert outside_cuts(rows, []) is rows


class TestRanking:
    STEP = 0.1

    def probs(self):
        """Three voice slots over 100 s: slot 2 talks 60 s, all of it in 0 to 60 s; slots 0 and 1 talk 15 s each after it,
        and slot 0 also 5 s inside it."""
        probs = np.zeros((1000, 3))
        probs[0:600, 2] = 0.9
        probs[600:750, 0] = 0.9
        probs[100:150, 0] = 0.8
        probs[750:900, 1] = 0.9
        return probs

    def test_the_voices_kept_are_those_that_speak_longest_outside_the_cuts(self):
        counted = np.arange(1000) >= 600
        turns = turns_from_activity(self.probs(), self.STEP, keep=2, counted=counted)
        assert set(turns["label"]) == {"SPEAKER_00", "SPEAKER_01"}
        # a voice that speaks only where nothing is counted is neither kept nor reported as left out
        assert turns.attrs["dropped"] == {}
        # every frame of a kept voice stays, the stretches cut out too, so the turns as heard do not move with a cut
        own = turns[(turns["label"] == "SPEAKER_00") & ~turns["exclusive"]]
        assert own[["t_start", "t_end"]].to_numpy().ravel().tolist() == pytest.approx([10.0, 15.0, 60.0, 75.0])

    def test_without_counted_frames_the_longest_overall_are_kept(self):
        turns = turns_from_activity(self.probs(), self.STEP, keep=2)
        assert set(turns["label"]) == {"SPEAKER_00", "SPEAKER_02"}

    def test_a_voice_left_out_is_measured_outside_the_cuts(self):
        # 0 to 12 s cut out: slot 0 talks 18 s outside it, 2 s of its 20 s inside
        turns = turns_from_activity(self.probs(), self.STEP, keep=1, counted=np.arange(1000) >= 120)
        assert set(turns["label"]) == {"SPEAKER_02"}
        dropped = turns.attrs["dropped"]["SPEAKER_00"]
        assert dropped["speech_s"] == pytest.approx(18.0) and dropped["first_s"] == pytest.approx(12.0)
        assert dropped["alone_s"] == pytest.approx(15.0)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A parent and a child on one room microphone, 20 s from 10 s on the recording clock."""
    put(tmp_path / "raw", "003", "room_mic", "a.wav")
    config = tmp_path / "project.yaml"
    scaffold_project_config(config, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(config, microphones={"room_mic": {"hears": list(EVERYONE)}})
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data.setdefault("text", {})["diarization"] = "shared"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    resolved = resolve_config(config)
    state = {"cuts": []}

    def prep(config, rid):
        return PrepInfo(
            recording_id="003", t_origin_s=ORIGIN_S, duration_s=20.0, sample_rate=16000, shared_tracks={"room_mic": "shared_room_mic.wav"},
            cuts=state["cuts"], whole_shared={"room_mic": "whole_shared_room_mic.wav"} if state["cuts"] else {}, root=tmp_path,
        )

    monkeypatch.setattr(diarization_module, "load_prep", prep)
    asked = []

    class Fake:
        def diarize(self, path, **counts):
            asked.append((path.name, counts))
            # a third voice only at 2 to 8 s of the track, which the trial finds
            rows = [("SPEAKER_00", 0.0, 6.0), ("SPEAKER_01", 9.0, 15.0)] + ([("SPEAKER_02", 2.0, 8.0)] if counts.get("extra_speakers") else [])
            return pd.DataFrame([
                {"label": label, "t_start": start, "t_end": end, "exclusive": exclusive}
                for exclusive in (False, True) for label, start, end in rows
            ])

    monkeypatch.setattr(diarization_module, "resolve_diarizer", lambda config: Fake())
    monkeypatch.setattr(diarization_module, "load_audio", lambda path, **kw: (np.zeros(20 * 16000), 16000))

    def run(cuts, workspace):
        state["cuts"] = cuts
        asked.clear()
        workspace.mkdir(parents=True)
        return DiarizationExtractor(resolved).run(build_recording("003", resolved), workspace)

    return run, asked, resolved


def test_the_voices_are_told_apart_on_the_whole_sound_and_turns_in_a_cut_left_out(project, tmp_path):
    run, asked, _ = project
    result = run([[11.0, 18.5]], tmp_path / "w")
    # the diarizer hears the copy nothing was silenced in, and counts speech outside 1 to 8.5 s of it
    assert [name for name, _ in asked] == ["whole_shared_room_mic.wav"] * 2
    assert asked[0][1]["counted"] == [(0.0, 1.0), (8.5, 20.0)]
    turns = pd.read_parquet(result.artifacts[DIARIZATION_NAME])
    exclusive = turns[turns["exclusive"]]
    assert exclusive[["label", "t_start", "t_end"]].values.tolist() == [["SPEAKER_00", 10.0, 11.0], ["SPEAKER_01", 19.0, 25.0]]
    heard = pd.read_parquet(result.artifacts[HEARD_NAME])
    assert heard[heard["exclusive"]][["t_start", "t_end"]].values.tolist() == [[10.0, 16.0], [19.0, 25.0]]
    # the voice the trial found speaks only in the stretch cut out, so there is nobody further to ask about
    assert json.loads(result.artifacts[FURTHER_NAME].read_text(encoding="utf-8")) == {}
    note = next(warning for warning in result.warnings if warning.check == "diarization_cut_out")
    assert "5.0 s of their speech" in note.message and note.details == {"speech_left_out_s": 5.0}


def test_without_a_cut_the_sound_and_files_are_as_they_were(project, tmp_path):
    run, asked, _ = project
    result = run([], tmp_path / "w")
    assert [name for name, _ in asked] == ["shared_room_mic.wav"] * 2 and all("counted" not in counts for _, counts in asked)
    assert HEARD_NAME not in result.artifacts
    assert "diarization_cut_out" not in {warning.check for warning in result.warnings}


def test_moving_a_cut_keeps_what_the_voices_were_named_on(project, tmp_path):
    run, _, config = project
    artifacts = layout_for(config).artifacts_dir("003", DiarizationExtractor.name)

    def publish(result):
        artifacts.mkdir(parents=True, exist_ok=True)
        for old in artifacts.iterdir():
            old.unlink()
        for name, path in result.artifacts.items():
            (artifacts / name).write_bytes(path.read_bytes())

    publish(run([], tmp_path / "a"))
    named_on = keep_decided_on(config, "003")
    publish(run([[11.0, 18.5]], tmp_path / "b"))
    assert diarization_fingerprint(config, "003") == named_on
    assert turns_fingerprint(pd.read_parquet(artifacts / DIARIZATION_NAME)) != named_on
    publish(run([[20.0, 22.0]], tmp_path / "c"))
    assert diarization_fingerprint(config, "003") == named_on
