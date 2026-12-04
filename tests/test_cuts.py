from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.extractors import prep as prep_module
from macaw.extractors.prep import MediaPrepExtractor
from macaw.project.cuts import frames_cut
from macaw.project.marks import cut_spans
from macaw.project.recording import build_recording
from setup_helpers import EVERYONE, write_setup

from conftest import SAMPLE_RATE


@pytest.fixture
def project(tmp_path, write_wav):
    """A parent and a child on one room microphone that plays a steady tone for 10 s."""
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(10 * SAMPLE_RATE) / SAMPLE_RATE)
    write_wav(tmp_path / "raw" / "003" / "room_mic" / "a.wav", tone)
    config = tmp_path / "project.yaml"
    scaffold_project_config(config, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(config, microphones={"room_mic": {"hears": list(EVERYONE)}})
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data.setdefault("text", {})["diarization"] = "shared"
    data["segment"] = {"cut_marks": ["cut"]}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    marks = tmp_path / "marks.csv"

    def mark(*rows):
        marks.write_text("\n".join(["recording,mark,start_s,end_s,note", *rows]) + "\n", encoding="utf-8")

    return SimpleNamespace(config=config, resolved=lambda: resolve_config(config), mark=mark)


def test_the_stretches_named_to_be_cut_are_joined_and_a_moment_is_set_apart(project):
    project.mark("003,cut,2,4,", "003,cut,3.5,5,", "003,cut,8,9,", "003,cut,6,6,", "003,talk,0,1,", "004,cut,1,2,")
    spans, points = cut_spans(project.resolved(), "003")
    assert spans == [(2.0, 5.0), (8.0, 9.0)] and [(mark.name, mark.start_s) for mark in points] == [("cut", 6.0)]


def test_prep_silences_the_stretches_cut_out_and_keeps_them(project, monkeypatch, tmp_path):
    from scipy.io import wavfile

    project.mark("003,cut,2,4,", "003,cut,6,6,")
    config = project.resolved()
    extractor = MediaPrepExtractor(config)
    monkeypatch.setattr(extractor, "_apply_offsets", lambda recording, warnings: None)
    monkeypatch.setattr(prep_module, "_window", lambda recording: (1.0, 10.0))
    result = extractor.run(build_recording("003", config), tmp_path / "work")
    rate, track = wavfile.read(tmp_path / "work" / "shared_room_mic.wav")
    loud = lambda a, b: float(np.abs(track[int(a * rate):int(b * rate)]).mean())  # noqa: E731
    # the track starts at 1 s of the recording, so the cut lies 1 to 3 s into it
    assert loud(1.05, 2.95) == 0 and loud(0.1, 0.9) > 1000 and loud(3.1, 8.9) > 1000
    info = json.loads((tmp_path / "work" / "prep.json").read_text(encoding="utf-8"))
    assert info["cuts"] == [[2.0, 4.0]]
    # the voices are told apart on the sound left whole
    assert info["whole_shared"] == {"room_mic": "whole_shared_room_mic.wav"}
    _, whole = wavfile.read(tmp_path / "work" / "whole_shared_room_mic.wav")
    assert float(np.abs(whole[int(1.05 * rate):int(2.95 * rate)]).mean()) > 1000
    assert np.array_equal(whole[int(3.1 * rate):], track[int(3.1 * rate):])
    notes = [warning for warning in result.warnings if warning.check == "cut_out"]
    assert "1 stretch(es) cut out" in notes[0].message and "2.0 s of the 9.0 s analysed" in notes[0].message
    assert notes[1].severity == "warn" and "cut at 6.0 s marks a moment" in notes[1].message
    cut_out = result.rows[result.rows["feature"] == "cut_out_s"]
    assert list(cut_out["value"]) == [2.0] and "cut_out_s" in {spec.name for spec in result.specs}


def test_without_a_cut_prep_keeps_no_second_copy(project, monkeypatch, tmp_path):
    config = project.resolved()
    extractor = MediaPrepExtractor(config)
    monkeypatch.setattr(extractor, "_apply_offsets", lambda recording, warnings: None)
    result = extractor.run(build_recording("003", config), tmp_path / "work")
    assert "whole_shared" not in json.loads((tmp_path / "work" / "prep.json").read_text(encoding="utf-8"))
    assert not any(name.startswith("whole_") for name in result.artifacts)


def test_only_a_recording_with_stretches_cut_out_has_them_in_every_step_s_key(project):
    from macaw.execution.runner import task_key

    def keys():
        config = project.resolved()
        recording = build_recording("003", config)
        return [task_key(config, step, recording) for step in ("prep.media", "segments.summary")]

    before = keys()
    project.mark("003,talk,2,4,")
    assert keys() == before
    project.mark("003,cut,2,4,")
    cut = keys()
    project.mark("003,cut,2,4.5,")
    moved = keys()
    assert all(a != b for a, b in zip(before, cut)) and all(a != b for a, b in zip(cut, moved))


def test_naming_the_marks_to_cut_leaves_a_recording_without_them_as_it_was(project):
    from macaw.config.hashing import hash_extractor_config
    from macaw.execution.runner import task_key

    # steps whose settings include the segment section
    steps = ("prep.media", "text.diarize", "prosody.frame", "motion.mea", "face.au", "gaze.target")

    def keys(names):
        data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
        data["segment"] = {"cut_marks": names}
        project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
        config = project.resolved()
        return [task_key(config, "prep.media", build_recording("003", config))] + [hash_extractor_config(config, step) for step in steps]

    # another recording has a stretch cut out; this one has none
    project.mark("004,cut,1,2,", "003,talk,2,4,")
    assert keys([]) == keys(["cut"]) == keys(["cut", "skip"])


def test_cutting_out_everything_is_refused(project, monkeypatch, tmp_path):
    from macaw.exceptions import UnreadableMediaError

    project.mark("003,cut,0,10,")
    config = project.resolved()
    extractor = MediaPrepExtractor(config)
    monkeypatch.setattr(extractor, "_apply_offsets", lambda recording, warnings: None)
    monkeypatch.setattr(prep_module, "_window", lambda recording: (1.0, 10.0))
    with pytest.raises(UnreadableMediaError, match="cut out all of the analysed part"):
        extractor.run(build_recording("003", config), tmp_path / "work")


def test_the_time_kept_leaves_out_the_cuts():
    info = prep_module.PrepInfo(recording_id="r", t_origin_s=0.0, duration_s=60.0, sample_rate=16000, cuts=[[10.0, 15.0], [30.0, 31.5]])
    assert info.kept_s() == pytest.approx(53.5)


def test_a_video_copy_is_black_over_the_stretch_cut_out_and_only_there(tmp_path):
    from fractions import Fraction

    cv2 = pytest.importorskip("cv2")
    from macaw.media.ffmpeg import normalise_video, run_ffmpeg

    source = tmp_path / "white.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=white:size=160x96:rate=10:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)])
    copy = tmp_path / "copy.mp4"
    # the second is shorter than a frame and holds no frame's time
    normalise_video(source, copy, fps=Fraction(10), start_s=0.0, quality=23, black=[(2.0, 3.5), (4.25, 4.3)])
    capture, levels = cv2.VideoCapture(str(copy)), []
    while True:
        ok, picture = capture.read()
        if not ok:
            break
        levels.append(float(picture.mean()))
    capture.release()
    dark = [index for index, level in enumerate(levels) if level < 40]
    # frames 20 to 34 lie at 2.0 s up to 3.5 s, which belongs to what is kept, as the measures count it
    assert dark == list(range(20, 35)) and len(levels) == 60
    item = SimpleNamespace(fps=10.0, offset_s=0.0, span_s=6.0)
    assert frames_cut(item, 0.0, 6.0, [(2.0, 3.5), (4.25, 4.3)]) == len(dark)


def test_the_stretches_cut_out_lie_on_each_video_s_own_clock(project, tmp_path):
    from macaw.extractors.prep import VideoPrepExtractor, prep_info_path

    config = project.resolved()
    path = prep_info_path(config, "003")
    path.parent.mkdir(parents=True, exist_ok=True)
    media = [
        {"name": "room", "kind": "video", "offset_s": 2.0, "clock_scale": 1.0},
        {"name": "door", "kind": "video", "offset_s": -1.0, "clock_scale": 1.001},
        {"name": "room_mic", "kind": "audio", "offset_s": 0.0, "clock_scale": 1.0},
    ]
    path.write_text(json.dumps({"recording_id": "003", "t_origin_s": 0.0, "duration_s": 60.0, "sample_rate": 16000, "media": media,
                                "cuts": [[10.0, 20.0]]}), encoding="utf-8")
    step = VideoPrepExtractor(config)
    black = step.black(build_recording("003", config))
    assert black["room"] == [[8.0, 18.0]] and black["door"][0] == pytest.approx([11.0 / 1.001, 21.0 / 1.001]) and "room_mic" not in black
    assert '"room": [[8.0, 18.0]]' in step.extra_key(build_recording("003", config))
    assert "prep.media" in VideoPrepExtractor.dependencies(config)


def test_a_recording_with_stretches_cut_out_needs_the_prepared_copies(project, tmp_path):
    from macaw.exceptions import ConfigError
    from macaw.extractors.prep import VideoPrepExtractor, prep_info_path

    data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
    data["video"] = {"normalise": False}
    project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = project.resolved()
    path = prep_info_path(config, "003")
    path.parent.mkdir(parents=True, exist_ok=True)
    media = [{"name": "room", "kind": "video", "offset_s": 0.0, "clock_scale": 1.0}]
    path.write_text(json.dumps({"recording_id": "003", "t_origin_s": 0.0, "duration_s": 60.0, "sample_rate": 16000, "media": media,
                                "cuts": [[10.0, 20.0]]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="turn video.normalise on"):
        VideoPrepExtractor(config).run(build_recording("003", config), tmp_path / "work")


def test_a_frame_in_a_cut_is_not_written_whatever_step_made_it(project):
    import pandas as pd

    from macaw.execution import runner
    from macaw.extractors.base import ExtractorResult
    from macaw.extractors.prep import prep_info_path
    from macaw.store.schema import Scale

    rows = pd.DataFrame({
        "scale": [Scale.FRAME.value, Scale.FRAME.value, Scale.FRAME.value, Scale.RECORDING.value],
        "t_start": [1.0, 25.0, 30.0, 0.0], "feature": ["x", "x", "x", "y"], "value": [1.0, 2.0, 3.0, 4.0],
    })
    # prep.media last wrote down a cut that has moved since; the marks as they are decide, as they decide the key
    path = prep_info_path(project.resolved(), "003")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"recording_id": "003", "t_origin_s": 0.0, "duration_s": 60.0, "sample_rate": 16000, "cuts": [[0.0, 5.0]]}), encoding="utf-8")
    project.mark("003,cut,20,30,")
    kept = runner._without_cut_frames(ExtractorResult(rows=rows), project.resolved(), "003").rows
    assert list(kept["value"]) == [1.0, 3.0, 4.0]
    project.mark("003,talk,20,30,")
    assert len(runner._without_cut_frames(ExtractorResult(rows=rows), project.resolved(), "003").rows) == 4
