from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from macaw.exceptions import MacawError
from macaw.extractors.video.eyes.read import EyesExtractor, placed
from macaw.extractors.video.eyes.readers import EyeExport, TableEyeReader, checked_export, empty_fixations

GAZE = [
    # time, x, y, valid, pupil: two samples on one frame, a lost eye on the next, one after the analysed part, one before the video
    (0.00, 10.0, 20.0, 1, 3.0),
    (0.01, 14.0, 24.0, 1, 3.2),
    (0.04, None, None, 0, None),
    (9.00, 50.0, 50.0, 1, 3.0),
    (-0.50, 50.0, 50.0, 1, 3.0),
]


def write_gaze(folder, rows=GAZE, *, columns=("time", "x", "y", "valid", "pupil")):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(columns)).to_csv(folder / "gaze.csv", index=False)
    return folder


def test_the_table_reader_reads_time_point_validity_and_pupil(tmp_path):
    folder = write_gaze(tmp_path / "eyes")
    pd.DataFrame({"start": [0.0], "end": [0.03], "x": [12.0], "y": [22.0]}).to_csv(folder / "fixations.csv", index=False)
    export = checked_export(TableEyeReader().read(folder, tmp_path / "video.mp4"), "table")
    assert export.samples["time"].tolist() == [-0.5, 0.0, 0.01, 0.04, 9.0]
    assert export.samples["valid"].tolist() == [True, True, True, False, True]
    assert export.samples["pupil"].iloc[1] == 3.0 and len(export.fixations) == 1


def test_without_valid_or_pupil_a_sample_is_valid_where_it_has_a_point(tmp_path):
    folder = write_gaze(tmp_path / "eyes", [(0.0, 1.0, 2.0), (0.1, None, None)], columns=("time", "x", "y"))
    export = checked_export(TableEyeReader().read(folder, tmp_path / "video.mp4"), "table")
    assert export.samples["valid"].tolist() == [True, False] and export.samples["pupil"].isna().all()


def test_the_table_reader_says_what_it_lacks(tmp_path):
    with pytest.raises(MacawError, match="no gaze.csv"):
        TableEyeReader().read(tmp_path, tmp_path / "video.mp4")
    write_gaze(tmp_path / "eyes", [(0.0, 1.0)], columns=("time", "x"))
    with pytest.raises(MacawError, match="no column y"):
        TableEyeReader().read(tmp_path / "eyes", tmp_path / "video.mp4")
    write_gaze(tmp_path / "flags", [(0.0, 1.0, 2.0, "maybe")], columns=("time", "x", "y", "valid"))
    with pytest.raises(MacawError, match="maybe"):
        TableEyeReader().read(tmp_path / "flags", tmp_path / "video.mp4")


def test_a_reader_giving_samples_without_a_column_is_refused():
    with pytest.raises(MacawError, match="without pupil"):
        checked_export(EyeExport(samples=pd.DataFrame({"time": [0.0], "x": [1.0], "y": [1.0], "valid": [True]}), fixations=empty_fixations()), "mylab.x")


def test_times_from_the_first_frame_go_onto_the_copy_and_the_recording_clock():
    # the first picture 0.2 s into the file, the copy starting with the sound, the file 2 s into the recording
    video = {"first_picture_s": 0.2, "frames_start_s": 0.0, "fps": 25.0}
    frame, t = placed([0.0, 0.04], video, offset_s=2.0, clock_scale=1.0)
    assert frame.tolist() == [5, 6] and np.allclose(t, [2.2, 2.24])
    # a copy starting at the first picture, on a clock running 0.1% slow
    frame, t = placed([1.0], {"first_picture_s": 0.2, "frames_start_s": 0.2, "fps": 25.0}, offset_s=2.2, clock_scale=1.001)
    assert frame.tolist() == [25] and np.allclose(t, [2.2 + 1.001])


@pytest.fixture
def eyes_project(tmp_path):
    from macaw.config.loader import resolve_config, scaffold_project_config
    from macaw.extractors.prep import prep_info_path
    from macaw.project.layout import layout_for
    from setup_helpers import put, write_setup

    raw = tmp_path / "raw"
    put(raw, "003", "glasses", "glasses.mp4")
    write_gaze(raw / "003" / "glasses" / "eyes")
    put(raw, "003", "glasses", "eyes/eye0.mp4")
    project = tmp_path / "project.yaml"
    scaffold_project_config(project, name="demo", raw_dir=raw, output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(project, cameras={"glasses": {"worn_by": "parent"}})
    config = resolve_config(project)
    layout = layout_for(config)

    def prepared(*, cuts=(), copy=False, picture_s=None):
        info = prep_info_path(config, "003")
        info.parent.mkdir(parents=True, exist_ok=True)
        media = [{"name": "glasses", "duration_s": 10.0, "sample_rate": None, "offset_s": 2.0, "clock_scale": 1.0, "drift_ppm": 0.0,
                  "offset_confidence": 1.0, "fps": 25.0}]
        info.write_text(json.dumps({"recording_id": "003", "t_origin_s": 0.0, "duration_s": 10.0, "sample_rate": 16000,
                                    "media": media, "cuts": [list(cut) for cut in cuts]}), encoding="utf-8")
        video = layout.artifacts_dir("003", "prep.video")
        video.mkdir(parents=True, exist_ok=True)
        entry = {"name": "glasses", "file": "glasses.mp4" if copy else None, "fps": 25.0, "frames_start_s": 0.0, "first_picture_s": 0.2,
                 "source_fps": 25.0, "size": [100, 80], "rotation": 0, "prepared_size": [200, 160] if copy else None,
                 "picture_s": picture_s}
        (video / "video.json").write_text(json.dumps([entry]), encoding="utf-8")

    return config, layout, prepared


def recording_of(config):
    from macaw.project.recording import build_recording

    return build_recording("003", config)


def frame_values(result, feature):
    rows = result.rows[result.rows["feature"] == feature]
    return dict(zip(rows["t_start"].round(3), rows["value"]))


def test_the_step_sums_up_each_frame_for_the_wearer_and_keeps_every_sample(eyes_project, tmp_path):
    config, _, prepared = eyes_project
    prepared()
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "work")
    assert set(result.rows["subject_id"]) == {"parent"} and set(result.rows["camera"]) == {"glasses"}
    assert frame_values(result, "eye_x") == {2.2: 12.0, 2.24: pytest.approx(np.nan, nan_ok=True)}
    assert frame_values(result, "eye_y")[2.2] == 22.0 and frame_values(result, "eye_pupil")[2.2] == pytest.approx(3.1)
    assert frame_values(result, "eye_valid") == {2.2: 1.0, 2.24: 0.0}
    samples = pd.read_parquet(result.artifacts["eyes.parquet"])
    assert len(samples) == 5 and samples["kept"].tolist() == [False, True, True, True, False]
    said = [warning.message for warning in result.warnings]
    assert said == [
        "glasses: parent's eye tracker gave 5 samples, 80% with a point, and 0 fixations (table reader)",
        "glasses: 1 of 5 eye-tracker samples fall before or after the video and were left out",
    ]
    assert {spec.name for spec in result.specs} == {"eye_x", "eye_y", "eye_valid", "eye_pupil"}


def test_a_stretch_cut_out_takes_its_frames_and_a_copy_its_pixels(eyes_project, tmp_path):
    config, _, prepared = eyes_project
    prepared(cuts=[(2.15, 2.22)], copy=True)
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "work")
    assert 2.2 not in frame_values(result, "eye_x") and 2.24 in frame_values(result, "eye_valid")
    samples = pd.read_parquet(result.artifacts["eyes.parquet"])
    assert samples.loc[1, "x"] == 20.0 and samples.loc[1, "y"] == 40.0


def test_a_clock_that_misses_the_video_and_a_missing_folder_are_told(eyes_project, tmp_path):
    config, _, prepared = eyes_project
    prepared()
    eyes = config.project.raw_dir / "003" / "glasses" / "eyes"
    write_gaze(eyes, [(100.0, 1.0, 1.0, 1, 3.0)])
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "work")
    assert result.rows.empty and "none of parent's eye-tracker samples fall within the video" in result.warnings[-1].message
    for path in eyes.iterdir():
        path.unlink()
    eyes.rmdir()
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "again")
    assert [warning.severity for warning in result.warnings] == ["warn"] and "no eyes folder" in result.warnings[0].message


def test_samples_past_the_last_picture_are_outside_even_where_the_sound_runs_on(eyes_project, tmp_path):
    config, _, prepared = eyes_project
    prepared(picture_s=5.0)
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "work")
    assert result.warnings[-1].message == "glasses: 2 of 5 eye-tracker samples fall before or after the video and were left out"


def test_times_that_leave_most_samples_outside_the_video_are_warned_of(eyes_project, tmp_path):
    config, _, prepared = eyes_project
    prepared()
    # milliseconds: the first 9.8 s worth lie within the 10 s file, the rest past its end
    write_gaze(config.project.raw_dir / "003" / "glasses" / "eyes", [(float(ms), 1.0, 1.0, 1, 3.0) for ms in range(0, 40, 2)])
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "work")
    assert result.warnings[-1].severity == "warn" and "times in milliseconds" in result.warnings[-1].message


def test_numbers_that_do_not_read_as_numbers_are_refused_not_dropped(tmp_path):
    folder = tmp_path / "eyes"
    folder.mkdir()
    (folder / "gaze.tsv").write_text("time\tx\ty\n0,04\t1,5\t2\n0,08\t\t\n", encoding="utf-8")
    with pytest.raises(MacawError, match=r"2 time value\(s\) that are not numbers, the first '0,04'"):
        checked_export(TableEyeReader().read(folder, tmp_path / "glasses.mp4"), "table")
    (folder / "gaze.tsv").write_text("time\tx\ty\n0.04\t\t\n0.08\tNaN\t2\n", encoding="utf-8")
    export = checked_export(TableEyeReader().read(folder, tmp_path / "glasses.mp4"), "table")
    assert len(export.samples) == 2 and not export.samples["valid"].any()


def test_the_eyes_folder_is_left_to_the_step_and_its_files_join_the_key(eyes_project):
    config, _, prepared = eyes_project
    recording = recording_of(config)
    assert [item.path.name for item in recording.media] == ["glasses.mp4"]
    assert not any("gaze.csv" in note for note in recording.metadata["setup_notes"])
    inputs = {path.name for path in EyesExtractor(config).inputs_for(recording)}
    assert {"gaze.csv", "eye0.mp4"} <= inputs
    assert EyesExtractor.wanted_by_default(config)


def test_a_worn_camera_names_a_role_and_stays_out_of_the_room(tmp_path):
    from macaw.config.loader import resolve_config, scaffold_project_config
    from setup_helpers import camera, write_setup

    project = tmp_path / "project.yaml"
    scaffold_project_config(project, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(project, cameras={"room": camera(), "glasses": {"worn_by": "grandma"}})
    with pytest.raises(MacawError, match="grandma"):
        resolve_config(project)
    path = write_setup(project, cameras={"room": camera(), "glasses": {"worn_by": "parent", "body": ["child"]}})
    assert resolve_config(project).setup.cameras["glasses"].worn_by == "parent"
    text = path.read_text(encoding="utf-8") + "room:\n  cameras:\n    glasses:\n      at: [1, 1]\n"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(MacawError, match="worn on the head"):
        resolve_config(project)


def test_a_person_wears_one_camera_and_it_never_reads_their_own_face(tmp_path):
    from macaw.config.loader import resolve_config, scaffold_project_config
    from setup_helpers import camera, write_setup

    project = tmp_path / "project.yaml"
    scaffold_project_config(project, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(project, cameras={"room": camera(), "glasses": {"worn_by": "parent"}, "strap": {"worn_by": "parent"}})
    with pytest.raises(MacawError, match="glasses and strap are both worn by parent"):
        resolve_config(project)
    write_setup(project, cameras={"room": camera(["child"]), "glasses": {"worn_by": "parent", "face": ["parent"]}})
    with pytest.raises(MacawError, match="whose face it cannot see"):
        resolve_config(project)


def test_the_methods_say_where_the_gaze_comes_from(eyes_project, tmp_path):
    from macaw.qc.boilerplate import _eyes

    config, _, prepared = eyes_project
    prepared()
    result = EyesExtractor(config).run(recording_of(config), tmp_path / "work")
    text = _eyes(config, result.specs[0], {spec.name for spec in result.specs})
    assert "with the table eye reader" in text and "mean size of the pupil" in text and "first frame of that camera's video" in text


def test_a_worn_camera_read_for_others_says_what_its_head_movement_does(tmp_path):
    from macaw.config.loader import resolve_config, scaffold_project_config
    from macaw.qc.boilerplate import _video
    from setup_helpers import camera, write_setup

    project = tmp_path / "project.yaml"
    scaffold_project_config(project, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(project, cameras={"room": camera(["parent"]), "glasses": {"worn_by": "parent", "body": ["child"]}})
    config = resolve_config(project)
    assert config.setup.worn_moving() == [
        "glasses is worn on parent's head and read for child: speeds, motion energy, head turns and places in its picture "
        "also carry parent's own head movement"
    ]
    assert "The camera glasses was worn on the head of the parent" in _video(config, None, set())
    write_setup(project, cameras={"room": camera(), "glasses": {"worn_by": "parent"}})
    assert resolve_config(project).setup.worn_moving() == []
