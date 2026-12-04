from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from macaw.config.schema import MotionSection  # noqa: E402
from macaw.exceptions import ConfigError  # noqa: E402
from macaw.extractors.video.motion import mea as mea_module  # noqa: E402
from macaw.extractors.video.motion.mea import MEAExtractor, frame_difference_energy, smooth  # noqa: E402
from macaw.project.recording import MediaFile  # noqa: E402
from macaw.store.schema import LONG_TABLE_SCHEMA, validate_frame  # noqa: E402
from macaw.project.recording import Subject
from setup_helpers import video_file, recording_of

FPS = 10.0
SIZE = (320, 240)


def write_video(path: Path, paint, n_frames=20):
    """paint(frame, image) draws on a black picture; MJPG is lossy, so drawings are solid blocks."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for frame in range(n_frames):
        image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        paint(frame, image)
        writer.write(image)
    writer.release()
    return path


def blinking_left(frame, image):
    """A 40x40 block inside the left region, white on even frames."""
    if frame % 2 == 0:
        image[40:80, 40:80] = 255


class TestFrameDifference:
    def test_only_the_region_with_movement_moves(self, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        energy, size = frame_difference_energy(video, {"a": (0, 0, 160, 240), "b": (160, 0, 160, 240)}, threshold=10)
        assert size == SIZE
        assert np.isnan(energy["a"].iloc[0])
        assert energy["a"].iloc[1:].min() > 0
        assert energy["b"].iloc[1:].max() == 0

    def test_the_value_is_the_share_of_the_region_that_changed(self, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        energy, _ = frame_difference_energy(video, {"a": (0, 0, 160, 240)}, threshold=10)
        assert energy["a"].iloc[1:].median() == pytest.approx(1600 / (160 * 240), rel=0.15)

    @pytest.mark.parametrize("threshold", [0, 10, 40])
    def test_the_shares_are_those_of_the_plain_sums(self, tmp_path, threshold):
        rng = np.random.default_rng(threshold)
        video = write_video(tmp_path / "room.avi", lambda frame, image: image.__setitem__(slice(None), rng.integers(0, 256, image.shape, dtype=np.uint8)), n_frames=6)
        boxes = {"a": (0, 0, 160, 240), "b": (100, 50, 120, 90)}
        energy, _ = frame_difference_energy(video, boxes, threshold=threshold)
        capture, expected, previous = cv2.VideoCapture(str(video)), [], None
        while (read := capture.read())[0]:
            grey = cv2.cvtColor(read[1], cv2.COLOR_BGR2GRAY).astype(np.int16)
            if previous is not None:
                moved = np.abs(grey - previous) > threshold
                expected.append([moved.mean(), moved[0:240, 0:160].mean(), moved[50:140, 100:220].mean()])
            previous = grey
        capture.release()
        assert energy[["whole_picture", "a", "b"]].iloc[1:].to_numpy().tolist() == expected

    def test_a_repeated_picture_is_marked_identical(self, tmp_path):
        video = write_video(tmp_path / "room.avi", lambda frame, image: None)
        energy, _ = frame_difference_energy(video, {"a": (0, 0, 160, 240)}, threshold=10)
        assert energy["identical"].iloc[1:].all() and not energy["identical"].iloc[0]

    def test_only_the_asked_frames_are_read_and_keep_their_numbers(self, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        energy, _ = frame_difference_energy(video, {"a": (0, 0, 160, 240)}, threshold=10, frames=(5, 9))
        assert energy["frame"].tolist() == [5, 6, 7, 8]

    def test_a_region_outside_the_picture_is_refused(self, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        with pytest.raises(ConfigError, match="outside"):
            frame_difference_energy(video, {"a": (400, 0, 50, 50)}, threshold=10)


class TestSmooth:
    def test_under_two_frames_leaves_it_alone(self):
        series = pd.Series([0.0, 1.0, 0.0])
        assert smooth(series, 1).tolist() == [0.0, 1.0, 0.0]

    def test_a_centred_mean(self):
        assert smooth(pd.Series([0.0, 3.0, 0.0, 0.0]), 3).tolist() == pytest.approx([1.5, 1.0, 1.0, 0.0])

    def test_each_part_kept_is_smoothed_on_its_own(self):
        series = pd.Series([0.0, 3.0, 0.0, 6.0, 0.0])
        # a cut between the third and fourth frames
        assert smooth(series, 3, [0, 0, 0, 1, 1]).tolist() == pytest.approx([1.5, 1.0, 1.5, 3.0, 3.0])


def media(path, subject_id=None, offset_s=0.0):
    return video_file(path, (subject_id,) if subject_id else ("parent", "child"), fps=FPS, offset_s=offset_s)


def recording(files, rois):
    return recording_of(files, [Subject(subject_id=name, role=name, roi=rois.get(name)) for name in ("parent", "child")])


@pytest.fixture
def run(monkeypatch, tmp_path):
    def build(files, rois, *, start=0.0, duration=1.9, smoothing_s=0.0):
        monkeypatch.setattr(
            mea_module, "apply_prep_timing", lambda config, rec: SimpleNamespace(cuts=[], t_origin_s=start, duration_s=duration)
        )
        extractor = MEAExtractor(SimpleNamespace(motion=MotionSection(threshold=10, smoothing_s=smoothing_s)))
        return extractor.run(recording(files, rois), tmp_path)

    return build


class TestExtractor:
    def test_every_person_needs_a_region(self, run, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        with pytest.raises(ConfigError, match="child"):
            run([media(video)], {"parent": (0, 0, 160, 240)})

    def test_rows_and_manifest(self, run, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        result = run([media(video)], {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)})
        validate_frame(result.rows, LONG_TABLE_SCHEMA, "long table")
        assert {spec.name for spec in result.specs} == set(result.rows.feature) == {
            "motion_energy", "motion_energy_raw", "picture_change", "picture_frozen"
        }
        energy = result.rows[result.rows.feature == "motion_energy"]
        moved = energy.groupby("subject_id")["value"].max()
        assert moved["parent"] > 0 and moved["child"] == 0
        assert any(w.subject_id == "child" and "nothing moved" in w.message for w in result.warnings)

    def test_a_region_is_read_on_the_persons_own_camera(self, run, tmp_path):
        room = write_video(tmp_path / "room.avi", lambda frame, image: None)
        own = write_video(tmp_path / "parent.avi", blinking_left)
        files = [media(room), media(own, "parent")]
        result = run(files, {"parent": (0, 0, 160, 240), "child": (0, 0, 160, 240)})
        energy = result.rows[result.rows.feature == "motion_energy"]
        moved = energy.groupby("subject_id")["value"].max()
        assert moved["parent"] > 0 and moved["child"] == 0

    def test_time_is_on_the_recording_clock_and_cut_to_the_window(self, run, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        rois = {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)}
        rows = run([media(video, offset_s=1.0)], rois, start=1.5, duration=0.5).rows
        assert rows.t_start.min() == pytest.approx(1.5)
        assert rows.t_start.max() == pytest.approx(2.0)

    def test_the_first_frame_of_the_part_is_compared_with_the_frame_before(self, run, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        rois = {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)}
        rows = run([media(video, offset_s=1.0)], rois, start=1.5, duration=0.5).rows
        first = rows[(rows.subject_id == "parent") & (rows.t_start == rows.t_start.min())]
        assert first.value.notna().all() and first.value.iloc[0] > 0

    def test_a_region_reaching_outside_is_cut_and_reported(self, run, tmp_path):
        video = write_video(tmp_path / "room.avi", blinking_left)
        result = run([media(video)], {"parent": (-20, 0, 180, 240), "child": (160, 0, 200, 240)})
        clipped = {w.subject_id for w in result.warnings if "outside" in w.message}
        assert clipped == {"parent", "child"}

    def test_the_lights_going_on_is_reported(self, run, tmp_path):
        def flash(frame, image):
            if frame == 10:
                image[:] = 255

        video = write_video(tmp_path / "room.avi", flash)
        result = run([media(video)], {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)})
        assert any("whole picture" in w.message and "2 frame" in w.message for w in result.warnings)

    def test_smoothing_spreads_a_single_change(self, run, tmp_path):
        def once(frame, image):
            if frame >= 10:
                image[40:80, 40:80] = 255

        video = write_video(tmp_path / "room.avi", once)
        rois = {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)}
        raw = run([media(video)], rois).rows
        smoothed = run([media(video)], rois, smoothing_s=0.5).rows
        count = lambda rows, feature="motion_energy": int(
            (rows[(rows.subject_id == "parent") & (rows.feature == feature)].value > 0).sum()
        )
        assert count(raw) == 1 and count(smoothed) == 5
        assert count(smoothed, "motion_energy_raw") == 1

    def test_whole_picture_changes_and_frozen_frames_are_rows(self, run, tmp_path):
        def flash_then_freeze(frame, image):
            if frame < 15:
                blinking_left(frame, image)
            if frame == 5:
                image[:] = 255

        video = write_video(tmp_path / "room.avi", flash_then_freeze)
        result = run([media(video)], {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)}, duration=1.9)
        rows = result.rows[result.rows.subject_id == "parent"]
        change = rows[rows.feature == "picture_change"]
        assert (change.value > 0.5).sum() == 2
        frozen = rows[rows.feature == "picture_frozen"].sort_values("t_start")
        assert frozen.value.iloc[-1] == 1.0 and frozen.value.iloc[1:10].eq(0).all()
        assert any("same picture" in w.message for w in result.warnings)


def test_a_project_without_regions_does_not_run_motion_energy_unasked():
    from types import SimpleNamespace

    from macaw.extractors.video.motion.mea import MEAExtractor

    assert not MEAExtractor.wanted_by_default(SimpleNamespace(motion=SimpleNamespace(rois={})))
    assert MEAExtractor.wanted_by_default(SimpleNamespace(motion=SimpleNamespace(rois={"parent": (0, 0, 10, 10)})))


@pytest.mark.parametrize("setting", [{"threshold": -1}, {"threshold": 255}, {"smoothing_s": -0.5}])
def test_motion_settings_outside_their_range_are_refused(setting):
    from pydantic import ValidationError

    from macaw.config.schema import MotionSection

    with pytest.raises(ValidationError):
        MotionSection(**setting)


def test_a_stretch_cut_out_is_neither_movement_nor_a_jump_nor_a_stall(monkeypatch, tmp_path):
    def black_from_8_to_11(frame, image):
        if not 8 <= frame < 12:
            image[:] = 120
            blinking_left(frame, image)

    video = write_video(tmp_path / "room.avi", black_from_8_to_11)
    monkeypatch.setattr(mea_module, "apply_prep_timing", lambda config, rec: SimpleNamespace(cuts=[[0.8, 1.2]], t_origin_s=0.0, duration_s=1.9))
    extractor = MEAExtractor(SimpleNamespace(motion=MotionSection(threshold=10, smoothing_s=0.0)))
    result = extractor.run(recording([media(video)], {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)}), tmp_path)
    raw = result.rows[(result.rows.feature == "motion_energy_raw") & (result.rows.subject_id == "parent")]
    by_frame = dict(zip((raw.t_start * FPS).round().astype(int), raw.value))
    # the frames cut out and the first after them differ from black, not from what the person did
    assert all(np.isnan(by_frame[frame]) for frame in range(8, 13)) and by_frame[13] > 0 and by_frame[7] > 0
    assert not any("whole picture changed" in w.message or "same picture" in w.message for w in result.warnings)


def test_smoothing_stays_within_each_part_kept(monkeypatch, tmp_path):
    def black_from_8_to_11(frame, image):
        if not 8 <= frame < 12:
            image[:] = 120
            blinking_left(frame, image)

    video = write_video(tmp_path / "room.avi", black_from_8_to_11)
    monkeypatch.setattr(mea_module, "apply_prep_timing", lambda config, rec: SimpleNamespace(cuts=[[0.8, 1.2]], t_origin_s=0.0, duration_s=1.9))
    extractor = MEAExtractor(SimpleNamespace(motion=MotionSection(threshold=10, smoothing_s=1.4)))
    rows = extractor.run(recording([media(video)], {"parent": (0, 0, 160, 240), "child": (160, 0, 160, 240)}), tmp_path).rows
    parent = rows[rows.subject_id == "parent"]

    def by_frame(feature):
        own = parent[parent.feature == feature]
        return dict(zip((own.t_start * FPS).round().astype(int), own.value))

    raw, smoothed = by_frame("motion_energy_raw"), by_frame("motion_energy")
    # 14 frames about frame 7 reach frame 13, after the cut; only those before it count
    assert smoothed[7] == pytest.approx(np.nanmean([raw[frame] for frame in range(0, 8)]))
    assert all(np.isnan(smoothed[frame]) for frame in range(8, 13))
