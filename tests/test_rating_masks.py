from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from test_rating_frames import TestRun as FramedRun, sent_pictures, tiny_video
from test_ratings import project, rate, server  # noqa: F401

from macaw.coding.llm import rate as module
from macaw.coding.llm import rating_frames, rating_masks
from macaw.coding.llm.prompts import build_rating_prompt
from macaw.coding.llm.rating_masks import BOX, NOT_SEEN, OUTLINE, OUTSIDE, RANGE, Body, bodies_at, kept_area, widened
from macaw.coding.scales import RatingScale
from macaw.config.hashing import hash_extractor_config, prepare
from macaw.config.loader import resolve_config
from macaw.project.recording import MediaFile


def joints(frames, box):
    x0, y0, x1, y1 = box
    rows = [(frame, x, y) for frame in frames for x, y in ((x0, y0), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2))]
    return pd.DataFrame(rows, columns=["frame", "x", "y"])


def box_outliner(picture, prompts):
    """An outline exactly round the joints given, as a model that finds the person would draw it."""
    masks = []
    for box, points in prompts:
        mask = np.zeros(SIZE[::-1], dtype=bool)
        x0, y0 = np.floor(points.min(axis=0)).astype(int)
        x1, y1 = np.ceil(points.max(axis=0)).astype(int)
        mask[y0:y1 + 1, x0:x1 + 1] = True
        masks.append(mask)
    return masks


SIZE = (200, 120)


def test_the_frame_whose_joints_are_used_is_the_one_decoded_on_a_camera_with_its_drift_corrected():
    import math
    from pathlib import Path

    own_fps, scale = 30.0, 1.0002
    camera = MediaFile(path=Path("cam.mp4"), kind="video", fps=own_fps / scale, clock_scale=scale, offset_s=2.0)
    for moment in (60.0, 600.0, 1800.0):
        # extract_frame is given the moment on the file's own clock and takes the first frame from half a frame before it
        assert rating_masks.frame_at(camera, moment) == math.ceil(camera.own_time(moment) * own_fps - 0.5 - 1e-9)


class TestBodies:
    def test_a_frame_without_a_person_borrows_the_nearest_box_within_reach_then_the_range(self):
        found = {"parent": joints([10, 14, 20], (10, 10, 50, 90)), "child": joints([10], (100, 30, 140, 90))}
        ranges = {"parent": (5.0, 5.0, 60.0, 100.0), "child": (90.0, 20.0, 150.0, 100.0), "aunt": None}
        here = {body.subject: body for body in bodies_at(found, 10, 5, ranges)}
        assert here["parent"].box_frame == 10 and here["parent"].box == (10, 10, 50, 90) and len(here["parent"].joints) == 3
        assert here["aunt"].box is None and here["aunt"].box_frame is None
        # 14 and 20 are both 3 away from 17: the earlier one lends its box
        later = {body.subject: body for body in bodies_at(found, 17, 5, ranges)}
        assert later["parent"].box_frame == 14
        # the child's only frame is 7 away, past the reach, so the range over the part stands in
        assert later["child"].box_frame is None and later["child"].box == ranges["child"] and later["child"].joints is None

    def test_a_box_is_widened_moved_to_the_crop_and_cut_to_it(self):
        assert widened((10, 10, 30, 50), 0.5, (0, 0), SIZE).tolist() == [0.0, 0.0, 40.0, 70.0]
        assert widened((110, 20, 130, 40), 0.0, (100, 10), (50, 50)).tolist() == [10.0, 10.0, 30.0, 30.0]
        assert widened((300, 10, 320, 30), 0.1, (0, 0), SIZE) is None


class TestKeptArea:
    picture = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)

    def test_an_outline_holding_the_joints_is_kept_grown_by_a_little_and_the_rest_is_not(self):
        bodies = [Body("parent", 3, (20, 10, 60, 110), joints([3], (20, 10, 60, 110))[["x", "y"]].to_numpy())]
        kept, how = kept_area(self.picture, (0, 0), bodies, box_outliner, 0.3)
        assert how == [OUTLINE]
        # grown by 1% of 100 px, so one pixel past the joints; never as far as the widened box
        assert kept[60, 61] and not kept[60, 63] and not kept[60, 10]

    def test_an_outline_missing_most_joints_keeps_the_widened_box_and_a_range_its_own_box(self):
        def missing(picture, prompts):
            return [np.zeros(SIZE[::-1], dtype=bool) for _ in prompts]

        bodies = [
            Body("parent", 3, (20, 20, 60, 100), joints([3], (20, 20, 60, 100))[["x", "y"]].to_numpy()),
            Body("child", None, (120.0, 30.0, 160.0, 90.0)), Body("aunt", None, None), Body("guest", 3, (500, 10, 520, 30), np.array([[510.0, 20.0]])),
        ]
        kept, how = kept_area(self.picture, (0, 0), bodies, missing, 0.25)
        assert how == [BOX, RANGE, NOT_SEEN, OUTSIDE]
        # the box widened by a quarter of its sides each way, and the range as it is
        assert kept[10, 10] and kept[110, 70] and not kept[5, 5]
        assert kept[30, 120] and kept[90, 160] and not kept[29, 120] and not kept[60, 161]

    def test_specks_apart_from_the_outline_are_dropped(self):
        def specked(picture, prompts):
            [mask] = box_outliner(picture, prompts)
            mask[2, 190] = True
            return [mask]

        bodies = [Body("parent", 3, (20, 10, 60, 110), joints([3], (20, 10, 60, 110))[["x", "y"]].to_numpy())]
        kept, _ = kept_area(self.picture, (0, 0), bodies, specked, 0.3)
        assert not kept[2, 190]


class TestPrompt:
    def test_the_instructions_say_what_the_grey_is_only_where_people_were_kept(self):
        scale = RatingScale(scale="warmth", person="parent", low=1, high=5, definition="Warm.")
        lines = pd.DataFrame({"speaker": ["parent"], "t_start": [0.0], "t_end": [1.0], "gap_before": [None], "text": ["Hi"]})
        frames = [(0.0, "f00001.jpg")]
        system, _ = build_rating_prompt(scale, lines, people=["parent", "child"], minutes=1.0, show=[], frames=frames, every_s=3.0, kept=("child", "parent"))
        assert "everything but the child and the parent is painted over in plain grey" in system
        plain, _ = build_rating_prompt(scale, lines, people=["parent", "child"], minutes=1.0, show=[], frames=frames, every_s=3.0)
        assert "grey" not in plain
        alone, _ = build_rating_prompt(scale, lines, people=["parent", "child"], minutes=1.0, show=[], frames=frames, every_s=3.0, transcript=False, kept=("child",))
        assert "everything but the child is painted over in plain grey" in alone


class FakeTracker:
    name, default_model = "sam3", "facebook/sam3"

    def __init__(self):
        self.asked, self.released = [], 0

    def outline_picture(self, picture, prompts, *, device, model):
        self.asked.append(len(prompts))
        masks = []
        for _, points in prompts:
            mask = np.zeros(picture.shape[:2], dtype=bool)
            x0, y0 = np.floor(points.min(axis=0)).astype(int)
            x1, y1 = np.ceil(points.max(axis=0)).astype(int)
            mask[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] = True
            masks.append(mask)
        return masks

    def let_go(self):
        self.released += 1


def _as_part(path):
    import base64

    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()}}


# on the 320 x 240 test video at 10 frames a second: the parent missing from frames 45 to 60, the child after 8 s
PARENT, CHILD = (20, 40, 100, 200), (200, 60, 280, 200)


def named(config, recording, camera, start, end):
    parent = joints([frame for frame in range(300) if not 45 <= frame <= 60], PARENT)
    child = joints(range(80), CHILD)
    return {"child": child, "parent": parent}


def boxes(config, recording, camera, start, end):
    rows = [("parent", frame, *PARENT) for frame in range(300)] + [("child", frame, *CHILD) for frame in range(80)]
    return pd.DataFrame(rows, columns=["subject_id", "frame", "x0", "y0", "x1", "y1"])


class TestRun:
    def kept(self, monkeypatch, tmp_path, server, **frames):
        config = FramedRun().framed(tmp_path, server, frames={"every_s": 5.0, "keep": "people", **frames})
        camera = MediaFile(tiny_video(tmp_path / "room.mp4", "color=c=white"), "video", device="room", fps=10.0)
        tracker = FakeTracker()
        monkeypatch.setattr(module, "apply_prep_timing", lambda config, recording: None)
        monkeypatch.setattr(module, "frame_camera", lambda recording: camera)
        monkeypatch.setattr(module, "body_boxes", boxes)
        monkeypatch.setattr(rating_frames, "body_boxes", boxes)
        monkeypatch.setattr(rating_masks, "named_joints", named)
        monkeypatch.setattr(module.RatingExtractor, "outliner", lambda self: (tracker, None))
        return config, tracker

    def test_frames_keep_the_named_people_and_paint_the_rest_grey(self, monkeypatch, tmp_path, server):
        config, tracker = self.kept(monkeypatch, tmp_path, server)
        result = rate(monkeypatch, config, "seen", window=(0.0, 24.0))
        assert tracker.released == 1 and tracker.asked == [2, 2, 1, 1, 1, 1]
        table = pd.read_parquet(result.artifacts["frames_kept.parquet"]).set_index(["t", "subject_id"])
        assert table.loc[(0.0, "parent"), "kept"] == OUTLINE and table.loc[(0.0, "parent"), "box_frame"] == 0
        # at 5 s the parent's box comes from frame 44, 6 frames off
        assert table.loc[(5.0, "parent"), "kept"] == OUTLINE and table.loc[(5.0, "parent"), "box_frame"] == 44
        assert table.loc[(10.0, "child"), "kept"] == RANGE and pd.isna(table.loc[(10.0, "child"), "box_frame"])
        [picture] = sent_pictures(server.requests[0])[:1]
        crop = rating_frames.people_box(boxes(None, None, None, 0, 0), 0.1, 320, 240)
        pixels = np.asarray(picture, dtype=int)

        def at(x, y):
            return pixels[y - crop[1], x - crop[0]]

        # white inside each person at 0 s, grey between them and beside them
        assert (at(60, 120) > 240).all() and (at(240, 120) > 240).all()
        assert (abs(at(150, 120) - 128) < 8).all() and (abs(at(10, 120) - 128) < 8).all()
        [told] = [warning.message for warning in result.warnings if warning.check == "rating_frames_kept"]
        assert told.startswith("the analysed window: 5 frames of 2 people, 10 in all: 7 outlines by sam3 (facebook/sam3)")
        assert "1 with a body box borrowed from a frame within 1 s" in told
        assert "3 kept by the person's range over the part as no frame within 1 s had them" in told
        assert "everything but the child and the parent is painted over in plain grey" in server.requests[0]["messages"][0]["content"]
        crop_said = __import__("json").loads(result.artifacts["frames_crop.json"].read_text(encoding="utf-8"))
        assert crop_said["kept"]["people"] == ["child", "parent"] and result.artifacts["frames_crop.jpg"].is_file()
        # each frame kept as the model was shown it, named in both tables
        folder = result.artifacts["frames_kept"]
        files = table.reset_index().groupby("t")["file"].first()
        assert sorted(path.name for path in folder.iterdir()) == sorted(files)
        shown = pd.read_parquet(result.artifacts["frames.parquet"])
        assert set(shown.loc[shown["shown"], "frame"]) == set(files)
        assert (np.asarray(Image.open(folder / files[0.0]).convert("RGB"), dtype=int) == pixels).all()

    def test_scaled_frames_are_cut_and_scaled_as_unpainted_ones_so_the_people_look_the_same(self, monkeypatch, tmp_path, server):
        config, _ = self.kept(monkeypatch, tmp_path, server, long_side=160)
        # colours changing smoothly, as in a filmed room
        video = tiny_video(tmp_path / "pattern.mp4", "gradients=speed=0.01")
        camera = MediaFile(video, "video", device="room", fps=10.0)
        monkeypatch.setattr(module, "frame_camera", lambda recording: camera)
        rate(monkeypatch, config, "seen", window=(0.0, 24.0))
        painted = np.asarray(sent_pictures(server.requests[0])[0], dtype=float)
        crop = rating_frames.Crop(rating_frames.people_box(boxes(None, None, None, 0, 0), 0.1, 320, 240), "people", 320, 240)
        [plain] = rating_frames.take_frames(camera, [0.0], crop, 160, tmp_path / "plain", 30.0).values()
        unpainted = np.asarray(sent_pictures({"messages": [{"content": [_as_part(plain)]}]})[0], dtype=float)
        assert painted.shape == unpainted.shape
        scale = painted.shape[1] / (crop.box[2] - crop.box[0])
        # inside the parent, well clear of the grey
        x0, y0 = int((PARENT[0] + 10 - crop.box[0]) * scale), int((PARENT[1] + 20 - crop.box[1]) * scale)
        x1, y1 = int((PARENT[2] - 10 - crop.box[0]) * scale), int((PARENT[3] - 20 - crop.box[1]) * scale)
        assert np.abs(painted[y0:y1, x0:x1] - unpainted[y0:y1, x0:x1]).mean() < 0.8

    def test_keeping_people_waits_for_them_to_be_named_and_alone_changes_the_key(self, monkeypatch, tmp_path, server):
        config, _ = self.kept(monkeypatch, tmp_path, server)
        plain = resolve_config(project(tmp_path / "plain", {"seen": {"scales": "names.yaml", "frames": {"every_s": 5.0}}}))
        step = module._VERSIONS["seen"]
        assert "pose.review" in step.dependencies(config) and "pose.review" not in step.dependencies(plain)
        frames = prepare(plain)[0]["coding"]["ratings"]["seen"]["frames"]
        # a version that does not keep people hashes as it did before the setting was added
        assert "keep" not in frames
        assert hash_extractor_config(config, "coding.rate.seen") != hash_extractor_config(
            config.model_copy(update={"coding": config.coding.model_copy(update={"ratings": {
                "seen": config.coding.ratings["seen"].model_copy(update={"frames": config.coding.ratings["seen"].frames.model_copy(update={"keep": None})})
            }})}), "coding.rate.seen",
        )

    def test_only_a_version_keeping_people_fetches_weights_and_sam2_standing_in_is_keyed_and_told(self, monkeypatch, tmp_path, server):
        from macaw.execution.models import fetching_steps
        from macaw.extractors.video.objects import track as track_module
        from macaw.project.recording import build_recording

        config, _ = self.kept(monkeypatch, tmp_path, server)
        plain = resolve_config(project(tmp_path / "plain", {"seen": {"scales": "names.yaml", "frames": {"every_s": 5.0}}}))
        assert fetching_steps(["coding.rate.seen"], config) == ["coding.rate.seen"] and fetching_steps(["coding.rate.seen"], plain) == []
        step = module._VERSIONS["seen"](config)
        recording = build_recording("r1", config)
        monkeypatch.setattr(track_module, "_CHOSEN", {})
        monkeypatch.setattr(track_module, "_sam3_missing", lambda model: "")
        with_sam3 = step.extra_key(recording)
        monkeypatch.setattr(track_module, "_CHOSEN", {})
        monkeypatch.setattr(track_module, "_sam3_missing", lambda model: "No access.")
        models = track_module.object_models(config.objects)
        assert step.extra_key(recording) != with_sam3 and models.tracker == "sam2"
        assert "the people its frames keep are outlined with sam2 instead. No access." in models.outline_note()

    def test_a_recording_the_excerpts_mark_nothing_of_is_left_unrated_without_waking_the_outline_model(self, monkeypatch, tmp_path, server):
        config, tracker = self.kept(monkeypatch, tmp_path, server)
        pd.DataFrame([("r2", "warmth", 0.0, 60.0)], columns=["recording", "scale", "start_s", "end_s"]).to_csv(tmp_path / "excerpts.csv", index=False)
        version = config.coding.ratings["seen"].model_copy(update={"excerpts": tmp_path / "excerpts.csv"})
        config = config.model_copy(update={"coding": config.coding.model_copy(update={"ratings": {"seen": version}})})
        result = rate(monkeypatch, config, "seen", window=(0.0, 24.0))
        ratings = pd.read_parquet(result.artifacts["ratings.parquet"])
        assert ratings["score"].isna().all() and not server.requests and tracker.asked == [] and tracker.released == 0

    def test_only_frames_sent_to_the_model_are_kept_and_told_of(self, monkeypatch, tmp_path, server):
        config, _ = self.kept(monkeypatch, tmp_path, server)
        # flow's stretch has frames but no line, so no prompt goes out with them
        marked = [("r1", "warmth", 0.0, 8.0), ("r1", "flow", 10.0, 18.0)]
        pd.DataFrame(marked, columns=["recording", "scale", "start_s", "end_s"]).to_csv(tmp_path / "excerpts.csv", index=False)
        version = config.coding.ratings["seen"].model_copy(update={"excerpts": tmp_path / "excerpts.csv"})
        config = config.model_copy(update={"coding": config.coding.model_copy(update={"ratings": {"seen": version}})})
        result = rate(monkeypatch, config, "seen", window=(0.0, 24.0))
        frames = pd.read_parquet(result.artifacts["frames.parquet"])
        sent = frames[frames["shown"]]
        assert set(sent["scale"]) == {"warmth"} and set(frames.loc[~frames["shown"], "scale"]) == {"flow"}
        table = pd.read_parquet(result.artifacts["frames_kept.parquet"])
        assert set(table["file"]) == set(sent["frame"]) and set(table["t"]) == set(sent["from_t"])
        assert sorted(path.name for path in result.artifacts["frames_kept"].iterdir()) == sorted(set(sent["frame"]))
        [told] = [warning.message for warning in result.warnings if warning.check == "rating_frames_kept"]
        assert told.startswith(f"the analysed window: {sent['from_t'].nunique()} frames of 2 people")

    def test_no_one_named_on_the_camera_stops_the_frames_from_being_all_grey(self, monkeypatch, tmp_path, server):
        from macaw.exceptions import InputNotFoundError

        config, _ = self.kept(monkeypatch, tmp_path, server, crop="whole")
        empty = pd.DataFrame(columns=["subject_id", "frame", "x0", "y0", "x1", "y1"])
        monkeypatch.setattr(module, "body_boxes", lambda *args: empty)
        monkeypatch.setattr(rating_frames, "body_boxes", lambda *args: empty)
        with pytest.raises(InputNotFoundError, match="no one is named there"):
            rate(monkeypatch, config, "seen", window=(0.0, 24.0))


class TestReports:
    def test_the_methods_say_how_the_people_were_kept_and_a_version_without_keep_says_nothing_of_it(self):
        from types import SimpleNamespace

        from macaw.qc.boilerplate import _rating

        params = {
            "rating": "seen", "scales": "talk", "n_scales": 3, "provider": "ollama", "model": "m", "show": ["timing"], "n_samples": 1,
            "temperature": 0.0, "frames": {"every_s": 3.0, "crop": "people", "margin": 0.1},
        }
        assert "grey" not in _rating(None, SimpleNamespace(params=params, backend_version="m"), {})
        params["frames"] |= {"keep": "people", "keep_model": "sam3 (facebook/sam3)", "keep_widen": 0.3}
        text = _rating(None, SimpleNamespace(params=params, backend_version="m"), {})
        assert "everything but the people named on the camera was painted mid-grey" in text
        assert "by sam3 (facebook/sam3)" in text and "widened by 30% on each side" in text and "within 1 s" in text

    def test_the_quality_report_gives_how_the_people_of_each_part_were_kept(self, monkeypatch, tmp_path, server):
        from macaw.project.layout import layout_for
        from macaw.qc.report import _kept_frames, _rating_frames

        import shutil

        config, _ = TestRun().kept(monkeypatch, tmp_path, server)
        result = rate(monkeypatch, config, "seen", window=(0.0, 24.0))
        # where the runner puts them once the task has finished
        folder = layout_for(config).artifacts_dir("r1", "coding.rate.seen")
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("frames_crop.json", "frames_crop.jpg", "frames_kept.parquet"):
            shutil.copy(result.artifacts[name], folder / name)
        shutil.copytree(result.artifacts["frames_kept"], folder / "frames_kept")
        [row] = [row for row in _rating_frames(config, layout_for(config), "r1") if row["what"].startswith("People kept")]
        assert row["decided"].startswith("child, parent, outlined by sam3 (facebook/sam3); 5 frames of 2 people, 10 in all")
        assert "frames_kept.parquet" in row["decided"] and "frames_crop.jpg" in row["decided"] and "frames_kept," in row["decided"]
        assert row["href"] == "#Frames"
        # the frames where the child was kept by its range, and the two where everyone was outlined
        page = layout_for(config).qc_report_path("r1")
        other, outlined = _kept_frames(config, layout_for(config), "r1", page)
        assert other["reason"] == "rating seen: someone kept by a box or a range, not an outline"
        assert [shot["caption"] for shot in other["shots"]] == [f"{t:.1f} s: child kept by the range, parent outlined" for t in (10, 15, 20)]
        assert outlined["reason"] == "rating seen: everyone outlined, 2 of 2" and len(outlined["shots"]) == 2
        assert all((page.parent / shot["href"]).is_file() for shot in other["shots"] + outlined["shots"])
        # frames lent by another recording are told at its time, named
        crop = __import__("json").loads((folder / "frames_crop.json").read_text(encoding="utf-8")) | {"from_recording": "r9"}
        (folder / "frames_crop.json").write_text(__import__("json").dumps(crop), encoding="utf-8")
        other, _ = _kept_frames(config, layout_for(config), "r1", page)
        assert other["shots"][0]["caption"] == "r9 at 10.0 s: child kept by the range, parent outlined"
