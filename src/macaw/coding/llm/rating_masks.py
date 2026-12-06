"""A rating's frames kept to the people named on the camera: each one's outline, found in the frame from their body box
and joints by the image model of objects.tracker, and everything else painted mid-grey."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.config.schema import MacawConfig
from macaw.exceptions import InputNotFoundError, UnreadableMediaError
from macaw.media.ffmpeg import extract_frame
from macaw.project.layout import layout_for
from macaw.project.recording import MediaFile, Recording

KEPT_NAME = "frames_kept.parquet"
# the frames as the model was shown them, named as the file column of KEPT_NAME and the frame column of frames.parquet give
KEPT_FRAMES = "frames_kept"
GREY = 128
# raised when how the outlines are found or what is kept of them changes, so the versions that keep people run again
MASK_VERSION = "4"
# share each side of a body's joint box is widened by before the model is given it
WIDEN = {"sam3": 0.3, "sam2": 0.1, "edgetam": 0.3}
# share of a body's height an outline is grown by, so that hair and the edges of clothes stay
_GROW = 0.01
# an outline leaving out this share of the person's joints or more missed them, and the widened box is kept instead
_MISSED = 0.5
# s either side of a frame within which a person's body box is borrowed from the nearest frame that has one
BORROW_S = 1.0
OUTLINE, BOX, RANGE, NOT_SEEN, OUTSIDE = "outline", "box", "range", "not seen", "outside the picture"
KEPT_COLUMNS = ["t", "video", "frame", "file", "subject_id", "kept", "box_frame", "x0", "y0", "x1", "y1"]


@dataclass
class Body:
    """Where one named person is looked for in one frame, in the video's pixels: the joints of the frame the box comes
    from, or the range they were in over the part where no frame near has them."""

    subject: str
    box_frame: int | None
    box: tuple[float, float, float, float] | None
    joints: np.ndarray | None = None


def frame_at(camera: MediaFile, moment: float) -> int:
    from macaw.coding.llm.rating_frames import taken_frame

    if not camera.fps:
        raise UnreadableMediaError(f"{camera.name}: no frame rate, so its frames cannot be matched to the people's joints")
    return taken_frame(camera, moment)


def named_joints(config: MacawConfig, recording: Recording, camera: MediaFile, start: float, end: float) -> dict[str, pd.DataFrame]:
    """frame, x, y of each placed joint of each person named on the camera from start to end, by person."""
    from macaw.extractors.video.pose.keypoints import PoseExtractor
    from macaw.store import keypoints as keypoints_store

    path = layout_for(config, create=False).keypoints_path(recording.recording_id) / f"{PoseExtractor.name}.parquet"
    if not path.exists():
        return {}
    points = keypoints_store.read_keypoints(path, recording_id=recording.recording_id, t_range=(start, end))
    points = points[(points["video"] == camera.name) & points["subject_id"].notna() & points["x"].notna() & points["y"].notna()]
    points = points[["subject_id", "frame", "x", "y"]].astype({"subject_id": str, "frame": int, "x": float, "y": float})
    return {person: rows[["frame", "x", "y"]] for person, rows in points.groupby("subject_id", sort=True)}


def bodies_at(joints: dict[str, pd.DataFrame], frame: int, reach: int, ranges: dict[str, tuple | None]) -> list[Body]:
    """Each person ranges names, in one frame: the box round their joints in it, else in the nearest frame within reach
    (the earlier of two as near), else the range they were in, else none."""
    found = []
    for person, span in ranges.items():
        own = joints.get(person)
        near = own[(own["frame"] - frame).abs() <= reach] if own is not None else pd.DataFrame(columns=["frame", "x", "y"])
        if near.empty:
            found.append(Body(person, None, span))
            continue
        gap = (near["frame"] - frame).abs()
        chosen = int(near.loc[gap == gap.min(), "frame"].min())
        points = near.loc[near["frame"] == chosen, ["x", "y"]].to_numpy(dtype=float)
        box = (points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max())
        found.append(Body(person, chosen, box, points))
    return found


def person_ranges(boxes: pd.DataFrame, people: list[str], margin: float, width: int, height: int) -> dict[str, tuple | None]:
    """Each person's range over a part, the union of their body boxes as the crop takes the people's, or None unseen."""
    from macaw.coding.llm.rating_frames import people_box

    ranges = {}
    for person in people:
        own = boxes[boxes["subject_id"] == person]
        ranges[person] = tuple(float(value) for value in people_box(own, margin, width, height)) if not own.empty else None
    return ranges


def widened(box, share: float, origin: tuple[int, int], size: tuple[int, int], scale: tuple[float, float] = (1.0, 1.0)) -> np.ndarray | None:
    """The box widened by share of its sides on each, moved to a picture cut from the video at origin and scaled by
    scale, and cut to it; None where nothing of it is in the picture."""
    x0, y0, x1, y1 = box
    wide, high = (x1 - x0) * share, (y1 - y0) * share
    left, top = (x0 - wide - origin[0]) * scale[0], (y0 - high - origin[1]) * scale[1]
    right, bottom = (x1 + wide - origin[0]) * scale[0], (y1 + high - origin[1]) * scale[1]
    width, height = size
    if right < 0 or bottom < 0 or left > width - 1 or top > height - 1:
        return None
    return np.array([max(left, 0.0), max(top, 0.0), min(right, width - 1.0), min(bottom, height - 1.0)])


def _filled(box: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    mask = np.zeros((size[1], size[0]), dtype=bool)
    x0, y0, x1, y1 = (int(round(value)) for value in box)
    mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask


def _grown(mask: np.ndarray, pixels: int) -> np.ndarray:
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def kept_area(
    picture: np.ndarray, origin: tuple[int, int], bodies: list[Body], outliner, widen: float, scale: tuple[float, float] = (1.0, 1.0),
) -> tuple[np.ndarray, list[str]]:
    """Where the picture keeps the people, a picture cut from the video at origin and scaled by scale; and how each body
    was kept: by its outline, by its widened box where the outline missed its joints, by its range, or not at all."""
    from macaw.extractors.video.objects.outline import without_specks

    size = (picture.shape[1], picture.shape[0])
    kept = np.zeros(picture.shape[:2], dtype=bool)
    how = [NOT_SEEN] * len(bodies)
    asked = []
    for index, body in enumerate(bodies):
        if body.box is None:
            continue
        box = widened(body.box, widen if body.joints is not None else 0.0, origin, size, scale)
        if box is None:
            how[index] = OUTSIDE
        elif body.joints is None:
            kept |= _filled(box, size)
            how[index] = RANGE
        else:
            asked.append((index, box, (body.joints - np.asarray(origin, dtype=float)) * np.asarray(scale, dtype=float)))
    masks = outliner(picture, [(box, points) for _, box, points in asked]) if asked else []
    for (index, box, points), mask in zip(asked, masks):
        xs = np.clip(np.round(points[:, 0]).astype(int), 0, size[0] - 1)
        ys = np.clip(np.round(points[:, 1]).astype(int), 0, size[1] - 1)
        if not mask.any() or 1.0 - mask[ys, xs].mean() >= _MISSED:
            kept |= _filled(box, size)
            how[index] = BOX
            continue
        tall = float(points[:, 1].max() - points[:, 1].min())
        kept |= _grown(without_specks(mask), max(int(round(_GROW * tall)), 1))
        how[index] = OUTLINE
    return kept, how


def painted(picture: np.ndarray, kept: np.ndarray) -> np.ndarray:
    shown = picture.copy()
    shown[~kept] = GREY
    return shown


def read_picture(path: Path) -> tuple[np.ndarray, dict]:
    """The picture's pixels, and for a JPEG how it was encoded, to save it again with nearly no loss."""
    from PIL import Image, JpegImagePlugin, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            encoded = {"qtables": opened.quantization, "subsampling": JpegImagePlugin.get_sampling(opened)} if opened.format == "JPEG" else {}
            return np.asarray(opened.convert("RGB")), encoded
    except (OSError, UnidentifiedImageError) as error:
        raise UnreadableMediaError(f"{path}: {error}") from None


def write_picture(picture: np.ndarray, dest: Path, encoded: dict) -> Path:
    from PIL import Image

    Image.fromarray(picture).save(dest, "JPEG", **(encoded or {"quality": 95}))
    return dest


class PeopleKept:
    """Takes a rating's frames with only the named people left, from one camera of one recording."""

    def __init__(self, config: MacawConfig, recording: Recording, camera: MediaFile, outliner, widen: float, margin: float):
        self.camera, self.outliner, self.widen, self.margin = camera, outliner, widen, margin
        self.config, self.recording = config, recording
        self.reach = max(int(round(BORROW_S * (camera.fps or 0.0))), 0)

    def take(
        self, crop, times: list[float], parts: dict[float, tuple[float, float]], long_side: int | None, directory: Path, length_s: float,
    ) -> tuple[dict[float, Path | None], pd.DataFrame]:
        """Each moment's frame as take_frames takes it, painted, by moment; and a row per moment and person on how they
        were kept. parts gives each moment the part rated whose people and ranges it shows."""
        from macaw.coding.llm.rating_frames import body_boxes

        directory.mkdir(parents=True, exist_ok=True)
        taken: dict[float, Path | None] = {}
        rows = []
        spans = sorted(set(parts.values()))
        boxes = {span: body_boxes(self.config, self.recording, self.camera, *span) for span in spans}
        # everyone named on the camera in any part rated, so a part without one of them says so
        people = sorted({str(person) for found in boxes.values() for person in found["subject_id"]})
        if not people:
            raise InputNotFoundError(
                f"{self.recording.recording_id}: frames.keep: people paints all but the people named on {self.camera.name} grey, but "
                "no one is named there in the part rated; name the people on the camera (pose.review), then run this step again"
            )
        ranged = {span: person_ranges(found, people, self.margin, crop.width, crop.height) for span, found in boxes.items()}
        reach = (min(span[0] for span in spans) - 2 * BORROW_S, max(span[1] for span in spans) + 2 * BORROW_S) if spans else (0.0, 0.0)
        joints = named_joints(self.config, self.recording, self.camera, *reach)
        for index, moment in enumerate(times, 1):
            at = self.camera.own_time(moment)
            if not 0 <= at < length_s:
                taken[moment] = None
                continue
            frame = frame_at(self.camera, moment)
            bodies = bodies_at(joints, frame, self.reach, ranged[parts[moment]])
            # the very frame a version without keep is shown, painted, so the people's pixels stay as they are there
            shown = extract_frame(self.camera.frames_path, at, directory / f"c{index:05d}.jpg", long_side=long_side, crop=crop.box)
            picture, encoded = read_picture(shown)
            shown.unlink(missing_ok=True)
            x0, y0, x1, y1 = crop.box
            scale = (picture.shape[1] / (x1 - x0), picture.shape[0] / (y1 - y0))
            kept, how = kept_area(picture, crop.box[:2], bodies, self.outliner, self.widen, scale)
            taken[moment] = write_picture(painted(picture, kept), directory / f"f{index:05d}.jpg", encoded)
            for body, said in zip(bodies, how):
                rows.append((moment, self.camera.name, frame, taken[moment].name, body.subject, said, body.box_frame, *(body.box or (np.nan,) * 4)))
        table = pd.DataFrame(rows, columns=KEPT_COLUMNS).astype({"box_frame": "Int64"})
        return taken, table

    def preview(self, moment: float, part: tuple[float, float], crop, dest: Path, length_s: float, side: int) -> Path | None:
        """The whole picture at moment painted as the frames are, with the crop drawn on it; None where the video does not reach."""
        from PIL import Image, ImageDraw

        from macaw.coding.llm.rating_frames import body_boxes

        at = min(max(self.camera.own_time(moment), 0.0), max(length_s, 0.0))
        try:
            whole = extract_frame(self.camera.frames_path, at, dest.with_name(f"whole_{dest.stem}.png"))
        except UnreadableMediaError:
            return None
        picture, _ = read_picture(whole)
        whole.unlink(missing_ok=True)
        boxes = body_boxes(self.config, self.recording, self.camera, *part)
        ranges = person_ranges(boxes, sorted({str(person) for person in boxes["subject_id"]}), self.margin, crop.width, crop.height)
        joints = named_joints(self.config, self.recording, self.camera, moment - 2 * BORROW_S, moment + 2 * BORROW_S)
        kept, _ = kept_area(picture, (0, 0), bodies_at(joints, frame_at(self.camera, moment), self.reach, ranges), self.outliner, self.widen)
        image = Image.fromarray(painted(picture, kept))
        # scaled down to side, never up, as the unpainted preview is
        scale = min(side / image.width, 1.0)
        if scale < 1.0:
            image = image.resize((side, max(int(round(image.height * scale)), 1)), Image.LANCZOS)
        x0, y0, x1, y1 = (int(round(value * scale)) for value in crop.box)
        ImageDraw.Draw(image).rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 200, 40), width=max(2, image.width // 320))
        image.save(dest, "JPEG", quality=90)
        return dest


def kept_told(table: pd.DataFrame, parts: dict[float, str], model: str) -> list[tuple[str, str]]:
    """(part, what the quality report says of it): how many of its frames kept each way, by the model named."""
    told = []
    if table.empty:
        return told
    table = table.assign(part=table["t"].map(parts))
    for part, rows in table.groupby("part", sort=True):
        frames = rows["t"].nunique()
        counts = rows["kept"].value_counts()
        borrowed = int((rows["box_frame"].notna() & (rows["box_frame"] != rows["frame"])).sum())
        said = [f"{int(counts.get(OUTLINE, 0))} outlines by {model}"]
        said += [f"{int(counts[BOX])} kept by the widened body box as the outline missed the joints"] if counts.get(BOX) else []
        said += [f"{borrowed} with a body box borrowed from a frame within {BORROW_S:g} s"] if borrowed else []
        said += [f"{int(counts[RANGE])} kept by the person's range over the part as no frame within {BORROW_S:g} s had them"] if counts.get(RANGE) else []
        said += [f"{int(counts[NOT_SEEN])} not kept as the person is not seen in the part"] if counts.get(NOT_SEEN) else []
        said += [f"{int(counts[OUTSIDE])} outside the picture"] if counts.get(OUTSIDE) else []
        people = rows["subject_id"].nunique()
        told.append((part, f"{frames} frames of {people} {'person' if people == 1 else 'people'}, {len(rows)} in all: " + ", ".join(said)))
    return told
