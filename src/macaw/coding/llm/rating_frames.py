"""Frames of the video a rating shows between the lines of its transcript: when they are taken, from which camera, the
one box each recording's frames are cropped to, and who is where in them."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.config.schema import MacawConfig, RatingFrames
from macaw.exceptions import ConfigError, InputNotFoundError, UnreadableMediaError
from macaw.media.ffmpeg import extract_frame
from macaw.project.layout import layout_for
from macaw.project.recording import MediaFile, Recording
from macaw import people_tables

FRAMES_NAME = "frames.parquet"
CROP_NAME = "frames_crop.json"
PREVIEW_NAME = "frames_crop.jpg"
PEOPLE, WHOLE_PICTURE, GIVEN, NO_POSE = "people", "whole", "given", "no pose"
# share of the boxes left out at each edge, so a stray detection does not widen the crop
_OUTLIER = 2.0
# share of the frames two people are both in that may show them the other way round, for a stray detection or a lean
_SWAPPED = 0.05
PREVIEW_SIDE = 960
_TIME_EPSILON = 1e-6
# number: as the prompt gave it where it asks for evidence; from_t: when the frame was taken on from_recording's clock
FRAME_COLUMNS = ["segment", "scale", "number", "frame", "t", "from_recording", "from_t", "wrapped", "video", "video_t", "shown"]
BORROW_COLUMNS = ("recording", "from_recording")


@dataclass
class Crop:
    """The box a recording's frames are cut to, in the video's own pixels, and how it was found."""

    box: tuple[int, int, int, int]
    source: str
    width: int
    height: int
    people: list[str] = field(default_factory=list)

    def as_dict(self, camera: str) -> dict:
        return {"camera": camera, "box": list(self.box), "source": self.source, "width": self.width, "height": self.height, "people": self.people}


def frame_times(start: float, end: float, every_s: float, spans: list[tuple[float, float]] | None = None) -> list[float]:
    """Moments on the recording clock from start up to end, every_s apart; with spans, from the start of each span that
    lies in start to end, within it, a span shorter than every_s still giving one."""
    stretches = [(start, end)] if spans is None else [(max(low, start), min(high, end)) for low, high in spans]
    found: list[float] = []
    for low, high in stretches:
        if high < low:
            continue
        count = max(int(np.ceil((high - low) / every_s - _TIME_EPSILON)), 1)
        found += [low + index * every_s for index in range(count)]
    found.sort()
    return [moment for index, moment in enumerate(found) if index == 0 or moment - found[index - 1] > _TIME_EPSILON]


def on_kept_frames(camera: MediaFile, spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Each span narrowed to the camera's frames in it, its end half a frame past the last, so the frame nearest any
    moment in it is one of them and never a black one of a stretch cut out beside it; a span holding no frame is dropped."""
    if not camera.fps:
        return spans
    narrowed = []
    for low, high in spans:
        first = math.ceil((low - camera.offset_s) * camera.fps - 1e-9)
        last = math.ceil((high - camera.offset_s) * camera.fps - 1e-9) - 1
        if last >= first:
            narrowed.append((first / camera.fps + camera.offset_s, (last + 0.5) / camera.fps + camera.offset_s))
    return narrowed


def taken_frame(camera: MediaFile, moment: float) -> int:
    """The camera's frame extract_frame takes for a moment: the first from half a frame before it."""
    # fps counts frames per second of the recording's clock, so the moment is not first put on the file's own
    return max(math.ceil((moment - camera.offset_s) * camera.fps - 0.5 - 1e-9), 0)


def nearest_frame_cut(camera: MediaFile, moment: float, cuts) -> bool:
    """Whether the frame nearest the moment, the one taken for it, lies in a stretch cut out."""
    from macaw.project.cuts import in_cuts

    if not cuts:
        return False
    if not camera.fps:
        return bool(in_cuts([moment], cuts)[0])
    return bool(in_cuts([taken_frame(camera, moment) / camera.fps + camera.offset_s], cuts)[0])


def read_borrowed(path: Path) -> dict[str, str]:
    """The frames.from table, checked line by line: each recording listed, by the recording whose frames it is shown."""
    path = Path(path)
    if not path.is_file():
        raise InputNotFoundError(f"frames.from table not found: {path}")
    table = people_tables.read_csv(path, dtype=str, keep_default_na=False)
    table.columns = [str(column).strip() for column in table.columns]
    missing = [column for column in BORROW_COLUMNS if column not in table.columns]
    if missing:
        raise ConfigError(f"{path} has no column {', '.join(missing)}; it needs {', '.join(BORROW_COLUMNS)}")
    found: dict[str, str] = {}
    for line, (recording, lender) in enumerate(zip(table["recording"].str.strip(), table["from_recording"].str.strip()), 2):
        if not recording and not lender:
            continue
        if not recording or not lender:
            raise ConfigError(f"{path} line {line}: a row gives both a recording and the recording it takes frames from")
        if recording == lender:
            raise ConfigError(f"{path} line {line}: {recording} would be shown its own frames; leave it out of the table for that")
        if recording in found:
            raise ConfigError(f"{path} line {line}: {recording} is listed twice")
        found[recording] = lender
    return found


def borrowed_moment(moment: float, start: float, low: float, high: float) -> tuple[float, bool]:
    """Where a moment of a part starting at start falls in the other recording's part low to high: as far from its start,
    or, past its end, as far again from its start; and whether it went round."""
    offset, length = moment - start, high - low
    if offset < length - _TIME_EPSILON:
        return low + offset, False
    return low + offset % length, True


def frame_camera(recording: Recording) -> MediaFile:
    """The camera read for most people's bodies, the first in the setup among equals, else the recording's main video."""
    videos = [item for item in recording.media if item.kind == "video"]
    if not videos:
        raise UnreadableMediaError(f"{recording.recording_id}: the rating shows frames, but the recording has no video")
    reading = [item for item in recording.cameras() if item.uses.get("body")]
    if reading:
        return max(reading, key=lambda item: len(item.uses["body"]))
    return recording.reference_media(videos)


def crop_for(
    config: MacawConfig, recording: Recording, camera: MediaFile, settings: RatingFrames, start: float, end: float,
    size: tuple[int, int],
) -> Crop:
    """The box given in the settings, the whole picture, or the named people's bodies in start to end with margin."""
    width, height = size
    if isinstance(settings.crop, tuple):
        x0, y0, x1, y1 = settings.crop
        return Crop(_clipped(x0, y0, x1, y1, width, height), GIVEN, width, height)
    if settings.crop == WHOLE_PICTURE:
        return Crop((0, 0, width, height), WHOLE_PICTURE, width, height)
    boxes = body_boxes(config, recording, camera, start, end)
    if boxes.empty:
        return Crop((0, 0, width, height), NO_POSE, width, height)
    return Crop(people_box(boxes, settings.margin, width, height), PEOPLE, width, height, sorted(boxes["subject_id"].unique()))


def body_boxes(config: MacawConfig, recording: Recording, camera: MediaFile, start: float, end: float) -> pd.DataFrame:
    """A row per named person and frame of camera in start to end: x0, y0, x1, y1 round the joints pose.keypoints kept."""
    from macaw.extractors.video.pose.keypoints import PoseExtractor
    from macaw.store import keypoints as keypoints_store

    path = layout_for(config, create=False).keypoints_path(recording.recording_id) / f"{PoseExtractor.name}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["subject_id", "frame", "x0", "y0", "x1", "y1"])
    points = keypoints_store.read_keypoints(path, recording_id=recording.recording_id, t_range=(start, end))
    # a point below its role's cut is stored without a place already
    points = points[(points["video"] == camera.name) & points["subject_id"].notna() & points["x"].notna() & points["y"].notna()]
    grouped = points.groupby(["subject_id", "frame"], sort=True)
    return pd.DataFrame({
        "x0": grouped["x"].min(), "y0": grouped["y"].min(), "x1": grouped["x"].max(), "y1": grouped["y"].max(),
    }).reset_index()


def sides_of(boxes: pd.DataFrame, box: tuple[int, int, int, int]) -> tuple[list[str], str]:
    """The named people whose bodies lie in box, left to right by the median centre of each one's body, and ''; or none and
    why: fewer than two, two never seen together, or two the other way round in more than 5% of the frames both are in."""
    if boxes.empty:
        return [], "no one is named on the camera"
    centres = boxes.assign(x=(boxes["x0"] + boxes["x1"]) / 2.0, y=(boxes["y0"] + boxes["y1"]) / 2.0)
    middle = centres.groupby("subject_id")[["x", "y"]].median()
    x0, y0, x1, y1 = box
    order = [str(person) for person in middle[middle["x"].between(x0, x1) & middle["y"].between(y0, y1)].sort_values("x").index]
    if len(order) < 2:
        return [], "fewer than two of the people named on the camera are in the frames"
    across = centres.pivot(index="frame", columns="subject_id", values="x")
    for left, right in itertools.combinations(order, 2):
        both = across[[left, right]].dropna()
        if both.empty:
            return [], f"{left} and {right} are never seen together"
        turned = float((both[left] > both[right]).mean())
        if turned > _SWAPPED:
            return [], f"{left} and {right} changed sides, the other way round on {turned:.0%} of the {len(both)} frames both are in"
    return order, ""


def people_box(boxes: pd.DataFrame, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """The union of the bodies' boxes with the outer 2% of each edge left out, widened by margin on each side."""
    x0, y0 = np.percentile(boxes["x0"], _OUTLIER), np.percentile(boxes["y0"], _OUTLIER)
    x1, y1 = np.percentile(boxes["x1"], 100 - _OUTLIER), np.percentile(boxes["y1"], 100 - _OUTLIER)
    wide, high = (x1 - x0) * margin, (y1 - y0) * margin
    return _clipped(x0 - wide, y0 - high, x1 + wide, y1 + high, width, height)


def _clipped(x0: float, y0: float, x1: float, y1: float, width: int, height: int) -> tuple[int, int, int, int]:
    # even sides keep the encoder's chroma planes whole
    left, top = int(np.clip(np.floor(x0), 0, width - 2)), int(np.clip(np.floor(y0), 0, height - 2))
    right, bottom = int(np.clip(np.ceil(x1), left + 2, width)), int(np.clip(np.ceil(y1), top + 2, height))
    right -= (right - left) % 2
    bottom -= (bottom - top) % 2
    return left, top, right, bottom


def picture_size(path: Path) -> tuple[int, int]:
    from macaw.media.probe import probe

    stream = probe(path).video_streams()[0]
    return int(stream.width), int(stream.height)


def take_frames(
    camera: MediaFile, times: list[float], crop: Crop, long_side: int | None, directory: Path, length_s: float,
) -> dict[float, Path | None]:
    """Each moment's frame, on the clock of the recording camera belongs to, cropped and scaled, by moment; None where
    the video does not reach it."""
    taken: dict[float, Path | None] = {}
    for index, moment in enumerate(times, 1):
        at = camera.own_time(moment)
        if not 0 <= at < length_s:
            taken[moment] = None
            continue
        taken[moment] = extract_frame(camera.frames_path, at, directory / f"f{index:05d}.jpg", long_side=long_side, crop=crop.box)
    return taken


def write_preview(camera: MediaFile, moment: float, crop: Crop, dest: Path, length_s: float) -> Path | None:
    """The whole picture at moment with the crop drawn on it, for a person to check; None where the video does not reach."""
    from PIL import Image, ImageDraw, UnidentifiedImageError

    at = min(max(camera.own_time(moment), 0.0), max(length_s, 0.0))
    picture = extract_frame(camera.frames_path, at, dest.with_name(f"whole_{dest.name}"), long_side=PREVIEW_SIDE)
    try:
        with Image.open(picture) as opened:
            image = opened.convert("RGB")
    except (OSError, UnidentifiedImageError):
        return None
    finally:
        picture.unlink(missing_ok=True)
    scale = image.width / crop.width
    x0, y0, x1, y1 = (int(round(value * scale)) for value in crop.box)
    ImageDraw.Draw(image).rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 200, 40), width=max(2, image.width // 320))
    image.save(dest, "JPEG", quality=90)
    return dest

