"""How long one pixel is: an object of known length a person measured on a frame of the recording or of a
calibration clip, or a number written in the settings, for everyone or per role. Results stay in pixels; exports add
the project's unit. A scale holds only at the distance of the object it came from."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import MacawError
from macaw.project.recording import VIDEO_SUFFIXES
from macaw.project.room import CM_PER_UNIT
from macaw.store._io import write_text_atomic

HAND = "settings"
MEASURED = "recording video"
CALIBRATION = "calibration clip"
DEPTH_NOTE = "right only for people as far from the camera as the object measured"
_SIZE_MIN_FRAMES = 10
_PIXEL_UNIT = re.compile(r"^px(?:\^(\d))?(/.*)?$")
_METRE_UNIT = re.compile(r"^m(?:\^(\d))?(/.*)?$")
CM_PER_METRE = 100.0


@dataclass
class Measurement:
    video: str                     # the file it was measured on: one of the recording's videos, or a calibration clip
    t: float                       # time of the frame, on the recording's clock or the clip's own
    points: list[list[float]]      # the two ends, in pixels of the picture shown
    length: float
    units: str = "cm"              # of the length, as it was typed
    person: str | None = None      # role at whose place the object stood; None for everyone
    object: str | None = None
    by: str | None = None
    at: str | None = None
    frame_size: list[int] | None = None   # width and height of a calibration clip's picture

    @property
    def length_px(self) -> float:
        (x1, y1), (x2, y2) = self.points
        return float(np.hypot(x2 - x1, y2 - y1))

    @property
    def cm_per_px(self) -> float:
        return self.length * CM_PER_UNIT[self.units] / self.length_px


@dataclass
class RecordingScale:
    by_role: dict[str | None, float]           # None: everyone without a number of their own
    spread: dict[str | None, float | None]     # standard deviation over two or more measurements
    source: str                                # HAND, MEASURED or CALIBRATION
    video: str | None                          # the recording's video or the clip it was measured on
    measurements: list[Measurement]
    units: str = "cm"                          # the project's, in which the scale is said

    def for_role(self, role: str | None) -> float | None:
        return self.by_role.get(role, self.by_role.get(None))

    def factor(self, role: str | None, role_b: str | None) -> float | None:
        """cm per pixel for a row: one person's own, a pair's when both share it, else everyone's."""
        if role_b is not None:
            first, second = self.for_role(role), self.for_role(role_b)
            return first if first is not None and first == second else None
        return self.for_role(role) if role is not None else self.by_role.get(None)

    def values(self) -> str:
        per = CM_PER_UNIT[self.units]
        return f"{self.units} per pixel " + "; ".join(
            f"{value / per:.4g}{f' ± {self.spread[role] / per:.2g}' if self.spread.get(role) is not None else ''} for {role or 'everyone'}"
            for role, value in sorted(self.by_role.items(), key=lambda item: (item[0] is not None, item[0] or ""))
        )

    def describe(self) -> str:
        if self.source == HAND:
            return f"{self.values()}, written in the settings"
        objects = sorted({item.object for item in self.measurements if item.object})
        what = f" of {', '.join(objects)}" if objects else ""
        where = f"calibration clip {self.video}" if self.source == CALIBRATION else self.video
        return f"{self.values()}, from {len(self.measurements)} measurement(s){what} on {where}"


def read_measurements(path: Path) -> list[Measurement]:
    if not path.is_file():
        return []
    return [Measurement(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def write_measurements(measurements: list[Measurement], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps([asdict(item) for item in measurements], indent=2))
    return path


def recording_scale(config, layout, recording_id: str) -> RecordingScale | None:
    """config is the one this recording runs, so its own file counts. Numbers in the settings come first,
    then measurements on the recording's video, then the calibration clip it names."""
    cfg, units = config.scale, config.project.units
    # numbers in the settings are in the project's unit; the scale is kept in centimetres
    hand = {**({None: cfg.per_px} if cfg.per_px is not None else {}), **cfg.per_px_by_role}
    if hand:
        hand = {role: value * CM_PER_UNIT[units] for role, value in hand.items()}
        return RecordingScale(hand, {role: None for role in hand}, HAND, None, [], units)
    own = read_measurements(layout.scale_path(recording_id))
    if own:
        return from_measurements(own, MEASURED, own[0].video, units)
    if cfg.calibration:
        clip = read_measurements(layout.calibration_scale_path(cfg.calibration))
        if clip:
            return from_measurements(clip, CALIBRATION, cfg.calibration, units)
    return None


def from_measurements(measurements: list[Measurement], source: str, video: str, units: str = "cm") -> RecordingScale:
    by_role, spread = {}, {}
    for role in dict.fromkeys(item.person for item in measurements):
        ratios = [item.cm_per_px for item in measurements if item.person == role]
        by_role[role] = float(np.mean(ratios))
        spread[role] = float(np.std(ratios, ddof=1)) if len(ratios) > 1 else None
    return RecordingScale(by_role, spread, source, video, measurements, units)


def calibration_clips(config) -> list[str]:
    folder = Path(config.project.calibration_dir)
    if not folder.is_dir():
        return []
    return sorted(path.name for path in folder.iterdir() if path.suffix.lower() in VIDEO_SUFFIXES)


def clip_frame(config, clip: str, at_s: float, dest: Path) -> tuple[Path, tuple[int, int]]:
    """A calibration clip's frame, with square pixels where prep.video gives the recordings square pixels too."""
    from macaw.media.ffmpeg import extract_frame
    from macaw.media.probe import run_ffprobe

    path = Path(config.project.calibration_dir) / clip
    if not path.is_file():
        raise MacawError(f"no calibration clip {clip} in {config.project.calibration_dir}")
    extract_frame(path, at_s, dest, square_pixels=config.video.normalise)
    width, height = run_ffprobe(["-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(dest)]).strip().split(",")
    return dest, (int(width), int(height))


def picture_size(config, recording_id: str, video: str) -> tuple[int, int] | None:
    """Width and height of the frames the video steps read from a recording's video, once prep.video has run."""
    from macaw.extractors.prep import load_video_prep

    entry = load_video_prep(config, recording_id).get(video)
    size = (entry.get("prepared_size") or entry.get("size")) if entry else None
    return (int(size[0]), int(size[1])) if size else None


def measured_videos(keypoints: pd.DataFrame) -> set[str]:
    """Videos people were measured on."""
    seen = keypoints[keypoints["subject_id"].notna() & keypoints["x"].notna()]
    return set(seen["video"].astype(str))


def holds_on(scale: RecordingScale, keypoints: pd.DataFrame) -> set[str] | None:
    """The cameras whose pixels the scale converts; None for numbers in the settings, which the user gave for every camera."""
    if scale.source == MEASURED:
        return {scale.video}
    if scale.source == CALIBRATION:
        # a clip stands for the one camera people are measured on, and unusable says so when there are several
        videos = measured_videos(keypoints)
        return videos if len(videos) == 1 else set()
    return None


def converts(cameras: set[str] | None, camera, worn=()) -> bool:
    """Whether a row taken on camera is converted by a scale holding on cameras; a row from no one camera never is, nor one
    from a camera in worn, which moves with the head it is worn on, whose wearer is never in its picture."""
    return camera is not None and not pd.isna(camera) and str(camera) not in worn and (cameras is None or str(camera) in cameras)


def unusable(scale: RecordingScale, config, recording_id: str, keypoints: pd.DataFrame) -> str | None:
    """Why a measured scale cannot convert this recording's pixels; None when it can."""
    videos = sorted(measured_videos(keypoints))
    if scale.source == CALIBRATION:
        if len(videos) > 1:
            return f"people are measured on {len(videos)} videos ({', '.join(videos)}), and a calibration clip stands for one camera"
        sizes = {tuple(item.frame_size) for item in scale.measurements if item.frame_size}
        picture = picture_size(config, recording_id, videos[0]) if videos else None
        if picture and sizes and sizes != {picture}:
            clip = " or ".join(f"{width}x{height}" for width, height in sorted(sizes))
            return (
                f"calibration clip {scale.video} is {clip} but {videos[0]} is {picture[0]}x{picture[1]}; "
                "a clip carries over only to video of the same size from the same camera"
            )
    return None


def pixel_power(unit: str | None) -> int | None:
    """How many pixel lengths a unit holds: 1 for px or px/s, 2 for px^2; None for any other unit."""
    match = _PIXEL_UNIT.match(unit or "")
    return int(match.group(1) or 1) if match else None


def metre_power(unit: str | None) -> int | None:
    """How many metre lengths a unit holds: 1 for m or m/s, 2 for m^2; None for any other unit."""
    match = _METRE_UNIT.match(unit or "")
    return int(match.group(1) or 1) if match else None


def suffix(units: str) -> str:
    """What a feature's name gains in an export where it is given in the project's unit."""
    return f"_{units}"


def in_unit(unit: str, units: str) -> str:
    """A pixel or metre unit said in the project's unit: px/s as cm/s, m^2 as in^2."""
    return units + unit[2 if unit.startswith("px") else 1:]


def shown_in(unit: str | None, units: str) -> tuple[float, str | None]:
    """The factor and unit a measure is read in: one in metres in the project's unit, any other as stored."""
    power = metre_power(unit)
    if not power:
        return 1.0, unit
    return (CM_PER_METRE / CM_PER_UNIT[units]) ** power, in_unit(unit, units)


def unit_rows(rows: pd.DataFrame, features: dict[str, str | None], units: str, factor_of=None) -> pd.DataFrame:
    """A copy of every metre feature's rows, and of every pixel feature's rows where factor_of gives a scale, in the
    project's unit, each named <feature>_<unit>. factor_of gives the cm per pixel for a (subject_id, subject_id_b,
    camera), or None to leave those rows in pixels."""
    per = CM_PER_UNIT[units]
    metres = {name: power for name, power in ((name, metre_power(unit)) for name, unit in features.items()) if power}
    pixels = {name: power for name, power in ((name, pixel_power(unit)) for name, unit in features.items()) if power} if factor_of else {}
    pieces = []
    exact = rows[rows["feature"].isin(list(metres))].copy()
    if not exact.empty:
        exact["value"] = exact["value"].astype(float).to_numpy() * (CM_PER_METRE / per) ** exact["feature"].map(metres).astype(float).to_numpy()
        pieces.append(exact)
    picked = rows[rows["feature"].isin(list(pixels))]
    for (first, second, camera), group in picked.groupby(["subject_id", "subject_id_b", "camera"], dropna=False, observed=True):
        factor = factor_of(
            None if pd.isna(first) else str(first), None if pd.isna(second) else str(second), None if pd.isna(camera) else str(camera)
        )
        if factor is None:
            continue
        group = group.copy()
        group["value"] = group["value"].astype(float).to_numpy() * (factor / per) ** group["feature"].map(pixels).astype(float).to_numpy()
        pieces.append(group)
    if not pieces:
        return rows.iloc[0:0]
    out = pd.concat(pieces, ignore_index=True)
    out["feature"] = out["feature"].astype(str) + suffix(units)
    return out


def apparent_size(person: pd.DataFrame) -> pd.Series:
    """Per frame, the distance from the nose to the midpoint of the shoulders, indexed by time."""
    wide = person.pivot_table(index="t", columns="joint", values=["x", "y"], aggfunc="first")
    needed = ["nose", "left_shoulder", "right_shoulder"]
    if not all(("x", joint) in wide.columns for joint in needed):
        return pd.Series(dtype=float)
    mid_x = (wide[("x", "left_shoulder")] + wide[("x", "right_shoulder")]) / 2.0
    mid_y = (wide[("y", "left_shoulder")] + wide[("y", "right_shoulder")]) / 2.0
    return np.hypot(wide[("x", "nose")] - mid_x, wide[("y", "nose")] - mid_y).dropna()


def size_change(size: pd.Series, window_s: float) -> tuple[float, float] | None:
    """(typical size, largest share by which a stretch departs from it). Each stretch counts its 90th
    percentile, since turning or bending only ever shortens a body part on the picture."""
    if size.empty:
        return None
    stretch = np.floor((size.index.to_numpy(dtype=float) - float(size.index.min())) / window_s)
    groups = size.groupby(stretch)
    tops = groups.quantile(0.9)[groups.size() >= _SIZE_MIN_FRAMES]
    if tops.empty:
        return None
    typical = float(tops.median())
    return typical, float((tops - typical).abs().max() / typical)
