"""Whether who-is-who a person kept as it stood still holds once pose runs again and numbers the tracks anew: by where
each person's box is, frame by frame."""

from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.extractors.prep import cuts_of
from macaw.project.cuts import in_cuts
from macaw.project.layout import layout_for

# boxes overlapping this much are the same person's
SAME_BOX = 0.5
# a person in view only briefly may differ by this long, whatever share of their frames it is
SLACK_S = 1.0
_NUMBERS = re.compile(r"\[[^\]]*\]|\d+(\.\d+)?")
# how many times, and what to do about it, which the last of several doubts carries for all
_ASIDE = re.compile(r" \(# times\)|: .*$")
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_BOX = ["x0", "x1", "y0", "y1"]


@dataclass(frozen=True)
class Kept:
    by: str
    # empty where the tracks are the very ones kept; else, of the person who agrees least, how much
    alike: float | None = None
    differ_s: float = 0.0
    given: float = 0.0


def doubt_kinds(doubt: str | None) -> list[str]:
    """Each kind of doubt said, its numbers, lists of tracks, counts and what to do aside."""
    return sorted({_ASIDE.sub("", _NUMBERS.sub("#", part.strip())) for part in (doubt or "").split("; ") if part.strip()})


def camera_boxes(keypoints: pd.DataFrame, camera: str) -> pd.DataFrame:
    """Each named person's box frame by frame on one camera, from the points seen."""
    seen = keypoints[(keypoints["video"].astype(str) == camera) & keypoints["subject_id"].notna()
                     & keypoints["x"].notna() & keypoints["y"].notna()]
    boxes = seen.groupby([seen["subject_id"].astype(str).rename("subject_id"), "frame"]).agg(
        t=("t", "first"), x0=("x", "min"), x1=("x", "max"), y0=("y", "min"), y1=("y", "max"))
    return boxes.reset_index()


def keep_boxes(config, recording_id: str, camera: str, keypoints_file: Path) -> dict:
    """What a kept naming is compared by on a later run: the boxes it was kept on, beside the recording's other
    decisions, and the stretches cut out then; nothing before pose has written points."""
    if not keypoints_file.is_file():
        return {}
    boxes = camera_boxes(pd.read_parquet(keypoints_file, columns=["video", "subject_id", "frame", "t", "x", "y"]), camera)
    if boxes.empty:
        return {}
    fingerprint = hashlib.sha1(pd.util.hash_pandas_object(boxes, index=False).to_numpy().tobytes()).hexdigest()[:12]
    path = layout_for(config, create=False).decided_boxes_path(recording_id, f"{_UNSAFE.sub('-', camera)}_{fingerprint}")
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes.to_parquet(path, index=False)
    return {"boxes": path.name, "cuts": [list(map(float, span)) for span in cuts_of(config, recording_id)]}


def kept_namings(config, recording_id: str, owners: dict, accepted: dict, keypoints_file: Path) -> dict[str, Kept]:
    """The cameras whose naming a person kept and that still holds: the same tracks, or, with the tracks numbered anew,
    the same people named, no new kind of doubt, and each person's box where it was in all but 1 - pose.names_overlap
    of the frames either run has them in, or all but SLACK_S, with no more than that share given to someone else."""
    found = {}
    for camera, owner in owners.items():
        entry = accepted.get(camera)
        if not entry:
            continue
        if entry.get("people") == owner["people"]:
            found[camera] = Kept(entry["by"])
            continue
        if (not entry.get("boxes") or set(entry["people"]) != set(owner["people"])
                or set(doubt_kinds(owner.get("doubt"))) - set(entry.get("doubts", [])) or not keypoints_file.is_file()):
            continue
        stored = layout_for(config, create=False).decided_boxes_path(recording_id, "x").with_name(entry["boxes"])
        if not stored.is_file():
            continue
        status = keypoints_file.stat()
        cuts = tuple(tuple(map(float, span)) for span in [*entry.get("cuts", []), *cuts_of(config, recording_id)])
        alike, differ_s, given, holds = _compared(str(stored), str(keypoints_file), (status.st_mtime_ns, status.st_size), camera, cuts,
                                                  float(config.pose.names_overlap))
        if holds:
            found[camera] = Kept(entry["by"], alike, differ_s, given)
    return found


@functools.lru_cache(maxsize=32)
def _compared(stored: str, keypoints: str, stamp: tuple[int, int], camera: str, cuts: tuple, least: float) -> tuple[float, float, float, bool]:
    before = pd.read_parquet(stored)
    after = camera_boxes(pd.read_parquet(keypoints, columns=["video", "subject_id", "frame", "t", "x", "y"]), camera)
    # a frame cut out then or now is compared by neither
    before, after = (boxes[~in_cuts(boxes["t"].to_numpy(dtype=float), cuts)] for boxes in (before, after))
    fps = _rate(pd.concat([before, after]))
    alike, differ_s, given, holds = 1.0, 0.0, 0.0, True
    for person in sorted(set(before["subject_id"]) | set(after["subject_id"])):
        either, agree, elsewhere = _tally(before, after, person)
        if not either:
            continue
        differ = either - agree
        alike, differ_s, given = min(alike, agree / either), max(differ_s, differ / fps), max(given, elsewhere / either)
        holds = holds and differ <= max((1 - least) * either, SLACK_S * fps) and elsewhere <= (1 - least) * either
    return alike, differ_s, given, holds


def _tally(before: pd.DataFrame, after: pd.DataFrame, person: str) -> tuple[int, int, int]:
    """Frames either run has the person in, frames it boxes them alike, and frames whose box the other run gives someone else."""
    one = before[before["subject_id"] == person].set_index("frame")
    other = after[after["subject_id"] == person].set_index("frame")
    both = one.index.intersection(other.index)
    agree = int((_overlap(one.loc[both, _BOX], other.loc[both, _BOX]) >= SAME_BOX).sum()) if len(both) else 0
    given: set[int] = set()
    for mine, theirs in ((one.reset_index(), after[after["subject_id"] != person]), (other.reset_index(), before[before["subject_id"] != person])):
        pairs = mine.merge(theirs, on="frame", suffixes=("", "_o"))
        if len(pairs):
            hit = _overlap(pairs[_BOX], pairs[[f"{side}_o" for side in _BOX]].set_axis(_BOX, axis=1)) >= SAME_BOX
            given |= set(pairs.loc[hit, "frame"].tolist())
    return len(one.index.union(other.index)), agree, len(given)


def _overlap(one: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    """Intersection over union of two equally long lists of boxes."""
    a, b = one.to_numpy(dtype=float), other.to_numpy(dtype=float)
    width = np.clip(np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    height = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 2], b[:, 2]), 0, None)
    inter = width * height
    area = lambda box: (box[:, 1] - box[:, 0]) * (box[:, 3] - box[:, 2])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def _rate(boxes: pd.DataFrame) -> float:
    """Frames per second, from the frames and their times."""
    frames = boxes.drop_duplicates("frame").sort_values("frame")
    steps = np.diff(frames["t"].to_numpy(dtype=float)) / np.diff(frames["frame"].to_numpy(dtype=float))
    steps = steps[np.isfinite(steps) & (steps > 0)]
    return float(1.0 / np.median(steps)) if steps.size else 1.0
