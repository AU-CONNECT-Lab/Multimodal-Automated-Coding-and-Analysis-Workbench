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

from macaw.exceptions import UnreadableMediaError
from macaw.extractors.prep import load_prep
from macaw.project.cuts import in_cuts
from macaw.project.layout import layout_for

# boxes overlapping this much are the same person's
SAME_BOX = 0.5
# a person in view only briefly may differ by this long, whatever share of their frames it is
SLACK_S = 1.0
_NUMBERS = re.compile(r"\[[^\]]*\]|-?\d+(\.\d+)?")
# what is said in brackets about each person or how many times, and what to do about it after a colon
_BRACKETS = re.compile(r"\s*\([^()]*\)")
_TO_DO = re.compile(r": .*$")
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_BOX = ["x0", "x1", "y0", "y1"]
# a frame time this near the analysed part's ends is inside it
_EDGE_S = 1e-6


@dataclass(frozen=True)
class Kept:
    by: str
    # empty where it stands as kept, the very tracks with nothing differing; else, of the person who agrees least, how much
    alike: float | None = None
    differ_s: float = 0.0
    given: float = 0.0
    # why the naming kept no longer stands; empty while it does
    lapsed: str | None = None
    renumbered: bool = True


def doubt_kinds(doubt: str | None) -> list[str]:
    """Each kind of doubt said, its numbers, lists of tracks, what is said in brackets and what to do aside."""
    return sorted({_kind(part) for part in _parts(doubt)})


def _parts(doubt: str | None) -> list[str]:
    return [part.strip() for part in _BRACKETS.sub("", doubt or "").split("; ") if part.strip()]


def _kind(part: str) -> str:
    return _TO_DO.sub("", _NUMBERS.sub("#", part))


def camera_boxes(keypoints: pd.DataFrame, camera: str) -> pd.DataFrame:
    """Each named person's box frame by frame on one camera, from the points seen."""
    seen = keypoints[(keypoints["video"].astype(str) == camera) & keypoints["subject_id"].notna()
                     & keypoints["x"].notna() & keypoints["y"].notna()]
    boxes = seen.groupby([seen["subject_id"].astype(str).rename("subject_id"), "frame"]).agg(
        t=("t", "first"), x0=("x", "min"), x1=("x", "max"), y0=("y", "min"), y1=("y", "max"))
    return boxes.reset_index()


def keep_boxes(config, recording_id: str, camera: str, keypoints_file: Path) -> dict:
    """What a kept naming is compared by on a later run: the boxes it was kept on, beside the recording's other
    decisions; nothing before pose has written points."""
    if not keypoints_file.is_file():
        return {}
    boxes = camera_boxes(pd.read_parquet(keypoints_file, columns=["video", "subject_id", "frame", "t", "x", "y"]), camera)
    if boxes.empty:
        return {}
    fingerprint = hashlib.sha1(pd.util.hash_pandas_object(boxes, index=False).to_numpy().tobytes()).hexdigest()[:12]
    path = layout_for(config, create=False).decided_boxes_path(recording_id, f"{_UNSAFE.sub('-', camera)}_{fingerprint}")
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes.to_parquet(path, index=False)
    return {"boxes": path.name}


def kept_namings(config, recording_id: str, owners: dict, accepted: dict, keypoints_file: Path) -> dict[str, Kept]:
    """Each camera whose naming a person kept, and whether it still stands: the same people named, no new kind of doubt,
    and on the frames analysed now each person's box where it was in all but 1 - pose.names_overlap of the frames either
    run has them in, or all but SLACK_S, with no more than that share given to someone else; a frame the kept run did
    not analyse differs. With the very tracks kept and nothing differing, it stands as kept."""
    found = {}
    for camera, owner in owners.items():
        entry = accepted.get(camera)
        if entry:
            found[camera] = _judged(config, recording_id, entry, owner, camera, keypoints_file)
    return found


def _judged(config, recording_id: str, entry: dict, owner: dict, camera: str, keypoints_file: Path) -> Kept:
    same = entry.get("people") == owner["people"]
    anew = "pose ran again" if same else "pose ran again and numbered the tracks anew"
    lapsed = lambda why: Kept(entry["by"], lapsed=f"kept as it stood by {entry['by'].split(' ')[0]}, but {anew}: {why}")
    new = [part for part in _parts(owner.get("doubt")) if _kind(part) not in entry["doubts"]]
    if new:
        return lapsed(f"a new kind of doubt ({'; '.join(_TO_DO.sub('', part) for part in new)})")
    if not entry.get("boxes"):
        # the tracks are all there is to compare
        return Kept(entry["by"]) if same else lapsed("no boxes were kept with it to compare the new tracks to")
    if set(entry["people"]) != set(owner["people"]):
        return lapsed(f"{', '.join(sorted(owner['people'])) or 'nobody'} named now, {', '.join(sorted(entry['people'])) or 'nobody'} then")
    stored = layout_for(config, create=False).decided_boxes_path(recording_id, "x").with_name(entry["boxes"])
    if not stored.is_file() or not keypoints_file.is_file():
        return lapsed(f"{stored.name if not stored.is_file() else keypoints_file.name} is gone")
    try:
        prep = load_prep(config, recording_id)
    except UnreadableMediaError:
        return lapsed("prep.media has not run, so the part analysed is not known")
    status = keypoints_file.stat()
    people = _compared(str(stored), str(keypoints_file), (status.st_mtime_ns, status.st_size), camera,
                       tuple(map(float, prep.window)), tuple(tuple(map(float, span)) for span in prep.cuts))
    least = float(config.pose.names_overlap)
    alike, differ_s, given, why = 1.0, 0.0, 0.0, None
    for person, either, agree, elsewhere, fps in people:
        differ = either - agree
        alike, differ_s, given = min(alike, agree / either), max(differ_s, differ / fps), max(given, elsewhere / either)
        if why is None and differ > max((1 - least) * either, SLACK_S * fps):
            why = f"{person}'s box is where it was in {agree / either:.1%} of the frames, {differ / fps:.1f} s differ"
        elif why is None and elsewhere > (1 - least) * either:
            why = f"{elsewhere / either:.1%} of {person}'s frames are given to someone else"
    if why is not None:
        return lapsed(f"{why} (pose.names_overlap {least:g}, or all but {SLACK_S:g} s)")
    if same and alike == 1.0 and given == 0.0:
        return Kept(entry["by"])
    return Kept(entry["by"], alike, differ_s, given, renumbered=not same)


# one per camera kept in the project, so every look at the project finds them all; each is a few numbers
@functools.lru_cache(maxsize=4096)
def _compared(stored: str, keypoints: str, stamp: tuple[int, int], camera: str, window: tuple, cuts: tuple) -> tuple:
    """For each person in either run, on the frames analysed now: frames either has them in, frames boxed alike, frames
    whose box the other run gives someone else, and frames per second."""
    before = pd.read_parquet(stored)
    after = camera_boxes(pd.read_parquet(keypoints, columns=["video", "subject_id", "frame", "t", "x", "y"]), camera)
    if len(after):
        # a frame is the same picture of the copy however the camera's offset moved since, so it takes today's time
        rate = _rate(after)
        before = before.assign(t=before["frame"] / rate + float(np.median(after["t"] - after["frame"] / rate)))
    before, after = (_analysed(boxes, window, cuts) for boxes in (before, after))
    fps = _rate(pd.concat([before, after]))
    return tuple((person, either, agree, elsewhere, fps) for person, either, agree, elsewhere in _tallies(before, after) if either)


def _analysed(boxes: pd.DataFrame, window: tuple[float, float], cuts: tuple) -> pd.DataFrame:
    """The frames in the analysed part, its start included and its end not, and outside every stretch cut out."""
    t = boxes["t"].to_numpy(dtype=float)
    return boxes[(t >= window[0] - _EDGE_S) & (t < window[1] - _EDGE_S) & ~in_cuts(t, cuts)]


def _tallies(before: pd.DataFrame, after: pd.DataFrame) -> list[tuple[str, int, int, int]]:
    """For each person in either run: frames either run has them in, frames it boxes them alike, and frames not boxed
    alike where the box one run has for them the other gives someone else."""
    people = sorted(set(before["subject_id"].unique()) | set(after["subject_id"].unique()))
    # people as numbers, and every box of one run against every box of the other on the same frame, at once
    coded = [boxes[["frame", *_BOX]].assign(who=pd.Categorical(boxes["subject_id"], categories=people).codes) for boxes in (before, after)]
    pairs = coded[0].merge(coded[1], on="frame", suffixes=("_b", "_a"))
    hit = _overlap(pairs[[f"{side}_b" for side in _BOX]].to_numpy(dtype=float), pairs[[f"{side}_a" for side in _BOX]].to_numpy(dtype=float))
    frame, who_b, who_a = pairs["frame"].to_numpy(), pairs["who_b"].to_numpy(), pairs["who_a"].to_numpy()
    (frames_b, codes_b), (frames_a, codes_a) = ((boxes["frame"].to_numpy(), boxes["who"].to_numpy()) for boxes in coded)
    tallies = []
    for code, person in enumerate(people):
        either = np.union1d(frames_b[codes_b == code], frames_a[codes_a == code]).size
        mine_b, mine_a = who_b == code, who_a == code
        own_frames, own = frame[mine_b & mine_a], hit[mine_b & mine_a]
        # boxes of two people overlap where one sits on the other's lap: a box is the person's where it overlaps their own
        # box of the other run at least as much as anyone else's
        rival_frames, rival = _most(frame[mine_b != mine_a], hit[mine_b != mine_a])
        at = np.minimum(np.searchsorted(rival_frames, own_frames), max(rival_frames.size - 1, 0))
        against = np.where(rival_frames[at] == own_frames, rival[at], 0.0) if rival_frames.size else np.zeros(own.size)
        alike = own_frames[(own >= SAME_BOX) & (own >= against)]
        given = np.setdiff1d(rival_frames[rival >= SAME_BOX], alike)
        tallies.append((person, either, alike.size, given.size))
    return tallies


def _most(frames: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each frame once, sorted, with the largest of its values."""
    if not frames.size:
        return frames, values
    unique, inverse = np.unique(frames, return_inverse=True)
    best = np.full(unique.size, -np.inf)
    np.maximum.at(best, inverse, values)
    return unique, best


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of two equally long lists of boxes x0, x1, y0, y1."""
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
