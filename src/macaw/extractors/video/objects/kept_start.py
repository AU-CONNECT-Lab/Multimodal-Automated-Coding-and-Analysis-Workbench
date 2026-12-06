"""Whether what a person kept of a thing as found by name still stands once objects.track runs again: a start found on
another frame or in another box, by where the thing is followed, and the looks for it by name again, by when and where."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import pandas as pd

from macaw.extractors.prep import cuts_of, load_video_prep
from macaw.extractors.video.objects.decisions import KEPT, read_decisions
from macaw.extractors.video.objects.track import FINDER, PERSON, load_objects, load_starts, moment_said
from macaw.project.cuts import piece_of
from macaw.project.layout import layout_for

# a box overlapping the one kept this much is the thing kept
SAME_BOX = 0.5
# a look by name again is one kept where it found one thing or several alike, this close in time and in such a box
AGAIN_SLACK_S = 0.5
_BOX = ["x0", "y0", "x1", "y1"]
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class KeptStart:
    by: str
    # where the start found now is another: how it was found to be the thing kept, and how much the boxes overlap
    how: str | None = None
    overlap: float | None = None
    # why the start kept no longer stands; empty while it does
    lapsed: str | None = None


def start_of(entry: dict) -> dict:
    """What a person keeps when they keep a start found by name: where and on which frame."""
    return {"frame": entry.get("frame"), "box": entry.get("box")}


def again_of(entry: dict) -> list[dict]:
    """The looks for a thing by name again that a person keeps with it: why, when, where and what each found."""
    return [{key: again[key] for key in ("why", "t", "box", "followed", "candidates")} for again in entry.get("again", [])]


def unkept_again(entry: dict, kept: dict) -> list[dict]:
    """The looks by name again of this run that the run a person kept did not have."""
    then = kept.get("again", [])
    return [
        again for again in entry.get("again", [])
        if not any(
            before["why"] == again["why"] and before["followed"] == again["followed"] and (before["candidates"] > 1) == (again["candidates"] > 1)
            and abs(float(before["t"]) - float(again["t"])) <= AGAIN_SLACK_S and _overlap(before["box"], again["box"]) >= SAME_BOX
            for before in then
        )
    ]


def keep_outline(config, recording_id: str, camera: str, name: str) -> dict:
    """What a kept start is compared by on a later run: the thing's box on each frame it was followed in view, beside the
    recording's other decisions; nothing before it was followed."""
    shown = load_objects(config, recording_id)
    mine = shown[(shown["video"].astype(str) == camera) & (shown["label"] == name)][["frame", *_BOX]].reset_index(drop=True)
    if mine.empty:
        return {}
    fingerprint = hashlib.sha1(pd.util.hash_pandas_object(mine, index=False).to_numpy().tobytes()).hexdigest()[:12]
    path = layout_for(config, create=False).decided_outline_path(recording_id, f"{_UNSAFE.sub('-', camera)}_{_UNSAFE.sub('-', name)}_{fingerprint}")
    path.parent.mkdir(parents=True, exist_ok=True)
    mine.to_parquet(path, index=False)
    return {"boxes": path.name}


def copy_of(config, recording_id: str, camera: str) -> dict:
    """What a frame number of the camera's copy means: its frame rate and where its first frame lies in the file."""
    video = load_video_prep(config, recording_id).get(camera)
    return {"copy": {"fps": float(video["fps"]), "frames_start_s": float(video["frames_start_s"])}} if video else {}


def judged_starts(config, recording_id: str) -> dict[tuple[str, str], KeptStart]:
    """(camera, name) -> each thing whose start found by name, or looks by name again, a person kept, and whether that
    still stands. A start stands where it is on the same frame and box, or, found elsewhere now, followed from the new
    start the thing is in the box kept on the frame kept, or, where that frame is no longer followed, the run kept had it
    in the new start's box on the new start's frame. Looks by name again stand where each was kept."""
    said = read_decisions(layout_for(config, create=False).objects_path(recording_id))
    judged, followed, cuts = {}, None, cuts_of(config, recording_id)
    for camera, entries in load_starts(config, recording_id).items():
        for name, entry in entries.items():
            kept = said[KEPT].get(camera, {}).get(name)
            if not kept or entry["from"] not in (FINDER, PERSON):
                continue
            if entry["from"] == PERSON or kept["start"] == start_of(entry):
                found = KeptStart(kept["by"])
            else:
                if followed is None:
                    followed = load_objects(config, recording_id, everything=True)
                stored = layout_for(config, create=False).decided_outline_path(recording_id, "x").with_name(kept["boxes"]) if kept.get("boxes") else None
                before = pd.read_parquet(stored) if stored is not None and stored.is_file() else (f"{stored.name} is gone" if stored else None)
                mine = followed[(followed["video"].astype(str) == camera) & (followed["label"] == name)]
                found = judge(entry, kept, mine, before, copy=copy_of(config, recording_id, camera).get("copy"), cuts=cuts)
            new = unkept_again(entry, kept)
            if found.lapsed is None and new:
                said_new = "; ".join(moment_said(again) for again in new[:3]) + (f"; and {len(new) - 3} more" if len(new) > 3 else "")
                found = KeptStart(kept["by"], lapsed=(
                    f"kept by {kept['by'].split(' ')[0]}, but objects.track ran again and looked for it by name where the run kept "
                    f"did not: {said_new}"))
            judged[camera, name] = found
    return judged


def judge(entry: dict, kept: dict, mine: pd.DataFrame, before: pd.DataFrame | str | None, *, copy: dict | None = None,
          cuts=()) -> KeptStart:
    """A start kept and the one found now, against the thing as followed now (mine, every frame followed) and as the run
    kept followed it in view (before; or why it cannot be read, or nothing where no outline was kept with it); copy is
    what today's frame numbers mean, cuts the stretches cut out now."""
    start, by, then = kept["start"], kept["by"], kept.get("copy")
    # a frame number names another moment once the copy's frame rate or first frame changed
    if then and copy and then != copy:
        now_of, then_of = (lambda frame: _same_moment(frame, then, copy)), (lambda frame: _same_moment(frame, copy, then))
    else:
        now_of = then_of = int
    frame_kept = now_of(start["frame"])
    when = f" at {kept['t']:g} s" if kept.get("t") is not None else ""
    lapsed = lambda why: KeptStart(by, lapsed=(
        f"kept as found by name by {by.split(' ')[0]}, but objects.track ran again and found it on another frame or box "
        f"(at {entry.get('t', 0):g} s): {why}"))
    if cuts and copy:
        # each part kept is followed from its own starts, so across a cut the frame kept says nothing of the new start
        offset = float(entry["t"]) - entry["frame"] / copy["fps"]
        pieces = piece_of([float(entry["t"]), frame_kept / copy["fps"] + offset], cuts)
        if pieces[0] != pieces[1]:
            return lapsed(f"the new start and the frame kept{when} lie on two sides of a stretch cut out, so what is followed on "
                          "the frame kept is not followed from the new start")
    there = mine[mine["frame"] == frame_kept]
    if len(there):
        row = there.iloc[0]
        if not bool(row["in_view"]):
            return lapsed(f"followed from there, it is not in view on the frame kept{when}")
        overlap = _overlap(row[_BOX].tolist(), start["box"])
        if overlap < SAME_BOX:
            return lapsed(f"followed from there, it is elsewhere on the frame kept{when} ({overlap:.0%} of the box kept)")
        return KeptStart(by, how="followed from the new start, it is in the box kept on the frame kept", overlap=overlap)
    # the frame kept is no longer followed, as after the analysed part moved past it: the run kept, at the new start
    if before is None:
        return lapsed(f"the frame kept{when} is no longer followed, and no outline was kept with it to compare")
    if isinstance(before, str):
        return lapsed(f"the frame kept{when} is no longer followed, and {before}")
    at = before[before["frame"] == then_of(entry["frame"])]
    if at.empty:
        return lapsed(f"the frame kept{when} is no longer followed, and the run kept did not have it in view on the new start's frame")
    overlap = _overlap(at.iloc[0][_BOX].tolist(), entry["box"])
    if overlap < SAME_BOX:
        return lapsed(f"the frame kept{when} is no longer followed, and the run kept had it elsewhere on the new start's frame ({overlap:.0%} of its box)")
    return KeptStart(by, how="the frame kept is no longer followed, and the run kept had it in the new start's box", overlap=overlap)


def _same_moment(frame: int, one: dict, other: dict) -> int:
    """The frame of copy other showing the moment of the file frame shows in copy one."""
    return int(round((frame / one["fps"] + one["frames_start_s"] - other["frames_start_s"]) * other["fps"]))


def _overlap(one: list[float], other: list[float]) -> float:
    """Intersection over union of two boxes."""
    width = max(0.0, min(one[2], other[2]) - max(one[0], other[0]))
    height = max(0.0, min(one[3], other[3]) - max(one[1], other[1]))
    inter = width * height
    union = (one[2] - one[0]) * (one[3] - one[1]) + (other[2] - other[0]) * (other[3] - other[1]) - inter
    return inter / union if union > 0 else 0.0
