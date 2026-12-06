"""Looking for a thing by name again while it is followed: once it has been out of view a while, and, where set, now and
then to check that what is followed is a thing of its name. Exactly one found starts it there again; several are left to a
person."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

# why a thing was looked for again
LOST, CHECK, CUT = "out of view", "checked", "cut out"
# a box found by name is the thing followed where they overlap this much
SAME_THING = 0.3
# checks in a row that find the thing elsewhere before it is started there
MISSED_CHECKS = 2


@dataclass
class _Followed:
    # frames in a row it was out of view up to the last frame seen; None before it was seen at all
    out_for: int | None = None
    box: tuple[float, float, float, float] | None = None
    last_search: int | None = None
    last_check: int | None = None
    misses: int = 0
    # several things could be it in this time out of view, or instead of the thing followed, said once
    told: bool = False
    told_check: bool = False


class Refinder:
    """Fed each frame's outlines with seen, and asked before each frame with more for the starts to give the tracker
    there; events lists each look that moved a thing, or first found several things that could be it."""

    def __init__(self, look: Callable[[np.ndarray, list[str]], pd.DataFrame], fps: float, lost_after_s: float | None,
                 check_every_s: float | None):
        self.look, self.fps = look, fps
        self.lost_after = None if lost_after_s is None else max(round(lost_after_s * fps), 1)
        self.check_every = None if check_every_s is None else max(round(check_every_s * fps), 1)
        self.events: list[dict] = []
        self._things: dict[str, _Followed] = {}

    def seen(self, frame: int, outlines: dict[str, tuple[np.ndarray, float]], in_view: float) -> None:
        for name, (mask, present) in outlines.items():
            thing = self._things.setdefault(name, _Followed())
            if present >= in_view and mask.any():
                ys, xs = np.nonzero(mask)
                thing.out_for, thing.told = 0, False
                thing.box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            else:
                thing.out_for = (thing.out_for or 0) + 1
                # checks in a row are checks of it in view
                thing.misses = 0

    def more(self, frame: int, picture: np.ndarray, *, anew: bool = False, started=()):
        """Starts to give at this frame; anew on the first frame of each pass of following, started the things given a
        start there already, which are left as they are."""
        from macaw.extractors.video.objects.track import TrackStart

        if anew:
            # each pass, back and then on, follows from its own starts: nothing seen in another pass holds here
            self._things = {}
        mine = {name: thing for name, thing in self._things.items() if name not in started}
        lost = [
            name for name, thing in mine.items()
            if self.lost_after is not None and thing.out_for is not None and thing.out_for >= self.lost_after
            and (thing.last_search is None or abs(frame - thing.last_search) >= self.lost_after)
        ]
        checked = [
            name for name, thing in mine.items()
            if self.check_every is not None and thing.out_for == 0 and thing.box is not None
            and (thing.last_check is None or abs(frame - thing.last_check) >= self.check_every)
        ]
        if not lost and not checked:
            return []
        found = self.look(picture, sorted(set(lost) | set(checked)))
        starts = []
        for name in lost:
            thing, boxes = self._things[name], _boxes(found, name)
            thing.last_search = frame
            if len(boxes) == 1:
                thing.misses = 0
                starts.append(TrackStart(name, frame, box=boxes[0][0]))
                self._event(name, frame, LOST, boxes, followed=True)
            elif len(boxes) > 1 and not thing.told:
                thing.told = True
                self._event(name, frame, LOST, boxes, followed=False)
        for name in checked:
            thing, boxes = self._things[name], _boxes(found, name)
            thing.last_check = frame
            # the name not found says nothing: the finder misses things in view now and then
            if not boxes:
                continue
            if any(overlap(box, thing.box) >= SAME_THING for box, _ in boxes):
                thing.misses, thing.told_check = 0, False
                continue
            thing.misses += 1
            if thing.misses < MISSED_CHECKS:
                continue
            thing.misses = 0
            if len(boxes) == 1:
                starts.append(TrackStart(name, frame, box=boxes[0][0]))
                self._event(name, frame, CHECK, boxes, followed=True)
            elif not thing.told_check:
                thing.told_check = True
                self._event(name, frame, CHECK, boxes, followed=False)
        return starts

    def _event(self, name: str, frame: int, why: str, mine: list, *, followed: bool) -> None:
        box, score = max(mine, key=lambda pair: pair[1])
        self.events.append({
            "name": name, "frame": int(frame), "why": why, "box": [round(value, 1) for value in box], "score": round(score, 3),
            "candidates": len(mine), "followed": followed,
        })


def _boxes(found: pd.DataFrame, name: str) -> list[tuple[tuple[float, float, float, float], float]]:
    mine = found[found["label"] == name]
    return [((float(row.x0), float(row.y0), float(row.x1), float(row.y1)), float(row.score)) for row in mine.itertuples()]


def overlap(one, other) -> float:
    """Intersection over union of two boxes x0, y0, x1, y1."""
    width = max(min(one[2], other[2]) - max(one[0], other[0]), 0.0)
    height = max(min(one[3], other[3]) - max(one[1], other[1]), 0.0)
    inter = width * height
    union = (one[2] - one[0]) * (one[3] - one[1]) + (other[2] - other[0]) * (other[3] - other[1]) - inter
    return inter / union if union > 0 else 0.0
