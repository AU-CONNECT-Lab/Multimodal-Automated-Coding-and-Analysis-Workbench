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
    last_in_view: int | None = None
    box: tuple[float, float, float, float] | None = None
    last_search: int | None = None
    last_check: int | None = None
    misses: int = 0
    # several things could be it in this time out of view, or instead of the thing followed, said once
    told: bool = False
    told_check: bool = False


class Refinder:
    """Fed each frame's outlines with seen, and asked before each frame with more for the starts to give the tracker
    there; events lists each look that found something."""

    def __init__(self, look: Callable[[np.ndarray, list[str]], pd.DataFrame], fps: float, lost_after_s: float | None,
                 check_every_s: float | None):
        self.look, self.fps = look, fps
        self.lost_after = None if lost_after_s is None else max(round(lost_after_s * fps), 1)
        self.check_every = None if check_every_s is None else max(round(check_every_s * fps), 1)
        self.events: list[dict] = []
        self._things: dict[str, _Followed] = {}
        self._previous: int | None = None
        self._way = 0

    def seen(self, frame: int, outlines: dict[str, tuple[np.ndarray, float]], in_view: float) -> None:
        for name, (mask, present) in outlines.items():
            thing = self._things.setdefault(name, _Followed())
            if present >= in_view and mask.any():
                ys, xs = np.nonzero(mask)
                thing.last_in_view, thing.told = frame, False
                thing.box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            elif thing.last_in_view is None:
                # started out of view: out of view since its start
                thing.last_in_view = frame

    def more(self, frame: int, picture: np.ndarray):
        from macaw.extractors.video.objects.track import TrackStart

        way = int(np.sign(frame - self._previous)) if self._previous is not None else 0
        if way and self._way and way != self._way:
            # following back is over and following on begins: nothing followed so far is followed in this pass
            self._things = {}
        self._way, self._previous = way or self._way, frame
        lost = [
            name for name, thing in self._things.items()
            if self.lost_after is not None and thing.last_in_view is not None and abs(frame - thing.last_in_view) >= self.lost_after
            and (thing.last_search is None or abs(frame - thing.last_search) >= self.lost_after)
        ]
        checked = [
            name for name, thing in self._things.items()
            if self.check_every is not None and name not in lost and thing.box is not None and abs(frame - thing.last_in_view) <= 1
            and (thing.last_check is None or abs(frame - thing.last_check) >= self.check_every)
        ]
        if not lost and not checked:
            return []
        found = self.look(picture, sorted(set(lost) | set(checked)))
        starts = []
        for name in lost:
            thing, mine = self._things[name], _boxes(found, name)
            thing.last_search = frame
            if len(mine) == 1:
                starts.append(TrackStart(name, frame, box=mine[0][0]))
                self._event(name, frame, LOST, mine, followed=True)
            elif len(mine) > 1 and not thing.told:
                thing.told = True
                self._event(name, frame, LOST, mine, followed=False)
        for name in checked:
            thing, mine = self._things[name], _boxes(found, name)
            thing.last_check = frame
            # the name not found says nothing: the finder misses things in view now and then
            if not mine:
                continue
            if any(overlap(box, thing.box) >= SAME_THING for box, _ in mine):
                thing.misses, thing.told_check = 0, False
                continue
            thing.misses += 1
            if thing.misses < MISSED_CHECKS:
                continue
            thing.misses = 0
            if len(mine) == 1:
                starts.append(TrackStart(name, frame, box=mine[0][0]))
                self._event(name, frame, CHECK, mine, followed=True)
            elif not thing.told_check:
                thing.told_check = True
                self._event(name, frame, CHECK, mine, followed=False)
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
