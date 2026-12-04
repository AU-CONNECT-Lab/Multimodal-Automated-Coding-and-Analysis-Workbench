"""The parts of a recording left in the analysis once the stretches segment.cut_marks names are cut out; each kept piece is
treated like a recording of its own, so nothing that needs two moments in a row reaches across a cut."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

Span = Sequence[float]
# said of every measure whose denominator is time, or frames, of the analysed part
TIME_NOT_COUNTED = "Time cut out by segment.cut_marks is not counted."
FRAMES_NOT_COUNTED = "Frames cut out by segment.cut_marks are not counted."
# a frame's time worked out a hair below an edge still falls where the frame counts and the black copies put it
_EDGE = 1e-9


def kept_spans(cuts: Iterable[Span], start: float, end: float) -> list[tuple[float, float]]:
    """The pieces of start to end outside every cut, in time order."""
    kept, at = [], float(start)
    for low, high in sorted((float(a), float(b)) for a, b in cuts):
        if high <= at or low >= end:
            continue
        if low > at:
            kept.append((at, low))
        at = max(at, high)
    if at < end:
        kept.append((at, float(end)))
    return kept


def kept_seconds(cuts: Iterable[Span], start: float, end: float) -> float:
    cuts = list(cuts)
    if not cuts:
        return end - start
    return float(sum(high - low for low, high in kept_spans(cuts, start, end)))


def cut_seconds(cuts: Iterable[Span], start: float, end: float) -> float:
    return float(sum(max(min(b, end) - max(a, start), 0.0) for a, b in cuts))


def outside_cuts(frame: pd.DataFrame, cuts: Iterable[Span], *, low: str = "t_start", high: str = "t_end") -> pd.DataFrame:
    """The rows cut at the edge of every stretch cut out, a row across one split in two and one inside it gone."""
    cuts = list(cuts)
    if not cuts or frame.empty:
        return frame
    starts, ends = frame[low].to_numpy(dtype=float), frame[high].to_numpy(dtype=float)
    pieces = []
    for a, b in kept_spans(cuts, -math.inf, math.inf):
        inside = (ends > a) & (starts < b)
        piece = frame[inside].copy()
        piece[low] = np.maximum(starts[inside], a)
        piece[high] = np.minimum(ends[inside], b)
        pieces.append(piece)
    return pd.concat(pieces).sort_index(kind="stable").reset_index(drop=True)


def in_cuts(times, cuts: Iterable[Span]) -> np.ndarray:
    """Whether each time lies in a cut, its start included and its end not."""
    times = np.asarray(times, dtype=float)
    found = np.zeros(times.shape, dtype=bool)
    for low, high in cuts:
        found |= (times >= low - _EDGE) & (times < high - _EDGE)
    return found


def piece_of(times, cuts: Iterable[Span]) -> np.ndarray:
    """The kept piece each time falls in, counted by the cuts that end at or before it; equal numbers share a piece."""
    ends = np.sort(np.asarray([float(high) for _, high in cuts], dtype=float)) - _EDGE
    return np.searchsorted(ends, np.asarray(times, dtype=float), side="right")


def by_piece(frame: pd.DataFrame, cuts: Iterable[Span], column: str = "t_start") -> list[pd.DataFrame]:
    """frame split into the kept pieces its rows start in; the whole frame where nothing was cut out."""
    cuts = list(cuts)
    if not cuts or frame.empty:
        return [frame]
    pieces = piece_of(frame[column].to_numpy(dtype=float), cuts)
    return [frame[pieces == piece] for piece in np.unique(pieces)]


def frames_between(item, start_s: float, end_s: float) -> int:
    """Frames of a video whose time on the recording clock falls in start_s to end_s, end excluded."""
    if not item.fps:
        return 0
    first = max(math.ceil((start_s - item.offset_s) * item.fps - _EDGE), 0)
    stop = math.ceil((end_s - item.offset_s) * item.fps - _EDGE)
    if item.span_s is not None:
        stop = min(stop, math.floor(item.span_s * item.fps + 1e-9))
    return max(stop - first, 0)


def frames_cut(item, start_s: float, end_s: float, cuts: Iterable[Span]) -> int:
    """The frames of a video from start_s to end_s that lie in a stretch cut out."""
    return sum(frames_between(item, max(a, start_s), min(b, end_s)) for a, b in cuts if b > start_s and a < end_s)


def frames_kept(item, start_s: float, end_s: float, cuts: Iterable[Span] = ()) -> int:
    return frames_between(item, start_s, end_s) - frames_cut(item, start_s, end_s, cuts)
