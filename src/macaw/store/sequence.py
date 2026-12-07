"""Equally spaced nominal sequences.

The long table cannot hold one: its value column is float64, and a state like AB is not a
number. Recurrence analysis and the categorical time-series tools around it eat exactly this
shape, so it is an export target of its own rather than another set of feature rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

EMPTY_STATE = "none"
SPEAKING_STATE = "speaking"
OVERLAP_STATE = "overlap"
SEQUENCE_COLUMNS = ("recording_id", "series", "t", "state")
JOINT_COLUMNS = ("recording_id", "t", "state")
# a coder of its own makes a series of its own, so two coders of one tier are never mixed in a cell
DEFAULT_SERIES_COLUMNS = ("subject_id", "tier", "annotator")


def _empty(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series([], dtype="object") for column in columns})


def to_state_sequence(
    intervals: pd.DataFrame,
    *,
    step_s: float,
    state_column: str = "label",
    series_columns: Sequence[str] = DEFAULT_SERIES_COLUMNS,
    t_start: float | None = None,
    t_end: float | None = None,
    empty_state: str = EMPTY_STATE,
    cuts=(),
) -> pd.DataFrame:
    """Labelled intervals resampled onto a fixed grid: recording_id | series | t | state.

    A cell takes the state covering most of it, ties going alphabetically, which is the rule the
    agreement grid already uses. Cells nobody covered get empty_state rather than being left out,
    because a sequence with holes is not a sequence. A cell at least half in a stretch cut out has
    no state: nothing was analysed there, which is not the same as nobody doing anything.
    """
    if step_s <= 0:
        raise ValueError("step_s must be positive")
    if intervals is None or intervals.empty:
        return _empty(SEQUENCE_COLUMNS)

    frame = intervals.dropna(subset=[state_column]).copy()
    starts = pd.to_numeric(frame["t_start"], errors="coerce")
    ends = pd.to_numeric(frame["t_end"], errors="coerce")
    frame = frame[np.isfinite(starts) & np.isfinite(ends) & (ends > starts)]
    if frame.empty:
        return _empty(SEQUENCE_COLUMNS)

    frame["_start"] = pd.to_numeric(frame["t_start"], errors="coerce")
    frame["_end"] = pd.to_numeric(frame["t_end"], errors="coerce")
    origin = float(t_start) if t_start is not None else float(frame["_start"].min())
    stop = float(t_end) if t_end is not None else float(frame["_end"].max())
    n_cells = len(state_grid(origin, stop, step_s))
    if n_cells <= 0:
        return _empty(SEQUENCE_COLUMNS)

    if "recording_id" not in frame.columns:
        frame["recording_id"] = ""
    present = [column for column in series_columns if column in frame.columns]

    hidden = cut_cells(origin, step_s, n_cells, cuts)
    rows: list[tuple] = []
    for key, group in frame.groupby(["recording_id"] + present, dropna=False, sort=True):
        parts = key if isinstance(key, tuple) else (key,)
        recording_id = str(parts[0])
        series = "|".join(str(part) for part in parts[1:]) or "all"
        coverage = _coverage(group, origin, step_s, n_cells, state_column)
        for index in range(n_cells):
            state = None if hidden[index] else _winner(coverage[index], empty_state)
            rows.append((recording_id, series, origin + index * step_s, state))

    return pd.DataFrame(rows, columns=list(SEQUENCE_COLUMNS))


def state_grid(t_start: float, t_end: float, step_s: float) -> np.ndarray:
    """The start of every cell from t_start up to t_end."""
    return t_start + np.arange(max(int(np.ceil((t_end - t_start) / step_s - 1e-9)), 0)) * step_s


def cut_cells(origin: float, step_s: float, n_cells: int, cuts=()) -> np.ndarray:
    """Whether each cell of the grid lies at least half in a stretch cut out."""
    low = origin + np.arange(n_cells) * step_s
    covered = np.zeros(n_cells)
    for start, end in cuts:
        covered += np.clip(np.minimum(low + step_s, end) - np.maximum(low, start), 0.0, None)
    return covered >= step_s / 2.0


def _coverage(
    group: pd.DataFrame, origin: float, step_s: float, n_cells: int, state_column: str
) -> list[dict[str, float]]:
    cells: list[dict[str, float]] = [{} for _ in range(n_cells)]
    starts = group["_start"].to_numpy(dtype=float)
    ends = group["_end"].to_numpy(dtype=float)
    states = group[state_column].astype(str).to_numpy()

    for start, end, state in zip(starts, ends, states):
        first = max(0, int(np.floor((start - origin) / step_s)))
        last = min(n_cells, int(np.ceil((end - origin) / step_s)))
        for index in range(first, last):
            low = max(start, origin + index * step_s)
            high = min(end, origin + (index + 1) * step_s)
            if high <= low:
                continue
            bucket = cells[index]
            bucket[state] = bucket.get(state, 0.0) + (high - low)
    return cells


def _winner(bucket: dict[str, float], empty_state: str) -> str:
    if not bucket:
        return empty_state
    top = max(bucket.values())
    return sorted(state for state, seconds in bucket.items() if seconds == top)[0]


def speaking_intervals(utterances: pd.DataFrame) -> pd.DataFrame:
    """Each person's own series of when they were talking; overlap needs no state of its own."""
    out = utterances.loc[:, ["recording_id", "subject_id", "t_start", "t_end"]].copy()
    out["label"] = SPEAKING_STATE
    return out


def floor_intervals(turns: pd.DataFrame, *, overlap_state: str = OVERLAP_STATE) -> pd.DataFrame:
    """One series for the recording: whose turn it is, or overlap_state while two turns run at once."""
    columns = ["recording_id", "series", "t_start", "t_end", "label"]
    if turns is None or turns.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for recording_id, group in turns.groupby("recording_id", sort=True):
        edges = np.unique(np.concatenate([group["t_start"].to_numpy(float), group["t_end"].to_numpy(float)]))
        starts, ends = group["t_start"].to_numpy(float), group["t_end"].to_numpy(float)
        who = group["subject_id"].astype(str).to_numpy()
        for low, high in zip(edges[:-1], edges[1:]):
            middle = (low + high) / 2.0
            speakers = sorted(set(who[(starts <= middle) & (ends > middle)]))
            if speakers:
                rows.append((recording_id, "floor", low, high, speakers[0] if len(speakers) == 1 else overlap_state))
    return pd.DataFrame(rows, columns=columns)


def to_joint_sequence(sequence: pd.DataFrame, *, separator: str = "") -> pd.DataFrame:
    """One state per time step for the whole recording: the per-series states concatenated in a
    fixed order. This is where AA / AB / BA / BB comes from."""
    if sequence is None or sequence.empty:
        return _empty(JOINT_COLUMNS)

    ordered = sequence.sort_values(["recording_id", "t", "series"], kind="stable")
    joined = (
        ordered.groupby(["recording_id", "t"], sort=True)["state"]
        # a step cut out in one series is cut out in all of them
        .apply(lambda states: None if states.isna().any() else separator.join(states.astype(str)))
        .reset_index()
    )
    return joined.loc[:, list(JOINT_COLUMNS)]


def export_state_sequence(sequence: pd.DataFrame, path: Path) -> Path:
    """csv, because the toolboxes that want this shape live in R and MATLAB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sequence.to_csv(path, index=False, encoding="utf-8")
    return path
