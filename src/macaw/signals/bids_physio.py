"""Continuous recordings stored as BIDS stores them: a headerless _physio or _stim table, its JSON, and the run's events."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import UnreadableSignalError
from macaw.signals.snirf import MARKER_COLUMNS, Snirf

SUFFIXES = ("_physio.tsv.gz", "_physio.tsv", "_stim.tsv.gz", "_stim.tsv")
# the run's events are named by their trial type, else by their value
EVENT_NAMES = ("trial_type", "value")
_TSV = re.compile(r"\.tsv(\.gz)?$", re.IGNORECASE)


def is_bids_physio(path: Path) -> bool:
    """Named as BIDS names a physiological recording and with its JSON beside it; a table named so without one is a table."""
    return path.name.lower().endswith(SUFFIXES) and sidecar(path).is_file()


def sidecar(path: Path) -> Path:
    return path.with_name(_TSV.sub(".json", path.name))


def events_of(path: Path) -> Path:
    """The run's events file beside it: the same name without the recording label and with _events.tsv."""
    stem = re.sub(r"_recording-[A-Za-z0-9]+", "", _TSV.sub("", path.name))
    return path.with_name(re.sub(r"_(physio|stim)$", "_events.tsv", stem, flags=re.IGNORECASE))


def read_bids_physio(path: Path) -> tuple[Snirf, list[str]]:
    """The recording as a SNIRF would read, its times counted from the run's start as its events are, and the columns
    left out for holding no numbers."""
    notes = sidecar(path)
    if not notes.is_file():
        raise UnreadableSignalError(f"{path.name}: no {notes.name} beside it, which BIDS requires for its columns, rate and start")
    try:
        meta = json.loads(notes.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise UnreadableSignalError(f"{notes.name}: cannot read it: {error}") from None
    columns, rate, start = meta.get("Columns"), meta.get("SamplingFrequency"), meta.get("StartTime")
    if not isinstance(columns, list) or not columns or not isinstance(rate, (int, float)) or rate <= 0 or not isinstance(start, (int, float)):
        raise UnreadableSignalError(f"{notes.name} needs Columns (a list), SamplingFrequency (in Hz, above 0) and StartTime (in s)")
    try:
        frame = pd.read_csv(path, sep="\t", header=None, low_memory=False)
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise UnreadableSignalError(f"{path.name}: cannot read the table: {error}") from None
    if frame.shape[1] != len(columns):
        raise UnreadableSignalError(f"{path.name} has {frame.shape[1]} columns, but {notes.name} names {len(columns)}")
    frame.columns = [str(column) for column in columns]
    channels, skipped = [], []
    for column in frame.columns:
        (channels if pd.to_numeric(frame[column], errors="coerce").notna().any() else skipped).append(column)
    data = frame[channels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    units = [str((meta.get(column) or {}).get("Units", "")) if isinstance(meta.get(column), dict) else "" for column in channels]
    found = Snirf(times=float(start) + np.arange(len(frame)) / float(rate), data=data, channels=channels,
                  kinds=["value"] * len(channels), markers=_events(events_of(path)), units=units)
    return found, skipped


def _events(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=list(MARKER_COLUMNS))
    try:
        # read as written, so a value such as 12 keeps its name where another row says n/a
        table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise UnreadableSignalError(f"{path.name}: cannot read the run's events: {error}") from None
    if "onset" not in table.columns:
        raise UnreadableSignalError(f"{path.name} has no onset column, which BIDS requires of an events file")
    onset = pd.to_numeric(table["onset"], errors="coerce")
    duration = pd.to_numeric(table["duration"], errors="coerce").fillna(0.0) if "duration" in table.columns else 0.0
    name = pd.Series("event", index=table.index, dtype=object)
    for column in reversed([column for column in EVENT_NAMES if column in table.columns]):
        given = table[column].str.strip()
        name = given.where(~given.isin(["", "n/a"]), name)
    markers = pd.DataFrame({"name": name.astype(str), "onset": onset, "duration": duration})
    return markers[markers["onset"].notna()].sort_values("onset", kind="stable").reset_index(drop=True)
