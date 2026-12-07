"""How an eye tracker's export is read. A reader turns one device's files into samples and fixations on the clock and
pixels of the camera the tracker wears; placing them on the recording's clock and frames is left to eyes.read."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import InputNotFoundError, MacawError
from macaw.extractors import register_backend
from macaw.extractors.base import Backend

BACKEND_GROUP = "eye_readers"
# time: s from the camera video's first frame; x, y: px of its picture as a player shows it
SAMPLE_COLUMNS = ("time", "x", "y", "valid", "pupil")
FIXATION_COLUMNS = ("start", "end", "x", "y")
_TRUE = {"1", "1.0", "true", "yes"}
_FALSE = {"0", "0.0", "false", "no", ""}
_EMPTY = ["", "nan", "na", "n/a", "none", "null"]


def empty_fixations() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=float) for column in FIXATION_COLUMNS})


@dataclass
class EyeExport:
    samples: pd.DataFrame                       # SAMPLE_COLUMNS, valid as bool, pupil NaN where the device gives none
    fixations: pd.DataFrame = field(default_factory=empty_fixations)
    pupil_unit: str | None = None               # such as "mm"; None where unknown or no pupil is given


def _numbers(values: pd.Series, column: str, reader: str) -> pd.Series:
    """Empty cells read as missing; text that is not a number, such as a decimal comma, is refused rather than dropped."""
    parsed = pd.to_numeric(values, errors="coerce").astype(float)
    if pd.api.types.is_numeric_dtype(values):
        return parsed
    text = values.astype("string").str.strip()
    bad = parsed.isna() & values.notna() & ~text.str.lower().isin(_EMPTY).fillna(True)
    if bad.any():
        raise MacawError(
            f"the {reader} eye reader gave {int(bad.sum())} {column} value(s) that are not numbers, the first '{text[bad].iloc[0]}'; "
            "write numbers with a decimal point"
        )
    return parsed


def checked_export(export: EyeExport, reader: str) -> EyeExport:
    """The export in the columns and types eyes.read expects, refused with what a reader got wrong."""
    samples = export.samples
    missing = [column for column in SAMPLE_COLUMNS if column not in samples]
    if missing:
        raise MacawError(f"the {reader} eye reader gave samples without {', '.join(missing)}")
    samples = pd.DataFrame({
        **{column: _numbers(samples[column], column, reader) for column in ("time", "x", "y")},
        "valid": samples["valid"].astype(bool),
        "pupil": _numbers(samples["pupil"], "pupil", reader),
    })
    samples = samples[np.isfinite(samples["time"])].sort_values("time", kind="stable").reset_index(drop=True)
    samples.loc[~np.isfinite(samples["x"]) | ~np.isfinite(samples["y"]), "valid"] = False
    fixations = export.fixations
    missing = [column for column in FIXATION_COLUMNS if column not in fixations]
    if missing:
        raise MacawError(f"the {reader} eye reader gave fixations without {', '.join(missing)}")
    fixations = pd.DataFrame({column: _numbers(fixations[column], column, reader) for column in FIXATION_COLUMNS})
    fixations = fixations[np.isfinite(fixations["start"]) & (fixations["end"] >= fixations["start"])].reset_index(drop=True)
    return EyeExport(samples=samples, fixations=fixations, pupil_unit=export.pupil_unit)


class EyeReader(Backend):
    """Reads one kind of eye tracker's export from the eyes folder beside the video of the camera it wears."""

    def check_available(self) -> None:
        return None

    @abstractmethod
    def read(self, folder: Path, video: Path) -> EyeExport:
        """Samples with time in seconds from the first frame of video, the camera's own file, and x and y in pixels of
        its picture as a player shows it; valid False where the tracker lost the eye. Fixations, where the device gives
        them, on the same clock and pixels."""


def _table_file(folder: Path, stem: str) -> Path | None:
    for suffix in (".csv", ".tsv", ".csv.gz", ".tsv.gz"):
        path = folder / f"{stem}{suffix}"
        if path.is_file():
            return path
    return None


def _read_table(path: Path) -> pd.DataFrame:
    separator = "\t" if ".tsv" in path.name else ","
    table = pd.read_csv(path, sep=separator)
    table.columns = [str(column).strip().lower() for column in table.columns]
    return table


def _flags(values: pd.Series, path: Path) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values
    text = values.fillna("").astype(str).str.strip().str.lower()
    unknown = sorted(set(text) - _TRUE - _FALSE)
    if unknown:
        raise MacawError(f"{path.name}: the valid column holds {', '.join(unknown[:5])}; write 1 or 0, or true or false")
    return text.isin(_TRUE)


@register_backend(BACKEND_GROUP)
class TableEyeReader(EyeReader):
    """gaze.csv (or .tsv, either gzipped) with time, x, y and optionally valid and pupil; fixations.csv with start, end,
    x and y where the device gives them."""

    name = "table"
    version = "0.1.0"

    def read(self, folder: Path, video: Path) -> EyeExport:
        path = _table_file(folder, "gaze")
        if path is None:
            raise InputNotFoundError(f"{folder} holds no gaze.csv or gaze.tsv: the table eye reader reads time, x and y from it")
        table = _read_table(path)
        missing = [column for column in ("time", "x", "y") if column not in table]
        if missing:
            raise MacawError(f"{path.name} has no column {', '.join(missing)}; it needs time (s from the video's first frame), x and y (px)")
        samples = pd.DataFrame({
            "time": table["time"], "x": table["x"], "y": table["y"],
            "valid": _flags(table["valid"], path) if "valid" in table else True,
            "pupil": table["pupil"] if "pupil" in table else np.nan,
        })
        fixations = empty_fixations()
        found = _table_file(folder, "fixations")
        if found is not None:
            fixations = _read_table(found)
            missing = [column for column in FIXATION_COLUMNS if column not in fixations]
            if missing:
                raise MacawError(f"{found.name} has no column {', '.join(missing)}; it needs start and end (s) and x and y (px)")
        return EyeExport(samples=samples, fixations=fixations)
