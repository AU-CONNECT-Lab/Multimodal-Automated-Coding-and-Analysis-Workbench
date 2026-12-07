"""What an analysis reads of one recording, or of one named segment of it: the measures, codes and tables `macaw export`
gives, each read noted with what it returned, so a later run knows whether the analysis has to run again."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd

from macaw.exceptions import MacawError

# the export's tables, each by the group `macaw export -f` writes it with
TABLE_KINDS = {
    "utterances": "transcript", "words": "transcript", "dropped": "transcript", "embeddings": "transcript",
    "turns": "turns", "transitions": "turns", "talk": "turns",
    "voices": "voices",
    "samples": "judge", "units": "judge",
    "warnings": "warnings", "candidates": "warnings",
    "marks": "marks",
}
SEQUENCES = ("speech", "floor", "codes")
# the column a table's rows are placed in time by, the first of these it has
_TIME_COLUMNS = ("t_start", "start_s", "t", "next_start")


def digest(frame: pd.DataFrame) -> str:
    """What a read returned, as a fingerprint that changes with any value, column or order."""
    hashed = hashlib.sha256(",".join(map(str, frame.columns)).encode("utf-8"))
    if len(frame):
        hashed.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return hashed.hexdigest()[:16]


@dataclass(frozen=True)
class Span:
    recording_id: str
    segment: str | None
    start_s: float
    end_s: float


@dataclass
class Read:
    """One call an analysis made, enough to make it again."""

    recording_id: str
    segment: str | None
    what: str
    args: dict
    digest: str

    def as_dict(self) -> dict:
        return {"recording_id": self.recording_id, "segment": self.segment, "what": self.what, "args": self.args, "digest": self.digest}


class Sources:
    """The project's recordings as the export gives them, each read once in a run of macaw analyze."""

    def __init__(self, config_path: Path, recording_ids: list[str]):
        """recording_ids: every recording an analysis may read, the others included."""
        from macaw.config.loader import resolve_config
        from macaw.project.layout import layout_for

        self.config_path = Path(config_path)
        self.config = resolve_config(self.config_path)
        self.layout = layout_for(self.config, create=False)
        self.recording_ids = list(recording_ids)
        self._own: dict[str, object] = {}
        self._loaded: dict[tuple, pd.DataFrame] = {}

    def own(self, recording_id: str):
        """The recording's own settings, its file laid over the project's."""
        if recording_id not in self._own:
            from macaw.config.loader import resolve_config

            self._own[recording_id] = resolve_config(self.config_path, recording_id=recording_id)
        return self._own[recording_id]

    def spans(self, recording_id: str) -> list[Span]:
        """The whole analysed part of the recording, then each named segment; none before prep.media has run."""
        return self._once(("spans", recording_id), lambda: self._spans(recording_id))

    def _spans(self, recording_id: str) -> list[Span]:
        from macaw.extractors.prep import load_prep
        from macaw.project.segments import segments_of

        own = self.own(recording_id)
        try:
            prep = load_prep(own, recording_id)
        except MacawError:
            return []
        self._loaded[("cuts", recording_id)] = [(float(a), float(b)) for a, b in prep.cuts]
        whole = Span(recording_id, None, prep.t_origin_s, prep.t_origin_s + prep.duration_s)
        return [whole, *(Span(recording_id, part.name, part.start_s, part.end_s) for part in segments_of(own, recording_id))]

    def cuts(self, recording_id: str) -> list[tuple[float, float]]:
        self.spans(recording_id)
        return self._loaded.get(("cuts", recording_id), [])

    def entities(self, recording_id: str) -> dict:
        from macaw.project.recording import build_recording

        def found() -> dict:
            recording = build_recording(recording_id, self.own(recording_id))
            return {"entities": recording.entities(), "people": [subject.subject_id for subject in recording.subjects]}

        return self._once(("entities", recording_id), found)

    def _once(self, key: tuple, make):
        if key not in self._loaded:
            self._loaded[key] = make()
        return self._loaded[key]

    def rows(self, recording_id: str) -> pd.DataFrame:
        key = ("rows", recording_id)
        if key not in self._loaded:
            from macaw.cli.export import recording_rows

            self._loaded[key] = recording_rows(self.config_path, recording_id)
        return self._loaded[key]

    def codes(self, recording_id: str) -> pd.DataFrame:
        key = ("codes", recording_id)
        if key not in self._loaded:
            from macaw.store.annotations import read_annotations
            from macaw.store.schema import ANNOTATION_SCHEMA, empty_frame

            path = self.layout.annotations_path(recording_id)
            self._loaded[key] = read_annotations(path) if path.exists() else empty_frame(ANNOTATION_SCHEMA)
        return self._loaded[key]

    def table(self, recording_id: str, name: str) -> pd.DataFrame:
        if name not in TABLE_KINDS:
            raise MacawError(f"there is no table {name}; the tables are {', '.join(TABLE_KINDS)}")
        built = ("built", recording_id, TABLE_KINDS[name])
        if built not in self._loaded:
            from macaw.project.tables import BUILDERS

            for inner, (frame, _, _) in BUILDERS[TABLE_KINDS[name]](self.own(recording_id), [recording_id]).items():
                self._loaded[("table", recording_id, inner)] = frame
            self._loaded[built] = pd.DataFrame()
        return self._loaded.get(("table", recording_id, name), pd.DataFrame())


@dataclass
class RecordingData:
    """One recording, or one named segment of it, as an analysis function receives it."""

    sources: Sources
    span: Span
    reads: list[Read] = field(default_factory=list)
    described: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    _entities: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._entities = self.sources.entities(self.span.recording_id)

    @property
    def recording_id(self) -> str:
        return self.span.recording_id

    @property
    def segment(self) -> str | None:
        """The named segment, or None for the whole analysed part of the recording."""
        return self.span.segment

    @property
    def start_s(self) -> float:
        return self.span.start_s

    @property
    def end_s(self) -> float:
        return self.span.end_s

    @property
    def cuts(self) -> list[tuple[float, float]]:
        """Stretches cut out of the analysis (segment.cut_marks) within the span, on the recording's clock."""
        return [(max(a, self.start_s), min(b, self.end_s)) for a, b in self.sources.cuts(self.recording_id) if b > self.start_s and a < self.end_s]

    @property
    def people(self) -> list[str]:
        return list(self._entities["people"])

    @property
    def entities(self) -> dict:
        """group_id, session_id, task and run, as read from the recording's name."""
        return dict(self._entities["entities"])

    def features(self, names: list[str] | None = None, scale: str | None = None, *, wide: bool = True) -> pd.DataFrame:
        """The measures as `macaw export` gives them; in a segment, its own summaries and the frames, events and windows
        that start inside it."""
        rows = self.sources.rows(self.recording_id)
        segments = rows["segment"]
        if self.segment is None:
            rows = rows[segments.isna()]
        else:
            starts = rows["t_start"].to_numpy(dtype=float)
            inside = segments.isna().to_numpy() & (rows["scale"].astype(str) != "recording").to_numpy() & (starts >= self.start_s) & (starts < self.end_s)
            rows = pd.concat([rows[(segments == self.segment).fillna(False).to_numpy()], rows[inside].assign(segment=self.segment)], ignore_index=True)
        if names is not None:
            rows = rows[rows["feature"].isin(list(names))]
        if scale is not None:
            rows = rows[rows["scale"].astype(str) == str(scale)]
        rows = rows.sort_values(["subject_id", "subject_id_b", "feature", "t_start"], kind="stable", na_position="first").reset_index(drop=True)
        if wide:
            from macaw.store.wide import DEFAULT_INDEX, to_wide

            rows = to_wide(rows) if len(rows) else pd.DataFrame(columns=DEFAULT_INDEX)
        return self._noted("features", {"names": None if names is None else list(names), "scale": scale, "wide": wide}, rows)

    def codes(self, tier: str | None = None, annotator: str | None = None) -> pd.DataFrame:
        """People's and the models' codes, one row per coded interval; in a segment, cut at its edges."""
        from macaw.project.segments import clip_intervals

        frame = self.sources.codes(self.recording_id)
        if tier is not None:
            frame = frame[frame["tier"] == tier]
        if annotator is not None:
            frame = frame[frame["annotator"] == annotator]
        frame = clip_intervals(frame, self.start_s, self.end_s)
        frame = frame.sort_values(["tier", "annotator", "subject_id", "t_start"], kind="stable").reset_index(drop=True)
        return self._noted("codes", {"tier": tier, "annotator": annotator}, frame)

    def table(self, name: str) -> pd.DataFrame:
        """One of the tables `macaw export -f` writes, such as turns, transitions or utterances; in a segment, the rows
        that start inside it."""
        frame = self.sources.table(self.recording_id, name)
        column = next((column for column in _TIME_COLUMNS if column in frame.columns), None)
        if column is not None and len(frame):
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            frame = frame[(values >= self.start_s) & (values < self.end_s)]
        return self._noted("table", {"name": name}, frame.reset_index(drop=True))

    def sequence(self, of: str = "speech", step_s: float = 1.0) -> pd.DataFrame:
        """A state per series on a grid of step_s from the span's start, as `macaw export -f sequence` gives it: speech (a
        series per person, speaking or none), floor (whose turn, or overlap) or codes (a series per person and tier); a
        cell at least half cut out has no state."""
        if of not in SEQUENCES:
            raise MacawError(f"there is no sequence of {of}; there are {', '.join(SEQUENCES)}")
        if step_s <= 0:
            raise MacawError(f"step_s {step_s:g} has to be above 0")
        cuts = self.cuts
        if of == "codes":
            from macaw.store.sequence import to_state_sequence

            found = to_state_sequence(
                self.sources.codes(self.recording_id).assign(recording_id=self.recording_id), step_s=step_s,
                t_start=self.start_s, t_end=self.end_s, cuts=cuts,
            )
        else:
            from macaw.cli.export import talk_sequence

            found = talk_sequence(self.sources.own(self.recording_id), self.recording_id, of, step_s, self.start_s, self.end_s, cuts)
        from macaw.store.sequence import SEQUENCE_COLUMNS

        frame = pd.DataFrame(columns=list(SEQUENCE_COLUMNS)) if found is None else found.reset_index(drop=True)
        return self._noted("sequence", {"of": of, "step_s": step_s}, frame)

    def others(self) -> Iterator[RecordingData]:
        """The project's other recordings, for a control such as pairs of people never recorded together: in a segment,
        those with a segment of the same name, as that segment."""
        for recording_id in self.sources.recording_ids:
            if recording_id == self.recording_id:
                continue
            match = [span for span in self.sources.spans(recording_id) if span.segment == self.segment]
            if match:
                yield RecordingData(self.sources, match[0], reads=self.reads)

    def describe(self, column: str, meaning: str, unit: str | None = None) -> None:
        """What a column of the result means, for the table's data dictionary."""
        self.described[column] = (meaning, unit)

    def _noted(self, what: str, args: dict, frame: pd.DataFrame) -> pd.DataFrame:
        self.reads.append(Read(self.recording_id, self.segment, what, args, digest(frame)))
        return frame.copy()


def read_again(sources: Sources, read: dict) -> str | None:
    """The fingerprint the same call gives now; None where its recording or segment is gone."""
    match = [span for span in sources.spans(read["recording_id"]) if span.segment == read["segment"]] if read["recording_id"] in sources.recording_ids else []
    if not match:
        return None
    data = RecordingData(sources, match[0])
    getattr(data, read["what"])(**read["args"])
    return data.reads[-1].digest
