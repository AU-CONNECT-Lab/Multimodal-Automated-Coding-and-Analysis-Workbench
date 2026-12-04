"""Turns become floor transfers: who handed over to whom, how fast, and who cut in."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from macaw.config.schema import TurnsSection
from macaw.extractors import register_extractor
from macaw.extractors.audio.content.diarization import SHARED_MODE, turn_takers
from macaw.extractors.base import Extractor, ExtractorResult, QCWarning
from macaw.extractors.prep import MediaPrepExtractor, cuts_of, load_prep, prep_info_path
from macaw.project.cuts import TIME_NOT_COUNTED, by_piece, kept_seconds
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.project.segments import Segment
from macaw.store import _io
from macaw.store.longtable import build_long_rows, concat_long_tables
from macaw.store.schema import Scale, empty_frame
from macaw.turns.segmentation import (
    TURNS_NAME, TurnStructureExtractor, floor_turns, load_turns, turns_between, turns_saved,
)

TRANSITIONS_NAME = "transitions.parquet"

TRANSITION_SCHEMA: dict[str, str] = {
    "recording_id": "string",
    "transition_index": "int64",
    "from_subject": "string",
    "to_subject": "string",
    "from_turn_index": "int64",
    "to_turn_index": "int64",
    "is_switch": "bool",
    "prev_end": "float64",
    "next_start": "float64",
    "fto_s": "float64",
    "transition_type": "string",
    "within": "bool",
}

_TRANSITION_COLUMNS = [column for column in TRANSITION_SCHEMA if column != "recording_id"]

# below this a transition rate or an FTO distribution is noise, whatever the numbers say
_MIN_SWITCHES = 10
_OVERLAP_WARN = 0.5


def detect_transitions(turns: pd.DataFrame, cuts=()) -> pd.DataFrame:
    """Gap is positive, overlap negative. Stored per speaker pair, never as A/B. The floor does not pass across a
    stretch cut out: each kept piece has its own transitions.

    The floor passes between the turns that hold it, in order of their start. Consecutive ones are not always by
    different people: a speaker who pauses for longer than max_gap_s with nobody cutting in starts a new turn of their
    own. Those rows are kept as holds so the transition matrix has a diagonal, and every floor transfer statistic
    filters on is_switch. A turn that starts and ends inside a longer turn of somebody else's leaves the floor where it
    was: it gets a row marked within, from the turn it lies in, its offset minus its own length."""
    pieces = by_piece(turns, cuts)
    if len(pieces) > 1:
        return _numbered([_detect(piece) for piece in pieces])
    return _detect(turns)


def _numbered(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [part for part in parts if not part.empty]
    out = pd.concat(parts, ignore_index=True) if parts else empty_frame(TRANSITION_SCHEMA).loc[:, _TRANSITION_COLUMNS]
    out["transition_index"] = np.arange(len(out), dtype=np.int64)
    return out.loc[:, _TRANSITION_COLUMNS]


def _detect(turns: pd.DataFrame) -> pd.DataFrame:
    if len(turns) < 2:
        return empty_frame(TRANSITION_SCHEMA).loc[:, _TRANSITION_COLUMNS]

    frame = turns.sort_values(["t_start", "t_end"], kind="stable").reset_index(drop=True)
    inside = frame["within"].astype(bool).to_numpy()
    floor = frame[~inside].reset_index(drop=True)
    parts = [_floor_rows(floor)] if len(floor) > 1 else []
    if inside.any():
        parts.append(_within_rows(frame[inside], floor))
    if not parts:
        return empty_frame(TRANSITION_SCHEMA).loc[:, _TRANSITION_COLUMNS]
    out = pd.concat(parts, ignore_index=True).sort_values(["next_start", "within"], kind="stable").reset_index(drop=True)
    out["transition_index"] = np.arange(len(out), dtype=np.int64)
    return out.loc[:, _TRANSITION_COLUMNS]


def _floor_rows(floor: pd.DataFrame) -> pd.DataFrame:
    previous = floor.iloc[:-1].reset_index(drop=True)
    following = floor.iloc[1:].reset_index(drop=True)
    from_values = previous["subject_id"].astype(str).to_numpy()
    to_values = following["subject_id"].astype(str).to_numpy()
    prev_end = previous["t_end"].to_numpy(dtype=float)
    next_start = following["t_start"].to_numpy(dtype=float)
    fto = next_start - prev_end
    is_switch = from_values != to_values
    return pd.DataFrame(
        {
            "from_subject": from_values,
            "to_subject": to_values,
            "from_turn_index": previous["turn_index"].to_numpy(dtype=np.int64),
            "to_turn_index": following["turn_index"].to_numpy(dtype=np.int64),
            "is_switch": is_switch,
            "prev_end": prev_end,
            "next_start": next_start,
            "fto_s": fto,
            "transition_type": np.where(~is_switch, "hold", np.where(fto >= 0.0, "gap", "overlap")),
            "within": False,
        }
    )


def _within_rows(inside: pd.DataFrame, floor: pd.DataFrame) -> pd.DataFrame:
    """One row per turn inside another's, from the latest-starting floor turn of somebody else's that holds it; one
    held by no floor turn, as when it lies inside talk that is itself inside a turn, names its own speaker on both sides."""
    starts, ends = floor["t_start"].to_numpy(dtype=float), floor["t_end"].to_numpy(dtype=float)
    speakers = floor["subject_id"].astype(str).to_numpy()
    indices = floor["turn_index"].to_numpy(dtype=np.int64)
    own = inside["subject_id"].astype(str).to_numpy()
    start = inside["t_start"].to_numpy(dtype=float)
    end = inside["t_end"].to_numpy(dtype=float)
    givers, given = own.copy(), np.full(len(inside), -1, dtype=np.int64)
    for position in range(len(inside)):
        holding = np.flatnonzero((speakers != own[position]) & (starts <= start[position]) & (ends > end[position]))
        if holding.size:
            pick = holding[np.argmax(starts[holding])]
            givers[position], given[position] = speakers[pick], indices[pick]
    return pd.DataFrame(
        {
            "from_subject": givers,
            "to_subject": own,
            "from_turn_index": given,
            "to_turn_index": inside["turn_index"].to_numpy(dtype=np.int64),
            "is_switch": False,
            "prev_end": end,
            "next_start": start,
            "fto_s": start - end,
            "transition_type": "within",
            "within": True,
        }
    )


def classify_overlaps(transitions: pd.DataFrame, *, interruption_s: float, backchannel_s: float = 1.0) -> pd.DataFrame:
    """Overlap beyond interruption_s takes the floor; shorter is a backchannel when the floor came straight back, which
    is directly observable here, so nothing has to be inferred from duration. Talk inside another's turn never took
    the floor: up to backchannel_s it is a backchannel, longer an attempt to take the floor."""
    if transitions.empty:
        return transitions

    out = transitions.copy()
    kind = out["transition_type"].astype(str).to_numpy().copy()
    fto = out["fto_s"].to_numpy(dtype=float)
    inside = out["within"].astype(bool).to_numpy()
    floor = np.flatnonzero(~inside)
    from_values = out["from_subject"].astype(str).to_numpy()[floor]
    to_values = out["to_subject"].astype(str).to_numpy()[floor]

    # the floor came back when the next transfer hands it to whoever just lost it
    returned = np.zeros(len(out), dtype=bool)
    returned[floor[:-1]] = to_values[1:] == from_values[:-1]

    is_overlap = kind == "overlap"
    long_enough = is_overlap & (-fto > interruption_s)
    kind[long_enough] = "interruption"
    kind[is_overlap & ~long_enough & returned] = "backchannel"
    kind[inside] = np.where(-fto[inside] <= backchannel_s, "backchannel", "attempt")

    out["transition_type"] = kind
    return out


def transitions_from(turns: pd.DataFrame, cfg: TurnsSection, cuts=()) -> pd.DataFrame:
    """Each kept piece on its own, so whether the floor came back is not read across a stretch cut out."""
    parts = [
        classify_overlaps(detect_transitions(piece), interruption_s=cfg.interruption_overlap_s, backchannel_s=cfg.backchannel_max_s)
        for piece in by_piece(turns, cuts)
    ]
    return parts[0] if len(parts) == 1 else _numbered(parts)


def floor_rows(transitions: pd.DataFrame) -> pd.DataFrame:
    """The transfers and holds of the floor, without talk inside another's turn."""
    if transitions.empty:
        return transitions
    return transitions[~transitions["within"].astype(bool).to_numpy()]


def floor_transfer_efficiency(transitions: pd.DataFrame, cfg: TurnsSection) -> dict[str, float]:
    transitions = floor_rows(transitions)
    is_switch = _switch_mask(transitions)
    fto = (
        transitions["fto_s"].to_numpy(dtype=float)
        if not transitions.empty
        else np.empty(0, dtype=float)
    )
    switches = fto[is_switch]
    holds = fto[~is_switch]
    gaps = switches[switches >= 0.0]
    n_switches = len(switches)

    # overlaps make the mean sit near zero, so the ratio is only meaningful on gaps
    gap_mean = float(gaps.mean()) if gaps.size else np.nan
    gap_cv = (
        float(np.std(gaps, ddof=1)) / gap_mean if gaps.size > 1 and gap_mean > 0 else np.nan
    )

    return {
        "n_transitions": float(len(transitions)),
        "n_switches": float(n_switches),
        "n_holds": float(len(holds)),
        "median_fto_s": float(np.median(switches)) if n_switches else np.nan,
        "sd_fto_s": float(np.std(switches, ddof=1)) if n_switches > 1 else np.nan,
        "gap_cv": gap_cv,
        "smooth_transfer_ratio": (
            float(np.mean(np.abs(switches) <= cfg.smooth_transfer_gap_s))
            if n_switches
            else np.nan
        ),
        "gap_ratio": float(gaps.size) / n_switches if n_switches else np.nan,
        "overlap_ratio": 1.0 - float(gaps.size) / n_switches if n_switches else np.nan,
        "median_hold_s": float(np.median(holds)) if holds.size else np.nan,
    }


def transition_matrix(turns: pd.DataFrame, subject_ids: list[str], cuts=()) -> pd.DataFrame:
    """N x N: who held the floor after whom, so talk inside somebody else's turn is left out, and within each kept piece."""
    matrix = pd.DataFrame(
        np.zeros((len(subject_ids), len(subject_ids)), dtype=np.int64),
        index=pd.Index(list(subject_ids), name="from_subject"),
        columns=pd.Index(list(subject_ids), name="to_subject"),
    )
    for source, target in floor_pairs(turns, cuts):
        if source in matrix.index and target in matrix.columns:
            matrix.loc[source, target] += 1
    return matrix


def floor_pairs(turns: pd.DataFrame, cuts=()) -> list[tuple[str, str]]:
    """(speaker, the next to hold the floor) for every two floor turns in a row that no stretch cut out lies between."""
    pairs = []
    for piece in by_piece(floor_turns(turns), cuts):
        speakers = piece.sort_values("t_start", kind="stable")["subject_id"].astype(str).to_numpy()
        pairs += list(zip(speakers, speakers[1:]))
    return pairs


def _switch_mask(transitions: pd.DataFrame) -> np.ndarray:
    if transitions.empty:
        return np.zeros(0, dtype=bool)
    return transitions["is_switch"].astype(bool).to_numpy()


def read_transitions(path: Path) -> pd.DataFrame:
    return _io.read_file(Path(path), TRANSITION_SCHEMA, "transitions")


def load_transitions(config, recording_id: str) -> pd.DataFrame:
    root = layout_for(config, create=False).artifacts_dir(
        recording_id, TransitionExtractor.name
    )
    return read_transitions(root / TRANSITIONS_NAME)


_EVENT_SPECS = {
    "fto_s": (
        "Floor transfer offset: seconds between one speaker stopping and subject_id starting. "
        "Positive is a gap, negative an overlap. subject_id_b held the floor before.",
        "s",
        "mean",
    ),
    "response_latency_s": (
        "The same offset restricted to gaps, so it reads as how long subject_id waited. "
        "Absent on overlaps.",
        "s",
        "mean",
    ),
}

_SUBJECT_SPECS = {
    "n_turns_taken_from_other": ("Times subject_id took the floor from somebody else.", "count", "sum"),
    "median_response_latency_s": (
        "Median wait before subject_id picks up, gaps only.",
        "s",
        "mean",
    ),
    "mean_fto_s": ("Mean floor transfer offset before subject_id picks up.", "s", "mean"),
    "n_interruptions_made": (
        "Times subject_id took the floor with an overlap longer than interruption_overlap_s.",
        "count",
        "sum",
    ),
    "n_backchannels_made": (
        "Times subject_id spoke without taking the floor: inside somebody else's turn for at most backchannel_max_s, or "
        "with a short overlap after which the floor went straight back.",
        "count",
        "sum",
    ),
    "n_interruption_attempts_made": (
        "Times subject_id spoke inside somebody else's turn for longer than backchannel_max_s while that person kept the "
        "floor: talking over them without taking it.",
        "count",
        "sum",
    ),
    "interruptions_per_minute": (f"Interruptions by subject_id per minute of the analysed part, or the segment. {TIME_NOT_COUNTED}", "1/min", "mean"),
}

_PAIR_SPECS = {
    "transition_count": (
        "Turns where subject_id took the floor from subject_id_b, the same direction as fto_s. The two are equal on the "
        "diagonal, where the same speaker restarted after a long pause.",
        "count",
        "sum",
    ),
    "pair_median_fto_s": (
        "Median floor transfer offset for that same direction.",
        "s",
        "mean",
    ),
}

_RECORDING_SPECS = {
    "n_transitions": ("Adjacent turn pairs, switches and holds together; talk inside somebody else's turn is not one.", "count", "sum"),
    "n_switches": ("Adjacent turn pairs where the floor changed hands.", "count", "sum"),
    "n_holds": ("Adjacent turn pairs where the same speaker restarted.", "count", "sum"),
    "median_fto_s": ("Median floor transfer offset across all switches.", "s", "mean"),
    "sd_fto_s": (
        "Spread of the offsets with their signs kept. Emitted once for the whole recording "
        "and once per subject_id over the transfers that speaker received.",
        "s",
        "mean",
    ),
    "gap_cv": (
        "Coefficient of variation of the positive gaps. Overlaps are left out because a mean "
        "near zero makes the ratio meaningless.",
        None,
        "mean",
    ),
    "smooth_transfer_ratio": (
        "Share of switches within smooth_transfer_gap_s of the previous turn ending.",
        None,
        "mean",
    ),
    "gap_ratio": ("Share of switches that left a gap.", None, "mean"),
    "overlap_ratio": ("Share of switches that overlapped.", None, "mean"),
    "median_hold_s": ("Median pause when a speaker restarted instead of handing over.", "s", "mean"),
}

_NO_TURN = "Empty for a person who did not speak in the span."
_NO_TAKE = f"{_NO_TURN[:-1]}, or never took the floor from somebody else in it."
_TAKEN = f"{_NO_TURN} 0 means they spoke but never took the floor from somebody else, as when they spoke only inside another's turn."
_EVERY_SPAN = "Empty only outside the rows of the recording as a whole: every span gets a value."
_NO_SWITCH = "Empty when the floor never changed hands in the span."
_NEVER_INTERRUPTED = "0 means they never took the floor with an overlap longer than turns.interruption_overlap_s."
_MISSING = {
    "fto_s": "Empty only in rows of other events: every change of speaker has a value, and a speaker restarting their own turn has no row.",
    "response_latency_s": "Empty for a switch that overlapped, where subject_id started before subject_id_b had finished.",
    "median_response_latency_s": f"{_NO_TAKE} Also empty when they overlapped every time they took the floor.",
    "n_turns_taken_from_other": _TAKEN,
    "n_interruptions_made": f"{_NO_TURN} {_NEVER_INTERRUPTED}",
    "interruptions_per_minute": f"{_NO_TURN} {_NEVER_INTERRUPTED}",
    "n_backchannels_made": f"{_NO_TURN} 0 means they never spoke briefly inside somebody else's turn, nor overlapped briefly before the floor went straight back.",
    "n_interruption_attempts_made": f"{_NO_TURN} 0 means they never spoke inside somebody else's turn for longer than turns.backchannel_max_s.",
    "transition_count": (
        "Empty only outside pair rows: every ordered pair of those who can hold the floor, a person with themselves included, "
        "gets a value in every span. 0 means a turn of subject_id_b was never followed by one of subject_id there."
    ),
    "pair_median_fto_s": (
        "Empty where subject_id never took the floor from subject_id_b in the span, and always where the two are the same "
        "speaker, since a restart is not a handover."
    ),
    "n_transitions": f"{_EVERY_SPAN} 0 means fewer than two turns in the span.",
    "n_switches": f"{_EVERY_SPAN} 0 means the floor never changed hands in the span.",
    "n_holds": f"{_EVERY_SPAN} 0 means no speaker started a new turn of their own after a pause of turns.max_gap_s or more.",
    "median_fto_s": _NO_SWITCH,
    "sd_fto_s": (
        "Empty with fewer than two switches in the span; in a person's row, with fewer than two times they took the floor, and "
        "for a person who took no turn there."
    ),
    "gap_cv": "Empty with fewer than two switches that left a gap in the span, or when all those gaps are exactly 0 s.",
    "smooth_transfer_ratio": f"{_NO_SWITCH} 0 means no switch came within turns.smooth_transfer_gap_s of the previous turn ending.",
    "gap_ratio": f"{_NO_SWITCH} 0 means every switch overlapped.",
    "overlap_ratio": f"{_NO_SWITCH} 0 means no switch overlapped.",
    "median_hold_s": "Empty when no speaker restarted their own turn in the span.",
}


@register_extractor
class TransitionExtractor(Extractor):
    name = "turns.transitions"
    version = "0.3.0"
    scale = Scale.EVENT
    group = "turns"
    config_sections = ("turns", "text.diarization", "text.extra_voices")
    requires = (TurnStructureExtractor.name, MediaPrepExtractor.name)

    def check_available(self) -> None:
        return None

    def inputs_for(self, recording: Recording) -> list[Path]:
        root = layout_for(self.config, create=False).artifacts_dir(
            recording.recording_id, TurnStructureExtractor.name
        )
        return [root / TURNS_NAME, prep_info_path(self.config, recording.recording_id)]

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        turns = load_turns(self.config, recording.recording_id, others=True)
        prep = load_prep(self.config, recording.recording_id)

        transitions = transitions_from(turns, self.config.turns, prep.cuts)
        transitions["recording_id"] = recording.recording_id

        artifacts = {
            TRANSITIONS_NAME: _io.write_file(
                transitions, workspace / TRANSITIONS_NAME, TRANSITION_SCHEMA, "transitions"
            )
        }
        return ExtractorResult(
            rows=self._rows(recording, turns, transitions, prep),
            specs=self._specs(),
            artifacts=artifacts,
            warnings=self._warnings(recording, transitions, prep),
        )

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        if not turns_saved(self.config, recording.recording_id):
            return None
        _, turns = turns_between(self.config, recording.recording_id, start_s, end_s)
        cuts = cuts_of(self.config, recording.recording_id)
        return self._summary(recording, turns, transitions_from(turns, self.config.turns, cuts), (start_s, end_s), cuts)

    def segment_warnings(self, recording: Recording, segment: Segment) -> list[QCWarning]:
        if not turns_saved(self.config, recording.recording_id):
            return []
        _, turns = turns_between(self.config, recording.recording_id, segment.start_s, segment.end_s)
        transitions = transitions_from(turns, self.config.turns, cuts_of(self.config, recording.recording_id))
        return self._warnings_over(recording, transitions, (segment.start_s, segment.end_s), f"segment {segment.name}")

    def _rows(self, recording: Recording, turns, transitions, prep) -> pd.DataFrame:
        return concat_long_tables([self._events(recording, transitions), self._summary(recording, turns, transitions, (prep.t_origin_s, prep.t_origin_s + prep.duration_s), prep.cuts)])

    def _events(self, recording: Recording, transitions) -> pd.DataFrame:
        common = dict(recording_id=recording.recording_id, source=self.name, entities=recording.entities())
        switches = transitions[_switch_mask(transitions)]
        frames = []
        for (giver, taker), group in switches.groupby(
            ["from_subject", "to_subject"], observed=True
        ):
            fto = group["fto_s"].to_numpy(dtype=float)
            prev_end = group["prev_end"].to_numpy(dtype=float)
            next_start = group["next_start"].to_numpy(dtype=float)
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(
                        {
                            # an overlap runs backwards in time, so the span is the crossing
                            # itself and the sign lives in the value
                            "t_start": np.minimum(prev_end, next_start),
                            "t_end": np.maximum(prev_end, next_start),
                            "fto_s": fto,
                            "response_latency_s": np.where(fto >= 0.0, fto, np.nan),
                        }
                    ),
                    scale=Scale.EVENT,
                    subject_id=str(taker),
                    subject_id_b=str(giver),
                    **common,
                )
            )
        return concat_long_tables(frames)

    def _summary(self, recording: Recording, turns, transitions, window: tuple[float, float], cuts=()) -> pd.DataFrame:
        common = dict(recording_id=recording.recording_id, source=self.name, entities=recording.entities())
        minutes = kept_seconds(cuts, *window) / 60.0
        subject_ids = turn_takers(self.config, recording)
        switches = transitions[_switch_mask(transitions)]
        frames = []
        spoke = set(turns["subject_id"].astype(str)) if not turns.empty else set()
        to_subject = switches["to_subject"].astype(str).to_numpy()
        # everyone who spoke gets a row, so a person who never took over counts 0 rather than nothing
        for taker in [person for person in subject_ids if person in spoke]:
            group = switches[to_subject == taker]
            fto = group["fto_s"].to_numpy(dtype=float)
            gaps = fto[fto >= 0.0]
            kinds = group["transition_type"].astype(str).to_numpy()
            interruptions = float((kinds == "interruption").sum())
            mine = transitions[transitions["to_subject"].astype(str).to_numpy() == taker]["transition_type"].astype(str).to_numpy()
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(
                        {
                            "t_start": [window[0]],
                            "t_end": [window[1]],
                            "n_turns_taken_from_other": [float(len(group))],
                            "median_response_latency_s": [
                                float(np.median(gaps)) if gaps.size else np.nan
                            ],
                            "mean_fto_s": [float(fto.mean()) if fto.size else np.nan],
                            "sd_fto_s": [
                                float(np.std(fto, ddof=1)) if fto.size > 1 else np.nan
                            ],
                            "n_interruptions_made": [interruptions],
                            "n_backchannels_made": [float((mine == "backchannel").sum())],
                            "n_interruption_attempts_made": [float((mine == "attempt").sum())],
                            "interruptions_per_minute": [
                                interruptions / minutes if minutes > 0 else np.nan
                            ],
                        }
                    ),
                    scale=Scale.RECORDING,
                    subject_id=str(taker),
                    **common,
                )
            )

        matrix = transition_matrix(turns, subject_ids, cuts)
        pair_median = {
            (str(giver), str(taker)): float(value)
            for (giver, taker), value in switches.groupby(
                ["from_subject", "to_subject"], observed=True
            )["fto_s"]
            .median()
            .items()
        }
        for giver in matrix.index:
            for taker in matrix.columns:
                frames.append(
                    build_long_rows(
                        values=pd.DataFrame(
                            {
                                "t_start": [window[0]],
                                "t_end": [window[1]],
                                "transition_count": [float(matrix.at[giver, taker])],
                                "pair_median_fto_s": [
                                    pair_median.get((str(giver), str(taker)), np.nan)
                                ],
                            }
                        ),
                        scale=Scale.RECORDING,
                        subject_id=str(taker),
                        subject_id_b=str(giver),
                        **common,
                    )
                )

        summary = floor_transfer_efficiency(transitions, self.config.turns)
        frames.append(
            build_long_rows(
                values=pd.DataFrame(
                    {
                        "t_start": [window[0]],
                        "t_end": [window[1]],
                        **{feature: [value] for feature, value in summary.items()},
                    }
                ),
                scale=Scale.RECORDING,
                **common,
            )
        )
        return concat_long_tables(frames)

    def _warnings(self, recording: Recording, transitions, prep) -> list[QCWarning]:
        return self._warnings_over(recording, transitions, (prep.t_origin_s, prep.t_origin_s + prep.duration_s), "the task window")

    def _warnings_over(self, recording: Recording, transitions, window: tuple[float, float], scope: str) -> list[QCWarning]:
        warnings = []
        switches = transitions[_switch_mask(transitions)]

        if len(switches) < _MIN_SWITCHES:
            warnings.append(
                QCWarning(
                    check="transitions_too_few",
                    recording_id=recording.recording_id,
                    subject_id=None,
                    severity="warn",
                    message=(
                        f"Only {len(switches)} floor transfers in {scope}. Transition statistics "
                        "from so few are not stable enough to interpret."
                    ),
                    t_start=window[0],
                    t_end=window[1],
                )
            )

        responders = set(switches["to_subject"].astype(str)) if not switches.empty else set()
        for subject in recording.subjects:
            if subject.subject_id not in responders:
                warnings.append(
                    QCWarning(
                        check="transitions_never_responds",
                        recording_id=recording.recording_id,
                        subject_id=subject.subject_id,
                        severity="warn",
                        message=f"This speaker never took the floor from anybody else in {scope}.",
                        t_start=window[0],
                        t_end=window[1],
                    )
                )

        overlap_ratio = floor_transfer_efficiency(transitions, self.config.turns)["overlap_ratio"]
        if pd.notna(overlap_ratio) and overlap_ratio > _OVERLAP_WARN:
            warnings.append(
                QCWarning(
                    check="transitions_overlap_heavy",
                    recording_id=recording.recording_id,
                    subject_id=None,
                    severity="warn",
                    message=(
                        f"{overlap_ratio:.0%} of floor transfers in {scope} overlap. " + (
                            "Listen to the voices: one voice found twice, or two voices that hold each other's speech, overlap "
                            "where only one person spoke." if self.config.text.diarization == SHARED_MODE else
                            "Check that crosstalk suppression removed the leaked copies of each utterance."
                        )
                    ),
                    t_start=window[0],
                    t_end=window[1],
                )
            )
        return warnings

    def _specs(self) -> list[FeatureSpec]:
        cfg = self.config.turns
        params = {
            "max_gap_s": cfg.max_gap_s,
            "interruption_overlap_s": cfg.interruption_overlap_s,
            "smooth_transfer_gap_s": cfg.smooth_transfer_gap_s,
            "backchannel_max_s": cfg.backchannel_max_s,
        }
        groups = (
            (_EVENT_SPECS, Scale.EVENT),
            (_SUBJECT_SPECS, Scale.RECORDING),
            (_PAIR_SPECS, Scale.RECORDING),
            (_RECORDING_SPECS, Scale.RECORDING),
        )
        return [
            FeatureSpec(
                name=feature,
                description=description,
                unit=unit,
                scale=scale,
                group=self.group,
                extractor=self.name,
                extractor_version=self.version,
                params=params,
                aggregation=aggregation,
                missing=_MISSING.get(feature, _NO_TAKE),
                validation="none",
            )
            for specs, scale in groups
            for feature, (description, unit, aggregation) in specs.items()
        ]
