"""Transfer, sample and multiscale entropy are excluded: all are biased on short series."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.extractors import register_extractor
from macaw.extractors.audio.content.diarization import turn_takers
from macaw.extractors.base import Extractor, ExtractorResult, QCWarning
from macaw.extractors.prep import MediaPrepExtractor, cuts_of, load_prep, prep_info_path
from macaw.project.cuts import by_piece
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.project.segments import Segment
from macaw.store.longtable import build_long_rows, concat_long_tables
from macaw.store.schema import Scale
from macaw.turns.segmentation import TURNS_NAME, TurnStructureExtractor, floor_turns, load_turns, turns_between, turns_saved
from macaw.turns.transitions import (
    TRANSITIONS_NAME,
    TransitionExtractor,
    floor_pairs,
    load_transitions,
    transition_matrix,
    transitions_from,
)

# five observations per state is the usual floor for a multinomial entropy estimate
_MIN_PER_STATE = 5
_MIN_WINDOWS = 10


def _shannon(counts, *, correct: bool = True) -> float:
    values = np.asarray(list(counts), dtype=float)
    values = values[values > 0]
    total = float(values.sum())
    if total <= 0:
        return np.nan

    p = values / total
    h = float(-(p * np.log2(p)).sum())
    if not correct:
        return h
    # the plug-in estimate is biased low, and worse on shorter recordings, so the bias would
    # masquerade as a real effect. Miller-Madow removes the leading term at no free parameter
    return h + (len(values) - 1) / (2.0 * total * math.log(2.0))


def _normalise(h: float, ceiling: float) -> float:
    if not np.isfinite(h) or ceiling <= 0:
        return np.nan
    # the correction can overshoot the ceiling when the series is tiny, which is exactly when
    # a QC warning is already firing
    return min(h / ceiling, 1.0)


def transition_entropy(matrix: pd.DataFrame, *, correct: bool = True) -> float:
    """Shannon entropy over the N x N state distribution; max is 2 bits when N=2."""
    return _shannon(np.asarray(matrix, dtype=float).ravel(), correct=correct)


def permutation_entropy(
    series: np.ndarray, *, order: int = 3, normalise: bool = True, correct: bool = True
) -> float:
    return pooled_permutation_entropy([series], order=order, normalise=normalise, correct=correct)


def pooled_permutation_entropy(
    pieces: list[np.ndarray], *, order: int = 3, normalise: bool = True, correct: bool = True
) -> float:
    """The patterns of each series counted together, none reaching from one series into the next."""
    found = [np.asarray(series, dtype=float) for series in pieces]
    found = [values[np.isfinite(values)] for values in found]
    found = [values for values in found if len(values) >= order]
    if order < 2 or not found:
        return np.nan

    windows = np.concatenate([np.lib.stride_tricks.sliding_window_view(values, order) for values in found])
    patterns = np.argsort(windows, axis=1, kind="stable")
    _, counts = np.unique(patterns, axis=0, return_counts=True)

    h = _shannon(counts, correct=correct)
    return _normalise(h, math.log2(math.factorial(order))) if normalise else h


def speaker_entropy(talk_time: dict[str, float]) -> float:
    """No bias correction: talk time is a measured duration, not a sample of counts."""
    return _shannon(talk_time.values(), correct=False)


def conditional_entropy(x: np.ndarray, y: np.ndarray, *, correct: bool = True) -> float:
    """H(partner response | my utterance); quantifies direction of influence."""
    left = list(np.asarray(x, dtype=object))
    right = list(np.asarray(y, dtype=object))
    if not left or len(left) != len(right):
        return np.nan

    joint = pd.Series(list(zip(left, right))).value_counts().to_numpy()
    marginal = pd.Series(left).value_counts().to_numpy()
    return _shannon(joint, correct=correct) - _shannon(marginal, correct=correct)


def _talk_time(turns: pd.DataFrame) -> dict[str, float]:
    turns = floor_turns(turns)
    if turns.empty:
        return {}
    held = (turns["t_end"] - turns["t_start"]).groupby(turns["subject_id"].astype(str)).sum()
    return {str(name): float(value) for name, value in held.items()}



_RECORDING_SPECS = {
    "transition_entropy_bits": (
        "Shannon entropy of the who-followed-whom distribution over all N x N speaker pairs. "
        "Miller-Madow corrected.",
        "bit",
        "mean",
    ),
    "transition_entropy_norm": (
        "The same quantity over its ceiling of log2(N^2), so recordings with different numbers "
        "of speakers can be compared.",
        None,
        "mean",
    ),
    "conditional_entropy_bits": (
        "How unpredictable the next speaker is once the current one is known. Emitted for the "
        "whole recording, and once per subject_id conditioned on that speaker holding the "
        "floor; the gap between the per-speaker values is the asymmetry of influence.",
        "bit",
        "mean",
    ),
    "conditional_entropy_norm": (
        "The same quantity over its ceiling of log2(N).",
        None,
        "mean",
    ),
    "permutation_entropy_fto_bits": (
        "Ordinal-pattern entropy of the floor transfer offset series, which measures how "
        "regular the rhythm of handovers is rather than how long they are.",
        "bit",
        "mean",
    ),
    "permutation_entropy_fto_norm": (
        "The same quantity over its ceiling of log2(order!).",
        None,
        "mean",
    ),
    "permutation_entropy_n": (
        "Ordinal patterns the estimate was built from. The sample size for the other entropies "
        "is n_transitions over in turns.transitions.",
        "count",
        "sum",
    ),
    "speaker_entropy_bits": (
        "Evenness of the floor-time split. Computed from durations rather than counts, so no "
        "bias correction applies.",
        "bit",
        "mean",
    ),
    "speaker_entropy_norm": (
        "The same quantity over its ceiling of log2(N); 1 is a perfectly even split.",
        None,
        "mean",
    ),
}


_ONE_SPEAKER = "Also empty when only one person can hold the floor, since the ceiling is then 0."
_FEW_TURNS = "Empty with fewer than two turns in the span, or in a window fewer than two starting in it."
_FEW_SWITCHES = "Empty with fewer changes of speaker in the span than turns.permutation_entropy_order."
_NO_FLOOR = "Empty when nobody took a turn in the span (in a window, none started in it), or when every such turn lasts no time."
_CONDITIONAL = (
    "Empty with fewer than two turns in the span; in a person's row, when no turn of theirs was followed by another, as when "
    "they took no turn there."
)
_SAME_PAIR = "0 means every pair of consecutive turns was the same pair of speakers."
_PREDICTABLE = "0 means the next speaker was always the same given the current one."
_ONE_PATTERN = "0 means every run of consecutive offsets followed the same ordinal pattern, as when they only rise."
_ONE_HOLDER = "0 means one speaker held all the floor time."
_MISSING = {
    "transition_entropy_bits": f"{_FEW_TURNS} {_SAME_PAIR}",
    "transition_entropy_norm": f"{_FEW_TURNS} {_ONE_SPEAKER} {_SAME_PAIR}",
    "conditional_entropy_bits": f"{_CONDITIONAL} {_PREDICTABLE}",
    "conditional_entropy_norm": f"{_CONDITIONAL} {_ONE_SPEAKER} {_PREDICTABLE}",
    "permutation_entropy_fto_bits": f"{_FEW_SWITCHES} {_ONE_PATTERN}",
    "permutation_entropy_fto_norm": f"{_FEW_SWITCHES} {_ONE_PATTERN}",
    "permutation_entropy_n": (
        "Empty only outside the rows of the recording as a whole: every span gets a value. 0 means fewer changes of speaker than "
        "turns.permutation_entropy_order, so the permutation entropies are empty."
    ),
    "speaker_entropy_bits": f"{_NO_FLOOR} {_ONE_HOLDER}",
    "speaker_entropy_norm": f"{_NO_FLOOR} {_ONE_SPEAKER} {_ONE_HOLDER}",
    "turn_pairs_n": "Empty only outside window rows: every window gets a value. 0 means fewer than two turns started in the window.",
}


_WINDOW_SPECS = {
    "turn_pairs_n": (
        "Consecutive turn pairs starting in the window, the sample its entropies were counted "
        "from. Fewer than five per state make them unstable.",
        "count",
        "sum",
    ),
}


def window_hop(cfg) -> float:
    """turns.window_hop_s, or half the window when it is not set."""
    return cfg.window_hop_s or cfg.window_s / 2.0


def _turns_in(turns: pd.DataFrame, low: float, high: float) -> pd.DataFrame:
    turns = floor_turns(turns)
    if turns.empty:
        return turns
    starts = turns["t_start"].to_numpy(dtype=float)
    return turns[(starts >= low) & (starts < high)]


def turn_pace(turns: pd.DataFrame, cuts=()) -> float:
    """Mean seconds from one turn's start to the next's within a part kept, the time scale a window has to span many of."""
    spanned, steps = 0.0, 0
    for piece in by_piece(floor_turns(turns), cuts):
        starts = np.sort(piece["t_start"].to_numpy(dtype=float))
        if len(starts) > 1:
            spanned, steps = spanned + float(starts[-1] - starts[0]), steps + len(starts) - 1
    return spanned / steps if steps else np.nan


@register_extractor
class EntropyExtractor(Extractor):
    name = "turns.entropy"
    version = "0.4.0"
    scale = Scale.WINDOW
    group = "turns"
    config_sections = ("turns", "text.diarization", "text.extra_voices")
    requires = (TransitionExtractor.name, TurnStructureExtractor.name, MediaPrepExtractor.name)

    def check_available(self) -> None:
        return None

    def inputs_for(self, recording: Recording) -> list[Path]:
        layout = layout_for(self.config, create=False)
        return [
            layout.artifacts_dir(recording.recording_id, TurnStructureExtractor.name) / TURNS_NAME,
            layout.artifacts_dir(recording.recording_id, TransitionExtractor.name)
            / TRANSITIONS_NAME,
            prep_info_path(self.config, recording.recording_id),
        ]

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        """Warns when the task duration yields too few windows to interpret."""
        turns = load_turns(self.config, recording.recording_id, others=True)
        transitions = load_transitions(self.config, recording.recording_id)
        prep = load_prep(self.config, recording.recording_id)

        return ExtractorResult(
            rows=self._rows(recording, turns, transitions, prep),
            specs=self._specs(),
            warnings=self._warnings(recording, turns, transitions, prep),
        )

    def _fto_series(self, transitions: pd.DataFrame, cuts=()) -> list[np.ndarray]:
        """The floor transfer offsets in order, a series for each kept piece."""
        if transitions.empty:
            return [np.empty(0, dtype=float)]
        switches = transitions[transitions["is_switch"].astype(bool).to_numpy()]
        return [piece["fto_s"].to_numpy(dtype=float) for piece in by_piece(switches, cuts, column="next_start")]

    def _patterns(self, fto: list[np.ndarray]) -> int:
        return sum(max(len(series) - self.config.turns.permutation_entropy_order + 1, 0) for series in fto)

    def _window_edges(self, prep) -> list[tuple[float, float]]:
        cfg = self.config.turns
        if not cfg.window_s:
            return []
        hop = window_hop(cfg)
        # entropy cannot be averaged, so windows are recomputed from the turns they contain
        # rather than rolled up out of the recording-level rows; each kept piece is laid out on its own
        pieces = [(prep.t_origin_s, prep.duration_s)] if not prep.cuts else [(low, high - low) for low, high in prep.kept()]
        edges = []
        for origin, length in pieces:
            span = length - cfg.window_s
            if span < 0:
                continue
            count = int(math.floor(span / hop)) + 1
            edges += [(origin + index * hop, origin + index * hop + cfg.window_s) for index in range(count)]
        return edges

    def _state_values(self, turns: pd.DataFrame, subject_ids: list[str], cuts=()) -> dict[str, float]:
        matrix = transition_matrix(turns, subject_ids, cuts)
        pairs = floor_pairs(turns, cuts)
        n_states = max(len(subject_ids), 1)

        joint = transition_entropy(matrix)
        conditional = conditional_entropy([a for a, _ in pairs], [b for _, b in pairs])
        even = speaker_entropy(_talk_time(turns))
        return {
            "transition_entropy_bits": joint,
            "transition_entropy_norm": _normalise(joint, 2.0 * math.log2(n_states)),
            "conditional_entropy_bits": conditional,
            "conditional_entropy_norm": _normalise(conditional, math.log2(n_states)),
            "speaker_entropy_bits": even,
            "speaker_entropy_norm": _normalise(even, math.log2(n_states)),
        }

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
        cuts = cuts_of(self.config, recording.recording_id)
        transitions = transitions_from(turns, self.config.turns, cuts)
        return self._sample_warnings(recording, turns, transitions, (segment.start_s, segment.end_s), f"segment {segment.name}", cuts)

    def _rows(self, recording: Recording, turns, transitions, prep) -> pd.DataFrame:
        return concat_long_tables([self._summary(recording, turns, transitions, (prep.t_origin_s, prep.t_origin_s + prep.duration_s), prep.cuts), self._window_rows(recording, turns, prep)])

    def _summary(self, recording: Recording, turns, transitions, window: tuple[float, float], cuts=()) -> pd.DataFrame:
        cfg = self.config.turns
        common = dict(recording_id=recording.recording_id, source=self.name, entities=recording.entities())
        subject_ids = turn_takers(self.config, recording)
        n_states = max(len(subject_ids), 1)
        frames = []

        fto = self._fto_series(transitions, cuts)
        overall = self._state_values(turns, subject_ids, cuts)
        overall["permutation_entropy_fto_bits"] = pooled_permutation_entropy(
            fto, order=cfg.permutation_entropy_order, normalise=False
        )
        overall["permutation_entropy_fto_norm"] = pooled_permutation_entropy(
            fto, order=cfg.permutation_entropy_order, normalise=True
        )
        overall["permutation_entropy_n"] = float(self._patterns(fto))
        frames.append(
            build_long_rows(
                values=pd.DataFrame(
                    {
                        "t_start": [window[0]],
                        "t_end": [window[1]],
                        **{feature: [value] for feature, value in overall.items()},
                    }
                ),
                scale=Scale.RECORDING,
                **common,
            )
        )

        # the per-speaker row is the entropy of that speaker's own row of the matrix, which is
        # what makes the two directions comparable
        matrix = transition_matrix(turns, subject_ids, cuts)
        for subject_id in subject_ids:
            given = _shannon(matrix.loc[subject_id])
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(
                        {
                            "t_start": [window[0]],
                            "t_end": [window[1]],
                            "conditional_entropy_bits": [given],
                            "conditional_entropy_norm": [_normalise(given, math.log2(n_states))],
                        }
                    ),
                    scale=Scale.RECORDING,
                    subject_id=str(subject_id),
                    **common,
                )
            )
        return concat_long_tables(frames)

    def _window_rows(self, recording: Recording, turns, prep) -> pd.DataFrame:
        common = dict(recording_id=recording.recording_id, source=self.name, entities=recording.entities())
        subject_ids = turn_takers(self.config, recording)
        frames = []
        for low, high in self._window_edges(prep):
            inside = _turns_in(turns, low, high)
            values = self._state_values(inside, subject_ids)
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(
                        {
                            "t_start": [low],
                            "t_end": [high],
                            **{
                                feature: [value]
                                for feature, value in values.items()
                                if not feature.startswith("conditional_")
                            },
                            "turn_pairs_n": [float(max(len(inside) - 1, 0))],
                        }
                    ),
                    scale=Scale.WINDOW,
                    **common,
                )
            )
        return concat_long_tables(frames)

    def _sample_warnings(self, recording: Recording, turns, transitions, window: tuple[float, float], scope: str, cuts=()) -> list[QCWarning]:
        cfg = self.config.turns
        n_states = max(len(turn_takers(self.config, recording)), 1) ** 2
        n_transitions = len(floor_pairs(turns, cuts))
        patterns = self._patterns(self._fto_series(transitions, cuts))
        needed_patterns = _MIN_PER_STATE * math.factorial(cfg.permutation_entropy_order)
        warnings = []

        if n_transitions < _MIN_PER_STATE * n_states:
            warnings.append(
                QCWarning(
                    check="entropy_few_transitions",
                    recording_id=recording.recording_id,
                    subject_id=None,
                    severity="warn",
                    message=(
                        f"{n_transitions} turn pairs across {n_states} states in {scope}, below the "
                        f"{_MIN_PER_STATE} per state these estimates want. The transition and "
                        "conditional entropies are bias corrected but still unstable here."
                    ),
                    t_start=window[0],
                    t_end=window[1],
                )
            )

        if patterns < needed_patterns:
            warnings.append(
                QCWarning(
                    check="entropy_short_fto_series",
                    recording_id=recording.recording_id,
                    subject_id=None,
                    severity="warn",
                    message=(
                        f"{patterns} ordinal patterns from the floor transfer offsets in {scope}, below "
                        f"the {needed_patterns} that order {cfg.permutation_entropy_order} "
                        "wants. Read permutation_entropy_fto with that in mind."
                    ),
                    t_start=window[0],
                    t_end=window[1],
                )
            )
        return warnings

    def _warnings(self, recording: Recording, turns, transitions, prep) -> list[QCWarning]:
        cfg = self.config.turns
        window = (prep.t_origin_s, prep.t_origin_s + prep.duration_s)
        n_states = max(len(turn_takers(self.config, recording)), 1) ** 2
        warnings = self._sample_warnings(recording, turns, transitions, window, "the task window", prep.cuts)

        edges = self._window_edges(prep)
        if cfg.window_s and len(edges) < _MIN_WINDOWS:
            warnings.append(
                QCWarning(
                    check="entropy_too_few_windows",
                    recording_id=recording.recording_id,
                    subject_id=None,
                    severity="warn",
                    message=(
                        f"A {cfg.window_s} s window at {window_hop(cfg)} s hop yields "
                        f"{len(edges)} windows over {prep.kept_s():.0f} s{' kept' if prep.cuts else ''}. Nothing about "
                        "change over time can be read off that few."
                    ),
                    t_start=window[0],
                    t_end=window[1],
                )
            )

        needed = _MIN_PER_STATE * n_states
        pairs = [max(len(_turns_in(turns, low, high)) - 1, 0) for low, high in edges]
        thin = sum(count < needed for count in pairs)
        if thin:
            pace = turn_pace(turns, prep.cuts)
            wanted = (
                f" A new turn starts every {pace:.1f} s on average here, so a window of about "
                f"{needed * pace:.0f} s would hold {needed}." if np.isfinite(pace) else ""
            )
            warnings.append(
                QCWarning(
                    check="entropy_thin_windows",
                    recording_id=recording.recording_id,
                    subject_id=None,
                    severity="warn",
                    message=(
                        f"{thin} of {len(pairs)} windows hold fewer than the {needed} turn pairs "
                        f"{n_states} states want (median {np.median(pairs):.0f}); their entropies "
                        f"are unstable, and turn_pairs_n gives each window's count.{wanted}"
                    ),
                    t_start=window[0],
                    t_end=window[1],
                )
            )
        return warnings

    def _specs(self) -> list[FeatureSpec]:
        cfg = self.config.turns
        params = {
            "permutation_entropy_order": cfg.permutation_entropy_order,
            "window_s": cfg.window_s,
            "window_hop_s": window_hop(cfg) if cfg.window_s else None,
            "estimator": "miller-madow",
        }
        specs = [
            FeatureSpec(
                name=feature,
                description=description,
                unit=unit,
                scale=Scale.RECORDING,
                group=self.group,
                extractor=self.name,
                extractor_version=self.version,
                params=params,
                aggregation=aggregation,
                missing=_MISSING[feature],
                validation="synthetic",
                notes=(
                    "Always emitted at recording scale, and at window scale too once window_s "
                    "is set. Entropy is not averageable, so window rows are recomputed from "
                    "the turns they contain rather than rolled up."
                ),
            )
            for feature, (description, unit, aggregation) in _RECORDING_SPECS.items()
        ]
        if cfg.window_s:
            specs += [
                FeatureSpec(
                    name=feature, description=description, unit=unit, scale=Scale.WINDOW, group=self.group,
                    extractor=self.name, extractor_version=self.version, params=params, aggregation=aggregation,
                    missing=_MISSING[feature], validation="synthetic",
                )
                for feature, (description, unit, aggregation) in _WINDOW_SPECS.items()
            ]
        return specs
