from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.extractors import register_extractor
from macaw.extractors.audio.content.diarization import LINES_GATE, SHARED_MODE, SpeakerReviewGate, inside, voice_inputs, voice_sources
from macaw.extractors.audio.prosody.backends import (
    ProsodyBackend,
    frame_times,
    load_audio,
    resolve_backend,
)
from macaw.extractors.base import Backend, Extractor, ExtractorResult, QCWarning
from macaw.extractors.prep import MediaPrepExtractor, load_prep
from macaw.project.cuts import FRAMES_NOT_COUNTED, in_cuts
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording, Subject
from macaw.store.longtable import build_long_rows, concat_long_tables, read_long_table
from macaw.store.schema import Scale

# Pitch is perceived logarithmically, so a fixed Hz step means different things to a low and
# a high voice: 12*log2(f0/ref) makes one semitone the same interval for everyone. The
# reference only sets the zero point; differences and spreads come out identical whatever it
# is. 100 Hz keeps the zero shared, so absolute pitch level stays comparable across people.
SEMITONE_REF_HZ = 100.0

N_FORMANTS = 4

# a person's transcribed words less than this apart are taken as one stretch of their speech
WORD_GAP_S = 0.5
ASR_STEP = "text.asr"


def to_semitones(f0_hz: np.ndarray, reference_hz: float) -> np.ndarray:
    f0_hz = np.asarray(f0_hz, dtype=float)
    if not np.isfinite(reference_hz) or reference_hz <= 0:
        return np.full(f0_hz.shape, np.nan)
    return np.where(f0_hz > 0, 12.0 * np.log2(np.maximum(f0_hz, 1e-9) / reference_hz), np.nan)


_FRAME_SPECS = {
    "f0_hz": ("Fundamental frequency; NaN where the frame is unvoiced.", "Hz"),
    "f0_semitone": (
        f"Fundamental frequency in semitones above {SEMITONE_REF_HZ:g} Hz, a fixed reference "
        "shared by everyone.",
        "semitone",
    ),
    "f0_semitone_rel": (
        "Fundamental frequency in semitones relative to this speaker's own median in this "
        "recording; zero means their usual pitch.",
        "semitone",
    ),
    "intensity_db": ("Frame energy in dB. Only differences within one track are meaningful.", "dB"),
    "voiced": ("1 where pitch was found, 0 where not.", None),
    "hnr_db": ("Harmonics-to-noise ratio; lower means a breathier or noisier voice.", "dB"),
}

_SUMMARY_SPECS = {
    "f0_median_hz": (
        "Median voiced pitch, the reference f0_semitone_rel is measured against.",
        "Hz",
    ),
    "voiced_fraction": (
        "Share of the frames in the analysed part, or the segment, that carried pitch; on a microphone of their own, of the "
        f"frames within their transcribed words. {FRAMES_NOT_COUNTED}",
        None,
    ),
}

UNHEARD = "a person with neither a device that hears them alone nor a voice named as theirs on a shared microphone (text.diarization)"
OWN_WORDS = (
    f"On a microphone of their own only the frames within their transcribed words count (words less than {WORD_GAP_S:g} s "
    "apart joined; a whole line where the recogniser gave no word times), so a voice leaking in from someone else is not "
    "taken for theirs."
)
_ELSEWHERE = (
    "on a shared microphone in frames where their voice is not the only one, and on a microphone of their own in frames "
    "outside their transcribed words"
)
_FRAMES = f"Empty for {UNHEARD}, {_ELSEWHERE}. {OWN_WORDS}"
_QUIET = "With Praat, a frame counts as silent when it stays below {share} of the track's loud level (the 99.5th percentile of its 10 ms peaks, digital silence such as a stretch cut out left out)."
_PITCHLESS = (
    "Empty in frames where no pitch was found: silence, unvoiced sound, or a voice outside prosody.f0_min_hz to f0_max_hz "
    f"(or the person's prosody.f0_range_by_role). {_QUIET.format(share='3%')} Also empty for {UNHEARD}, {_ELSEWHERE}. "
    f"{OWN_WORDS}"
)
_MISSING = {
    **dict.fromkeys(("f0_hz", "f0_semitone", "f0_semitone_rel"), _PITCHLESS),
    "voiced": (
        f"{_FRAMES} 0 means no pitch was found in the frame: silence, unvoiced sound, or a voice outside the person's pitch "
        f"range (prosody.f0_min_hz to f0_max_hz, or prosody.f0_range_by_role). {_QUIET.format(share='3%')}"
    ),
    "intensity_db": (
        f"{_FRAMES} Also empty in frames of complete digital silence, such as the padding before a device started or after "
        "it stopped."
    ),
    "hnr_db": f"{_FRAMES} Also empty in silent frames, where the backend cannot measure it. {_QUIET.format(share='a tenth')}",
    "formant": f"{_FRAMES} Also empty in frames where Praat found no formant of this number.",
    "f0_median_hz": (
        f"Empty for {UNHEARD}, and where no frame of theirs in the span carried pitch. On a shared microphone only frames "
        f"where their voice is the only one count. {OWN_WORDS}"
    ),
    "voiced_fraction": (
        f"Empty for {UNHEARD}. 0 means no frame of theirs in the span carried pitch; on a shared microphone only frames where "
        "their voice is the only one can, while every frame of the span counts below, so 0 there also means they never "
        "spoke alone in it. On a microphone of their own only the frames within their transcribed words count, above and "
        "below; it is empty where none of their words was transcribed."
    ),
}


@register_extractor
class FrameProsodyExtractor(Extractor):
    name = "prosody.frame"
    version = "0.4.1"
    scale = Scale.FRAME
    group = "prosody"
    config_sections = ("prosody", "segment", "text.diarization")
    requires = (MediaPrepExtractor.name,)

    @classmethod
    def dependencies(cls, config) -> tuple[str, ...]:
        # on a shared microphone nothing is anyone's until a person has named the voices
        return cls.requires + (ASR_STEP,) + ((SpeakerReviewGate.name, LINES_GATE) if config.text.diarization == SHARED_MODE else ())

    def __init__(self, config):
        super().__init__(config)
        self._backend: ProsodyBackend | None = None

    def backend(self) -> ProsodyBackend:
        if self._backend is None:
            self._backend = resolve_backend(self._chain())
        return self._backend

    def _chain(self) -> list[str]:
        cfg = self.config.prosody
        # the named backend is only a preference; the chain says what to fall back to
        return [cfg.backend] + [name for name in cfg.fallback_chain if name != cfg.backend]

    def check_available(self) -> None:
        self.backend()

    def backend_info(self) -> tuple[str | None, str | None]:
        backend = self.backend()
        return (backend.name, str(backend.version))

    def backends(self) -> list[Backend]:
        # the first of the chain installed here, as the run would take
        return [self.backend()]

    def inputs_for(self, recording: Recording) -> list[Path]:
        return prosody_inputs(self.config, recording, load_prep(self.config, recording.recording_id))

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        cfg = self.config.prosody
        prep = load_prep(self.config, recording.recording_id)
        backend = self.backend()

        frames = []
        warnings: list[QCWarning] = []
        entities = recording.entities()
        common = dict(recording_id=recording.recording_id, source=self.name, entities=entities)

        sources = prosody_sources(self.config, recording, prep)
        measured: dict[tuple, pd.DataFrame] = {}
        for subject in recording.subjects:
            if subject.subject_id not in sources:
                continue
            path, spans = sources[subject.subject_id]
            f0_min, f0_max = f0_range(cfg, subject)
            # a shared track is measured once per pitch range and then cut to each person's solo spans
            key = (path, f0_min, f0_max)
            if key not in measured:
                audio, sr = load_audio(path)
                measured[key] = self._contours(backend, audio, sr, cfg.frame_step_s, f0_min, f0_max)
            contours = measured[key].copy()
            own = subject.subject_id in prep.tracks
            measures = [column for column in contours.columns if column != "t_start"]
            # a frame in a stretch cut out was not analysed, so it is neither voiced nor unvoiced
            kept = ~in_cuts(contours["t_start"].to_numpy(dtype=float) + prep.t_origin_s, prep.cuts)
            counted = int(kept.sum())
            if spans is not None:
                alone = inside(contours["t_start"].to_numpy(dtype=float) + prep.t_origin_s, spans)
                contours.loc[~alone, measures] = np.nan
                # on one's own microphone only one's words count, while a shared one counts every frame
                counted = int((alone & kept).sum()) if own else counted
            contours.loc[~kept, measures] = np.nan

            voiced = contours["f0_hz"].to_numpy(dtype=float)
            median = float(np.nanmedian(voiced)) if np.any(np.isfinite(voiced)) else np.nan
            contours["f0_semitone"] = to_semitones(voiced, SEMITONE_REF_HZ)
            contours["f0_semitone_rel"] = to_semitones(voiced, median)

            # the grid is relative to the prepared track, whose sample 0 is t_origin_s
            contours["t_start"] = contours["t_start"] + prep.t_origin_s
            contours["t_end"] = contours["t_start"] + cfg.frame_step_s

            frames.append(
                _drop_missing(
                    build_long_rows(
                        values=contours,
                        scale=Scale.FRAME,
                        subject_id=subject.subject_id,
                        **common,
                    )
                )
            )

            window = (prep.t_origin_s, prep.t_origin_s + prep.duration_s)
            frames.append(self._summary(recording, subject.subject_id, voiced, counted, window))
            warnings += self._voiced_warning(recording, subject, voiced, counted, not own, window)

        return ExtractorResult(
            rows=concat_long_tables(frames),
            specs=self._specs(backend),
            warnings=warnings,
        )

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        between = self._between(recording, start_s, end_s)
        if between is None:
            return None
        return concat_long_tables([
            self._summary(recording, subject_id, voiced, n_frames, (start_s, end_s)) for subject_id, (voiced, n_frames, _) in between.items()
        ])

    def segment_warnings(self, recording: Recording, segment) -> list[QCWarning]:
        between = self._between(recording, segment.start_s, segment.end_s) or {}
        subjects = {subject.subject_id: subject for subject in recording.subjects}
        warnings = []
        for subject_id, (voiced, n_frames, shared) in between.items():
            warnings += self._voiced_warning(recording, subjects[subject_id], voiced, n_frames, shared, (segment.start_s, segment.end_s), f" in segment {segment.name}")
        return warnings

    def _between(self, recording: Recording, start_s: float, end_s: float) -> dict | None:
        """subject -> (the voiced frames' pitch from start_s to end_s, the frames there, whether the track is shared); None before a run."""
        path = layout_for(self.config, create=False).long_table_path(recording.recording_id) / f"{self.name}.parquet"
        if not path.is_file():
            return None
        prep = load_prep(self.config, recording.recording_id)
        pitch = read_long_table(path, features=["f0_hz"], scale=Scale.FRAME)
        found = {}
        for subject_id, (track, spans) in prosody_sources(self.config, recording, prep).items():
            with wave.open(str(track), "rb") as audio:
                grid = prep.t_origin_s + frame_times(audio.getnframes(), audio.getframerate(), self.config.prosody.frame_step_s)
            # the grid's last frame sits at the very end of the track, so a segment that reaches the end takes it too
            high = end_s if end_s < grid[-1] else np.inf
            mine = pitch[pitch["subject_id"] == subject_id]
            times = mine["t_start"].to_numpy(dtype=float)
            voiced = mine["value"].to_numpy(dtype=float)[(times >= start_s) & (times < high)]
            own = subject_id in prep.tracks
            counted = (grid >= start_s) & (grid < high) & (inside(grid, spans) if own and spans is not None else True) & ~in_cuts(grid, prep.cuts)
            found[subject_id] = (voiced, int(counted.sum()), not own)
        return found

    def _voiced_warning(
        self, recording: Recording, subject: Subject, voiced: np.ndarray, counted: int, shared: bool, window, where: str = ""
    ) -> list[QCWarning]:
        cfg = self.config.prosody
        if not shared and counted == 0:
            return [
                QCWarning(
                    check="voiced_fraction", recording_id=recording.recording_id, subject_id=subject.subject_id, severity="warn",
                    message=f"None of their words was transcribed{where}, so no frame of their microphone was measured as theirs.",
                    t_start=window[0], t_end=window[1],
                )
            ]
        fraction = float(np.isfinite(voiced).sum()) / counted if counted else 0.0
        if fraction >= cfg.min_voiced_fraction:
            return []
        f0_min, f0_max = f0_range(cfg, subject)
        likely = (
            "They may say little on their own, their voice may be named wrong (macaw accept-voices), or the pitch range may be wrong."
            if shared else "Their transcribed words may be someone else's, or the pitch range may be wrong."
        )
        return [
            QCWarning(
                check="voiced_fraction", recording_id=recording.recording_id, subject_id=subject.subject_id, severity="warn",
                message=(
                    f"Only {fraction:.1%} of {'frames' if shared else 'the frames within their words'} are voiced{where}, "
                    f"below the expected {cfg.min_voiced_fraction:.1%}. {likely}"
                ),
                t_start=window[0], t_end=window[1], details={"f0_min_hz": f0_min, "f0_max_hz": f0_max},
            )
        ]

    def _summary(self, recording: Recording, subject_id: str, voiced: np.ndarray, n_frames: int, window: tuple[float, float]) -> pd.DataFrame:
        """voiced holds the pitch of every frame, NaN where there was none, or of the voiced frames alone out of n_frames."""
        found = np.isfinite(voiced)
        return _drop_missing(
            build_long_rows(
                values=pd.DataFrame(
                    {
                        "t_start": [window[0]],
                        "t_end": [window[1]],
                        "f0_median_hz": [float(np.median(voiced[found])) if found.any() else np.nan],
                        "voiced_fraction": [float(found.sum()) / n_frames if n_frames else np.nan],
                    }
                ),
                scale=Scale.RECORDING, subject_id=subject_id, recording_id=recording.recording_id, source=self.name,
                entities=recording.entities(),
            )
        )

    def _contours(
        self,
        backend: ProsodyBackend,
        audio: np.ndarray,
        sr: float,
        step_s: float,
        f0_min: float,
        f0_max: float,
    ) -> pd.DataFrame:
        times = frame_times(audio.size, sr, step_s)
        f0 = backend.f0(audio, sr, f0_min, f0_max, step_s)

        contours = pd.DataFrame(
            {
                "t_start": times,
                "f0_hz": f0,
                "intensity_db": backend.intensity(audio, sr, step_s),
                "voiced": np.isfinite(f0).astype(float),
            }
        )
        if backend.supports("hnr"):
            contours["hnr_db"] = backend.hnr(audio, sr, step_s)
        if backend.supports("formants"):
            formants = backend.formants(audio, sr, step_s, N_FORMANTS)
            for index in range(N_FORMANTS):
                contours[f"f{index + 1}_hz"] = formants[:, index]
        return contours

    def _specs(self, backend: ProsodyBackend) -> list[FeatureSpec]:
        name, version = backend.name, str(backend.version)
        params = {"frame_step_s": self.config.prosody.frame_step_s}
        software = {}
        if name == "parselmouth":
            import parselmouth

            # the Methods cite Praat by the version it ran and that version's year
            software = {"Praat": {"version": parselmouth.PRAAT_VERSION, "date": parselmouth.PRAAT_VERSION_DATE}}
        specs = [
            FeatureSpec(
                name=feature,
                description=description,
                unit=unit,
                scale=Scale.FRAME,
                group=self.group,
                extractor=self.name,
                extractor_version=self.version,
                backend=name,
                backend_version=version,
                params=params,
                software=software,
                interpolation="none",
                aggregation="mean",
                missing=_MISSING[feature],
                comparable_across_subjects=feature != "intensity_db",
                comparable_across_backends=feature not in {"hnr_db"},
                validation="none",
            )
            for feature, (description, unit) in _FRAME_SPECS.items()
            if feature != "hnr_db" or backend.supports("hnr")
        ]
        if backend.supports("formants"):
            specs += [
                FeatureSpec(
                    name=f"f{index + 1}_hz",
                    description=f"Formant F{index + 1} centre frequency.",
                    unit="Hz",
                    scale=Scale.FRAME,
                    group=self.group,
                    extractor=self.name,
                    extractor_version=self.version,
                    backend=name,
                    backend_version=version,
                    software=software,
                    interpolation="none",
                    aggregation="mean",
                    missing=_MISSING["formant"],
                    comparable_across_backends=False,
                    validation="none",
                )
                for index in range(N_FORMANTS)
            ]
        specs += [
            FeatureSpec(
                name=feature,
                description=description,
                unit=unit,
                scale=Scale.RECORDING,
                group=self.group,
                extractor=self.name,
                extractor_version=self.version,
                backend=name,
                backend_version=version,
                software=software,
                aggregation="mean",
                missing=_MISSING[feature],
                validation="none",
            )
            for feature, (description, unit) in _SUMMARY_SPECS.items()
        ]
        return specs


def f0_range(cfg, subject: Subject) -> tuple[float, float]:
    # a child and an adult do not share a plausible pitch range, and searching the wrong
    # one is what produces octave errors
    for key in (subject.role, subject.subject_id):
        if key is not None and key in cfg.f0_range_by_role:
            low, high = cfg.f0_range_by_role[key]
            return float(low), float(high)
    return float(cfg.f0_min_hz), float(cfg.f0_max_hz)


def merge_spans(starts: np.ndarray, ends: np.ndarray, gap_s: float) -> pd.DataFrame:
    order = np.argsort(starts, kind="stable")
    merged: list[list[float]] = []
    for start, end in zip(np.asarray(starts, dtype=float)[order], np.asarray(ends, dtype=float)[order]):
        if merged and start <= merged[-1][1] + gap_s:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return pd.DataFrame(merged, columns=["t_start", "t_end"], dtype=float)


def own_word_spans(config, recording_id: str) -> dict[str, pd.DataFrame]:
    """Per person, the stretches of their transcribed words on the recording clock, a line without word times taken whole."""
    from macaw.extractors.audio.content.asr import load_transcript, load_words

    lines = load_transcript(config, recording_id)
    words = load_words(config, recording_id)
    words = words[np.isfinite(words["t_start"].to_numpy(dtype=float)) & np.isfinite(words["t_end"].to_numpy(dtype=float))]
    timed = pd.MultiIndex.from_frame(words[["subject_id", "utterance_index"]].astype({"subject_id": str}))
    keys = pd.MultiIndex.from_frame(lines[["subject_id", "utterance_index"]].astype({"subject_id": str}))
    untimed = lines[~keys.isin(timed)]
    stretches = pd.concat([words[["subject_id", "t_start", "t_end"]], untimed[["subject_id", "t_start", "t_end"]]])
    return {
        str(who): merge_spans(group["t_start"].to_numpy(dtype=float), group["t_end"].to_numpy(dtype=float), WORD_GAP_S)
        for who, group in stretches.groupby(stretches["subject_id"].astype(str))
    }


def prosody_sources(config, recording: Recording, prep) -> dict[str, tuple[Path, pd.DataFrame | None]]:
    """voice_sources, with a person's own track cut to the stretches of their transcribed words."""
    sources = voice_sources(config, recording, prep)
    if not any(who in prep.tracks for who in sources):
        return sources
    words = own_word_spans(config, recording.recording_id)
    nothing = pd.DataFrame({"t_start": pd.Series(dtype=float), "t_end": pd.Series(dtype=float)})
    return {who: (path, words.get(who, nothing) if who in prep.tracks else spans) for who, (path, spans) in sources.items()}


def prosody_inputs(config, recording: Recording, prep) -> list[Path]:
    """What prosody_sources reads, for a cache key."""
    from macaw.extractors.audio.content.asr import TRANSCRIPT_NAME, WORDS_NAME

    heard = layout_for(config, create=False).artifacts_dir(recording.recording_id, ASR_STEP)
    return [*voice_inputs(config, recording, prep), *([heard / TRANSCRIPT_NAME, heard / WORDS_NAME] if prep.tracks else [])]


def _drop_missing(rows: pd.DataFrame) -> pd.DataFrame:
    """An unvoiced frame has no pitch, so it gets no row. Roughly halves the table and keeps
    'missing' from being confused with a measured value."""
    return rows[rows["value"].notna()].reset_index(drop=True)


def f0_contour(audio_path: Path, cfg, *, f0_min: float, f0_max: float) -> pd.DataFrame:
    audio, sr = load_audio(Path(audio_path))
    f0 = resolve_backend(list(cfg.fallback_chain)).f0(audio, sr, f0_min, f0_max, cfg.frame_step_s)
    return pd.DataFrame(
        {
            "t_start": frame_times(audio.size, sr, cfg.frame_step_s),
            "f0_hz": f0,
            "f0_semitone": to_semitones(f0, SEMITONE_REF_HZ),
            "voiced": np.isfinite(f0).astype(float),
        }
    )


def intensity_contour(audio_path: Path, cfg) -> pd.DataFrame:
    """Intensity is not comparable across speakers; the manifest must say so."""
    audio, sr = load_audio(Path(audio_path))
    return pd.DataFrame(
        {
            "t_start": frame_times(audio.size, sr, cfg.frame_step_s),
            "intensity_db": resolve_backend(list(cfg.fallback_chain)).intensity(
                audio, sr, cfg.frame_step_s
            ),
        }
    )


def formant_contours(audio_path: Path, cfg, n_formants: int = N_FORMANTS) -> pd.DataFrame:
    audio, sr = load_audio(Path(audio_path))
    backend = resolve_backend(list(cfg.fallback_chain))
    values = backend.formants(audio, sr, cfg.frame_step_s, n_formants)
    out = pd.DataFrame({"t_start": frame_times(audio.size, sr, cfg.frame_step_s)})
    for index in range(n_formants):
        out[f"f{index + 1}_hz"] = values[:, index]
    return out
