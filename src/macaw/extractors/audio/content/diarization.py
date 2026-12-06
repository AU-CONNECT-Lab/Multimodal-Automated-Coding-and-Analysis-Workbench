"""Who said each utterance. With one microphone per person the answer is the track it came
off, but only after the partner's bleed has been taken back out."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import re
import shutil
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import BackendNotAvailableError, InputNotFoundError
from macaw.extractors import register_backend, register_extractor
from macaw.extractors.audio.prosody.backends import load_audio
from macaw.extractors.base import PERSON, SOFTWARE, Backend, Extractor, ExtractorResult, Gate, Pending, QCWarning, distribution_version
from macaw.extractors.hub import check_hub_model
from macaw.extractors.prep import MediaPrepExtractor, load_prep
from macaw.project.cuts import kept_seconds, outside_cuts
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.marks import cut_spans
from macaw.project.recording import Recording
from macaw.project.segments import clip_intervals
from macaw.store import _io
from macaw.store.longtable import build_long_rows
from macaw.store.schema import Scale

BACKEND_GROUP = "diarization"
# the models that tell the voices on a shared microphone apart
DIARIZER_GROUP = "diarizer"
# the one mode that reads voices off a shared microphone; the others attribute by track
SHARED_MODE = "shared"

# the turns outside the stretches cut out, which every step reads
DIARIZATION_NAME = "diarization.parquet"
# the turns as the diarizer heard them, cut stretches and all, which the voices are named on; written only with a cut
HEARD_NAME = "diarization_heard.parquet"
VOICES_NAME = "voices.json"
FURTHER_NAME = "further_voice.json"
# voices the diarizer heard beyond those kept
DROPPED_NAME = "dropped_voices.json"
NO_ONE = "none"
# the one further speaker every voice named none becomes once text.extra_voices lets the room hold others
OTHER = "other"
# who named the voices when the suggestion was kept without a person
AUTOMATIC = "automatic"
# the gate after the voices are named, where a person who found them mixed says who speaks each line
LINES_GATE = "text.lines"
# the voice a stretch given to another person speaks in, before that person's name
CHANGED = "line:"

DIARIZATION_SCHEMA: dict[str, str] = {
    "track": "string",
    "label": "string",
    "t_start": "float64",
    "t_end": "float64",
    "exclusive": "bool",
}

# a voice with less speech than this is more likely a cough, a door or a cut-off word than a person
_MIN_VOICE_S = 5.0
# time this near an edge of either diarization's turns is not compared when a decision is carried over, as diarization
# scoring leaves a collar around each edge
EDGE_S = 0.25
# a further voice with less speech than this is more often a piece of someone already heard than another person
_FURTHER_MIN_S = 5.0
_CLIPS_PER_VOICE = 3
_CLIP_S = 5.0
# a voice slot speaks in a frame where its probability is above this
_ACTIVE = 0.5

_SILENCE_FLOOR_DB = -120.0
# a mic's own loud level: its owner's speech, whatever the gain it was recorded at
_GAIN_FRAME_S = 0.02
_GAIN_PERCENTILE = 99.0
# a mic further below the loudest than this is missing its owner, not turned down
_MAX_GAIN_GAP_DB = 30.0
# frames where a mic is this much louder than every other are its owner talking, and this much of them is enough to read
_OWNER_AHEAD_DB = 6.0
_MIN_OWNED_S = 0.5


class DiarizationBackend(Backend):
    version = "0.1.0"

    def attribute(
        self, segments: pd.DataFrame, tracks: dict[str, Path], *, margin_db: float
    ) -> pd.DataFrame:
        """Add is_crosstalk to per-track ASR segments that already carry a subject_id."""
        raise NotImplementedError


class DiarizerBackend(Backend):
    """Tells the voices on one shared microphone apart."""

    version = "0.1.0"
    default_model = ""
    # where stretches are cut out, one that keeps the voices that speak longest is given counted and ranks by the speech
    # within it; any other is asked for one voice more, and the longest outside the cuts are kept for it
    keeps_longest = False

    def __init__(self, model: str | None = None, *, device: str = "auto"):
        self.model = model or self.default_model
        self.device = device

    def diarize(
        self, audio_path: Path, *, n_speakers: int | None = None, extra_speakers: int = 0, counted: list | None = None,
    ) -> pd.DataFrame:
        """Speaker turns in one mixed recording: t_start, t_end, label, and exclusive, true on the
        copy where overlapping speech is given to one speaker only. Up to extra_speakers voices
        beyond n_speakers may be found. counted, spans in seconds from the start of the audio, is given
        only to a backend whose keeps_longest is true."""
        raise NotImplementedError

    def _load(self):
        """Load the weights, fetching them if needed."""
        raise NotImplementedError


@register_backend(DIARIZER_GROUP)
class NemotronBackend(DiarizerBackend):
    """NVIDIA's Nemotron 3 Diarization through transformers; it counts the voices itself, up to eight."""

    name = "nemotron"
    default_model = "nvidia/Nemotron-3-Diarization"
    keeps_longest = True

    def __init__(self, model: str | None = None, *, device: str = "auto"):
        super().__init__(model, device=device)
        self._parts = None
        self._last: tuple[tuple[str, int], np.ndarray, float] | None = None

    @property
    def version(self) -> str:
        return distribution_version("transformers")

    def check_available(self) -> None:
        try:
            import librosa  # noqa: F401
            import torch  # noqa: F401
            import transformers
        except ImportError:
            raise BackendNotAvailableError(
                "text.diarizer nemotron needs PyTorch, transformers and librosa: install PyTorch for your GPU first, then "
                '`pip install "pymacaw[asr]"`.'
            ) from None
        if not hasattr(transformers, "Nemotron3DiarizationForAudioFrameClassification"):
            raise BackendNotAvailableError(f"transformers {transformers.__version__} has no Nemotron-3-Diarization: {_UPGRADE}")
        check_hub_model(self.model, "text.diarization_model")

    def _load(self):
        if self._parts is None:
            from transformers import AutoModelForAudioFrameClassification, AutoProcessor

            from macaw.extractors.audio.content.asr import resolve_device

            processor = AutoProcessor.from_pretrained(self.model)
            model = AutoModelForAudioFrameClassification.from_pretrained(self.model).to(resolve_device(self.device)).eval()
            self._parts = (processor, model)
        return self._parts

    def activity(self, audio_path: Path) -> tuple[np.ndarray, float]:
        """Each voice slot's probability of speaking, frame by frame, and the frame step in seconds."""
        import torch

        path = Path(audio_path)
        key = (str(path.resolve()), path.stat().st_mtime_ns)
        # the further-voice trial asks again for the same track, which needs no second pass
        if self._last is None or self._last[0] != key:
            processor, model = self._load()
            rate = processor.feature_extractor.sampling_rate
            samples, _ = load_audio(path, sample_rate=rate)
            inputs = processor(np.asarray(samples, dtype=np.float32), sampling_rate=rate).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                probs = model(**inputs).logits.sigmoid()[0].float().cpu().numpy()
            self._last = (key, probs, processor.feature_extractor.hop_length / rate)
        return self._last[1], self._last[2]

    def diarize(
        self, audio_path: Path, *, n_speakers: int | None = None, extra_speakers: int = 0, counted: list | None = None,
    ) -> pd.DataFrame:
        probs, step_s = self.activity(audio_path)
        keep = None if n_speakers is None else n_speakers + extra_speakers
        return turns_from_activity(probs, step_s, keep, counted=None if counted is None else frames_within(len(probs), step_s, counted))


# what to do about a transformers without Nemotron; whisperx holds huggingface-hub below 1.0 and with it transformers below 5
_UPGRADE = "pip install -U transformers, in an environment without whisperx."
# the diarizer Nemotron gives way to where this machine cannot have it
OPEN_DIARIZER = "pyannote"


def nemotron_missing() -> str:
    """Why Nemotron cannot be had here, or nothing; without transformers at all, its own check says what to install."""
    found = importlib.util.find_spec("transformers")
    if found is None or not found.origin:
        return ""
    if not (Path(found.origin).parent / "models" / "nemotron3_diarization").is_dir():
        return f"The transformers installed here has no Nemotron-3-Diarization: {_UPGRADE}"
    return ""


def diarizer_used(config) -> tuple[str, str]:
    """The diarizer that runs, and why it is not text.diarizer: Nemotron gives way to pyannote where it cannot be had."""
    name = config.text.diarizer
    if name == NemotronBackend.name and (missing := nemotron_missing()):
        return OPEN_DIARIZER, missing
    return name, ""


def diarizer_note(config) -> str:
    """What a person is told when Nemotron gave way, or nothing."""
    name, why = diarizer_used(config)
    if not why:
        return ""
    return (
        f"Nemotron cannot be used here, so the voices are told apart with {name} instead. {why} Once it can, the next run "
        f"tells them apart again with Nemotron; to keep {name}, set text.diarizer: {name}."
    )


def turns_from_activity(probs: np.ndarray, step_s: float, keep: int | None = None, counted: np.ndarray | None = None) -> pd.DataFrame:
    """Turns from per-frame voice probabilities: each slot's speech, and the exclusive copy giving every frame to the
    likeliest voice speaking in it. Only the keep slots that speak longest in the counted frames are kept, a slot that
    speaks in none of them never; attrs["dropped"] tells of the others."""
    active = probs > _ACTIVE
    counted = np.ones(len(active), dtype=bool) if counted is None else counted
    talk = active[counted].sum(axis=0)
    ranked = [int(slot) for slot in np.argsort(-talk, kind="stable") if talk[slot] > 0]
    slots = sorted(ranked[:keep] if keep is not None else ranked)
    dropped = dropped_slots(active & counted[:, None], step_s, slots, [slot for slot in ranked if slot not in slots])
    rows = []
    for slot in slots:
        rows += [(a * step_s, b * step_s, f"SPEAKER_{slot:02d}", False) for a, b in _runs(active[:, slot])]
    if slots:
        chosen = np.where(active[:, slots], probs[:, slots], -1.0)
        owner = np.where(active[:, slots].any(axis=1), np.argmax(chosen, axis=1), -1)
        for index, slot in enumerate(slots):
            rows += [(a * step_s, b * step_s, f"SPEAKER_{slot:02d}", True) for a, b in _runs(owner == index)]
    turns = pd.DataFrame(rows, columns=["t_start", "t_end", "label", "exclusive"]).sort_values(["exclusive", "t_start", "label"], ignore_index=True)
    turns.attrs["dropped"] = dropped
    return turns


def dropped_slots(active: np.ndarray, step_s: float, kept: list[int], dropped: list[int]) -> dict[str, dict[str, float]]:
    """Per voice slot left out, how long it speaks, how much of that while no kept voice does, and when it first and last speaks."""
    anyone_kept = active[:, kept].any(axis=1) if kept else np.zeros(len(active), dtype=bool)
    found = {}
    for slot in dropped:
        frames = np.flatnonzero(active[:, slot])
        found[f"SPEAKER_{slot:02d}"] = {
            "speech_s": float(len(frames) * step_s),
            "alone_s": float((active[:, slot] & ~anyone_kept).sum() * step_s),
            "first_s": float(frames[0] * step_s),
            "last_s": float((frames[-1] + 1) * step_s),
        }
    return found


def frames_within(n_frames: int, step_s: float, spans) -> np.ndarray:
    """Whether the middle of each frame lies in one of the spans, in seconds."""
    middle = (np.arange(n_frames) + 0.5) * step_s
    found = np.zeros(n_frames, dtype=bool)
    for start, end in spans:
        found |= (middle >= start) & (middle < end)
    return found


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


@register_backend(DIARIZER_GROUP)
class PyannoteBackend(DiarizerBackend):
    """pyannote.audio's pipeline; it can be told how many voices to find."""

    name = "pyannote"
    default_model = "pyannote/speaker-diarization-community-1"

    def __init__(self, model: str | None = None, *, device: str = "auto"):
        super().__init__(model, device=device)
        self._pipeline = None

    @property
    def version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("pyannote.audio")
        except PackageNotFoundError:
            return "unknown"

    def check_available(self) -> None:
        refuse_older("pyannote.audio", (4, 0), "which gives the diarization without overlaps and loads with current torchaudio")
        try:
            import pyannote.audio  # noqa: F401
        except ImportError:
            raise BackendNotAvailableError(
                "pyannote.audio is not installed. Install PyTorch for your CUDA version first, then "
                f'`pip install "pymacaw[asr]"`; accept the terms for {self.model} on HuggingFace and log in '
                "with `hf auth login`."
            ) from None
        check_hub_model(self.model, "text.diarization_model")

    def _load(self):
        if self._pipeline is None:
            import torch
            from pyannote.audio import Pipeline

            from macaw.extractors.audio.content.asr import resolve_device

            pipeline = Pipeline.from_pretrained(self.model)
            if pipeline is None:
                raise BackendNotAvailableError(
                    f"{self.model} could not be loaded: accept its terms on HuggingFace and log in with `hf auth login`"
                )
            self._pipeline = pipeline.to(torch.device(resolve_device(self.device)))
        return self._pipeline

    def diarize(
        self, audio_path: Path, *, n_speakers: int | None = None, extra_speakers: int = 0, counted: list | None = None,
    ) -> pd.DataFrame:
        import torch

        samples, sr = load_audio(Path(audio_path))
        # handing over the samples skips pyannote's own decoder, which needs ffmpeg libraries on the path
        waveform = torch.from_numpy(np.asarray(samples, dtype=np.float32)).unsqueeze(0)
        output = self._load()({"waveform": waveform, "sample_rate": int(sr)}, **speaker_counts(n_speakers, extra_speakers))
        rows = []
        for exclusive, annotation in (
            (False, output.speaker_diarization), (True, output.exclusive_speaker_diarization)
        ):
            for turn, label in annotation:
                rows.append({"t_start": float(turn.start), "t_end": float(turn.end), "label": str(label), "exclusive": exclusive})
        return pd.DataFrame(rows, columns=["t_start", "t_end", "label", "exclusive"])


def unread_voices(config) -> str | None:
    """With a microphone per person, a voice that only shared sound carries would go unread; say so before a run."""
    if config.text.diarization == SHARED_MODE:
        return None
    devices = config.setup.devices()
    alone = {device.hears[0] for device in devices.values() if len(set(device.hears)) == 1}
    for name, device in sorted(devices.items()):
        heard = sorted(set(device.hears))
        unread = [person for person in heard if person not in alone]
        if len(heard) > 1 and unread:
            return (
                f"{name} carries the voices of {', '.join(heard)}, but no device carries the voice of {' or '.join(unread)} alone, so with "
                f"text.diarization {config.text.diarization} what they say is not read; set text.diarization: {SHARED_MODE} "
                f"to separate the voices on {name}"
            )
    return None


def refuse_older(package: str, minimum: tuple[int, ...], why: str) -> None:
    """Stop at a release too old to work, whose import would fail with a less readable error."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version(package)
    except PackageNotFoundError:
        return
    if tuple(int(part) for part in re.findall(r"\d+", installed)[: len(minimum)]) < minimum:
        raise BackendNotAvailableError(
            f"{package} {installed} is installed; MACAW needs {'.'.join(map(str, minimum))} or later, {why}. "
            f"Install PyTorch for your CUDA version first, then `pip install --upgrade {package}`."
        )


def speaker_counts(n_speakers: int | None, extra_speakers: int) -> dict[str, int | None]:
    """pyannote's speaker-count arguments: exactly n_speakers, or from n_speakers up to the extra voices more."""
    if extra_speakers and n_speakers is not None:
        return {"min_speakers": n_speakers, "max_speakers": n_speakers + extra_speakers}
    return {"num_speakers": n_speakers}


@register_backend(BACKEND_GROUP)
class SharedBackend(DiarizationBackend):
    """One microphone several people share: text.diarizer tells their voices apart."""

    name = SHARED_MODE

    def check_available(self) -> None:
        return None


@register_backend(BACKEND_GROUP)
class PerTrackBackend(DiarizationBackend):
    """One mic per person: assign by track. More accurate than any diarizer."""

    name = "per_track"

    def check_available(self) -> None:
        return None

    def attribute(
        self, segments: pd.DataFrame, tracks: dict[str, Path], *, margin_db: float
    ) -> pd.DataFrame:
        return suppress_crosstalk(segments, tracks, margin_db=margin_db)


@register_backend(BACKEND_GROUP)
class NoDiarizationBackend(DiarizationBackend):
    """Take the track attribution at face value, bleed and all."""

    name = "none"

    def check_available(self) -> None:
        return None

    def attribute(
        self, segments: pd.DataFrame, tracks: dict[str, Path], *, margin_db: float
    ) -> pd.DataFrame:
        out = segments.copy()
        out["is_crosstalk"] = False
        return out


def _level_db(audio: np.ndarray, sr: float, t_start: float, t_end: float) -> float:
    first = max(int(round(t_start * sr)), 0)
    last = min(int(round(t_end * sr)), audio.size)
    if last <= first:
        return _SILENCE_FLOOR_DB
    rms = float(np.sqrt(np.mean(np.square(audio[first:last]))))
    return max(20.0 * np.log10(rms), _SILENCE_FLOOR_DB) if rms > 0 else _SILENCE_FLOOR_DB


def _frame_db(audio: np.ndarray, sr: float) -> np.ndarray:
    hop = max(int(_GAIN_FRAME_S * sr), 1)
    frames = audio[: audio.size // hop * hop].reshape(-1, hop)
    power = np.mean(np.square(frames, dtype=float), axis=1)
    return 10.0 * np.log10(np.maximum(power, 10 ** (_SILENCE_FLOOR_DB / 10)))


def _gains_db(audio: dict[str, tuple[np.ndarray, float]]) -> dict[str, float]:
    """Each mic's loud level where it is clearly ahead of every other, which is its owner talking however little they
    did; over the whole track where it never is, as on a mic turned down further than its owner is nearer."""
    levels = {subject_id: _frame_db(samples, sr) for subject_id, (samples, sr) in audio.items()}
    length = min((level.size for level in levels.values()), default=0)
    gains = {}
    for subject_id, level in levels.items():
        if level.size == 0:
            gains[subject_id] = 0.0
            continue
        others = [other[:length] for name, other in levels.items() if name != subject_id]
        owned = level[:length][level[:length] - np.max(others, axis=0) >= _OWNER_AHEAD_DB] if others and length else level[:0]
        enough = owned.size * _GAIN_FRAME_S >= _MIN_OWNED_S
        gains[subject_id] = float(np.percentile(owned if enough else level, _GAIN_PERCENTILE))
    return gains


def suppress_crosstalk(
    segments: pd.DataFrame, tracks: dict[str, Path], *, margin_db: float
) -> pd.DataFrame:
    """Flag utterances that are the neighbour's voice leaking into this person's microphone.

    Two people in one room means each voice reaches both microphones, and an ASR run per
    track transcribes the leaked copy as well, so the same sentence is attributed to both.
    A leaked copy is always the quieter one, so an utterance is bleed when some other track
    is louder than its own over the same interval by more than the margin. Each track is
    measured against its own loud level first, so a mic recorded at a lower gain does not
    lose its owner's speech to a louder neighbour. Genuine simultaneous speech survives:
    each person is still loudest on their own microphone.

    Times must be on the prepared-track clock, where sample 0 is the same instant on every
    track."""
    out = segments.copy()
    out["louder_on"] = None
    out["louder_by_db"] = np.nan
    out["gain_db"] = np.nan
    out["gain_raised"] = None
    if out.empty:
        out["is_crosstalk"] = pd.Series([], dtype=bool)
        return out
    if len(tracks) < 2:
        out["is_crosstalk"] = False
        return out

    audio = {subject_id: load_audio(Path(path)) for subject_id, path in tracks.items()}
    measured = _gains_db(audio)
    loudest = max(measured.values())
    # a track this far below the loudest has no owner talking into it, not a low gain
    gain = {subject_id: max(value, loudest - _MAX_GAIN_GAP_DB) for subject_id, value in measured.items()}
    flags, louder_on, louder_by = [], [], []
    for row in out.itertuples(index=False):
        own = audio.get(row.subject_id)
        if own is None:
            flags.append(False)
            louder_on.append(None)
            louder_by.append(np.nan)
            continue
        own_db = _level_db(own[0], own[1], row.t_start, row.t_end) - gain[row.subject_id]
        others = {
            subject_id: _level_db(samples, sr, row.t_start, row.t_end) - gain[subject_id]
            for subject_id, (samples, sr) in audio.items()
            if subject_id != row.subject_id
        }
        loudest_other = max(others, key=others.get) if others else None
        louder_on.append(loudest_other)
        louder_by.append(others[loudest_other] - own_db if others else np.nan)
        flags.append(bool(others) and others[loudest_other] - own_db > margin_db)
    out["is_crosstalk"] = flags
    out["louder_on"] = louder_on
    out["louder_by_db"] = louder_by
    out["gain_db"] = [measured.get(subject_id, np.nan) for subject_id in out["subject_id"]]
    out["gain_raised"] = [gain[subject_id] > measured[subject_id] if subject_id in gain else None for subject_id in out["subject_id"]]
    return out


def resolve_diarization(recording: Recording, mode: str) -> DiarizationBackend:
    from macaw.extractors import get_backend

    backend = get_backend(BACKEND_GROUP, mode)()
    backend.check_available()
    return backend


def resolve_diarizer(config) -> DiarizerBackend:
    backend = named_diarizer(config)
    backend.check_available()
    return backend


def named_diarizer(config) -> DiarizerBackend:
    """The model that tells the voices on the shared microphone apart: text.diarizer's, or the one it gave way to."""
    from macaw.extractors import get_backend

    cfg = config.text
    name, why = diarizer_used(config)
    return get_backend(DIARIZER_GROUP, name)(None if why else cfg.diarization_model, device=cfg.device)


def shared_track(prep, recording_id: str) -> str:
    """The one device whose sound carries several people's voices, which the voices are read from."""
    if len(prep.shared_tracks) != 1:
        raise InputNotFoundError(
            f"{recording_id}: text.diarization {SHARED_MODE} separates the voices on the device the setup says hears "
            "several people, and this recording has none with sound"
        )
    return next(iter(prep.shared_tracks))


@register_extractor
class DiarizationExtractor(Extractor):
    """Who speaks when on a shared microphone, as anonymous voices; text.review says who they are."""

    name = "text.diarize"
    version = "0.4.0"
    scale = Scale.RECORDING
    group = "text"
    config_sections = ("text.diarization", "text.diarizer", "text.diarization_model", "text.extra_voices", "text.device", "segment")
    requires = (MediaPrepExtractor.name,)
    resource_profile = "gpu_standard"

    @classmethod
    def resources(cls, config) -> str:
        # with a microphone per person it only writes a row saying so
        return cls.resource_profile if config.text.diarization == SHARED_MODE else Extractor.resource_profile

    def check_available(self) -> None:
        if self.config.text.diarization == SHARED_MODE:
            resolve_diarizer(self.config)

    def prefetch(self) -> None:
        if self.config.text.diarization == SHARED_MODE:
            resolve_diarizer(self.config)._load()

    def backend_info(self) -> tuple[str | None, str | None]:
        if self.config.text.diarization != SHARED_MODE:
            return (None, None)
        backend = resolve_diarizer(self.config)
        return (backend.name, backend.version)

    def backends(self) -> list[Backend]:
        return [named_diarizer(self.config)] if self.config.text.diarization == SHARED_MODE else []

    def inputs_for(self, recording: Recording) -> list[Path]:
        prep = load_prep(self.config, recording.recording_id)
        return [prep.whole_shared_path(name) for name in sorted(prep.shared_tracks)]

    def extra_key(self, recording: Recording) -> str:
        # where Nemotron gave way, the run once it can be had is a different one
        name, why = diarizer_used(self.config) if self.config.text.diarization == SHARED_MODE else ("", "")
        return name if why else ""

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        prep = load_prep(self.config, recording.recording_id)
        values = {"n_shared_tracks_diarized": 0.0}
        if self.config.text.diarization != SHARED_MODE:
            return ExtractorResult(rows=self._rows(recording, (prep.t_origin_s, prep.t_origin_s + prep.duration_s), values), specs=self._specs(values))

        track = shared_track(prep, recording.recording_id)
        # the voices are told apart on all of the sound, so moving a stretch cut out does not change who they are
        path = prep.whole_shared_path(track)
        people, extra = len(recording.subjects), self.config.text.extra_voices
        # one backend for both, so the further voice is looked for in the pass already made
        diarizer = resolve_diarizer(self.config)
        # with a cut, the voices kept are those that speak longest outside it, so one heard only in it takes no one's place
        ranks = bool(prep.cuts) and getattr(diarizer, "keeps_longest", False)
        picks = bool(prep.cuts) and not ranks
        counted = {"counted": [(a - prep.t_origin_s, b - prep.t_origin_s) for a, b in prep.kept()]} if ranks else {}
        everyone = _on_clock(diarizer.diarize(path, n_speakers=people, extra_speakers=extra + picks, **counted), prep.t_origin_s, track)
        if picks:
            heard, dropped = keep_longest(everyone, people + extra, prep.cuts)
        else:
            heard, dropped = everyone, _dropped_on_clock(everyone.attrs.get("dropped", {}), prep.t_origin_s)
        turns = outside_cuts(heard, prep.cuts)
        voices = describe_voices(turns, path, prep.t_origin_s, workspace)
        further = {}
        if not extra:
            # one more voice than there are people is looked for once, only to tell a person about it; allowed one more
            # already, the pass made is that look
            trial = everyone if picks else _on_clock(diarizer.diarize(path, n_speakers=people, extra_speakers=1, **counted), prep.t_origin_s, track)
            further = further_voice(turns, outside_cuts(trial, prep.cuts), path, prep.t_origin_s, workspace)
        values = {
            "n_shared_tracks_diarized": 1.0,
            "n_voices_found": float(len(voices)),
            "overlapped_speech_fraction": overlapped_fraction(turns),
        }
        artifacts = {
            DIARIZATION_NAME: _io.write_file(turns, workspace / DIARIZATION_NAME, DIARIZATION_SCHEMA, "diarization"),
            VOICES_NAME: _write_json(workspace / VOICES_NAME, voices),
            FURTHER_NAME: _write_json(workspace / FURTHER_NAME, further),
            DROPPED_NAME: _write_json(workspace / DROPPED_NAME, dropped),
        }
        if prep.cuts:
            artifacts[HEARD_NAME] = _io.write_file(heard, workspace / HEARD_NAME, DIARIZATION_SCHEMA, "diarization")
        artifacts.update({clip["file"]: workspace / clip["file"] for voice in (*voices.values(), further) for clip in voice.get("clips", [])})
        return ExtractorResult(
            rows=self._rows(recording, (prep.t_origin_s, prep.t_origin_s + prep.duration_s), values),
            specs=self._specs(values),
            artifacts=artifacts,
            warnings=self._warnings(recording, voices, track, dropped, _speech_s(heard) - _speech_s(turns) if prep.cuts else None),
        )

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        if self.config.text.diarization != SHARED_MODE:
            return self._rows(recording, (start_s, end_s), {"n_shared_tracks_diarized": 0.0})
        path = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, self.name) / DIARIZATION_NAME
        if not path.is_file():
            return None
        turns = clip_intervals(pd.read_parquet(path), start_s, end_s)
        values = {
            "n_shared_tracks_diarized": 1.0,
            "n_voices_found": float(turns.loc[turns["exclusive"].astype(bool), "label"].nunique()),
            "overlapped_speech_fraction": overlapped_fraction(turns),
        }
        return self._rows(recording, (start_s, end_s), values)

    def _rows(self, recording: Recording, window: tuple[float, float], values: dict[str, float]) -> pd.DataFrame:
        frame = pd.DataFrame({"t_start": [window[0]], "t_end": [window[1]], **{name: [value] for name, value in values.items()}})
        return build_long_rows(
            values=frame, scale=Scale.RECORDING, recording_id=recording.recording_id, source=self.name,
            entities=recording.entities(), subject_id=None,
        )

    def _specs(self, values: dict[str, float]) -> list[FeatureSpec]:
        text = self.config.text
        used = named_diarizer(self.config) if text.diarization == SHARED_MODE else None
        params = {"diarizer": used.name, "model": used.model, "extra_voices": text.extra_voices} if used else {}
        return [
            FeatureSpec(
                name=name, description=description, unit=unit, scale=Scale.RECORDING, group=self.group,
                extractor=self.name, extractor_version=self.version, params=params, missing=_MISSING[name], validation="synthetic",
                backend=used.name if used else None, backend_version=str(used.version) if used else None,
            )
            for name, (description, unit) in _DIARIZATION_SPECS.items()
            if name in values
        ]

    def _warnings(self, recording: Recording, voices: dict, track: str, dropped: dict, left_out: float | None) -> list[QCWarning]:
        """left_out: the speech in the stretches cut out, None where none was cut out."""
        rid = recording.recording_id
        warnings = []
        if left_out is not None:
            warnings.append(QCWarning(
                check="diarization_cut_out", recording_id=rid, subject_id=None, severity="info",
                message=(
                    f"the voices on {track} were told apart on all of its sound, the stretches cut out too, so moving one "
                    f"does not change who they are; the {left_out:.1f} s of their speech in those stretches is left out of every "
                    "measure, and which voices are kept goes by how long each speaks outside them"
                ),
                details={"speech_left_out_s": round(left_out, 3)},
            ))
        if dropped:
            speech = sum(slot["speech_s"] for slot in dropped.values())
            alone = sum(slot["alone_s"] for slot in dropped.values())
            each = ", ".join(f"{label} {slot['speech_s']:.0f} s between {slot['first_s']:.0f} and {slot['last_s']:.0f} s" for label, slot in dropped.items())
            outside = " outside the stretches cut out" if left_out is not None else ""
            warnings.append(QCWarning(
                check="diarization_voices_dropped", recording_id=rid, subject_id=None,
                severity="warn" if alone >= _MIN_VOICE_S else "info",
                message=(
                    f"on {track}, the diarizer heard {len(voices) + len(dropped)} voices and kept the {len(voices)} that spoke longest{outside}; "
                    f"the others ({each}) spoke {speech:.0f} s, {alone:.0f} s of it while no kept voice did; words said then go to "
                    "a kept voice whose turn lies within half a second, and to no one otherwise"
                ),
            ))
        if note := diarizer_note(self.config):
            warnings.append(QCWarning(check="diarizer_gave_way", recording_id=rid, subject_id=None, severity="warn", message=note))
        faint = [label for label, voice in voices.items() if voice["speech_s"] < _MIN_VOICE_S]
        if faint:
            warnings.append(QCWarning(
                check="diarization_faint_voice", recording_id=rid, subject_id=None, severity="info",
                message=f"on {track}, {', '.join(faint)} speak under {_MIN_VOICE_S:g} s in all; likely not a person",
            ))
        if len(voices) < len(recording.subjects):
            warnings.append(QCWarning(
                check="diarization_voice_count", recording_id=rid, subject_id=None, severity="warn",
                message=f"{len(voices)} voices found on {track} for {len(recording.subjects)} people",
            ))
        return warnings


_DIARIZATION_SPECS = {
    "n_shared_tracks_diarized": ("Shared audio files read for voices; 0 when every person has their own track.", "count"),
    "n_voices_found": (
        "Voices kept on the shared track. Nemotron keeps those that spoke longest, as many as there are people and "
        "text.extra_voices, and the quality report lists the others; pyannote is asked for that many at most. Where stretches "
        "are cut out, the voices kept are those that spoke longest outside them, pyannote being allowed one voice more.", "count",
    ),
    "overlapped_speech_fraction": ("Share of the time anyone speaks during which two or more voices do.", None),
}
_NOT_SHARED = "Empty for a recording whose text.diarization is not shared, as each person's voice then comes from their own track"
_MISSING = {
    "n_shared_tracks_diarized": "Never empty. 0 means text.diarization is not shared, so no shared track was read for voices.",
    "n_voices_found": f"{_NOT_SHARED}. 0 means the diarizer found no voice on the shared track in the span.",
    "overlapped_speech_fraction": (
        "Empty where no voice was found on the shared track in the span, and for a recording whose text.diarization is not "
        "shared. 0 means voices were found but never two at once."
    ),
}


def _on_clock(turns: pd.DataFrame, t_origin_s: float, track: str) -> pd.DataFrame:
    """The diarizer's turns, timed from the start of the audio, on the recording clock."""
    return turns.assign(t_start=turns["t_start"] + t_origin_s, t_end=turns["t_end"] + t_origin_s, track=track)


def _dropped_on_clock(dropped: dict, t_origin_s: float) -> dict:
    return {label: {**slot, "first_s": slot["first_s"] + t_origin_s, "last_s": slot["last_s"] + t_origin_s} for label, slot in dropped.items()}


def keep_longest(turns: pd.DataFrame, keep: int, cuts) -> tuple[pd.DataFrame, dict]:
    """The keep voices that speak longest outside the cuts, and of each other voice speaking there how long it does, how much
    of that while no kept voice does, and when it first and last does; a voice heard only in the cuts is neither."""
    spans = {label: found for label, found in _voice_spans(outside_cuts(turns, cuts)).items() if _span_length(found) > 0}
    ranked = sorted(spans, key=lambda label: (-_span_length(spans[label]), label))
    kept = ranked[:keep]
    anyone = merged_spans(np.concatenate([spans[label] for label in kept])) if kept else np.zeros((0, 2))
    dropped = {
        label: {
            "speech_s": _span_length(spans[label]),
            "alone_s": _span_length(spans[label]) - _span_length(_span_overlap(spans[label], anyone)),
            "first_s": float(spans[label][0, 0]),
            "last_s": float(spans[label][-1, 1]),
        }
        for label in ranked[keep:]
    }
    return turns[turns["label"].astype(str).isin(kept)].reset_index(drop=True), dropped


def _speech_s(turns: pd.DataFrame) -> float:
    exclusive = turns[turns["exclusive"].astype(bool)]
    return float((exclusive["t_end"] - exclusive["t_start"]).sum())


def overlapped_fraction(turns: pd.DataFrame) -> float:
    spans = turns[~turns["exclusive"].astype(bool)]
    if spans.empty:
        return float("nan")
    edges = np.concatenate([spans["t_start"].to_numpy(dtype=float), spans["t_end"].to_numpy(dtype=float)])
    steps = np.concatenate([np.ones(len(spans)), -np.ones(len(spans))])
    order = np.lexsort((steps, edges))
    edges, active = edges[order], np.cumsum(steps[order])
    widths = np.diff(edges)
    speaking = float(widths[active[:-1] >= 1].sum())
    return float(widths[active[:-1] >= 2].sum()) / speaking if speaking > 0 else float("nan")


def describe_voices(turns: pd.DataFrame, track_path: Path, t_origin_s: float, workspace: Path) -> dict:
    """Per voice its total speech and a few clips to listen to, cut from its longest turns alone."""
    samples, sr = load_audio(Path(track_path))
    exclusive = turns[turns["exclusive"].astype(bool)]
    return {
        str(label): {
            "speech_s": float((own["t_end"] - own["t_start"]).sum()),
            "first_s": float(own["t_start"].min()),
            "clips": _clips(own, str(label), samples, sr, t_origin_s, workspace),
        }
        for label, own in exclusive.groupby("label", observed=True)
    }


def _clips(own: pd.DataFrame, stem: str, samples: np.ndarray, sr: float, t_origin_s: float, workspace: Path) -> list[dict]:
    longest = own.assign(length=own["t_end"] - own["t_start"]).nlargest(_CLIPS_PER_VOICE, "length").sort_values("t_start")
    clips = []
    for index, turn in enumerate(longest.itertuples(index=False), start=1):
        middle = (turn.t_start + turn.t_end) / 2
        start = max(turn.t_start, middle - _CLIP_S / 2)
        end = min(turn.t_end, middle + _CLIP_S / 2)
        name = f"clip_{stem}_{index}.wav"
        _write_wav(workspace / name, samples, sr, start - t_origin_s, end - t_origin_s)
        clips.append({"file": name, "t_start": float(start), "t_end": float(end)})
    return clips


def further_voice(turns: pd.DataFrame, trial: pd.DataFrame, track_path: Path, t_origin_s: float, workspace: Path) -> dict:
    """What one more voice slot found beyond the voices kept: its speech, where it lies, whose voice holds it now and
    clips to listen to. Empty when the slot stayed unused or held too little to be a person."""
    from scipy.optimize import linear_sum_assignment

    kept = turns[turns["exclusive"].astype(bool)]
    tried = trial[trial["exclusive"].astype(bool)]
    labels, slots = sorted(kept["label"].astype(str).unique()), sorted(tried["label"].astype(str).unique())
    if len(slots) <= len(labels):
        return {}
    shared = np.array([[_shared_s(tried[tried["label"] == slot], kept[kept["label"] == label]) for label in labels] for slot in slots])
    matched = set(linear_sum_assignment(shared, maximize=True)[0])
    spare = [slot for index, slot in enumerate(slots) if index not in matched]
    own = tried[tried["label"].isin(spare)].sort_values("t_start")
    speech_s = float((own["t_end"] - own["t_start"]).sum())
    if speech_s < _FURTHER_MIN_S:
        return {}
    samples, sr = load_audio(Path(track_path))
    held = {label: _shared_s(own, kept[kept["label"] == label]) for label in labels}
    return {
        "speech_s": speech_s,
        "first_s": float(own["t_start"].min()),
        "last_s": float(own["t_end"].max()),
        "spans": [[float(a), float(b)] for a, b in zip(own["t_start"], own["t_end"])],
        "held_by": {label: seconds for label, seconds in held.items() if seconds > 0},
        "clips": _clips(own, "further", samples, sr, t_origin_s, workspace),
    }


def _shared_s(one: pd.DataFrame, other: pd.DataFrame) -> float:
    starts, ends = other["t_start"].to_numpy(dtype=float), other["t_end"].to_numpy(dtype=float)
    return float(sum(np.clip(np.minimum(ends, b) - np.maximum(starts, a), 0, None).sum() for a, b in zip(one["t_start"], one["t_end"])))


def read_further_voice(config, recording_id: str) -> dict:
    path = layout_for(config, create=False).artifacts_dir(recording_id, DiarizationExtractor.name) / FURTHER_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def further_voice_id(found: dict) -> str:
    return f"{found['speech_s']:.1f} s from {found['first_s']:.1f} s"


def unheard_further_voice(config, recording_id: str) -> dict:
    """The further voice found, until a person has said nobody else speaks there."""
    found = read_further_voice(config, recording_id)
    if not found or config.text.extra_voices or further_voice_cut(config, recording_id, found):
        return {}
    return {} if further_voice_heard(config, recording_id, found) is not None else found


def further_voice_cut(config, recording_id: str, found: dict) -> bool:
    """Whether every stretch the further voice speaks in is marked to be cut out."""
    cuts, _ = cut_spans(config, recording_id)
    spans = merged_spans(found.get("spans", []))
    # marks are kept to the millisecond
    return bool(cuts) and len(spans) > 0 and all(kept_seconds(cuts, start, end) < 2e-3 for start, end in spans)


def further_voice_heard(config, recording_id: str, found: dict) -> float | None:
    """How closely the further voice someone said was nobody else agrees with the one found now; None where nobody said so,
    or said so of one that agrees less than text.voice_names_overlap."""
    heard = _heard(config, recording_id)
    if heard and heard.get("found") == further_voice_id(found):
        return 1.0
    least = float(config.text.voice_names_overlap)
    if not heard.get("spans") or least >= 1:
        return None
    cuts, _ = cut_spans(config, recording_id)
    share = span_agreement(merged_spans(heard["spans"]), merged_spans(found.get("spans", [])), edge_s=EDGE_S, unscored=merged_spans(cuts))
    return share if share >= least else None


def _heard(config, recording_id: str) -> dict:
    path = layout_for(config, create=False).further_voice_path(recording_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def describe_further_voice(found: dict) -> str:
    return f"{found['speech_s']:.0f} s in {len(found['spans'])} stretch(es) between {found['first_s']:.0f} s and {found['last_s']:.0f} s"


def _write_wav(path: Path, samples: np.ndarray, sr: float, t_start: float, t_end: float) -> None:
    first, last = max(int(t_start * sr), 0), min(int(t_end * sr), samples.size)
    pcm = (np.clip(samples[first:last], -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(sr))
        out.writeframes(pcm.tobytes())


def _write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_voices(config, recording_id: str) -> dict:
    path = layout_for(config, create=False).artifacts_dir(recording_id, DiarizationExtractor.name) / VOICES_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def diarization_path(config, recording_id: str) -> Path:
    return layout_for(config, create=False).artifacts_dir(recording_id, DiarizationExtractor.name) / DIARIZATION_NAME


def heard_path(config, recording_id: str) -> Path:
    """The turns the voices are named on: as the diarizer heard them, which no stretch cut out changes."""
    heard = diarization_path(config, recording_id).with_name(HEARD_NAME)
    return heard if heard.is_file() else diarization_path(config, recording_id)


def turns_fingerprint(turns: pd.DataFrame) -> str:
    """What the turns say, to the millisecond, whichever library wrote them down."""
    rows = sorted(zip(
        turns["exclusive"].astype(bool).tolist(), turns["label"].astype(str).tolist(),
        turns["t_start"].astype(float).round(3).tolist(), turns["t_end"].astype(float).round(3).tolist(),
    ))
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:16]


# one per recording, so every look at the project finds them all
@functools.lru_cache(maxsize=4096)
def _fingerprint_of(path: str, stamp: tuple[int, int]) -> str:
    return turns_fingerprint(pd.read_parquet(path))


def _stamp(path: Path) -> tuple[int, int]:
    found = path.stat()
    return found.st_mtime_ns, found.st_size


def diarization_fingerprint(config, recording_id: str) -> str | None:
    path = heard_path(config, recording_id)
    return _fingerprint_of(str(path), _stamp(path)) if path.is_file() else None


def keep_decided_on(config, recording_id: str) -> str | None:
    """Keeps a copy of the diarization something is being decided on, under its fingerprint, and gives the fingerprint."""
    path = heard_path(config, recording_id)
    fingerprint = diarization_fingerprint(config, recording_id)
    if fingerprint is None:
        return None
    copy = layout_for(config, create=False).decided_on_path(recording_id, fingerprint)
    if not copy.is_file():
        copy.parent.mkdir(parents=True, exist_ok=True)
        # copied whole beside it first, as a half copy would stand for this fingerprint for good
        staging = copy.with_name(f".{copy.name}.tmp")
        shutil.copyfile(path, staging)
        _io.swap_in(staging, copy)
    return fingerprint


@dataclass(frozen=True)
class Carried:
    """How the voices of the diarization a decision was made on pair with today's, and the least share of speech any pair
    shares; no labels when the diarization is the same."""

    labels: dict[str, str]
    overlap: float

    def label(self, earlier: str) -> str:
        return self.labels.get(earlier, earlier)


def carried_voices(config, recording_id: str, fingerprint: str | None) -> Carried | None:
    """Whether a decision made on the diarization of that fingerprint still holds: the same diarization, or one whose
    voices each share at least text.voice_names_overlap of their speech with one voice of today's; None where neither."""
    now = heard_path(config, recording_id)
    if fingerprint == diarization_fingerprint(config, recording_id):
        return Carried({}, 1.0)
    if not fingerprint or not now.is_file():
        return None
    least = float(config.text.voice_names_overlap)
    copy = layout_for(config, create=False).decided_on_path(recording_id, fingerprint)
    if least >= 1 or not copy.is_file():
        return None
    cuts, _ = cut_spans(config, recording_id)
    return _carried(str(copy), str(now), _stamp(now), least, tuple(cuts))


# one per recording, so every look at the project finds them all
@functools.lru_cache(maxsize=4096)
def _carried(copy: str, now: str, stamp: tuple[int, int], least: float, cuts: tuple) -> Carried | None:
    return matched_voices(pd.read_parquet(copy), pd.read_parquet(now), least, unscored=list(cuts))


def matched_voices(before: pd.DataFrame, after: pd.DataFrame, least: float, unscored=()) -> Carried | None:
    """Each earlier voice paired with one of today's by the share of the speech of either that both hold, leaving out
    the unscored stretches; None unless they pair off one to one, every pair sharing at least least away from the
    edges of either's turns."""
    from scipy.optimize import linear_sum_assignment

    old, new = _voice_spans(before), _voice_spans(after)
    if not old or len(old) != len(new):
        return None
    left_out = merged_spans(list(unscored))
    earlier, later = sorted(old), sorted(new)
    shares = np.array([[span_agreement(old[a], new[b], unscored=left_out) for b in later] for a in earlier])
    rows, columns = linear_sum_assignment(shares, maximize=True)
    overlap = min(span_agreement(old[earlier[row]], new[later[column]], edge_s=EDGE_S, unscored=left_out) for row, column in zip(rows, columns))
    if overlap < least:
        return None
    return Carried({earlier[row]: later[column] for row, column in zip(rows, columns)}, overlap)


def _voice_spans(turns: pd.DataFrame) -> dict[str, np.ndarray]:
    spans = turns[~turns["exclusive"].astype(bool)]
    return {str(label): merged_spans(own[["t_start", "t_end"]].to_numpy(dtype=float)) for label, own in spans.groupby("label", observed=True)}


def merged_spans(spans) -> np.ndarray:
    """Spans as (start, end) rows, sorted, with those that touch or overlap joined."""
    spans = np.asarray(spans, dtype=float).reshape(-1, 2)
    merged: list[list[float]] = []
    for start, end in spans[np.argsort(spans[:, 0], kind="stable")]:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        elif end > start:
            merged.append([start, end])
    return np.array(merged, dtype=float).reshape(-1, 2)


def span_agreement(one: np.ndarray, other: np.ndarray, *, edge_s: float = 0.0, unscored: np.ndarray | None = None) -> float:
    """The time both sets of merged spans hold, over the time either does, leaving out the unscored spans and the time
    within edge_s of an edge of either set; where the edges leave nothing, compared whole; 1 where nothing is left."""
    hidden = [] if unscored is None else [np.asarray(unscored, dtype=float).reshape(-1, 2)]
    if edge_s > 0:
        edges = np.concatenate([one.ravel(), other.ravel()])
        hidden.append(np.column_stack([edges - edge_s, edges + edge_s]))
    hidden = merged_spans(np.concatenate(hidden)) if hidden else np.zeros((0, 2))
    both, either = _span_overlap(one, other), merged_spans(np.concatenate([one, other]))
    shared = _span_length(both) - _span_length(_span_overlap(both, hidden))
    union = _span_length(either) - _span_length(_span_overlap(either, hidden))
    if union > 0:
        return shared / union
    # stretches all shorter than both their edges: compared whole, so a voice heard elsewhere is not taken as the same
    return span_agreement(one, other, unscored=unscored) if edge_s > 0 else 1.0


def _span_length(spans: np.ndarray) -> float:
    return float((spans[:, 1] - spans[:, 0]).sum())


def _span_overlap(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Where two sets of merged spans both hold, as merged spans."""
    found, i, j = [], 0, 0
    while i < len(one) and j < len(other):
        start, end = max(one[i, 0], other[j, 0]), min(one[i, 1], other[j, 1])
        if end > start:
            found.append([start, end])
        if one[i, 1] < other[j, 1]:
            i += 1
        else:
            j += 1
    return np.array(found, dtype=float).reshape(-1, 2)


def read_diarization(config, recording_id: str, *, changed: bool = False) -> pd.DataFrame:
    """The voices' turns as the diarizer gave them; with changed, the stretches given to another person moved to that person."""
    path = diarization_path(config, recording_id)
    if not path.is_file():
        raise InputNotFoundError(f"{recording_id}: {path} is missing, run {DiarizationExtractor.name} first")
    turns = pd.read_parquet(path)
    return with_changes(turns, line_changes(config, recording_id)) if changed else turns


def voices_mixed(config, recording_id: str) -> bool:
    """Whether the person who named the voices said one of them holds two people."""
    return bool(voice_owners(config, recording_id).get("mixed"))


def read_line_speakers(config, recording_id: str) -> dict:
    path = layout_for(config, create=False).line_speakers_path(recording_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def line_changes(config, recording_id: str) -> list[dict]:
    """The stretches given to another person than their voice's, while the voices count as mixed."""
    if not voices_mixed(config, recording_id):
        return []
    return read_line_speakers(config, recording_id).get("changes", [])


def with_changes(turns: pd.DataFrame, changes: list[dict]) -> pd.DataFrame:
    """Each changed stretch is cut out of whatever voice held it and becomes a turn of the person it was given to."""
    if not changes:
        return turns
    parts = []
    for exclusive, kept in turns.groupby(turns["exclusive"].astype(bool)):
        for change in changes:
            kept = _without(kept, float(change["t_start"]), float(change["t_end"]))
        given = pd.DataFrame(
            {
                "label": [CHANGED + change["person"] for change in changes],
                "t_start": [float(change["t_start"]) for change in changes],
                "t_end": [float(change["t_end"]) for change in changes],
            }
        ).assign(exclusive=exclusive, **({"track": turns["track"].iloc[0]} if "track" in turns else {}))
        parts += [kept, given[given["t_end"] > given["t_start"]]]
    return pd.concat(parts, ignore_index=True)[list(turns.columns)].sort_values(["exclusive", "t_start"], ignore_index=True)


def _without(spans: pd.DataFrame, start: float, end: float) -> pd.DataFrame:
    before = spans[spans["t_start"] < start].assign(t_end=lambda frame: frame["t_end"].clip(upper=start))
    after = spans[spans["t_end"] > end].assign(t_start=lambda frame: frame["t_start"].clip(lower=end))
    return pd.concat([before, after], ignore_index=True)


def read_voice_owners(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def voice_owners(config, recording_id: str) -> dict:
    """Who the voices were given to, under today's labels; empty when they were named on a diarization that has run again
    since and no longer agrees closely enough. Names carried over from such a one also give the share agreeing."""
    named = read_voice_owners(layout_for(config, create=False).voice_owners_path(recording_id))
    carried = carried_voices(config, recording_id, named.get("diarization")) if named else None
    if carried is None:
        return {}
    if not carried.labels:
        return named
    moved = {earlier: later for earlier, later in carried.labels.items() if earlier != later}
    people = {carried.label(label): who for label, who in named.get("people", {}).items()}
    return {**named, "people": people, "carried": carried.overlap, **({"relabelled": moved} if moved else {})}


def voices_renamed_since(config, recording_id: str) -> bool:
    named = read_voice_owners(layout_for(config, create=False).voice_owners_path(recording_id))
    return bool(named) and not voice_owners(config, recording_id)


def voice_names(config, recording_id: str) -> dict[str, str | None]:
    """Each voice's person as a person named it, None for a voice left out; empty until someone has."""
    named = voice_owners(config, recording_id)
    return {label: (None if who == NO_ONE else who) for label, who in named.get("people", {}).items()}


def turn_owners(config, recording_id: str) -> dict[str, str | None]:
    """voice_names, and the person of every stretch that was given to another person."""
    given = {CHANGED + change["person"]: change["person"] for change in line_changes(config, recording_id)}
    return {**voice_names(config, recording_id), **{label: (None if who == NO_ONE else who) for label, who in given.items()}}


def others_take_turns(config) -> bool:
    return config.text.diarization == SHARED_MODE and config.text.extra_voices > 0


def turn_takers(config, recording: Recording) -> list[str]:
    """Everyone who can hold the floor: the people, then OTHER when others take turns."""
    return [subject.subject_id for subject in recording.subjects] + ([OTHER] if others_take_turns(config) else [])


def speaker_names(config, recording_id: str) -> dict[str, str | None]:
    """turn_owners, with a voice left out speaking as OTHER when others take turns."""
    names = turn_owners(config, recording_id)
    if not others_take_turns(config):
        return names
    return {label: who or OTHER for label, who in names.items()}


@register_extractor
class SpeakerReviewGate(Gate):
    """Held on a shared microphone until a person has said which voice is whom, unless text.voice_review lets the suggestion stand."""

    name = "text.review"
    version = "0.1.0"
    scale = Scale.RECORDING
    group = "text"
    config_sections = ("text.diarization", "text.voice_review", "text.voice_names_overlap")
    requires = (DiarizationExtractor.name,)
    # with faces read in the same run, the suggestion can use them
    runs_after = ("face.movement", "face.speaking")

    @classmethod
    def brings_along(cls, config) -> tuple[str, ...]:
        # the faces the run reads anyway suggest whose voice is which: whether each speaks, else its mouth movement
        return ("face.movement", "face.speaking") if config.text.diarization == SHARED_MODE and config.face.landmarks else ()

    def inputs_for(self, recording: Recording) -> list[Path]:
        return []

    def clear_by_itself(self, recording: Recording) -> None:
        mode = self.config.text.voice_review
        if mode == "always" or self.config.text.diarization != SHARED_MODE:
            return
        from macaw.extractors.audio.content.speaker_id import suggest_voices, unsure_voices

        rid = recording.recording_id
        voices = read_voices(self.config, rid)
        if not voices or set(voice_names(self.config, rid)) == set(voices):
            return
        if mode == "flagged" and unheard_further_voice(self.config, rid):
            return
        stale = read_voice_owners(layout_for(self.config, create=False).voice_owners_path(rid))
        if mode == "flagged" and stale and stale.get("by") != AUTOMATIC:
            # a person named the voices of an earlier diarization: a person names them again
            return
        suggestion = suggest_voices(self.config, recording)
        if suggestion is None:
            return
        people = {label: suggestion["people"].get(label) for label in voices}
        if mode == "flagged" and (unsure_voices(suggestion) or any(who is None for who in people.values())):
            return
        path = layout_for(self.config, create=False).voice_owners_path(rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        from macaw.extractors.audio.content.speaker_id import suggestion_record

        payload = {
            "people": {label: who or NO_ONE for label, who in people.items()}, "by": AUTOMATIC,
            "diarization": keep_decided_on(self.config, rid), "suggested": suggestion_record(suggestion),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def notes(self, recording: Recording) -> list[QCWarning]:
        if self.config.text.diarization != SHARED_MODE:
            return []
        rid = recording.recording_id
        named = voice_owners(self.config, rid)
        notes = carried_notes(self.config, rid, named)
        further = unheard_further_voice(self.config, rid)
        if further:
            notes.append(
                QCWarning(
                    check="further_voice_unheard", recording_id=rid, subject_id=None, severity="warn",
                    message=(
                        f"a further voice may speak here ({describe_further_voice(further)}) and nobody listened to it; "
                        "its words are counted as the people's"
                    ),
                )
            )
        if named.get("by") != AUTOMATIC:
            return notes
        left_out = sorted(label for label, who in named.get("people", {}).items() if who == NO_ONE)
        message = "the voices were named by the suggestion without a person listening"
        message += f"; {', '.join(left_out)} could not be decided and were left out" if left_out else ""
        message += f", their words taking turns as {OTHER}" if left_out and others_take_turns(self.config) else ""
        notes.append(
            QCWarning(
                check="voices_unreviewed", recording_id=rid, subject_id=None,
                severity="warn" if left_out else "info", message=message,
            )
        )
        return notes

    def decided_by(self, recording: Recording) -> str | None:
        if self.config.text.diarization != SHARED_MODE or not read_voices(self.config, recording.recording_id):
            return None
        by = voice_owners(self.config, recording.recording_id).get("by")
        return None if by is None else SOFTWARE if by == AUTOMATIC else PERSON

    def pending(self, recording: Recording) -> str | None:
        if self.config.text.diarization != SHARED_MODE:
            return None
        rid = recording.recording_id
        voices = read_voices(self.config, rid)
        clips = layout_for(self.config, create=False).artifacts_dir(rid, DiarizationExtractor.name)
        further = unheard_further_voice(self.config, rid)
        if further and self.config.text.voice_review != "skip":
            said = f"a further voice may speak here ({describe_further_voice(further)})"
            return Pending(
                f"{said}: listen to the clip_further files in {clips}, "
                "then cut that part out with segment.task_start_s and task_end_s for this recording, or give it a voice of its "
                f"own with text.extra_voices: 1 for this recording, or say nobody else speaks with `macaw accept-voices -r {rid} --nobody-else`",
                said,
            )
        if set(voice_names(self.config, rid)) == set(voices):
            return None
        from macaw.extractors.audio.content.speaker_id import describe_suggestion, offered_suggestion

        suggestion = offered_suggestion(self.config, recording)
        hint = f"; suggested: {describe_suggestion(suggestion)}, kept with `macaw accept-voices -r {rid}`" if suggestion else ""
        renamed = voices_renamed_since(self.config, rid)
        again = (
            "the voices were named on an earlier diarization, which has run again since and whose voices no longer agree with "
            f"today's by text.voice_names_overlap ({self.config.text.voice_names_overlap:g}), so its labels may be other people; "
            if renamed else ""
        )
        said = f"nobody has said which voice is whom ({', '.join(sorted(voices)) or 'none found'})"
        return Pending(
            again + f"{said}: listen to the clips in {clips}{hint}, or name them with `macaw accept-voices -r {rid} --rename LABEL=PERSON,...` "
            f"({NO_ONE} leaves a voice out)",
            ("the voices were separated again since they were named, and no longer agree closely enough to keep the names; " if renamed else "") + said,
        )


def carried_notes(config, recording_id: str, named: dict) -> list[QCWarning]:
    """What was decided on an earlier diarization and stands on today's, as it agrees closely enough."""
    least = config.text.voice_names_overlap
    notes = []
    if "carried" in named:
        moved = named.get("relabelled", {})
        said = f"; {', '.join(f'{earlier} is now {later}' for earlier, later in sorted(moved.items()))}" if moved else ""
        notes.append(QCWarning(
            check="voice_names_carried", recording_id=recording_id, subject_id=None, severity="info",
            message=(
                f"the voices were named on an earlier diarization, which has run again since; each voice shares at least "
                f"{named['carried']:.1%} of its speech with one voice now, away from the edges of their turns (text.voice_names_overlap {least:g}), so the names "
                f"stand{said}"
            ),
        ))
    found = read_further_voice(config, recording_id)
    share = further_voice_heard(config, recording_id, found) if found and not config.text.extra_voices else None
    if share is not None and _heard(config, recording_id).get("found") != further_voice_id(found):
        notes.append(QCWarning(
            check="further_voice_carried", recording_id=recording_id, subject_id=None, severity="info",
            message=(
                f"nobody else speaks, as a person said of the further voice of an earlier diarization, which shares {share:.1%} "
                f"of its speech with the one found now, away from the edges of its stretches (text.voice_names_overlap {least:g})"
            ),
        ))
    return notes


def solo_spans(turns: pd.DataFrame, names: dict[str, str | None]) -> dict[str, pd.DataFrame]:
    """Per named person, the stretches where their voice is the only one, so a measure taken
    off the shared microphone there is theirs alone."""
    regular = turns[~turns["exclusive"].astype(bool)]
    edges = np.unique(np.concatenate([regular["t_start"].to_numpy(dtype=float), regular["t_end"].to_numpy(dtype=float)]))
    found: dict[str, list[tuple[float, float]]] = {}
    for start, end in zip(edges[:-1], edges[1:]):
        middle = (start + end) / 2
        speaking = regular[(regular["t_start"] <= middle) & (regular["t_end"] > middle)]["label"].astype(str).unique()
        if len(speaking) != 1 or names.get(speaking[0]) is None:
            continue
        spans = found.setdefault(names[speaking[0]], [])
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return {who: pd.DataFrame(spans, columns=["t_start", "t_end"]) for who, spans in found.items()}


def inside(t: np.ndarray, spans: pd.DataFrame) -> np.ndarray:
    """Which times fall in one of the spans; the spans must not overlap."""
    starts = spans["t_start"].to_numpy(dtype=float)
    ends = spans["t_end"].to_numpy(dtype=float)
    if not starts.size:
        return np.zeros(np.shape(t), dtype=bool)
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    index = np.searchsorted(starts, t, side="right") - 1
    return (index >= 0) & (t < ends[np.clip(index, 0, None)])


def voice_sources(config, recording: Recording, prep) -> dict[str, tuple[Path, pd.DataFrame | None]]:
    """Where each person's voice is: their own track whole, or the shared track within their solo spans."""
    own = {subject_id: (prep.track_path(subject_id), None) for subject_id in prep.tracks}
    if config.text.diarization != SHARED_MODE:
        return own
    path = prep.shared_track_path(shared_track(prep, recording.recording_id))
    spans = solo_spans(read_diarization(config, recording.recording_id, changed=True), turn_owners(config, recording.recording_id))
    return {**{who: (path, found) for who, found in spans.items() if who not in own}, **own}


def voice_inputs(config, recording: Recording, prep) -> list[Path]:
    """What voice_sources reads, for a cache key."""
    if config.text.diarization != SHARED_MODE:
        return [prep.track_path(subject_id) for subject_id in sorted(prep.tracks)]
    layout = layout_for(config, create=False)
    lines = layout.line_speakers_path(recording.recording_id)
    return [
        *(prep.track_path(subject_id) for subject_id in sorted(prep.tracks)),
        prep.shared_track_path(shared_track(prep, recording.recording_id)),
        diarization_path(config, recording.recording_id),
        layout.voice_owners_path(recording.recording_id),
        *([lines] if lines.is_file() else []),
    ]


def turn_pieces(
    audio: np.ndarray, rate: float, t_origin_s: float, starts: np.ndarray, ends: np.ndarray, spans: pd.DataFrame | None
) -> tuple[list[np.ndarray], list[float], list[list[tuple[float, float]]]]:
    """Each turn's samples, recording-clock times; with spans, only its solo stretches joined end to end.
    Also the share of each turn that was kept, and where each stretch begins in its piece and on the recording clock."""
    pieces, kept, joins = [], [], []
    for start, end in zip(starts, ends):
        if spans is None:
            parts = [(start, end)]
        else:
            overlapping = spans[(spans["t_end"] > start) & (spans["t_start"] < end)]
            parts = [(max(a, start), min(b, end)) for a, b in zip(overlapping["t_start"], overlapping["t_end"])]
        cut = [audio[max(int((a - t_origin_s) * rate), 0) : max(int((b - t_origin_s) * rate), 0)] for a, b in parts]
        pieces.append(np.concatenate(cut) if cut else audio[:0])
        kept.append(sum(b - a for a, b in parts) / (end - start) if end > start else 0.0)
        offsets = np.cumsum([0, *(part.size for part in cut)])[:-1] / rate
        joins.append([(float(offset), float(a)) for offset, (a, _) in zip(offsets, parts)])
    return pieces, kept, joins
