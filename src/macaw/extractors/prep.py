"""Everything downstream depends on this: probe, trim to the task window, split audio tracks."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import ConfigError, UnreadableMediaError
from macaw.extractors import register_extractor
from macaw.extractors.base import PERSON, SOFTWARE, Extractor, ExtractorResult, Gate, Pending, Phase, QCWarning
from macaw.media.align import (
    MANUAL,
    UNALIGNED,
    apply_alignment,
    describe_agreement,
    describe_drift,
    drift_corrected,
    drift_flagged,
    low_confidence,
    needs_person,
    read_offset_table,
)
from macaw.media.ffmpeg import HDR_TRANSFERS, decode_audio, has_filter, normalise_video, run_ffmpeg
from macaw.media.probe import frame_rate, is_variable_rate, picture_lead, probe
from macaw.project.cuts import cut_seconds, kept_seconds, kept_spans
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.store.longtable import build_long_rows, concat_long_tables
from macaw.store.schema import LONG_TABLE_SCHEMA, Scale, empty_frame

# every prepared track is written at this rate so downstream extractors never resample
PREP_SAMPLE_RATE = 16000
PREP_INFO_NAME = "prep.json"
# a recording shorter than segment.keep_last_s by less than this is not reported as short
SHORT_TOLERANCE_S = 0.05
VIDEO_INFO_NAME = "video.json"
SHARED_TRACK_PREFIX = "shared_"
WHOLE_PREFIX = "whole_"


@dataclass
class PrepInfo:
    """What prep.media leaves behind for every other audio extractor to build on."""

    recording_id: str
    t_origin_s: float                       # recording-clock time of sample 0 in every track
    duration_s: float
    sample_rate: int
    tracks: dict[str, str] = field(default_factory=dict)      # subject_id -> file name
    shared: list[str] = field(default_factory=list)
    shared_tracks: dict[str, str] = field(default_factory=dict)  # shared audio file, or the camera standing in -> prepared file name
    media: list[dict] = field(default_factory=list)
    # stretches cut out of the analysis, on the recording clock: silent in the tracks, black in the video copies
    cuts: list[list[float]] = field(default_factory=list)
    # shared sound left whole where stretches are cut out, for telling the voices apart on all of it
    whole_shared: dict[str, str] = field(default_factory=dict)
    root: Path | None = None                # where the files above actually sit

    def track_path(self, subject_id: str) -> Path:
        if subject_id not in self.tracks:
            known = ", ".join(sorted(self.tracks)) or "none"
            raise UnreadableMediaError(
                f"{self.recording_id}: no prepared track for '{subject_id}'. Have: {known}"
            )
        return Path(self.root or ".") / self.tracks[subject_id]

    def shared_track_path(self, media_name: str) -> Path:
        return Path(self.root or ".") / self.shared_tracks[media_name]

    def whole_shared_path(self, media_name: str) -> Path:
        """The shared sound with nothing silenced: the same file as shared_track_path where nothing was cut out."""
        return Path(self.root or ".") / self.whole_shared.get(media_name, self.shared_tracks[media_name])

    def to_dict(self) -> dict:
        return {
            "recording_id": self.recording_id,
            "t_origin_s": self.t_origin_s,
            "duration_s": self.duration_s,
            "sample_rate": self.sample_rate,
            "tracks": self.tracks,
            "shared": self.shared,
            "shared_tracks": self.shared_tracks,
            "media": self.media,
            "cuts": self.cuts,
            **({"whole_shared": self.whole_shared} if self.whole_shared else {}),
        }

    @property
    def window(self) -> tuple[float, float]:
        return (self.t_origin_s, self.t_origin_s + self.duration_s)

    def kept(self) -> list[tuple[float, float]]:
        """The pieces of the analysed part outside every stretch cut out."""
        return kept_spans(self.cuts, *self.window)

    def kept_s(self, start: float | None = None, end: float | None = None) -> float:
        """The length of the analysed part, or of start to end, less what was cut out of it."""
        low, high = self.window
        return kept_seconds(self.cuts, low if start is None else start, high if end is None else end)


def prep_info_path(config, recording_id: str) -> Path:
    """Where the analysed part and the tracks are written, for the cache key of a step that reads them."""
    return layout_for(config, create=False).artifacts_dir(recording_id, MediaPrepExtractor.name) / PREP_INFO_NAME


def load_prep(config, recording_id: str) -> PrepInfo:
    """Read what prep.media wrote for this recording. Every audio extractor starts here."""
    path = prep_info_path(config, recording_id)
    root = path.parent
    if not path.is_file():
        raise UnreadableMediaError(
            f"{recording_id}: {path} is missing, run the '{MediaPrepExtractor.name}' extractor first"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return PrepInfo(root=root, **payload)


def cuts_of(config, recording_id: str) -> list[list[float]]:
    """The stretches prep.media cut out of this recording, on the recording clock; none before it has run."""
    path = prep_info_path(config, recording_id)
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("cuts", [])


def load_video_prep(config, recording_id: str) -> dict[str, dict]:
    """prep.video's record of each video by device, with the path of its copy; empty before it has run."""
    root = layout_for(config, create=False).artifacts_dir(recording_id, VideoPrepExtractor.name)
    path = root / VIDEO_INFO_NAME
    if not path.is_file():
        return {}
    return {
        entry["name"]: {**entry, "path": root / entry["file"] if entry["file"] else None}
        for entry in json.loads(path.read_text(encoding="utf-8"))
    }


@dataclass(frozen=True)
class SourceVideo:
    """The original file behind prep.video's copy, with what places its frames and pixels on the copy's."""

    path: Path
    fps: float
    first_picture_s: float          # where the original's first frame falls on the copy's clock
    size: tuple[int, int]           # the original's picture upright, in its own pixels
    copy_fps: float
    copy_size: tuple[int, int]

    @classmethod
    def of(cls, entry: dict | None, path: Path) -> SourceVideo | None:
        """None where the video steps read the original itself."""
        if entry is None or not entry["file"]:
            return None
        width, height = entry["size"]
        if (entry["rotation"] or 0) % 180 == 90:
            width, height = height, width
        return cls(
            path=Path(path), fps=float(entry["source_fps"]), first_picture_s=float(entry["first_picture_s"]),
            size=(int(width), int(height)), copy_fps=float(entry["fps"]), copy_size=tuple(int(side) for side in entry["prepared_size"]),
        )

    def to_copy(self, table: pd.DataFrame) -> pd.DataFrame:
        """Rows with frame, x and y on the original moved onto the copy; where several frames fall on one, the nearest is kept."""
        place = (self.first_picture_s + table["frame"].to_numpy(dtype=float) / self.fps) * self.copy_fps
        frame = np.rint(place)
        out = table.assign(
            frame=frame.astype(int),
            x=table["x"] * (self.copy_size[0] / self.size[0]),
            y=table["y"] * (self.copy_size[1] / self.size[1]),
            _off=np.abs(place - frame),
        )
        out = out[out["frame"] >= 0]
        keys = [column for column in ("frame", "track_id", "joint") if column in out]
        nearest = out.groupby("frame")["_off"].transform("min")
        out = out[np.isclose(out["_off"], nearest)].drop_duplicates(keys)
        return out.drop(columns="_off").reset_index(drop=True)


def apply_prep_timing(config, recording: Recording) -> PrepInfo:
    """Give each media file the frame rate and offset prep.media found for it, so a later
    process reads the same clock without probing again. Video starts here the way audio starts
    at the prepared tracks."""
    prep = load_prep(config, recording.recording_id)
    entries = {entry["name"]: entry for entry in prep.media}
    videos = load_video_prep(config, recording.recording_id)
    for item in recording.media:
        entry = entries.get(item.name)
        if entry is None:
            continue
        item.duration_s = entry["duration_s"]
        item.sample_rate = entry["sample_rate"]
        item.offset_s = entry["offset_s"]
        item.clock_scale = entry["clock_scale"]
        item.drift_ppm = entry["drift_ppm"]
        item.offset_confidence = entry["offset_confidence"]
        fps = entry["fps"]
        video = videos.get(item.name)
        if video is not None:
            fps = video["fps"]
            # from here on offset_s places frame 0 of the file the video steps read
            item.offset_s += video["frames_start_s"] * item.clock_scale
            item.prepared_video = video["path"]
        # frames counted on the recording clock, so a corrected drift reaches every video step
        item.fps = fps / item.clock_scale if fps else fps
    return prep


def _extract_track(
    src: Path, dest: Path, *, start_s: float, duration_s: float, sample_rate: int, clock_scale: float = 1.0
) -> Path:
    """Cut one media file down to the task window on the recording clock; start_s is on the file's own clock.

    A negative start means the source begins after the window opens, so the front is padded
    with silence: sample 0 of every prepared track has to be the same instant."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if clock_scale != 1.0:
        return _stretched_track(src, dest, start_s=start_s, duration_s=duration_s, sample_rate=sample_rate, clock_scale=clock_scale)

    # counted in samples from the first one decoded, the clock alignment measured on; seeking
    # with -ss lands elsewhere when a file's sound and pictures start at different times
    filters = [f"aresample={sample_rate}"]
    if start_s >= 0:
        filters += [f"atrim=start_sample={int(round(start_s * sample_rate))}", "asetpts=PTS-STARTPTS"]
    else:
        filters.append(f"adelay={int(round(-start_s * 1000))}:all=1")
    filters.append("apad")              # a source shorter than the window still fills it
    args = [
        "-i", str(src),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-af", ",".join(filters),
        "-t", f"{duration_s:.6f}",
        "-c:a", "pcm_s16le",
        str(dest),
    ]
    run_ffmpeg(args)
    return dest


def _stretched_track(
    src: Path, dest: Path, *, start_s: float, duration_s: float, sample_rate: int, clock_scale: float
) -> Path:
    """_extract_track for a file whose clock runs at another rate: resampled so each of its seconds spans clock_scale."""
    import soxr
    from scipy.io import wavfile

    own = decode_audio(src, sample_rate=sample_rate).astype("float32")
    stretched = soxr.resample(own, sample_rate, sample_rate * clock_scale, quality="VHQ")
    first, length = int(round(start_s * clock_scale * sample_rate)), int(round(duration_s * sample_rate))
    track = np.zeros(length, dtype="float32")
    lo, hi = max(first, 0), min(first + length, stretched.size)
    if hi > lo:
        track[lo - first : hi - first] = stretched[lo:hi]
    wavfile.write(dest, sample_rate, (np.clip(track, -1.0, 1.0) * 32767).astype("int16"))
    return dest


def _silence(path: Path, spans: list[tuple[float, float]], sample_rate: int) -> None:
    """Zeroes the samples of a prepared track in each (start, end), in seconds from its first sample."""
    from scipy.io import wavfile

    rate, samples = wavfile.read(path)
    samples = samples.copy()
    for start, end in spans:
        samples[max(int(round(start * rate)), 0):max(int(round(end * rate)), 0)] = 0
    wavfile.write(path, rate, samples)


def window_cuts(config, recording_id: str, start: float, end: float) -> tuple[list[list[float]], list]:
    """The stretches cut out that lie in the analysed part, clipped to it, and the marks of a moment named to be cut."""
    from macaw.project.marks import cut_spans

    spans, points = cut_spans(config, recording_id)
    return [[max(a, start), min(b, end)] for a, b in spans if b > start and a < end], points


def _window(recording: Recording) -> tuple[float, float]:
    """The task window on the recording clock, defaulting to everything that was recorded."""
    start = recording.t_task_start if recording.t_task_start is not None else 0.0
    if recording.t_task_end is not None:
        end = recording.t_task_end
    else:
        ends = [item.span_s + item.offset_s for item in recording.media if item.duration_s is not None]
        if not ends:
            raise UnreadableMediaError(f"{recording.recording_id}: no media duration to work from")
        end = max(ends)
    if recording.t_keep_last is not None:
        start = max(start, end - recording.t_keep_last)
    if end <= start:
        raise UnreadableMediaError(
            f"{recording.recording_id}: task window is empty ({start:.3f}s to {end:.3f}s)"
        )
    return start, end


CUT_OUT = "cut_out_s"
_SPECS = {
    "media_duration_s": ("Length of the prepared task window.", "s"),
    CUT_OUT: (
        "Seconds of the analysed part, or of the segment, that lie in the stretches segment.cut_marks names: silent in the "
        "prepared tracks, black in the prepared videos and left out of every measure.", "s",
    ),
    "n_media": ("Playable files found for this recording.", "count"),
    "n_audio_tracks": ("Per-subject audio tracks prepared.", "count"),
    "track_offset_s": ("Seconds added to this track's clock to reach recording time.", "s"),
    "track_offset_confidence": ("Alignment peak sharpness, 0-1.", None),
    "track_drift_ppm": ("Clock drift of this track against the reference.", "ppm"),
}
_SAME_IN_SEGMENTS = "Empty only in segments, which do not repeat it: the files are the same throughout the recording."
_NO_OWN_TRACK = "Empty for a person no device with sound hears alone, and in segments, which do not repeat it."
_MISSING = {
    CUT_OUT: "Empty for a recording with no stretch cut out of its analysed part. 0 means a segment none of whose time was cut out.",
    "n_audio_tracks": f"{_SAME_IN_SEGMENTS} 0 means no device with sound hears one person alone, as with only a shared microphone.",
    "track_offset_s": (
        f"{_NO_OWN_TRACK} 0 means this device is the reference the others are aligned to, or was taken to start with it: "
        "without an offset table, or where its file could not be aligned."
    ),
    "track_offset_confidence": (
        f"{_NO_OWN_TRACK} Also empty where no alignment peak was measured: without an offset table, for an offset set by hand "
        "(macaw set-offset), or where the file could not be aligned."
    ),
    "track_drift_ppm": (
        f"{_NO_OWN_TRACK} Also empty where drift was not measured: on the reference itself, without an offset table, for an "
        "offset set by hand, with align.drift_check off, or with too few clearly aligned stretches to fit it."
    ),
}


@register_extractor
class AlignReviewGate(Gate):
    """Offsets a person has to look at before anything is cut by them: flagged, missing, or a file without audio."""

    name = "align.review"
    version = "0.1.0"
    scale = Scale.RECORDING
    group = "prep"
    config_sections = ("align",)

    def inputs_for(self, recording: Recording) -> list[Path]:
        path = layout_for(self.config, create=False).offset_table_path(recording.recording_id)
        return [path] if path.is_file() else []

    def pending(self, recording: Recording) -> str | None:
        cfg = self.config.align
        if cfg.review == "skip" or cfg.method == "none" or len(recording.media) < 2:
            return None
        rid = recording.recording_id
        layout = layout_for(self.config, create=False)
        in_sync = "or set align.method: none if the files were recorded in sync"
        table = self.inputs_for(recording)
        # no button on the workbench aligns the files or sets an offset, so these come with their commands there too
        if not table:
            if cfg.method == "manual":
                return f"no offsets yet: set each file's with `macaw set-offset`, {in_sync}"
            return f"no offset table yet: run `macaw align -r {rid}`, {in_sync}"

        by_name = {result.target: result for result in read_offset_table(table[0])}
        missing = [item.name for item in recording.media if item.name not in by_name]
        if missing:
            return f"{', '.join(missing)} came after aligning: run `macaw align -r {rid}` again"
        flagged = [
            f"{item.name} ({reason})"
            for item in recording.media
            if (reason := needs_person(by_name[item.name], cfg)) is not None
        ]
        if not flagged:
            return None
        said = f"{len(flagged)} device(s) to look at: {'; '.join(flagged)}"
        return Pending(
            f"{said}. The figures and a clip to play are in "
            f"{layout.renders_dir(rid) / 'align'}; keep them with `macaw accept-offset -r {rid}` "
            "or change one with `macaw set-offset`",
            said,
        )


    def decided_by(self, recording: Recording) -> str | None:
        cfg = self.config.align
        table = self.inputs_for(recording)
        if cfg.method == "none" or len(recording.media) < 2 or not table:
            return None
        results = [result for result in read_offset_table(table[0]) if result.target != result.reference]
        return PERSON if any(result.method == MANUAL or result.accepted for result in results) else SOFTWARE


@register_extractor
class MediaPrepExtractor(Extractor):
    name = "prep.media"
    version = "0.5.2"
    scale = Scale.RECORDING
    group = "prep"
    phase = Phase.PREP
    config_sections = ("segment", "align", "setup.cameras", "setup.microphones")
    requires = (AlignReviewGate.name,)
    resource_profile = "data_manage"

    def check_available(self) -> None:
        from macaw.media.probe import require_ffmpeg, require_ffprobe

        require_ffmpeg()
        require_ffprobe()

    def inputs_for(self, recording: Recording) -> list[Path]:
        paths = [item.path for item in recording.media]
        offsets = self._offset_table(recording)
        if offsets is not None:
            paths.append(offsets)
        return paths

    def _offset_table(self, recording: Recording) -> Path | None:
        path = layout_for(self.config, create=False).offset_table_path(
            recording.recording_id
        )
        return path if path.is_file() else None

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        """Reads the offset table produced by `macaw align`; it does not estimate offsets."""
        warnings: list[QCWarning] = []
        self._probe_media(recording)
        self._apply_offsets(recording, warnings)

        start, end = _window(recording)
        duration = end - start
        cuts, points = window_cuts(self.config, recording.recording_id, start, end)
        cut_s = sum(b - a for a, b in cuts)
        if cut_s >= duration - SHORT_TOLERANCE_S:
            raise UnreadableMediaError(f"{recording.recording_id}: the stretches segment.cut_marks names cut out all of the analysed part")
        warnings += self._cut_notes(recording, cuts, cut_s, duration, points)
        silenced = [(a - start, b - start) for a, b in cuts]

        artifacts: dict[str, Path] = {}
        if recording.t_keep_last is not None and duration < recording.t_keep_last - SHORT_TOLERANCE_S:
            warnings.append(QCWarning(
                check="keep_last", recording_id=recording.recording_id, subject_id=None, severity="warn",
                message=f"the recording is {duration:.1f} s long, shorter than segment.keep_last_s {recording.t_keep_last:g} s, so all of it was analysed",
            ))
        warnings += [
            QCWarning(check="setup_files", recording_id=recording.recording_id, subject_id=None, severity="warn", message=note)
            for note in recording.metadata.get("setup_notes", [])
        ]
        warnings += [
            QCWarning(check="worn_camera", recording_id=recording.recording_id, subject_id=None, severity="info", message=note)
            for note in self.config.setup.worn_moving()
        ]
        silent = [item for item in recording.media if item.hears and item.sample_rate is None]
        warnings += [
            QCWarning(
                check="setup_files", recording_id=recording.recording_id, subject_id=None, severity="warn",
                message=f"the setup says {item.name} hears {', '.join(item.hears)}, but its file has no sound",
            )
            for item in silent
        ]
        shared_tracks: dict[str, str] = {}
        whole_shared: dict[str, str] = {}
        for item in recording.shared_sound():
            if item in silent:
                continue
            name = f"{SHARED_TRACK_PREFIX}{item.name}.wav"
            _extract_track(
                item.path, workspace / name, start_s=item.own_time(start), duration_s=duration,
                sample_rate=PREP_SAMPLE_RATE, clock_scale=item.clock_scale,
            )
            if silenced:
                whole = f"{WHOLE_PREFIX}{name}"
                shutil.copyfile(workspace / name, workspace / whole)
                artifacts[whole] = workspace / whole
                whole_shared[item.name] = whole
                _silence(workspace / name, silenced, PREP_SAMPLE_RATE)
            artifacts[name] = workspace / name
            shared_tracks[item.name] = name

        tracks: dict[str, str] = {}
        for subject in recording.subjects:
            track = recording.audio_for(subject.subject_id)
            if track is not None and track.sample_rate is None:
                track = None
            if track is None:
                # with a shared microphone their voice is in the room track, found by diarization
                warnings.append(
                    QCWarning(
                        check="prep_missing_track",
                        recording_id=recording.recording_id,
                        subject_id=subject.subject_id,
                        severity="info" if shared_tracks else "warn",
                        message=(
                            f"No device carries the voice of '{subject.subject_id}' alone; their voice can come "
                            f"only from the shared sound of {', '.join(shared_tracks)}."
                            if shared_tracks else
                            f"No device in the setup hears '{subject.subject_id}'. "
                            "Per-speaker audio features cannot be computed for them."
                        ),
                    )
                )
                continue
            name = f"{subject.subject_id}.wav"
            _extract_track(
                track.path,
                workspace / name,
                start_s=track.own_time(start),
                duration_s=duration,
                sample_rate=PREP_SAMPLE_RATE,
                clock_scale=track.clock_scale,
            )
            if silenced:
                _silence(workspace / name, silenced, PREP_SAMPLE_RATE)
            artifacts[name] = workspace / name
            tracks[subject.subject_id] = name

        shared = [item.name for item in recording.media if item.subject_id is None]
        info = PrepInfo(
            recording_id=recording.recording_id,
            t_origin_s=start,
            duration_s=duration,
            sample_rate=PREP_SAMPLE_RATE,
            tracks=tracks,
            shared=shared,
            shared_tracks=shared_tracks,
            media=[_media_entry(item) for item in recording.media],
            cuts=cuts,
            whole_shared=whole_shared,
        )
        info_path = workspace / PREP_INFO_NAME
        info_path.write_text(json.dumps(info.to_dict(), indent=2), encoding="utf-8")
        artifacts[PREP_INFO_NAME] = info_path

        return ExtractorResult(
            rows=self._rows(recording, start, end, len(tracks), cuts),
            specs=self._specs(bool(cuts)),
            artifacts=artifacts,
            warnings=warnings,
        )

    def _cut_notes(self, recording: Recording, cuts: list[list[float]], cut_s: float, duration: float, points: list) -> list[QCWarning]:
        rid, notes = recording.recording_id, []
        if cuts:
            spans = ", ".join(f"{a:.1f} to {b:.1f} s" for a, b in cuts)
            notes.append(QCWarning(
                check="cut_out", recording_id=rid, subject_id=None, severity="info",
                message=(
                    f"{len(cuts)} stretch(es) cut out as segment.cut_marks names them ({spans}), {cut_s:.1f} s of the "
                    f"{duration:.1f} s analysed; their sound is silent in the prepared tracks and their pictures black in the prepared videos"
                ),
                details={"cut_s": round(cut_s, 3), "spans": cuts},
            ))
        if points:
            said = ", ".join(f"{mark.name} at {mark.start_s:.1f} s" for mark in points)
            notes.append(QCWarning(
                check="cut_out", recording_id=rid, subject_id=None, severity="warn",
                message=f"{said} marks a moment, which has no length to cut out; mark the stretch to cut instead",
            ))
        return notes

    def _probe_media(self, recording: Recording) -> None:
        for item in recording.media:
            info = probe(item.path)
            item.duration_s = info.duration_s
            audio = info.audio_streams()
            video = info.video_streams()
            if audio:
                item.sample_rate = audio[0].sample_rate
            if video:
                item.fps = video[0].fps

    def _apply_offsets(self, recording: Recording, warnings: list[QCWarning]) -> None:
        cfg = self.config.align
        table = self._offset_table(recording)
        if table is None:
            if cfg.method != "none" and len(recording.media) > 1:
                warnings.append(
                    QCWarning(
                        check="alignment_missing",
                        recording_id=recording.recording_id,
                        subject_id=None,
                        severity="warn",
                        message=(
                            f"{len(recording.media)} devices but no offset table. "
                            "Run `macaw align` first, or every track is assumed to start together."
                        ),
                    )
                )
            return

        results = read_offset_table(table)
        apply_alignment(recording, results)

        def warn(check: str, item, message: str, severity: str = "warn", **details) -> None:
            warnings.append(
                QCWarning(
                    check=check,
                    recording_id=recording.recording_id,
                    subject_id=item.subject_id,
                    severity=severity,
                    message=message,
                    details=details,
                )
            )

        by_name = {result.target: result for result in results}
        for item in recording.media:
            result = by_name.get(item.name)
            if result is None:
                warn("alignment_missing", item, f"{item.name} is not in the offset table; run `macaw align` again")
                continue
            if result.method == UNALIGNED:
                warn(
                    "alignment_missing", item,
                    f"{item.name} was not aligned ({result.note}) and is taken to start with "
                    f"{result.reference}; check it and set it with `macaw set-offset`",
                    metadata_offset_s=result.metadata_offset_s,
                )
            elif low_confidence(result, cfg):
                warn(
                    "alignment_confidence", item,
                    f"{item.name} aligned at confidence {result.confidence:.3f}, below {cfg.min_confidence:.3f}, "
                    f"and {describe_agreement(result)}",
                    offset_s=result.offset_s, agreement=result.agreement,
                )
            if drift_corrected(result):
                warn(
                    "clock_drift", item,
                    f"{item.name} has {describe_drift(result)}: its clock is stretched along the line fitted to the "
                    "segment offsets, its sound resampled and its frame times rescaled; the alignment figure shows the fit",
                    "info", clock_scale=item.clock_scale,
                )
            elif drift_flagged(result):
                warn(
                    "clock_drift", item,
                    f"{item.name} has {describe_drift(result)}, not corrected in this offset table; "
                    f"`macaw align -r {recording.recording_id}` again corrects it",
                )

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        # its rows describe the files, which are the same in every segment, but for the time cut out of each
        cuts = cuts_of(self.config, recording.recording_id)
        if not cuts:
            return empty_frame(LONG_TABLE_SCHEMA)
        return build_long_rows(
            values=pd.DataFrame({"t_start": [start_s], "t_end": [end_s], CUT_OUT: [cut_seconds(cuts, start_s, end_s)]}),
            recording_id=recording.recording_id, source=self.name, scale=Scale.RECORDING, entities=recording.entities(),
        )

    def _rows(self, recording: Recording, start: float, end: float, n_tracks: int, cuts=()):
        entities = recording.entities()
        common = dict(
            recording_id=recording.recording_id,
            source=self.name,
            scale=Scale.RECORDING,
            entities=entities,
        )

        frames = [
            build_long_rows(
                values=pd.DataFrame(
                    {
                        "t_start": [start],
                        "t_end": [end],
                        "media_duration_s": [end - start],
                        "n_media": [float(len(recording.media))],
                        "n_audio_tracks": [float(n_tracks)],
                        **({CUT_OUT: [cut_seconds(cuts, start, end)]} if cuts else {}),
                    }
                ),
                **common,
            )
        ]
        for subject in recording.subjects:
            track = recording.audio_for(subject.subject_id)
            if track is None or track.sample_rate is None:
                continue
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(
                        {
                            "t_start": [start],
                            "t_end": [end],
                            "track_offset_s": [track.offset_s],
                            "track_offset_confidence": [track.offset_confidence],
                            "track_drift_ppm": [track.drift_ppm],
                        }
                    ),
                    subject_id=subject.subject_id,
                    **common,
                )
            )
        return concat_long_tables(frames)

    def _specs(self, cut: bool = False) -> list[FeatureSpec]:
        return [
            FeatureSpec(
                name=name,
                description=description,
                unit=unit,
                scale=Scale.RECORDING,
                group=self.group,
                extractor=self.name,
                extractor_version=self.version,
                missing=_MISSING.get(name, _SAME_IN_SEGMENTS),
                validation="none",
            )
            for name, (description, unit) in _SPECS.items()
            if cut or name != CUT_OUT
        ]


_VIDEO_SPECS = {
    "n_videos": ("Video files prepared.", "count"),
    "n_variable_rate_videos": ("Videos recorded at a variable frame rate.", "count"),
    "video_frames_repeated": ("Frames repeated to give the videos a constant rate and start them with their sound.", "count"),
    "video_frames_dropped": ("Frames left out for the same reasons, or to reach video.fps.", "count"),
    "n_tone_mapped_videos": ("Videos recorded in high dynamic range and tone-mapped to standard range.", "count"),
}
_VIDEOS_SAME = "Empty only in segments, which do not repeat it: the videos are the same throughout the recording."
_NO_COUNTS = (
    "Empty in segments, which do not repeat it, with video.normalise off, for a recording without video, and where FFmpeg "
    "reported no frame counts for one of its videos."
)
_VIDEO_MISSING = {
    "n_videos": f"{_VIDEOS_SAME} 0 means the recording has no video file.",
    "n_variable_rate_videos": f"{_VIDEOS_SAME} 0 means every video has a constant frame rate.",
    "video_frames_repeated": f"{_NO_COUNTS} 0 means no frame was repeated.",
    "video_frames_dropped": f"{_NO_COUNTS} 0 means no frame was left out.",
    "n_tone_mapped_videos": (
        f"{_VIDEOS_SAME} 0 means no video was tone-mapped: none is in high dynamic range, video.normalise is off, or this "
        "FFmpeg has no zscale filter."
    ),
}
_INTERLACED = {"tt", "bb", "tb", "bt"}


@register_extractor
class VideoPrepExtractor(Extractor):
    """Each video re-encoded once, so every video step reads the same frames on the same clock."""

    name = "prep.video"
    version = "0.2.0"
    scale = Scale.RECORDING
    group = "prep"
    phase = Phase.PREP
    config_sections = ("video",)
    resource_profile = "light_short"
    cached = False                      # whole videos; only a changed setting remakes them

    @classmethod
    def wanted_by_default(cls, config) -> bool:
        return False                    # the steps that read video pull it in

    def check_available(self) -> None:
        from macaw.media.probe import require_ffmpeg, require_ffprobe

        require_ffmpeg()
        require_ffprobe()

    @classmethod
    def dependencies(cls, config) -> tuple[str, ...]:
        # where stretches cut out lie on each video's own clock comes from prep.media's offsets
        return cls.requires + ((MediaPrepExtractor.name,) if config.segment.cut_marks else ())

    def inputs_for(self, recording: Recording) -> list[Path]:
        return sorted(item.path for item in recording.media if item.kind == "video")

    def extra_key(self, recording: Recording) -> str:
        black = self.black(recording)
        return json.dumps({name: [[round(a, 3), round(b, 3)] for a, b in spans] for name, spans in sorted(black.items())}) if black else ""

    def black(self, recording: Recording) -> dict[str, list[list[float]]]:
        """Per video, the stretches cut out on its own clock, where its copy shows black; empty without any."""
        if not self.config.segment.cut_marks or not prep_info_path(self.config, recording.recording_id).is_file():
            return {}
        prep = load_prep(self.config, recording.recording_id)
        return {
            entry["name"]: [[(a - entry["offset_s"]) / entry["clock_scale"], (b - entry["offset_s"]) / entry["clock_scale"]] for a, b in prep.cuts]
            for entry in prep.media if entry["kind"] == "video" and prep.cuts
        }

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        entries, warnings = [], []
        black = self.black(recording)
        if black and not self.config.video.normalise:
            raise ConfigError(
                f"{recording.recording_id}: the stretches segment.cut_marks names are made black in the prepared copies of the "
                "videos, and video.normalise is off, so the video steps would read them; turn video.normalise on"
            )
        for item in sorted((item for item in recording.media if item.kind == "video"), key=lambda item: item.name):
            entry = self._prepare(item, workspace, black.get(item.name, []))
            entries.append(entry)
            warnings += self._notes(recording, item, entry)
        info_path = workspace / VIDEO_INFO_NAME
        info_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        artifacts = {VIDEO_INFO_NAME: info_path, **{entry["file"]: workspace / entry["file"] for entry in entries if entry["file"]}}
        return ExtractorResult(rows=self._rows(recording, entries), specs=self._specs(), artifacts=artifacts, warnings=warnings)

    def _prepare(self, item, workspace: Path, black: list[list[float]] | None = None) -> dict:
        cfg = self.config.video
        info = probe(item.path)
        if not info.video_streams():
            raise UnreadableMediaError(f"{item.path}: no video stream")
        stream = info.video_streams()[0]
        rate = frame_rate(stream)
        if rate is None:
            raise UnreadableMediaError(f"{item.path}: no frame rate to count frames by")
        pictures = stream.start_s if stream.start_s is not None else info.start_s
        lead = picture_lead(info)
        target = rate if cfg.fps is None else self._target(item, rate)
        entry = {
            "name": item.name,
            "file": None,
            "fps": float(target) if cfg.normalise else stream.fps,
            "frames_start_s": 0.0 if cfg.normalise else lead,
            "first_picture_s": lead,
            "picture_s": stream.duration_s,
            "source_fps": float(rate),
            "average_fps": float(stream.average_fps) if stream.average_fps else None,
            "declared_fps": float(stream.declared_fps) if stream.declared_fps else None,
            "variable_rate": is_variable_rate(stream),
            "rotation": stream.rotation,
            "pixel_aspect": str(stream.pixel_aspect) if stream.pixel_aspect else None,
            "field_order": stream.field_order,
            "transfer": stream.color_transfer,
            "tone_mapped": False,
            "codec": stream.codec_name,
            "size": [stream.width, stream.height],
            "prepared_size": None,
            "frames_repeated": None,
            "frames_dropped": None,
            "black": black or [],
        }
        if cfg.normalise:
            name = f"{item.name}.mp4"
            tone_map = stream.color_transfer in HDR_TRANSFERS and has_filter("zscale")
            counts = normalise_video(
                item.path, workspace / name, fps=target, start_s=pictures - lead, quality=cfg.quality, encoder=cfg.encoder,
                tone_map=stream if tone_map else None, black=black,
            )
            prepared = probe(workspace / name).video_streams()[0]
            entry.update(file=name, prepared_size=[prepared.width, prepared.height], tone_mapped=tone_map)
            if counts is not None:
                entry.update(frames_repeated=counts[0], frames_dropped=counts[1])
        return entry

    def _target(self, item, rate: Fraction) -> Fraction:
        wanted = Fraction(self.config.video.fps).limit_denominator(1001)
        step = rate / wanted
        every = round(step)
        if every < 1 or abs(step - every) > Fraction(1, 1000) * every:
            choices = ", ".join(f"{float(rate / k):g}" for k in range(1, 5))
            raise ConfigError(
                f"{item.name} runs at {float(rate):g} fps, which video.fps {float(wanted):g} does not divide by a whole "
                f"number, so frames would be kept unevenly; rates this file can take: {choices}"
            )
        return rate / every

    def _notes(self, recording: Recording, item, entry: dict) -> list[QCWarning]:
        fixed = entry["file"] is not None
        notes: list[QCWarning] = []

        def note(check: str, message: str, severity: str | None = None) -> None:
            notes.append(
                QCWarning(
                    check=check, recording_id=recording.recording_id, subject_id=item.subject_id,
                    severity=severity or ("info" if fixed else "warn"), message=f"{item.name}: {message}",
                )
            )

        if entry["variable_rate"]:
            rates = f"variable frame rate (on average {entry['average_fps']:.3g} fps, stated {entry['declared_fps']:g})"
            note("video_variable_rate", f"{rates}; made constant at {entry['fps']:g} fps" if fixed else (
                f"{rates}; frame times are counted at the average rate and drift from the sound where the rate changed. "
                "video.normalise makes it constant"
            ))
        if entry["rotation"] % 360:
            turn = abs(entry["rotation"])
            note("video_rotated", f"turned {turn:g} degrees upright, as the file asks players to" if fixed else (
                f"asks players to turn it {turn:g} degrees, which some tools do and some do not, so regions and positions "
                "may not match the picture. video.normalise turns it upright"
            ))
        if entry["field_order"] in _INTERLACED:
            note("video_interlaced", f"interlaced ({entry['field_order']}), deinterlaced" if fixed else (
                f"interlaced ({entry['field_order']}); the comb between its two fields disturbs face and body detection "
                "and frame differences. video.normalise deinterlaces it"
            ))
        if entry["pixel_aspect"] not in (None, "1"):
            shape = f"pixels {entry['pixel_aspect']} as wide as they are tall"
            note("video_pixel_shape", (
                f"{shape}, stretched to square ({'x'.join(map(str, entry['size']))} to {'x'.join(map(str, entry['prepared_size']))})"
            ) if fixed else f"{shape}: distances across and down the picture are on different scales. video.normalise makes them square")
        if entry["transfer"] in HDR_TRANSFERS:
            hdr = f"high dynamic range ({HDR_TRANSFERS[entry['transfer']]})"
            if entry["tone_mapped"]:
                note("video_hdr", f"{hdr}, tone-mapped to standard range (BT.709)")
            elif fixed:
                note("video_hdr", (
                    f"{hdr}, but this FFmpeg has no zscale filter, so the copy keeps its values and looks washed out to "
                    "every video step; use an FFmpeg built with libzimg"
                ), "warn")
            else:
                note("video_hdr", f"{hdr}: video steps read it washed out. video.normalise tone-maps it to standard range")
        lead = entry["first_picture_s"]
        if abs(lead) >= 0.5 / entry["source_fps"]:
            if not fixed:
                note("video_start", f"its pictures start {lead:+.3f} s from its sound; frame times allow for it", "info")
            elif lead > 0:
                note("video_start", f"its pictures start {lead:.3f} s after its sound; the first is repeated so frame 0 is the sound's first instant")
            else:
                note("video_start", f"its pictures start {-lead:.3f} s before its sound; those frames were left out so frame 0 is the sound's first instant")
        if fixed and not math.isclose(entry["fps"], entry["source_fps"]):
            note("video_rate_changed", f"one frame in {round(entry['source_fps'] / entry['fps'])} kept, {entry['source_fps']:g} to {entry['fps']:g} fps (video.fps)")
        return notes

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        # its rows describe the files, which are the same in every segment
        return empty_frame(LONG_TABLE_SCHEMA)

    def _rows(self, recording: Recording, entries: list[dict]) -> pd.DataFrame:
        def total(key: str) -> float:
            values = [entry[key] for entry in entries]
            return float(sum(values)) if values and None not in values else float("nan")

        values = pd.DataFrame(
            {
                "t_start": [0.0],
                "n_videos": [float(len(entries))],
                "n_variable_rate_videos": [float(sum(entry["variable_rate"] for entry in entries))],
                "video_frames_repeated": [total("frames_repeated")],
                "video_frames_dropped": [total("frames_dropped")],
                "n_tone_mapped_videos": [float(sum(entry.get("tone_mapped", False) for entry in entries))],
            }
        )
        return build_long_rows(
            values=values, recording_id=recording.recording_id, source=self.name, scale=Scale.RECORDING,
            entities=recording.entities(),
        )

    def _specs(self) -> list[FeatureSpec]:
        cfg = self.config.video
        return [
            FeatureSpec(
                name=name, description=description, unit=unit, scale=Scale.RECORDING, group=self.group,
                extractor=self.name, extractor_version=self.version, validation="none",
                missing=_VIDEO_MISSING.get(name, _VIDEOS_SAME),
                params={"normalise": cfg.normalise, "fps": cfg.fps, "quality": cfg.quality, "encoder": cfg.encoder},
            )
            for name, (description, unit) in _VIDEO_SPECS.items()
        ]


def _media_entry(item) -> dict:
    return {
        "path": str(item.path),
        "name": item.name,
        "device": item.device,
        "kind": item.kind,
        "subject_id": item.subject_id,
        "duration_s": item.duration_s,
        "sample_rate": item.sample_rate,
        "fps": item.fps,
        "offset_s": item.offset_s,
        "clock_scale": item.clock_scale,
        "drift_ppm": item.drift_ppm,
        "offset_confidence": item.offset_confidence,
    }
