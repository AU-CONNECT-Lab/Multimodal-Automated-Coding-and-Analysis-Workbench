from __future__ import annotations

import copy
from dataclasses import replace
import json
import math
from pathlib import Path

import pandas as pd

from macaw.exceptions import ConfigError, InputNotFoundError, MacawError, UnreadableMediaError
from macaw.extractors import get_backend, register_extractor
from macaw.extractors.base import PERSON, SOFTWARE, Backend, Extractor, ExtractorResult, Gate, Pending, QCWarning
from macaw.extractors.prep import MediaPrepExtractor, SourceVideo, VideoPrepExtractor, apply_prep_timing, cuts_of, load_prep, load_video_prep
from macaw.extractors.video.pose.backends import BACKEND_GROUP, BACKEND_KEYPOINT_SCHEMA, named_backend, resolve_backend
from macaw.extractors.video.pose.kept_naming import SLACK_S, Kept, kept_namings
from macaw.extractors.video.pose.look_names import answer_key, named_by_look
from macaw.extractors.video.pose.track_repair import (
    Click,
    PeopleChoice,
    detect_swaps,
    in_areas,
    most_in_view,
    named_by_clicks,
    rejoined,
    repair_tracks,
    several_people,
    subject_column,
    suggested_people,
    track_quality,
)
from macaw.extractors.video.pose.voice_motion import bin_edges, head_motion, speech_activity
from macaw.project.cuts import FRAMES_NOT_COUNTED, by_piece, frames_cut
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.names import read_names
from macaw.project.recording import MediaFile, Recording, build_recording
from macaw.store.keypoints import read_keypoints
from macaw.store.longtable import build_long_rows, concat_long_tables, read_long_table
from macaw.store.schema import BODY_MODEL_SCHEMA, KEYPOINT_SCHEMA, Scale, coerce_frame, empty_frame

# A track this broken is worth telling the user about rather than quietly averaging over.
_LOW_CONTINUITY = 0.8
_LOW_DETECTION_RATE = 0.5

_SPECS = {
    "detection_rate": (
        "Of the frames in which anyone was found on the camera this person's body is measured from, the share with this person.", None,
    ),
    "mean_confidence": ("Mean keypoint confidence over detected frames.", None),
    "missing_fraction": ("Standard joints without a usable coordinate.", None),
    "track_continuity": ("Frames seen over frames spanned by the track.", None),
    "n_track_swaps": ("Identity crossovers detected between tracks.", "count"),
}
_MISSING = {
    "detection_rate": (
        "Empty for a person not named on any camera in the span, and where the camera their body is measured from found nobody "
        "at all. 0 means that camera found people but never this person."
    ),
    "missing_fraction": (
        "Empty for a person not named on any camera in the span, or never detected on the camera their body is measured from. "
        "0 means every standard joint had a usable coordinate in every frame they were detected in."
    ),
    "n_track_swaps": (
        "Empty where nobody was detected in the span. 0 means no crossover was found, which is also the count with "
        "pose.track_repair off and on a camera the setup reads for one person alone."
    ),
    "person": "Empty for a person not named on any camera in the span, or never detected on the camera their body is measured from.",
}


def read_owner_file(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def inside_frame(keypoints: pd.DataFrame, frame_size: tuple[int, int] | None) -> pd.DataFrame:
    """A point outside the picture was guessed, not seen: it becomes missing, whatever the backend."""
    if frame_size is None:
        return keypoints
    width, height = frame_size
    x, y = keypoints["x"], keypoints["y"]
    outside = (x < 0) | (x > width) | (y < 0) | (y > height)
    if not outside.any():
        return keypoints
    out = keypoints.copy()
    out.loc[outside, ["x", "y", "z"]] = float("nan")
    return out


def _warning(check: str, recording: Recording, subject_id, severity: str, message: str) -> QCWarning:
    return QCWarning(
        check=check, recording_id=recording.recording_id, subject_id=subject_id, severity=severity, message=message
    )


def moment_of(item: MediaFile, video: dict | None, t: float) -> float:
    """Where recording time t falls on a camera's file, from its first picture, as clicks are given."""
    first = video["first_picture_s"] if video else 0.0
    start = video["frames_start_s"] if video else 0.0
    return (t - item.offset_s) / item.clock_scale - first + start


def analysed_part(config, recording_id: str, camera: str) -> tuple[float, float] | None:
    """The analysed part of a camera's file, from its first picture; None before prep.media has run."""
    recording = build_recording(recording_id, config)
    try:
        prep = apply_prep_timing(config, recording)
    except MacawError:
        return None
    item = recording.media_named(camera)
    video = load_video_prep(config, recording_id).get(camera)
    start, end = prep.t_origin_s, prep.t_origin_s + prep.duration_s
    return round(moment_of(item, video, start), 2), round(moment_of(item, video, end), 2)


def ignored_areas(config, camera: str, video: dict | None) -> list[tuple[float, float, float, float]]:
    """The parts of a camera's picture the setup says to ignore, in the pixels the keypoints are in."""
    areas = config.setup.ignore.get(camera)
    if not areas or not video:
        return []
    width, height = video.get("prepared_size") or video["size"]
    return [(left * width, top * height, right * width, bottom * height) for left, top, right, bottom in areas]


def camera_people(item) -> list[str]:
    """Everyone a camera is read for, as the setup says."""
    return sorted(set().union(*item.uses.values())) if item.uses else []


def measured_views(keypoints: pd.DataFrame, recording: Recording) -> dict[str, str]:
    """person -> the camera their body is measured on: the one the setup reads it from, else the first they were named on."""
    views = {person: item.name for person, item in recording.views("body").items()}
    order = [item.name for item in recording.cameras()]
    named = keypoints[keypoints["subject_id"].notna()]
    for (subject, video), _ in sorted(named.groupby(["subject_id", "video"], observed=True), key=lambda entry: order.index(entry[0][1]) if entry[0][1] in order else len(order)):
        views.setdefault(str(subject), str(video))
    return views


BOX_SCORE = "box_score"
# name: (description, scale, missing); written only for a backend that scores its boxes
_BOX_SPECS = {
    BOX_SCORE: (
        "How sure the pose backend was that the box it drew around subject_id holds a person, 0 to 1, on the camera their body "
        "is measured from.",
        Scale.FRAME,
        "Empty in frames where subject_id was not detected on the camera their body is measured from.",
    ),
    "mean_box_score": (
        "Mean of box_score over the frames subject_id was detected in on the camera their body is measured from.",
        Scale.RECORDING,
        "Empty for a person never detected on the camera their body is measured from.",
    ),
}
_BOX_COLUMNS = ["subject_id", "video", "t", BOX_SCORE]


def person_boxes(detections_path: Path, keypoints: pd.DataFrame, recording: Recording) -> pd.DataFrame:
    """Each named person's box score frame by frame on the camera their body is measured on, the surer box where two were joined."""
    raw = pd.read_parquet(detections_path, columns=["video", "frame", "track_id", BOX_SCORE])
    raw = raw.dropna(subset=["track_id", BOX_SCORE]).drop_duplicates(["video", "frame", "track_id"])
    named = keypoints.dropna(subset=["subject_id", "track_id"])
    if raw.empty or named.empty:
        return pd.DataFrame(columns=_BOX_COLUMNS)
    views = measured_views(keypoints, recording)
    named = named[["subject_id", "video", "frame", "track_id", "t"]].drop_duplicates(["subject_id", "video", "frame", "track_id"])
    named = named[named["video"].astype(str) == named["subject_id"].astype(str).map(views)]
    raw = raw.astype({"video": str, "frame": "int64", "track_id": "int64"})
    named = named.astype({"subject_id": str, "video": str, "frame": "int64", "track_id": "int64"})
    joined = named.merge(raw, on=["video", "frame", "track_id"])
    boxes = joined.groupby(["subject_id", "video", "frame"], sort=True).agg(t=("t", "first"), box_score=(BOX_SCORE, "max"))
    return boxes.reset_index()[_BOX_COLUMNS]


def _frames_between(item, start: float, end: float) -> int:
    """The frames of one video from start to end on the recording clock, both ends included, up to the video's own end."""
    fps = item.fps or 0.0
    last = math.floor((end - item.offset_s) * fps)
    if item.span_s is not None:
        last = min(last, math.floor(item.span_s * fps + 1e-9) - 1)
    return max(last - max(math.ceil((start - item.offset_s) * fps), 0) + 1, 0)


def _videos_with_frames(sources, start: float, end: float) -> int:
    return sum(1 for item in sources if item.fps and _frames_between(item, start, end) > 0)


DETECTIONS_NAME = "detections.parquet"
BODY_DETECTIONS_NAME = "body_model.parquet"
LOOK_NAME = "look_names.json"
LOOKER = "the picture-reading model"
SWAPS_NAME = "swaps.json"
IGNORED_NAME = "ignored.json"
BACKEND_NAME = "backend.json"

_DETECT_SPECS = {
    "n_videos_read": ("Videos with frames in the span, which the pose backend was run on.", "count"),
    "frames_with_anyone": (f"Frames in which the backend found anyone, over frames processed. {FRAMES_NOT_COUNTED}", None),
}
_DETECT_MISSING = {
    "n_videos_read": "Never empty. 0 means no camera recorded in the span.",
    "frames_with_anyone": (
        "Empty for a span in which no camera recorded, as one before every camera started or after every camera stopped. 0 means "
        "the backend found nobody in any frame of the span."
    ),
}


def load_detections(config, recording_id: str, framed: bool = False) -> tuple[pd.DataFrame, dict]:
    """pose.detect's people with the points below pose.min_confidence or outside the picture made missing; framed keeps each
    point inside the picture beside them, uncut, for a person's own cut once named."""
    directory = layout_for(config, create=False).artifacts_dir(recording_id, PoseDetectExtractor.name)
    path = directory / DETECTIONS_NAME
    if not path.is_file():
        raise InputNotFoundError(f"{recording_id}: no pose detections at {path}; run pose.detect first")
    backend = json.loads((directory / BACKEND_NAME).read_text(encoding="utf-8"))
    return seen_points(pd.read_parquet(path), config.pose.min_confidence, backend.get("frame_sizes", {}), framed=framed), backend


FRAMED = ["framed_x", "framed_y"]
# fewer unsure points than this say nothing about whether the backend clears them
CLEARED_MIN_POINTS = 100


def seen_points(detections: pd.DataFrame, min_confidence: float, frame_sizes: dict, framed: bool = False) -> pd.DataFrame:
    """A point below min_confidence was not seen; nor was one outside its video's picture."""
    out = detections.drop(columns=["box_score"], errors="ignore").copy()
    pieces = [
        inside_frame(group, tuple(frame_sizes[str(video)]) if str(video) in frame_sizes else None)
        for video, group in out.groupby("video", sort=False, observed=True)
    ] if "video" in out and not out.empty else [out]
    out = pd.concat(pieces).sort_index() if pieces else out
    if framed:
        out[FRAMED] = out[["x", "y"]].to_numpy()
    unsure = ~(out["confidence"] >= min_confidence).fillna(False).to_numpy(dtype=bool)
    out.loc[unsure, ["x", "y"]] = float("nan")
    return out


def cleared_below_half(detections: pd.DataFrame, cut: float) -> bool:
    """Whether every point from the cut up to 0.5 came without a place, so that the backend, not the cut, decided."""
    if cut >= 0.5:
        return False
    place = detections[FRAMED[0]] if FRAMED[0] in detections else detections["x"]
    band = place[(detections["confidence"] >= cut) & (detections["confidence"] < 0.5)]
    return len(band) >= CLEARED_MIN_POINTS and bool(band.isna().all())


def own_cuts(keypoints: pd.DataFrame, recording: Recording, by_role: dict[str, float]) -> pd.DataFrame:
    """Each named person whose role has a cut of its own keeps the points inside the picture from that confidence on."""
    out = keypoints.copy()
    for subject in recording.subjects:
        if subject.role not in by_role:
            continue
        mine = (out["subject_id"] == subject.subject_id).fillna(False).to_numpy(dtype=bool)
        sure = mine & (out["confidence"] >= by_role[subject.role]).fillna(False).to_numpy(dtype=bool)
        out.loc[mine, ["x", "y"]] = float("nan")
        out.loc[sure, ["x", "y"]] = out.loc[sure, FRAMED].to_numpy()
    return out.drop(columns=FRAMED, errors="ignore")


@register_extractor
class PoseDetectExtractor(Extractor):
    """Who the backend sees in each frame, before anyone is named, so naming people again does
    not run the model again."""

    name = "pose.detect"
    version = "0.2.0"
    scale = Scale.FRAME
    group = "pose"
    config_sections = (
        "pose.backend", "pose.model", "pose.device", "pose.input_size", "setup.cameras",
        "segment", "video",
    )
    requires = (MediaPrepExtractor.name, VideoPrepExtractor.name)
    resource_profile = "gpu_standard"

    def backend(self):
        return resolve_backend(self.config.pose.backend)

    def backend_info(self) -> tuple[str | None, str | None]:
        backend = self.backend()
        return (backend.name, backend.version)

    def backends(self) -> list[Backend]:
        return [named_backend(self.config.pose.backend)]

    def check_available(self) -> None:
        backend = self.backend()
        backend.check_available()
        backend.check_model(self.config.pose.model)

    def inputs_for(self, recording: Recording) -> list[Path]:
        """The offset table moves every frame on the recording clock, so it is an input too."""
        paths = sorted(item.path for item in recording.cameras())
        offsets = layout_for(self.config, create=False).offset_table_path(recording.recording_id)
        return paths + ([offsets] if offsets.is_file() else [])

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        cfg = self.config.pose
        if not recording.cameras():
            raise UnreadableMediaError(f"{recording.recording_id}: the setup reads no camera here for anyone's body, face or gaze")

        backend = self.backend()
        prep = apply_prep_timing(self.config, recording)
        copies = load_video_prep(self.config, recording.recording_id)
        start, end = prep.t_origin_s, prep.t_origin_s + prep.duration_s
        warnings: list[QCWarning] = []
        sources = recording.cameras()

        pieces: list[pd.DataFrame] = []
        bodies: list[pd.DataFrame] = []
        frame_sizes: dict[str, list[int]] = {}
        n_processed = n_with_anyone = 0
        for item in sources:
            fps = item.fps or 0.0
            if fps <= 0:
                raise UnreadableMediaError(f"{item.path}: no frame rate to convert frames to time")
            # only the task window is decoded; a short task in a long recording would otherwise
            # spend most of the run on frames that are thrown away
            first = max(math.floor((start - item.offset_s) * fps), 0)
            stop = math.ceil((end - item.offset_s) * fps) + 1
            if stop <= first:
                continue
            n_processed += _frames_between(item, start, end) - frames_cut(item, start, end, prep.cuts)
            # one more than the setup expects, so that someone else coming into view is seen
            expected = max(len(camera_people(item)), 1) + 1
            frames = backend.infer(
                item.frames_path,
                device=cfg.device,
                model=cfg.model,
                max_people=expected,
                frames=(first, stop),
                input_size=cfg.input_size,
                source=SourceVideo.of(copies.get(item.name), item.path),
            )
            piece = frames.keypoints
            if frames.frame_size is not None:
                frame_sizes[item.name] = [int(side) for side in frames.frame_size]
            if frames.body_model is not None and not frames.body_model.empty:
                body = frames.body_model.assign(video=item.name, t=frames.body_model["frame"] / fps + item.offset_s)
                bodies.append(body[(body["t"] >= start) & (body["t"] <= end)])
            if piece.empty:
                continue

            # the backend counts frames from the file's own start; offset_s is what puts it on
            # the recording clock, and it is applied once, here, exactly as prep does for audio
            piece = piece.copy()
            piece["video"] = item.name
            piece["t"] = piece["frame"] / fps + item.offset_s
            piece = piece[(piece["t"] >= start) & (piece["t"] <= end)]
            if piece.empty:
                continue
            n_with_anyone += int(piece["frame"].nunique())
            pieces.append(piece)

        detections = (
            pd.concat(pieces, ignore_index=True) if pieces
            else empty_frame(BACKEND_KEYPOINT_SCHEMA).assign(video=pd.Series(dtype="string"), t=pd.Series(dtype=float))
        )
        directory = workspace / self.name
        directory.mkdir(parents=True, exist_ok=True)
        detections.to_parquet(directory / DETECTIONS_NAME, index=False)
        artifacts = {DETECTIONS_NAME: directory / DETECTIONS_NAME, BACKEND_NAME: directory / BACKEND_NAME}
        if bodies:
            pd.concat(bodies, ignore_index=True).to_parquet(directory / BODY_DETECTIONS_NAME, index=False)
            artifacts[BODY_DETECTIONS_NAME] = directory / BODY_DETECTIONS_NAME
        weights = backend.model_named(cfg.model)
        (directory / BACKEND_NAME).write_text(
            json.dumps({
                "name": backend.name, "version": backend.version, "model": weights, "joint_set": backend.joint_set,
                "frame_sizes": frame_sizes,
            }),
            encoding="utf-8",
        )
        return ExtractorResult(
            rows=self._summary(recording, _videos_with_frames(sources, start, end), n_with_anyone, n_processed, (start, end)),
            specs=[
                FeatureSpec(
                    name=name, description=description, unit=unit, scale=Scale.RECORDING, group=self.group,
                    extractor=self.name, extractor_version=self.version, backend=backend.name,
                    backend_version=backend.version, params={"model": weights} if weights else {},
                    missing=_DETECT_MISSING[name], validation="none",
                )
                for name, (description, unit) in _DETECT_SPECS.items()
            ],
            artifacts=artifacts,
            warnings=warnings,
        )

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        # who was found in which frame does not depend on the cut at pose.min_confidence
        path = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, self.name) / DETECTIONS_NAME
        if not path.is_file():
            return None
        detections = pd.read_parquet(path)
        recording = copy.deepcopy(recording)
        apply_prep_timing(self.config, recording)
        sources = recording.cameras()
        times = detections["t"].to_numpy(dtype=float)
        inside = detections[(times >= start_s) & (times <= end_s)]
        n_with_anyone = int(inside.groupby("video", observed=True)["frame"].nunique().sum()) if not inside.empty else 0
        cuts = cuts_of(self.config, recording.recording_id)
        n_processed = sum(_frames_between(item, start_s, end_s) - frames_cut(item, start_s, end_s, cuts) for item in sources if item.fps)
        return self._summary(recording, _videos_with_frames(sources, start_s, end_s), n_with_anyone, n_processed, (start_s, end_s))

    def _summary(self, recording: Recording, n_videos: int, n_with_anyone: int, n_processed: int, window) -> pd.DataFrame:
        values = {
            "t_start": [window[0]],
            "t_end": [window[1]],
            "n_videos_read": [float(n_videos)],
            "frames_with_anyone": [n_with_anyone / n_processed if n_processed else float("nan")],
        }
        return build_long_rows(
            values=pd.DataFrame(values), scale=Scale.RECORDING, recording_id=recording.recording_id,
            source=self.name, entities=recording.entities(),
        )


@register_extractor
class PoseExtractor(Extractor):
    """Names the people pose.detect found, as a person clicked them; a camera the setup reads for one person alone
    needs no click while it never sees two people at once."""

    name = "pose.keypoints"
    version = "0.13.0"
    scale = Scale.FRAME
    group = "pose"
    config_sections = ("pose", "setup.cameras", "setup.ignore")
    requires = (PoseDetectExtractor.name,)

    def check_available(self) -> None:
        return None

    def inputs_for(self, recording: Recording) -> list[Path]:
        layout = layout_for(self.config, create=False)
        named = layout.names_path(recording.recording_id)
        detections = layout.artifacts_dir(recording.recording_id, PoseDetectExtractor.name) / DETECTIONS_NAME
        inputs = [detections] + ([named] if named.is_file() else [])
        if self.config.pose.suggest_names:
            # a suggestion may be read off each person's own mic
            prep = load_prep(self.config, recording.recording_id)
            inputs += [prep.track_path(subject) for subject in sorted(prep.tracks)]
        return inputs

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        by_role = self.config.pose.min_confidence_by_role
        detections, backend = load_detections(self.config, recording.recording_id, framed=bool(by_role))
        tracks = get_backend(BACKEND_GROUP, backend["name"]).tracks
        if not tracks and not self.config.pose.track_repair:
            raise ConfigError(
                f"pose.backend {backend['name']} numbers the people afresh in every frame, so who is who needs pose.track_repair: true"
            )
        self._start_looking(recording)
        prep = apply_prep_timing(self.config, recording)
        window = (prep.t_origin_s, prep.t_origin_s + prep.duration_s)
        videos = load_video_prep(self.config, recording.recording_id)
        names = read_names(layout_for(self.config, create=False).names_path(recording.recording_id))
        warnings: list[QCWarning] = []
        cut = min([self.config.pose.min_confidence, *by_role.values()])
        if cleared_below_half(detections, cut):
            warnings.append(self._warning(recording, None, "warn", (
                f"pose.backend {backend['name']} gave no place to any point it was less than 0.5 sure of, so a cut below 0.5 "
                f"(here from {cut:g}) keeps no more points than 0.5 would; older Ultralytics versions clear such points themselves"
            )))
        owners: dict[str, dict] = {}
        pieces: list[pd.DataFrame] = []
        swaps_by_file: dict[str, list] = {}
        ignored: dict[str, dict] = {}
        cameras = [item for item in recording.cameras() if not detections[detections["video"] == item.name].empty]
        # cameras a person named first, so a suggestion elsewhere can follow the heads named there
        cameras.sort(key=lambda item: not (names.get(item.name) or item.subject_id is not None))
        for item in cameras:
            piece = detections[detections["video"] == item.name].reset_index(drop=True)
            video = videos.get(item.name)
            written = names.get(item.name, [])
            placed = [self._click(item, video, click) for click in written]
            # a click outside the analysed part has no frame to name anyone on, so it is left out rather than doubted
            reach = 0.5 / item.fps if item.fps else 0.05
            kept = [window[0] - reach <= click.t <= window[1] + reach for click in placed]
            clicks = [click for click, keep in zip(placed, kept) if keep]
            outside = [click for click, keep in zip(placed, kept) if not keep]
            part = tuple(moment_of(item, video, t) for t in window)
            if outside:
                warnings.append(self._warning(recording, None, "info", (
                    f"{item.name}: the clicks at {', '.join(sorted({f'{click.at:g}' for click in outside}, key=float))} s fall "
                    f"outside the analysed part ({part[0]:.1f} to {part[1]:.1f} s of its file) and were left out"
                )))
            away = in_areas(piece, ignored_areas(self.config, item.name, video), whole_tracks=tracks)
            if away.any():
                # they stay in the file under no name, and out of who is who
                left_out, piece = piece[away].assign(subject_id=None), piece[~away]
                tracks = sorted(int(track) for track in left_out["track_id"].unique())
                frames = int(left_out.groupby("track_id")["frame"].nunique().sum())
                ignored[item.name] = {"tracks": tracks, "frames": frames, "seconds": frames / item.fps if item.fps else None}
                warnings.append(self._warning(recording, None, "info", (
                    f"{item.name}: tracks {tracks[:5]}{f' and {len(tracks) - 5} more' if len(tracks) > 5 else ''}, in view "
                    f"{f'{frames / item.fps:.0f} s' if item.fps else f'{frames} frames'} in all, lie in a part of the picture "
                    "the setup says to ignore and were left out of who is who"
                )))
            order = piece.index
            piece, swaps, owner = self._identify(
                piece.reset_index(drop=True), item, clicks, [click for click, keep in zip(written, kept) if keep], pieces, recording,
                outside=(sorted({click.person for click in outside}), part),
            )
            if away.any():
                piece = pd.concat([piece.set_axis(order), left_out]).sort_index().reset_index(drop=True)
            swaps_by_file[item.name] = swaps
            if owner is not None:
                owners[item.name] = owner
                if owner["doubt"]:
                    warnings.append(self._owner_warning(recording, item.name, owner))
            pieces.append(piece)

        if not pieces:
            warnings.append(
                self._warning(recording, None, "fail", "no person was detected in any video")
            )
            return ExtractorResult(
                rows=concat_long_tables([]),
                specs=self._specs(backend),
                keypoints=empty_frame(KEYPOINT_SCHEMA),
                warnings=warnings,
            )

        keypoints = own_cuts(pd.concat(pieces, ignore_index=True), recording, by_role)
        keypoints["recording_id"] = recording.recording_id
        keypoints["source"] = self.name
        keypoints = coerce_frame(keypoints, KEYPOINT_SCHEMA, "keypoints")

        artifacts = {**self._write_swaps(workspace, swaps_by_file), **self._write_looks(workspace), **self._write_ignored(workspace, ignored)}
        if owners:
            artifacts["owners"] = self._write_json(workspace, "owners.json", owners)
        detections_path = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, PoseDetectExtractor.name) / DETECTIONS_NAME
        boxes = person_boxes(detections_path, keypoints, recording)
        rows = concat_long_tables([self._rows(recording, keypoints, swaps_by_file, warnings, boxes, prep.cuts), self._box_rows(recording, boxes)])
        return ExtractorResult(
            rows=rows,
            specs=self._specs(backend, boxed=not boxes.empty),
            keypoints=keypoints,
            body_model=self._named_bodies(recording, keypoints),
            artifacts=artifacts,
            warnings=warnings,
        )

    def _named_bodies(self, recording: Recording, keypoints: pd.DataFrame) -> pd.DataFrame | None:
        """A backend's body model rows under the names its people were given in the same frames."""
        path = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, PoseDetectExtractor.name) / BODY_DETECTIONS_NAME
        if not path.is_file():
            return None
        named = keypoints.loc[keypoints["subject_id"].notna(), ["video", "frame", "track_id", "subject_id"]].drop_duplicates()
        bodies = pd.read_parquet(path).merge(named, on=["video", "frame", "track_id"])
        bodies = bodies.drop(columns="track_id").assign(recording_id=recording.recording_id, source=self.name)
        return coerce_frame(bodies, BODY_MODEL_SCHEMA, "body model")

    @staticmethod
    def _click(item, video: dict | None, click: dict) -> Click:
        """A click at a moment of the camera's file, from its first picture, on a share of its picture's width and
        height, placed on the recording clock and in the pixels the keypoints are in."""
        first = video["first_picture_s"] if video else 0.0
        start = video["frames_start_s"] if video else 0.0
        width, height = (video.get("prepared_size") or video["size"]) if video else (1.0, 1.0)
        return Click(
            person=click["person"], at=float(click["at"]), t=item.offset_s + (float(click["at"]) + first - start) * item.clock_scale,
            x=float(click["x"]) * width, y=float(click["y"]) * height,
        )

    def _identify(
        self, piece: pd.DataFrame, item, clicks: list[Click], written: list[dict], named: list[pd.DataFrame], recording: Recording,
        outside: tuple[list[str], tuple[float, float]] = ([], (0.0, 0.0)),
    ):
        """Attach subject_id. The stored track_id stays the backend's raw numbering, so a
        disputed assignment can still be traced back to what the model actually returned."""
        alone = item.subject_id
        if alone is not None and not clicks and not several_people(piece):
            piece["subject_id"] = alone
            return piece, [], None

        swaps: list = []
        how = ""
        identified = piece
        left_out, part = outside
        within = f" within its analysed part, {part[0]:.1f} to {part[1]:.1f} s of its file" if left_out else ""
        if self.config.pose.track_repair and (alone is None or several_people(piece)):
            swaps = detect_swaps(piece, max_gap_s=self.config.pose.track_repair_max_gap_s)
            identified = repair_tracks(piece, swaps)
        if clicks:
            period = 1.0 / item.fps if item.fps else 0.1
            choice = named_by_clicks(identified, clicks, period)
            missing = [person for person in camera_people(item) if person not in choice.people]
            doubts = [choice.doubt] if choice.doubt else []
            if missing:
                doubts.append(f"{', '.join(missing)} {'was' if len(missing) == 1 else 'were'} not clicked on {item.name}{within}")
            choice.doubt = "; ".join(doubts) or None
        elif self.config.pose.suggest_names and alone is not None:
            choice, how = most_in_view(identified, alone), "for being most in view"
        elif self.config.pose.suggest_names:
            choice, how = self._suggest(identified, item, named, recording)
        elif alone is not None:
            choice = PeopleChoice(people={}, doubt=(
                f"more than one person is in view at once on {item.name}, which the setup reads for {alone} alone: "
                f"click {alone} on a frame of it{within}"
            ))
        else:
            choice = PeopleChoice(people={}, doubt=(
                f"every click on {item.name} falls outside its analysed part: click each person at a moment from {part[0]:.1f} to {part[1]:.1f} s of its file"
                if left_out else f"nobody has said who is who on {item.name} yet: click each person on a frame of it"
            ))

        back = {subject: found for subject, tracks in choice.people.items() if (found := rejoined(identified, tracks))}
        self._doubt_returns(choice, back)
        piece["subject_id"] = subject_column(identified, choice.people).to_numpy()
        by = {click["person"]: f"{click.get('by', '')} (clicked at {float(click['at']):g} s)".strip() for click in written}
        owner = {
            "people": choice.people,
            "chosen_by": {subject: by.get(subject, f"suggested {how}") for subject in choice.people},
            "doubt": choice.doubt,
            "spans": choice.spans or [],
            "back_in_view": back,
            **({"basis": choice.basis} if choice.basis else {}),
        }
        return piece, swaps, owner

    def _doubt_returns(self, choice: PeopleChoice, back: dict[str, list[dict]]) -> None:
        """Someone back after a long while unseen was taken as the same person by place alone, for a person to check."""
        limit = self.config.pose.rejoin_review_s
        late = {subject: [part for part in parts if part["unseen_s"] > limit] for subject, parts in back.items()}
        late = {subject: parts for subject, parts in late.items() if parts}
        if not late:
            return
        said = "; ".join(
            f"{subject} is taken to be back by place after {parts[0]['unseen_s']:.0f} s unseen"
            + (f" ({len(parts)} times)" if len(parts) > 1 else "")
            for subject, parts in late.items()
        )
        choice.doubt = "; ".join(filter(None, [choice.doubt, f"{said}: check it is still them"]))
        choice.spans = sorted([*(choice.spans or []), *((part["from_s"], part["to_s"]) for parts in late.values() for part in parts)])

    def _suggest(self, identified: pd.DataFrame, item, named: list[pd.DataFrame], recording: Recording) -> tuple[PeopleChoice, str]:
        """Who is who on a camera read for several people, from the first evidence there is: head motion where they are
        named, their own microphones, then the picture-reading model where qc.look.people describes them."""
        people = camera_people(item)
        references, voices, edges = self._evidence(named, people, recording)
        if references is None and voices is None and self._describes(people):
            return self._looked(identified, people, item), f"by {LOOKER}"
        how = "by head motion where they are named" if references else "by their own microphone"
        return suggested_people(identified, people, references=references, voices=voices, edges=edges), how

    def _describes(self, people: list[str]) -> bool:
        look = self.config.qc.look
        return bool(look.model) and all(person in look.people for person in people)

    def _looked(self, identified: pd.DataFrame, people: list[str], item) -> PeopleChoice:
        from macaw.qc.look import backend_for, parsed_answer, question
        from macaw.qc.overlay import read_frames

        look, state = self.config.qc.look, self._look_state
        described = {person: look.people[person] for person in people}
        if state.get("backend") is None:
            try:
                state["backend"] = backend_for(look)
                state["model"] = state["backend"].model_version()
            except MacawError as error:
                return PeopleChoice(people={}, doubt=f"{LOOKER} could not be asked ({error}); click the people on a frame")

        def ask(picture: bytes) -> dict | None:
            key = answer_key(picture, state["model"], described)
            if key not in state["answers"]:
                reply = state["backend"].complete(question(described), "Check this person.", seed=0, images=[picture])
                state["answers"][key] = parsed_answer(reply.text)
            state["used"].add(key)
            return state["answers"][key]

        choice, record = named_by_look(
            identified, people, lambda frames: read_frames(item.frames_path, frames), ask, LOOKER, concurrency=look.concurrency,
        )
        state["cameras"][item.name] = record
        return choice

    def _start_looking(self, recording: Recording) -> None:
        """Answers kept from the last run are used again for the same picture, model and descriptions."""
        earlier = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, self.name) / LOOK_NAME
        kept = json.loads(earlier.read_text(encoding="utf-8")).get("answers", {}) if earlier.is_file() else {}
        self._look_state = {"answers": kept, "used": set(), "cameras": {}}

    def _write_looks(self, workspace: Path) -> dict[str, Path]:
        state = self._look_state
        if not state["cameras"]:
            return {}
        look = self.config.qc.look
        payload = {
            "model": state.get("model"), "provider": look.provider, "described": look.people, "cameras": state["cameras"],
            "answers": {key: value for key, value in state["answers"].items() if key in state["used"]},
        }
        return {LOOK_NAME: self._write_json(workspace, LOOK_NAME, payload)}

    def extra_key(self, recording: Recording) -> str:
        if not self.config.pose.suggest_names:
            return ""
        look = self.config.qc.look
        return json.dumps([look.provider, look.model, look.people], sort_keys=True)

    def _evidence(self, named: list[pd.DataFrame], people: list[str], recording: Recording):
        """(references, voices, edges) to suggest who is who from: each person's head motion on the first camera
        they were named on when everyone sought is named somewhere, else their talking on their own mic."""
        prep = load_prep(self.config, recording.recording_id)
        edges = bin_edges(prep.t_origin_s, prep.t_origin_s + prep.duration_s)
        first: dict[str, pd.DataFrame] = {}
        for piece in named:
            for subject, group in piece[piece["subject_id"].notna()].groupby("subject_id"):
                first.setdefault(str(subject), group)
        if people and all(person in first for person in people):
            return {person: head_motion(first[person], edges) for person in people}, None, edges
        tracks = {person: prep.track_path(person) for person in people if person in prep.tracks}
        if tracks:
            return None, speech_activity(tracks, prep.t_origin_s, edges, prep.cuts), edges
        return None, None, None

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        layout = layout_for(self.config, create=False)
        path = layout.keypoints_path(recording.recording_id) / f"{self.name}.parquet"
        if not path.is_file():
            return None
        keypoints = read_keypoints(path, t_range=(start_s, end_s))
        if keypoints.empty:
            return concat_long_tables([])
        saved = layout.artifacts_dir(recording.recording_id, self.name) / SWAPS_NAME
        events = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
        swaps = {name: [event for event in found if start_s <= event["t"] < end_s] for name, found in events.items()}
        return self._rows(recording, keypoints, swaps, [], self._saved_boxes(recording, start_s, end_s), cuts_of(self.config, recording.recording_id))

    def _saved_boxes(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame:
        path = layout_for(self.config, create=False).long_table_path(recording.recording_id) / f"{self.name}.parquet"
        if not path.is_file():
            return pd.DataFrame(columns=_BOX_COLUMNS)
        saved = read_long_table(path)
        saved = saved[(saved["feature"].astype(str) == BOX_SCORE) & (saved["t_start"] >= start_s) & (saved["t_start"] < end_s)]
        return pd.DataFrame({"subject_id": saved["subject_id"].astype(str), "video": saved["camera"].astype(str),
                             "t": saved["t_start"].to_numpy(dtype=float), BOX_SCORE: saved["value"].to_numpy(dtype=float)})

    def _box_rows(self, recording: Recording, boxes: pd.DataFrame) -> pd.DataFrame:
        common = dict(recording_id=recording.recording_id, source=self.name, entities=recording.entities(), scale=Scale.FRAME)
        return concat_long_tables([
            build_long_rows(values=pd.DataFrame({"t_start": own["t"].to_numpy(dtype=float), BOX_SCORE: own[BOX_SCORE].to_numpy(dtype=float)}),
                            subject_id=str(subject_id), camera=str(video), **common)
            for (subject_id, video), own in boxes.groupby(["subject_id", "video"], sort=True)
        ])

    def segment_warnings(self, recording: Recording, segment) -> list[QCWarning]:
        path = layout_for(self.config, create=False).keypoints_path(recording.recording_id) / f"{self.name}.parquet"
        if not path.is_file():
            return []
        keypoints = read_keypoints(path, t_range=(segment.start_s, segment.end_s))
        where = f" in segment {segment.name}"
        warnings: list[QCWarning] = []
        seen = set()
        if not keypoints.empty:
            for subject_id, detection_rate, quality in self._people(recording, keypoints, cuts_of(self.config, recording.recording_id)):
                seen.add(subject_id)
                self._quality_warnings(recording, subject_id, detection_rate, quality, warnings, where)
        for person in sorted(set(recording.views("body")) - seen):
            warnings.append(self._warning(recording, person, "warn", f"not detected at all{where}"))
        return [replace(warning, t_start=segment.start_s, t_end=segment.end_s) for warning in warnings]

    def _owner_warning(self, recording: Recording, file_name: str, owner: dict) -> QCWarning:
        spans = ", ".join(f"{start:.1f}-{end:.1f} s" for start, end in owner["spans"][:5])
        where = f" (look at {spans})" if spans else ""
        subject = next(iter(owner["people"])) if len(owner["people"]) == 1 else None
        return self._warning(recording, subject, "warn", f"{file_name}: {owner['doubt']}{where}")

    def _write_ignored(self, workspace: Path, ignored: dict[str, dict]) -> dict[str, Path]:
        """What was left out for lying in an area to ignore, per camera, for a person to look over."""
        return {IGNORED_NAME: self._write_json(workspace, IGNORED_NAME, ignored)} if ignored else {}

    def _write_swaps(self, workspace: Path, swaps_by_file: dict[str, list]) -> dict[str, Path]:
        """Evidence for the identity review step, not an input to anything computed."""
        if not any(swaps_by_file.values()):
            return {}
        payload = {
            name: [
                {
                    "t": event.t,
                    "frame": event.frame,
                    "track_a": event.track_a,
                    "track_b": event.track_b,
                    "evidence": event.evidence,
                    "score": event.score,
                }
                for event in events
            ]
            for name, events in swaps_by_file.items()
        }
        return {SWAPS_NAME: self._write_json(workspace, SWAPS_NAME, payload)}

    def _write_json(self, workspace: Path, file_name: str, payload) -> Path:
        directory = workspace / self.name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / file_name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _rows(
        self,
        recording: Recording,
        keypoints: pd.DataFrame,
        swaps_by_file: dict[str, list],
        warnings: list[QCWarning],
        boxes: pd.DataFrame | None = None,
        cuts=(),
    ) -> pd.DataFrame:
        entities = recording.entities()
        common = dict(recording_id=recording.recording_id, source=self.name, entities=entities)
        t_start = float(keypoints["t"].min())
        t_end = float(keypoints["t"].max())

        frames = []
        for subject_id, detection_rate, quality in self._people(recording, keypoints, cuts):
            own_boxes = {} if boxes is None or boxes.empty else {
                "mean_box_score": [float(boxes.loc[boxes["subject_id"] == subject_id, BOX_SCORE].mean())]
            }
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(
                        {
                            "t_start": [t_start],
                            "t_end": [t_end],
                            "detection_rate": [detection_rate],
                            "mean_confidence": [float(quality["mean_confidence"].mean())],
                            "missing_fraction": [float(quality["missing_fraction"].mean())],
                            "track_continuity": [float(quality["continuity"].min())],
                            **own_boxes,
                        }
                    ),
                    scale=Scale.RECORDING,
                    subject_id=subject_id,
                    **common,
                )
            )
            self._quality_warnings(recording, subject_id, detection_rate, quality, warnings)

        n_swaps = sum(len(events) for events in swaps_by_file.values())
        frames.append(
            build_long_rows(
                values=pd.DataFrame(
                    {"t_start": [t_start], "t_end": [t_end], "n_track_swaps": [float(n_swaps)]}
                ),
                scale=Scale.RECORDING,
                **common,
            )
        )
        if n_swaps:
            warnings.append(
                self._warning(
                    recording, None, "info",
                    f"{n_swaps} identity crossover(s) were detected and repaired; the evidence "
                    "is in swaps.json",
                )
            )
        if keypoints["subject_id"].isna().any():
            warnings.append(
                self._warning(
                    recording, None, "warn",
                    "some tracks could not be matched to a subject and carry no subject_id",
                )
            )
        return concat_long_tables(frames)

    def _people(self, recording: Recording, keypoints: pd.DataFrame, cuts=()):
        """Each named person's detection rate and track quality on the camera their body is measured on."""
        views = measured_views(keypoints, recording)
        for subject_id, group in keypoints.groupby("subject_id", dropna=True, observed=True):
            group = group[group["video"] == views[str(subject_id)]]
            n_frames = int(keypoints.loc[keypoints["video"] == views[str(subject_id)], "frame"].nunique())
            # one person may be several tracker ids joined together; their gaps are what count, within each kept piece
            quality = pd.concat([track_quality(piece.assign(track_id=0)) for piece in by_piece(group, cuts, column="t")], ignore_index=True)
            seen = int(group.loc[group["x"].notna(), "frame"].nunique())
            yield str(subject_id), (seen / n_frames if n_frames else float("nan")), quality

    def _quality_warnings(self, recording, subject_id, detection_rate, quality, warnings, where: str = "") -> None:
        if detection_rate == detection_rate and detection_rate < _LOW_DETECTION_RATE:
            warnings.append(self._warning(recording, subject_id, "warn", f"detected in only {detection_rate:.0%} of frames{where}"))
        continuity = float(quality["continuity"].min()) if not quality.empty else float("nan")
        if continuity == continuity and continuity < _LOW_CONTINUITY:
            warnings.append(
                self._warning(recording, subject_id, "warn", f"track continuity is {continuity:.2f}{where}; the track disappears and returns")
            )

    def _warning(self, recording: Recording, subject_id, severity: str, message: str) -> QCWarning:
        return _warning(self.name, recording, subject_id, severity, message)

    def _specs(self, backend, boxed: bool = False) -> list[FeatureSpec]:
        common = dict(
            group=self.group,
            extractor=self.name,
            extractor_version=self.version,
            backend=backend["name"],
            backend_version=backend["version"],
            params={
                **({"model": backend["model"]} if backend.get("model") else {}),
                "joint_set": backend["joint_set"], "min_confidence": self.config.pose.min_confidence,
                **({"min_confidence_by_role": self.config.pose.min_confidence_by_role} if self.config.pose.min_confidence_by_role else {}),
            },
            aggregation="mean",
            comparable_across_backends=False,
        )
        specs = [
            FeatureSpec(name=name, description=description, unit=unit, scale=Scale.RECORDING, missing=_MISSING.get(name, _MISSING["person"]), **common)
            for name, (description, unit) in _SPECS.items()
        ]
        return specs + [
            FeatureSpec(name=name, description=description, unit=None, scale=scale, missing=missing,
                        interpolation="none" if scale == Scale.FRAME else None, **common)
            for name, (description, scale, missing) in _BOX_SPECS.items()
        ] * boxed


def judged_cameras(config, recording_id: str) -> dict[str, Kept]:
    """Every camera whose naming a person kept as it stood, and whether it still stands after any rerun."""
    layout = layout_for(config, create=False)
    owners = read_owner_file(layout.artifacts_dir(recording_id, PoseExtractor.name) / "owners")
    accepted = read_owner_file(layout.camera_owners_accepted_path(recording_id))
    return kept_namings(config, recording_id, owners, accepted, layout.keypoints_path(recording_id) / f"{PoseExtractor.name}.parquet")


def kept_cameras(config, recording_id: str) -> dict[str, Kept]:
    """The cameras whose naming a person kept as it stood and that still holds after any rerun."""
    return {camera: kept for camera, kept in judged_cameras(config, recording_id).items() if kept.lapsed is None}


def waiting_cameras(config, recording_id: str, *, every: bool) -> list[str]:
    """Cameras whose people no person has kept yet: those in doubt, or all of them with every."""
    owners = read_owner_file(layout_for(config, create=False).artifacts_dir(recording_id, PoseExtractor.name) / "owners")
    kept = kept_cameras(config, recording_id) if owners else {}
    return [file_name for file_name, owner in owners.items() if (every or owner["doubt"]) and file_name not in kept]


@register_extractor
class PoseReviewGate(Gate):
    """Held where nobody has said who is who on a camera, where a click did not settle it, or on every camera with review always."""

    name = "pose.review"
    version = "0.1.0"
    scale = Scale.RECORDING
    group = "pose"
    config_sections = ("pose", "setup.cameras")
    requires = (PoseExtractor.name,)

    def inputs_for(self, recording: Recording) -> list[Path]:
        return []

    def _in_doubt(self, recording: Recording) -> list[str]:
        return waiting_cameras(self.config, recording.recording_id, every=False)

    def decided_by(self, recording: Recording) -> str | None:
        layout = layout_for(self.config, create=False)
        rid = recording.recording_id
        # a naming kept that lapsed on a rerun is no longer a person's decision
        if read_names(layout.names_path(rid)) or kept_cameras(self.config, rid):
            return PERSON
        owners = read_owner_file(layout.artifacts_dir(rid, PoseExtractor.name) / "owners")
        # a camera read for one person alone, with nobody else in view, leaves nothing to decide
        return SOFTWARE if any(owner.get("chosen_by") for owner in owners.values()) else None

    def pending(self, recording: Recording) -> str | None:
        if self.config.pose.review == "skip":
            return None
        waiting = waiting_cameras(self.config, recording.recording_id, every=self.config.pose.review == "always")
        if not waiting:
            return None
        rid = recording.recording_id
        why = "(pose.review is always)" if self.config.pose.review == "always" else "(the warnings say why)"
        judged = judged_cameras(self.config, rid)
        lapsed = "".join(f"; on {camera} it was {judged[camera].lapsed}" for camera in waiting if camera in judged and judged[camera].lapsed)
        plainly = "is asked for every recording" if self.config.pose.review == "always" else "is in doubt, as the camera's card says"
        return Pending(
            f"who is on {', '.join(waiting)} waits for a person {why}{lapsed}: click the people on a frame of each camera on the "
            f"Review page (`macaw name-people -r {rid}`), look at `macaw qc -r {rid} --render`, and "
            f"`macaw accept-owner -r {rid}` keeps the naming as it stands",
            f"who is on {', '.join(waiting)} {plainly}{lapsed}",
        )

    def notes(self, recording: Recording) -> list[QCWarning]:
        least = self.config.pose.names_overlap
        judged = judged_cameras(self.config, recording.recording_id)
        notes = [
            QCWarning(
                check="camera_owner_carried", recording_id=recording.recording_id, subject_id=None, severity="info",
                message=(
                    f"{camera}: who is who, kept as it stood by {kept.by.split(' ')[0]}, carried to pose run again"
                    f"{' with its tracks numbered anew' if kept.renumbered else ''}: the same people named with no new kind of doubt, "
                    f"and on the frames analysed now each person's box "
                    f"where it was in {kept.alike:.1%} of the frames or more ({kept.differ_s:.1f} s differ at most), {kept.given:.1%} at "
                    f"most given to someone else (pose.names_overlap {least:g}, or all but {SLACK_S:g} s)"
                ),
                details={"camera": camera, "alike": round(kept.alike, 4), "differ_s": round(kept.differ_s, 2), "given": round(kept.given, 4)},
            )
            for camera, kept in judged.items() if kept.lapsed is None and kept.alike is not None
        ]
        notes += [
            QCWarning(check="camera_owner_lapsed", recording_id=recording.recording_id, subject_id=None, severity="warn",
                      message=f"{camera}: who is who was {kept.lapsed}", details={"camera": camera})
            for camera, kept in judged.items() if kept.lapsed is not None
        ]
        if self.config.pose.review == "skip" and self._in_doubt(recording):
            notes.append(QCWarning(
                check="camera_owner_unreviewed",
                recording_id=recording.recording_id,
                subject_id=None,
                severity="warn",
                message="pose.review is skip: who is on camera was used as it stood, doubts and all, without a person looking",
            ))
        return notes
