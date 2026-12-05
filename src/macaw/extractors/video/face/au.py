from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import BackendNotAvailableError, ConfigError, UnreadableMediaError
from macaw.extractors import get_backend, register_extractor
from macaw.extractors.base import Backend, Extractor, ExtractorResult, QCWarning
from macaw.extractors.prep import apply_prep_timing
from macaw.extractors.video.face.backends import BACKEND_GROUP, named_backend, resolve_backend
from macaw.extractors.video.pose.keypoints import PoseExtractor, PoseReviewGate
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.project.segments import clip_points
from macaw.store import keypoints as keypoints_store
from macaw.store.longtable import build_long_rows, concat_long_tables, read_long_table
from macaw.store.schema import Scale

# a face is a person's when one of these of theirs lies inside its box
NAMING_JOINTS = ("nose", "left_eye", "right_eye")
LANDMARKS_NAME = "landmarks.parquet"
FACES_NAME = "faces.json"
AU_CHECK_NAME = "au_check.parquet"
AGREEMENT_BIN_S = 1.0
_MIN_AGREEMENT_BINS = 10
_LOW_FACE_RATE = 0.5

def require_landmarks(config, step: str) -> None:
    if not config.face.landmarks:
        raise ConfigError(f"{step} reads the face landmarks face.au keeps: set face.landmarks to true")


def read_landmarks(path: Path) -> pd.DataFrame:
    """face.au writes no landmarks file where it found no face at all: that reads as no faces, not as a missing input."""
    return pd.read_parquet(path) if path.is_file() else pd.DataFrame({"subject_id": pd.Series(dtype=str), "frame": [], "t": []})


ACTION_UNITS = {
    "AU01": "inner brow raiser", "AU02": "outer brow raiser", "AU04": "brow lowerer", "AU05": "upper lid raiser",
    "AU06": "cheek raiser", "AU07": "lid tightener", "AU09": "nose wrinkler", "AU10": "upper lip raiser",
    "AU11": "nasolabial deepener", "AU12": "lip corner puller", "AU14": "dimpler", "AU15": "lip corner depressor",
    "AU17": "chin raiser", "AU20": "lip stretcher", "AU23": "lip tightener", "AU24": "lip pressor",
    "AU25": "lips part", "AU26": "jaw drop", "AU28": "lip suck", "AU43": "eyes closed",
}
_POSE_SPECS = {
    "face_pitch_deg": "Head pitch from the face model, relative to the camera; tipped up is positive.",
    "face_roll_deg": "Head roll from the face model.",
    "face_yaw_deg": "Head yaw from the face model, relative to the camera; turned toward the person's own right is positive.",
    "gaze_pitch_deg": "Gaze pitch from the face model, both eyes together; up is positive.",
    "gaze_yaw_deg": "Gaze yaw from the face model, both eyes together; toward the person's own right is positive.",
}
# how well the face was read, for weighing or leaving out frames
_QUALITY_SPECS = {
    "face_score": (
        "How sure the face detector was that this is a face, 0 to 1, on its own scale: py-feat's detector score, OpenFace's "
        "tracking confidence.", None,
    ),
    "face_size_px": (
        "Height of the face in the picture: the detector's box for py-feat, the span of the face landmarks for OpenFace and "
        "MediaPipe.", "px",
    ),
}
_NO_FACE = (
    "Empty in frames where no face was found and given to this person on the camera that reads their face: none was detected, "
    "pose placed neither their nose nor their eyes inside it, or it went to someone else whose head also lay in it. Empty "
    "throughout for a person whose face no camera is set to read."
)
_MISSING = {
    **{
        code.lower(): f"{_NO_FACE} Also empty where the face model does not score this unit or face.action_units is off."
        for code in ACTION_UNITS
    },
    "face_score": f"{_NO_FACE} Always empty with MediaPipe, which keeps a face only above a threshold of its own and gives no score.",
    "gaze_pitch_deg": f"{_NO_FACE} Also empty when face.gaze is off.",
    "gaze_yaw_deg": f"{_NO_FACE} Also empty when face.gaze is off.",
}
_MISSING_CHECK = {
    "agreement": (
        f"Empty for a person with fewer than {_MIN_AGREEMENT_BINS} stretches of {AGREEMENT_BIN_S:g} s in the span in which both "
        "face models read their face, for a unit only one of the two models scores, and where either model gives the unit the "
        "same value in every such stretch."
    ),
    "au_agreement_median": (
        f"Empty where every action unit's agreement is empty: fewer than {_MIN_AGREEMENT_BINS} stretches of {AGREEMENT_BIN_S:g} s "
        "in the span in which both face models read this person's face, or no unit both models score that varies over them."
    ),
}


def _au_scale(backend: str, model: str) -> str:
    if backend == "openface":
        return "OpenFace intensity, 0 to 5, divided by 5"
    return f"0 to 1 as the {backend} {model} model scores it"


@register_extractor
class FaceExtractor(Extractor):
    name = "face.au"
    version = "0.5.0"
    scale = Scale.FRAME
    group = "face"
    config_sections = (
        "face.backend", "face.model", "face.device", "face.action_units", "face.landmarks", "face.gaze", "segment", "video",
        "setup.cameras",
    )
    requires = (PoseReviewGate.name,)
    resource_profile = "gpu_standard"

    def backend(self):
        return resolve_backend(self.config.face.backend)

    def backend_info(self) -> tuple[str | None, str | None]:
        backend = self.backend()
        return (backend.name, backend.version)

    def backends(self) -> list[Backend]:
        return [named_backend(self.config.face.backend)]

    def check_available(self) -> None:
        backend = self.backend()
        if self.config.face.gaze and not backend.provides_gaze:
            raise BackendNotAvailableError(f"face.gaze is on but face.backend {backend.name} gives no gaze direction")

    def prefetch(self) -> None:
        self.backend().prefetch(model=self.config.face.model, gaze=self.config.face.gaze)

    def extra_key(self, recording: Recording) -> str:
        # a setup that reads no face gets the note saying so on its next run; one that reads faces keeps its key
        return "" if recording.views("face") else "reads no face"

    def inputs_for(self, recording: Recording) -> list[Path]:
        """Faces are named through the people pose named, so the keypoints are the input that matters."""
        return [_keypoints_file(self.config, recording.recording_id)]

    def faces(self, recording: Recording, *, model: str | None, landmarks: bool, gaze: bool, backend=None):
        """(each person's named faces with a time column, frames each person was seen in, each person's view)."""
        cfg = self.config.face
        backend = backend or self.backend()
        prep = apply_prep_timing(self.config, recording)
        start, end = prep.t_origin_s, prep.t_origin_s + prep.duration_s
        keypoints = keypoints_store.read_keypoints(
            _keypoints_file(self.config, recording.recording_id), recording_id=recording.recording_id
        )
        views = {person: item.name for person, item in recording.views("face").items()}
        by_name = {item.name: item for item in recording.media if item.kind == "video"}
        per_subject: dict[str, pd.DataFrame] = {}
        seen_frames: dict[str, int] = {}
        for video in sorted(set(views.values())):
            item = by_name[video]
            fps = item.fps or 0.0
            if fps <= 0:
                raise UnreadableMediaError(f"{item.path}: no frame rate to convert frames to time")
            first = max(math.floor((start - item.offset_s) * fps), 0)
            stop = math.ceil((end - item.offset_s) * fps) + 1
            found = backend.infer(
                item.frames_path, frames=(first, stop), device=cfg.device, model=model,
                batch_size=cfg.batch_size, landmarks=landmarks, gaze=gaze,
            )
            subjects = [subject for subject, view in views.items() if view == video]
            named = name_faces(found, keypoints[keypoints["video"] == video], subjects)
            named["t"] = named["frame"] / fps + item.offset_s
            named = named[(named["t"] >= start) & (named["t"] <= end)]
            on_camera = keypoints[(keypoints["video"] == video) & keypoints["x"].notna()]
            for subject in subjects:
                per_subject[subject] = named[named["subject_id"] == subject]
                seen_frames[subject] = int(on_camera.loc[on_camera["subject_id"] == subject, "frame"].nunique())
        return per_subject, seen_frames, views

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        """Emits a warning on child data: AU models are trained on adults."""
        cfg = self.config.face
        backend = self.backend()
        per_subject, seen_frames, views = self.faces(recording, model=cfg.model, landmarks=cfg.landmarks, gaze=cfg.gaze, backend=backend)
        warnings: list[QCWarning] = []
        if not views:
            warnings.append(self._warning(recording, None, "warn", "the setup reads no one's face from any camera (face under a camera), so no face was read"))
        if cfg.action_units and not getattr(backend, "provides_action_units", True):
            warnings.append(self._warning(recording, None, "info", f"face.backend {backend.name} gives no action units, only head angles and landmarks"))
        frames, landmark_rows = [], []
        for subject, faces in per_subject.items():
            if seen_frames[subject] and len(faces) / seen_frames[subject] < _LOW_FACE_RATE:
                warnings.append(
                    self._warning(
                        recording, subject, "warn",
                        f"a face was found in {len(faces)} of the {seen_frames[subject]} frames this person was seen in",
                    )
                )
            if faces.empty:
                continue
            values = pd.DataFrame({"t_start": faces["t"].to_numpy()})
            if cfg.action_units:
                for column in [column for column in faces.columns if column in ACTION_UNITS]:
                    values[column.lower()] = faces[column].to_numpy(dtype=float)
            for name, source in (("face_pitch_deg", "pitch"), ("face_roll_deg", "roll"), ("face_yaw_deg", "yaw")):
                values[name] = faces[source].to_numpy(dtype=float)
            values["face_score"] = faces["face_score"].to_numpy(dtype=float)
            values["face_size_px"] = faces["face_height"].to_numpy(dtype=float)
            if cfg.gaze:
                for name, source in (("gaze_pitch_deg", "gaze_pitch"), ("gaze_yaw_deg", "gaze_yaw")):
                    values[name] = faces[source].to_numpy(dtype=float)
            frames.append(
                build_long_rows(
                    values=values, scale=Scale.FRAME, recording_id=recording.recording_id, source=self.name,
                    entities=recording.entities(), subject_id=subject, camera=views.get(subject),
                )
            )
            if cfg.landmarks:
                points = [column for column in faces.columns if column.startswith(("x_", "y_"))]
                landmark_rows.append(faces[["subject_id", "frame", "t", *points]])
        warnings.append(
            self._warning(
                recording, None, "info",
                "face models are trained on adult faces; read action units of children with care",
            )
        )
        rows = concat_long_tables(frames)
        directory = workspace / self.name
        directory.mkdir(parents=True, exist_ok=True)
        artifacts = {}
        if landmark_rows:
            pd.concat(landmark_rows, ignore_index=True).to_parquet(directory / LANDMARKS_NAME, index=False)
            artifacts[LANDMARKS_NAME] = directory / LANDMARKS_NAME
        (directory / FACES_NAME).write_text(json.dumps({"views": views, "model": cfg.model or ("v1" if backend.name == "pyfeat" else None)}, indent=2), encoding="utf-8")
        artifacts[FACES_NAME] = directory / FACES_NAME
        return ExtractorResult(
            rows=rows, specs=self._specs(set(rows["feature"]), backend), artifacts=artifacts, warnings=warnings
        )

    def _specs(self, emitted: set[str], backend) -> list[FeatureSpec]:
        model = model_named(backend.name, self.config.face.model)
        described = {
            **{
                code.lower(): (f"Action unit {int(code[2:])} ({meaning}), {_au_scale(backend.name, model)}.", None)
                for code, meaning in ACTION_UNITS.items()
            },
            **{name: (text, "deg") for name, text in _POSE_SPECS.items()},
            **_QUALITY_SPECS,
        }
        return [
            FeatureSpec(
                name=name, description=description, unit=unit, scale=Scale.FRAME, group=self.group,
                extractor=self.name, extractor_version=self.version, backend=backend.name,
                backend_version=backend.version, params={"model": model}, interpolation="none",
                aggregation="mean", missing=_MISSING.get(name, _NO_FACE), comparable_across_backends=False, validation="none",
            )
            for name, (description, unit) in described.items()
            if name in emitted
        ]

    def _warning(self, recording: Recording, subject_id, severity: str, message: str) -> QCWarning:
        return QCWarning(
            check=self.name, recording_id=recording.recording_id, subject_id=subject_id, severity=severity, message=message
        )


@register_extractor
class FaceAUCheckExtractor(FaceExtractor):
    """A second face model on the same faces, run only to see whether the two agree on each action unit."""

    name = "face.au_check"
    version = "0.1.0"
    scale = Scale.RECORDING
    config_sections = ("face.backend", "face.model", "face.check_backend", "face.check_model", "face.device", "segment", "video", "setup.cameras")
    requires = (FaceExtractor.name,)

    def check_backend(self):
        return resolve_backend(self.config.face.check_backend or self.config.face.backend)

    def prefetch(self) -> None:
        self.check_backend().prefetch(model=self.config.face.check_model, gaze=False)

    def check_available(self) -> None:
        cfg = self.config.face
        if cfg.check_backend is None and cfg.check_model is None:
            raise ConfigError(
                "face.au_check runs a second face model to check face.au against; set face.check_model (e.g. v2) "
                "or face.check_backend (e.g. openface)"
            )
        check = cfg.check_backend or cfg.backend
        if (check, cfg.check_model or _default_model(check)) == (cfg.backend, cfg.model or _default_model(cfg.backend)):
            raise ConfigError("face.check_backend and face.check_model name what face.au already uses; pick another model or backend")
        for name in {cfg.backend, check}:
            if not get_backend(BACKEND_GROUP, name).provides_action_units:
                raise ConfigError(f"face.au_check compares action units, and face backend {name} gives none")

    def inputs_for(self, recording: Recording) -> list[Path]:
        return super().inputs_for(recording) + [_face_rows_file(self.config, recording.recording_id)]

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        cfg = self.config.face
        per_subject, _, _ = self.faces(recording, model=cfg.check_model, landmarks=False, gaze=False, backend=self.check_backend())
        reference = read_long_table(_face_rows_file(self.config, recording.recording_id), recording_id=recording.recording_id)
        names = [code.lower() for code in ACTION_UNITS]
        reference = reference[reference["feature"].isin(names)]
        frames, checked = [], []
        for subject, faces in per_subject.items():
            mine = reference[reference["subject_id"] == subject]
            if faces.empty or mine.empty:
                continue
            check = faces[["t", *[code for code in ACTION_UNITS if code in faces.columns]]].rename(columns=str.lower)
            checked.append(check.assign(subject_id=subject))
            frames.append(self._agreement(recording, subject, mine, check, (faces["t"].min(), faces["t"].max())))
        directory = workspace / self.name
        directory.mkdir(parents=True, exist_ok=True)
        artifacts = {}
        if checked:
            pd.concat(checked, ignore_index=True).to_parquet(directory / AU_CHECK_NAME, index=False)
            artifacts[AU_CHECK_NAME] = directory / AU_CHECK_NAME
        rows = concat_long_tables(frames)
        return ExtractorResult(rows=rows, specs=self._check_specs(set(rows["feature"])), artifacts=artifacts)

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        saved = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, self.name) / AU_CHECK_NAME
        if not saved.is_file():
            return None
        checked = clip_points(pd.read_parquet(saved), start_s, end_s)
        reference = read_long_table(_face_rows_file(self.config, recording.recording_id), features=[code.lower() for code in ACTION_UNITS])
        reference = clip_points(reference, start_s, end_s, column="t_start")
        frames = []
        for subject, check in checked.groupby("subject_id", sort=True):
            mine = reference[reference["subject_id"] == subject]
            if not mine.empty:
                frames.append(self._agreement(recording, str(subject), mine, check.drop(columns="subject_id"), (start_s, end_s)))
        return concat_long_tables(frames)

    def _agreement(self, recording: Recording, subject: str, mine: pd.DataFrame, check: pd.DataFrame, window) -> pd.DataFrame:
        wide = mine.pivot_table(index="t_start", columns="feature", values="value", observed=True).reset_index()
        agreement = au_agreement(wide.rename(columns={"t_start": "t"}), check)
        values = {f"{au}_agreement": [rho] for au, rho in agreement.items()}
        values["au_agreement_median"] = [float(pd.Series(agreement).median())]
        return build_long_rows(
            values=pd.DataFrame({"t_start": [window[0]], "t_end": [window[1]], **values}),
            scale=Scale.RECORDING, recording_id=recording.recording_id, source=self.name,
            entities=recording.entities(), subject_id=subject,
        )

    def _check_specs(self, emitted: set[str]) -> list[FeatureSpec]:
        backend, cfg = self.check_backend(), self.config.face
        models = f"{_described(cfg.backend, cfg.model)} and {_described(backend.name, cfg.check_model)}"
        described = {
            **{
                f"{code.lower()}_agreement": f"Spearman correlation of action unit {int(code[2:])} between {models} over {AGREEMENT_BIN_S:g} s means."
                for code in ACTION_UNITS
            },
            "au_agreement_median": f"Median over action units of the agreement between {models}; low means the face signal is not dependable.",
        }
        return [
            FeatureSpec(
                name=name, description=description, unit=None, scale=Scale.RECORDING, group=self.group,
                extractor=self.name, extractor_version=self.version, backend=backend.name,
                backend_version=backend.version,
                params={
                    "backend": cfg.backend, "model": cfg.model or _default_model(cfg.backend),
                    "check_backend": backend.name, "check_model": cfg.check_model or _default_model(backend.name),
                },
                aggregation="mean", missing=_MISSING_CHECK.get(name, _MISSING_CHECK["agreement"]), validation="none",
            )
            for name, description in described.items()
            if name in emitted
        ]


def _default_model(backend: str) -> str | None:
    return "v1" if backend == "pyfeat" else None


def model_named(backend: str, model: str | None) -> str | None:
    """The model a face backend ran, as the record names it: a model file by its name alone."""
    if model and backend == "mediapipe":
        return Path(model).name
    return model or _default_model(backend)


def _described(backend: str, model: str | None) -> str:
    model = model or _default_model(backend)
    return f"{backend} {model}" if model else backend


def _face_rows_file(config, recording_id: str) -> Path:
    return layout_for(config, create=False).long_table_path(recording_id) / f"{FaceExtractor.name}.parquet"


def name_faces(faces: pd.DataFrame, keypoints: pd.DataFrame, subjects: list[str]) -> pd.DataFrame:
    """Each face goes to the person whose nose or eyes lie inside its box; a person keeps one face
    per frame, the most confident, and a face no one's head is in stays out."""
    if faces.empty:
        return faces.assign(subject_id=pd.Series(dtype="object"))
    head = keypoints[keypoints["joint"].isin(NAMING_JOINTS) & keypoints["x"].notna() & keypoints["subject_id"].isin(subjects)]
    head = head.groupby(["frame", "subject_id"], observed=True)[["x", "y"]].median().reset_index()
    joined = faces.reset_index(names="face").merge(head, on="frame", how="inner")
    inside = (
        (joined["x"] >= joined["face_x"]) & (joined["x"] <= joined["face_x"] + joined["face_width"])
        & (joined["y"] >= joined["face_y"]) & (joined["y"] <= joined["face_y"] + joined["face_height"])
    )
    joined = joined[inside].assign(
        off_centre=lambda frame: np.hypot(
            frame["x"] - (frame["face_x"] + frame["face_width"] / 2), frame["y"] - (frame["face_y"] + frame["face_height"] / 2)
        )
    )
    # two heads in one box: the one nearer its centre gets the face
    joined = joined.sort_values(["face_score", "off_centre"], ascending=[False, True], kind="stable")
    # one face per person and one person per face, most confident first; a person whose head also lies in a face
    # taken by someone else still gets their own
    taken_faces, taken_people, kept = set(), set(), []
    for row, face, frame, subject in zip(range(len(joined)), joined["face"], joined["frame"], joined["subject_id"]):
        if face in taken_faces or (frame, subject) in taken_people:
            continue
        taken_faces.add(face)
        taken_people.add((frame, subject))
        kept.append(row)
    joined = joined.iloc[kept]
    out = faces.loc[joined["face"].to_numpy()].copy()
    out["subject_id"] = joined["subject_id"].astype(str).to_numpy()
    return out.sort_values(["subject_id", "frame"]).reset_index(drop=True)


def _keypoints_file(config, recording_id: str) -> Path:
    return layout_for(config, create=False).keypoints_path(recording_id) / f"{PoseExtractor.name}.parquet"


def au_agreement(reference: pd.DataFrame, check: pd.DataFrame, *, bin_s: float = AGREEMENT_BIN_S) -> dict[str, float]:
    """Spearman per action unit between two models over bin means, so the two calibrations need not match;
    both frames hold t and lower-case AU columns. NaN where too few bins overlap."""
    columns = [column for column in reference.columns if column in check.columns and column != "t"]
    binned = [
        frame.assign(bin=(frame["t"].to_numpy(dtype=float) // bin_s).astype(int)).groupby("bin")[columns].mean()
        for frame in (reference, check)
    ]
    both = binned[0].join(binned[1], lsuffix="_a", rsuffix="_b", how="inner")
    agreement = {}
    for column in columns:
        pair = both[[f"{column}_a", f"{column}_b"]].dropna()
        enough = len(pair) >= _MIN_AGREEMENT_BINS and pair.nunique().min() > 1
        agreement[column] = float(pair.corr(method="spearman").iloc[0, 1]) if enough else float("nan")
    return agreement
