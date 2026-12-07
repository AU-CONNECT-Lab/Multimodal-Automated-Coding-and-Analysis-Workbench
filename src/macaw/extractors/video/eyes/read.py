"""Each eye tracker's samples placed on the recording's clock and on the frames and pixels of the video copy of the
camera it wears, kept as they came and summed up per frame for the wearer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import ConfigError, MacawError
from macaw.extractors import get_backend, register_extractor
from macaw.extractors.base import Backend, Extractor, ExtractorResult, QCWarning
from macaw.extractors.prep import MediaPrepExtractor, SourceVideo, VideoPrepExtractor, apply_prep_timing, load_video_prep
from macaw.extractors.video.eyes.readers import BACKEND_GROUP, EyeReader, checked_export
from macaw.project.cuts import in_cuts
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import EYES_FOLDER, MediaFile, Recording
from macaw.store.longtable import build_long_rows, concat_long_tables
from macaw.store.schema import Scale

INFO_NAME = "eyes.json"
SAMPLES_NAME = "eyes.parquet"
FIXATIONS_NAME = "fixations.parquet"
_MISSING = (
    "Empty where the person's eye tracker gave no sample on the frame, outside the analysed part and in a stretch cut "
    "out; {what} is also empty where none of the frame's samples had a point, the tracker having lost the eye."
)
_VALID_MISSING = "Empty where the person's eye tracker gave no sample on the frame, outside the analysed part and in a stretch cut out."
_HOLDS = (
    "It holds only where the export's times count from the first frame of that camera's video and the tracker was "
    "calibrated for the wearer."
)


def worn_cameras(config) -> dict[str, str]:
    """camera -> the person wearing it."""
    return {name: camera.worn_by for name, camera in config.setup.cameras.items() if camera.worn_by}


def reader_for(config) -> EyeReader:
    return get_backend(BACKEND_GROUP, config.eyes.reader)()


def _picture_seconds(item: MediaFile, video: dict) -> float:
    """How long the camera's pictures last from its first frame; the file's own length runs on where its sound outlasts them."""
    if video.get("picture_s"):
        return float(video["picture_s"])
    return float(item.duration_s) - video["first_picture_s"]


def placed(times, video: dict, offset_s: float, clock_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Seconds from a video's first frame -> (the frame of the copy the video steps read, the recording clock)."""
    on_copy = video["first_picture_s"] - video["frames_start_s"] + np.asarray(times, dtype=float)
    return np.rint(on_copy * video["fps"]).astype(int), offset_s + on_copy * clock_scale


@register_extractor
class EyesExtractor(Extractor):
    name = "eyes.read"
    version = "0.1.0"
    scale = Scale.FRAME
    group = "eyes"
    config_sections = ("eyes", "setup.cameras", "segment", "video")
    requires = (MediaPrepExtractor.name, VideoPrepExtractor.name)
    resource_profile = "light_short"

    @classmethod
    def wanted_by_default(cls, config) -> bool:
        return bool(worn_cameras(config))

    def check_available(self) -> None:
        if not worn_cameras(self.config):
            raise ConfigError("eyes.read reads the eye tracker of a camera worn on someone's head, and no camera of the setup has worn_by")
        reader_for(self.config).check_available()

    def backends(self) -> list[Backend]:
        return [reader_for(self.config)]

    def backend_info(self) -> tuple[str | None, str | None]:
        reader = reader_for(self.config)
        return (reader.name, reader.key_version())

    def _sources(self, recording: Recording) -> dict[str, tuple[MediaFile, Path]]:
        """camera -> (its video, the eyes folder beside it)."""
        worn = worn_cameras(self.config)
        return {
            item.device: (item, item.path.parent / EYES_FOLDER)
            for item in recording.media if item.kind == "video" and item.device in worn
        }

    def inputs_for(self, recording: Recording) -> list[Path]:
        files = []
        for _, folder in self._sources(recording).values():
            if folder.is_dir():
                files += sorted(path for path in folder.rglob("*") if path.is_file() and not path.name.startswith("."))
        return files + layout_for(self.config, create=False).stamps(recording.recording_id, MediaPrepExtractor.name, VideoPrepExtractor.name)

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        rid = recording.recording_id
        prep = apply_prep_timing(self.config, recording)
        start, end = prep.t_origin_s, prep.t_origin_s + prep.duration_s
        videos = load_video_prep(self.config, rid)
        reader = reader_for(self.config)
        worn = worn_cameras(self.config)
        warnings: list[QCWarning] = []
        rows, samples, fixations, info, units = [], [], [], {}, set()
        for camera, (item, folder) in sorted(self._sources(recording).items()):
            person = worn[camera]
            if not folder.is_dir():
                warnings.append(self._warning(rid, person, "warn", f"{camera} is worn by {person}, but no {EYES_FOLDER} folder lies beside its video, so where they looked is not read here"))
                continue
            if camera not in videos:
                raise MacawError(f"{rid}: prep.video has no record of {camera}; run prep.video again")
            export = checked_export(reader.read(folder, item.path), reader.name)
            video = videos[camera]
            own = export.samples
            frame, t = placed(own["time"], video, item.offset_s, item.clock_scale)
            x, y = own["x"].to_numpy(), own["y"].to_numpy()
            source = SourceVideo.of(video, item.path)
            if source is not None:
                x = x * (source.copy_size[0] / source.size[0])
                y = y * (source.copy_size[1] / source.size[1])
            times = own["time"].to_numpy()
            outside = (times < 0) | (times > _picture_seconds(item, video)) | (frame < 0)
            kept = ~outside & (t >= start) & (t <= end) & ~in_cuts(t, prep.cuts)
            table = pd.DataFrame({
                "camera": camera, "subject_id": person, "time": own["time"], "t": t, "frame": frame, "x": x, "y": y,
                "valid": own["valid"], "pupil": own["pupil"], "kept": kept,
            })
            samples.append(table)
            pupil = bool(np.isfinite(own["pupil"]).any())
            if pupil and export.pupil_unit:
                units.add(export.pupil_unit)
            rows.append(self._rows(recording, table[table["kept"]], item, person, camera, pupil, start, end, prep.cuts))
            fixations.append(self._fixations(export.fixations, video, item, source, camera, person))
            valid = float(own["valid"].mean()) if len(own) else 0.0
            info[camera] = {
                "person": person, "reader": reader.name, "samples": len(own), "valid_share": valid, "kept": int(kept.sum()),
                "outside_video": int(outside.sum()), "fixations": len(export.fixations), "pupil_unit": export.pupil_unit if pupil else None,
            }
            warnings += self._notes(rid, camera, person, info[camera])
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / INFO_NAME).write_text(json.dumps(info, indent=2), encoding="utf-8")
        artifacts = {INFO_NAME: workspace / INFO_NAME}
        if samples:
            pd.concat(samples, ignore_index=True).to_parquet(workspace / SAMPLES_NAME, index=False)
            pd.concat(fixations, ignore_index=True).to_parquet(workspace / FIXATIONS_NAME, index=False)
            artifacts |= {SAMPLES_NAME: workspace / SAMPLES_NAME, FIXATIONS_NAME: workspace / FIXATIONS_NAME}
        long = concat_long_tables(rows)
        pupil = "eye_pupil" in set(long["feature"].astype(str))
        return ExtractorResult(
            rows=long, specs=self._specs(reader, pupil, next(iter(sorted(units)), None)), artifacts=artifacts, warnings=warnings,
        )

    def _rows(self, recording: Recording, table: pd.DataFrame, item: MediaFile, person: str, camera: str, pupil: bool,
              start: float, end: float, cuts) -> pd.DataFrame:
        """Per frame: the median point of the valid samples, the share of samples with a point, the mean pupil."""
        if table.empty or not item.fps:
            return concat_long_tables([])
        on_frame = table.groupby("frame")
        valid = table[table["valid"]].groupby("frame")
        values = pd.DataFrame({"eye_valid": on_frame["valid"].mean()})
        values["eye_x"] = valid["x"].median()
        values["eye_y"] = valid["y"].median()
        if pupil:
            values["eye_pupil"] = valid["pupil"].mean()
        values = values.reset_index()
        values["t_start"] = values["frame"] / item.fps + item.offset_s
        times = values["t_start"].to_numpy()
        values = values[(times >= start) & (times <= end) & ~in_cuts(times, cuts)]
        columns = ["t_start", "eye_x", "eye_y", "eye_valid", *(["eye_pupil"] if pupil else [])]
        return build_long_rows(
            values=values[columns], scale=Scale.FRAME, recording_id=recording.recording_id, source=self.name,
            entities=recording.entities(), subject_id=person, camera=camera,
        )

    def _fixations(self, found: pd.DataFrame, video: dict, item: MediaFile, source: SourceVideo | None, camera: str, person: str) -> pd.DataFrame:
        _, begin = placed(found["start"], video, item.offset_s, item.clock_scale)
        _, finish = placed(found["end"], video, item.offset_s, item.clock_scale)
        x, y = found["x"].to_numpy(), found["y"].to_numpy()
        if source is not None:
            x, y = x * (source.copy_size[0] / source.size[0]), y * (source.copy_size[1] / source.size[1])
        return pd.DataFrame({"camera": camera, "subject_id": person, "t_start": begin, "t_end": finish, "x": x, "y": y})

    def _notes(self, rid: str, camera: str, person: str, entry: dict) -> list[QCWarning]:
        said = [self._warning(
            rid, person, "info",
            f"{camera}: {person}'s eye tracker gave {entry['samples']} samples, {entry['valid_share']:.0%} with a point, "
            f"and {entry['fixations']} fixations ({entry['reader']} reader)",
        )]
        if entry["samples"] and entry["outside_video"] == entry["samples"]:
            said.append(self._warning(
                rid, person, "warn",
                f"{camera}: none of {person}'s eye-tracker samples fall within the video; the export's times have to count "
                "in seconds from the video's first frame",
            ))
        elif entry["samples"] and entry["outside_video"] > entry["samples"] / 2:
            said.append(self._warning(
                rid, person, "warn",
                f"{camera}: {entry['outside_video']} of {person}'s {entry['samples']} eye-tracker samples fall before or after "
                "the video and were left out; the export's times have to count in seconds from the video's first frame, and "
                "times in milliseconds put most samples past its end",
            ))
        elif entry["outside_video"]:
            said.append(self._warning(
                rid, person, "info", f"{camera}: {entry['outside_video']} of {entry['samples']} eye-tracker samples fall before or after the video and were left out",
            ))
        return said

    def _warning(self, rid: str, subject_id: str | None, severity: str, message: str) -> QCWarning:
        return QCWarning(check=self.name, recording_id=rid, subject_id=subject_id, severity=severity, message=message)

    def _specs(self, reader: EyeReader, pupil: bool, pupil_unit: str | None) -> list[FeatureSpec]:
        place = "in the picture of the camera worn on this person's head, in pixels of that camera's prepared video"
        described = {
            "eye_x": (f"Where the eye tracker places this person's gaze across the picture, {place} from its left edge: the median of the valid samples on the frame. {_HOLDS}", "px", _MISSING.format(what="it"), "none"),
            "eye_y": (f"Where the eye tracker places this person's gaze down the picture, {place} from its top edge: the median of the valid samples on the frame. {_HOLDS}", "px", _MISSING.format(what="it"), "none"),
            "eye_valid": ("Share of the eye tracker's samples on the frame that had a point of gaze; the rest were lost, as in a blink or a look past the tracker's range.", None, _VALID_MISSING, "mean"),
        }
        if pupil:
            unit = f"in {pupil_unit}" if pupil_unit else "in the unit of the eye tracker's export"
            described["eye_pupil"] = (
                f"Size of this person's pupil as the eye tracker measured it, {unit}: the mean over the valid samples on the frame. "
                "It changes with the light reaching the eye as well as with arousal and effort.",
                pupil_unit, _MISSING.format(what="it"), "mean",
            )
        return [
            FeatureSpec(
                name=name, description=description, unit=unit, scale=Scale.FRAME, group=self.group, extractor=self.name,
                extractor_version=self.version, backend=reader.name, backend_version=reader.key_version(),
                params={"reader": reader.name}, interpolation="none", aggregation=aggregation, missing=missing,
                comparable_across_subjects=name == "eye_valid", validation="synthetic",
            )
            for name, (description, unit, missing, aggregation) in described.items()
        ]
