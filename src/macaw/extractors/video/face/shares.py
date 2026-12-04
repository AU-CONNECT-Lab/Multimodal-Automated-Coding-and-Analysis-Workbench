"""Per person, how often a face was found, and how often each chosen action unit stood above its threshold where it was."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import ConfigError
from macaw.extractors import register_extractor
from macaw.extractors.base import Extractor, ExtractorResult, Phase, QCWarning
from macaw.extractors.prep import PREP_INFO_NAME, MediaPrepExtractor, apply_prep_timing
from macaw.extractors.video.face.au import ACTION_UNITS, FaceExtractor, _face_rows_file
from macaw.project.cuts import FRAMES_NOT_COUNTED, frames_kept
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.project.segments import clip_points
from macaw.store.longtable import build_long_rows, concat_long_tables, read_long_table
from macaw.store.schema import Scale

_FOUND = "face_found_share"
_MISSING = {
    _FOUND: (
        "Empty for a person whose face no camera is set to read, and where that camera has no frames in the span, such as a "
        "segment it did not record. 0 means the camera recorded but no face was given to this person."
    ),
    "above": (
        "Empty where no face of this person was found in the span, where no camera reads their face, or where face.au gave no "
        "values for this action unit (its backend lacks it, or face.action_units is off). 0 means faces were found but the unit "
        "never rose above the threshold."
    ),
}


@register_extractor
class FaceShareExtractor(Extractor):
    name = "face.shares"
    version = "0.1.0"
    scale = Scale.RECORDING
    group = "face"
    phase = Phase.DERIVE
    config_sections = ("face.au_above", "segment")
    requires = (FaceExtractor.name,)

    def check_available(self) -> None:
        known = {code.lower() for code in ACTION_UNITS}
        unknown = sorted(set(self.config.face.au_above) - known)
        if unknown:
            raise ConfigError(f"face.au_above names {', '.join(unknown)}; the action units are {', '.join(sorted(known))}")

    def inputs_for(self, recording: Recording) -> list[Path]:
        prepared = layout_for(self.config, create=False).artifacts_dir(recording.recording_id, MediaPrepExtractor.name)
        return [_face_rows_file(self.config, recording.recording_id), prepared / PREP_INFO_NAME]

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        prep = apply_prep_timing(self.config, recording)
        faces = read_long_table(_face_rows_file(self.config, recording.recording_id), recording_id=recording.recording_id)
        rows = self._rows(recording, faces, prep.t_origin_s, prep.t_origin_s + prep.duration_s, prep.cuts)
        given = set(faces["feature"].astype(str))
        missing = sorted(set(self.config.face.au_above) - given)
        warnings = [
            QCWarning(
                check=self.name, recording_id=recording.recording_id, subject_id=None, severity="warn",
                message=f"face.au gave no {', '.join(missing)} here (its backend gives none, or face.action_units is off), so their shares are empty",
            )
        ] if missing and not faces.empty else []
        return ExtractorResult(rows=rows, specs=self._specs(), warnings=warnings)

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        path = _face_rows_file(self.config, recording.recording_id)
        if not path.is_file():
            return None
        prep = apply_prep_timing(self.config, recording)
        return self._rows(recording, read_long_table(path, recording_id=recording.recording_id), start_s, end_s, prep.cuts)

    def _rows(self, recording: Recording, faces: pd.DataFrame, start_s: float, end_s: float, cuts=()) -> pd.DataFrame:
        faces = clip_points(faces, start_s, end_s, column="t_start")
        thresholds = self.config.face.au_above
        frames = []
        for person, item in sorted(recording.views("face").items()):
            mine = faces[faces["subject_id"].astype(str) == person]
            total = frames_kept(item, start_s, end_s, cuts)
            values = {"t_start": [start_s], "t_end": [end_s], _FOUND: [mine["t_start"].nunique() / total if total else np.nan]}
            for unit, threshold in thresholds.items():
                measured = mine.loc[mine["feature"].astype(str) == unit, "value"].to_numpy(dtype=float)
                measured = measured[np.isfinite(measured)]
                values[f"{unit}_above_share"] = [float((measured > threshold).mean()) if measured.size else np.nan]
            frames.append(
                build_long_rows(
                    values=pd.DataFrame(values), scale=Scale.RECORDING, recording_id=recording.recording_id, source=self.name,
                    entities=recording.entities(), subject_id=person,
                )
            )
        return concat_long_tables(frames)

    def _specs(self) -> list[FeatureSpec]:
        described = {
            _FOUND: (
                "Share of the frames of the analysed part, on the camera this person's face is read from, in which a face was found "
                f"and given to them. {FRAMES_NOT_COUNTED}"
            ),
            **{
                f"{unit}_above_share": (
                    f"Share of the frames with this person's face in which action unit {int(unit[2:])} ({ACTION_UNITS[unit.upper()]}) "
                    f"was above {threshold:g} on the face model's scale (face.au_above); empty where no face was found."
                )
                for unit, threshold in self.config.face.au_above.items()
            },
        }
        params = {"au_above": dict(self.config.face.au_above), "face_backend": self.config.face.backend, "face_model": self.config.face.model}
        return [
            FeatureSpec(
                name=name, description=description, unit=None, scale=Scale.RECORDING, group=self.group, extractor=self.name,
                extractor_version=self.version, params=params, aggregation="none", missing=_MISSING.get(name, _MISSING["above"]),
                validation="none",
            )
            for name, description in described.items()
        ]
