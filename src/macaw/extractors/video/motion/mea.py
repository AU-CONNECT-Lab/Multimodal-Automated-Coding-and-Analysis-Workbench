"""Motion Energy Analysis: frame differencing per ROI. Cheap, stable, independent of pose."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.exceptions import BackendNotAvailableError, ConfigError, ExternalToolError, UnreadableMediaError
from macaw.extractors import register_extractor
from macaw.extractors.base import Extractor, ExtractorResult, QCWarning
from macaw.extractors.prep import MediaPrepExtractor, VideoPrepExtractor, apply_prep_timing
from macaw.project.cuts import in_cuts, piece_of
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.store.longtable import build_long_rows, concat_long_tables
from macaw.store.schema import Scale

# more of the whole picture than this changing at once is a light switch or a bumped camera
WHOLE_PICTURE_CHANGE = 0.5
PICTURE_NAME = "picture.parquet"

_DESCRIPTION = (
    "Share of the region's pixels whose grey level changed by more than motion.threshold since "
    "the previous frame (motion energy analysis, frame differencing). It grows with the time between frames, so it is "
    "comparable only between videos at the same frame rate (video.fps sets one)."
)
_RAW_DESCRIPTION = (
    "motion_energy before motion.smoothing_s averages it: the share of the region's pixels whose grey level changed by more "
    "than motion.threshold since the previous frame, frame by frame, for filtering of one's own."
)
_PICTURE_CHANGE = (
    "Share of the whole picture of the camera this person's body is read from whose grey level changed by more than "
    "motion.threshold since the previous frame. Above 0.5 is a light switched or a camera bumped, not movement; frames "
    "with a high value can be left out of motion_energy."
)
_PICTURE_FROZEN = (
    "1 where the picture of the camera this person's body is read from is the same as the one before (a stalled "
    "recording), so motion_energy there is 0 whatever the person did; 0 elsewhere."
)
_MISSING_RAW = (
    "Empty in frames of cameras other than the one the setup reads this person's body from, and on that camera's first frame "
    "when the analysed part starts before it, as there is no frame before it to differ from."
)
_MISSING_PICTURE = (
    "Empty on the first frame of the camera this person's body is read from, as there is no frame before it to differ from. "
    "The same values for everyone read from that camera."
)
_MISSING = (
    "Empty in frames of cameras other than the one the setup reads this person's body from, and on that camera's first frame "
    "when the analysed part starts before it, as there is no frame before it to differ from (motion.smoothing_s of three "
    "frames or more fills it in). 0 means no pixel of the region changed by more than motion.threshold grey levels from one "
    "frame to the next (over all the frames motion.smoothing_s averages), as when the person holds still or the picture froze."
)


@register_extractor
class MEAExtractor(Extractor):
    name = "motion.mea"
    version = "0.3.0"
    scale = Scale.FRAME
    group = "motion"
    config_sections = ("motion", "segment", "video", "setup.cameras")
    requires = (MediaPrepExtractor.name, VideoPrepExtractor.name)

    @classmethod
    def wanted_by_default(cls, config) -> bool:
        # a region per person is drawn by the project; named without one, the step says so
        return bool(config.motion.rois)

    def check_available(self) -> None:
        try:
            import cv2  # noqa: F401
        except ImportError as error:
            raise BackendNotAvailableError('motion.mea needs opencv: pip install "pymacaw[vision]"') from error

    def inputs_for(self, recording: Recording) -> list[Path]:
        paths = sorted({item.path for item, _ in self._regions(recording).values()})
        offsets = layout_for(self.config, create=False).offset_table_path(recording.recording_id)
        return paths + ([offsets] if offsets.is_file() else [])

    def _regions(self, recording: Recording) -> dict[str, tuple[object, tuple[int, int, int, int]]]:
        """subject -> (the video their region is drawn on, the region): the camera the setup reads their body from."""
        views = recording.views("body")
        if not views:
            raise UnreadableMediaError(f"{recording.recording_id}: the setup reads no camera here for anyone's body")
        missing = [subject.subject_id for subject in recording.subjects if subject.roi is None]
        if missing:
            raise ConfigError(
                f"{recording.recording_id}: motion.rois has no region for {', '.join(missing)}; draw one per "
                "person as subject_id: [x, y, width, height] in pixels of the camera their body is read from"
            )
        regions = {}
        for subject in recording.subjects:
            video = views.get(subject.subject_id)
            if video is None:
                raise ConfigError(f"{recording.recording_id}: the setup reads no camera for the body of {subject.subject_id}")
            regions[subject.subject_id] = (video, tuple(int(value) for value in subject.roi))
        return regions

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        cfg = self.config.motion
        prep = apply_prep_timing(self.config, recording)
        start, end = prep.t_origin_s, prep.t_origin_s + prep.duration_s
        regions = self._regions(recording)
        warnings: list[QCWarning] = []

        by_video: dict[Path, tuple[object, dict]] = {}
        for subject_id, (item, roi) in regions.items():
            by_video.setdefault(item.path, (item, {}))[1][subject_id] = roi

        frames, pictures = [], []
        for path, (item, rois) in by_video.items():
            fps = item.fps or 0.0
            if fps <= 0:
                raise UnreadableMediaError(f"{path}: no frame rate to convert frames to time")
            # one frame before the part, so its first frame has one to differ from
            first = max(math.floor((start - item.offset_s) * fps) - 1, 0)
            stop = math.ceil((end - item.offset_s) * fps) + 1
            if stop <= first:
                continue
            energy, size = frame_difference_energy(item.frames_path, rois, threshold=cfg.threshold, frames=(first, stop))
            energy["t"] = energy["frame"] / fps + item.offset_s
            energy = energy[(energy["t"] >= start) & (energy["t"] <= end)].copy()
            hidden = np.zeros(len(energy), dtype=bool)
            if prep.cuts:
                # a frame cut out, or the first after one, differs from a black picture, not from what was filmed
                times = energy["t"].to_numpy(dtype=float)
                hidden = in_cuts(times, prep.cuts) | in_cuts(times - 1.0 / fps, prep.cuts)
                energy.loc[hidden, [*rois, "whole_picture"]] = np.nan
                energy.loc[hidden, "identical"] = False
            pictures.append(energy[["frame", "t", "whole_picture", "identical"]].assign(video=item.name))
            warnings += self._clip_warnings(recording, item.name, rois, size)
            n_jumps = int((energy["whole_picture"] > WHOLE_PICTURE_CHANGE).sum())
            if n_jumps:
                warnings.append(
                    self._warning(
                        recording, None, "warn",
                        f"{item.name}: in {n_jumps} frame(s) more than half of the whole picture changed at once "
                        "(lighting or a moved camera); motion energy there is not movement",
                    )
                )
            n_frozen = int(energy["identical"].sum())
            if n_frozen:
                warnings.append(
                    self._warning(
                        recording, None, "warn",
                        f"{item.name}: {n_frozen} frame(s) are the same picture as the one before (a stalled recording); "
                        "motion energy there is 0 whatever the person did",
                    )
                )
            first_frame = energy["whole_picture"].isna()
            for subject_id in rois:
                series = smooth(energy[subject_id], round(cfg.smoothing_s * fps), piece_of(energy["t"], prep.cuts)).mask(hidden)
                if not (series > 0).any():
                    warnings.append(
                        self._warning(recording, subject_id, "warn", f"{item.name}: nothing moved in this person's region")
                    )
                frames.append(
                    build_long_rows(
                        values=pd.DataFrame(
                            {
                                "t_start": energy["t"].to_numpy(),
                                "motion_energy": series.to_numpy(),
                                "motion_energy_raw": energy[subject_id].to_numpy(dtype=float),
                                "picture_change": energy["whole_picture"].to_numpy(dtype=float),
                                "picture_frozen": energy["identical"].astype(float).mask(first_frame).to_numpy(),
                            }
                        ),
                        scale=Scale.FRAME,
                        recording_id=recording.recording_id,
                        source=self.name,
                        entities=recording.entities(),
                        subject_id=subject_id,
                    )
                )

        # for the checks: what changed across the whole picture, not only inside the regions
        directory = workspace / self.name
        directory.mkdir(parents=True, exist_ok=True)
        picture = pd.concat(pictures, ignore_index=True) if pictures else pd.DataFrame(
            columns=["frame", "t", "whole_picture", "identical", "video"]
        )
        picture.to_parquet(directory / PICTURE_NAME, index=False)
        return ExtractorResult(
            rows=concat_long_tables(frames),
            artifacts={PICTURE_NAME: directory / PICTURE_NAME},
            specs=[
                self._spec("motion_energy", _DESCRIPTION, _MISSING, "mean"),
                self._spec("motion_energy_raw", _RAW_DESCRIPTION, _MISSING_RAW, "mean"),
                self._spec("picture_change", _PICTURE_CHANGE, _MISSING_PICTURE, "mean", comparable=True),
                self._spec("picture_frozen", _PICTURE_FROZEN, _MISSING_PICTURE, "mean", comparable=True),
            ],
            warnings=warnings,
        )

    def _spec(self, name: str, description: str, missing: str, aggregation: str, comparable: bool = False) -> FeatureSpec:
        cfg = self.config.motion
        return FeatureSpec(
            name=name,
            description=description,
            unit=None,
            scale=Scale.FRAME,
            group=self.group,
            extractor=self.name,
            extractor_version=self.version,
            params={"threshold": cfg.threshold, "smoothing_s": cfg.smoothing_s},
            interpolation="none",
            aggregation=aggregation,
            missing=missing,
            # a region's share depends on how much of it the person fills; the whole picture is the same for everyone on it
            comparable_across_subjects=comparable,
            validation="synthetic",
        )

    def _clip_warnings(self, recording, camera: str, rois: dict, size: tuple[int, int]) -> list[QCWarning]:
        width, height = size
        return [
            self._warning(
                recording, subject_id, "warn",
                f"{camera}: the region {list(roi)} reaches outside the {width}x{height} picture and was cut to it",
            )
            for subject_id, roi in rois.items()
            if roi[0] < 0 or roi[1] < 0 or roi[0] + roi[2] > width or roi[1] + roi[3] > height
        ]

    def _warning(self, recording: Recording, subject_id, severity: str, message: str) -> QCWarning:
        return QCWarning(
            check=self.name, recording_id=recording.recording_id, subject_id=subject_id, severity=severity, message=message
        )


def frame_difference_energy(
    video_path: Path,
    rois: dict[str, tuple[int, int, int, int]],
    *,
    threshold: int,
    frames: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, tuple[int, int]]:
    """(table, picture size). Per frame (file's own numbering, half-open frames range), the share of each region's pixels
    that changed by more than threshold grey levels, and of the whole picture, and whether the
    picture is identical to the previous one (a stalled recording); NaN on the first."""
    import cv2

    from macaw.extractors.video.pose.backends import _seek

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ExternalToolError(f"could not open video: {video_path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        boxes = {subject: _clip(roi, width, height) for subject, roi in rois.items()}
        empty = [subject for subject, box in boxes.items() if box is None]
        if empty:
            raise ConfigError(f"{video_path.name}: the region for {', '.join(empty)} lies outside the {width}x{height} picture")
        first, stop = frames if frames is not None else (0, None)
        index = _seek(capture, cv2, max(int(first), 0), Path(video_path))
        rows, previous = [], None
        while stop is None or index < stop:
            ok, image = capture.read()
            if not ok:
                break
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            row = {"frame": index}
            if previous is None:
                row.update({subject: np.nan for subject in boxes}, whole_picture=np.nan, identical=False)
            else:
                # OpenCV's own loops on the 8-bit picture, several times faster than the same sums in numpy
                change = cv2.absdiff(grey, previous)
                moved = cv2.threshold(change, threshold, 1, cv2.THRESH_BINARY)[1]
                row["whole_picture"] = cv2.countNonZero(moved) / moved.size
                row["identical"] = cv2.countNonZero(change) == 0
                for subject, (x0, y0, x1, y1) in boxes.items():
                    region = moved[y0:y1, x0:x1]
                    row[subject] = cv2.countNonZero(region) / region.size if region.size else np.nan
            rows.append(row)
            previous = grey
            index += 1
    finally:
        capture.release()
    return pd.DataFrame(rows, columns=["frame", "whole_picture", "identical", *boxes]), (width, height)


def _clip(roi: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int] | None:
    x, y, w, h = roi
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def smooth(series: pd.Series, n_frames: int, pieces=None) -> pd.Series:
    """Centred moving average over n_frames within each part kept (pieces, by row); under two frames leaves the series as it is."""
    if n_frames < 2:
        return series
    if pieces is None:
        return series.rolling(n_frames, center=True, min_periods=1).mean()
    return series.groupby(np.asarray(pieces), sort=False).transform(lambda part: part.rolling(n_frames, center=True, min_periods=1).mean())
