"""Output directory conventions. Every path in the package comes from here.

Two roots. output_dir holds what the science is: the three tables, artifacts, reports,
manifest and the archived config. work_dir holds what only the machine cares about: logs,
job records, cache, the array map. Deleting work_dir entirely costs time and no result,
which is what makes it safe to put on a cluster scratch filesystem.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from macaw.config.schema import MacawConfig

RESOLVED_FILENAME = "resolved_config.yaml"


@dataclass(frozen=True)
class Layout:
    output_dir: Path
    work_dir: Path

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / ".cache"

    @property
    def logs_dir(self) -> Path:
        return self.work_dir / "logs"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def analysis_dir(self) -> Path:
        return self.output_dir / "analysis"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "manifest.json"

    @property
    def resolved_config_path(self) -> Path:
        return self.output_dir / RESOLVED_FILENAME

    @property
    def job_db_path(self) -> Path:
        # a directory of per-task files, not a database file; see execution/job_db.py
        return self.work_dir / "jobs"

    # manifest entries and QC warnings arrive from concurrent extractors just like feature
    # rows do, so they are written as fragments and merged by whoever reads them
    def manifest_fragment_path(self, recording_id: str, extractor: str) -> Path:
        return self.recording_dir(recording_id) / "manifest" / f"{extractor}.json"

    def warnings_path(self, recording_id: str, extractor: str) -> Path:
        return self.recording_dir(recording_id) / "warnings" / f"{extractor}.json"

    def completion_path(self, recording_id: str, extractor: str) -> Path:
        """The cache key a finished task was made under; resume trusts the outputs only while it still matches."""
        return self.recording_dir(recording_id) / "done" / f"{extractor}.key"

    def stamps(self, recording_id: str, *extractors: str) -> list[Path]:
        """The completion stamps of those steps that have run, as inputs: each changes whenever its step's output does."""
        return [path for name in extractors if (path := self.completion_path(recording_id, name)).is_file()]

    @property
    def unfinished_dir(self) -> Path:
        return self.work_dir / "unfinished"

    def answers_path(self, recording_id: str, extractor: str) -> Path:
        """A language model's answers for a step, kept past its end, so a rerun that asks the same questions asks none."""
        return self.cache_dir / "answers" / recording_id / f"{extractor}.jsonl"

    def unfinished_path(self, recording_id: str, extractor: str) -> Path:
        """What a task that has not finished keeps for its next try; gone once it finishes."""
        return self.unfinished_dir / recording_id / extractor

    @property
    def recordings_dir(self) -> Path:
        return self.output_dir / "recordings"

    def recording_dir(self, recording_id: str) -> Path:
        return self.recordings_dir / recording_id

    def offset_table_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "offsets.json"

    # offsets of the signals table's files that a person set or kept, beside the ones signals.align finds
    def signal_offsets_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "signal_offsets.json"

    # a yardstick a person measured on a video frame; read only when exporting and reporting
    def scale_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "scale.json"

    # the same for a calibration clip, which serves every recording that names it
    def calibration_scale_path(self, clip: str) -> Path:
        return self.output_dir / "calibration" / f"{clip}.json"

    # the cameras macaw calibrate-cameras found from a folder of board clips
    def camera_setup_path(self, setup: str) -> Path:
        return self.output_dir / "calibration" / f"{setup}.toml"

    # who is who on each camera, as a person clicked it on a frame; an input to pose.keypoints
    def names_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "names.json"

    # namings in doubt a person looked at and kept as they stood; read only by the review gate
    def camera_owners_accepted_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "camera_owners_accepted.json"

    # which diarized voice on a shared microphone is whom, as a person named them; an input to text.asr
    def voice_owners_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "voice_owners.json"

    # on a shared microphone whose voices a person found mixed: the stretches given to another person; an input to text.asr
    def line_speakers_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "line_speakers.json"

    # that a person heard nobody else where the software found a further voice
    def further_voice_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "further_voice.json"

    def decided_on_path(self, recording_id: str, fingerprint: str) -> Path:
        """A copy of a diarization that voices, lines or a further voice were decided on."""
        return self.recording_dir(recording_id) / "decided_on" / f"diarization_{fingerprint}.parquet"

    def decided_boxes_path(self, recording_id: str, fingerprint: str) -> Path:
        """Each person's boxes on a camera when a person kept its naming as it stood."""
        return self.recording_dir(recording_id) / "decided_on" / f"pose_{fingerprint}.parquet"

    def decided_outline_path(self, recording_id: str, fingerprint: str) -> Path:
        """A thing's box on each frame it was followed in view when a person kept its start as found by name."""
        return self.recording_dir(recording_id) / "decided_on" / f"objects_{fingerprint}.parquet"

    # frames a person labelled with whom or what each person looks at; gaze.target's check, and its angles backend's input
    def gaze_labels_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "gaze_labels.json"

    # where a person started a thing to follow, said it is not on a camera, or kept the start found by its name
    def objects_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "objects.json"

    # what a person noted while reviewing it, such as a part to cut or a step to run again
    def review_notes_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "review_notes.json"

    # the transcript a person corrected in ELAN; when there, text.asr reads it instead of recognising speech
    def corrected_transcript_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "transcript_corrected.eaf"

    # who corrected it and when
    def corrected_transcript_stamp_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "transcript_corrected.json"

    # the recogniser's transcript and words as they were when a person's correction first replaced them
    def recognised_transcript_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "transcript_recognised.parquet"

    def recognised_words_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "words_recognised.parquet"

    # the three tables are directories of parquet files, one per writer; store/_io.py
    # explains why a single file cannot survive concurrent extractors
    def long_table_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "features"

    def keypoints_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "keypoints"

    def body_model_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "body_model"

    def annotations_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "annotations"

    def step_annotations_path(self, recording_id: str, extractor: str) -> Path:
        return self.annotations_path(recording_id) / f"{extractor}.parquet"

    # the steps' summaries again over each named segment, beside the long table rather than in it
    def segment_rows_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "segments"

    # people's own coding brought in with macaw import-codes, beside the parts the steps write
    def imported_codes_path(self, recording_id: str) -> Path:
        return self.annotations_path(recording_id) / "imported.parquet"

    # which person and tier each coder's file brought in, so importing the file again replaces all of them
    def imported_sources_path(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "imported_sources.json"

    # beside the steps' files, so a rerun of the model pass leaves people's decisions alone
    def reviewed_codes_path(self, recording_id: str) -> Path:
        return self.annotations_path(recording_id) / "reviewed.parquet"

    def human_made(self, recording_id: str) -> list[Path]:
        """What people did by hand in a recording's folder, which no rerun gives back."""
        return [
            self.offset_table_path(recording_id),  # offsets set or accepted by hand sit beside computed ones
            self.signal_offsets_path(recording_id),
            self.names_path(recording_id),
            self.camera_owners_accepted_path(recording_id),
            self.voice_owners_path(recording_id),
            self.line_speakers_path(recording_id),
            self.line_speakers_path(recording_id).with_name(f"{self.line_speakers_path(recording_id).stem}_lines.csv"),
            self.further_voice_path(recording_id),
            *sorted(self.decided_on_path(recording_id, "x").parent.glob("diarization_*.parquet")),
            *sorted(self.decided_boxes_path(recording_id, "x").parent.glob("pose_*.parquet")),
            *sorted(self.decided_outline_path(recording_id, "x").parent.glob("objects_*.parquet")),
            self.gaze_labels_path(recording_id),
            self.objects_path(recording_id),
            self.corrected_transcript_path(recording_id),
            self.corrected_transcript_stamp_path(recording_id),
            # no run gives the recogniser's back while the correction stands
            self.recognised_transcript_path(recording_id),
            self.recognised_words_path(recording_id),
            self.scale_path(recording_id),
            self.imported_codes_path(recording_id),
            self.imported_sources_path(recording_id),
            self.reviewed_codes_path(recording_id),
            self.look_checks_path(recording_id),
            self.review_notes_path(recording_id),
        ]

    def artifacts_dir(self, recording_id: str, extractor: str) -> Path:
        return self.recording_dir(recording_id) / "artifacts" / extractor

    def qc_report_path(self, recording_id: str | None = None) -> Path:
        if recording_id is None:
            return self.reports_dir / "qc_project.html"
        return self.reports_dir / f"qc_{recording_id}.html"

    def status_path(self) -> Path:
        return self.reports_dir / "status.csv"

    def qc_dir(self, recording_id: str) -> Path:
        return self.recording_dir(recording_id) / "qc"

    # what a model that reads pictures said about the review frames, and what people said about the model
    def look_path(self, recording_id: str) -> Path:
        return self.qc_dir(recording_id) / "look.json"

    def look_checks_path(self, recording_id: str) -> Path:
        return self.qc_dir(recording_id) / "look_checks.json"

    def transcript_check_path(self, recording_id: str) -> Path:
        return self.qc_dir(recording_id) / "transcript_check.json"

    # rendered frames are something to look at, not a result, so they stay out of output_dir
    def renders_dir(self, recording_id: str) -> Path:
        return self.work_dir / "renders" / recording_id

    # a small copy of a recording to play in the workbench, made when someone marks segments on it
    def preview_path(self, recording_id: str) -> Path:
        return self.work_dir / "previews" / f"{recording_id}.mp4"

    def review_queue_path(self) -> Path:
        return self.output_dir / "review_queue.parquet"


def make_layout(
    output_dir: Path, work_dir: Path | None = None, *, create: bool = True
) -> Layout:
    output_dir = Path(output_dir)
    layout = Layout(output_dir, Path(work_dir) if work_dir else output_dir)
    if create:
        for directory in (
            layout.output_dir,
            layout.work_dir,
            layout.logs_dir,
            layout.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
    return layout


def layout_for(config: "MacawConfig", *, create: bool = True) -> Layout:
    return make_layout(config.project.output_dir, config.project.work_dir, create=create)


def new_execution_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
