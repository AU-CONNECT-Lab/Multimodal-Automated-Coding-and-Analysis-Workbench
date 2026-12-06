"""Whole recordings, or named segments of them, rated on scales by a language model: one scale per request, asked
several times, the median answer kept as the score."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from macaw.coding.llm.backends import (
    KeptAnswers, LLMBackend, concurrency_params, request_key, resolve_llm_backend, run_in_order, seed_caveat,
)
from macaw.coding.llm.evidence import EVIDENCE_NAME, SHOWN_FRAME_COLUMNS, evidence_table, evidence_warnings
from macaw.coding.llm.judge import prosody_rows_file, video_length, voice_figures
from macaw.coding.llm.notes import NOTE_KEYS, given_note, notes_by_key, notes_params
from macaw.coding.llm.parsing import parse_rating
from macaw.coding.llm.prompts import PICTURE_MARK, VOICE, build_rating_prompt
from macaw.coding.llm.rating_frames import (
    CROP_NAME, FRAME_COLUMNS, FRAMES_NAME, GIVEN, NO_POSE, PEOPLE, PREVIEW_NAME, body_boxes, borrowed_moment, crop_for,
    frame_camera, frame_times, nearest_frame_cut, on_kept_frames, picture_size, read_borrowed, sides_of, take_frames, write_preview,
)
from macaw.coding.llm.rating_masks import KEPT_FRAMES, KEPT_NAME, MASK_VERSION, WIDEN, PeopleKept, kept_told
from macaw.coding.scales import RatingScale, ScaleExample, ScaleSet, read_examples, read_scales, validate_scales
from macaw.config.hashing import canonical
from macaw.config.schema import NO_TRANSCRIPT, RUN_ONLY_KEYS, LLMSection, MacawConfig, RatingFrames, RatingVersion
from macaw.exceptions import (
    BackendNotAvailableError, CodebookError, ConfigError, InputNotFoundError, LLMBackendError, RecordingNotFoundError,
    UnreadableMediaError,
)
from macaw.extractors import register_extractor
from macaw.extractors.audio.content.asr import (
    CORRECTED_CHECK, TRANSCRIPT_NAME, WORDS_NAME, ASRExtractor, cut_transcript, read_transcript, read_words,
)
from macaw.extractors.audio.content.diarization import OTHER, SHARED_MODE
from macaw.extractors.audio.prosody.frame import FrameProsodyExtractor
from macaw.extractors.base import Backend, Extractor, ExtractorResult, QCWarning, distribution_version
from macaw.extractors.prep import (
    PREP_INFO_NAME, VIDEO_INFO_NAME, MediaPrepExtractor, VideoPrepExtractor, apply_prep_timing, cuts_of, load_prep, load_video_prep,
)
from macaw.project.cuts import in_cuts, kept_seconds, kept_spans, piece_of
from macaw.project.layout import layout_for
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording, build_recording, detect_recordings
from macaw.project.segments import segments_of
from macaw.store.longtable import build_long_rows
from macaw.store.schema import Scale
from macaw.turns.talk import clip_talk, talk_inputs, talk_spans, voice_gaps, voices_time_talk
from macaw import people_tables

RATE_STEP = "coding.rate."
POSE_REVIEW = "pose.review"
RATINGS_NAME = "ratings.parquet"
ANSWERS_NAME = "answers.parquet"
PROMPTS_NAME = "prompts.parquet"
# where the frames are taken to in the workspace
FRAMES_DIR = "frames"
# the segment column of a rating of the whole analysed window
WHOLE = ""
CUT_OFF = "cut off"
_EDGE_S = 1e-3
# an answer that lists its evidence first runs longer
_EVIDENCE_ROOM = 1024
# words in Latin letters; any other character but a space counts alone, as in scripts written without spaces
_DIGIT, _WORD, _SYMBOL = re.compile(r"\d"), re.compile(r"[A-Za-zÀ-ɏ]+"), re.compile(r"[^\sA-Za-zÀ-ɏ\d]")

RATING_COLUMNS = [
    "recording_id", "segment", "t_start", "t_end", "scale", "person", "rater", "score", "score_sd", "score_min", "score_max",
    "n_answers", "n_asked", "not_rated",
]
ANSWER_COLUMNS = [
    "recording_id", "segment", "scale", "rater", "sample", "score", "problem", "reason", "answer", "prompt_tokens",
    "completion_tokens", "reasoning_tokens", "seconds", "n_evidence", "n_evidence_lines", "n_evidence_frames",
    "n_evidence_frames_same_words", "evidence_problem",
]
_COUNTS = ("prompt_tokens", "completion_tokens", "reasoning_tokens")
PROMPT_COLUMNS = ["recording_id", "segment", "scale", "rater", "system", "user"]
_MISSING = (
    "Empty for a recording where this rating asked the model nothing: its transcript is recognised and no person corrected "
    "this one, nothing was said in the parts it rates (shown frames alone, no frame of the video falls in them), or none of "
    "the segments it names lies in the analysed part. 0 means every answer gave a whole score in the scale's range."
)
# the lines of a version shown frames alone
NO_LINES = pd.DataFrame({
    "line": pd.Series(dtype="int64"), "speaker": pd.Series(dtype=object), "t_start": pd.Series(dtype=float), "t_end": pd.Series(dtype=float),
    "text": pd.Series(dtype=object),
})


class Prompt(NamedTuple):
    """One scale asked about one part: the text sent, and the numbered lines it shows."""

    segment: str
    start: float
    end: float
    scale: RatingScale
    system: str
    user: str
    lines: pd.DataFrame
    # the frames the user part marks, in its order
    pictures: tuple[bytes, ...] = ()
    # with frames, those shown by number: frame, t, from_recording, from_t
    frames: pd.DataFrame | None = None


class Shot(NamedTuple):
    """A rating's frames for one recording: the moments each part and scale shows, the file shown at each (segment, moment),
    where each was taken, and how they were cut."""

    wanted: dict[tuple[str, str], list[float]]
    names: dict[tuple[str, float], str]
    pictures: dict[str, bytes]
    table: pd.DataFrame
    crop: dict
    taken_from: dict[tuple[str, float], tuple[str, float]]
    # what the frames are and how they were cut, for the quality report, after their number
    told: str = ""
    # whose frames they are, where another recording lends them, and the (segment, moment) falling in its stretches cut out
    lent: str = ""
    blacked: frozenset = frozenset()
    # each part's people left to right in its frames, empty where that is not said
    sides: dict[str, list[str]] | None = None
    # with people kept: a row per moment and person on how they were kept, and the people kept
    kept: pd.DataFrame | None = None
    kept_people: tuple[str, ...] = ()

    def asked_only(self, asked: set[tuple[str, str]]) -> int:
        """Leaves shown and numbered only the frames of the (segment, scale) a prompt went out for; how many moments those are."""
        unasked = ~pd.Series(list(zip(self.table["segment"], self.table["scale"]))).isin(asked).to_numpy()
        self.table.loc[unasked, "shown"] = False
        self.table.loc[unasked, "number"] = pd.NA
        return int(len(self.table.loc[self.table["shown"].astype(bool), ["segment", "t"]].drop_duplicates()))

    def sent_only(self, folder: Path) -> None:
        """With the people kept: the frames no prompt went out with leave the folder and the table, and each part is told
        of by those sent; a part or scale left unrated has its frames taken all the same."""
        sent = self.table[self.table["shown"].astype(bool)]
        files = set(sent["frame"].dropna())
        for path in folder.iterdir():
            if path.name not in files:
                path.unlink()
        self.kept.drop(self.kept.index[~self.kept["file"].isin(files)], inplace=True)
        self.kept.reset_index(drop=True, inplace=True)
        # each moment is told of under the first part it falls in, as when it was taken
        parts = dict(sent.sort_values(["segment", "from_t"]).drop_duplicates("from_t")[["from_t", "segment"]].itertuples(index=False))
        told = kept_told(self.kept, parts, self.crop["kept"]["model"])
        self.crop["kept"]["parts"] = [{"segment": segment, "said": text} for segment, text in told]

    def moments_told(self, asked: set[tuple[str, str]]) -> list[tuple[str, str, str]]:
        """(check, severity, message) on the moments of the (segment, scale) a prompt went out for that show no frame or
        were taken again from the start of the lending recording's part."""
        sent = pd.Series(list(zip(self.table["segment"], self.table["scale"]))).isin(asked).to_numpy()
        moments = self.table[sent].drop_duplicates(["segment", "t"])
        missing = moments[moments["frame"].isna()]
        blacked = sum((segment, t) in self.blacked for segment, t in zip(missing["segment"], missing["t"]))
        told = []
        if self.lent:
            wrapped = int(moments["wrapped"].astype(bool).sum())
            lender = moments["from_recording"].iloc[0] if len(moments) else ""
            again = f"; {wrapped} of them were taken again from the start of {lender}'s part, which is shorter" if wrapped else ""
            told.append(("rating_frames_borrowed", "info", self.lent + again))
        if len(missing) - blacked:
            told.append(("rating_frames_unseen", "info", f"{len(missing) - blacked} of {len(moments)} moments fall where the video does not reach and show no frame."))
        if blacked:
            lender = moments["from_recording"].iloc[0]
            told.append(("rating_frames_lent_cut", "info", f"{blacked} of {len(moments)} moments fall in a stretch cut out of {lender}, whose copy is black there, and show no frame."))
        return told

    def shown(self, segment: str, scale: str) -> tuple[list[tuple[float, str]], pd.DataFrame]:
        """(moment, file) of each frame a part and scale shows, and the same numbered as the prompt numbers them."""
        frames = [(moment, self.names[(segment, moment)]) for moment in self.wanted.get((segment, scale), []) if (segment, moment) in self.names]
        rows = [(number, moment, *self.taken_from[(segment, moment)]) for number, (moment, _) in enumerate(frames, 1)]
        return frames, pd.DataFrame(rows, columns=SHOWN_FRAME_COLUMNS)


class RatingExtractor(Extractor):
    """Never registered itself: each version under coding.ratings is a step of its own."""

    name = "coding.rate"
    version = "0.7.0"
    scale = Scale.RECORDING
    group = "coding"
    requires = (ASRExtractor.name, MediaPrepExtractor.name)
    rating: str = ""

    @classmethod
    def settings(cls, config: MacawConfig) -> tuple[RatingVersion, LLMSection]:
        if cls.rating not in config.coding.ratings:
            raise ConfigError(f"coding.ratings has no version {cls.rating}")
        return config.coding.rating_settings(cls.rating)

    @classmethod
    def wanted_by_default(cls, config: MacawConfig) -> bool:
        return cls.rating in config.coding.ratings

    @classmethod
    def dependencies(cls, config: MacawConfig) -> tuple[str, ...]:
        if cls.rating not in config.coding.ratings:
            return cls.requires
        own, cfg = cls.settings(config)
        # shown the frames alone, it waits for no transcript and no voice to be named
        heard = cls.requires if own.transcript != NO_TRANSCRIPT else (MediaPrepExtractor.name,)
        framed = (VideoPrepExtractor.name,) if own.frames is not None else ()
        # the people kept are those named on the camera, so it waits for a person to have named them
        named = (POSE_REVIEW,) if own.frames is not None and own.frames.keep else ()
        return heard + ((FrameProsodyExtractor.name,) if {"pitch", "loudness"} & set(cfg.show) else ()) + framed + named

    @classmethod
    def ordered_after(cls, config: MacawConfig) -> tuple[str, ...]:
        """After the people are named on the camera, who place the frames' crop and sides; without them, neither."""
        frames = cls.settings(config)[0].frames if cls.rating in config.coding.ratings else None
        return cls.runs_after + (("pose.keypoints",) if frames is not None else ())

    @classmethod
    def resources(cls, config: MacawConfig) -> str:
        return "gpu_standard" if cls.settings(config)[1].is_local() else cls.resource_profile

    def check_available(self) -> None:
        own, cfg = self.settings(self.config)
        scales = self.scale_set()
        self.examples()
        if own.excerpts is not None:
            read_excerpts(own.excerpts, scales)
        if own.frames is not None and own.frames.from_ is not None:
            listed = read_borrowed(own.frames.from_)
            project = self.config.project
            known = {*detect_recordings(project.raw_dir, project.recording_pattern, project.recording_prefix), *project.excluded_recordings}
            # a misspelt recording would be shown its own frames without a word
            unknown = sorted({*listed, *listed.values()} - known)
            if unknown:
                raise ConfigError(f"{own.frames.from_} names recordings this project does not have: {', '.join(unknown)}")
        backend = resolve_llm_backend(cfg)
        if own.frames is not None and not backend.is_local:
            raise ConfigError(
                f"{self.name} shows frames of the video, which go only to a model on this machine or the lab's own server "
                f"(ollama, vllm, llamacpp); {cfg.provider} would send them to its company's servers"
            )
        backend.check_available()
        if own.frames is not None and backend.reads_pictures() is False:
            raise BackendNotAvailableError(f"{self.name} shows frames of the video, but {cfg.model} on {backend.name} does not read pictures")
        if own.frames is not None and own.frames.keep:
            from macaw.extractors.hub import check_hub_model

            tracker, model = self.outliner()
            check_hub_model(model or tracker.default_model, "objects.tracker_model")

    def outliner(self):
        """The tracker whose image model outlines the people kept, as objects.tracker sets it, and its model."""
        from macaw.extractors.video.objects.track import object_models, resolve_tracker

        models = object_models(self.config.objects)
        return resolve_tracker(models.tracker), models.tracker_model

    @classmethod
    def fetches(cls, config: MacawConfig) -> bool:
        """Only a version keeping the people fetches the model that outlines them."""
        return cls.rating in config.coding.ratings and (frames := cls.settings(config)[0].frames) is not None and bool(frames.keep)

    def prefetch(self) -> None:
        own, _ = self.settings(self.config)
        if own.frames is not None and own.frames.keep:
            tracker, model = self.outliner()
            tracker.prefetch(model=model)

    def examples(self) -> dict[str, list[ScaleExample]]:
        """The examples people rated, by scale; none without an examples file."""
        own, _ = self.settings(self.config)
        if own.examples is None:
            return {}
        return read_examples(own.examples, self.scale_set(), [*self.config.project.roles, OTHER])

    def marked(self, recording_id: str) -> dict[str, list[tuple[float, float]]] | None:
        """Each scale's stretches marked for this recording in the excerpts table; None without one."""
        own, _ = self.settings(self.config)
        if own.excerpts is None:
            return None
        rows = read_excerpts(own.excerpts, self.scale_set())
        rows = rows[rows["recording"] == recording_id].sort_values(["scale", "start_s", "end_s"])
        return {scale: list(zip(group["start_s"], group["end_s"])) for scale, group in rows.groupby("scale", sort=True)}

    def lender_settings(self, lender: str) -> MacawConfig:
        """The settings the other recording's own steps run with, which choose its camera."""
        from macaw.execution.runner import recording_settings

        made = self.__dict__.setdefault("_lent", {})
        if lender not in made:
            made[lender] = recording_settings(self.config, lender)
        return made[lender]

    def lender(self, recording_id: str) -> str | None:
        """The recording whose frames this one is shown, as frames.from gives; None for its own."""
        own, _ = self.settings(self.config)
        if own.frames is None or own.frames.from_ is None:
            return None
        return read_borrowed(own.frames.from_).get(recording_id)

    def scale_set(self) -> ScaleSet:
        own, _ = self.settings(self.config)
        scales = read_scales(own.scales)
        problems = validate_scales(scales, list(self.config.project.roles))
        if problems:
            raise CodebookError(f"{own.scales}: " + "; ".join(problems))
        return scales

    def inputs_for(self, recording: Recording) -> list[Path]:
        own, cfg = self.settings(self.config)
        rid = recording.recording_id
        layout = layout_for(self.config, create=False)
        heard = own.transcript != NO_TRANSCRIPT
        read = (transcript_files(self.config, rid, own.transcript) or ()) if heard else ()
        inputs = [*read, layout.artifacts_dir(rid, MediaPrepExtractor.name) / PREP_INFO_NAME]
        if own.transcript == "recognised" and layout.corrected_transcript_path(rid).is_file():
            inputs.append(layout.corrected_transcript_path(rid))
        voice = prosody_rows_file(self.config, rid)
        if {"pitch", "loudness"} & set(cfg.show) and voice.is_file():
            inputs.append(voice)
        if own.frames is not None:
            lender = self.lender(rid)
            inputs += self._frame_inputs(recording) if lender is None else self._lender_inputs(lender, rid)
        return inputs + talk_inputs(self.config, rid, by_voices=self.timed_by_voices(rid))

    def _frame_inputs(self, recording: Recording) -> list[Path]:
        """The videos, offsets and named bodies the frames of recording are taken and cut by."""
        layout = layout_for(self.config, create=False)
        rid = recording.recording_id
        # the offset table moves every frame on the recording clock; the named bodies set the crop and the sides
        offsets = layout.offset_table_path(rid)
        inputs = sorted(item.path for item in recording.media if item.kind == "video")
        inputs += [offsets] if offsets.is_file() else []
        keypoints = layout.keypoints_path(rid) / "pose.keypoints.parquet"
        return inputs + ([keypoints] if keypoints.exists() else [])

    def _lender_inputs(self, lender: str, recording_id: str) -> list[Path]:
        """The other recording's files its frames are taken by, its prepared copies' records among them."""
        layout = layout_for(self.config, create=False)
        made = [
            layout.artifacts_dir(lender, MediaPrepExtractor.name) / PREP_INFO_NAME, layout.artifacts_dir(lender, VideoPrepExtractor.name) / VIDEO_INFO_NAME,
        ]
        made = [path for path in made if path.is_file()]
        try:
            other = build_recording(lender, self.lender_settings(lender))
        except RecordingNotFoundError:
            # the run itself says so
            return made
        return made + self._frame_inputs(other)

    def timed_by_voices(self, recording_id: str) -> bool:
        """Whether the pause or overlap before each line comes from the voices: shown, on a shared microphone, for the
        recogniser's lines."""
        own, cfg = self.settings(self.config)
        return "timing" in cfg.show and self.config.text.diarization == SHARED_MODE and (
            own.transcript == "recognised" or voices_time_talk(self.config, recording_id)
        )

    @classmethod
    def notes_settings(cls, config: MacawConfig) -> tuple[str, LLMSection]:
        """Where its notes_by comes from, and the model settings that hold it."""
        return notes_by_key(config, "ratings", cls.rating), cls.settings(config)[1]

    def prompt_note(self, recording: Recording) -> str:
        where, cfg = self.notes_settings(self.config)
        return given_note(cfg, recording.entities(), where)

    def extra_key(self, recording: Recording) -> str:
        """The note this recording's prompts hold, and where its segments lie."""
        own, _ = self.settings(self.config)
        named = {segment.name: segment for segment in segments_of(self.config, recording.recording_id)}
        segments = [[name, named[name].start_s, named[name].end_s] for name in own.segments if name in named]
        key = {"note": self.prompt_note(recording), "segments": segments}
        if self.timed_by_voices(recording.recording_id):
            # the pause shown before each line is cut from talk timed by the voices
            key["min_voice_s"] = self.config.turns.min_voice_s
        marked = self.marked(recording.recording_id)
        # only this recording's stretches, so marking another recording rates only that one again
        if marked is not None:
            key["excerpts"] = {scale: [list(span) for span in spans] for scale, spans in marked.items()}
        lender = self.lender(recording.recording_id)
        if own.frames is not None and lender is None and any(item.kind == "video" for item in recording.media):
            # the setup's choice of camera decides the frames
            key["camera"] = frame_camera(recording).name
        if own.frames is not None and own.frames.keep:
            from macaw.extractors.video.objects.track import object_models

            models = object_models(self.config.objects)
            # the model outlining the people decides the frames, the open one standing in for SAM 3 included
            key["keep"] = {
                "people": MASK_VERSION, "tracker": models.tracker, "model": models.tracker_model, "transformers": distribution_version("transformers"),
            }
        if lender is not None:
            # only this recording's row of the table, and where the other recording's parts lie and how they are cut
            spans = {segment.name: [segment.start_s, segment.end_s] for segment in segments_of(self.config, lender)}
            try:
                # the other recording's own setup chooses its camera
                camera = frame_camera(build_recording(lender, self.lender_settings(lender))).name
            except (RecordingNotFoundError, UnreadableMediaError):
                camera = None   # the run itself says so
            key["frames_from"] = {
                "recording": lender, "segments": {name: spans.get(name) for name in own.segments},
                "cut": canonical(self._lender_cut(lender, recording.recording_id)), "camera": camera,
            }
        return canonical(key)

    def _lender_cut(self, lender: str, recording_id: str) -> dict:
        """How the other recording's frames are cut, crop and margin: as its own settings cut this rating's frames, with a
        box of its own or the project's way; a box only this recording's settings give belongs to this recording's camera."""
        theirs = self.settings(self.lender_settings(lender))[0].frames
        if theirs is not None:
            return {"crop": theirs.crop, "margin": theirs.margin}
        ours = self.settings(self.config)[0].frames
        return {"crop": PEOPLE if isinstance(ours.crop, tuple) else ours.crop, "margin": ours.margin}

    def backend_info(self) -> tuple[str | None, str | None]:
        backend = resolve_llm_backend(self.settings(self.config)[1])
        return backend.name, backend.model_version()

    def backends(self) -> list[Backend]:
        return [resolve_llm_backend(self.settings(self.config)[1])]

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        # a segment is rated only when a version names it, since each asks the model again
        return pd.DataFrame()

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        own, cfg = self.settings(self.config)
        scales = self.scale_set()
        backend = resolve_llm_backend(cfg)
        rid = recording.recording_id
        warnings: list[QCWarning] = []

        def note(check: str, severity: str, message: str) -> None:
            warnings.append(QCWarning(check=check, recording_id=rid, subject_id=None, severity=severity, message=message))

        # (segment, start, end, scales, why) for what was not asked, so each shows as a row without a score
        skipped: list[tuple] = []
        every = [scale.scale for scale in scales.scales]
        if backend.reporting:
            note("rating_cloud", "info", rating_notice(self.name, backend))
        heard = own.transcript != NO_TRANSCRIPT
        files = transcript_files(self.config, rid, own.transcript) if heard else None
        parts = [] if heard and files is None else self._parts(recording, note, skipped, every)
        if not heard:
            note("rating_frames_only", "info", "this rating was shown only frames of the video: no transcript, no sound, no timing or voice of any line")
        elif files is None:
            note("rating_skipped", "info", "no person corrected this transcript, so the recogniser's is the one in use, which the other ratings read")
            skipped.append((WHOLE, np.nan, np.nan, every, "no person corrected the transcript"))
        elif not files[0].is_file():
            raise InputNotFoundError(
                f"{rid}: the recogniser's transcript was not kept when the correction came in. Run macaw transcript reset -r {rid}, "
                f"run text.asr again, then import the corrected file again"
            )
        prompts = []
        told = self.prompt_note(recording)
        examples = self.examples()
        marked = self.marked(rid)
        shot = self._shoot(recording, parts, scales, marked, workspace, note) if own.frames is not None and parts else None
        if parts:
            cuts = cuts_of(self.config, rid)
            lines = words = talk = None
            if heard:
                transcript = read_transcript(files[0])
                # a transcript kept from before a stretch was cut out still has its lines
                lines = rating_lines(transcript)
                lines = lines[~in_cuts((lines["t_start"].to_numpy(dtype=float) + lines["t_end"].to_numpy(dtype=float)) / 2.0, cuts)].reset_index(drop=True)
                words = read_words(files[1]) if files[1].is_file() else pd.DataFrame()
                talk = talk_spans(self.config, rid, transcript, words, by_voices=True)[0] if self.timed_by_voices(rid) else None
                if set(VOICE) & set(cfg.show):
                    lines = voice_figures(self.config, rid, lines, cfg.show)
            people = [subject.subject_id for subject in recording.subjects]
            for segment, start, end in parts:
                shown = part_lines(lines, words, start, end, talk, cuts) if heard else NO_LINES
                if heard and shown.empty:
                    note("rating_skipped", "info", f"nothing was said in {segment or 'the analysed window'}, so it was not rated")
                    skipped.append((segment, start, end, every, "nothing was said"))
                    continue
                unmarked, unseen = [], []
                for scale in scales.scales:
                    asked = shown if marked is None or not heard else excerpt_lines(shown, marked.get(scale.scale, []), cuts)
                    if asked.empty and heard:
                        unmarked.append(scale.scale)
                        continue
                    frames, numbered = shot.shown(segment, scale.scale) if shot else ([], None)
                    if not frames and not heard:
                        unseen.append(scale.scale)
                        continue
                    system, user = build_rating_prompt(
                        scale, asked, people=people, minutes=kept_seconds(cuts, start, end) / 60.0, show=cfg.show, notes=told, reasons=cfg.reasons,
                        evidence=own.evidence, examples=examples.get(scale.scale, ()), excerpts=marked is not None,
                        start=start, end=end, frames=frames, every_s=own.frames.every_s if own.frames else None,
                        cropped={PEOPLE: "people", GIVEN: "box"}.get(shot.crop["source"]) if shot else None,
                        spans=marked.get(scale.scale, []) if marked is not None else None, transcript=heard,
                        sides=shot.sides.get(segment, []) if shot else (), kept=shot.kept_people if shot else (),
                    )
                    pictures = tuple(shot.pictures[name] for name in PICTURE_MARK.findall(user)) if shot else ()
                    prompts.append(Prompt(segment, start, end, scale, system, user, asked, pictures, numbered))
                if unmarked:
                    skipped.append((segment, start, end, unmarked, "the excerpts table marks no stretch with a line in it"))
                    note(
                        "rating_skipped", "info",
                        f"the excerpts table marks no stretch with a line in it for {', '.join(unmarked)} in this recording, so "
                        f"{'that scale was' if len(unmarked) == 1 else 'those scales were'} not rated",
                    )
                if unseen:
                    why = "the excerpts table marks no stretch with a frame in it" if marked is not None else "no frame of the video falls in it"
                    skipped.append((segment, start, end, unseen, why))
                    where = "the stretches the excerpts table marks" if marked is not None else segment or "the analysed window"
                    note(
                        "rating_skipped", "info",
                        f"no frame of the video falls in {where} for {', '.join(unseen)}, so {'that scale was' if len(unseen) == 1 else 'those scales were'} not rated",
                    )
        if shot is not None:
            asked = {(prompt.segment, prompt.scale.scale if marked is not None else "") for prompt in prompts}
            shown = shot.asked_only(asked)
            if shot.kept is not None:
                shot.sent_only(workspace / FRAMES_DIR)
            if shot.told:
                note("rating_frames", "info", f"{shown} {shot.told}")
            for check, severity, message in shot.moments_told(asked):
                note(check, severity, message)
            for part in shot.crop.get("kept", {}).get("parts", []):
                note("rating_frames_kept", "info", f"{part['segment'] or 'the analysed window'}: {part['said']}")
        kept = layout_for(self.config, create=False).answers_path(rid, self.name)
        counted = partial(picture_cost, backend, prompts, note) if any(prompt.pictures for prompt in prompts) else None
        answers = ask(prompts, backend, cfg, kept, room=_EVIDENCE_ROOM if own.evidence else 0, picture_tokens=counted)
        answers.insert(0, "recording_id", rid)
        answers.insert(3, "rater", self.rating)
        ratings = rating_table(answers, prompts, self.rating, recording, skipped, scales)
        warnings += answer_warnings(answers, ratings, cfg, backend, rid)

        paths = {name: workspace / name for name in (RATINGS_NAME, ANSWERS_NAME, PROMPTS_NAME)}
        if own.evidence:
            evidence, answers = evidence_table(answers, prompts)
            warnings += evidence_warnings(evidence, answers, rid)
            paths[EVIDENCE_NAME] = workspace / EVIDENCE_NAME
            evidence.to_parquet(paths[EVIDENCE_NAME], index=False)
        else:
            empty = {name: pd.array([pd.NA] * len(answers), dtype="Int64") for name in ANSWER_COLUMNS if name.startswith("n_evidence")}
            answers = answers.assign(**empty, evidence_problem=pd.NA)
        if shot is not None:
            paths[FRAMES_NAME] = workspace / FRAMES_NAME
            shot.table.to_parquet(paths[FRAMES_NAME], index=False)
            paths[CROP_NAME] = workspace / CROP_NAME
            paths[CROP_NAME].write_text(json.dumps(shot.crop, indent=2), encoding="utf-8")
            if (workspace / PREVIEW_NAME).is_file():
                paths[PREVIEW_NAME] = workspace / PREVIEW_NAME
            if shot.kept is not None:
                paths[KEPT_NAME] = workspace / KEPT_NAME
                shot.kept.to_parquet(paths[KEPT_NAME], index=False)
                # painted by the software, so a person can see what the model was shown
                paths[KEPT_FRAMES] = workspace / FRAMES_DIR
        ratings.to_parquet(paths[RATINGS_NAME], index=False)
        answers[ANSWER_COLUMNS].to_parquet(paths[ANSWERS_NAME], index=False)
        prompt_table(prompts, self.rating, rid).to_parquet(paths[PROMPTS_NAME], index=False)
        return ExtractorResult(
            rows=self._rows(recording, answers, parts), specs=self._specs(scales, recording), artifacts=paths, warnings=warnings,
        )

    def _shoot(self, recording: Recording, parts, scales: ScaleSet, marked, workspace: Path, note) -> Shot:
        """The frames each part and scale shows, taken once each, all cut to one box found over the parts rated; from the
        recording frames.from names, at the same distance from the start of each part, where it names one."""
        settings = self.settings(self.config)[0].frames
        apply_prep_timing(self.config, recording)
        source, where, cut = self._source(recording, parts)
        camera = frame_camera(source)
        low, high = min(span[0] for span in where.values()), max(span[1] for span in where.values())
        crop = crop_for(self.config, source, camera, cut, low, high, picture_size(camera.frames_path))
        if isinstance(cut.crop, tuple) and (min(cut.crop[:2]) < 0 or cut.crop[2] > crop.width or cut.crop[3] > crop.height):
            note(
                "rating_frames_box_outside", "warn",
                f"the box frames.crop gives, {[round(value) for value in cut.crop]}, reaches outside the {crop.width} x {crop.height} "
                f"picture of {camera.name}; the frames are cut to {list(crop.box)}",
            )
        wanted: dict[tuple[str, str], list[float]] = {}
        starts = {segment: start for segment, start, _ in parts}
        cuts = cuts_of(self.config, recording.recording_id)
        for segment, start, end in parts:
            for scale in scales.scales:
                spans = None if marked is None else marked.get(scale.scale, [])
                if spans is None or spans:
                    # no frame is taken in a stretch cut out, which is black; each kept piece starts its own
                    if cuts:
                        spans = [kept for low, high in (spans or [(start, end)]) for kept in kept_spans(cuts, low, high)]
                        if source is recording:
                            spans = on_kept_frames(camera, spans)
                    wanted[(segment, scale.scale)] = frame_times(start, end, settings.every_s, spans)
        # each (segment, moment) shown: the moment it is taken at on the source's clock, and whether that went round
        at: dict[tuple[str, float], tuple[float, bool]] = {}
        for (segment, _), times in wanted.items():
            for moment in times:
                at[(segment, moment)] = (moment, False) if source is recording else borrowed_moment(moment, starts[segment], *where[segment])
        # the other recording's stretches cut out are black in its copy, so no frame is taken there
        lent_cuts = load_prep(self.config, source.recording_id).cuts if source is not recording else []
        blacked = frozenset(key for key, (taken_at, _) in at.items() if nearest_frame_cut(camera, taken_at, lent_cuts))
        moments = sorted({taken_at for key, (taken_at, _) in at.items() if key not in blacked})
        length = video_length(camera.frames_path)
        kept = kept_said = None
        # with no frame to take, as where the excerpts mark nothing of the recording, there is nobody to keep
        if settings.keep and moments:
            taken, kept, kept_said = self._keep_people(source, camera, crop, cut.margin, moments, at, where, workspace, length)
        else:
            taken = take_frames(camera, moments, crop, settings.long_side, workspace / FRAMES_DIR, length)
            write_preview(camera, (low + high) / 2.0, crop, workspace / PREVIEW_NAME, length)
        names = {key: taken[taken_at].name for key, (taken_at, _) in at.items() if taken.get(taken_at) is not None}
        pictures = {path.name: path.read_bytes() for path in taken.values() if path is not None}
        rows = [
            (segment, scale if marked is not None else "", pd.NA, names.get((segment, moment)), moment, source.recording_id,
             at[(segment, moment)][0], at[(segment, moment)][1], camera.name, camera.own_time(at[(segment, moment)][0]), (segment, moment) in names)
            for (segment, scale), times in wanted.items() for moment in times
        ]
        table = pd.DataFrame(rows, columns=FRAME_COLUMNS).drop_duplicates(["segment", "scale", "t"]).reset_index(drop=True)
        shown = table["shown"].to_numpy(dtype=bool)
        table["number"] = pd.array([pd.NA] * len(table), dtype="Int64")
        table.loc[shown, "number"] = table[shown].groupby(["segment", "scale"], sort=False).cumcount().to_numpy() + 1
        said = {PEOPLE: f"cut to the bodies of {', '.join(crop.people)}", GIVEN: "cut to the box the settings give", "whole": "the whole picture"}
        lent = source is not recording
        if crop.source == NO_POSE:
            own = f"{source.recording_id}'s own settings" if lent else "this recording's own settings"
            note(
                "rating_frames_whole", "warn",
                f"pose.keypoints has no named person on {camera.name} of {source.recording_id} in the part rated, so the frames show "
                f"the whole picture; name the people on the camera, or give a box as frames.crop in {own}",
            )
        else:
            whose = f"{source.recording_id}'s {camera.name}" if lent else camera.name
            told = f"frames from {whose}, {said[crop.source]} {list(crop.box)}; {PREVIEW_NAME} shows it"
        borrowed = (
            f"the frames shown are {source.recording_id}'s, as {Path(settings.from_).name} gives, taken at the same distance from "
            "the start of each part and shown with this recording's times"
        ) if lent else ""
        placed = {segment: sides_of(body_boxes(self.config, source, camera, *where[segment]), crop.box) for segment, _, _ in parts}
        crop_said = crop.as_dict(camera.name) | ({"from_recording": source.recording_id} if lent else {}) | {
            "sides": [{"segment": segment, "order": order, "not_said": why} for segment, (order, why) in placed.items()],
        } | ({"kept": kept_said} if kept_said else {})
        taken_from = {key: (source.recording_id, taken_at) for key, (taken_at, _) in at.items()}
        sides = {segment: order for segment, (order, _) in placed.items()}
        if kept is not None and crop.source != NO_POSE:
            told += f", everything but {', '.join(kept_said['people'])} painted grey"
        people = tuple(kept_said["people"]) if kept_said else ()
        return Shot(
            wanted, names, pictures, table, crop_said, taken_from, told if crop.source != NO_POSE else "", borrowed, blacked, sides, kept, people,
        )

    def _keep_people(self, source: Recording, camera, crop, margin: float, moments: list[float], at, where, workspace: Path, length: float):
        """The frames painted grey but for the people named on the camera, a row per moment and person on how each was
        kept, and what the quality report says of it."""
        from macaw.coding.llm.rating_frames import PREVIEW_SIDE

        tracker, model = self.outliner()
        # each moment shows the people and ranges of the first part it falls in
        parts, segments = {}, {}
        for (segment, moment), (taken_at, _) in sorted(at.items()):
            parts.setdefault(taken_at, where[segment])
            segments.setdefault(taken_at, segment)
        keeper = PeopleKept(
            self.config, source, camera, partial(tracker.outline_picture, device=self.config.objects.device, model=model),
            WIDEN.get(tracker.name, min(WIDEN.values())), margin,
        )
        low, high = min(span[0] for span in where.values()), max(span[1] for span in where.values())
        try:
            taken, kept = keeper.take(crop, moments, parts, self.settings(self.config)[0].frames.long_side, workspace / FRAMES_DIR, length)
            keeper.preview((low + high) / 2.0, (low, high), crop, workspace / PREVIEW_NAME, length, PREVIEW_SIDE)
        finally:
            tracker.let_go()
        label = f"{tracker.name} ({model or tracker.default_model})"
        said = {
            "model": label, "people": sorted(kept["subject_id"].unique()) if not kept.empty else [],
            "parts": [{"segment": segment, "said": text} for segment, text in kept_told(kept, segments, label)],
        }
        return taken, kept, said

    def _source(self, recording: Recording, parts) -> tuple[Recording, dict[str, tuple[float, float]], RatingFrames]:
        """The recording the frames are taken from, where each part rated lies on its clock, and how they are cut."""
        settings = self.settings(self.config)[0].frames
        rid = recording.recording_id
        lender = self.lender(rid)
        if lender is None:
            return recording, {segment: (start, end) for segment, start, end in parts}, settings
        said = f"{rid} is shown the frames of {lender}, as {settings.from_} gives"
        settings_of_lender = self.lender_settings(lender)
        try:
            other = build_recording(lender, settings_of_lender)
        except RecordingNotFoundError as error:
            raise ConfigError(f"{said}, which is not one of this project's recordings ({error})") from None
        if not load_video_prep(self.config, lender):
            raise InputNotFoundError(f"{said}, whose video is not prepared yet; run prep.video for {lender}, then this step again")
        apply_prep_timing(settings_of_lender, other)
        prep = load_prep(self.config, lender)
        named = {segment.name: segment for segment in segments_of(self.config, lender)}
        where = {}
        for segment, _, _ in parts:
            if segment == WHOLE:
                where[segment] = (prep.t_origin_s, prep.t_origin_s + prep.duration_s)
            elif segment in named:
                where[segment] = (named[segment].start_s, named[segment].end_s)
                low, high = prep.t_origin_s, prep.t_origin_s + prep.duration_s
                if where[segment][0] < low - _EDGE_S or where[segment][1] > high + _EDGE_S:
                    raise ConfigError(
                        f"{said}, whose segment {segment} ({where[segment][0]:g} to {where[segment][1]:g} s) reaches outside its "
                        f"analysed part ({low:g} to {high:g} s), where it has no frames"
                    )
            else:
                raise ConfigError(f"{said}, which has no segment {segment} to take them from")
            if where[segment][1] - where[segment][0] <= 0:
                raise ConfigError(f"{said}, whose {segment or 'analysed part'} has no length")
        return other, where, settings.model_copy(update=self._lender_cut(lender, rid))

    def _parts(self, recording: Recording, note, skipped: list, every: list[str]) -> list[tuple[str, float, float]]:
        """(segment, start, end) to rate: the analysed window, or each named segment inside it."""
        own, _ = self.settings(self.config)
        prep = load_prep(self.config, recording.recording_id)
        low, high = prep.t_origin_s, prep.t_origin_s + prep.duration_s
        if not own.segments:
            return [(WHOLE, low, high)]
        named = {segment.name: segment for segment in segments_of(self.config, recording.recording_id)}
        parts = []
        for name in own.segments:
            segment = named.get(name)
            if segment is None:
                note("rating_skipped", "info", f"this recording has no segment {name}, so it was not rated there")
                skipped.append((name, np.nan, np.nan, every, "the recording has no such segment"))
            elif segment.start_s < low - _EDGE_S or segment.end_s > high + _EDGE_S:
                skipped.append((name, segment.start_s, segment.end_s, every, "the segment reaches outside the analysed part"))
                note(
                    "rating_skipped", "warn",
                    f"segment {name} ({segment.start_s:g} to {segment.end_s:g} s) reaches outside the analysed part of the recording "
                    f"({low:g} to {high:g} s), so it was not rated",
                )
            else:
                parts.append((name, segment.start_s, segment.end_s))
        return parts

    def _rows(self, recording: Recording, answers: pd.DataFrame, parts) -> pd.DataFrame:
        if answers.empty:
            return pd.DataFrame()
        unread = float((answers["problem"] != "").mean())
        span = (min(part[1] for part in parts), max(part[2] for part in parts))
        return build_long_rows(
            values=pd.DataFrame({"t_start": [span[0]], "t_end": [span[1]], f"share_unread_answers_{self.rating}": [unread]}),
            scale=Scale.RECORDING, recording_id=recording.recording_id, source=self.name, entities=recording.entities(),
        )

    def _specs(self, scales: ScaleSet, recording: Recording) -> list[FeatureSpec]:
        own, cfg = self.settings(self.config)
        params = {
            "rating": self.rating, "scales": scales.name, "n_scales": len(scales.scales), "names_only": scales.names_only(),
            "provider": cfg.provider, "model": cfg.model, "n_samples": cfg.n_samples, "temperature": cfg.temperature,
            "seed": cfg.seed, "show": list(cfg.show), "notes": cfg.notes.strip(), **notes_params(cfg, recording),
            "reasons": cfg.reasons, "think": cfg.think, "transcript": own.transcript, "segments": list(own.segments), "evidence": own.evidence,
            **_example_params(own, self.examples()), **({"excerpts": Path(own.excerpts).name} if own.excerpts is not None else {}),
            **({"frames": _frame_params(own.frames, self.config)} if own.frames is not None else {}),
            **concurrency_params(cfg),
        }
        return [
            FeatureSpec(
                name=f"share_unread_answers_{self.rating}",
                description="Share of the model's answers in this rating that gave no whole score in the scale's range; those scales' scores are the median of the rest.",
                unit="proportion", scale=Scale.RECORDING, group=self.group, extractor=self.name, extractor_version=self.version,
                params=params, aggregation="none", missing=_MISSING, validation="none",
            )
        ]


def transcript_files(config, recording_id: str, source: str) -> tuple[Path, Path] | None:
    """(transcript, words) a rating reads; None for the recogniser's where nobody corrected it, as it is then the one in use."""
    layout = layout_for(config, create=False)
    if source == "in_use":
        folder = layout.artifacts_dir(recording_id, ASRExtractor.name)
        return folder / TRANSCRIPT_NAME, folder / WORDS_NAME
    if not layout.corrected_transcript_path(recording_id).is_file():
        return None
    return layout.recognised_transcript_path(recording_id), layout.recognised_words_path(recording_id)


def keep_recognised(config, recording_id: str) -> bool:
    """Keeps text.asr's transcript beside the correction about to replace it, when it is still the recogniser's."""
    layout = layout_for(config, create=False)
    folder = layout.artifacts_dir(recording_id, ASRExtractor.name)
    if layout.corrected_transcript_path(recording_id).is_file() or not (folder / TRANSCRIPT_NAME).is_file():
        return False
    said = layout.warnings_path(recording_id, ASRExtractor.name)
    # a run that read a correction since reset left no recogniser's transcript behind
    if said.is_file() and any(item.get("check") == CORRECTED_CHECK for item in json.loads(said.read_text(encoding="utf-8"))):
        return False
    target = layout.recognised_transcript_path(recording_id)
    target.write_bytes((folder / TRANSCRIPT_NAME).read_bytes())
    if (folder / WORDS_NAME).is_file():
        layout.recognised_words_path(recording_id).write_bytes((folder / WORDS_NAME).read_bytes())
    return True


def rating_lines(transcript: pd.DataFrame) -> pd.DataFrame:
    """Everyone's utterances in time order, outside voices too, each named by its role."""
    frame = transcript.copy()
    frame["subject_id"] = frame["subject_id"].astype(str)
    frame["text"] = frame["text"].astype("string").fillna("").str.strip()
    frame = frame[frame["text"] != ""].sort_values(["t_start", "t_end"], kind="stable").reset_index(drop=True)
    frame["speaker"] = frame["subject_id"]
    return frame


def part_lines(lines: pd.DataFrame, words: pd.DataFrame, start: float, end: float, talk: pd.DataFrame | None = None, cuts=()) -> pd.DataFrame:
    """The lines within start to end, cut at its edges, on the recording's clock, with the pause or overlap before each: by
    the lines themselves, or with talk by the voices they were said in; none before the first line after a stretch cut out."""
    columns = ["n_words"] if "n_words" not in lines.columns else []
    source = lines.assign(n_words=lines["text"].str.split().str.len()) if columns else lines
    cut = cut_transcript(source, words, start, end)
    cut = cut[cut["text"].astype(str).str.strip() != ""].drop(columns=columns).reset_index(drop=True)
    cut["line"] = np.arange(1, len(cut) + 1)
    gaps = voice_gaps(cut, clip_talk(talk, start, end)) if talk is not None else cut["t_start"] - cut["t_end"].cummax().shift()
    cut["gap_before"] = gaps
    if len(cuts) and len(cut):
        pieces = piece_of(cut["t_start"].to_numpy(dtype=float), cuts)
        cut["after_cut"] = np.r_[False, pieces[1:] != pieces[:-1]]
        cut.loc[cut["after_cut"], "gap_before"] = np.nan
    return cut


def excerpt_lines(shown: pd.DataFrame, spans: list[tuple[float, float]], cuts=()) -> pd.DataFrame:
    """The lines of shown that overlap one of spans, both on the recording's clock, whole and numbered again; opens marks
    the first line of each run of lines that followed one another, with no stretch cut out between them."""
    keep = np.zeros(len(shown), dtype=bool)
    for low, high in spans:
        keep |= (shown["t_end"].to_numpy(dtype=float) >= low) & (shown["t_start"].to_numpy(dtype=float) <= high)
    position = np.flatnonzero(keep)
    kept = shown.iloc[position].reset_index(drop=True)
    pieces = piece_of(kept["t_start"].to_numpy(dtype=float), cuts)
    opens = np.r_[True, (np.diff(position) > 1) | (pieces[1:] != pieces[:-1])][: len(kept)]
    return kept.assign(opens=opens, line=np.arange(1, len(kept) + 1))


EXCERPT_COLUMNS = ("recording", "scale", "start_s", "end_s")


def read_excerpts(path: Path, scales: ScaleSet) -> pd.DataFrame:
    """The excerpts table, checked line by line: each row a stretch of a recording, on its clock, marked for a scale."""
    path = Path(path)
    if not path.is_file():
        raise InputNotFoundError(f"Excerpts table not found: {path}")
    table = people_tables.read_csv(path, dtype={"recording": str, "scale": str})
    missing = [column for column in EXCERPT_COLUMNS if column not in table.columns]
    if missing:
        raise ConfigError(f"{path} has no column {', '.join(missing)}; it needs {', '.join(EXCERPT_COLUMNS)}")
    times = table[["start_s", "end_s"]].apply(pd.to_numeric, errors="coerce")
    for line, (row, low, high) in enumerate(zip(table.itertuples(index=False), times["start_s"], times["end_s"]), 2):
        if row.scale not in scales.names():
            raise ConfigError(f"{path} line {line}: {row.scale} is not a scale of {scales.name}")
        if not (np.isfinite(low) and np.isfinite(high) and low <= high):
            raise ConfigError(f"{path} line {line}: start_s and end_s must be seconds, the start not after the end")
    return table.assign(start_s=times["start_s"].astype(float), end_s=times["end_s"].astype(float)).loc[:, list(EXCERPT_COLUMNS)]


def _frame_params(frames: RatingFrames, config: MacawConfig) -> dict:
    """The frame settings as the Methods read them, the frames.from table by its name only, and with people kept the
    model that outlined them and how far it widened their boxes."""
    params = frames.model_dump(mode="json", exclude={"from_", "keep"})
    if frames.keep:
        from macaw.extractors.video.objects.track import TRACKERS, object_models
        from macaw.extractors import get_backend

        models = object_models(config.objects)
        default = get_backend(TRACKERS, models.tracker).default_model
        params |= {"keep": frames.keep, "keep_model": f"{models.tracker} ({models.tracker_model or default})", "keep_widen": WIDEN.get(models.tracker, min(WIDEN.values()))}
    return params | ({"from": Path(frames.from_).name} if frames.from_ is not None else {})


def _example_params(own: RatingVersion, examples: dict[str, list[ScaleExample]]) -> dict:
    if own.examples is None:
        return {}
    shown = [example for listed in examples.values() for example in listed]
    return {"examples": Path(own.examples).name, "n_examples": len(shown), "n_examples_with_reasons": sum(bool(example.why) for example in shown)}


def _answer(backend: LLMBackend, system: str, user: str, seed: int | None, pictures: tuple[bytes, ...] = ()) -> dict:
    started = time.monotonic()
    response = backend.complete(system, user, seed=seed, images=pictures) if pictures else backend.complete(system, user, seed=seed)
    return {
        "text": response.text, "cut_off": response.cut_off, **{name: getattr(response, name, None) for name in _COUNTS},
        "seconds": round(time.monotonic() - started, 2),
    }


def ask(
    prompts: list, backend: LLMBackend, cfg: LLMSection, kept_at: Path | None = None, *, room: int = 0,
    picture_tokens: Callable[[], int] | None = None,
) -> pd.DataFrame:
    """One row per prompt and sample: segment, scale, sample, score, problem, reason, answer, the tokens and seconds it
    took, and whether it was kept from an earlier try. A server whose context is shorter than the longest prompt and its
    answer, room more tokens of it, stops the step after the first answer, or before any where frames make the prompts
    long and the server already says its context, picture_tokens telling what a frame takes. With kept_at each answer is
    written there as it comes, and one already there is not asked for again."""
    asked = [
        (prompt[0], prompt[3], sample, prompt[4], prompt[5], tuple(getattr(prompt, "pictures", ())))
        for prompt in prompts for sample in range(cfg.n_samples)
    ]
    seeds = [cfg.seed + sample if backend.takes_seed else None for _, _, sample, *_ in asked]
    kept = KeptAnswers(kept_at)
    keys = [
        request_key(backend, cfg, system, user, sample, seed, pictures) if kept_at is not None else None
        for (_, _, sample, system, user, pictures), seed in zip(asked, seeds)
    ]
    entries = [kept.get(key) for key in keys]
    # a frame is counted on the server only when something is left to ask
    each = picture_tokens() if picture_tokens is not None and None in entries else 0
    longest = max(
        (estimated_tokens(prompt[4] + PICTURE_MARK.sub("", prompt[5])) + each * len(getattr(prompt, "pictures", ())) for prompt in prompts),
        default=0,
    ) + room
    if each:
        check_context(backend, longest, cfg)
    rest = [index for index, entry in enumerate(entries) if entry is None]
    held: list[tuple[str | None, dict]] = []

    def answer(index: int, first: bool) -> dict:
        entry = _answer(backend, asked[index][3], asked[index][4], seeds[index], asked[index][5])
        if first:
            held.append((keys[index], entry))
        else:
            kept.keep(keys[index], entry)
        return entry

    def checked() -> None:
        check_context(backend, longest, cfg)
        # only now: an answer to a prompt the server cut short is not one to keep
        kept.keep(*held[0])

    fresh = run_in_order(
        [partial(answer, index, position == 0) for position, index in enumerate(rest)], cfg.concurrency, after_first=checked,
        together=[index // cfg.n_samples for index in rest],
    )
    for index, entry in zip(rest, fresh):
        entries[index] = {**entry, "fresh": True}
    rows = []
    for (segment, scale, sample, *_), entry in zip(asked, entries):
        score, reason, problem = parse_rating(entry["text"], scale.low, scale.high)
        if score is None and entry["cut_off"]:
            problem = CUT_OFF
        rows.append((
            segment, scale.scale, sample, float(score) if score is not None else np.nan, problem, reason, entry["text"],
            *(entry.get(name) for name in _COUNTS), entry.get("seconds"), not entry.get("fresh", False),
        ))
    answers = pd.DataFrame(rows, columns=["segment", "scale", "sample", "score", "problem", "reason", "answer", *_COUNTS, "seconds", "kept"])
    if len(answers) and (answers["problem"] == CUT_OFF).all():
        raise LLMBackendError(
            f"{backend.name} {cfg.model}: every answer was cut off at max_tokens ({cfg.max_tokens}) before a score came back. A model "
            "that reasons before it answers spends tokens on that first; raise coding.llm.max_tokens."
        )
    return answers.astype({"sample": int, "score": float, "seconds": float, "kept": bool, **{name: "Int64" for name in _COUNTS}})


def picture_cost(backend: LLMBackend, prompts: list, note) -> int:
    """Tokens a frame is checked against the context with: what one takes on this server, counted by sending one or from
    its size where the server does not count, or what the server counts it as when it cuts a long prompt, if more."""
    first = next(prompt.pictures[0] for prompt in prompts if prompt.pictures)
    try:
        counted = backend.picture_tokens(first)
    except LLMBackendError:
        counted = None
    if counted:
        each, how = counted, "as the server counted one"
    else:
        from PIL import Image
        import io

        width, height = Image.open(io.BytesIO(first)).size
        # many vision models give a token to each 28 by 28 pixel patch; a server may scale a frame up first
        each, how = int(np.ceil(width / 28) * np.ceil(height / 28)), "estimated from its size; the server did not count it"
    longest = max(len(prompt.pictures) for prompt in prompts)
    counted_as = backend.counts_picture_as() or 0
    kept_by = (
        f"; the server counts each as {counted_as} when it decides how much of a request fits its context, so the context is "
        "checked with that" if counted_as > each else ""
    )
    note("rating_frame_tokens", "info", f"each frame takes about {each} tokens ({how}), {each * longest} for the {longest} frames of the longest request{kept_by}")
    return max(each, counted_as)


def frame_cost_notice(config: MacawConfig, step: str, recording_ids: list[str]) -> str | None:
    """What one frame takes on the server, sent as a grey picture the size of the first recording's frames, where the
    model is loaded already; None where it is not, so the run plan loads nothing."""
    import io

    from PIL import Image

    from macaw.extractors import get_extractor

    own, cfg = get_extractor(step).settings(config)
    backend = resolve_llm_backend(cfg)
    if own.frames is None or not recording_ids or not backend.loaded():
        return None
    try:
        recording = build_recording(recording_ids[0], config)
        if load_video_prep(config, recording.recording_id):
            # the prepared copy, upright and with square pixels, is what the frames are taken from
            apply_prep_timing(config, recording)
        width, height = picture_size(frame_camera(recording).frames_path)
        side = own.frames.long_side
        if side and max(width, height) > side:
            width, height = (side, max(round(height * side / width), 1)) if width >= height else (max(round(width * side / height), 1), side)
        picture = io.BytesIO()
        Image.new("RGB", (width, height), (128, 128, 128)).save(picture, "JPEG")
        each = backend.picture_tokens(picture.getvalue())
        counted_as = backend.counts_picture_as() or 0
    except Exception:
        # the plan is printed whatever the server or the files say
        return None
    if not each:
        return None
    fits = (
        f"; the server counts each frame as {counted_as} tokens, {counted_as * 60 / own.frames.every_s:.0f} a minute, when it "
        "decides how much of a request fits its context, and drops the start of one that does not" if counted_as > each else ""
    )
    return (
        f"{step}: one frame takes about {each} tokens on {cfg.model} (a grey {width}x{height} frame, the whole picture of "
        f"{recording_ids[0]}'s camera; a cropped one takes as many or fewer), {each * 60 / own.frames.every_s:.0f} tokens a minute "
        f"of recording at its every_s{fits}; on Ollama the step stops before asking when the longest request would not fit its context"
    )


def estimated_tokens(text: str) -> int:
    """Tokens a prompt takes, on the high side: many tokenizers give each digit a token of its own."""
    return len(_DIGIT.findall(text)) + int(1.3 * len(_WORD.findall(text))) + len(_SYMBOL.findall(text))


def check_context(backend: LLMBackend, tokens: int, cfg: LLMSection) -> None:
    limit = backend.context_length()
    if limit is None:
        return
    # a model that reasons first needs room for that too
    answer = 512 if cfg.think is False else min(cfg.max_tokens, 4096)
    needed = tokens + answer
    if needed > limit:
        raise LLMBackendError(
            f"{backend.name} {cfg.model} reads {limit} tokens at most, and the longest prompt with its answer needs about {needed}; "
            "the server would cut the start of the prompt without saying so. Give it a longer context, for Ollama by starting it "
            f"with OLLAMA_CONTEXT_LENGTH={_room(needed)}."
        )


def _room(needed: int) -> int:
    size = 4096
    while size < needed:
        size *= 2
    return size


def prompt_table(prompts: list, rater: str, recording_id: str) -> pd.DataFrame:
    """The text sent for each segment and scale, once: every sample of a scale is asked with the same."""
    rows = [(recording_id, prompt[0], prompt[3].scale, rater, prompt[4], prompt[5]) for prompt in prompts]
    return pd.DataFrame(rows, columns=PROMPT_COLUMNS)


def rating_table(
    answers: pd.DataFrame, prompts: list, rater: str, recording: Recording, skipped: list = (), scales=None,
) -> pd.DataFrame:
    """One row per segment and scale: the median of the answers that gave a score, their spread and how many there were;
    and for each segment and scale left out, a row without a score saying why."""
    rows = []
    for segment, start, end, scale, *_ in (prompt[:4] for prompt in prompts):
        mine = answers[(answers["segment"] == segment) & (answers["scale"] == scale.scale)]
        scores = mine["score"].dropna().to_numpy(dtype=float)
        rows.append({
            "recording_id": recording.recording_id, "segment": segment, "t_start": start, "t_end": end, "scale": scale.scale,
            "person": scale.person, "rater": rater,
            "score": float(np.median(scores)) if scores.size else np.nan,
            "score_sd": float(np.std(scores, ddof=1)) if scores.size > 1 else np.nan,
            "score_min": float(scores.min()) if scores.size else np.nan,
            "score_max": float(scores.max()) if scores.size else np.nan,
            "n_answers": int(scores.size), "n_asked": int(len(mine)), "not_rated": "",
        })
    person = {scale.scale: scale.person for scale in scales.scales} if scales is not None else {}
    rows += [
        {"recording_id": recording.recording_id, "segment": segment, "t_start": start, "t_end": end, "scale": name,
         "person": person.get(name), "rater": rater, "score": np.nan, "score_sd": np.nan, "score_min": np.nan, "score_max": np.nan,
         "n_answers": 0, "n_asked": 0, "not_rated": why}
        for segment, start, end, names, why in skipped for name in names
    ]
    table = pd.DataFrame(rows, columns=RATING_COLUMNS)
    for entity, value in recording.entities().items():
        table[entity] = value
    return table


def answer_warnings(answers: pd.DataFrame, ratings: pd.DataFrame, cfg: LLMSection, backend: LLMBackend, recording_id: str) -> list[QCWarning]:
    found = []

    def note(check: str, severity: str, message: str) -> None:
        found.append(QCWarning(check=check, recording_id=recording_id, subject_id=None, severity=severity, message=message))

    bad = answers[answers["problem"] != ""]
    if len(bad):
        counts = ", ".join(f"{problem} {count}" for problem, count in bad["problem"].value_counts().sort_index().items())
        note(
            "rating_unread", "warn",
            f"{len(bad)} of {len(answers)} answers gave no whole score in the scale's range ({counts}); those were left out and each "
            "score is the median of the rest.",
        )
    if (bad["problem"] == CUT_OFF).any():
        note("rating_cut_off", "warn", f"Answers were cut off at max_tokens ({cfg.max_tokens}) before a score; raise coding.llm.max_tokens.")
    empty = ratings[ratings["n_answers"] == 0]
    if len(empty):
        named = ", ".join(f"{row.scale}{f' in {row.segment}' if row.segment else ''}" for row in empty.itertuples(index=False))
        note("rating_no_score", "warn", f"No answer gave a score for {named}.")
    if len(answers) and cfg.n_samples == 1:
        note("rating_single_sample", "info", "coding.llm.n_samples is 1, so how much the model's answers vary was not measured.")
    if len(answers) and cfg.n_samples > 1 and not backend.takes_seed:
        note("rating_no_seed", "info", f"{backend.name} takes no seed, so a rerun can give other scores.")
    if len(answers) and seed_caveat(backend, cfg):
        note("rating_at_once", "info", seed_caveat(backend, cfg))
    if "kept" in answers and answers["kept"].any():
        note(
            "rating_resumed", "info",
            f"{int(answers['kept'].sum())} of {len(answers)} answers were kept from an earlier run that asked the same of the same model, "
            "and were not asked for again.",
        )
    return found


def rating_notice(step: str, backend: LLMBackend) -> str:
    return (
        f"{step}: whole transcripts, with each line's role and times, are sent to {backend.name}'s servers. Whether that is "
        "allowed is for your ethics approval to say."
    )


_VERSIONS: dict[str, type[RatingExtractor]] = {}


def register_rating_versions(config: MacawConfig) -> None:
    """Each version under coding.ratings becomes the step coding.rate.<name>; a class per name, made once. The note is
    in extra_key, as each recording's own, so a changed note for one task rates only that task again."""
    sections = tuple(f"coding.llm.{key}" for key in ("provider", "model", "temperature", "max_tokens", "n_samples", "seed", "show", "reasons", "think"))
    for name in config.coding.ratings:
        if name not in _VERSIONS:
            own = tuple(f"coding.ratings.{name}.{key}" for key in RatingVersion.model_fields if key not in (*NOTE_KEYS, *RUN_ONLY_KEYS))
            _VERSIONS[name] = register_extractor(
                type(
                    f"RatingVersion_{name}",
                    (RatingExtractor,),
                    {"name": f"{RATE_STEP}{name}", "rating": name, "config_sections": (*sections, *own), "__module__": __name__},
                )
            )


def rating_steps(config: MacawConfig) -> list[str]:
    return [f"{RATE_STEP}{name}" for name in config.coding.ratings]


def scales_asked(config: MacawConfig, name: str) -> int | None:
    """How many scales a version asks about, None when its file does not read."""
    try:
        return len(read_scales(config.coding.ratings[name].scales).scales)
    except (CodebookError, InputNotFoundError, OSError):
        return None


def examples_notice(config: MacawConfig, step: str) -> str | None:
    """How many tokens a version's examples add to a request at most, so a server's context can be checked before the run."""
    from macaw.coding.llm.prompts import example_lines
    from macaw.extractors import get_extractor

    rating = get_extractor(step)(config)
    try:
        examples = rating.examples()
    except (CodebookError, InputNotFoundError, OSError):
        return None
    if not examples:
        return None
    sizes = {scale: estimated_tokens(" ".join(example_lines(listed))) for scale, listed in examples.items()}
    largest = max(sizes, key=sizes.get)
    return (
        f"{step} shows {sum(len(listed) for listed in examples.values())} examples people rated; they add up to about "
        f"{sizes[largest]} tokens to a request, for {largest}"
    )
