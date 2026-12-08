"""HTML pages to read a run top to bottom, one per recording and one for the project. Pictures
stay files the page links to, so a long recording does not make a heavy page."""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.config.schema import MacawConfig
from macaw.extractors.base import Gate, QCWarning
from macaw.extractors.prep import PREP_INFO_NAME, MediaPrepExtractor, load_prep
from macaw.media.align import describe_drift, drift_flagged, read_offset_table, review_reason
from macaw.project.layout import layout_for
from macaw.project.manifest import software_named
from macaw.project.recording import build_recording
from macaw.project.review_notes import note_tags, read_notes
from macaw.exceptions import BackendNotAvailableError, MacawError
from macaw.qc.look import RIGHT, WRONG, read_checks, read_look, describe as describe_look, summary as look_summary, verdict as look_verdict
from macaw.qc.transcript_check import describe as describe_check, read_check
from macaw.qc.checks import RecordingResults, read_candidates
from macaw.extractors.audio.content.asr import DROPPED_NAME, DROPPED_SCHEMA, TRANSCRIPT_NAME, read_transcript
from macaw.project.room import UNIT_NAMES
from macaw.project.scale import DEPTH_NOTE, HAND, recording_scale
from macaw.project.segments import segments_of, summaries
from macaw.store import _io
from macaw.qc.downsample import min_max_downsample
from macaw.qc.figures import (
    OVERVIEW_ROW_S,
    motion_figure,
    overview_figure,
    pitch_figure,
    present_spans,
    require_matplotlib,
    timeline_figure,
    tracks_figure,
)
from macaw.store import annotations as annotations_store
from macaw.store.schema import Scale

TEMPLATES = Path(__file__).parent / "templates"
SEVERITY_ORDER = {"fail": 0, "warn": 1, "info": 2}


def _environment():
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    return Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "j2"]))


def _href(target: Path, page: Path) -> str:
    """Relative where it can be, so the folder can move; a file URI across Windows drives."""
    try:
        return Path(os.path.relpath(target, page.parent)).as_posix()
    except ValueError:
        return target.resolve().as_uri()


def _number(value, digits: int = 3):
    if value is None or pd.isna(value):
        return None
    return f"{float(value):.{digits}g}" if abs(float(value)) < 1e4 else f"{float(value):.0f}"


def _waiting(config: MacawConfig, recording) -> list[tuple[str, str]]:
    from macaw.extractors import get_extractor, list_extractors

    waiting = []
    for name in list_extractors():
        cls = get_extractor(name)
        if not (isinstance(cls, type) and issubclass(cls, Gate)):
            continue
        try:
            message = cls(config).pending(recording)
        except Exception as error:   # a gate that cannot read its inputs still says so on the page
            message = f"could not be checked: {error}"
        if message:
            waiting.append((name, message))
    return waiting


def _media(config: MacawConfig, recording) -> list[dict]:
    from macaw.extractors.prep import apply_prep_timing

    try:
        apply_prep_timing(config, recording)
    except Exception:
        pass   # before prep.media has run the files are still worth listing
    rows = []
    for item in sorted(recording.media, key=lambda media: media.name):
        detail = []
        if item.kind == "video" and item.fps:
            detail.append(f"{item.fps:g} fps")
        if item.duration_s:
            detail.append(f"{item.duration_s:.0f} s")
        if item.offset_s:
            detail.append(f"starts at {item.offset_s:+.3f} s")
        if item.clock_scale != 1.0:
            detail.append(f"clock stretched {(item.clock_scale - 1.0) * 1e6:+.1f} ppm")
        rows.append(
            {"name": item.name, "owner": item.subject_id or f"shared {item.kind}", "detail": ", ".join(detail)}
        )
    return rows


def _alignment_clip(layout, recording_id: str, page: Path) -> str | None:
    from macaw.qc.align_clip import clip_path

    clip = clip_path(layout, recording_id)
    return _href(clip, page) if clip.is_file() else None


def _alignment(config: MacawConfig, layout, recording_id: str, page: Path) -> tuple[list[dict], list[dict]]:
    path = layout.offset_table_path(recording_id)
    if not path.is_file():
        return [], []
    rows = []
    for result in read_offset_table(path):
        if result.target == result.reference:
            continue
        rows.append(
            {
                "target": result.target,
                "reference": result.reference,
                "offset": f"{result.offset_s:+.3f}" if result.offset_s is not None else "-",
                "confidence": _number(result.confidence, 2) or "-",
                "agreement": (
                    f"{round(result.agreement * len(result.segment_offsets or ()))} of {len(result.segment_offsets or ())}"
                    if result.agreement is not None
                    else "-"
                ),
                "drift": describe_drift(result) if result.drift_ppm is not None and drift_flagged(result) else "",
                "method": result.method,
                "flag": review_reason(result, config.align) if not result.accepted else None,
                "accepted": result.accepted,
            }
        )
    figures = sorted((layout.renders_dir(recording_id) / "align").glob("*.png"))
    return rows, [{"name": figure.name, "href": _href(figure, page)} for figure in figures]


def _signals(config: MacawConfig, recording_id: str, page: Path) -> tuple[list[dict], list[dict]]:
    """Each signal file's offset on the recording's clock and how it was found, and each person's figure of the match."""
    from macaw.signals.align import FIGURE_SUFFIX, FOLLOWS, computed_path, describe, needs_person, signal_offsets
    from macaw.signals.table import signal_files

    try:
        files = signal_files(config, recording_id)
    except MacawError:   # a table with a mistake is reported by the step that reads it
        return [], []
    if not files:
        return [], []
    found = signal_offsets(config, recording_id)
    rows = []
    for item in files:
        result = found.get(item.key)
        rows.append({
            "target": item.key, "file": item.path.name, "method": result.method if result else "-",
            "found": describe(result) if result else "signals.align has not run",
            "flag": "not aligned yet" if result is None else needs_person(result, config.signals),
            "accepted": result.accepted if result else None,
            "follows": result.reference if result is not None and result.method == FOLLOWS else None,
        })
    figures = sorted(computed_path(config, recording_id).parent.glob(f"*{FIGURE_SUFFIX}"))
    return rows, [{"name": figure.name, "href": _href(figure, page)} for figure in figures]


def signal_decision(signals: list[dict]) -> dict:
    """The Decisions row of the signal files: a coherence series counts as looked at where the file it follows was."""
    looked = {row["target"] for row in signals if row["accepted"] or row["method"] == "manual"}
    kept = sum(1 for row in signals if row["accepted"])
    manual = sum(1 for row in signals if row["method"] == "manual")
    following = sum(1 for row in signals if row.get("follows") in looked)
    automatic = len(signals) - kept - manual - following
    on = f", {following} on the clock of one of these" if following else ""
    return {
        "what": "Where each signal file sits",
        "decided": f"{len(signals)} file(s): {kept} kept by a person, {manual} set by hand{on}, {automatic} not looked at",
        "by": "person" if not automatic else "software", "href": "#Signals",
    }


def _cameras(config, results: RecordingResults, recording_id: str) -> list[dict]:
    from macaw.extractors.video.pose.keypoints import PoseExtractor, judged_cameras, read_owner_file

    owners_path = results.artifact(PoseExtractor.name, "owners")
    if owners_path is None:
        return []
    owners = read_owner_file(owners_path)
    judged = judged_cameras(config, recording_id)
    cameras = []
    for file_name, owner in sorted(owners.items()):
        cameras.append(
            {
                "file": file_name,
                "people": [
                    {
                        "subject": subject,
                        "tracks": ", ".join(str(track) for track in tracks[:10])
                        + (f" and {len(tracks) - 10} more" if len(tracks) > 10 else "")
                        or "none",
                        "all_tracks": ", ".join(str(track) for track in tracks),
                        "chosen_by": owner["chosen_by"].get(subject, ""),
                    }
                    for subject, tracks in owner["people"].items()
                ],
                "doubt": owner["doubt"],
                "accepted": judged[file_name].by if file_name in judged and judged[file_name].lapsed is None else None,
                "lapsed": judged[file_name].lapsed if file_name in judged else None,
            }
        )
    return cameras


# bodies nobody named are labelled on the tracks figure when in this share of the frames of the one most in view, a few at most
_LABELLED_SHARE = 0.1
_LABELLED_MOST = 5


def _tracks(config: MacawConfig, layout, results: RecordingResults, recording, page: Path) -> dict | None:
    """Where each tracked body was on each camera, drawn when the page is written, and what was left out for lying in an
    area to ignore; skipped without matplotlib."""
    from macaw.extractors.prep import load_video_prep
    from macaw.extractors.video.pose.keypoints import IGNORED_NAME, PoseExtractor, ignored_areas
    from macaw.extractors.video.pose.track_repair import _track_boxes

    try:
        require_matplotlib()
    except BackendNotAvailableError:
        return None
    rid = recording.recording_id
    keypoints = results.keypoints()
    keypoints = keypoints[keypoints["track_id"].notna() & keypoints["x"].notna()]
    if keypoints.empty:
        return None
    kept = results.artifact(PoseExtractor.name, IGNORED_NAME)
    ignored = json.loads(kept.read_text(encoding="utf-8")) if kept else {}
    videos = load_video_prep(config, rid)
    directory = layout.renders_dir(rid) / "report"
    views = []
    for camera, piece in keypoints.groupby("video", sort=True):
        video = videos.get(camera)
        size = tuple((video.get("prepared_size") or video["size"])) if video else (float(piece["x"].max()), float(piece["y"].max()))
        boxes = _track_boxes(piece)
        who = piece.groupby("track_id")["subject_id"].first()
        boxes["who"] = boxes["track_id"].map(who)
        left_out = set(ignored.get(camera, {}).get("tracks", []))
        tracks = [
            {"who": str(person), "ignored": False, "label": str(person), "x": group["cx"].to_numpy(), "y": group["cy"].to_numpy()}
            for person, group in boxes[boxes["who"].notna()].groupby("who")
        ]
        unnamed = boxes[boxes["who"].isna()]
        most = int(boxes.groupby("track_id")["frame"].nunique().max())
        counts = unnamed.groupby("track_id")["frame"].nunique().sort_values(ascending=False)
        labelled = set(counts[counts >= _LABELLED_SHARE * most].index[:_LABELLED_MOST])
        for track, group in unnamed.groupby("track_id"):
            away = int(track) in left_out
            tracks.append({
                "who": None, "ignored": away, "label": f"track {int(track)}" if away or track in labelled else "",
                "x": group["cx"].to_numpy(), "y": group["cy"].to_numpy(),
            })
        views.append({
            "camera": str(camera), "size": size, "picture": _camera_picture(config, recording, str(camera), directory),
            "areas": ignored_areas(config, str(camera), video), "tracks": tracks,
        })
    path = tracks_figure(views, [subject.subject_id for subject in recording.subjects], directory / "tracks.png")
    return {
        "href": _href(path, page),
        "ignored": [
            {"file": camera, "tracks": ", ".join(str(track) for track in found["tracks"]),
             "seconds": f"{found['seconds']:.0f} s" if found.get("seconds") is not None else f"{found['frames']} frames"}
            for camera, found in sorted(ignored.items())
        ],
    }


def _camera_picture(config: MacawConfig, recording, camera: str, directory: Path):
    """A frame from the middle of the camera's analysed part to draw the tracks on; None when none can be read."""
    from macaw.extractors.video.pose.keypoints import analysed_part
    from macaw.media.ffmpeg import extract_frame

    try:
        from matplotlib.image import imread

        part = analysed_part(config, recording.recording_id, camera)
        item = recording.media_named(camera)
        at = (part[0] + part[1]) / 2 if part else 0.0
        return imread(extract_frame(item.path, at, directory / f"tracks_{camera}.jpg", square_pixels=True))
    except Exception:   # the tracks read without the picture behind them
        return None


def _voices(config: MacawConfig, layout, recording, page: Path) -> list[dict]:
    """Each voice found on a shared microphone, what it says and its pitch, whom the suggestion and
    the person gave it to, and its clips to listen to."""
    from macaw.extractors.audio.content.diarization import NO_ONE, OTHER, DiarizationExtractor, others_take_turns, read_voices, voice_owners
    from macaw.extractors.audio.content.speaker_id import offered_suggestion, read_voice_material, suggested_people, telling_lines

    recording_id = recording.recording_id
    voices = read_voices(config, recording_id)
    if not voices:
        return []
    named = voice_owners(config, recording_id)
    lines, pitch = read_voice_material(config, recording_id)
    try:
        suggestion = offered_suggestion(config, recording)
    except Exception:   # the page still shows the voices when a suggestion cannot be made
        suggestion = None
    suggested = suggested_people(suggestion) if suggestion else {}
    directory = layout.artifacts_dir(recording_id, DiarizationExtractor.name)
    left_out = f"{OTHER} (left out of the people's measures)" if others_take_turns(config) else "left out"
    rows = []
    for label, voice in sorted(voices.items()):
        who = named.get("people", {}).get(label)
        own = lines[lines["subject_id"].astype(str) == label].sort_values("t_start")
        median = pitch.get(label, {}).get("median_hz")
        rows.append(
            {
                "label": label,
                "speech": f"{voice.get('speech_s', 0.0):.0f} s",
                "pitch": "" if median is None else f"{median:.0f} Hz",
                "says": telling_lines(lines, label),
                "lines": [{"at": f"{row.t_start:.1f}", "text": row.text} for row in own.itertuples()],
                "suggested": suggested.get(label, ""),
                "person": None if who is None else (left_out if who == NO_ONE else who),
                "clips": [
                    {"href": _href(directory / clip["file"], page), "at": f"{clip['t_start']:.0f} s"}
                    for clip in voice.get("clips", [])
                ],
            }
        )
    return rows


def _dropped(results: RecordingResults) -> list[dict]:
    path = results.artifact("text.asr", DROPPED_NAME)
    if path is None:
        return []
    dropped = _io.read_file(path, DROPPED_SCHEMA, "dropped utterances").sort_values("t_start")
    return [
        {
            "who": row.subject_id if isinstance(row.subject_id, str) else "nobody", "when": f"{row.t_start:.1f}", "length": f"{row.t_end - row.t_start:.1f}",
            "text": row.text if isinstance(row.text, str) else "", "reason": row.reason,
            "detail": row.detail if isinstance(row.detail, str) else "",
        }
        for row in dropped.itertuples(index=False)
    ]


def _voice_checks(config: MacawConfig, layout, recording_id: str) -> list[dict]:
    """The further voice found and the lines given to another speaker, each with who decided."""
    from macaw.extractors.audio.content.diarization import (
        describe_further_voice, further_voice_cut, read_further_voice, read_line_speakers, unheard_further_voice, voices_mixed,
    )
    from macaw.extractors.audio.content.line_speakers import SUGGESTED, describe_kept

    rows = []
    found = read_further_voice(config, recording_id)
    if found and not config.text.extra_voices and further_voice_cut(config, recording_id, found):
        rows.append({
            "what": "A further voice",
            "decided": f"{describe_further_voice(found)}; where it speaks is marked to be cut out, from the next run on",
            "by": "a person", "href": "#Voices",
        })
    elif found and not config.text.extra_voices:
        heard = layout.further_voice_path(recording_id)
        waiting = bool(unheard_further_voice(config, recording_id))
        rows.append({
            "what": "A further voice",
            "decided": f"{describe_further_voice(found)}; " + ("nobody has listened to it" if waiting else "a person heard nobody else"),
            "by": "waiting" if waiting else _who_and_when(json.loads(heard.read_text(encoding="utf-8")).get("by")), "href": "#Voices",
        })
    if voices_mixed(config, recording_id):
        kept = read_line_speakers(config, recording_id)
        rows.append({
            "what": "Who speaks each line",
            "decided": "a person found two people in one voice; " + (describe_kept(kept) if kept else "the lines are not checked yet"),
            "by": "waiting" if not kept else "software" if kept.get("route") == SUGGESTED else _who_and_when(kept.get("by")), "href": "#Voices",
        })
    return rows


def _object_starts(config: MacawConfig, layout, recording_id: str) -> dict | None:
    """Where each followed thing starts, and how many starts found by name a person looked at."""
    from macaw.extractors.base import PERSON as BY_PERSON
    from macaw.extractors.video.objects.kept_start import judged_starts
    from macaw.extractors.video.objects.review import decided, waiting
    from macaw.extractors.video.objects.track import FINDER, NOT_FOUND, NOT_HERE, PERSON, load_starts

    entries = [(camera, name, entry) for camera, found in load_starts(config, recording_id).items() for name, entry in found.items()]
    if not config.objects.names or not entries:
        return None
    judged = judged_starts(config, recording_id)
    stands = {key for key, kept in judged.items() if kept.lapsed is None}
    looked = sum(1 for camera, name, entry in entries if entry["from"] == FINDER and (camera, name) in stands)
    count = {kind: sum(1 for _, _, entry in entries if entry["from"] == kind) for kind in (FINDER, PERSON, NOT_HERE, NOT_FOUND)}
    parts = [f"{count[FINDER]} found by name ({looked} kept by a person)"] if count[FINDER] else []
    parts += [f"{count[PERSON]} started by a person"] if count[PERSON] else []
    parts += [f"{count[NOT_HERE]} said not to be on a camera"] if count[NOT_HERE] else []
    parts += [f"{count[NOT_FOUND]} not found and not followed"] if count[NOT_FOUND] else []
    from macaw.extractors.video.objects.refind import CHECK, LOST

    again = [item for _, _, entry in entries for item in entry.get("again", []) if item.get("why") in (LOST, CHECK)]
    moved = {why: sum(1 for item in again if item["why"] == why and item["followed"]) for why in (LOST, CHECK)}
    left = sum(1 for item in again if not item["followed"])
    seen = sum(1 for camera, name, entry in entries if (camera, name) in stands for item in entry.get("again", []) if item.get("why") in (LOST, CHECK))
    parts += [f"found again by name {moved[LOST]} time(s) after being out of view"] if moved[LOST] else []
    parts += [f"moved {moved[CHECK]} time(s) where a check found it elsewhere"] if moved[CHECK] else []
    parts += [f"{left} time(s) several things could be it, not moved"] if left else []
    parts += [f"{seen} of these {len(again)} looks kept by a person"] if again else []
    open_items = waiting(config, recording_id)
    by = "waiting" if open_items else "person" if decided(config, recording_id) == BY_PERSON else "software"
    return {
        "what": "Where each thing starts",
        "decided": f"{len(entries)} thing(s) on the cameras: " + ", ".join(parts) + f"; check on the Review page or with macaw objects -r {recording_id}",
        "by": by, "href": None,
    }


def _rating_frames(config: MacawConfig, layout, recording_id: str) -> list[dict]:
    """For each rating shown frames, the box they were cut to, where to see it and how to give another, and who the
    prompts say is where in them."""
    from macaw.coding.llm.rate import RATE_STEP
    from macaw.coding.llm.rating_frames import CROP_NAME, GIVEN, NO_POSE, PEOPLE, PREVIEW_NAME
    from macaw.coding.llm.rating_masks import KEPT_FRAMES, KEPT_NAME
    from macaw.config.schema import NO_TRANSCRIPT

    said = {PEOPLE: "cut to the bodies of {people}", GIVEN: "cut to the box set for it", NO_POSE: "the whole picture, as no one was named on the camera"}
    rows = []
    for version in config.coding.ratings:
        folder = layout.artifacts_dir(recording_id, f"{RATE_STEP}{version}")
        if not (folder / CROP_NAME).is_file():
            continue
        crop = json.loads((folder / CROP_NAME).read_text(encoding="utf-8"))
        how = said.get(crop["source"], "the whole picture").format(people=", ".join(crop.get("people", [])))
        lender = crop.get("from_recording")
        own = Path(config.project.recording_config_dir) / f"{lender or recording_id}.yaml"
        whose = f"borrowed from {lender}, as frames.from gives, from its {crop['camera']}" if lender else f"from {crop['camera']}"
        alone = config.coding.ratings[version].transcript == NO_TRANSCRIPT
        rows.append({
            "what": f"Frames shown to rating {version}" + (", all it was shown: no transcript, no sound" if alone else ""),
            "decided": f"{whose}, {how}, box {crop['box']}"
                       + (f"; see {folder / PREVIEW_NAME}" if (folder / PREVIEW_NAME).is_file() else "")
                       + f"; another box goes in {own} as coding.ratings.{version}.frames.crop",
            "by": "person" if crop["source"] == GIVEN else "software", "href": None,
        })
        if crop.get("sides"):
            parts = [
                (f"{part['segment']}: " if part["segment"] else "")
                + (f"said, left to right {', '.join(part['order'])}" if part["order"] else f"not said, as {part['not_said']}")
                for part in crop["sides"]
            ]
            rows.append({
                "what": f"Who is where in the frames of rating {version}",
                "decided": "; ".join(parts) + ", by the median centre of each named body over the part rated"
                           + (f"; see {folder / PREVIEW_NAME}" if (folder / PREVIEW_NAME).is_file() else ""),
                "by": "software", "href": None,
            })
        kept = crop.get("kept")
        if kept:
            parts = [(f"{part['segment']}: " if part["segment"] else "") + part["said"] for part in kept["parts"]]
            rows.append({
                "what": f"People kept in the frames of rating {version}, the rest painted grey",
                "decided": f"{', '.join(kept['people'])}, outlined by {kept['model']}; " + "; ".join(parts)
                           + f"; each moment and person in {folder / KEPT_NAME}"
                           + (f", each frame as shown in {folder / KEPT_FRAMES}" if (folder / KEPT_FRAMES).is_dir() else "")
                           + (f", the look in {folder / PREVIEW_NAME}" if (folder / PREVIEW_NAME).is_file() else ""),
                "by": "software", "href": "#Frames" if (folder / KEPT_FRAMES).is_dir() else None,
            })
    return rows


def _who_and_when(stamp: str | None) -> str:
    """'ann 2026-10-26T10:00:00' as 'ann, 2026-10-26'."""
    if not stamp:
        return ""
    who, _, when = stamp.partition(" ")
    return f"{who}, {when[:10]}" if when else who


def _decisions(
    config: MacawConfig, layout, results: RecordingResults, recording_id: str,
    alignment: list[dict], cameras: list[dict], voices: list[dict], dropped: list[dict], frames: list[dict],
    tracks: dict | None = None, signals: list[dict] | None = None,
) -> list[dict]:
    """What the software decided by itself for this recording, beside what a person decided, with where to check it."""
    from macaw.extractors.audio.content.diarization import AUTOMATIC, voice_owners

    rows = []
    rows.append({
        "what": "Which file is whose",
        "decided": f"stated in setup {config.setup.name}: each device's folder and whom it records",
        "by": "person", "href": None,
    })

    if alignment:
        kept = sum(1 for row in alignment if row["accepted"])
        manual = sum(1 for row in alignment if row["method"] == "manual")
        automatic = len(alignment) - kept - manual
        rows.append({
            "what": "Offsets between files",
            "decided": f"{len(alignment)} file(s): {kept} kept by a person, {manual} set by hand, {automatic} automatic",
            "by": "person" if not automatic else "software", "href": "#Alignment",
        })
    if signals:
        rows.append(signal_decision(signals))
    video = _prepared_video(config, recording_id)
    if video is not None:
        rows.append(video)
    if tracks and tracks["ignored"]:
        said = "; ".join(f"{found['file']}: tracks {found['tracks']}, in view {found['seconds']}" for found in tracks["ignored"])
        rows.append({
            "what": "Bodies left out in an area to ignore",
            "decided": f"{said}; the areas are in setup {config.setup.name} (macaw ignore-area)",
            "by": "software", "href": "#Camera",
        })
    if cameras:
        clicked = sum(1 for camera in cameras if camera["people"] and all("clicked" in person["chosen_by"] for person in camera["people"]))
        hows = sorted({person["chosen_by"].removeprefix("suggested ") for camera in cameras for person in camera["people"] if person["chosen_by"].startswith("suggested")})
        suggested = sum(1 for camera in cameras if any(person["chosen_by"].startswith("suggested") for person in camera["people"]))
        kept = sum(1 for camera in cameras if camera["accepted"])
        doubt = sum(1 for camera in cameras if camera["doubt"] and not camera["accepted"])
        parts = [f"{clicked} named by a person's clicks"]
        parts += [f"{suggested} suggested by the software ({'; '.join(hows)})"] if suggested else []
        parts += [f"{kept} kept as they stood by a person"] if kept else []
        parts += [f"{doubt} in doubt"] if doubt else []
        rows.append({
            "what": "Who is on each camera",
            "decided": f"{len(cameras)} camera(s): " + ", ".join(parts),
            # camera by camera: one a person kept does not make another's suggestion theirs
            "by": "software" if any(
                not camera["accepted"] and any(person["chosen_by"].startswith("suggested") for person in camera["people"]) for camera in cameras
            ) else "person",
            "href": "#Camera",
        })
    swaps = results.artifact("pose.keypoints", "swaps.json")
    if swaps is not None:
        count = sum(len(events) for events in json.loads(swaps.read_text(encoding="utf-8")).values())
        rows.append({
            "what": "Track swaps repaired",
            "decided": f"{count} swap(s) between two people's tracks undone",
            "by": "software", "href": "#Frames" if frames else None,
        })
    if voices:
        by = voice_owners(config, recording_id).get("by")
        rows.append({
            "what": "Whose voice is which",
            "decided": f"{len(voices)} voice(s) on the shared microphone" + ("" if by else ", not named yet"),
            "by": "waiting" if not by else "software" if by == AUTOMATIC else _who_and_when(by), "href": "#Voices",
        })
        rows += _voice_checks(config, layout, recording_id)
    stamp_path = layout.corrected_transcript_stamp_path(recording_id)
    if stamp_path.is_file():
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        rows.append({
            "what": "Transcript", "decided": f"corrected by hand from {stamp.get('from', 'an ELAN file')}",
            "by": _who_and_when(f"{stamp.get('by', '')} {stamp.get('at', '')}".strip()), "href": None,
        })
    elif results.artifact("text.asr", TRANSCRIPT_NAME) is not None:
        rows.append({
            "what": "Transcript", "decided": f"as recognised; to correct it, macaw transcript export -r {recording_id}",
            "by": "software", "href": None,
        })
    checked = read_check(layout.transcript_check_path(recording_id))
    if checked:
        source = results.artifact("text.asr", TRANSCRIPT_NAME)
        rows.append({
            "what": "Transcript lines a model marked",
            "decided": f"{describe_check(checked, read_transcript(source) if source is not None else None)}; "
                       f"macaw transcript export -r {recording_id} puts them beside the transcript",
            "by": "software", "href": None,
        })
    if dropped:
        reasons = Counter(row["reason"] for row in dropped)
        rows.append({
            "what": "Speech left out",
            "decided": ", ".join(f"{count} as {reason}" for reason, count in reasons.items()),
            "by": "software", "href": "#Dropped",
        })
    things = _object_starts(config, layout, recording_id)
    if things is not None:
        rows.append(things)
    coded = _model_coding(config, layout, recording_id)
    if coded is not None:
        rows.append(coded)
    rows += _rating_frames(config, layout, recording_id)
    looked = look_summary(layout, recording_id)
    if looked is not None:
        settled = looked["flagged_checked"] == looked["flagged"] and looked["drawn_checked"] == looked["drawn"]
        rows.append({
            "what": "Review frames a model looked at", "decided": f"{describe_look(looked)}; macaw check-look -r {recording_id}",
            "by": "person" if settled else "software", "href": "#Frames" if frames else None,
        })
    notes = read_notes(layout.review_notes_path(recording_id))
    if notes:
        last = notes[-1]
        tags = note_tags(notes)
        rows.append({
            "what": "Notes from review",
            "decided": f"{len(notes)} note(s)" + (f", tagged {', '.join(tags)}" if tags else "") + f"; the latest: {last['text'] or '(no text)'}",
            "by": _who_and_when(f"{last['by']} {last['at']}"), "href": None,
        })
    scale = recording_scale(config, layout, recording_id)
    if scale is not None:
        people = ", ".join(sorted({item.by for item in scale.measurements if item.by}))
        last = max((item.at for item in scale.measurements if item.at), default="")[:10]
        rows.append({
            "what": f"Pixels to {UNIT_NAMES[scale.units]}", "decided": f"{scale.describe()}; exports add {UNIT_NAMES[scale.units]} beside pixels, {DEPTH_NOTE}",
            "by": "settings" if scale.source == HAND else ", ".join(part for part in (people, last) if part), "href": None,
        })
    return rows


def _prepared_video(config: MacawConfig, recording_id: str) -> dict | None:
    from macaw.extractors.prep import load_video_prep

    videos = list(load_video_prep(config, recording_id).values())
    if not videos:
        return None
    made = [video for video in videos if video["file"]]
    if not made:
        return {"what": "Video", "decided": f"{len(videos)} file(s) read as recorded (video.normalise: false)", "by": "software", "href": "#Warnings"}
    rates = ", ".join(sorted({f"{video['fps']:g}" for video in made}, key=float))
    variable = sum(video["variable_rate"] for video in made)
    repeated = sum(video["frames_repeated"] or 0 for video in made)
    dropped = sum(video["frames_dropped"] or 0 for video in made)
    toned = sum(video.get("tone_mapped", False) for video in made)
    return {
        "what": "Video",
        "decided": f"{len(made)} file(s) re-encoded at a constant {rates} fps, upright, with square pixels and frame 0 at their first sound"
        + (f"; {variable} had a variable frame rate" if variable else "")
        + (f"; {toned} tone-mapped from high dynamic range" if toned else "")
        + f"; {repeated} frame(s) repeated and {dropped} left out",
        "by": "software", "href": "#Warnings",
    }


def _frame_rates(config: MacawConfig, recording_ids) -> list[dict]:
    """Each frame rate the project's videos are read at, with how many videos and recordings; empty when there is only one."""
    from macaw.extractors.prep import load_video_prep

    videos: Counter = Counter()
    recordings: dict[float, set[str]] = {}
    for recording_id in recording_ids:
        for video in load_video_prep(config, recording_id).values():
            rate = round(float(video["fps"]), 3)
            videos[rate] += 1
            recordings.setdefault(rate, set()).add(recording_id)
    if len(videos) < 2:
        return []
    return [{"fps": f"{rate:g}", "videos": videos[rate], "recordings": len(recordings[rate])} for rate in sorted(videos)]


def _common_rate(rates: list[float]) -> float | None:
    """The lowest rate when every other one is a whole multiple of it, so video.fps can bring them all to it."""
    lowest = min(rates)
    whole = all(abs(rate / lowest - round(rate / lowest)) <= 1e-3 * round(rate / lowest) for rate in rates)
    return lowest if whole else None


def _model_coding(config, layout, recording_id: str) -> dict | None:
    from macaw.coding.llm.judge import JudgementExtractor
    from macaw.coding.review_queue import random_check_result
    from macaw.store.schema import ANNOTATION_SCHEMA

    machine = layout.step_annotations_path(recording_id, JudgementExtractor.name)
    if not machine.is_file():
        return None
    units = _io.read_file(machine, ANNOTATION_SCHEMA, "annotations")
    reviewed = layout.reviewed_codes_path(recording_id)
    n_reviewed = len(_io.read_file(reviewed, ANNOTATION_SCHEMA, "annotations")) if reviewed.is_file() else 0
    flagged = int(units["needs_review"].fillna(False).sum())
    checked, changed = random_check_result(config, [recording_id])
    # unsure units say little about the sure ones; only the random check does
    check = f", and a person coded {changed} of {checked} units the model was sure of, drawn at random, otherwise" if checked else ""
    return {
        "what": "Speech acts",
        "decided": f"{len(units)} unit(s) coded by a model, {flagged} sent for review, {n_reviewed} decided by a person{check}; "
        f"macaw review --export queue.csv -r {recording_id}",
        "by": "person" if flagged and n_reviewed >= flagged else "software",
        "href": None,
    }


def _feature_notes(layout, recording_id: str) -> tuple[dict[str, dict], list[dict]]:
    """Descriptions and units by feature name, and one version row per step, from the manifest."""
    notes: dict[str, dict] = {}
    versions: dict[str, dict] = {}
    for path in sorted(layout.manifest_fragment_path(recording_id, "x").parent.glob("*.json")):
        for spec in json.loads(path.read_text(encoding="utf-8")).get("features", []):
            notes[spec["name"]] = spec
            versions[spec["extractor"]] = {
                key: spec.get(key) for key in ("extractor", "extractor_version", "backend", "backend_version")
            }
            if spec.get("software"):
                row = versions[spec["extractor"]]
                row["backend_version"] = f"{row['backend_version'] or ''} ({software_named(spec['software'])})".strip()
    return notes, list(versions.values())


def _measures(layout, results: RecordingResults, recording_id: str, notes: dict) -> list[dict]:
    tables = []
    for path in sorted(layout.long_table_path(recording_id).glob("*.parquet")):
        # one row per measure, not the frame-level rows the same file holds
        rows = results.long_table(path.stem, scale=Scale.RECORDING)
        if rows.empty:
            continue
        values = rows.assign(who=_people(rows)).pivot_table(index="feature", columns="who", values="value", aggfunc="first")
        columns = [column for column in values.columns if column != "everyone"]
        columns += ["everyone"] if "everyone" in values.columns else []
        tables.append(
            {
                "source": path.stem,
                "columns": columns,
                "features": [
                    {
                        "name": feature,
                        "description": notes.get(feature, {}).get("description", ""),
                        "unit": notes.get(feature, {}).get("unit"),
                        "cells": [_number(values.at[feature, column]) for column in columns],
                    }
                    for feature in values.index
                ],
            }
        )
    return tables


def _people(rows: pd.DataFrame) -> pd.Series:
    who = rows["subject_id"].astype(object).where(rows["subject_id"].notna(), "everyone")
    pair = rows["subject_id_b"].notna()
    who[pair] = rows.loc[pair, "subject_id"].astype(str) + " & " + rows.loc[pair, "subject_id_b"].astype(str)
    return who


def _segments(config: MacawConfig, layout, recording_id: str, notes: dict, warnings: list[QCWarning]) -> dict | None:
    """Each segment the table names for this recording with the warnings given within it, and every step's
    recording-level values again within each."""
    found = segments_of(config, recording_id)
    if not found:
        return None
    rows = summaries(config, recording_id)
    prepared = layout.artifacts_dir(recording_id, MediaPrepExtractor.name) / PREP_INFO_NAME
    prep = load_prep(config, recording_id) if prepared.is_file() else None
    listed = []
    for segment in found:
        outside = prep is not None and (segment.start_s < prep.t_origin_s or segment.end_s > prep.t_origin_s + prep.duration_s)
        done = bool((rows["segment"].astype(str) == segment.name).any()) if not rows.empty else False
        state = "outside the analysed part, left out" if outside else "summarised" if done else "not yet summarised; run macaw run"
        within = [warning for warning in warnings if warning.details.get("segment") == segment.name]
        listed.append({"name": segment.name, "start": f"{segment.start_s:.2f}", "end": f"{segment.end_s:.2f}",
                       "length": f"{segment.end_s - segment.start_s:.1f}", "state": state,
                       "warnings": [f"{w.subject_id}: {w.message}" if w.subject_id else w.message for w in within]})
    order = {segment.name: index for index, segment in enumerate(found)}
    tables = []
    for source, own in rows.groupby("source", sort=True, observed=True) if not rows.empty else []:
        own = own.assign(who=_people(own))
        values = own.pivot_table(index=["feature", "segment"], columns="who", values="value", aggfunc="first", observed=True)
        columns = [column for column in values.columns if column != "everyone"]
        columns += ["everyone"] if "everyone" in values.columns else []
        keys = sorted(values.index, key=lambda key: (key[0], order.get(key[1], len(order))))
        tables.append({
            "source": str(source),
            "columns": columns,
            "features": [
                {
                    "name": feature, "segment": segment, "first": index == 0 or keys[index - 1][0] != feature,
                    "description": notes.get(feature, {}).get("description", ""), "unit": notes.get(feature, {}).get("unit"),
                    "cells": [_number(values.at[(feature, segment), column]) for column in columns],
                }
                for index, (feature, segment) in enumerate(keys)
            ],
        })
    return {"list": listed, "tables": tables}


def _frames(layout, recording_id: str, page: Path) -> list[dict]:
    directory = layout.renders_dir(recording_id)
    index = directory / "index.csv"
    if not index.is_file():
        return []
    table = pd.read_csv(index)
    groups = _looked_at(layout, recording_id, page)
    for reason, rows in table.groupby("reason", sort=False):
        items = []
        for row in rows.itertuples():
            who = row.subject_id if isinstance(row.subject_id, str) else "anyone"
            items.append(
                {
                    "href": _href(directory / row.file, page),
                    "caption": f"{row.t:.1f} s, {who}, {row.video}",
                }
            )
        groups.append({"reason": str(reason).replace("_", " "), "shots": items})
    # the baseline is the sample to compare against, so it reads last
    return sorted(groups, key=lambda group: group["reason"] == "baseline")


# outlined frames shown beside those kept otherwise, for what an outline looks like there
_OUTLINED_SHOWN = 6


def _kept_frames(config: MacawConfig, layout, recording_id: str, page: Path) -> list[dict]:
    """For each rating that keeps the people, as the model was shown them: the frames where someone was kept by a box or
    a range rather than an outline, and a few outlined."""
    from macaw.coding.llm.rate import RATE_STEP
    from macaw.coding.llm.rating_frames import CROP_NAME
    from macaw.coding.llm.rating_masks import BOX, KEPT_FRAMES, KEPT_NAME, NOT_SEEN, OUTLINE, OUTSIDE, RANGE

    said = {OUTLINE: "outlined", BOX: "kept by the widened box", RANGE: "kept by the range", NOT_SEEN: "not seen", OUTSIDE: "outside the picture"}
    groups = []
    for version in config.coding.ratings:
        folder = layout.artifacts_dir(recording_id, f"{RATE_STEP}{version}")
        if not (folder / KEPT_NAME).is_file() or not (folder / KEPT_FRAMES).is_dir():
            continue
        frames = list(pd.read_parquet(folder / KEPT_NAME).groupby("file", sort=False))
        # frames lent by another recording are of its time, not this one's
        lender = json.loads((folder / CROP_NAME).read_text(encoding="utf-8")).get("from_recording") if (folder / CROP_NAME).is_file() else None
        whose = f"{lender} at " if lender else ""

        def shown(file, rows):
            people = ", ".join(f"{row.subject_id} {said.get(row.kept, row.kept)}" for row in rows.itertuples())
            return {"href": _href(folder / KEPT_FRAMES / file, page), "caption": f"{whose}{rows['t'].iloc[0]:.1f} s: {people}"}

        other = [shown(*frame) for frame in frames if frame[1]["kept"].isin([BOX, RANGE]).any()]
        outlined = [frame for frame in frames if (frame[1]["kept"] == OUTLINE).all()]
        if other:
            groups.append({"reason": f"rating {version}: someone kept by a box or a range, not an outline", "shots": other})
        if outlined:
            count = min(_OUTLINED_SHOWN, len(outlined))
            # spread evenly from the first to the last
            picks = sorted({round(index * (len(outlined) - 1) / max(count - 1, 1)) for index in range(count)})
            groups.append({"reason": f"rating {version}: everyone outlined, {len(picks)} of {len(outlined)}", "shots": [shown(*outlined[index]) for index in picks]})
    return groups


def _looked_at(layout, recording_id: str, page: Path) -> list[dict]:
    """The frames the model flagged and those it passed that a person is to check, each with what it said and the verdict."""
    look = read_look(layout, recording_id)
    checks = read_checks(layout, recording_id)
    directory = layout.renders_dir(recording_id)
    said = {RIGHT: "a person agreed", WRONG: "a person disagreed", None: "not checked yet"}
    groups = []
    for title, entries in (
        ("flagged by the model", [entry for entry in look.get("frames", []) if entry["problems"]]),
        ("passed by the model, drawn for a person to check", [entry for entry in look.get("frames", []) if entry.get("random_check")]),
    ):
        shots = [
            {
                "href": _href(directory / entry["file"], page), "caption": f"{entry['t']:.1f} s, {entry['video']}",
                "note": f"{'; '.join(item['says'] for item in entry['problems']) or 'nothing wrong, says the model'}; {said[look_verdict(entry, checks)]}",
            }
            for entry in entries
        ]
        if shots:
            groups.append({"reason": title, "shots": shots})
    return groups


def _over_time(config, layout, results: RecordingResults, recording_id: str, subjects: list[str], page: Path) -> list[dict]:
    """Drawn when the page is written, from what the steps left; skipped without matplotlib."""
    try:
        require_matplotlib()
    except BackendNotAvailableError:
        return []
    keypoints = results.keypoints()
    keypoints = keypoints[keypoints["subject_id"].notna() & keypoints["x"].notna()]
    seen = {str(who): present_spans(group["t"].to_numpy(dtype=float)) for who, group in keypoints.groupby("subject_id")}
    frames = results.long_table("prosody.frame", features=["f0_hz"])
    frames = frames[frames["subject_id"].notna()]
    pitch_rows = frames[(frames["feature"] == "f0_hz") & frames["value"].notna()]
    pitch = {
        str(who): (group["t_start"].to_numpy(dtype=float), group["value"].to_numpy(dtype=float))
        for who, group in pitch_rows.groupby("subject_id")
    }
    # what the recogniser kept is speech with crosstalk taken out; pitch alone also catches a neighbour
    transcript = results.artifact("text.asr", TRANSCRIPT_NAME)
    if transcript is not None:
        utterances = read_transcript(transcript)
        heard = {
            str(who): list(zip(group["t_start"].astype(float), (group["t_end"] - group["t_start"]).astype(float)))
            for who, group in utterances.groupby("subject_id")
        }
        heard_label = "speaking (transcript)"
    else:
        heard = {who: present_spans(t) for who, (t, _) in pitch.items()}
        heard_label = "pitch found on their mic"
    candidates_path = layout.qc_dir(recording_id) / "candidates.parquet"
    candidates = read_candidates(candidates_path) if candidates_path.is_file() else pd.DataFrame(
        columns=["subject_id", "t_start", "t_end", "reason"]
    )
    directory = layout.renders_dir(recording_id) / "report"
    figures = []
    path = _overview(config, layout, results, recording_id, subjects, candidates, directory / "overview.png")
    if path is not None:
        figures.append({"name": "Overview", "hint": "each person's talk, the measures in qc.overview_features (by default movement and distance) and the codes, on one clock; shaded where a check flagged", "href": _href(path, page)})
    if seen or heard:
        path = timeline_figure(subjects, seen, heard, heard_label, candidates, directory / "timeline.png")
        figures.append({"name": "Seen and heard", "hint": f"when a camera saw each person and when they were heard ({heard_label}); shaded spans were flagged by a check", "href": _href(path, page)})
    if pitch:
        octave = candidates[candidates["reason"].astype(str).str.contains("octave")]
        path = pitch_figure(subjects, pitch, octave, directory / "pitch.png")
        figures.append({"name": "Pitch", "hint": "each person's f0; a band of points an octave above or below the rest is a tracking error, shaded where the octave check found one", "href": _href(path, page)})
    motion = results.long_table("motion.mea", features=["motion_energy"])
    motion = motion[motion["subject_id"].notna()]
    if not motion.empty:
        energy = {
            str(who): (group["t_start"].to_numpy(dtype=float), group["value"].to_numpy(dtype=float))
            for who, group in motion.sort_values("t_start").groupby("subject_id")
        }
        flagged = candidates[candidates["check"].astype(str) == "motion_energy"] if "check" in candidates else candidates.iloc[:0]
        path = motion_figure(subjects, energy, flagged, directory / "motion.png")
        figures.append({"name": "Motion energy", "hint": "share of each person's region that changed from one frame to the next; shaded where the whole picture changed or froze, or nothing moved for a long time", "href": _href(path, page)})
    return figures


def _overview(config, layout, results: RecordingResults, recording_id: str, subjects: list[str], candidates, path: Path) -> Path | None:
    transcript = results.artifact("text.asr", TRANSCRIPT_NAME)
    talk = {}
    if transcript is not None:
        utterances = read_transcript(transcript)
        talk = {
            str(who): list(zip(group["t_start"].astype(float), (group["t_end"] - group["t_start"]).astype(float)))
            for who, group in utterances.groupby("subject_id")
        }
    sources = sorted(path.stem for path in layout.long_table_path(recording_id).glob("*.parquet"))
    lanes = [_lane(config, results, sources, name) for name in _overview_features(config, sources)]
    codes = None
    if layout.annotations_path(recording_id).exists():
        codes = annotations_store.read_annotations(layout.annotations_path(recording_id), recording_id=recording_id)
        codes = codes[~codes["abstained"].astype(bool)]
    times = [edge for spans in talk.values() for start, width in spans for edge in (start, start + width)]
    times += [edge for _, series, _ in lanes for _, _, t, _ in series if t.size for edge in (t.min(), t.max())]
    if codes is not None and not codes.empty:
        times += [codes["t_start"].min(), codes["t_end"].max()]
    if not times:
        return None
    return overview_figure(subjects, talk, lanes, codes, candidates, (float(min(times)), float(max(times))), path)


def _overview_features(config, sources: list[str]) -> list[str]:
    if config.qc.overview_features:
        return list(config.qc.overview_features)
    names = ["motion_energy"] if "motion.mea" in sources else []
    if "pose.kinematics" in sources:
        names += ["left_wrist_speed", "right_wrist_speed"] * (not names)
        names += ["interpersonal_distance", *(measure.name for measure in config.kinematics.measures)]
    return names


def _lane(config, results: RecordingResults, sources: list[str], name: str):
    """(name, [(label, person, t, y)], dots): one series per person or pair, the first table holding the feature."""
    rows = next((found for source in sources if not (found := results.long_table(source, features=[name])).empty), None)
    if rows is None:
        return name, [], False
    rows = rows.sort_values("t_start")
    who, whom = rows["subject_id"].fillna("").astype(str), rows["subject_id_b"].fillna("").astype(str)
    target = config.qc.report_downsample_px * max(1, int(np.ceil(np.ptp(rows["t_start"]) / OVERVIEW_ROW_S)))
    series = []
    for (a, b), group in rows.groupby([who, whom], sort=True):
        t, y = min_max_downsample(group["t_start"].to_numpy(dtype=float), group["value"].to_numpy(dtype=float), target)
        series.append((f"{a} to {b}" if b else a, a or None, t, y))
    return name, series, not (rows["scale"].astype(str) == Scale.FRAME.value).all()


def _warnings(layout, results: RecordingResults, recording_id: str) -> list[QCWarning]:
    found = results.extractor_warnings()
    qc_file = layout.qc_dir(recording_id) / "warnings.json"
    if qc_file.is_file():
        found += [QCWarning(**item) for item in json.loads(qc_file.read_text(encoding="utf-8"))]
    # the same words for the whole recording and for each segment, or at other times, are separate warnings
    unique = {(w.check, w.subject_id, w.severity, w.message, (w.details or {}).get("segment"), w.t_start, w.t_end): w for w in found}
    return sorted(unique.values(), key=lambda w: (SEVERITY_ORDER.get(w.severity, 3), w.check, w.subject_id or ""))


def _base(title: str, heading: str, chip: str, sections: list[tuple[str, str]]) -> dict:
    from macaw import __version__

    return {
        "title": title,
        "heading": heading,
        "chip": chip,
        "sections": sections,
        "version": __version__,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "css": (TEMPLATES / "report.css").read_text(encoding="utf-8"),
    }


def write_recording_report(config: MacawConfig, recording_id: str) -> tuple[Path, dict]:
    """The page, and the counts and waiting gates the project page lists for it."""
    layout = layout_for(config, create=False)
    page = layout.qc_report_path(recording_id)
    recording = build_recording(recording_id, config)
    results = RecordingResults(layout, recording_id)

    notes, versions = _feature_notes(layout, recording_id)
    alignment, alignment_figures = _alignment(config, layout, recording_id, page)
    signals, signal_figures = _signals(config, recording_id, page)
    cameras = _cameras(config, results, recording_id)
    tracks = _tracks(config, layout, results, recording, page)
    voices = _voices(config, layout, recording, page)
    dropped = _dropped(results)
    frames = _frames(layout, recording_id, page)
    warnings = _warnings(layout, results, recording_id)
    counts = Counter(warning.severity for warning in warnings)
    waiting = _waiting(config, recording)
    context = {
        "recording_id": recording_id,
        "subjects": [subject.subject_id for subject in recording.subjects],
        "steps": [row["extractor"] for row in versions],
        "media": _media(config, recording),
        "waiting": waiting,
        "counts": counts,
        "alignment": alignment,
        "alignment_figures": alignment_figures,
        "alignment_clip": _alignment_clip(layout, recording_id, page),
        "signals": signals,
        "signal_figures": signal_figures,
        "decisions": _decisions(config, layout, results, recording_id, alignment, cameras, voices, dropped, frames, tracks, signals),
        "cameras": cameras,
        "tracks": tracks,
        "voices": voices,
        "dropped": dropped,
        "over_time": _over_time(config, layout, results, recording_id, [subject.subject_id for subject in recording.subjects], page),
        "measures": _measures(layout, results, recording_id, notes),
        "segments": _segments(config, layout, recording_id, notes, warnings),
        "frames": frames + _kept_frames(config, layout, recording_id, page),
        "warnings": [
            {**asdict(warning), "when": f"{warning.t_start:.1f}" if warning.t_start is not None else ""}
            for warning in warnings
        ],
        "versions": versions,
    }
    sections = [("Summary", "Summary"), ("Decisions", "Decisions")]
    sections += [("Alignment", "Alignment")] if alignment else []
    sections += [("Signals", "Signals")] if signals else []
    sections += [("Camera", "On camera")] if cameras or tracks else []
    sections += [("Voices", "Voices")] if voices else []
    sections += [("Dropped", "Speech left out")] if dropped else []
    sections += [("Time", "Over time")] if context["over_time"] else []
    sections += [("Measures", "Measures")] if context["measures"] else []
    sections += [("Segments", "Segments")] if context["segments"] else []
    sections += [("Frames", "Review frames")] if context["frames"] else []
    sections += [("Warnings", "Warnings"), ("Versions", "Versions")]
    context.update(_base(f"QC {recording_id}", f"Quality review: {recording_id}", config.project.name, sections))

    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(_environment().get_template("recording.html.j2").render(**context), encoding="utf-8")
    write_decisions(decisions_path(page), recording_id, context["decisions"], waiting)
    return page, {"counts": counts, "waiting": [gate for gate, _ in waiting]}


DECISION_COLUMNS = ["recording_id", "what", "decided", "by"]


def decisions_path(page: Path) -> Path:
    return page.with_name(f"{page.stem}_decisions.csv")


def write_decisions(path: Path, recording_id: str, decisions: list[dict], waiting: list[tuple[str, str]]) -> Path:
    """The page's Decisions table, and each check still waiting for a person, as rows."""
    rows = [{"recording_id": recording_id, "what": row["what"], "decided": row["decided"], "by": row["by"]} for row in decisions]
    rows += [{"recording_id": recording_id, "what": gate, "decided": message, "by": "waiting"} for gate, message in waiting]
    pd.DataFrame(rows, columns=DECISION_COLUMNS).to_csv(path, index=False, encoding="utf-8")
    return path


def standing_page(config: MacawConfig, recording_id: str) -> tuple[Path, dict]:
    """A page written earlier, with the counts and waiting gates the project page lists for it."""
    layout = layout_for(config, create=False)
    warnings = _warnings(layout, RecordingResults(layout, recording_id), recording_id)
    waiting = _waiting(config, build_recording(recording_id, config))
    summary = {"counts": Counter(warning.severity for warning in warnings), "waiting": [gate for gate, _ in waiting]}
    return layout.qc_report_path(recording_id), summary


def changed_since_page(layout, recording_id: str) -> tuple[list[str], list[str]] | None:
    """(steps that ran, files of a person's decisions that changed) since the recording's page was written; None without a page."""
    page = layout.qc_report_path(recording_id)
    if not page.is_file():
        return None
    written = page.stat().st_mtime
    by_hand = layout.human_made(recording_id)
    steps = sorted(path.stem for path in _stamps(layout, recording_id) if path.stat().st_mtime > written)
    decided = sorted(path.name for path in by_hand if path.is_file() and path.stat().st_mtime > written)
    return steps, decided


def stale_pages(layout, recording_ids: list[str]) -> list[str]:
    """The recordings with results whose page is missing or older than a step or a person's decision."""
    stale = []
    for recording_id in recording_ids:
        changed = changed_since_page(layout, recording_id)
        if any(changed) if changed is not None else any(_stamps(layout, recording_id)):
            stale.append(recording_id)
    return stale


def _stamps(layout, recording_id: str) -> list[Path]:
    return list(layout.completion_path(recording_id, "x").parent.glob("*.key"))


def _analyses(config: MacawConfig, links: dict[str, str]) -> list[dict]:
    """Each analysis of the settings with where it stands, and each recording or segment it failed on with why."""
    if not config.analysis:
        return []
    from macaw.analysis.status import standing

    return [
        {**entry, "failed": [{**failure, "href": links.get(failure["recording_id"])} for failure in entry["failed"]]}
        for entry in standing(config)
    ]


def write_project_report(config: MacawConfig, pages: dict[str, tuple[Path, dict]]) -> Path:
    layout = layout_for(config, create=False)
    page = layout.qc_report_path()
    rows = [
        {"recording_id": recording_id, "href": _href(path, page), **summary}
        for recording_id, (path, summary) in sorted(pages.items())
    ]
    rates = _frame_rates(config, sorted(pages))
    analyses = _analyses(config, {rid: _href(path, page) for rid, (path, _) in pages.items()})
    context = _base(
        f"QC {config.project.name}", f"Quality review: {config.project.name}", f"{len(rows)} recording(s)",
        [("Recordings", "Recordings")] + ([("Rates", "Frame rates")] if rates else []) + ([("Analyses", "Analyses")] if analyses else []),
    )
    context["recordings"] = rows
    context["frame_rates"] = rates
    context["analyses"] = analyses
    context["common_rate"] = _common_rate([float(row["fps"]) for row in rates]) if rates else None
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(_environment().get_template("project.html.j2").render(**context), encoding="utf-8")
    summary = pd.DataFrame(
        [
            {"recording_id": recording_id, **{f"n_{kind}": int(found["counts"].get(kind, 0)) for kind in ("fail", "warn", "info")},
             "waiting": "; ".join(found["waiting"]), "page": _href(path, page)}
            for recording_id, (path, found) in sorted(pages.items())
        ],
        columns=["recording_id", "n_fail", "n_warn", "n_info", "waiting", "page"],
    )
    summary.to_csv(page.with_name("qc_summary.csv"), index=False, encoding="utf-8")
    tables = [decisions_path(path) for _, (path, _) in sorted(pages.items())]
    decided = [pd.read_csv(table, dtype=str, keep_default_na=False) for table in tables if table.is_file()]
    if decided:
        pd.concat(decided, ignore_index=True)[DECISION_COLUMNS].to_csv(page.with_name("decisions.csv"), index=False, encoding="utf-8")
    return page
