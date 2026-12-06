"""The check a person makes before the outlines are used: that each thing found by name is the thing meant, where it
starts and where it was looked for by name again."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from macaw.extractors import register_extractor
from macaw.extractors.base import PERSON as BY_PERSON
from macaw.extractors.base import SOFTWARE, Gate, Pending, QCWarning
from macaw.extractors.video.objects.decisions import ABSENT, STARTS, read_decisions
from macaw.extractors.video.objects.kept_start import judged_starts
from macaw.extractors.video.objects.track import FINDER, NOT_FOUND, NOT_HERE, PERSON, ObjectTrackExtractor, load_starts, moment_said
from macaw.project.layout import layout_for
from macaw.project.recording import Recording
from macaw.store.schema import Scale


@dataclass(frozen=True)
class Waiting:
    camera: str
    name: str
    why: str


def open_moments(entry: dict, review: str) -> list[dict]:
    """The looks by name again a person is to look at: with review always each, with flagged those that found several."""
    again = entry.get("again", [])
    return again if review == "always" else [item for item in again if item["candidates"] > 1] if review == "flagged" else []


def waiting(config, recording_id: str, review: str | None = None) -> list[Waiting]:
    """What a person still has to look at; with review always every start and every look by name again, with flagged
    those in doubt, whoever gave the start."""
    review = review or config.objects.review
    if review == "skip":
        return []
    said = read_decisions(layout_for(config, create=False).objects_path(recording_id))
    judged = judged_starts(config, recording_id)
    found = []
    for camera, entries in load_starts(config, recording_id).items():
        for name, entry in entries.items():
            given, absent = name in said[STARTS].get(camera, {}), name in said[ABSENT].get(camera, {})
            if (given and entry["from"] != PERSON) or (absent and entry["from"] != NOT_HERE):
                found.append(Waiting(camera, name, "followed again from what a person said on the next run"))
            elif entry["from"] == NOT_FOUND:
                found.append(Waiting(camera, name, "not found by name: click it on a frame, or say it is not on this camera"))
            elif entry["from"] in (FINDER, PERSON):
                kept = judged.get((camera, name))
                if kept and kept.lapsed is None:
                    continue
                why = [kept.lapsed] if kept else []
                if entry["from"] == FINDER and (review == "always" or entry.get("doubts")):
                    found.append(Waiting(camera, name, "; ".join(why + (entry.get("doubts") or ([] if why else ["found by name, not looked at yet"])))))
                elif entry["from"] == PERSON and (moments := open_moments(entry, review)):
                    found.append(Waiting(camera, name, "; ".join(why + [moment_said(item) for item in moments])))
    return found


def unlooked(config, recording_id: str) -> list[tuple[str, str, dict]]:
    """What the software chose that stands without a person having looked: starts found by name or not found, and the
    looks by name again of a thing a person started; (camera, name, entry)."""
    judged = judged_starts(config, recording_id)
    return [
        (camera, name, entry)
        for camera, entries in load_starts(config, recording_id).items()
        for name, entry in entries.items()
        if (entry["from"] in (FINDER, NOT_FOUND) or (entry["from"] == PERSON and entry.get("again")))
        and not ((kept := judged.get((camera, name))) and kept.lapsed is None)
    ]


def in_doubt(entry: dict) -> list[str]:
    """Why what the software chose for a thing is in doubt: of a start a person gave, only the looks that found several."""
    if entry["from"] == PERSON:
        return [moment_said(item) for item in entry.get("again", []) if item["candidates"] > 1]
    return entry.get("doubts") or []


def decided(config, recording_id: str) -> str:
    """Who decided where the things start and are followed from: the software where any choice of it stands without a
    person having looked, else a person where one said or kept anything."""
    if unlooked(config, recording_id):
        return SOFTWARE
    said = read_decisions(layout_for(config, create=False).objects_path(recording_id))
    if any(said[key] for key in (STARTS, ABSENT)) or any(kept.lapsed is None for kept in judged_starts(config, recording_id).values()):
        return BY_PERSON
    return SOFTWARE


@register_extractor
class ObjectReviewGate(Gate):
    """Held until a person has looked at where each thing found by name starts and where each thing was looked for by
    name again (review always), or at those in doubt (flagged)."""

    name = "objects.review"
    version = "0.2.0"
    scale = Scale.RECORDING
    group = "objects"
    config_sections = ("objects.names", "objects.review")
    requires = (ObjectTrackExtractor.name,)

    @classmethod
    def wanted_by_default(cls, config) -> bool:
        return bool(config.objects.names)

    def inputs_for(self, recording: Recording) -> list[Path]:
        return []

    def pending(self, recording: Recording) -> str | None:
        found = waiting(self.config, recording.recording_id)
        if not found:
            return None
        rid = recording.recording_id
        listed = "; ".join(f"{item.name} on {item.camera}: {item.why}" for item in found)
        return Pending(
            f"where each thing starts waits for a person (objects.review is {self.config.objects.review}): {listed}. Look on the "
            f"Review page, or list them with `macaw objects -r {rid}`; `--keep` keeps what the names found, `--start NAME` "
            "with --camera, --at and --point gives one, `--not-here NAME` says a thing is not on a camera",
            listed,
        )

    def decided_by(self, recording: Recording) -> str | None:
        if not self.config.objects.names:
            return None
        # a keep that lapsed on a rerun is no longer a person's decision
        return decided(self.config, recording.recording_id)

    def notes(self, recording: Recording) -> list[QCWarning]:
        rid = recording.recording_id
        notes = []
        for (camera, name), kept in judged_starts(self.config, rid).items():
            if kept.lapsed is not None:
                notes.append(QCWarning(check="objects_start_lapsed", recording_id=rid, subject_id=None, severity="warn",
                                       message=f"{name} on {camera}: its start was {kept.lapsed}", details={"camera": camera, "name": name}))
            elif kept.how is not None:
                notes.append(QCWarning(
                    check="objects_start_carried", recording_id=rid, subject_id=None, severity="info",
                    message=f"{name} on {camera}: the start {kept.by.split(' ')[0]} kept as found by name carried to objects.track run again, "
                            f"which found it on another frame or box: {kept.how} ({kept.overlap:.0%} of the box)",
                    details={"camera": camera, "name": name, "overlap": round(kept.overlap, 3)},
                ))
        left = [(camera, name, entry, doubts) for camera, name, entry in unlooked(self.config, rid) if (doubts := in_doubt(entry))]
        if not left:
            return notes
        lost = [f"{name} on {camera}" for camera, name, entry, _ in left if entry["from"] == NOT_FOUND]
        doubted = [f"{name} on {camera} ({', '.join(doubts)})" for camera, name, entry, doubts in left if entry["from"] != NOT_FOUND]
        said = ([f"things in doubt were followed without a person looking: {'; '.join(doubted)}"] if doubted else [])
        said += [f"not found by name and so not followed: {', '.join(lost)}"] if lost else []
        return notes + [
            QCWarning(
                check="objects_unreviewed", recording_id=rid, subject_id=None, severity="warn",
                message=f"objects.review is {self.config.objects.review}; " + "; ".join(said),
            )
        ]
