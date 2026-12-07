"""project.yaml as the settings page edits it: values as the file writes them, edits checked
before they are saved, and the file's comments and layout kept."""

from __future__ import annotations

import io
import os
import re
import tempfile
import types
import typing
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from macaw.config.hashing import hash_extractor_config
from macaw.config.loader import DEFAULTS_PATH, PROJECT_TEMPLATE, deep_merge, load_defaults, load_yaml, resolve_config
from macaw.config.schema import MacawConfig
from macaw.execution.dag import build_dag
from macaw.extractors import get_extractor, list_backends, list_extractors
from macaw.extractors.base import Gate

# the settings most projects change; everything else is edited as text below the form
FORM: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Project", "Where the recordings are, who takes part, and the part of each recording to analyse.", (
        "project.name", "project.raw_dir", "project.output_dir", "project.work_dir", "project.recording_pattern",
        "project.n_subjects", "project.roles", "project.units", "segment.task_start_s", "segment.task_end_s",
        "segment.keep_last_s", "segment.cut_marks",
    )),
    ("Video", "How videos are brought to one frame rate and format.", (
        "video.normalise", "video.fps", "video.quality", "video.encoder",
    )),
    ("Steps", "What a run without a choice of steps runs, and how many recordings run at once.", (
        "pipeline.run", "execution.n_workers", "execution.gpu_workers",
    )),
    ("Tools", "Which program does each kind of measurement, and with which model.", (
        "prosody.backend", "text.asr_backend", "text.asr_model", "text.language", "text.device", "text.diarization", "text.diarizer",
        "text.extra_voices", "pose.backend", "pose.model", "face.backend", "face.model", "gaze.backend", "gaze.model",
        "objects.names", "objects.finder", "objects.tracker",
    )),
    ("Checks by a person", "Where the software waits for a person before going on: always, only when it is unsure, or never.", (
        "align.review", "pose.review", "pose.names_overlap", "pose.suggest_names", "text.voice_review", "text.voice_names_overlap", "objects.review",
        "signals.review",
    )),
    ("Coding", "Coding layers, and the language model that codes speech acts in layer B.", (
        "coding.layers", "coding.codebook", "coding.llm.provider", "coding.llm.model", "coding.llm.base_url",
        "coding.llm.n_samples", "coding.llm.review_threshold", "coding.llm.review_random", "coding.llm.coded_roles", "coding.llm.show",
        "coding.llm.notes", "coding.llm.examples", "coding.llm.reasons", "coding.llm.think",
    )),
    ("A model looks at the review frames", "A model checks the people drawn on the review frames.", (
        "qc.look.provider", "qc.look.model", "qc.look.base_url", "qc.look.people", "qc.look.random_check",
    )),
)

LABELS = {
    "project.name": "Project name",
    "project.raw_dir": "Recordings folder",
    "project.output_dir": "Results folder",
    "project.work_dir": "Working folder",
    "project.recording_pattern": "Recording folder pattern",
    "project.n_subjects": "People per recording",
    "project.roles": "Roles",
    "project.units": "Length unit",
    "segment.task_start_s": "Task starts at (s)",
    "segment.task_end_s": "Task ends at (s)",
    "segment.keep_last_s": "Keep only the last (s)",
    "segment.cut_marks": "Marks cut out",
    "video.normalise": "Bring videos to one format",
    "video.fps": "One frame rate for all (fps)",
    "video.quality": "Quality",
    "video.encoder": "Encoder",
    "pipeline.run": "Steps to run",
    "execution.n_workers": "Recordings at once",
    "execution.gpu_workers": "Of those, on a graphics card",
    "prosody.backend": "Voice measures",
    "text.asr_backend": "Transcription",
    "text.asr_model": "Transcription model",
    "text.language": "Language",
    "text.device": "Transcription device",
    "text.diarization": "Microphones",
    "text.diarizer": "Telling voices apart",
    "text.extra_voices": "Other voices on a shared microphone",
    "pose.backend": "Body pose",
    "pose.model": "Body pose model",
    "face.backend": "Face",
    "face.model": "Face model",
    "gaze.backend": "Where people look",
    "gaze.model": "Gaze model",
    "objects.names": "Things to follow",
    "objects.finder": "Finding things by name",
    "objects.tracker": "Following things",
    "align.review": "Offsets between files",
    "pose.review": "Who is on camera",
    "pose.names_overlap": "Who is who after pose runs again",
    "pose.suggest_names": "Suggest who is who where nobody clicked",
    "text.voice_review": "Voices on a shared microphone",
    "text.voice_names_overlap": "Names after separating again",
    "objects.review": "Where each thing starts",
    "signals.review": "Where each signal file sits",
    "coding.layers": "Coding layers",
    "coding.codebook": "Codebook",
    "coding.llm.provider": "Language model server",
    "coding.llm.model": "Language model",
    "coding.llm.base_url": "Server address",
    "coding.llm.n_samples": "Answers per unit",
    "coding.llm.review_threshold": "Review below this agreement",
    "coding.llm.review_random": "Sure units checked at random",
    "coding.llm.coded_roles": "People to code",
    "coding.llm.show": "What the model is shown besides the words",
    "coding.llm.notes": "Note to the model",
    "coding.llm.examples": "Examples people coded",
    "coding.llm.reasons": "Model says why",
    "coding.llm.think": "Model reasons before answering",
    "qc.look.provider": "Model server",
    "qc.look.model": "Model that reads pictures",
    "qc.look.base_url": "Server address",
    "qc.look.people": "What each person looks like",
    "qc.look.random_check": "Passed frames checked at random",
}

# keys that name a registered backend, so the choices are whatever is installed, plugins included
BACKEND_GROUPS = {
    "prosody.backend": "prosody",
    "text.asr_backend": "asr",
    "text.diarization": "diarization",
    "text.diarizer": "diarizer",
    "pose.backend": "pose",
    "face.backend": "face",
    "gaze.backend": "gaze",
    "objects.finder": "object_finders",
    "objects.tracker": "object_trackers",
    "eyes.reader": "eye_readers",
    "coding.llm.provider": "llm",
    "qc.look.provider": "llm",
}
TEXT_DEVICES = ("auto", "cuda", "cpu")

_KEY_LINE = re.compile(r"^(?P<indent> *)(?P<key>[A-Za-z_][\w.]*):(?P<rest>.*)$")
_COMMENT_LINE = re.compile(r"^ *# ?(?P<text>.*)$")


def _comments(text: str) -> dict[str, str]:
    """Each key's inline comment, or the comment lines right above it."""
    found: dict[str, str] = {}
    stack: list[tuple[int, str]] = []
    above: list[str] = []
    for line in text.splitlines():
        comment = _COMMENT_LINE.match(line)
        if comment:
            above.append(comment["text"].strip())
            continue
        match = _KEY_LINE.match(line)
        if not match:
            above = []
            continue
        indent = len(match["indent"])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        dotted = ".".join([key for _, key in stack] + [match["key"]])
        stack.append((indent, match["key"]))
        inline = re.search(r"\s#\s?(.*)$", match["rest"])
        hint = inline.group(1).strip() if inline else " ".join(above)
        if hint:
            found[dotted] = hint
        above = []
    return found


def hints() -> dict[str, str]:
    return {**_comments(PROJECT_TEMPLATE), **_comments(DEFAULTS_PATH.read_text(encoding="utf-8"))}


def _annotation(dotted: str):
    model: type[BaseModel] = MacawConfig
    annotation = None
    for part in dotted.split("."):
        annotation = model.model_fields[part].annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            model = annotation
    return annotation


def _strip_none(annotation) -> tuple[Any, bool]:
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType) and type(None) in args:
        rest = [arg for arg in args if arg is not type(None)]
        return (rest[0] if len(rest) == 1 else typing.Union[tuple(rest)]), True
    return annotation, False


def control(dotted: str) -> dict[str, Any]:
    """How the form asks for a key: its kind (choice, multi, yes_no, number, text, list, mapping), its options, and whether it may be empty."""
    annotation, optional = _strip_none(_annotation(dotted))
    if annotation is bool:
        return {"kind": "yes_no", "optional": optional}
    if dotted in BACKEND_GROUPS:
        return {"kind": "choice", "options": list_backends(BACKEND_GROUPS[dotted]), "optional": optional}
    if dotted == "text.device":
        return {"kind": "choice", "options": list(TEXT_DEVICES), "optional": optional}
    if dotted == "pipeline.run":
        return {"kind": "multi", "options": [name for name in list_extractors() if not issubclass(get_extractor(name), Gate)]}
    if typing.get_origin(annotation) is Literal:
        return {"kind": "choice", "options": list(typing.get_args(annotation)), "optional": optional}
    if typing.get_origin(annotation) is list:
        (item,) = typing.get_args(annotation)
        if typing.get_origin(item) is Literal:
            return {"kind": "multi", "options": list(typing.get_args(item))}
        return {"kind": "list"}
    if typing.get_origin(annotation) is dict:
        return {"kind": "mapping"}
    if annotation in (int, float):
        return {"kind": "number", "integer": annotation is int, "optional": optional}
    return {"kind": "text", "optional": optional}


def _get(data: dict, dotted: str) -> Any:
    cursor: Any = data
    for part in dotted.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            return None
        cursor = cursor[part]
    return cursor


def file_values(path: Path) -> dict[str, Any]:
    """The form's keys as the file writes them, so a relative folder stays relative; defaults fill the rest."""
    written, _ = load_yaml(path)
    merged = deep_merge(load_defaults(), written)
    return {dotted: _get(merged, dotted) for _, _, keys in FORM for dotted in keys}


def to_form(dotted: str, value: Any) -> Any:
    if control(dotted)["kind"] == "list":
        return ", ".join(str(item) for item in value or [])
    if control(dotted)["kind"] == "mapping":
        # written as project.yaml writes it, so the hint's example can be typed as it stands
        return yaml.safe_dump(dict(value), default_flow_style=True, sort_keys=False).strip() if value else ""
    if control(dotted)["kind"] == "text":
        return "" if value is None else str(value)
    return value


def from_form(dotted: str, value: Any) -> Any:
    kind = control(dotted)
    if kind["kind"] == "list":
        return [item.strip() for item in str(value or "").split(",") if item.strip()]
    if kind["kind"] == "multi":
        return list(value or [])
    if kind["kind"] == "mapping":
        if not str(value or "").strip():
            return {}
        try:
            parsed = yaml.safe_load(str(value))
        except yaml.YAMLError:
            return value  # left as typed, for the check before saving to name
        return parsed if isinstance(parsed, dict) else value
    if kind["kind"] in ("text", "choice") and value in ("", None):
        return None if kind.get("optional") else ("" if kind["kind"] == "text" else None)
    if kind["kind"] == "number" and value is not None and kind["integer"]:
        return int(value)
    return value


def changes(path: Path, form: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Keys whose form value differs from the file, as (in the file, in the form)."""
    now = file_values(path)
    found = {}
    for dotted, value in form.items():
        new = from_form(dotted, value)
        if new != now.get(dotted) and not (new in ("", None, [], {}) and now.get(dotted) in ("", None, [], {})):
            found[dotted] = (now.get(dotted), new)
    return found


def with_values(text: str, values: dict[str, Any]) -> str:
    """The file's text with these keys set; a key it lacks is added under its section."""
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    data = yaml.load(text) or CommentedMap()
    for dotted, value in values.items():
        parts = dotted.split(".")
        cursor = data
        for depth, part in enumerate(parts[:-1]):
            if not isinstance(cursor.get(part), dict):
                cursor[part] = CommentedMap()
                if depth == 0 and len(data) > 1:
                    data.yaml_set_comment_before_after_key(part, before="\n")
            cursor = cursor[part]
        if isinstance(value, list):
            value = CommentedSeq(value)
            value.fa.set_flow_style()
        elif isinstance(value, dict):
            value = CommentedMap(value)
            value.fa.set_flow_style()
        cursor[parts[-1]] = value
    out = io.StringIO()
    yaml.dump(data, out)
    return out.getvalue()


def check(path: Path, text: str) -> MacawConfig:
    """The config this text would give, read beside the real file so relative paths mean the same; raises on any error."""
    handle, temporary = tempfile.mkstemp(suffix=".yaml", prefix=".macaw-check-", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        return resolve_config(Path(temporary))
    finally:
        Path(temporary).unlink(missing_ok=True)


def runs_again(before: MacawConfig, after: MacawConfig) -> list[str]:
    """Steps whose results a change makes out of date: those that hash a changed setting, and everything after them."""
    dag = build_dag(after, list_extractors())
    order = dag.topological_order()
    hit = {name for name in order if hash_extractor_config(before, name) != hash_extractor_config(after, name)}
    reached = set(hit).union(*(dag.descendants(name) for name in hit)) if hit else set()
    return [name for name in order if name in reached and not issubclass(get_extractor(name), Gate)]


def save_for_recording(config_path: Path, recording_id: str, values: dict[str, Any]) -> Path:
    """Sets these keys in one recording's own settings file, which then has to read as before."""
    folder = Path(resolve_config(config_path).project.recording_config_dir)
    path = folder / f"{recording_id}.yaml"
    text = path.read_text(encoding="utf-8") if path.is_file() else None
    folder.mkdir(parents=True, exist_ok=True)
    save(path, with_values(text or "", values))
    try:
        resolve_config(config_path, recording_id=recording_id)
    except Exception:
        # a file that no longer reads is not left behind
        save(path, text) if text is not None else path.unlink(missing_ok=True)
        raise
    return path


def save(path: Path, text: str) -> None:
    """Writes the text with the line endings the file already has."""
    from macaw.store._io import write_text_atomic

    newline = "\r\n" if path.is_file() and b"\r\n" in path.read_bytes() else "\n"
    write_text_atomic(path, text, newline)
