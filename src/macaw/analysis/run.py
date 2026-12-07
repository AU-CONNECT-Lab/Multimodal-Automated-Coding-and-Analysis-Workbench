"""macaw analyze: each analysis in the settings run on every recording and on each of its named segments, the result of
each part kept and used again while the analysis's settings, its code and all it read stay as they were."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from macaw import __version__
from macaw.analysis.data import RecordingData, Sources, Span, read_again
from macaw.exceptions import ConfigError, MacawError

# the columns macaw puts first in every analysis table
IDENTITY = ("recording_id", "group_id", "session_id", "task", "run", "segment")
# built-in analyses by name; each a function of (data, **settings) like a project's own
BUILTIN: dict[str, Callable] = {}
PARTS = ".parts"
STATUS = ".status"


@dataclass
class Outcome:
    name: str
    method: str
    table: Path | None = None
    computed: int = 0
    reused: int = 0
    rows: int = 0
    failed: list[dict] = field(default_factory=list)
    # recordings prep.media has not run for, so nothing places them on a clock yet
    waiting: list[str] = field(default_factory=list)
    # [recording_id, segment] of each part in the table, None for the whole recording
    done: list[list] = field(default_factory=list)


def method_of(config, entry) -> tuple[Callable, str]:
    """The function an entry names and what stands for its code: the script file's content, or the package's version."""
    from macaw.config.hashing import hash_referenced_file
    from macaw.project_scripts import script_function, script_path

    if entry.method in BUILTIN:
        return BUILTIN[entry.method], f"pymacaw {__version__}"
    folder = Path(config.project.scripts_dir)
    if "." not in entry.method:
        known = f"a built-in ({', '.join(sorted(BUILTIN))}) or " if BUILTIN else ""
        raise ConfigError(f"analysis {entry.name}: method {entry.method} is not {known}file.function, a function in a file of {folder}")
    function = script_function(folder, entry.method)
    return function, hash_referenced_file(script_path(folder, entry.method))


def check_settings(entry, function: Callable) -> None:
    """Settings the function does not take, and arguments it needs that the settings leave out, are said before it runs."""
    parameters = list(inspect.signature(function).parameters.values())
    if not parameters or parameters[0].kind not in (parameters[0].POSITIONAL_ONLY, parameters[0].POSITIONAL_OR_KEYWORD):
        raise ConfigError(f"analysis {entry.name}: {entry.method} has to take the recording's data as its first argument")
    rest = parameters[1:]
    named = [p for p in rest if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    taken = [p.name for p in named if p.name in ("name", "method")]
    if taken:
        raise ConfigError(f"analysis {entry.name}: {entry.method} has an argument {taken[0]}, which the entry's own key of that name takes; name the argument otherwise")
    settings = entry.settings()
    if not any(p.kind == p.VAR_KEYWORD for p in rest):
        unknown = sorted(set(settings) - {p.name for p in named})
        if unknown:
            takes = ", ".join(p.name for p in named) or "no settings"
            raise ConfigError(f"analysis {entry.name}: {entry.method} takes no {', '.join(unknown)}; it takes {takes}")
    needed = [p.name for p in named if p.default is p.empty and p.name not in settings]
    if needed:
        raise ConfigError(f"analysis {entry.name}: {entry.method} needs {', '.join(needed)}; give them under the entry")


def entry_key(entry, code: str) -> str:
    from macaw.config.hashing import canonical

    return hashlib.sha256(canonical([entry.method, entry.settings(), code]).encode("utf-8")).hexdigest()[:16]


def part_paths(layout, name: str, span: Span) -> tuple[Path, Path]:
    stem = span.recording_id if span.segment is None else f"{span.recording_id}~{hashlib.sha1(span.segment.encode('utf-8')).hexdigest()[:10]}"
    folder = layout.analysis_dir / PARTS / name
    return folder / f"{stem}.json", folder / f"{stem}.parquet"


def status_path(layout, name: str) -> Path:
    return layout.analysis_dir / STATUS / f"{name}.json"


def analyze(
    config_path: Path, recording_ids: list[str] | None = None, names: list[str] | None = None, *, again: bool = False,
    overrides: dict | None = None,
) -> list[Outcome]:
    """overrides: what macaw run was given besides the settings file (cli_overrides, output_dir, work_dir)."""
    sources = Sources(config_path, overrides=overrides)
    entries = list(sources.config.analysis)
    if names:
        unknown = sorted(set(names) - {entry.name for entry in entries})
        if unknown:
            raise ConfigError(f"the settings have no analysis {', '.join(unknown)}; they have {', '.join(e.name for e in entries) or 'none'}")
        entries = [entry for entry in entries if entry.name in names]
    if not entries:
        raise ConfigError("the settings list no analysis; add one under analysis in project.yaml (see the user guide)")
    if recording_ids:
        missing = [rid for rid in recording_ids if rid not in sources.recording_ids]
        if missing:
            raise ConfigError(f"the project has no recording {', '.join(missing)}; it has {', '.join(sources.recording_ids[:8])}{', ...' if len(sources.recording_ids) > 8 else ''}")
    wanted = list(recording_ids) if recording_ids else list(sources.recording_ids)
    # every entry's function and settings are checked before any of them runs
    found, problems = [], []
    for entry in entries:
        try:
            function, code = method_of(sources.config, entry)
            check_settings(entry, function)
            found.append((entry, function, code))
        except MacawError as error:
            problems.append(str(error))
    if problems:
        raise ConfigError("\n".join(problems))
    from macaw.execution.lock import run_lock

    # a run writing the results meanwhile would hand an analysis half a table
    with run_lock(sources.layout.output_dir, "macaw analyze"):
        return [_run_entry(sources, entry, function, code, wanted, again) for entry, function, code in found]


def _run_entry(sources: Sources, entry, function: Callable, code: str, recording_ids: list[str], again: bool = False) -> Outcome:
    key = entry_key(entry, code)
    outcome = Outcome(name=entry.name, method=entry.method)
    pieces, described = [], {}
    for recording_id in recording_ids:
        spans = sources.spans(recording_id)
        if not spans:
            outcome.waiting.append(recording_id)
            continue
        for span in spans:
            info_path, table_path = part_paths(sources.layout, entry.name, span)
            kept = None if again else _kept(sources, info_path, table_path, key)
            if kept is not None:
                table, said = kept
                outcome.reused += 1
            else:
                try:
                    table, said = _compute(sources, entry, function, span)
                    _keep(info_path, table_path, key, table, said)
                except Exception as error:
                    outcome.failed.append({"recording_id": span.recording_id, "segment": span.segment, "error": _said(error, function)})
                    info_path.unlink(missing_ok=True)
                    continue
                outcome.computed += 1
            described.update(said["described"])
            pieces.append(table)
            outcome.done.append([span.recording_id, span.segment])
    out = sources.layout.analysis_dir / f"{entry.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=list(IDENTITY))
    _atomic(out, lambda path: table.to_csv(path, index=False, encoding="utf-8"))
    _dictionary(entry, table, described, out)
    outcome.table, outcome.rows = out, len(table)
    _status(sources, entry, key, outcome, recording_ids)
    return outcome


def _compute(sources: Sources, entry, function: Callable, span: Span) -> tuple[pd.DataFrame, dict]:
    data = RecordingData(sources, span)
    result = _as_table(function(data, **entry.settings()), entry)
    clash = [column for column in result.columns if column in IDENTITY]
    if clash:
        raise MacawError(f"the result has a column {', '.join(clash)}, which macaw adds itself; name it otherwise")
    entities = data.entities
    front = pd.DataFrame(
        {"recording_id": span.recording_id, **{name: entities.get(name) for name in IDENTITY[1:5]}, "segment": span.segment},
        index=result.index,
    )
    said = {"reads": [read.as_dict() for read in data.reads], "described": {column: list(value) for column, value in data.described.items()}}
    return pd.concat([front, result], axis=1), said


def _as_table(result, entry) -> pd.DataFrame:
    if result is None:
        return pd.DataFrame()
    if isinstance(result, pd.DataFrame):
        # a named index, as a groupby leaves it, says whose the row is
        return result.reset_index(drop=not any(name is not None for name in result.index.names))
    if isinstance(result, pd.Series):
        return result.to_frame().T.reset_index(drop=True)
    if isinstance(result, dict):
        return pd.DataFrame([result])
    raise MacawError(f"{entry.method} returned {type(result).__name__}; return a table (a pandas DataFrame), a dict for one row, or None")


def _kept(sources: Sources, info_path: Path, table_path: Path, key: str) -> tuple[pd.DataFrame, dict] | None:
    """The part as it was computed, where its key is the same and every read it made gives what it gave then; None
    otherwise, also where reading it or making a read again fails, so the part runs and any error is its own."""
    if not info_path.is_file() or not table_path.is_file():
        return None
    try:
        said = json.loads(info_path.read_text(encoding="utf-8"))
        if said.get("key") != key:
            return None
        if any(read_again(sources, read) != read["digest"] for read in said["reads"]):
            return None
        return pd.read_parquet(table_path), said
    except Exception:
        return None


def _keep(info_path: Path, table_path: Path, key: str, table: pd.DataFrame, said: dict) -> None:
    info_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _atomic(table_path, lambda path: table.to_parquet(path, index=False))
    except Exception as error:
        raise MacawError(f"the result cannot be kept ({error}); give each column values of one kind") from error
    _atomic(info_path, lambda path: path.write_text(json.dumps({"key": key, **said}, indent=1, default=str), encoding="utf-8"))


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Written beside the file and moved over it, so a stopped run or a second one never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _said(error: Exception, function: Callable) -> str:
    """The error with the line of the analysis's own file it came from."""
    own = getattr(inspect.getmodule(function), "__file__", None)
    where = [frame for frame in traceback.extract_tb(error.__traceback__) if own and Path(frame.filename) == Path(own)]
    line = f" (line {where[-1].lineno} of {Path(own).name})" if where else ""
    return f"{type(error).__name__}: {error}{line}"


def _dictionary(entry, table: pd.DataFrame, described: dict, out: Path) -> None:
    from macaw.project.dictionary import FIXED, fixed_entry, write_dictionary

    step = f"analysis {entry.name} ({entry.method})"
    entries = []
    for column in table.columns:
        if column in described:
            meaning, unit = described[column]
            entries.append({"column": column, "meaning": meaning, "unit": unit, "missing": "The analysis does not say.", "step": step, "settings": entry.settings()})
        elif column in FIXED:
            entries.append({**fixed_entry(column), **({} if column in IDENTITY else {"step": step})})
        else:
            entries.append({
                "column": column, "meaning": f"Given by {entry.method}, which does not describe it (data.describe).",
                "missing": "The analysis does not say.", "step": step, "settings": entry.settings(),
            })
    write_dictionary(entries, out)


def _status(sources: Sources, entry, key: str, outcome: Outcome, recording_ids: list[str]) -> None:
    said = {
        "key": key, "settings": entry.settings(), "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recordings": recording_ids, "everyone": sources.recording_ids, "export_settings": export_settings(sources.config),
        **{name: value for name, value in asdict(outcome).items() if name not in ("table",)},
    }
    _atomic(status_path(sources.layout, entry.name), lambda path: path.write_text(json.dumps(said, indent=1, default=str), encoding="utf-8"))


def export_settings(config) -> str:
    """The settings besides the analysis's own that change what the export gives it: the unit and the scale."""
    from macaw.config.hashing import canonical

    return hashlib.sha256(canonical([config.project.units, config.scale.model_dump(mode="json")]).encode("utf-8")).hexdigest()[:16]


def analyses_run(config) -> list[dict]:
    """Each analysis of the settings that has a table, with the function and settings that made it and how many
    recordings it covers, as its last run wrote them down."""
    from macaw.project.layout import layout_for

    layout = layout_for(config, create=False)
    found = []
    for entry in config.analysis:
        status = read_status(layout, entry.name)
        if status is None or not status.get("rows"):
            continue
        done = status.get("done", [])
        found.append({
            "name": entry.name, "method": status.get("method", entry.method), "settings": status.get("settings", {}),
            "recordings": len({rid for rid, segment in done if segment is None}), "segmented": any(segment is not None for _, segment in done),
        })
    return found


def read_status(layout, name: str) -> dict | None:
    path = status_path(layout, name)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except ValueError:
        return None
