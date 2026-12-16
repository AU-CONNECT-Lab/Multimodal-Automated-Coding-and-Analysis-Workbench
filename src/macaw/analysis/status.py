"""Where each analysis of the settings stands, worked out without running it, for the workbench and its Overview."""

from __future__ import annotations

import os
from pathlib import Path

from macaw.analysis.builtin import condition_of
from macaw.analysis.run import entry_key, export_settings, method_of, read_status, status_path
from macaw.exceptions import MacawError

NOT_RUN, CURRENT, CHANGED, FAILED, BROKEN = "not run", "current", "changed", "failed", "cannot run"


def standing(config) -> list[dict]:
    """One entry per analysis: its settings, its state and why, and what its last run wrote."""
    from macaw.execution.runner import resolve_recordings
    from macaw.project.layout import layout_for

    layout = layout_for(config, create=False)
    everyone = resolve_recordings(config, None) if config.analysis else []
    found = []
    for entry in config.analysis:
        said = read_status(layout, entry.name)
        row = {
            "name": entry.name, "method": entry.method, "settings": entry.settings(), "table": layout.analysis_dir / f"{entry.name}.csv",
            "rows": said["rows"] if said else None, "written": said["written"] if said else None, "failed": said["failed"] if said else [],
            "condition": condition_of(entry.method),
        }
        try:
            key = entry_key(entry, method_of(config, entry)[1])
        except MacawError as error:
            found.append({**row, "state": BROKEN, "why": str(error)})
            continue
        if said is None:
            state, why = NOT_RUN, "macaw analyze has not run it"
        elif said["key"] != key:
            state, why = CHANGED, "its settings or its function changed since it ran"
        elif sorted(said.get("everyone", [])) != sorted(everyone):
            state, why = CHANGED, "recordings were added to the project or left out since it ran"
        elif sorted(said["recordings"]) != sorted(everyone):
            state, why = CHANGED, f"it ran on {len(said['recordings'])} of the {len(everyone)} recordings (-r)"
        elif said.get("export_settings") != export_settings(config):
            state, why = CHANGED, "the unit or the scale changed since it ran"
        elif _newer_inputs(layout, config, everyone, status_path(layout, entry.name)):
            state, why = CHANGED, "results it may read changed since it ran"
        elif said["failed"]:
            state, why = FAILED, f"it failed on {len(said['failed'])} recording(s) or segment(s)"
        else:
            state, why = CURRENT, "nothing it reads changed since it ran"
        found.append({**row, "state": state, "why": why})
    return found


def _newer_inputs(layout, config, recording_ids: list[str], status: Path) -> bool:
    """Whether a measure, code, segment table, warning or scale was written after the analysis ran; a step's own tables
    change with these."""
    since = status.stat().st_mtime_ns
    paths = [Path(config.project.segments), Path(config.project.marks)]
    for rid in recording_ids:
        paths += [
            layout.long_table_path(rid), layout.annotations_path(rid), layout.segment_rows_path(rid), layout.scale_path(rid),
            layout.qc_dir(rid) / "warnings.json", layout.qc_dir(rid) / "candidates.parquet",
        ]
    return any(_newest(path) > since for path in paths)


def _newest(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_mtime_ns
    times = [path.stat().st_mtime_ns]
    with os.scandir(path) as found:
        times += [item.stat().st_mtime_ns for item in found if item.is_file()]
    return max(times)
