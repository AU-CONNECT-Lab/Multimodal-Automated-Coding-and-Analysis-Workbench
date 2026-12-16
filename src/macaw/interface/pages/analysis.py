"""The project's own analyses: where each stands, running them, and the table each wrote."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

import pandas as pd
from dash import Input, Output, State, ctx, dcc, html, no_update

from macaw.config.loader import resolve_config
from macaw.interface import cli_bridge, ui
from macaw.interface.files import file_url

LABEL = "Analysis"
PATH = "/analysis"
# rows of a table shown on the page; the file holds them all
SHOWN_ROWS = 200
PILLS = {"current": "ok", "changed": "warn", "failed": "bad", "cannot run": "bad", "not run": "info"}
# the macaw analyze started from this window, per project
_STARTED: dict[str, cli_bridge.LaunchedCommand] = {}
# two clicks at once start one
_STARTING = threading.Lock()


def layout(config_path: Path):
    return html.Div(
        [
            ui.page_head("Analysis", "Your own analyses, run on every recording and named segment."),
            ui.card(
                "Analyses",
                html.Div(id="analysis-list"),
                ui.page_message("analysis-message"),
                html.Div(id="analysis-progress"),
                dcc.Interval(id="analysis-poll", interval=2000), dcc.Store(id="analysis-state"),
                desc="Each analysis in the settings and whether its table is up to date.",
                actions=ui.button("Run the analyses", "analysis-run", icon_name="refresh"),
            ),
            ui.card(
                "Table",
                html.Div([ui.field("Analysis", dcc.Dropdown(id="analysis-pick", clearable=False, className="picker"))], className="toolbar"),
                html.Div(id="analysis-table"),
                desc="The rows it wrote to the analysis folder.",
            ),
        ]
    )


def listing(found: list[dict]):
    if not found:
        return ui.empty("No analyses in the settings yet; macaw new-analysis writes one to adapt.")
    rows = [
        [
            entry["name"], html.Code(entry["method"]), ", ".join(f"{key} {value}" for key, value in entry["settings"].items()),
            html.Span(ui.pill(entry["state"], PILLS[entry["state"]]), title=entry["why"]),
            "" if entry["rows"] is None else str(entry["rows"]), (entry["written"] or "").replace("T", " ")[:16],
        ]
        for entry in found
    ]
    failures = [
        html.Li(f"{entry['name']} on {failure['recording_id']}{', ' + failure['segment'] if failure['segment'] else ''}: {failure['error']}")
        for entry in found for failure in entry["failed"]
    ]
    broken = [html.Li(f"{entry['name']}: {entry['why']}") for entry in found if entry["state"] == "cannot run"]
    conditions = [html.Li(f"{entry['name']}: {entry['condition']}") for entry in found if entry.get("condition")]
    return [
        ui.table(["Name", "Function", "Settings", "State", "Rows", "Written (UTC)"], rows, numeric={"Rows"}),
        *([html.Ul(conditions, className="hint")] if conditions else []),
        *([html.Ul(broken + failures, className="problems")] if broken or failures else []),
    ]


def shown_table(entry: dict | None):
    if entry is None or entry["rows"] is None or not Path(entry["table"]).is_file():
        return ui.empty("No table yet: run the analyses.")
    path = Path(entry["table"])
    from macaw.analysis.run import IDENTITY

    frame = pd.read_csv(path, dtype={column: str for column in IDENTITY}, nrows=SHOWN_ROWS)
    numeric = {column for column in frame.columns if pd.api.types.is_float_dtype(frame[column])}
    cells = [[_cell(value) for value in row] for row in frame.itertuples(index=False)]
    dictionary = path.with_name(f"{path.stem}_dictionary.csv")
    links = html.Div(
        [
            html.A([ui.icon("open"), "Open the table"], href=file_url(path), target="_blank", className="button"),
            *([html.A([ui.icon("open"), "Open its dictionary"], href=file_url(dictionary), target="_blank", className="button")] if dictionary.is_file() else []),
            *([html.Span(f"the first {SHOWN_ROWS} of {entry['rows']} rows", className="hint")] if entry["rows"] > SHOWN_ROWS else []),
        ],
        className="buttons",
    )
    return [links, html.Div(ui.table(list(frame.columns), cells, numeric=numeric), className="table-scroll")]


def _cell(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def started_state(config_path: Path) -> str | None:
    """What the page last saw of the run started from it: running, or how it ended; None before any."""
    started = _STARTED.get(str(config_path))
    if started is None:
        return None
    code = cli_bridge.exit_code(started)
    return f"{started.started_at} " + ("running" if code is None else f"exit {code}")


def progress(config_path: Path):
    started = _STARTED.get(str(config_path))
    if started is None:
        return None
    code = cli_bridge.exit_code(started)
    said = cli_bridge.tail_log(started.log_path, n_lines=100_000)
    lines = said[-30:]
    if code is None:
        state = ui.pill("running", "warn")
    elif code == 0:
        state = ui.pill("finished", "ok")
    elif any(" failed on " in line for line in said):
        state = ui.pill("finished, some parts failed", "bad")
    else:
        state = ui.pill(f"stopped, exit {code}", "bad")
    return html.Div([
        html.P([state, f" started {started.started_at}"]), ui.command(started.argv),
        html.Pre("\n".join(lines) or "(no output yet)", className="log"),
    ])


def start(config_path: Path):
    """macaw analyze in the background, its output to a log the page shows; one at a time."""
    from macaw.interface.pages.run import _CURRENT
    from macaw.project.layout import layout_for

    key = str(config_path)
    with _STARTING:
        if key in _STARTED and cli_bridge.is_running(_STARTED[key]):
            return ui.note("The analyses are still running.", "warn")
        if key in _CURRENT and cli_bridge.is_running(_CURRENT[key]):
            return ui.note("A run is going on the Run page; when it ends it brings the analyses up to date itself.", "warn")
        argv = cli_bridge.build_command(["analyze"], config_path=config_path)
        log = layout_for(resolve_config(config_path), create=False).work_dir / "gui" / f"analyze_{datetime.now():%Y%m%d-%H%M%S-%f}.log"
        _STARTED[key] = cli_bridge.launch(argv, log, cwd=config_path.parent)
    return None


def register(app, config_path: Path) -> None:
    @app.callback(Output("analysis-message", "children"), Input("analysis-run", "n_clicks"), prevent_initial_call=True)
    def run(_clicks):
        return start(config_path)

    ui.poll_while_shown(app, "analysis-poll", PATH)

    # turning the poll on, as the page is opened, asks at once
    @app.callback(
        Output("analysis-progress", "children"), Output("analysis-state", "data"),
        Input("analysis-poll", "n_intervals"), Input("analysis-poll", "disabled"), State("analysis-state", "data"),
    )
    def poll(_, hidden, known):
        state = started_state(config_path)
        if hidden or (state == known and not (state or "").endswith("running")):
            return no_update, no_update
        return progress(config_path), state if state != known else no_update

    @app.callback(
        Output("analysis-list", "children"), Output("analysis-pick", "options"), Output("analysis-pick", "value"),
        Input("url", "pathname"), Input("analysis-state", "data"), State("analysis-pick", "value"),
    )
    def listed(pathname, _state, current):
        if (pathname or "/").rstrip("/") != PATH:
            return (no_update,) * 3
        from macaw.analysis.status import standing

        found = standing(resolve_config(config_path))
        names = [entry["name"] for entry in found]
        return listing(found), names, current if current in names else (names[0] if names else None)

    @app.callback(Output("analysis-table", "children"), Input("analysis-pick", "value"), Input("analysis-list", "children"))
    def table(name, _listed):
        if not name:
            return ui.empty("No analyses in the settings yet.")
        from macaw.analysis.status import standing

        return shown_table(next((entry for entry in standing(resolve_config(config_path)) if entry["name"] == name), None))
