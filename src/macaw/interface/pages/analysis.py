"""The project's own analyses: where each stands, running them, and the table each wrote."""

from __future__ import annotations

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


def layout(config_path: Path):
    return html.Div(
        [
            ui.page_head("Analysis", "Your own analyses, run on every recording and named segment."),
            ui.card(
                "Analyses",
                html.Div(id="analysis-list"),
                ui.page_message("analysis-message"),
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
    return [
        ui.table(["Name", "Function", "Settings", "State", "Rows", "Written (UTC)"], rows, numeric={"Rows"}),
        *([html.Ul(broken + failures, className="problems")] if broken or failures else []),
    ]


def shown_table(entry: dict | None):
    if entry is None or entry["rows"] is None or not Path(entry["table"]).is_file():
        return ui.empty("No table yet: run the analyses.")
    path = Path(entry["table"])
    frame = pd.read_csv(path, dtype={"recording_id": str}, nrows=SHOWN_ROWS)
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


def register(app, config_path: Path) -> None:
    @app.callback(
        Output("analysis-list", "children"), Output("analysis-message", "children"),
        Output("analysis-pick", "options"), Output("analysis-pick", "value"),
        Input("url", "pathname"), Input("analysis-run", "n_clicks"), State("analysis-pick", "value"),
    )
    def listed(pathname, _clicks, current):
        if ctx.triggered_id == "url" and (pathname or "/").rstrip("/") != PATH:
            return (no_update,) * 4
        from macaw.analysis.status import standing

        message = None
        if ctx.triggered_id == "analysis-run":
            argv = cli_bridge.build_command(["analyze"], config_path=config_path)
            message = [ui.command(argv), ui.output(*cli_bridge.run_now(argv, cwd=config_path.parent))]
        found = standing(resolve_config(config_path))
        names = [entry["name"] for entry in found]
        return listing(found), message, names, current if current in names else (names[0] if names else None)

    @app.callback(Output("analysis-table", "children"), Input("analysis-pick", "value"), Input("analysis-list", "children"))
    def table(name, _listed):
        if not name:
            return ui.empty("No analyses in the settings yet.")
        from macaw.analysis.status import standing

        return shown_table(next((entry for entry in standing(resolve_config(config_path)) if entry["name"] == name), None))
