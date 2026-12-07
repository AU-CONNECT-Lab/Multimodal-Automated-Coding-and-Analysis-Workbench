"""Web app. Batch work goes through cli_bridge; no pipeline logic lives in this package."""

from __future__ import annotations

import importlib.util
import json
import mimetypes
import os
import subprocess
import sys
from pathlib import Path

from dash import Dash, Input, Output, State, dcc, html, no_update
from flask import abort, send_file

from macaw.config.loader import resolve_config
from macaw.exceptions import MacawError
from macaw.execution.runner import resolve_recordings
from macaw.interface import ui
from macaw.interface.files import PREFIX, path_from_url
from macaw.interface.pages import agreement, analysis, cameras, overview, results, review, run, segments, settings, setup, signals

PAGES = (overview, setup, cameras, run, review, agreement, segments, signals, results, analysis, settings)
# the tabs along the top; settings is reached by the gear, 3D and Signals show only where a project can use them
TABS = (overview, setup, cameras, run, review, agreement, segments, signals, results, analysis)
# module scripts load only when served as JavaScript, which some Windows registries do not say of .js
mimetypes.add_type("text/javascript", ".js")


def create_app(config_path: Path, *, local: bool = True) -> Dash:
    """local is False for a server reached from another machine, where opening its folders would help nobody."""
    config_path = Path(config_path).resolve()
    app = Dash(
        __name__,
        title="macaw",
        assets_folder=str(Path(__file__).parent / "assets"),
        # the room editor is a set of modules it loads itself, not scripts for every page
        assets_path_ignore=["^room$"],
        suppress_callback_exceptions=True,
        # gzipped replies where flask-compress is installed; an install older than that still opens
        compress=importlib.util.find_spec("flask_compress") is not None,
    )
    app.index_string = index_page(app.index_string, app.get_asset_url)
    # a function, so reloading the page reads the project afresh
    app.layout = lambda: build_layout(config_path, local=local)
    for page in PAGES:
        page.register(app, config_path)
    _register_navigation(app, config_path)

    @app.server.route(PREFIX + "<path:rest>")
    def serve(rest):
        path = path_from_url(rest, resolve_config(config_path))
        if path is None:
            abort(404)
        return send_file(path)

    return app


def index_page(index: str, asset_url) -> str:
    """The page with the look chosen before applied as it opens, and the room editor's module with its import map for three.js."""
    imports = json.dumps({"imports": {"three": asset_url("room/three/three.module.min.js")}})
    # stamped with the file's time, so a browser does not keep an older editor
    stamp = int((Path(__file__).parent / "assets" / "room" / "editor.js").stat().st_mtime)
    editor = f'<script type="module" src="{asset_url("room/editor.js")}?m={stamp}"></script>'
    head = f'{settings.early_look()}\n{{%css%}}\n<script type="importmap">{imports}</script>'
    return index.replace("{%css%}", head, 1).replace("{%renderer%}", "{%renderer%}\n" + editor, 1)


def open_folder(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def _picker(recordings: list[str]):
    return html.Div(
        [
            ui.button("◀", ui.PREVIOUS, title="The recording before"),
            dcc.Dropdown(recordings, recordings[0] if recordings else None, id=ui.RECORDING, clearable=False, maxHeight=480,
                         className="picker", placeholder="recording"),
            ui.button("▶", ui.NEXT, title="The recording after"),
        ],
        id="recording-box", className="recording-box", style={"display": "none"},
    )


def _header(title: str, subtitle: str, *, path: Path, folder: Path | None = None, tabs=TABS, recordings: list[str] | None = None, reviewer: bool = False):
    return html.Header(
        [
            html.Div(
                [
                    html.Span(title, className="title", title=str(path)),
                    html.Span(subtitle, className="subtitle"),
                    _picker(recordings or []),
                    # one name for every page that saves a decision with it
                    *([html.Div(ui.field("Your name", ui.reviewer_input()), className="reviewer-box")] if reviewer else []),
                    html.Div(
                        [
                            *([ui.button("Open folder", "app-open-folder", icon_name="open", title=str(folder))] if folder else []),
                            ui.button("Refresh", "app-refresh", icon_name="refresh"),
                            dcc.Link(ui.icon("settings"), href=settings.PATH, id="nav-settings", className="gear", title="Settings"),
                        ],
                        className="actions",
                    ),
                ],
                className="bar",
            ),
            html.Nav(
                [
                    # a tab left out is kept hidden, as the navigation sets every tab's class
                    dcc.Link([page.LABEL, *([html.Span(id="review-badge", className="badge")] if page is review else [])],
                             href=f"/{page.LABEL.lower()}", id=f"nav-{page.LABEL.lower()}",
                             style=None if page in tabs else {"display": "none"})
                    for page in TABS
                ],
                className="tabs",
            ),
        ],
        id="topbar",
    )


def build_layout(config_path: Path, *, local: bool = True):
    try:
        config = resolve_config(config_path)
    except (MacawError, ValueError) as error:
        # only the settings can be shown until the file reads again
        return html.Div(
            [
                dcc.Location(id="url"),
                _header(config_path.parent.name, "", path=config_path, folder=config_path.parent if local else None),
                html.Main([ui.note(str(error), "bad"), html.Div(settings.layout(config_path), id="page-settings", className="page shown")]),
            ]
        )
    recordings = resolve_recordings(config, None)
    count = len(recordings)
    return html.Div(
        [
            dcc.Location(id="url"),
            _header(config.project.name, f"{count} recording{'s' if count != 1 else ''}", path=config_path,
                    folder=config_path.parent if local else None, tabs=shown_tabs(config), recordings=recordings, reviewer=True),
            html.Main([html.Div(page.layout(config_path), id=f"page-{page.LABEL.lower()}", className="page") for page in PAGES]),
            *[dcc.Store(id=store) for store in ui.SHOWN.values()],
            dcc.Store(id=ui.WAITING),
        ]
    )


def shown_tabs(config) -> tuple:
    return tuple(page for page in TABS if not hasattr(page, "wanted") or page.wanted(config))


def page_for(pathname: str | None) -> str:
    """/review opens the Review page, so a page can be bookmarked or linked to; anything else opens the Overview."""
    wanted = (pathname or "/").strip("/").lower()
    names = [page.LABEL.lower() for page in PAGES]
    return wanted if wanted in names else names[0]


def people_waiting(config_path: Path) -> dict | None:
    """What the ui.WAITING store holds; None where it cannot be worked out, so it is left off rather than wrong."""
    try:
        gates, units = overview.people_waiting(resolve_config(config_path))
    except Exception:
        return None
    return {"gates": gates, "units": units}


def waiting_count(waiting: dict | None) -> str:
    """Gates waiting for a person, plus coded units waiting for one, across the project; empty for none."""
    count = sum(len(gates) for gates in waiting["gates"].values()) + waiting["units"] if waiting else 0
    return str(count) if count else ""


def _register_navigation(app: Dash, config_path: Path) -> None:
    names = [page.LABEL.lower() for page in PAGES]

    @app.callback(
        [Output(f"page-{name}", "className") for name in names]
        + [Output(f"nav-{name}", "className") for name in names] + [Output("recording-box", "style")],
        Input("url", "pathname"),
    )
    def show(pathname):
        shown = page_for(pathname)
        pages = ["page shown" if name == shown else "page" for name in names]
        links = [("gear active" if shown == name else "gear") if name == "settings" else ("active" if shown == name else "") for name in names]
        # the picker shows only where one recording is shown, and keeps its choice elsewhere
        return pages + links + [None if shown in ui.ONE_RECORDING_PAGES else {"display": "none"}]

    pages = list(ui.SHOWN)

    @app.callback(
        [Output(ui.SHOWN[page], "data") for page in pages],
        Input(ui.RECORDING, "value"), Input("url", "pathname"), [State(ui.SHOWN[page], "data") for page in pages],
    )
    def hand_over(rid, pathname, *drawn):
        shown = page_for(pathname)
        return [rid if page == shown and before != rid else no_update for page, before in zip(pages, drawn)]

    @app.callback(Output(ui.WAITING, "data"), Input("url", "pathname"))
    def waiting(_):
        return people_waiting(config_path)

    @app.callback(Output("review-badge", "children"), Input(ui.WAITING, "data"))
    def badge(waiting):
        return waiting_count(waiting)

    @app.callback(Output("app-open-folder", "className"), Input("app-open-folder", "n_clicks"), prevent_initial_call=True)
    def show_folder(_):
        open_folder(config_path.parent)
        return "button"

    app.clientside_callback(
        "function (clicks) { if (clicks) { window.location.reload(); } return window.dash_clientside.no_update; }",
        Output("app-refresh", "title"),
        Input("app-refresh", "n_clicks"),
        prevent_initial_call=True,
    )
