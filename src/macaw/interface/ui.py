"""Small building blocks in the workbench's look: cards, pill buttons, labelled fields, status pills."""

from __future__ import annotations

import json
from urllib.parse import parse_qs

from dash import Input, Output, dcc, html

PILL_CLASS = {"ok": "ok", "warn": "warn", "bad": "bad", "info": "info"}


def asked(search: str | None) -> dict[str, str]:
    """What a link from another page asks this one to show, from ?recording=...&step=..."""
    return {key: values[0] for key, values in parse_qs((search or "").lstrip("?")).items()}


def icon(name: str):
    return html.Span(className=f"icon icon-{name}")


def button(label: str, id=None, *, icon_name: str | None = None, primary: bool = False, small: bool = False, **kwargs):
    classes = " ".join(["button", *(["primary"] if primary else []), *(["small"] if small else [])])
    children = [icon(icon_name), label] if icon_name else label
    return html.Button(children, className=classes, **({"id": id} if id is not None else {}), **kwargs)


def page_message(id: str):
    """Where a page says how an action went; a warning or a failure in it stays in view until put away (assets/messages.js)."""
    close = html.Button(icon("close"), className="message-close", title="Put this message away", **{"data-for": id, "aria-label": "Close"})
    return html.Div([close, html.Div(id=id)], className="page-message")


def pill(text: str, kind: str = "info"):
    return html.Span(text, className=f"pill {PILL_CLASS.get(kind, 'info')}")


def card(title: str, *children, desc: str | None = None, actions=None, flush: bool = False, waits: bool = False, **kwargs):
    """waits: until its body holds more than a line marked empty, the card shows as that line alone."""
    head = [html.Div([html.H2(title), *([html.P(desc)] if desc else [])])]
    if actions is not None:
        head.append(html.Div(actions, className="actions"))
    body = [child for child in children if child is not None]
    return html.Section(
        [html.Div(head, className="card-head"), html.Div(body, className="card-body flush" if flush else "card-body")],
        className="card waits" if waits else "card", **kwargs,
    )


def page_head(title: str, summary=None, actions=None):
    return html.Div(
        [
            html.Div([html.H1(title), html.P(summary, className="summary")]),
            *([html.Div(actions, className="actions")] if actions else []),
        ],
        className="page-head",
    )


def reviewer_input():
    """The reviewer's name in the top bar, kept in this browser; the pages that save a decision read it (assets/reviewer.js)."""
    return dcc.Input(id=REVIEWER, value="", placeholder="needed to save", persistence=True, persistence_type="local", className="reviewer-name")


def name_banner(text: str):
    """Shown, pinned in view, while the page's name is empty; the page's decisions are greyed out meanwhile."""
    return html.Div(text, className="name-banner")


def field(label: str, control, hint=None, *, changed: bool = False):
    return html.Div(
        [html.Label([html.Span(label, className="field-label"), control], className="field"),
         *([html.Div(hint, className="field-hint")] if hint else [])],
        className="field-wrap changed" if changed else "field-wrap",
    )


def table(columns: list[str], rows: list[list], *, numeric: set[str] = frozenset(), fit: bool = False):
    """fit keeps a table of a few short columns as wide as its content instead of the card."""
    head = html.Thead(html.Tr([html.Th(name, className="num" if name in numeric else None) for name in columns]))
    body = html.Tbody(
        [
            html.Tr([html.Td(cell, className="num" if name in numeric else None) for name, cell in zip(columns, row)])
            for row in rows
        ]
    )
    return html.Table([head, body], className="flat fit" if fit else "flat")


def jumps(sections: list[tuple[str, str]]):
    """A row of links to the sections of a long page, by (label, element id)."""
    return html.Nav([html.A(label, href=f"#{anchor}") for label, anchor in sections], className="jumps")


def with_code(text: str):
    """A message with `backticked` parts shown as code."""
    parts = text.split("`")
    if len(parts) % 2 == 0:   # an unmatched backtick is just a character
        return text
    return [html.Code(part) if index % 2 else part for index, part in enumerate(parts) if part]


def command(argv: list[str]):
    """The terminal command a button stands for, so the same step can be run without the GUI."""
    return html.Pre(command_text(argv), className="command")


def command_text(argv: list[str]) -> str:
    """The argv quoted for this machine's shell, so text with quotes, $ or spaces pastes as the same arguments."""
    import shlex
    import subprocess
    import sys

    return subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)


# the recording the one-recording pages show, picked in the header
RECORDING, PREVIOUS, NEXT = "recording", "recording-previous", "recording-next"
REVIEWER = "app-reviewer"
# each recording's checks waiting for a person and the coded units waiting, worked out once per change of page
WAITING = "people-waiting"
ONE_RECORDING_PAGES = ("setup", "review", "segments", "signals", "results")
# the recording each of those pages was last drawn for
SHOWN = {page: f"{page}-recording-shown" for page in ONE_RECORDING_PAGES}


def poll_while_shown(app, interval: str, path: str) -> None:
    """The Interval asks the server only while the page at path is shown, the address read as the app's page_for reads it."""
    app.clientside_callback(
        "function (pathname) { return (pathname || '').split('/').filter(Boolean).join('/').toLowerCase() !== %s; }"
        % json.dumps(path.strip("/").lower()),
        Output(interval, "disabled"), Input("url", "pathname"),
    )


def time_strip(id, **config):
    """Drawn by assets/timeline.js from config: video, camera, offset, scale, length, start, window, editWindow, ticks,
    edits (lanes a person edits), lanes, loudness, timeStore, editStore; times on the video's own clock."""
    return html.Div(id=id, className="time-strip", **{"data-strip": json.dumps(config)})


def empty(text: str):
    return html.P(text, className="none empty")


def note(text, kind: str = "info"):
    return html.Div(text, className=f"note {kind}-note")


def output(code: int, text: str):
    return html.Div([pill("done" if code == 0 else "failed", "ok" if code == 0 else "bad"), html.Pre(text or "(no output)")], className="result")
