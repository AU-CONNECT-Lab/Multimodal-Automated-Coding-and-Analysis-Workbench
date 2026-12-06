from __future__ import annotations

from pathlib import Path

import typer

from macaw.config.loader import resolve_config
from macaw.exceptions import MacawError
from macaw.execution.runner import resolve_recordings
from macaw.project.previews import make_missing

app = typer.Typer()


@app.command("previews", rich_help_panel="Review")
def previews_command(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    recordings: list[str] = typer.Option(None, "--recording", "-r", help="Recordings to make copies of; every one by default."),
) -> None:
    """Make the small copies, with sound, that the workbench plays: each camera's and the recording's. Copies still current are kept; a run makes them too."""
    resolved = resolve_config(config)
    for rid in resolve_recordings(resolved, ",".join(recordings) if recordings else None):
        try:
            made, problems = make_missing(resolve_config(config, recording_id=rid), rid)
        except (MacawError, OSError) as error:
            typer.echo(f"{rid}: {error}")
            continue
        for name, path in made:
            typer.echo(f"{rid} {name}: {path}")
        for problem in problems:
            typer.echo(f"{rid} {problem}")
        if not made and not problems:
            typer.echo(f"{rid}: already made")
