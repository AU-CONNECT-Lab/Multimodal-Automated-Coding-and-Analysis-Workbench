from __future__ import annotations

from pathlib import Path

import typer

from macaw.exceptions import MacawError

app = typer.Typer()

TEMPLATE = '''"""An analysis of the project's own, run by macaw analyze on each recording and on each of its named segments.

In project.yaml:

analysis:
  - name: {name}
    method: {name}.{name}
    feature: motion_energy
"""

import pandas as pd


def {name}(data, feature="motion_energy"):
    """The correlation of each two people's series of one frame measure."""
    frames = data.features([feature], scale="frame")
    if frames.empty:
        return None
    series = frames.pivot_table(index="t_start", columns="subject_id", values=feature)
    people = [person for person in data.people if person in series.columns]
    rows = []
    for index, first in enumerate(people):
        for second in people[index + 1:]:
            both = series[[first, second]].dropna()
            rows.append({{
                "subject_id": first, "subject_id_b": second, "frames": len(both),
                "r": both[first].corr(both[second]) if len(both) > 2 else None,
            }})
    data.describe("frames", f"Frames in which both people have a value of {{feature}}.", "count")
    data.describe("r", f"Pearson correlation of the two people's {{feature}} over those frames.")
    return pd.DataFrame(rows)
'''


@app.command("analyze", rich_help_panel="Results")
def analyze(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    recordings: str = typer.Option(None, "--recordings", "-r", help="Comma-separated ids or a txt file path. Default: every recording."),
    only: str = typer.Option(None, "--only", help="Comma-separated analysis names. Default: every analysis in the settings."),
    again: bool = typer.Option(False, "--again", help="Run every part again, also where nothing it read has changed."),
) -> None:
    """Run the project's analyses (analysis in project.yaml) on each recording and each named segment, and write each one's table with its data dictionary to analysis/."""
    from macaw.analysis.run import analyze as run_analyses
    from macaw.config.loader import resolve_config
    from macaw.execution.runner import resolve_recordings

    recording_ids = resolve_recordings(resolve_config(config), recordings) if recordings else None
    names = [name.strip() for name in only.split(",") if name.strip()] if only else None
    outcomes = run_analyses(config, recording_ids, names, again=again)
    echo_outcomes(outcomes)
    refresh_project_page(config)
    if any(outcome.failed for outcome in outcomes):
        raise typer.Exit(code=1)


def bring_up_to_date(config: Path, resolved, summary, overrides: dict | None = None) -> None:
    """At the end of a run: the project's analyses brought up to date once no step failed or waits for a person;
    macaw analyze otherwise. overrides: the run's flags besides the settings file, which the analyses read by too."""
    if not resolved.analysis:
        return
    if summary.n_failed or summary.unfinished or summary.waiting:
        typer.echo("analyses not run while steps failed, did not finish or wait for a person; run `macaw analyze` once they are done")
        return
    from macaw.analysis.run import analyze as run_analyses

    try:
        echo_outcomes(run_analyses(config, overrides=overrides))
    except Exception as error:
        typer.echo(f"analyses not run: {error}; see `macaw analyze`")
        return
    refresh_project_page(config, overrides)


def refresh_project_page(config: Path, overrides: dict | None = None) -> None:
    """The QC page of the project, where one was written, again with where the analyses stand."""
    from macaw.cli.qc import write_project_page
    from macaw.project.layout import layout_for
    from macaw.config.loader import resolve_config

    resolved = resolve_config(config, **(overrides or {}))
    if not layout_for(resolved, create=False).qc_report_path().is_file():
        return
    try:
        typer.echo(f"qc page {write_project_page(resolved, {})}")
    except Exception as error:
        typer.echo(f"note: the project's QC page was not written again ({type(error).__name__}: {error}); try `macaw qc --report`", err=True)


def echo_outcomes(outcomes) -> None:
    from macaw.analysis.builtin import condition_of

    for outcome in outcomes:
        typer.echo(str(outcome.table))
        typer.echo(f"{outcome.name}: {outcome.rows} rows; {outcome.computed} computed, {outcome.reused} unchanged")
        if condition_of(outcome.method):
            typer.echo(f"{outcome.name}: {condition_of(outcome.method)}")
        if outcome.waiting:
            typer.echo(f"{outcome.name}: not yet run for {', '.join(outcome.waiting)}, which macaw run has not prepared")
        for failure in outcome.failed:
            where = failure["recording_id"] + (f", segment {failure['segment']}" if failure["segment"] else "")
            typer.echo(f"{outcome.name} failed on {where}: {failure['error']}")


@app.command("new-analysis", rich_help_panel="Cluster and extensions")
def new_analysis(
    name: str = typer.Argument(..., help="A name in lower case with underscores, e.g. movement_sync."),
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
) -> None:
    """Write a working analysis to edit into the project's scripts folder, and print the entry that runs it."""
    import re

    from macaw.config.loader import resolve_config

    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise MacawError(f"'{name}' is not a name in lower case with underscores")
    folder = Path(resolve_config(config).project.scripts_dir)
    path = folder / f"{name}.py"
    if path.exists():
        raise MacawError(f"{path} exists already")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.format(name=name), encoding="utf-8")
    typer.echo(str(path))
    typer.echo(f"Add to project.yaml:\n\nanalysis:\n  - name: {name}\n    method: {name}.{name}\n    feature: motion_energy")
