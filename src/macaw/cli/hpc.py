from __future__ import annotations

import os
from pathlib import Path

import typer

from macaw.config.hpc import load_hpc_config
from macaw.config.loader import resolve_config
from macaw.exceptions import MacawError
from macaw.execution import runner, slurm
from macaw.execution.array_map import read_map, recording_for_index
from macaw.execution.job_db import JobDB
from macaw.project.layout import layout_for
from macaw.project.setup import require_setup

app = typer.Typer(help="Run on a Slurm cluster: job arrays you submit with sbatch, and model weights fetched beforehand.")


@app.command("generate")
def generate(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    recordings: str = typer.Option(None, "--recordings", "-r", help="Comma-separated ids or a txt file path."),
    extractor: list[str] = typer.Option(None, "--extractor", "-e", help="Extractor or group name, repeatable. Defaults to pipeline.run."),
    hpc_config: Path = typer.Option(None, "--hpc-config", help="Defaults to $MACAW_HPC_CONFIG, then hpc.yaml beside project.yaml, then the packaged file."),
) -> None:
    """Write job arrays for the steps still to run, one element per recording, and say how to submit them.
    Run it again after a person has cleared what a run stopped at, or after failures: finished steps are left out."""
    resolved = resolve_config(config)
    require_setup(resolved)
    hpc = load_hpc_config(hpc_config, config)
    jobs = slurm.generate(resolved, hpc, runner.resolve_recordings(resolved, recordings), list(extractor or ()))
    for note in jobs.notes:
        typer.echo(f"note: {note}")
    if not jobs.segments:
        typer.echo("nothing left to run")
        _echo_analyses(resolved, bool(jobs.held))
        return
    for number, segment in enumerate(jobs.segments, start=1):
        typer.echo(f"{number}  {'gpu' if segment.gpu else 'cpu'}  {segment.profile}  {', '.join(segment.extractors)}")
    typer.echo(f"{len(jobs.recording_ids)} recording(s), one array element each")
    typer.echo(f"submit from a login node: bash {jobs.directory.as_posix()}/submit.sh")
    if resolved.analysis:
        typer.echo("the closing job also brings the analyses up to date, once every step finished and none waits for a person")


def _echo_analyses(resolved, held: bool) -> None:
    """Where nothing is left to run: the analyses that are not up to date, and why where `macaw analyze` alone may not do."""
    if not resolved.analysis:
        return
    from macaw.analysis.status import BROKEN, CURRENT, FAILED, standing

    found = standing(resolved)
    behind = [f"{entry['name']} ({entry['state']})" for entry in found if entry["state"] not in (CURRENT, BROKEN, FAILED)]
    if behind:
        when = "once the recordings waiting for a person are cleared and run" if held else "(in a short job, or where the results are)"
        typer.echo(f"analyses not up to date: {', '.join(behind)}; `macaw analyze` brings them up to date {when}")
    for entry in found:
        if entry["state"] == FAILED:
            for failure in entry["failed"]:
                where = failure["recording_id"] + (f", segment {failure['segment']}" if failure["segment"] else "")
                typer.echo(f"analysis {entry['name']} failed on {where}: {failure['error']}")
            typer.echo(f"`macaw analyze` runs {entry['name']} again on those, which fail again until the cause is fixed")
        if entry["state"] == BROKEN:
            typer.echo(f"analysis {entry['name']} cannot run: {entry['why']}")


@app.command("prefetch-models")
def prefetch_models(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    extractor: list[str] = typer.Option(None, "--extractor", "-e", help="Extractor or group name, repeatable. Defaults to pipeline.run."),
    hpc_config: Path = typer.Option(None, "--hpc-config", help="Where hf_home is set; found as for generate."),
) -> None:
    """Download the model weights the steps would otherwise fetch while running, into hpc.yaml's hf_home.
    Run it where there is internet and that folder is the one the compute nodes see, e.g. a login node;
    the jobs then run offline."""
    from macaw.execution.dag import build_dag
    from macaw.execution.models import fetch_models

    hpc = load_hpc_config(hpc_config, config)
    if hpc.hf_home is not None:
        os.environ["HF_HOME"] = str(hpc.hf_home)
    resolved = resolve_config(config)
    dag = build_dag(resolved, list(extractor or ()) or None)
    failed = fetch_models(
        config, dag.topological_order(), runner.resolve_recordings(resolved, None), strict=True, echo=typer.echo
    )
    if slurm.JUDGE in dag.nodes and resolved.coding.llm.is_local():
        typer.echo(f"{slurm.JUDGE}: pull {resolved.coding.llm.model} into the model server's own folder yourself, e.g. ollama pull")
    if failed:
        raise typer.Exit(code=1)


@app.command("task", hidden=True)
def task(
    config: Path = typer.Option(..., "--config", "-c"),
    map_path: Path = typer.Option(..., "--map"),
    execution_id: str = typer.Option(..., "--execution-id"),
    extractor: list[str] = typer.Option(..., "--extractor", "-e"),
) -> None:
    """One array element: the recording at $SLURM_ARRAY_TASK_ID, through these steps."""
    index = os.environ.get("SLURM_ARRAY_TASK_ID")
    if index is None:
        raise MacawError("SLURM_ARRAY_TASK_ID is not set: this runs inside a job array written by `macaw hpc generate`")
    recording = recording_for_index(read_map(map_path), int(index))
    resolved = resolve_config(config, recording_id=recording)
    summary = runner.run_recording(resolved, config, recording, list(extractor), execution_id)
    typer.echo(f"{recording}: done {summary.n_done}  cached {summary.n_cached}  failed {summary.n_failed}")
    for wait in summary.waiting:
        typer.echo(f"{recording} waits at {wait.gate}: {wait.message}")
    if summary.n_failed:
        raise typer.Exit(code=1)


@app.command("finish", hidden=True)
def finish(
    config: Path = typer.Option(..., "--config", "-c"),
    map_path: Path = typer.Option(..., "--map"),
    execution_id: str = typer.Option(..., "--execution-id"),
    planned: Path = typer.Option(..., "--planned"),
    wanted: list[str] = typer.Option(None, "--wanted"),
) -> None:
    """The closing job: merges the feature manifest, lists what failed, did not finish and who waits for a person,
    and writes the QC pages."""
    from macaw.cli.qc import write_stale_pages
    from macaw.project.recording import parse_recordings_input

    resolved = resolve_config(config)
    summary = runner.finish(
        resolved, sorted(read_map(map_path)), execution_id, parse_recordings_input(str(planned)), list(wanted or ())
    )
    write_stale_pages(resolved, sorted(read_map(map_path)))
    typer.echo(f"execution_id {execution_id}")
    typer.echo(f"tasks {summary.n_tasks}  done {summary.n_done}  cached {summary.n_cached}  failed {summary.n_failed}")
    for record in JobDB(layout_for(resolved, create=False).job_db_path).failed(execution_id):
        typer.echo(f"failed {record.task_id}: {record.message or ''}  log: {record.log_path or ''}")
    if summary.unfinished:
        typer.echo(
            f"not finished ({len(summary.unfinished)} step(s)): stopped by the scheduler (a time or memory limit, scancel), "
            "never started, left out of the jobs (coding.judge with a model reached over the internet: run it where the model can be reached), "
            "or left to run by a change made while the arrays ran; the array logs in logs/ say which:"
        )
        steps: dict[str, list[str]] = {}
        for task in summary.unfinished:
            recording, _, step = task.partition(":")
            steps.setdefault(recording, []).append(step)
        for recording, names in steps.items():
            typer.echo(f"  {recording}  {', '.join(names)}")
    if summary.waiting:
        typer.echo(f"waiting for a person ({len({wait.recording_id for wait in summary.waiting})} recording(s)):")
        for wait in summary.waiting:
            typer.echo(f"  {wait.recording_id}  {wait.gate}: {wait.message}")
    if summary.n_failed or summary.unfinished or summary.waiting:
        typer.echo("clear those, or fix what failed or ran out, then `macaw hpc generate` again; finished steps are left out")
    from macaw.cli.analyze import bring_up_to_date

    bring_up_to_date(config, resolved, summary)
