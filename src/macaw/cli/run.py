from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import typer

from macaw.config.loader import resolve_config
from macaw.config.schema import NO_TRANSCRIPT
from macaw.exceptions import MacawError
from macaw.execution import runner
from macaw.execution.dag import build_dag
from macaw.execution.job_db import JobDB
from macaw.extractors import (
    get_backend,
    get_extractor,
    list_backend_groups,
    list_backends,
    list_extractors,
)
from macaw.extractors.video.pose.backends import BACKEND_GROUP as POSE_BACKENDS
from macaw.logging_setup import get_logger
from macaw.project.layout import layout_for
from macaw.project.setup import require_setup
from macaw.store import cache

app = typer.Typer()
logger = get_logger("run")


@app.command("run", rich_help_panel="Running")
def run(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    recordings: str = typer.Option(None, "--recordings", "-r", help="Comma-separated ids or a txt file path."),
    extractor: list[str] = typer.Option(
        None,
        "--extractor",
        "-e",
        help="Extractor or group name, repeatable. Defaults to pipeline.run, else everything installed.",
    ),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Skip steps whose results are still current; --no-resume runs every step again."),
    workers: int = typer.Option(None, "--workers", "-j", help="Tasks run at once. Default: execution.n_workers."),
    output_dir: Path = typer.Option(
        None, "--output", "-o", help="Overrides project.output_dir. Also read from $MACAW_OUTPUT_DIR."
    ),
    work_dir: Path = typer.Option(
        None, "--work", "-w", help="Logs, job records and cache. Also read from $MACAW_WORK_DIR."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the plan and exit."),
    report: bool = typer.Option(
        True, "--report/--no-report", help="Afterwards, run the quality checks and write the QC page of each recording whose results changed, and the project's."
    ),
    set_: list[str] = typer.Option(None, "--set", help="section.key=value: a setting for this command only. Repeatable."),
) -> None:
    """Run the steps whose results are not yet current, save the settings in effect beside the output, write the QC pages and make the copies the workbench plays."""
    overrides = list(set_ or ())
    # -j goes through the same merge as everything else; no extractor declares the execution
    # section, so it cannot move a config hash and invalidate a cache
    if workers is not None:
        overrides.append(f"execution.n_workers={workers}")

    # the two directories bypass --set: a Windows path is not always a valid YAML scalar,
    # and paths never enter a config hash anyway
    resolved = resolve_config(
        config, cli_overrides=overrides, output_dir=output_dir, work_dir=work_dir
    )
    require_setup(resolved)
    recording_ids = runner.resolve_recordings(resolved, recordings)
    if not recording_ids:
        raise MacawError(f"No recordings found under {resolved.project.raw_dir}")
    wanted = list(extractor or ())
    dag = build_dag(resolved, wanted or None)
    _echo_reporting(resolved, dag, recording_ids)

    if dry_run:
        # as the run would: without resuming, nothing done before counts
        finished = runner.completed_on_disk(resolved, dag, recording_ids) if resume else set()
        for task_id in runner.plan(resolved, recording_ids, wanted, finished):
            typer.echo(task_id)
        _echo_setup_notes(resolved, recording_ids)
        _echo_waiting(runner.check_gates(resolved, dag, recording_ids, finished)[0])
        runner.check_ready(runner.recording_configs(resolved, recording_ids), runner.pending_steps(dag, recording_ids, finished))
        return

    logger.info("%d recordings, extractors: %s", len(recording_ids), ", ".join(wanted) or "all")
    summary = runner.run(
        resolved, recordings=recording_ids, extractors=wanted or None, resume=resume
    )
    typer.echo(f"execution_id {summary.execution_id}")
    typer.echo(
        f"tasks {summary.n_tasks}  done {summary.n_done}  "
        f"cached {summary.n_cached}  failed {summary.n_failed}"
    )
    typer.echo(f"output {summary.output_dir}")
    _echo_waiting(summary.waiting)
    if summary.warnings:
        by_severity: dict[str, int] = {}
        for warning in summary.warnings:
            by_severity[warning.severity] = by_severity.get(warning.severity, 0) + 1
        typer.echo(
            "qc " + "  ".join(f"{severity} {count}" for severity, count in sorted(by_severity.items()))
        )
    _qc_pages(resolved, recording_ids, report)
    write_status_table(config, resolved)
    make_copies(resolved, recording_ids)
    _analyses(config, resolved, summary, {"cli_overrides": overrides, "output_dir": output_dir, "work_dir": work_dir})
    if summary.n_failed:
        raise typer.Exit(code=1)


def _analyses(config: Path, resolved, summary, overrides: dict | None = None) -> None:
    """The project's analyses brought up to date once nothing failed or waits for a person; macaw analyze otherwise.
    overrides: this run's flags besides the settings file, which the analyses read by too."""
    if not resolved.analysis:
        return
    if summary.n_failed or summary.waiting:
        typer.echo("analyses not run while steps failed or wait for a person; run `macaw analyze` once they are done")
        return
    from macaw.analysis.run import analyze
    from macaw.cli.analyze import echo_outcomes, refresh_project_page

    try:
        echo_outcomes(analyze(config, overrides=overrides))
    except Exception as error:
        typer.echo(f"analyses not run: {error}; see `macaw analyze`")
        return
    refresh_project_page(config, overrides)


def _echo_setup_notes(resolved, recording_ids: list[str]) -> None:
    """What reading each recording's folders left out or found missing, which prep.media puts in the QC report too."""
    from macaw.project.recording import build_recording

    for rid in recording_ids:
        try:
            notes = build_recording(rid, resolved).metadata.get("setup_notes", [])
        except MacawError as error:
            notes = [str(error)]
        for note in notes:
            typer.echo(f"note: in {rid}, {note}")


def write_status_table(config: Path, resolved) -> None:
    from macaw.project.status import write_status

    # the run's results stand whether or not the table could be written
    try:
        # the run's own settings, with the output folder and --set it was given
        typer.echo(f"status {write_status(resolved, layout_for(resolved, create=False).status_path())}")
    except Exception as error:
        typer.echo(f"note: no status table written ({type(error).__name__}: {error})", err=True)


def make_copies(resolved, recording_ids: list[str]) -> None:
    from macaw.project.previews import make_missing

    for rid, own in runner.recording_configs(resolved, recording_ids).items():
        # the run's results stand whether or not a copy could be made
        try:
            made, problems = make_missing(own, rid)
        except Exception as error:
            made, problems = [], [f"{type(error).__name__}: {error}"]
        for name, path in made:
            typer.echo(f"copy to play {rid} {name}: {path}")
        for problem in problems:
            typer.echo(f"note: no copy to play made for {rid} ({problem}); make it with `macaw previews -r {rid}`", err=True)


def _qc_pages(resolved, recording_ids: list[str], write: bool) -> None:
    from macaw.cli.qc import write_stale_pages
    from macaw.qc.report import stale_pages

    if write:
        write_stale_pages(resolved, recording_ids)
        return
    stale = stale_pages(layout_for(resolved, create=False), recording_ids)
    if stale:
        typer.echo(f"qc pages out of date for {len(stale)} recording(s); write them with `macaw qc --report`")


def _echo_reporting(config, dag, recording_ids: list[str]) -> None:
    from macaw.coding.llm.backends import concurrency_notice
    from macaw.coding.llm.notes import notes_plan
    from macaw.extractors.video.face.backends import BACKEND_GROUP as FACE_BACKENDS
    from macaw.project.recording import recording_entities

    def said_by_entity(name: str) -> str | None:
        where, llm = get_extractor(name).notes_settings(config)
        if not llm.notes_by:
            return None
        return notes_plan(name, where, llm, {rid: recording_entities(rid, config) for rid in recording_ids})

    notices = []
    if "pose.detect" in dag.nodes and config.pose.backend is not None:
        notices.append(get_backend(POSE_BACKENDS, config.pose.backend).reporting)
    if "face.au" in dag.nodes:
        notices.append(get_backend(FACE_BACKENDS, config.face.backend).reporting)
    for name in sorted(node for node in dag.nodes if node == "coding.judge" or node.startswith("coding.judge.")):
        from macaw.coding.llm.backends import BACKEND_GROUP as LLM_BACKENDS
        from macaw.coding.llm.judge import cloud_notice, units_per_request

        _, llm = get_extractor(name).settings(config)
        backend = get_backend(LLM_BACKENDS, llm.provider)(llm)
        notices.append(cloud_notice(backend, llm))
        notices.append(
            f"{name} sends {llm.n_samples} x ceil(units / {units_per_request(llm)}) requests per recording "
            f"to {llm.provider}, units being the codebook's utterances or turns"
        )
        notices.append(concurrency_notice(name, backend, llm, config.execution.n_workers))
        notices.append(said_by_entity(name))
    for name in sorted(node for node in dag.nodes if node.startswith("coding.rate.")):
        from macaw.coding.llm.backends import BACKEND_GROUP as LLM_BACKENDS
        from macaw.coding.llm.rate import examples_notice, frame_cost_notice, rating_notice, scales_asked

        own, llm = get_extractor(name).settings(config)
        backend = get_backend(LLM_BACKENDS, llm.provider)(llm)
        notices.append(rating_notice(name, backend) if backend.reporting else None)
        scales = scales_asked(config, get_extractor(name).rating)
        where = f"each of {len(own.segments)} segments of each recording" if own.segments else "each recording"
        marked = f", each scale from the stretches {own.excerpts.name} marks for it" if own.excerpts is not None else ""
        notices.append(f"{name} sends {llm.n_samples} x {scales if scales is not None else 'its'} scales requests for {where}{marked} to {llm.provider}")
        notices.append(examples_notice(config, name))
        if own.frames is not None:
            where = "and no transcript" if own.transcript == NO_TRANSCRIPT else "between the lines"
            notices.append(frame_cost_notice(config, name, recording_ids) or (
                f"{name} shows a frame of the video every {own.frames.every_s:g} s {where}; it counts what one frame takes "
                "on the server before asking, and on Ollama stops when the longest request would not fit its context; with the "
                "model loaded, the plan gives that count"
            ))
        if own.frames is not None and own.frames.keep:
            from macaw.extractors.video.objects.track import object_models

            models_used = object_models(config.objects)
            notices.append(f"{name}: {models_used.outline_note()}" if models_used.why else None)
        notices.append(concurrency_notice(name, backend, llm, config.execution.n_workers))
        notices.append(said_by_entity(name))
    if "pose.listening" in dag.nodes:
        from macaw.extractors.video.pose.listening import body_size_notice

        notices.append(body_size_notice(config))
    if "text.diarize" in dag.nodes:
        from macaw.extractors.audio.content.diarization import SHARED_MODE, diarizer_note

        shared = config.text.diarization == SHARED_MODE
        notices.append(f"text.diarize: {note}" if shared and (note := diarizer_note(config)) else None)
    if "objects.track" in dag.nodes:
        from macaw.extractors.video.objects.track import object_models

        models_used = object_models(config.objects)
        notices.append(f"objects.track: {models_used.note()}" if models_used.why else None)
    look = config.qc.look
    if "pose.keypoints" in dag.nodes and config.pose.suggest_names and look.model and look.people:
        from macaw.qc.look import notice

        notices.append(notice(look, "pictures of the people on cameras nobody clicked, for pose.suggest_names,"))
    from macaw.execution import models
    from macaw.execution.backends.local import gpu_notice, visible_cards

    on_card = [name for name in dag.topological_order() if runner.uses_gpu(get_extractor(name), config)]
    notices.append(gpu_notice(on_card, config.execution.n_workers, config.execution.gpu_workers, visible_cards() if on_card else []))
    fetching = models.fetching_steps(dag.topological_order(), config)
    if fetching and not models.offline():
        notices.append(f"model weights for {', '.join(fetching)} are fetched or checked before anything runs; the steps then run offline")
    for notice in notices:
        if notice:
            typer.echo(f"note: {notice}")


def _echo_waiting(waiting) -> None:
    later = [wait for wait in waiting if wait.deferred]
    if later:
        typer.echo("decided during the run, once what they read exists:")
        for wait in later:
            typer.echo(f"  {wait.recording_id}  {wait.gate}: {wait.message}")
    waiting = [wait for wait in waiting if not wait.deferred]
    if not waiting:
        return
    typer.echo(f"waiting for a person ({len({wait.recording_id for wait in waiting})} recording(s)):")
    for wait in waiting:
        typer.echo(f"  {wait.recording_id}  {wait.gate}: {wait.message}")
    typer.echo("everything after these steps runs on the next `macaw run` once they are cleared")


@app.command("run-task", hidden=True)
def run_task(
    config: Path = typer.Option(..., "--config", "-c"),
    recording: str = typer.Option(..., "--recording", "-r", help="The recording's id."),
    extractor: str = typer.Option(..., "--extractor", "-e"),
    execution_id: str = typer.Option(..., "--execution-id"),
) -> None:
    """Run one extractor for one recording, as each task of a run does."""
    resolved = resolve_config(config, recording_id=recording)
    runner.run_task(resolved, recording, extractor, execution_id)


@app.command("fetch-models", hidden=True)
def fetch_models_command(
    config: Path = typer.Option(..., "--config", "-c"),
    recordings: str = typer.Option("", "--recordings", "-r", help="Comma-separated ids."),
    extractor: list[str] = typer.Option(..., "--extractor", "-e"),
) -> None:
    """What a run does before its steps: their model weights, fetched while the network is allowed."""
    from macaw.execution.models import fetch_models

    ids = [part for part in recordings.split(",") if part]
    if fetch_models(config, extractor, ids, strict=False, echo=typer.echo):
        raise typer.Exit(code=1)


@app.command("status", rich_help_panel="Running")
def status(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    execution_id: str = typer.Option(None, "--execution-id", help="A run other than the latest."),
    failed_only: bool = typer.Option(False, "--failed", help="List the failed tasks and their messages."),
    work_dir: Path = typer.Option(
        None, "--work", "-w", help="Where the job records are. Also read from $MACAW_WORK_DIR."
    ),
) -> None:
    """Count the tasks of the latest run by state, or list those that failed."""
    resolved = resolve_config(config, work_dir=work_dir)
    layout = layout_for(resolved, create=False)
    database = JobDB(layout.job_db_path)

    known = database.executions()
    if not known:
        typer.echo("no executions recorded")
        return
    # execution ids start with a timestamp, so the last one sorted is the most recent
    wanted = execution_id or known[-1]

    if failed_only:
        for record in database.failed(wanted):
            typer.echo(f"{record.task_id}\t{record.exit_code}\t{record.message or ''}")
        return

    typer.echo(wanted)
    counts = database.summary(wanted)
    typer.echo("  ".join(f"{name} {count}" for name, count in counts.items() if count))


@app.command("list-extractors", rich_help_panel="Running")
def list_registered(
    group: str = typer.Option(None, "--group", help="Only the extractors of this group, such as audio."),
    backends: bool = typer.Option(False, "--backends", help="Also show registered backends."),
    config: Path = typer.Option(None, "--config", "-c", help="Also report which ones can run here."),
) -> None:
    """List the processing steps and, given a settings file, whether each can run on this computer."""
    resolved = resolve_config(config) if config is not None else None
    for name in list_extractors(group):
        cls = get_extractor(name)
        line = f"{name}\t{cls.group}\t{cls.phase.value}\t{cls.version}"
        if resolved is not None:
            try:
                cls(resolved).check_available()
                line += "\tok"
            except MacawError as error:
                # install instructions run to several lines; one extractor stays one row
                line += "\t" + " ".join(str(error).split())
        typer.echo(line)

    if backends:
        for backend_group in list_backend_groups():
            typer.echo(f"{backend_group}\t{', '.join(list_backends(backend_group))}")


@app.command("clean", rich_help_panel="Running")
def clean(
    config: Path = typer.Option(Path("project.yaml"), "--config", "-c", help="The project's settings file."),
    extractor: str = typer.Option(None, "--extractor", "-e", help="Only this extractor's results. Default: every one."),
    cache_only: bool = typer.Option(
        True, "--cache-only/--all", help="--all also deletes the computed output, keeping what people did by hand."
    ),
    output_dir: Path = typer.Option(None, "--output", "-o", help="Also read from $MACAW_OUTPUT_DIR."),
    work_dir: Path = typer.Option(
        None, "--work", "-w", help="Where the cache is. Also read from $MACAW_WORK_DIR."
    ),
) -> None:
    """Delete stored results so the steps run again: the cache only, or with --all the computed output too."""
    from macaw.execution.runner import _clear_own

    resolved = resolve_config(config, output_dir=output_dir, work_dir=work_dir)
    if extractor is not None:
        # after the settings are read, which make each version under coding.judges and coding.ratings a step
        get_extractor(extractor)
    layout = layout_for(resolved, create=False)
    cache_root = (
        Path(resolved.execution.cache_dir) if resolved.execution.cache_dir else layout.cache_dir
    )

    removed = cache.invalidate(cache_root, extractor=extractor) if cache_root.exists() else 0
    typer.echo(f"cache entries removed {removed}")
    # what unfinished tasks kept for their next try goes too, or that try would pick it up again
    for kept in layout.unfinished_dir.glob(f"*/{extractor or '*'}"):
        shutil.rmtree(kept, ignore_errors=True)
    for answers in layout.cache_dir.glob(f"answers/*/{extractor or '*'}.jsonl"):
        answers.unlink(missing_ok=True)
    targets = (
        sorted(path for path in layout.recordings_dir.glob("*") if path.is_dir())
        if layout.recordings_dir.exists()
        else []
    )
    # a finished step's mark, which a resumed run trusts its outputs by; without it the step looks for its cache, now gone
    for path in targets:
        for done in (path / "done").glob(f"{extractor or '*'}.key"):
            done.unlink(missing_ok=True)
    if cache_only or not targets:
        return
    if extractor is not None:
        typer.confirm(f"--all also deletes what {extractor} computed in the folders of {len(targets)} recordings. Continue?", abort=True)
        for path in targets:
            _clear_own(layout, path.name, extractor)
        typer.echo(f"{extractor}'s output removed from {len(targets)} recording folders")
        return
    typer.confirm(
        f"--all also deletes the computed output in the folders of {len(targets)} recordings under "
        f"{layout.output_dir}. What people did there by hand stays: offsets, voices and cameras named or "
        "accepted, measured scales, labelled frames, corrected transcripts, review decisions and imported "
        "coding. Continue?",
        abort=True,
    )
    kept: Counter[str] = Counter()
    for path in targets:
        made = {item for item in layout.human_made(path.name) if item.is_file()}
        _remove_all_but(path, made)
        kept.update(item.relative_to(path).as_posix() for item in made)
    typer.echo(f"computed output removed from {len(targets)} recording folders")
    if kept:
        typer.echo("kept, made by hand: " + ", ".join(f"{name} in {count}" for name, count in sorted(kept.items())))
        typer.echo("to remove those too, delete the folders yourself")


def _remove_all_but(folder: Path, keep: set[Path]) -> None:
    for path in folder.iterdir():
        if path in keep:
            continue
        if path.is_dir() and any(path in item.parents for item in keep):
            _remove_all_but(path, keep)
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()
