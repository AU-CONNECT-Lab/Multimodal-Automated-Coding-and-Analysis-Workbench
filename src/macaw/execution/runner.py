"""Ties config, recordings, DAG, cache and backend together. The one entry point `macaw run` uses."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from pathlib import Path

from macaw.config.hashing import hash_extractor_config, hash_value, prepare
from macaw.config.schema import MacawConfig
from macaw.exceptions import BackendNotAvailableError, ConfigError, MacawError
from macaw.execution.backends.base import JobSpec
from macaw.execution.backends.local import LocalBackend, visible_cards
from macaw.execution.dag import build_dag
from macaw.execution.job_db import JobDB, JobRecord, now
from macaw.execution import models
from macaw.execution.lock import run_lock
from macaw.execution.output_checker import completed_tasks, load_rules
from macaw.extractors import get_extractor
from macaw.extractors.base import Phase, QCWarning, distribution_version
from macaw.project.cuts import in_cuts
from macaw.project.layout import layout_for, new_execution_id
from macaw.project.manifest import FeatureManifest, merge_manifests, write_manifest
from macaw.project.marks import cut_spans
from macaw.project.recording import build_recording, detect_recordings, parse_recordings_input, recording_entities
from macaw.project.segments import SUMMARY_STEP
from macaw.project.segments import check_recordings as check_segment_recordings
from macaw.project_scripts import code_file_of
from macaw.store import annotations as annotations_store
from macaw.store import body_model as body_model_store
from macaw.store import cache as cache_store
from macaw.store import keypoints as keypoints_store
from macaw.store import longtable as longtable_store
from macaw.store.look import look
from macaw.store.schema import LONG_TABLE_SCHEMA, Scale


@dataclass
class GateWait:
    recording_id: str
    gate: str
    message: str
    # waiting for steps of this run rather than for a person
    deferred: bool = False


@dataclass
class RunSummary:
    execution_id: str
    n_tasks: int
    n_done: int
    n_cached: int
    n_failed: int
    warnings: list[QCWarning]
    output_dir: Path
    waiting: list[GateWait] = field(default_factory=list)
    # tasks a cluster run left neither finished, failed nor waiting for a person: stopped by the scheduler, never started
    unfinished: list[str] = field(default_factory=list)


def task_id_for(recording_id: str, extractor: str) -> str:
    return f"{recording_id}:{extractor}"


def resolve_recordings(config: MacawConfig, requested: str | None) -> list[str]:
    """A comma list, a file of ids, or None meaning every detected recording minus exclusions."""
    if requested:
        found = parse_recordings_input(requested)
    else:
        found = detect_recordings(
            config.project.raw_dir,
            config.project.recording_pattern,
            config.project.recording_prefix,
        )
    excluded = set(config.project.excluded_recordings)
    return [recording_id for recording_id in found if recording_id not in excluded]


def plan(
    config: MacawConfig,
    recording_ids: list[str],
    extractors: list[str],
    finished: set[str] | None = None,
) -> list[str]:
    """What would run, in order, without running it. Gates are checked, not listed; finished tasks are left out."""
    dag = build_dag(config, extractors or None)
    check_recording_steps(config, dag, recording_ids, extractors)
    gates = _gates(dag)
    _, blocked, _ = check_gates(config, dag, recording_ids, finished, keep_notes=False)
    skip = blocked | (finished or set())
    return [
        task_id_for(recording_id, name)
        for name in dag.topological_order()
        if name not in gates
        for recording_id in recording_ids
        if task_id_for(recording_id, name) not in skip
    ]


def _job_dependencies(dag, name: str, gates: set[str]) -> set[str]:
    """A gate is not a job, so whatever waits on it waits on what the gate itself needs."""
    found: set[str] = set()
    for dependency in dag.dependencies(name):
        found |= _job_dependencies(dag, dependency, gates) if dependency in gates else {dependency}
    return found


def _gates(dag) -> list[str]:
    return [name for name in dag.topological_order() if dag.nodes[name].phase == Phase.INTERACTIVE]


class Survey:
    """One look at where a project's tasks stand: each recording's settings, the recording and its tasks' keys are
    worked out once and shared by everything that asks, so a file changed meanwhile is not seen."""

    def __init__(self, config: MacawConfig, recording_ids: list[str]):
        self.config = config
        # each recording's tasks by its own settings, such as pose.review or another setup
        self.own = recording_configs(config, list(recording_ids))
        self._on_disk: set[str] | None = None
        self._recordings: dict[str, object] = {}
        self._prepared: dict[int, tuple] = {}
        self._keys: dict[tuple[str, str], str | None] = {}
        self._stamps: dict[tuple[str, str], str | None] = {}
        self._gates: dict[tuple, str | None] = {}
        self._looked: dict = {}

    @cached_property
    def layout(self):
        return layout_for(self.config, create=False)

    def on_disk(self) -> set[str]:
        """Tasks whose outputs are all there, whatever they were made from."""
        if self._on_disk is None:
            self._on_disk = completed_tasks(self.layout.output_dir, _output_rules(self.config))
        return self._on_disk

    def recording(self, recording_id: str):
        """Raises MacawError for a recording that cannot be read."""
        if recording_id not in self._recordings:
            try:
                self._recordings[recording_id] = build_recording(recording_id, self.own[recording_id])
            except MacawError as error:
                self._recordings[recording_id] = error
        found = self._recordings[recording_id]
        if isinstance(found, MacawError):
            raise found
        return found

    def key(self, recording_id: str, name: str) -> str | None:
        """None where the key cannot be worked out, which means running it again, where the error shows."""
        if (recording_id, name) not in self._keys:
            own = self.own[recording_id]
            try:
                # the recordings without settings of their own share the project's
                if id(own) not in self._prepared:
                    self._prepared[id(own)] = prepare(own)
                config_hash = hash_extractor_config(own, name, self._prepared[id(own)])
                with look(self._looked):
                    self._keys[recording_id, name] = task_key(own, name, self.recording(recording_id), config_hash)
            except Exception:
                self._keys[recording_id, name] = None
        return self._keys[recording_id, name]

    def stamp(self, recording_id: str, name: str) -> str | None:
        """The key a task's outputs were made with; None where there is none to read."""
        if (recording_id, name) not in self._stamps:
            path = self.layout.completion_path(recording_id, name)
            try:
                self._stamps[recording_id, name] = path.read_text(encoding="utf-8")
            except (OSError, ValueError):   # a stamp that cannot be read means run it again
                self._stamps[recording_id, name] = None
        return self._stamps[recording_id, name]

    def gate(self, recording_id: str, gate: str, missing: tuple[str, ...] | None, ask) -> str | None:
        """What a gate waits for, asked once for each set of its upstream tasks not yet finished."""
        if (recording_id, gate, missing) not in self._gates:
            self._gates[recording_id, gate, missing] = ask()
        return self._gates[recording_id, gate, missing]


def check_gates(
    config: MacawConfig, dag, recording_ids: list[str], finished: set[str] | None = None, survey: Survey | None = None,
    keep_notes: bool = True,
) -> tuple[list[GateWait], set[str], dict[tuple[str, str], list[QCWarning]]]:
    """Gates are checked here, in-process; one not yet cleared holds back everything after it for that recording.
    With finished given, a gate whose upstream tasks are not all in it is deferred until they are."""
    waiting: list[GateWait] = []
    blocked: set[str] = set()
    notes: dict[tuple[str, str], list[QCWarning]] = {}
    gates = _gates(dag)
    if not gates:
        return waiting, blocked, notes
    upstream = {gate: sorted(dag.ancestors(gate) - set(gates)) for gate in gates}
    survey = survey or Survey(config, recording_ids)
    for recording_id in recording_ids:
        recording, unreadable = None, None
        try:
            recording = survey.recording(recording_id)
        except MacawError as error:
            unreadable = str(error)
        for gate in gates:
            missing = [
                name for name in upstream[gate] if task_id_for(recording_id, name) not in finished
            ] if finished is not None else []
            extractor = get_extractor(gate)(survey.own[recording_id])

            def ask() -> str | None:
                try:
                    if finished is not None and recording is not None and not missing:
                        extractor.clear_by_itself(recording)
                    return (
                        unreadable if recording is None
                        else f"checked once {', '.join(missing)} has run" if missing
                        else extractor.pending(recording)
                    )
                except MacawError as error:
                    return str(error)

            reason = survey.gate(recording_id, gate, None if finished is None else tuple(missing), ask)
            if reason is None:
                if keep_notes:
                    notes[(recording_id, gate)] = extractor.notes(recording)
                continue
            waiting.append(
                GateWait(
                    recording_id=recording_id,
                    gate=gate,
                    message=reason,
                    deferred=bool(missing) and recording is not None,
                )
            )
            blocked.add(task_id_for(recording_id, gate))
            blocked.update(task_id_for(recording_id, name) for name in dag.descendants(gate))
    return waiting, blocked, notes


def completed_on_disk(config: MacawConfig, dag, recording_ids: list[str], survey: Survey | None = None) -> set[str]:
    """Tasks whose outputs are there and were made from what is there now: the same version,
    config and inputs as when they ran, and nothing upstream about to run again."""
    survey = survey or Survey(config, recording_ids)
    on_disk = survey.on_disk()
    gates = set(_gates(dag))
    current: set[str] = set()
    for recording_id in recording_ids:
        try:
            survey.recording(recording_id)
        except MacawError:
            continue
        for name in dag.topological_order():
            task_id = task_id_for(recording_id, name)
            if name in gates or task_id not in on_disk:
                continue
            needed = _job_dependencies(dag, name, gates)
            if any(task_id_for(recording_id, dependency) not in current for dependency in needed):
                continue
            stamp = survey.stamp(recording_id, name)
            if stamp is not None and stamp == survey.key(recording_id, name):
                current.add(task_id)
    return current


def recording_configs(config: MacawConfig, recording_ids: list[str]) -> dict[str, MacawConfig]:
    """The settings each recording's tasks run with: the project's as a run archives them, with the recording's own file
    laid over them, read the way a task reads it. A recording without a file of its own runs the project's."""
    from macaw.config.loader import RESOLVED_FILENAME, _dump_config, read_once, resolve_config

    folder = Path(config.project.recording_config_dir)
    own = [rid for rid in recording_ids if (folder / f"{rid}.yaml").is_file()]
    configs = {rid: config for rid in recording_ids}
    if not own:
        return configs
    with tempfile.TemporaryDirectory(prefix="macaw_settings_", dir=config.project.scratch_dir or None) as scratch:
        dumped = _dump_config(config, Path(scratch) / RESOLVED_FILENAME)
        with read_once(dumped):
            for rid in own:
                configs[rid] = resolve_config(dumped, recording_id=rid, project=config)
    return configs


def recording_settings(config: MacawConfig, recording_id: str) -> MacawConfig:
    """Another recording's settings, from those of any: the project's, with that recording's own file laid over them."""
    project = config._project or config
    return recording_configs(project, [recording_id])[recording_id]


def check_recording_steps(config: MacawConfig, dag, recording_ids: list[str], extractors: list[str] | None) -> None:
    """Steps are planned once for the project, so a recording's own file may not need a step or an input step the plan lacks."""
    planned = {name: dag.dependencies(name) for name in dag.nodes}
    folder = Path(config.project.recording_config_dir)
    configs = recording_configs(config, recording_ids)
    for recording_id, own in configs.items():
        if own is config:
            continue
        theirs = build_dag(own, extractors or None)
        missing = sorted(name for name in theirs.nodes if name not in planned or not theirs.dependencies(name) <= planned[name])
        if missing:
            raise ConfigError(
                f"{folder / f'{recording_id}.yaml'} needs {', '.join(missing)} to run differently from the project's plan, "
                "which is made once for every recording; put that setting in project.yaml"
            )
    check_recording_notes(dag, configs)


VOICE_STEPS = ("text.asr", "prosody.frame", "prosody.voice_report")


def pending_steps(dag, recording_ids: list[str], finished: set[str]) -> list[str]:
    """Steps with a task not finished for some recording, those waiting behind a person included."""
    gates = set(_gates(dag))
    return [name for name in dag.topological_order() if name not in gates and any(task_id_for(r, name) not in finished for r in recording_ids)]


def check_ready(configs: dict[str, MacawConfig], steps) -> None:
    """Before anything runs: every step with tasks to do can run here under each recording's settings, and no voice goes unread."""
    from macaw.extractors.audio.content.diarization import unread_voices

    problems = []
    for name in steps:
        cls = get_extractor(name)
        seen = set()
        for own in configs.values():
            setting = hash_extractor_config(own, name)
            if setting in seen:
                continue
            seen.add(setting)
            try:
                cls(own).check_available()
            except Exception as error:
                problems.append(f"{name}: {' '.join(str(error).split())}")
                break
    if any(name in VOICE_STEPS for name in steps):
        problems += sorted({unread_voices(own) for own in configs.values()} - {None})
    if problems:
        raise ConfigError("nothing was started, as these steps cannot run as things are set up here:\n  " + "\n  ".join(problems))


def check_recording_notes(dag, configs: dict[str, MacawConfig]) -> None:
    """Before anything runs: a note by entity names every value the recordings take, so no prompt lacks one by mistake."""
    from macaw.coding.llm.notes import absent_message, taken_notes

    steps = [cls for cls in (get_extractor(name) for name in sorted(dag.nodes)) if hasattr(cls, "notes_settings")]
    absent: dict[str, dict[tuple, list[str]]] = {}
    for recording_id, own in configs.items():
        for cls in steps:
            where, cfg = cls.notes_settings(own)
            if not cfg.notes_by:
                continue
            entities = recording_entities(recording_id, own)
            for pair in taken_notes(cfg, entities)[1]:
                absent.setdefault(where, {}).setdefault(pair, []).append(recording_id)
    if absent:
        raise ConfigError("; ".join(absent_message(where, pairs) for where, pairs in absent.items()))


def task_states(config: MacawConfig, dag, recording_ids: list[str], survey: Survey | None = None) -> dict[str, str]:
    """Each task as a resumed run would find it: current, held behind a gate waiting for a person,
    stale (outputs made from something that has changed since) or new."""
    survey = survey or Survey(config, recording_ids)
    on_disk = survey.on_disk()
    current = completed_on_disk(config, dag, recording_ids, survey)
    waiting, _, _ = check_gates(config, dag, recording_ids, current, survey, keep_notes=False)
    held = {
        task_id_for(wait.recording_id, name)
        for wait in waiting if not wait.deferred
        for name in dag.descendants(wait.gate)
    }
    gates = set(_gates(dag))
    states = {}
    for name in dag.topological_order():
        for recording_id in recording_ids if name not in gates else ():
            task_id = task_id_for(recording_id, name)
            states[task_id] = (
                "current" if task_id in current else "held" if task_id in held
                else "stale" if task_id in on_disk else "new"
            )
    return states


def task_key(config: MacawConfig, extractor_name: str, recording, config_hash: str | None = None) -> str:
    cls = get_extractor(extractor_name)
    return _make_key(config, cls, cls(config), recording, config_hash or hash_extractor_config(config, extractor_name)).as_dirname()


def _make_key(config, cls, extractor, recording, config_hash):
    extra = extractor.extra_key(recording)
    used, files = _backends_used(extractor, recording)
    script = code_file_of(cls)
    spans = cut_spans(config, recording.recording_id)[0] if config is not None else []
    return cache_store.make_key(
        extractor=cls.name,
        extractor_version=cls.version,
        inputs=[*extractor.inputs_for(recording), *([script] if script else []), *files],
        # the rows carry the recording's id, so two recordings with the same files must not share an entry;
        # who takes part decides what many steps look for (how many voices, whose rows) without being a section of theirs;
        # a new column in the long table makes every step write its rows again;
        # moving a stretch cut out runs the whole recording again, and a recording without one keeps its key
        config_hash=hash_value(
            [config_hash, recording.recording_id, [subject.subject_id for subject in recording.subjects], extra, used, list(LONG_TABLE_SCHEMA)]
            + ([[[round(a, 3), round(b, 3)] for a, b in spans]] if spans else [])
        ),
    )


def _backends_used(extractor, recording) -> tuple[list, list[Path]]:
    """The backends and package versions a step's output comes from, with the files those backends read and are written in."""
    try:
        backends = extractor.backends()
        used = [[backend.name, backend.key_version()] for backend in backends]
        files = [path for backend in backends for path in backend.inputs_for(recording)]
    except BackendNotAvailableError:
        # keyed as missing, so installing the backend reruns the step
        return ["unavailable"], []
    code = [path for path in dict.fromkeys(code_file_of(type(backend)) for backend in backends) if path]
    return used + [[name, distribution_version(name)] for name in extractor.packages], files + code


def _cache_root(config: MacawConfig, layout) -> Path:
    return Path(config.execution.cache_dir) if config.execution.cache_dir else layout.cache_dir


def _output_rules(config: MacawConfig):
    return load_rules(config.execution.output_rules) if config.execution.output_rules else []


def run(
    config: MacawConfig,
    *,
    recordings: list[str] | None = None,
    extractors: list[str] | None = None,
    resume: bool = True,
    dry_run: bool = False,
) -> RunSummary:
    if dry_run:
        return _run(config, recordings, extractors, resume, dry_run)
    with run_lock(layout_for(config).output_dir):
        return _run(config, recordings, extractors, resume, dry_run)


def run_recording(
    config: MacawConfig, config_path: Path, recording_id: str, extractors: list[str], execution_id: str
) -> RunSummary:
    """One recording as a cluster array element: locked on its own folder, so the others run beside it.
    Whoever wrote the job archived config_path and merges the manifest afterwards."""
    with run_lock(layout_for(config).recording_dir(recording_id)):
        return _run(
            config, [recording_id], extractors, True, False, execution_id=execution_id, config_path=config_path,
            shared_files=False,
        )


def _run(
    config, recordings, extractors, resume, dry_run, *, execution_id=None, config_path=None, shared_files=True
) -> RunSummary:
    layout = layout_for(config)
    execution_id = execution_id or new_execution_id()
    config_path = config_path or layout_for(config, create=False).resolved_config_path

    recording_ids = recordings if recordings is not None else resolve_recordings(config, None)
    dag = build_dag(config, extractors or None)
    check_recording_steps(config, dag, recording_ids, extractors)
    if shared_files and SUMMARY_STEP in dag.nodes:
        check_segment_recordings(config, resolve_recordings(config, None))
    order = dag.topological_order()
    gates = set(_gates(dag))

    in_scope = {task_id_for(r, name) for r in recording_ids for name in order if name not in gates}
    already = completed_on_disk(config, dag, recording_ids) & in_scope if resume else set()
    finished = set(already)
    if not dry_run:
        check_ready(recording_configs(config, recording_ids), pending_steps(dag, recording_ids, already))
    attempted: set[str] = set()
    fetched: set[str] = set()
    cards = visible_cards() if not dry_run else []
    n_tasks = 0
    database = None
    # a gate that reads what this run produces is checked between waves, once that is there
    while True:
        waiting, blocked, notes = check_gates(config, dag, recording_ids, finished)
        specs = _wave(config, config_path, layout, dag, order, gates, recording_ids, execution_id,
                      finished | attempted | blocked, finished, attempted)
        if dry_run:
            return RunSummary(
                execution_id=execution_id,
                n_tasks=len(specs),
                n_done=0,
                n_cached=len(already),
                n_failed=0,
                warnings=[],
                output_dir=layout.output_dir,
                waiting=waiting,
            )
        if database is None:
            from macaw.config.loader import archive_resolved

            if shared_files:
                archive_resolved(config, layout.output_dir)
            database = JobDB(layout.job_db_path)
            database.initialise()
            fetched = _fetch_models(config, config_path, layout, order, gates, recording_ids, already, execution_id)
        record_gate_notes(layout, notes, waiting)
        if not specs:
            break

        for spec in specs:
            if spec.extractor in fetched:
                spec.env = dict(models.OFFLINE_ENV)
            database.upsert(
                JobRecord(
                    task_id=spec.task_id,
                    recording_id=spec.recording_id,
                    extractor=spec.extractor,
                    execution_id=execution_id,
                    status="pending",
                    log_path=str(spec.log_path),
                )
            )
        backend = LocalBackend(n_workers=config.execution.n_workers, job_db=database, gpu_workers=config.execution.gpu_workers, cards=cards)
        backend.wait(backend.submit(specs))
        n_tasks += len(specs)
        attempted |= {spec.task_id for spec in specs}
        records = database.query(execution_id=execution_id)
        finished |= {record.task_id for record in records if record.status in ("done", "cached")}
        # weights deleted since they were found would fail every run after; the next run looks again
        models.forget(layout.work_dir, {record.extractor for record in records if record.status == "failed"} & fetched)

    # the elements of a cluster run share one execution id, so only what this run tried counts
    counts: dict[str, int] = {}
    for record in database.query(execution_id=execution_id):
        if record.task_id in attempted:
            counts[record.status] = counts.get(record.status, 0) + 1
    if shared_files:
        _merge_manifest_fragments(layout, recording_ids)
    return RunSummary(
        execution_id=execution_id,
        n_tasks=n_tasks,
        n_done=counts.get("done", 0),
        n_cached=counts.get("cached", 0) + len(already),
        n_failed=counts.get("failed", 0) + counts.get("cancelled", 0),
        warnings=_collect_warnings(layout, recording_ids),
        output_dir=layout.output_dir,
        waiting=[wait for wait in waiting if not wait.deferred],
    )


def finish(
    config: MacawConfig, recording_ids: list[str], extractors: list[str], execution_id: str, planned: list[str] | None = None,
    wanted: list[str] | None = None,
) -> RunSummary:
    """What a cluster run's arrays left once all are done, with the manifest merge they leave to this.
    planned and wanted: every recording and the steps (none: pipeline.run) the run was generated for, whose gates
    count too where none of the steps submitted lies upstream of them."""
    layout = layout_for(config)
    _merge_manifest_fragments(layout, recording_ids)
    dag = build_dag(config, extractors or None)
    everyone = sorted({*recording_ids, *(planned or ())})
    survey = Survey(config, everyone)
    whole = build_dag(config, wanted or None)
    waiting, _, _ = check_gates(config, whole, everyone, completed_on_disk(config, whole, everyone, survey), survey, keep_notes=False)
    database = JobDB(layout.job_db_path)
    counts = database.summary(execution_id)
    failed = {record.task_id for record in database.query(execution_id=execution_id) if record.status in ("failed", "cancelled")}
    states = task_states(config, dag, everyone, survey)
    return RunSummary(
        execution_id=execution_id,
        n_tasks=sum(counts.values()),
        n_done=counts.get("done", 0),
        n_cached=counts.get("cached", 0),
        n_failed=counts.get("failed", 0) + counts.get("cancelled", 0),
        warnings=_collect_warnings(layout, recording_ids),
        output_dir=layout.output_dir,
        waiting=[wait for wait in waiting if not wait.deferred],
        unfinished=sorted(task for task, state in states.items() if state in ("stale", "new") and task not in failed),
    )


def _fetch_models(config, config_path, layout, order, gates, recording_ids, already, execution_id) -> set[str]:
    """Steps with work left whose weights are now on disk, so they run offline. Weights already on disk are
    used as they are, never swapped for a newer upload; only what is missing is downloaded. A failed fetch
    stops the run before anything runs; with HF_HUB_OFFLINE already set, as in a cluster job, nothing is fetched.
    Each step is checked in a process of its own, so one step's models at most are in memory at a time."""
    if models.offline():
        return set()
    left = [name for name in order if name not in gates and any(task_id_for(r, name) not in already for r in recording_ids)]
    names = models.fetching_steps(left, config)
    if not names:
        return set()
    log_path = layout.logs_dir / execution_id / "fetch-models.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fetched, missing, failed = set(), {}, {}
    for name in names:
        found, lacking = _fetch_pass(config_path, recording_ids, [name], log_path, offline=True)
        fetched, missing = fetched | found, {**missing, **lacking}
    for name in sorted(missing):
        found, lacking = _fetch_pass(config_path, recording_ids, [name], log_path, offline=False)
        fetched, failed = fetched | found, {**failed, **lacking}
    if failed:
        raise MacawError(f"Model weights could not be fetched, so nothing ran: {'; '.join(failed.values())}. See {log_path}")
    return fetched


def _fetch_pass(config_path, recording_ids, names, log_path, *, offline: bool) -> tuple[set[str], dict[str, str]]:
    """(steps fetched, each failed step's message) from one fetch-models process."""
    command = [
        sys.executable, "-m", "macaw", "fetch-models", "--config", str(config_path),
        "--recordings", ",".join(recording_ids), *[part for name in names for part in ("-e", name)],
    ]
    env = {**os.environ, **models.OFFLINE_ENV} if offline else None
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    output = result.stdout.decode("utf-8", errors="replace")
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"$ {'HF_HUB_OFFLINE=1 ' if offline else ''}{' '.join(command)}\n\n{output}\n")
    lines = output.splitlines()
    code = result.returncode
    failed = {line.split(":", 1)[0].removeprefix("failed "): line.removeprefix("failed ") for line in lines if line.startswith("failed ")}
    if code != 0 and not failed:
        failed = {name: f"{name}: exit code {code}" for name in names}
    return {line.removeprefix("fetched ") for line in lines if line.startswith("fetched ")}, failed


def uses_gpu(cls, config: MacawConfig) -> bool:
    """A step whose cluster tier is a graphics card one, which is how a step says it uses a card."""
    return str(cls.resources(config)).startswith("gpu")


def _wave(config, config_path, layout, dag, order, gates, recording_ids, execution_id, skip, finished, attempted):
    """Tasks that can run now; one whose upstream already failed in this run is left out."""
    specs: list[JobSpec] = []
    for name in order:
        if name in gates:
            continue
        for recording_id in recording_ids:
            task_id = task_id_for(recording_id, name)
            if task_id in skip:
                continue
            needed = [
                task_id_for(recording_id, dependency)
                for dependency in sorted(_job_dependencies(dag, name, gates))
            ]
            if any(task in attempted and task not in finished for task in needed):
                continue
            specs.append(
                JobSpec(
                    task_id=task_id,
                    recording_id=recording_id,
                    extractor=name,
                    command=_task_command(config_path, recording_id, name, execution_id),
                    resources=None,
                    log_path=layout.logs_dir / execution_id / f"{_slug(task_id)}.log",
                    depends_on=[task for task in needed if task not in finished],
                    gpu=uses_gpu(get_extractor(name), config),
                )
            )
    return specs


def _slug(task_id: str) -> str:
    return task_id.replace(":", "__").replace("/", "_")


def _task_command(config_path: Path, recording_id: str, extractor: str, execution_id: str) -> list[str]:
    # python -m rather than the console script: a cluster job script activates an
    # environment but the bin directory is not always on PATH by then
    return [
        sys.executable, "-m", "macaw",
        "run-task",
        "--config", str(config_path),
        "--recording", recording_id,
        "--extractor", extractor,
        "--execution-id", execution_id,
    ]


def run_task(
    config: MacawConfig, recording_id: str, extractor_name: str, execution_id: str
) -> None:
    """The single-task entry point cluster array elements call back into."""
    layout = layout_for(config)
    database = JobDB(layout.job_db_path)
    database.initialise()
    task_id = task_id_for(recording_id, extractor_name)

    cls = get_extractor(extractor_name)
    config_hash = hash_extractor_config(config, extractor_name)
    database.upsert(
        JobRecord(
            task_id=task_id,
            recording_id=recording_id,
            extractor=extractor_name,
            execution_id=execution_id,
            status="running",
            started_at=now(),
            config_hash=config_hash,
        )
    )

    stamp = layout.completion_path(recording_id, extractor_name)
    stamp.unlink(missing_ok=True)
    try:
        extractor = cls(config)
        recording = build_recording(recording_id, config)

        key = _make_key(config, cls, extractor, recording, config_hash)
        cache_root = _cache_root(config, layout)
        caching = config.execution.cache and cls.cached
        entry = cache_store.lookup(cache_root, key) if caching else None
        if entry is not None:
            _clear_own(layout, recording_id, extractor_name)
            cache_store.restore(entry, layout.recording_dir(recording_id))
            _finished(layout, stamp, key, recording_id, extractor_name)
            database.set_status(task_id, "cached", finished_at=now())
            return

        # after the lookup: a hit restores files without the step's heavy libraries
        extractor.check_available()
        with tempfile.TemporaryDirectory(
            prefix=f"macaw_{_slug(task_id)}_", dir=config.project.scratch_dir or None
        ) as workspace:
            result = _without_cut_frames(extractor.run(recording, Path(workspace)), config, recording_id)
            payload = Path(workspace) / "_payload"
            _write_result(layout, recording_id, extractor_name, result, execution_id, config_hash)
            if caching:
                _stage_payload(layout, recording_id, extractor_name, payload)
                cache_store.store(cache_root, key, payload)

        _finished(layout, stamp, key, recording_id, extractor_name)
        database.set_status(task_id, "done", finished_at=now())
    except Exception as error:
        database.set_status(
            task_id, "failed", finished_at=now(), message=f"{type(error).__name__}: {error}"
        )
        traceback.print_exc()
        raise


def _finished(layout, stamp: Path, key, recording_id: str, extractor: str) -> None:
    _write_stamp(stamp, key)
    shutil.rmtree(layout.unfinished_path(recording_id, extractor), ignore_errors=True)


def _write_stamp(path: Path, key) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key.as_dirname(), encoding="utf-8")


def _stamp(frame, execution_id: str, config_hash: str):
    """Provenance is stamped here so no extractor has to be told which execution it is in.
    Every table that carries the two columns gets it, not just the long table."""
    stamped = frame.copy()
    stamped["execution_id"] = stamped["execution_id"].fillna(execution_id)
    stamped["config_hash"] = stamped["config_hash"].fillna(config_hash)
    return stamped


def _own_files(layout, recording_id: str, extractor: str) -> list[tuple[str, Path]]:
    """Each file one step writes outside its artifacts, with the payload folder a cache entry keeps it in."""
    return [
        ("features", layout.long_table_path(recording_id) / f"{extractor}.parquet"),
        ("keypoints", layout.keypoints_path(recording_id) / f"{extractor}.parquet"),
        ("body_model", layout.body_model_path(recording_id) / f"{extractor}.parquet"),
        ("annotations", layout.step_annotations_path(recording_id, extractor)),
        ("segments", layout.segment_rows_path(recording_id) / f"{extractor}.parquet"),
        ("manifest", layout.manifest_fragment_path(recording_id, extractor)),
        ("warnings", layout.warnings_path(recording_id, extractor)),
    ]


def _clear_own(layout, recording_id: str, extractor: str) -> None:
    """So nothing an earlier run left passes for what this run or replay did not write."""
    for _, path in _own_files(layout, recording_id, extractor):
        path.unlink(missing_ok=True)
    shutil.rmtree(layout.artifacts_dir(recording_id, extractor), ignore_errors=True)


def _without_cut_frames(result, config, recording_id: str):
    """A frame in a stretch cut out was not analysed, so no step's series holds it, a custom step's included. The marks
    as they are now decide it, as they decide the key, even for a step that ran before prep.media wrote them down."""
    cuts = cut_spans(config, recording_id)[0]
    rows = result.rows
    if not cuts or rows is None or rows.empty:
        return result
    dropped = (rows["scale"].astype(str) == Scale.FRAME.value).to_numpy() & in_cuts(rows["t_start"].to_numpy(dtype=float), cuts)
    return replace(result, rows=rows[~dropped].reset_index(drop=True)) if dropped.any() else result


def _write_result(layout, recording_id, extractor, result, execution_id, config_hash) -> None:
    _clear_own(layout, recording_id, extractor)
    if result.rows is not None and not result.rows.empty:
        longtable_store.write_long_table(
            _stamp(result.rows, execution_id, config_hash), layout.long_table_path(recording_id)
        )
    else:
        # also replaces the rows of an earlier run that measured something
        longtable_store.write_no_rows(layout.long_table_path(recording_id), extractor)
    if result.keypoints is not None and not result.keypoints.empty:
        keypoints_store.write_keypoints(result.keypoints, layout.keypoints_path(recording_id))
    elif result.keypoints is not None:
        keypoints_store.write_no_keypoints(layout.keypoints_path(recording_id), extractor)
    if result.body_model is not None and not result.body_model.empty:
        body_model_store.write_body_model(result.body_model, layout.body_model_path(recording_id))
    if result.annotations is not None and not result.annotations.empty:
        annotations_store.write_annotations(
            _stamp(result.annotations, execution_id, config_hash), layout.step_annotations_path(recording_id, extractor)
        )
    if result.segment_rows is not None and not result.segment_rows.empty:
        target = layout.segment_rows_path(recording_id) / f"{extractor}.parquet"
        longtable_store.write_segment_rows(_stamp(result.segment_rows, execution_id, config_hash), target)

    manifest = FeatureManifest()
    manifest.extend(list(result.specs))
    write_manifest(manifest, layout.manifest_fragment_path(recording_id, extractor))

    _write_warnings(layout, recording_id, extractor, result.warnings)

    for name, source in result.artifacts.items():
        destination = layout.artifacts_dir(recording_id, extractor) / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        # shutil.move, not os.replace: the workspace sits in scratch_dir, which on a cluster
        # is a different filesystem from output_dir and a rename across those fails
        shutil.move(str(source), str(destination))


def record_gate_notes(layout, notes: dict[tuple[str, str], list[QCWarning]], waiting: list[GateWait]) -> None:
    """What each cleared gate says; a gate that waits has decided nothing, so what it said when it last cleared goes."""
    for (recording_id, gate), gate_notes in notes.items():
        _write_warnings(layout, recording_id, gate, gate_notes)
    for wait in waiting:
        layout.warnings_path(wait.recording_id, wait.gate).unlink(missing_ok=True)


def _write_warnings(layout, recording_id: str, extractor: str, warnings: list[QCWarning]) -> None:
    path = layout.warnings_path(recording_id, extractor)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(warning) for warning in warnings], indent=2, ensure_ascii=False), encoding="utf-8")


def _stage_payload(layout, recording_id: str, extractor: str, payload: Path) -> None:
    """Copy exactly what this extractor produced into a cache payload, so a later hit can be
    replayed and look identical to a real run."""
    payload.mkdir(parents=True, exist_ok=True)
    for group, source in _own_files(layout, recording_id, extractor):
        if source.is_file():
            target = payload / group / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    artifacts = layout.artifacts_dir(recording_id, extractor)
    if artifacts.is_dir():
        # keep the per-extractor level, otherwise a restored hit lands one directory too high
        shutil.copytree(artifacts, payload / "artifacts" / extractor, dirs_exist_ok=True)


def _merge_manifest_fragments(layout, recording_ids: list[str]) -> None:
    manifests = []
    for recording_id in recording_ids:
        directory = layout.recording_dir(recording_id) / "manifest"
        if not directory.is_dir():
            continue
        from macaw.project.manifest import read_manifest

        manifests.extend(read_manifest(path) for path in sorted(directory.glob("*.json")))
    if manifests:
        write_manifest(merge_manifests(manifests), layout.manifest_path)


def _collect_warnings(layout, recording_ids: list[str]) -> list[QCWarning]:
    warnings: list[QCWarning] = []
    for recording_id in recording_ids:
        directory = layout.recording_dir(recording_id) / "warnings"
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                entries = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise MacawError(f"{path} is not readable: {error}") from error
            warnings.extend(QCWarning(**entry) for entry in entries)
    return warnings
