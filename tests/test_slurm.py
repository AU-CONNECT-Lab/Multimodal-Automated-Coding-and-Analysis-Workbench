from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from macaw.cli.main import app
from macaw.config.hpc import HPCConfig, ResourceProfile, load_hpc_config
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.execution import runner as runner_module
from macaw.execution import slurm
from macaw.execution.dag import build_dag
from setup_helpers import mics, put, write_setup

from conftest import SAMPLE_RATE

HPC = {
    "defaults": {"partition": "batch"},
    "resource_profiles": {
        "data_manage": {"memory": "2gb", "time": "00:20:00", "cpus_per_task": 2},
        "light_short": {"memory": "16gb", "time": "04:00:00", "cpus_per_task": 4},
        "standard": {"memory": "32gb", "time": "20:00:00", "cpus_per_task": 8, "array_limit": 10},
        "gpu_standard": {"partition": "gpu_p", "memory": "32gb", "time": "12:00:00", "gres": "gpu:L4:1", "array_limit": 4},
    },
    "module_load": ["ml FFmpeg"],
    "env_activate": ["source ~/env/bin/activate"],
    "hf_home": "/shared/hf",
}


@pytest.fixture
def project(tmp_path):
    """Two recordings of a parent and a child, each with their own microphone."""
    for recording in ("003", "004"):
        for who in ("parent", "child"):
            put(tmp_path / "raw", recording, f"{who}_mic", "a.wav")
    config = tmp_path / "project.yaml"
    scaffold_project_config(config, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(config, microphones=mics())
    hpc = tmp_path / "hpc.yaml"
    hpc.write_text(yaml.safe_dump(HPC), encoding="utf-8")

    def resolved(*overrides):
        return resolve_config(config, cli_overrides=list(overrides))

    return SimpleNamespace(config=config, hpc=lambda: load_hpc_config(None, config), resolved=resolved, root=tmp_path)


class TestSlurmValues:
    @pytest.mark.parametrize(
        ("text", "seconds"),
        [("90", 5400), ("05:30", 330), ("12:00:00", 43200), ("2-00", 172800), ("1-02:30", 95400), ("1-00:00:10", 86410), (None, 0)],
    )
    def test_every_time_format_slurm_takes(self, text, seconds):
        assert slurm._seconds(text) == seconds

    @pytest.mark.parametrize(("text", "megabytes"), [("2gb", 2048), ("32G", 32768), ("500mb", 500), ("4000", 4000), ("1t", 1048576)])
    def test_memory_in_slurm_units(self, text, megabytes):
        assert slurm._megabytes(text) == megabytes

    def test_the_closing_job_has_room_by_default_for_the_tables_an_analysis_keeps(self):
        from macaw.analysis.data import MEMORY_BUDGET
        from macaw.config.hpc import HPC_PATH, resolve_profile

        profile = resolve_profile(load_hpc_config(HPC_PATH), slurm.FINISH_PROFILE)
        assert slurm._megabytes(profile.memory) * 2**20 >= 2 * MEMORY_BUDGET

    def test_flags_come_from_the_profile_and_its_extras(self):
        profile = ResourceProfile(partition="gpu_p", cpus_per_task=8, memory="32gb", time="12:00:00", gres="gpu:L4:1", additional_args=["--qos=short"])
        assert slurm.sbatch_flags(profile) == [
            "--partition=gpu_p", "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--mem=32gb", "--time=12:00:00", "--gres=gpu:L4:1", "--qos=short",
        ]


def test_steps_on_the_same_kind_of_node_share_a_job(project):
    config = project.resolved("text.diarization=shared")
    dag = build_dag(config, ["turns.entropy", "prosody.frame"])
    steps = [name for name in dag.topological_order() if name not in dag.interactive_gates()]
    found = slurm.segments(config, project.hpc(), dag, steps)
    assert [(segment.gpu, segment.profile, segment.extractors) for segment in found] == [
        (False, "data_manage", ["prep.media"]),
        (True, "gpu_standard", ["text.diarize", "text.shared_asr", "text.asr"]),
        (False, "standard", ["prosody.frame", "turns.structure", "turns.transitions", "turns.entropy"]),
    ]


def test_diarizing_asks_for_a_gpu_only_on_a_shared_microphone(project):
    from macaw.extractors.audio.content.diarization import DiarizationExtractor

    assert DiarizationExtractor.resources(project.resolved()) == "standard"
    assert DiarizationExtractor.resources(project.resolved("text.diarization=shared")) == "gpu_standard"


def states_where(new: set[str], held: set[str] = frozenset()):
    def task_states(config, dag, recording_ids):
        return {
            f"{recording_id}:{name}": "new" if f"{recording_id}:{name}" in new else "held" if f"{recording_id}:{name}" in held else "current"
            for recording_id in recording_ids for name in dag.nodes
        }
    return task_states


class TestPlan:
    def test_only_recordings_and_steps_with_work_left_are_submitted(self, project, monkeypatch):
        monkeypatch.setattr(runner_module, "task_states", states_where({"004:text.asr", "004:turns.structure"}))
        jobs = slurm.plan(project.resolved(), project.hpc(), ["003", "004"], ["turns.structure"])
        assert jobs.recording_ids == ["004"]
        assert [segment.extractors for segment in jobs.segments] == [["text.asr"], ["turns.structure"]]

    def test_nothing_left_writes_nothing(self, project, monkeypatch):
        monkeypatch.setattr(runner_module, "task_states", states_where(set()))
        jobs = slurm.generate(project.resolved(), project.hpc(), ["003", "004"], ["turns.structure"])
        assert jobs.segments == [] and jobs.directory is None

    def test_a_recording_waiting_for_a_person_is_named(self, project, monkeypatch):
        monkeypatch.setattr(runner_module, "task_states", states_where({"004:prep.media"}, held={"003:turns.structure"}))
        jobs = slurm.plan(project.resolved(), project.hpc(), ["003", "004"], ["turns.structure"])
        assert jobs.recording_ids == ["004"] and any("1 recording(s) wait for a person" in note for note in jobs.notes)

    def test_a_cloud_language_model_stays_off_the_cluster(self, project, monkeypatch):
        monkeypatch.setattr(runner_module, "task_states", states_where({"003:coding.judge", "003:turns.structure"}))
        config = project.resolved("coding.layers=[A, B]", "coding.llm.provider=openai")
        jobs = slurm.plan(config, project.hpc(), ["003"], ["coding.judge"])
        assert all("coding.judge" not in segment.extractors for segment in jobs.segments)
        assert any("coding.judge left out" in note for note in jobs.notes)


class TestScripts:
    @pytest.fixture
    def written(self, project, monkeypatch):
        monkeypatch.setattr(runner_module, "task_states", states_where({"003:prep.media", "004:prep.media", "004:coding.judge"}))
        hpc = project.hpc().model_copy(update={"llm_server": ["ollama serve > ollama.log 2>&1 &"]})
        config = project.resolved("text.diarization=shared", "coding.layers=[A, B]", "coding.llm.model=qwen")
        jobs = slurm.generate(config, hpc, ["003", "004"], ["prep.media", "coding.judge"])
        return SimpleNamespace(jobs=jobs, text={path.name: path.read_bytes().decode() for path in jobs.directory.glob("*.sh")})

    def test_each_step_waits_for_the_same_recording_in_the_step_before(self, written):
        submit = written.text["submit.sh"]
        assert "job1=$(sbatch --parsable --job-name=macaw-1 --array=0-1 " in submit
        assert "--dependency=aftercorr:$job1 --kill-on-invalid-dep=yes" in submit
        assert "--array=0-1%4" in submit and "--gres=gpu:L4:1" in submit and "--partition=gpu_p" in submit
        last = len(written.jobs.segments)
        assert f"--dependency=afterany:{':'.join(f'$job{n}' for n in range(1, last + 1))}" in submit

    def test_a_job_sets_up_its_environment_then_runs_its_steps(self, written):
        first = written.text["segment_1.sh"].splitlines()
        assert first[:2] == ["#!/bin/bash", f"# {written.jobs.directory.name}, step 1 of {len(written.jobs.segments)}: prep.media"]
        assert first[3:7] == ["ml FFmpeg", "source ~/env/bin/activate", "export HF_HOME=/shared/hf", "export HF_HUB_OFFLINE=1"]
        assert first[-1].startswith("python -m macaw hpc task --config ") and first[-1].endswith("-e prep.media")

    def test_the_model_server_starts_only_where_the_judge_runs(self, written):
        judged = [name for name, text in written.text.items() if "-e coding.judge" in text and name.startswith("segment")]
        assert len(judged) == 1
        assert "ollama serve > ollama.log 2>&1 &" in written.text[judged[0]] and "http://127.0.0.1:11434/v1/models" in written.text[judged[0]]
        assert all("ollama" not in text for name, text in written.text.items() if name not in judged)

    def test_scripts_are_plain_bash(self, written):
        assert all("\r" not in text for text in written.text.values())
        if shutil.which("bash") is None:
            pytest.skip("no bash here")
        for path in written.jobs.directory.glob("*.sh"):
            assert subprocess.run(["bash", "-n", path.as_posix()], capture_output=True).returncode == 0, path.name


def test_an_element_without_its_index_refuses(project):
    result = CliRunner().invoke(app, ["hpc", "task", "-c", str(project.config), "--map", "m.tsv", "--execution-id", "x", "-e", "prep.media"])
    assert result.exit_code != 0 and "SLURM_ARRAY_TASK_ID" in str(result.exception)


@pytest.fixture
def arrays(project, write_wav, monkeypatch):
    """Two recordings submitted as two chained arrays, prep.media then segments.summary, with one analysis."""
    from macaw.exceptions import ExternalToolError
    from macaw.media.probe import require_ffmpeg

    try:
        require_ffmpeg()
    except ExternalToolError:
        pytest.skip("needs ffmpeg")
    t = np.arange(4 * SAMPLE_RATE) / SAMPLE_RATE
    for recording in ("003", "004"):
        for who, pitch in (("parent", 180.0), ("child", 300.0)):
            write_wav(project.root / "raw" / recording / f"{who}_mic" / "a.wav", 0.3 * np.sin(2 * np.pi * pitch * t))
    # no person in the loop here; what waits for one is TestPlan's business
    data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
    data.update(align={"method": "none"}, analysis=[{"name": "people", "method": "count.people"}])
    project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
    scripts = project.resolved().project.scripts_dir
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "count.py").write_text("def people(data):\n    return {'people': len(data.people)}\n", encoding="utf-8")
    # prep.media on a GPU tier, so the run is two chained arrays
    hpc = yaml.safe_load(yaml.safe_dump(HPC))
    hpc["resource_profiles"]["data_manage"]["gres"] = "gpu:1"
    (project.root / "hpc.yaml").write_text(yaml.safe_dump(hpc), encoding="utf-8")

    invoke = lambda *args: CliRunner().invoke(app, list(args), catch_exceptions=False)  # noqa: E731
    # a CPU step after prep.media that needs no model
    generate = lambda: invoke("hpc", "generate", "-c", str(project.config), "-e", "prep.media", "-e", "segments.summary")  # noqa: E731
    result = generate()
    assert result.exit_code == 0, result.output
    directory = Path(result.output.split("bash ")[-1].splitlines()[0].strip()).parent

    def last_line(name: str) -> list[str]:
        return shlex.split((directory / name).read_text(encoding="utf-8").splitlines()[-1])[3:]

    def element(number: int, index: str):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", index)
        outcome = invoke(*last_line(f"segment_{number}.sh"))
        assert outcome.exit_code == 0 and "done 1  " in outcome.output and "failed 0" in outcome.output, outcome.output

    return SimpleNamespace(
        generated=result.output, generate=generate, element=element, closing=lambda: invoke(*last_line("finish.sh")),
        invoke=invoke, scripts=scripts, output_dir=project.resolved().project.output_dir, directory=directory, config=project.config,
    )


def test_the_arrays_run_each_recording_through_and_a_second_generate_finds_nothing(arrays, monkeypatch):
    assert "1  gpu  data_manage  prep.media" in arrays.generated and "2  cpu  " in arrays.generated
    assert "the closing job also brings the analyses up to date, once every step finished and none waits" in arrays.generated
    assert (arrays.directory / slurm.PLANNED_NAME).read_text(encoding="utf-8") == "003\n004\n"
    assert "--wanted prep.media --wanted segments.summary" in (arrays.directory / "finish.sh").read_text(encoding="utf-8")
    for number in (1, 2):
        for index in ("0", "1"):
            arrays.element(number, index)
    closing = arrays.closing()
    assert "failed 0" in closing.output and "not finished" not in closing.output and (arrays.output_dir / "manifest.json").is_file()
    assert "people: 2 rows; 2 computed" in closing.output and (arrays.output_dir / "analysis" / "people.csv").is_file()
    again = arrays.generate().output
    assert "nothing left to run" in again and "not up to date" not in again
    (arrays.scripts / "count.py").write_text("def people(data):\n    return {'people': len(data.people) + 1}\n", encoding="utf-8")
    assert "analyses not up to date: people (changed)" in arrays.generate().output
    # a recording held at a gate from an earlier run: the analyses wait for it
    with monkeypatch.context() as patch:
        patch.setattr(runner_module, "task_states", states_where(set(), held={"003:segments.summary"}))
        assert "once the recordings waiting for a person are cleared and run" in arrays.generate().output
    (arrays.scripts / "count.py").write_text(
        "def people(data):\n    if data.recording_id == '003':\n        raise ValueError('nobody here')\n    return {'people': 2}\n",
        encoding="utf-8",
    )
    arrays.invoke("analyze", "-c", str(arrays.config))
    failed = arrays.generate().output
    assert "analysis people failed on 003: " in failed and "nobody here" in failed and "not up to date" not in failed
    assert "runs people again on those, which fail again until the cause is fixed" in failed
    (arrays.scripts / "count.py").write_text("def persons(data):\n    return None\n", encoding="utf-8")
    gone = arrays.generate().output
    assert "analysis people cannot run:" in gone and "not up to date" not in gone


def test_an_element_the_scheduler_stopped_counts_as_not_finished_and_the_analyses_wait(arrays):
    for index in ("0", "1"):
        arrays.element(1, index)
    # the second array's element for 004 never ran, as when the first one ran out of time and was killed
    arrays.element(2, "0")
    closing = arrays.closing()
    assert "failed 0" in closing.output and "not finished (1 step(s))" in closing.output, closing.output
    assert "  004  segments.summary" in closing.output
    assert "analyses not run while steps failed, did not finish or wait for a person" in closing.output
    assert not (arrays.output_dir / "analysis" / "people.csv").exists()


@pytest.mark.parametrize(("wanted", "waits", "unfinished"), [(None, ["003"], ["004:text.asr"]), (["prep.media"], [], [])])
def test_the_closing_job_counts_who_waits_and_what_is_left_among_every_recording_and_step_planned(project, monkeypatch, wanted, waits, unfinished):
    seen = {}

    # a gate is only seen where the graph handed over has it
    def check_gates(config, dag, recording_ids, finished=None, survey=None, keep_notes=True):
        seen["recordings"] = list(recording_ids)
        found = [runner_module.GateWait("003", "text.review", "check the transcript")] if "text.review" in dag.nodes else []
        return found, set(), {}

    # a step of the plan never submitted, as a judge whose model the compute nodes cannot reach
    def task_states(config, dag, recording_ids, survey=None):
        return {"004:text.asr": "new"} if "text.asr" in dag.nodes else {}

    monkeypatch.setattr(runner_module, "check_gates", check_gates)
    monkeypatch.setattr(runner_module, "completed_on_disk", lambda *args, **kwargs: set())
    monkeypatch.setattr(runner_module, "task_states", task_states)
    # only 004 had steps to submit, and only prep.media; 003 waits at a gate of the plan from an earlier run
    summary = runner_module.finish(project.resolved(), ["004"], "x", ["003", "004"], wanted)
    assert seen["recordings"] == ["003", "004"] and [wait.recording_id for wait in summary.waiting] == waits
    assert summary.unfinished == unfinished


def test_prefetch_loads_each_model_once_into_the_shared_cache(project, monkeypatch):
    import os

    from macaw.extractors.audio.content.asr import ASRExtractor
    from macaw.extractors.prep import MediaPrepExtractor

    monkeypatch.setenv("HF_HOME", "elsewhere")
    calls = []
    monkeypatch.setattr(MediaPrepExtractor, "check_available", lambda self: None)
    monkeypatch.setattr(ASRExtractor, "check_available", lambda self: None)
    monkeypatch.setattr(ASRExtractor, "prefetch", lambda self: calls.append((os.environ["HF_HOME"], self.config.text.device)))
    result = CliRunner().invoke(app, ["hpc", "prefetch-models", "-c", str(project.config), "-e", "text.asr"])
    assert result.exit_code == 0, result.output
    # two recordings with the same settings fetch once
    assert calls == [(str(Path("/shared/hf")), "cpu")] and result.output.splitlines() == ["fetched text.asr"]


class TestFetchBeforeTheRun:
    def test_a_recording_that_needs_another_model_fetches_it_too(self, project, monkeypatch):
        from macaw.execution.models import fetch_models
        from macaw.extractors.audio.content.asr import ASRExtractor

        calls = []
        monkeypatch.setattr(ASRExtractor, "check_available", lambda self: None)
        monkeypatch.setattr(ASRExtractor, "prefetch", lambda self: calls.append(self.config.text.language))
        (project.root / "recordings").mkdir()
        (project.root / "recordings" / "004.yaml").write_text("text:\n  language: de\n", encoding="utf-8")
        shown = []
        failed = fetch_models(project.config, ["prep.media", "text.asr"], ["003", "004"], strict=False, echo=shown.append)
        assert failed == [] and sorted(calls, key=str) == sorted([None, "de"], key=str)
        assert shown == ["fetched text.asr", "fetched text.asr"]

    def test_a_step_not_installed_is_left_to_fail_on_its_own_unless_strict(self, project, monkeypatch):
        from macaw.exceptions import BackendNotAvailableError
        from macaw.execution.models import fetch_models
        from macaw.extractors.audio.content.asr import ASRExtractor

        def missing(self):
            raise BackendNotAvailableError("pip install whisperx")

        monkeypatch.setattr(ASRExtractor, "check_available", missing)
        shown = []
        assert fetch_models(project.config, ["text.asr"], [], strict=False, echo=shown.append) == []
        assert shown == ["skipped text.asr: pip install whisperx"]
        assert fetch_models(project.config, ["text.asr"], [], strict=True, echo=shown.append) == ["text.asr"]

    def test_a_download_that_fails_is_a_failure(self, project, monkeypatch):
        from macaw.execution.models import fetch_models
        from macaw.extractors.audio.content.asr import ASRExtractor

        def offline(self):
            raise OSError("no connection and not in the cache")

        monkeypatch.setattr(ASRExtractor, "check_available", lambda self: None)
        monkeypatch.setattr(ASRExtractor, "prefetch", offline)
        shown = []
        assert fetch_models(project.config, ["text.asr"], ["003"], strict=False, echo=shown.append) == ["text.asr"]
        assert shown == ["failed text.asr: no connection and not in the cache"]

    def test_weights_found_once_are_not_loaded_again_offline(self, project, monkeypatch):
        from macaw.execution.models import fetch_models, forget
        from macaw.extractors.audio.content.asr import ASRExtractor

        calls = []
        monkeypatch.setattr(ASRExtractor, "check_available", lambda self: None)
        monkeypatch.setattr(ASRExtractor, "prefetch", lambda self: calls.append(1))
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        work_dir = runner_module.layout_for(project.resolved()).work_dir
        for _ in range(2):
            shown = []
            assert fetch_models(project.config, ["text.asr"], ["003"], strict=False, echo=shown.append) == []
            assert shown == ["fetched text.asr"]
        assert len(calls) == 1
        monkeypatch.setenv("HF_HOME", "D:/elsewhere")
        fetch_models(project.config, ["text.asr"], ["003"], strict=False, echo=lambda line: None)
        assert len(calls) == 2
        forget(work_dir, {"text.asr"})
        fetch_models(project.config, ["text.asr"], ["003"], strict=False, echo=lambda line: None)
        assert len(calls) == 3
        monkeypatch.delenv("HF_HUB_OFFLINE")
        fetch_models(project.config, ["text.asr"], ["003"], strict=False, echo=lambda line: None)
        assert len(calls) == 4

    def test_a_failed_load_is_not_remembered(self, project, monkeypatch):
        from macaw.execution.models import fetch_models
        from macaw.extractors.audio.content.asr import ASRExtractor

        def offline(self):
            raise OSError("not in the cache")

        monkeypatch.setattr(ASRExtractor, "check_available", lambda self: None)
        monkeypatch.setattr(ASRExtractor, "prefetch", offline)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        for _ in range(2):
            assert fetch_models(project.config, ["text.asr"], ["003"], strict=False, echo=lambda line: None) == ["text.asr"]

    def fetch(self, project, monkeypatch, *answers, already=frozenset()):
        """answers: (output, exit code) of each fetch-models process in turn, the offline pass first."""
        from macaw.execution.dag import build_dag

        commands = []
        replies = iter(answers)

        def run(command, stdout, stderr, env):
            offline = env is not None and env.get("HF_HUB_OFFLINE") == "1"
            commands.append((offline, command))
            output, code = next(replies)
            return SimpleNamespace(returncode=code, stdout=output.encode())

        monkeypatch.setattr(runner_module.subprocess, "run", run)
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        config = project.resolved()
        order = build_dag(config, ["text.asr"]).topological_order()
        layout = runner_module.layout_for(config)
        fetched = runner_module._fetch_models(config, project.config, layout, order, set(), ["003", "004"], set(already), "x1")
        return fetched, commands

    def test_weights_on_disk_are_used_as_they_are_without_going_online(self, project, monkeypatch):
        fetched, commands = self.fetch(project, monkeypatch, ("fetched text.asr\n", 0))
        assert fetched == {"text.asr"} and len(commands) == 1
        offline, command = commands[0]
        assert offline and command[1:4] == ["-m", "macaw", "fetch-models"] and command[-2:] == ["-e", "text.asr"]
        assert "003,004" in command

    def test_only_what_is_missing_goes_online(self, project, monkeypatch):
        fetched, commands = self.fetch(
            project, monkeypatch, ("failed text.asr: not in the cache\n", 1), ("fetched text.asr\n", 0)
        )
        assert fetched == {"text.asr"} and [offline for offline, _ in commands] == [True, False]
        log = (runner_module.layout_for(project.resolved()).logs_dir / "x1" / "fetch-models.log").read_text(encoding="utf-8")
        assert "$ HF_HUB_OFFLINE=1 " in log and "not in the cache" in log and log.count("$ ") == 2

    def test_a_failed_download_stops_the_run_and_says_which(self, project, monkeypatch):
        from macaw.exceptions import MacawError

        with pytest.raises(MacawError, match="nothing ran: text.asr: no connection"):
            self.fetch(project, monkeypatch, ("failed text.asr: not in the cache\n", 1), ("failed text.asr: no connection\n", 1))

    def test_each_step_s_weights_are_checked_in_a_process_of_its_own(self, project, monkeypatch):
        from macaw.execution import models

        monkeypatch.setattr(models, "fetching_steps", lambda names, config: ["text.asr", "text.diarize"])
        fetched, commands = self.fetch(
            project, monkeypatch, ("fetched text.asr\n", 0), ("failed text.diarize: not in the cache\n", 1), ("fetched text.diarize\n", 0)
        )
        # one model in memory at a time: each process names one step, and only the missing one goes online
        assert fetched == {"text.asr", "text.diarize"}
        assert [(offline, command[-1]) for offline, command in commands] == [(True, "text.asr"), (True, "text.diarize"), (False, "text.diarize")]
        assert all(command.count("-e") == 1 for _, command in commands)

    def test_nothing_is_fetched_for_finished_steps_or_when_already_offline(self, project, monkeypatch):
        done = {f"{rid}:{name}" for rid in ("003", "004") for name in ("prep.media", "text.asr")}
        assert self.fetch(project, monkeypatch, already=done) == (set(), [])
        commands = []
        monkeypatch.setattr(runner_module.subprocess, "run", lambda *args, **kwargs: commands.append(args))
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        config = project.resolved()
        assert runner_module._fetch_models(config, project.config, runner_module.layout_for(config), ["text.asr"], set(), ["003"], set(), "x2") == set()
        assert commands == []


def test_a_job_asks_for_the_most_memory_cores_and_time_among_its_steps_tiers():
    from macaw.config.hpc import HPCConfig

    hpc = HPCConfig(defaults=ResourceProfile(partition="batch"), resource_profiles={
        "big_mem": ResourceProfile(memory="128gb", time="02:00:00", cpus_per_task=4),
        "long_cpu": ResourceProfile(memory="16gb", time="2-00:00:00", cpus_per_task=32, partition="long"),
    })
    segment = slurm.Segment(extractors=["a", "b"], gpu=False, profile="big_mem", tiers=["big_mem", "long_cpu"])
    asked = slurm.request(hpc, segment)
    assert (asked.memory, asked.time, asked.cpus_per_task, asked.partition) == ("128gb", "2-00:00:00", 32, "batch")


def test_tiers_giving_memory_two_ways_in_one_job_are_named():
    from macaw.config.hpc import HPCConfig
    from macaw.exceptions import ConfigError

    hpc = HPCConfig(defaults=ResourceProfile(partition="batch"), resource_profiles={
        "big_mem": ResourceProfile(memory="64gb"), "shared": ResourceProfile(memory_per_cpu="4gb", cpus_per_task=8),
    })
    segment = slurm.Segment(extractors=["a", "b"], gpu=False, profile="big_mem", tiers=["big_mem", "shared"])
    with pytest.raises(ConfigError, match="memory for big_mem and memory_per_cpu for shared"):
        slurm.request(hpc, segment)
