from __future__ import annotations

import json
import logging
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from macaw.cli.main import app, entrypoint
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.config.schema import MacawConfig
from macaw.execution.job_db import JobDB, JobRecord
from macaw.execution.runner import resolve_recordings
from macaw.logging_setup import LOGGER_NAME, setup_logging
from macaw.project.layout import layout_for, make_layout
from setup_helpers import camera, write_setup

runner = CliRunner()

EXECUTION = "20260815-120000-abc123"

# Every command below resolves a config, which the conftest pydantic stub cannot do: it only
# reads section defaults. Skipping beats 20 failures that all say the same thing.
needs_pydantic = pytest.mark.skipif(
    not hasattr(MacawConfig, "model_validate"),
    reason="real pydantic required; the conftest stub cannot validate a config",
)


@pytest.fixture
def project(tmp_path):
    raw = tmp_path / "raw"
    for name in ("003", "004"):
        (raw / name).mkdir(parents=True)
    output = tmp_path / "derivatives"
    config = tmp_path / "project.yaml"
    scaffold_project_config(config, name="demo", raw_dir=raw, output_dir=output, roles=("parent", "child"))
    write_setup(config, cameras={"room": camera()})
    return SimpleNamespace(root=tmp_path, config=config, raw=raw, output=output)


def invoke(*args):
    return runner.invoke(app, list(args))


class TestInit:
    def test_scaffolds_config_and_output_tree(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        result = invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw))
        assert result.exit_code == 0
        assert (tmp_path / "project.yaml").is_file()
        assert (tmp_path / "derivatives").is_dir()
        assert (tmp_path / "recordings").is_dir()

    @needs_pydantic
    def test_the_written_config_resolves(self, tmp_path):
        """A scaffold that its own loader rejects is worse than no scaffold."""
        raw = tmp_path / "raw"
        raw.mkdir()
        invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw))
        resolved = resolve_config(tmp_path / "project.yaml")
        assert resolved.project.name == "demo"
        assert resolved.project.raw_dir == raw.resolve()

    @needs_pydantic
    def test_a_path_with_spaces_survives_the_round_trip(self, tmp_path):
        """Windows paths carry backslashes and spaces; unquoted YAML mangles them."""
        raw = tmp_path / "my data dir"
        raw.mkdir()
        invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw))
        assert resolve_config(tmp_path / "project.yaml").project.raw_dir == raw.resolve()

    @needs_pydantic
    def test_existing_config_is_not_overwritten(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw))
        again = invoke("init", str(tmp_path), "--name", "other", "--raw-dir", str(raw))
        assert again.exit_code != 0
        assert resolve_config(tmp_path / "project.yaml").project.name == "demo"

    @needs_pydantic
    def test_force_overwrites(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw))
        invoke("init", str(tmp_path), "--name", "other", "--raw-dir", str(raw), "--force")
        assert resolve_config(tmp_path / "project.yaml").project.name == "other"

    def test_without_roles_two_people_get_neutral_names(self, tmp_path):
        """Names such as parent and child hold for one kind of study only."""
        raw = tmp_path / "raw"
        raw.mkdir()
        invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw))
        text = (tmp_path / "project.yaml").read_text(encoding="utf-8")
        assert "roles: [subject_1, subject_2]" in text and "n_subjects: 2" in text

    def test_the_roles_given_name_the_people_and_count_them(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        invoke("init", str(tmp_path), "--name", "demo", "--raw-dir", str(raw), "--roles", "mother, father,child")
        text = (tmp_path / "project.yaml").read_text(encoding="utf-8")
        assert "roles: [mother, father, child]" in text and "n_subjects: 3" in text
        assert resolve_config(tmp_path / "project.yaml").project.roles == ["mother", "father", "child"]


@needs_pydantic
class TestRecordings:
    def test_lists_detected_ids(self, project):
        result = invoke("recordings", "-c", str(project.config))
        assert result.exit_code == 0
        assert result.output.split() == ["003", "004"]

    def test_writes_the_same_ids_to_a_file(self, project):
        out = project.root / "ids.txt"
        invoke("recordings", "-c", str(project.config), "--out", str(out))
        assert out.read_text(encoding="utf-8").split() == ["003", "004"]

    def test_prefix_filters(self, project):
        (project.raw / "dyad-9").mkdir()
        result = invoke("recordings", "-c", str(project.config), "--prefix", "dyad-")
        assert result.output.split() == ["dyad-9"]

    def test_exclusions_are_applied(self, project):
        data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
        data["project"]["excluded_recordings"] = ["003"]
        project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert invoke("recordings", "-c", str(project.config)).output.split() == ["004"]

    def test_stdout_stays_clean_under_quiet(self, project):
        """The ids are the result, not progress; a pipe must still receive them."""
        result = invoke("-q", "recordings", "-c", str(project.config))
        assert result.output.split() == ["003", "004"]


@needs_pydantic
class TestConfigShow:
    def test_prints_the_merged_result(self, project):
        result = invoke("config", "show", "-c", str(project.config))
        data = yaml.safe_load(result.output)
        assert data["project"]["name"] == "demo"
        assert "prosody" in data

    def test_one_section_only(self, project):
        data = yaml.safe_load(invoke("config", "show", "-c", str(project.config), "--section", "project").output)
        assert list(data) == ["project"]

    def test_an_unknown_section_is_rejected(self, project):
        assert invoke("config", "show", "-c", str(project.config), "--section", "nope").exit_code != 0

    def test_set_overrides_reach_the_output(self, project):
        result = invoke(
            "config", "show", "-c", str(project.config), "--section", "execution",
            "--set", "execution.n_workers=9",
        )
        assert yaml.safe_load(result.output)["execution"]["n_workers"] == 9


@needs_pydantic
class TestConfigValidate:
    def test_a_good_config_passes(self, project):
        result = invoke("config", "validate", "-c", str(project.config))
        assert result.exit_code == 0
        assert "ok" in result.output

    def test_an_unknown_key_fails(self, project):
        data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
        data["prosody"] = {"no_such_key": 1}
        project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert invoke("config", "validate", "-c", str(project.config)).exit_code != 0

    def test_a_missing_file_fails(self, tmp_path):
        assert invoke("config", "validate", "-c", str(tmp_path / "nope.yaml")).exit_code != 0


class TestConfigDiff:
    def pair(self, tmp_path, left, right):
        a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
        a.write_text(yaml.safe_dump(left), encoding="utf-8")
        b.write_text(yaml.safe_dump(right), encoding="utf-8")
        return a, b

    def test_identical_configs(self, tmp_path):
        a, b = self.pair(tmp_path, {"prosody": {"f0_min_hz": 60}}, {"prosody": {"f0_min_hz": 60}})
        assert "identical" in invoke("config", "diff", str(a), str(b)).output

    def test_names_the_differing_section(self, tmp_path):
        a, b = self.pair(tmp_path, {"prosody": {"f0_min_hz": 60}}, {"prosody": {"f0_min_hz": 75}})
        assert "prosody" in invoke("config", "diff", str(a), str(b)).output

    def test_says_which_extractors_would_recompute(self, tmp_path):
        """A yaml diff alone does not answer the question the command is for."""
        a, b = self.pair(tmp_path, {"prosody": {"f0_min_hz": 60}}, {"prosody": {"f0_min_hz": 75}})
        output = invoke("config", "diff", str(a), str(b)).output
        assert "would recompute" in output
        assert "prosody.frame" in output

    def test_only_the_steps_that_hash_the_key_that_changed_are_named(self, tmp_path):
        a, b = self.pair(tmp_path, {"face": {"backend": "pyfeat", "au_above": 0.5}}, {"face": {"backend": "openface", "au_above": 0.5}})
        named = {line.split()[0] for line in invoke("config", "diff", str(a), str(b)).output.split("would recompute")[1].splitlines()[1:] if line.strip()}
        assert named == {"face.au", "face.au_check"}

    def test_a_section_no_extractor_hashes_recomputes_nothing(self, tmp_path):
        a, b = self.pair(tmp_path, {"execution": {"n_workers": 2}}, {"execution": {"n_workers": 8}})
        assert "nothing would recompute" in invoke("config", "diff", str(a), str(b)).output

    def test_a_missing_file_fails(self, tmp_path):
        a, _ = self.pair(tmp_path, {"prosody": {}}, {"prosody": {}})
        assert invoke("config", "diff", str(a), str(tmp_path / "nope.yaml")).exit_code != 0


@needs_pydantic
class TestRunDryRun:
    def test_dependencies_are_pulled_in_and_ordered_first(self, project, monkeypatch):
        """prosody.frame never appears without prep.media and text.asr in front of it."""
        from macaw.extractors.audio.content.asr import ASRExtractor

        monkeypatch.setattr(ASRExtractor, "check_available", lambda self: None)
        result = invoke("run", "-c", str(project.config), "-e", "prosody.frame", "--dry-run")
        assert result.exit_code == 0, result.output
        # a GPU step adds a note on how many run at once
        tasks = [word for word in result.output.split() if word.startswith(("003:", "004:"))]
        assert tasks.index("003:prep.media") < tasks.index("003:text.asr") < tasks.index("003:prosody.frame")
        assert sorted(tasks) == sorted(f"{rid}:{name}" for rid in ("003", "004") for name in ("prep.media", "text.asr", "prosody.frame"))

    def test_workers_is_accepted_as_an_override(self, project):
        result = invoke("run", "-c", str(project.config), "-e", "prep.media", "-j", "2", "--dry-run")
        assert result.exit_code == 0

    def test_no_recordings_is_an_error_not_an_empty_run(self, project):
        for name in ("003", "004"):
            (project.raw / name).rmdir()
        assert invoke("run", "-c", str(project.config), "--dry-run").exit_code != 0

    def test_an_unknown_extractor_is_rejected(self, project):
        result = invoke("run", "-c", str(project.config), "-e", "no.such.thing", "--dry-run")
        assert result.exit_code != 0

    def test_mediapipe_is_announced_before_pose_runs(self, project):
        result = invoke(
            "run", "-c", str(project.config), "-e", "pose.detect",
            "--set", "pose.backend=mediapipe", "--dry-run",
        )
        assert result.exit_code == 0
        assert "note: pose.backend mediapipe" in result.output

    @pytest.mark.parametrize(
        "extra", [[], ["--set", "pose.backend=yolo"]], ids=["no backend", "yolo"]
    )
    def test_other_choices_are_not_announced(self, project, extra):
        result = invoke("run", "-c", str(project.config), "-e", "pose.keypoints", *extra, "--dry-run")
        assert "note: pose.backend" not in result.output and "reports" not in result.output

    def test_mediapipe_is_not_announced_when_pose_is_not_run(self, project):
        result = invoke(
            "run", "-c", str(project.config), "-e", "prep.media",
            "--set", "pose.backend=mediapipe", "--dry-run",
        )
        assert "note: pose.backend" not in result.output


@needs_pydantic
class TestStatus:
    def record(self, project, status, task_id="003:prep.media"):
        database = JobDB(make_layout(project.output, create=False).job_db_path)
        database.initialise()
        database.upsert(
            JobRecord(
                task_id=task_id,
                recording_id="003",
                extractor="prep.media",
                execution_id=EXECUTION,
                status=status,
                exit_code=1 if status == "failed" else 0,
                message="boom" if status == "failed" else None,
            )
        )

    def test_nothing_recorded_yet(self, project):
        result = invoke("status", "-c", str(project.config))
        assert result.exit_code == 0
        assert "no executions" in result.output

    def test_summarises_the_latest_execution(self, project):
        self.record(project, "done")
        result = invoke("status", "-c", str(project.config))
        assert EXECUTION in result.output
        assert "done 1" in result.output

    def test_failed_only_lists_the_tasks(self, project):
        self.record(project, "done")
        self.record(project, "failed", task_id="004:prep.media")
        result = invoke("status", "-c", str(project.config), "--failed")
        assert "004:prep.media" in result.output
        assert "003:prep.media" not in result.output


class TestListExtractors:
    def test_lists_the_implemented_ones(self, project):
        output = invoke("list-extractors").output
        for name in ("prep.media", "prosody.frame", "turns.structure", "coding.layer_a"):
            assert name in output

    def test_group_filters(self, project):
        output = invoke("list-extractors", "--group", "turns").output
        assert "turns.structure" in output
        assert "prep.media" not in output

    def test_backends_are_listed_on_request(self, project):
        assert "prosody" in invoke("list-extractors", "--backends").output

    @needs_pydantic
    def test_a_config_adds_an_availability_column(self, project):
        """Registered and installed are different questions; only a config answers the second."""
        plain = invoke("list-extractors").output.strip().splitlines()
        checked = invoke("list-extractors", "-c", str(project.config)).output.strip().splitlines()
        assert all(len(line.split("\t")) == 4 for line in plain)
        assert all(len(line.split("\t")) == 5 for line in checked)

    @needs_pydantic
    def test_pure_pandas_extractors_report_ok_without_any_environment(self, project):
        checked = invoke("list-extractors", "-c", str(project.config), "--group", "turns").output
        assert all(line.endswith("\tok") for line in checked.strip().splitlines())


@needs_pydantic
class TestClean:
    def test_an_empty_cache_removes_nothing(self, project):
        result = invoke("clean", "-c", str(project.config))
        assert result.exit_code == 0
        assert "removed 0" in result.output

    @pytest.mark.parametrize("where", ["unfinished", "answers"])
    def test_what_tasks_kept_goes_with_the_cache_of_the_step_named_or_of_all(self, project, where):
        layout = layout_for(resolve_config(project.config), create=False)
        place = (lambda step: layout.unfinished_path("003", step) / "answers.jsonl") if where == "unfinished" else (
            lambda step: layout.answers_path("003", step)
        )
        kept = {step: place(step) for step in ("coding.judge", "coding.layer_a")}
        for path in kept.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        assert invoke("clean", "-c", str(project.config), "-e", "coding.judge").exit_code == 0
        assert not kept["coding.judge"].exists() and kept["coding.layer_a"].exists()
        assert invoke("clean", "-c", str(project.config)).exit_code == 0
        assert not kept["coding.layer_a"].exists()

    def test_the_steps_cleaned_run_again_and_all_with_one_step_takes_only_its_output(self, project):
        layout = layout_for(resolve_config(project.config), create=False)
        done = {step: layout.completion_path("003", step) for step in ("face.au", "pose.keypoints")}
        output = {step: layout.long_table_path("003") / f"{step}.parquet" for step in done}
        for path in [*done.values(), *output.values()]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        # a resumed run trusts a step's outputs while its mark stands, so cleaning it takes the mark too
        assert invoke("clean", "-c", str(project.config), "-e", "face.au").exit_code == 0
        assert not done["face.au"].exists() and done["pose.keypoints"].exists()
        result = runner.invoke(app, ["clean", "-c", str(project.config), "-e", "face.au", "--all"], input="y\n")
        assert result.exit_code == 0, result.output
        assert not output["face.au"].exists() and output["pose.keypoints"].exists() and done["pose.keypoints"].exists()
        assert "Unknown extractor 'face.AU'" in str(invoke("clean", "-c", str(project.config), "-e", "face.AU").exception)

    def test_all_asks_before_deleting_output(self, project):
        """Declining must leave the directory alone."""
        recording_dir = make_layout(project.output, create=False).recording_dir("003")
        recording_dir.mkdir(parents=True)
        result = runner.invoke(app, ["clean", "-c", str(project.config), "--all"], input="n\n")
        assert result.exit_code != 0
        assert recording_dir.is_dir()

    def test_all_deletes_once_confirmed(self, project):
        recording_dir = make_layout(project.output, create=False).recording_dir("003")
        recording_dir.mkdir(parents=True)
        runner.invoke(app, ["clean", "-c", str(project.config), "--all"], input="y\n")
        assert not recording_dir.exists()

    def test_all_keeps_what_people_did_by_hand(self, project):
        layout = make_layout(project.output, create=False)
        made = [layout.voice_owners_path("003"), layout.imported_codes_path("003"), layout.reviewed_codes_path("003"), layout.review_notes_path("003")]
        computed = [layout.step_annotations_path("003", "coding.judge"), layout.long_table_path("003") / "part.parquet"]
        for path in made + computed:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        result = runner.invoke(app, ["clean", "-c", str(project.config), "--all"], input="y\n")
        assert result.exit_code == 0, result.output
        assert all(path.is_file() for path in made)
        assert not any(path.exists() for path in computed)
        assert not layout.long_table_path("003").exists()
        assert "annotations/imported.parquet in 1" in result.output


class TestLogging:
    @pytest.mark.parametrize(
        "flags,level",
        [({}, "WARNING"), ({"verbose": True}, "INFO"), ({"quiet": True}, "ERROR")],
    )
    def test_levels(self, flags, level):
        assert logging.getLevelName(setup_logging(**flags).level) == level

    def test_verbose_wins_over_quiet(self):
        assert setup_logging(verbose=True, quiet=True).level == logging.INFO

    def test_handlers_do_not_stack(self):
        """Every command re-runs the callback; CliRunner would otherwise pile up output."""
        for _ in range(3):
            logger = setup_logging()
        assert len(logger.handlers) == 1

    def test_the_root_logger_is_left_alone(self):
        """Importing macaw as a library must not reconfigure someone else's logging."""
        assert setup_logging().propagate is False
        assert logging.getLogger(LOGGER_NAME).name == "macaw"


class TestEntrypoint:
    def test_a_macaw_error_prints_cleanly_and_exits_one(self, monkeypatch, capsys, tmp_path):
        monkeypatch.setattr(
            sys, "argv", ["macaw", "config", "validate", "-c", str(tmp_path / "nope.yaml")]
        )
        with pytest.raises(SystemExit) as exit_info:
            entrypoint()
        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert "error:" in captured.err
        assert "Traceback" not in captured.err

    @needs_pydantic
    def test_success_still_exits_zero(self, monkeypatch, project):
        monkeypatch.setattr(sys, "argv", ["macaw", "config", "validate", "-c", str(project.config)])
        with pytest.raises(SystemExit) as exit_info:
            entrypoint()
        assert exit_info.value.code == 0


@needs_pydantic
class TestQC:
    def test_a_project_with_no_results_says_every_check_was_not_run(self, project):
        result = invoke("qc", "-c", str(project.config))
        assert result.exit_code == 0, result.output
        written = sorted(project.output.glob("recordings/*/qc/warnings.json"))
        assert len(written) == 2
        messages = {item["message"] for item in json.loads(written[0].read_text(encoding="utf-8"))}
        assert "not run: no pose.keypoints output" in messages
        assert all((path.parent / "candidates.parquet").is_file() for path in written)

    def test_check_narrows_what_runs(self, project):
        invoke("qc", "-c", str(project.config), "--check", "octave_error")
        written = next(project.output.glob("recordings/*/qc/warnings.json"))
        assert {item["check"] for item in json.loads(written.read_text(encoding="utf-8"))} == {"octave_error"}

    def test_report_writes_a_page_per_recording_and_one_for_the_project(self, project):
        result = invoke("qc", "-c", str(project.config), "--report")
        assert result.exit_code == 0, result.output
        pages = sorted(path.name for path in project.output.glob("reports/*.html"))
        assert len(pages) == 3 and "qc_project.html" in pages
        project_page = (project.output / "reports" / "qc_project.html").read_text(encoding="utf-8")
        assert all(f'href="{name}"' in project_page for name in pages if name != "qc_project.html")
        recording_page = (project.output / "reports" / pages[0]).read_text(encoding="utf-8")
        assert "Quality review" in recording_page and "not run: no pose.keypoints output" in recording_page

    def test_an_unknown_check_fails(self, project):
        result = invoke("qc", "-c", str(project.config), "--check", "nope")
        assert result.exit_code != 0

    @pytest.mark.parametrize("fail_fast", [False, True])
    def test_fail_fast_stops_at_the_first_failing_recording(self, project, monkeypatch, fail_fast):
        import macaw.cli.qc as qc_module
        from macaw.extractors.base import QCWarning
        from macaw.qc.checks import CANDIDATE_SCHEMA
        from macaw.store.schema import empty_frame

        def failing(recording, config, results, only=None):
            warning = QCWarning(check="x", recording_id=recording.recording_id, subject_id=None, severity="fail", message="bad")
            return SimpleNamespace(warnings=[warning], candidates=empty_frame(CANDIDATE_SCHEMA))

        monkeypatch.setattr(qc_module, "run_checks", failing)
        data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
        data.setdefault("qc", {})["fail_fast"] = fail_fast
        project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
        result = invoke("qc", "-c", str(project.config))
        checked = list(project.output.glob("recordings/*/qc/warnings.json"))
        assert (result.exit_code, len(checked)) == ((1, 1) if fail_fast else (0, 2))

    def test_a_page_for_one_recording_leaves_the_others_on_the_project_page(self, project):
        invoke("qc", "-c", str(project.config), "--report")
        first, second = sorted(path.name for path in project.output.glob("reports/qc_0*.html"))
        result = invoke("qc", "-c", str(project.config), "-r", first.removeprefix("qc_").removesuffix(".html"), "--report")
        assert result.exit_code == 0, result.output
        project_page = (project.output / "reports" / "qc_project.html").read_text(encoding="utf-8")
        assert f'href="{first}"' in project_page and f'href="{second}"' in project_page


def step_ran(layout, recording_id, step="prep.media", at=None):
    stamp = layout.completion_path(recording_id, step)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text("key", encoding="utf-8")
    if at is not None:
        os.utime(stamp, (at, at))


@needs_pydantic
class TestPagesAfterARun:
    def finished_run(self, monkeypatch, project):
        import macaw.cli.run as run_module
        from macaw.execution.runner import RunSummary

        summary = RunSummary(execution_id=EXECUTION, n_tasks=1, n_done=1, n_cached=0, n_failed=0, warnings=[], output_dir=project.output)
        monkeypatch.setattr(run_module.runner, "run", lambda *args, **kwargs: summary)

    def test_a_run_writes_the_page_of_each_recording_with_results_and_the_projects(self, project, monkeypatch):
        self.finished_run(monkeypatch, project)
        layout = layout_for(resolve_config(project.config))
        first, second = resolve_recordings(resolve_config(project.config), None)
        step_ran(layout, first)
        result = invoke("run", "-c", str(project.config), "-e", "prep.media")
        assert result.exit_code == 0, result.output
        assert "qc pages 1 written" in result.output
        assert layout.qc_report_path(first).is_file() and layout.qc_report_path().is_file()
        assert not layout.qc_report_path(second).exists()

    def test_a_page_that_is_current_is_left_alone(self, project, monkeypatch):
        self.finished_run(monkeypatch, project)
        layout = layout_for(resolve_config(project.config))
        first, _ = resolve_recordings(resolve_config(project.config), None)
        step_ran(layout, first)
        invoke("run", "-c", str(project.config), "-e", "prep.media")
        written = layout.qc_report_path(first).stat().st_mtime_ns
        result = invoke("run", "-c", str(project.config), "-e", "prep.media")
        assert "qc pages" not in result.output
        assert layout.qc_report_path(first).stat().st_mtime_ns == written

    def test_no_report_only_says_which_pages_are_out_of_date(self, project, monkeypatch):
        self.finished_run(monkeypatch, project)
        layout = layout_for(resolve_config(project.config))
        first, _ = resolve_recordings(resolve_config(project.config), None)
        step_ran(layout, first)
        result = invoke("run", "-c", str(project.config), "-e", "prep.media", "--no-report")
        assert "qc pages out of date for 1 recording(s)" in result.output
        assert not layout.qc_report_path(first).exists()

    def test_a_page_is_out_of_date_once_a_step_ran_or_a_person_decided_after_it(self, project):
        from macaw.qc.report import changed_since_page, stale_pages

        layout = layout_for(resolve_config(project.config))
        first, second = resolve_recordings(resolve_config(project.config), None)
        assert changed_since_page(layout, first) is None
        invoke("qc", "-c", str(project.config), "--report")
        written = layout.qc_report_path(first).stat().st_mtime
        step_ran(layout, first, "prep.media", at=written - 60)
        assert changed_since_page(layout, first) == ([], [])
        assert stale_pages(layout, [first, second]) == []
        step_ran(layout, first, "pose.keypoints", at=written + 60)
        layout.names_path(first).write_text("{}", encoding="utf-8")
        os.utime(layout.names_path(first), (written + 60, written + 60))
        assert changed_since_page(layout, first) == (["pose.keypoints"], ["names.json"])
        assert stale_pages(layout, [first, second]) == [first]

    def test_a_page_that_cannot_be_written_does_not_fail_the_run(self, project, monkeypatch):
        import macaw.cli.qc as qc_module

        def broken(config, recording_id):
            raise RuntimeError("no page today")

        self.finished_run(monkeypatch, project)
        monkeypatch.setattr(qc_module, "write_recording_report", broken)
        layout = layout_for(resolve_config(project.config))
        step_ran(layout, resolve_recordings(resolve_config(project.config), None)[0])
        result = invoke("run", "-c", str(project.config), "-e", "prep.media")
        assert result.exit_code == 0, result.output
        assert "no page today" in result.output


class TestEafExport:
    @needs_pydantic
    def test_eaf_export_says_there_is_nothing_to_export(self, project, monkeypatch):
        # it is implemented now, so it has to fail on the missing annotations and say so, rather
        # than on the format being unknown
        monkeypatch.chdir(project.root)
        result = invoke("export", "-c", "project.yaml", "-f", "eaf")
        assert result.exit_code != 0
        # MacawError is caught by entrypoint(), not by app(), so the runner sees the exception
        # itself rather than a printed message
        assert "annotations" in str(result.exception).lower() and "marks" in str(result.exception)

    @needs_pydantic
    def test_a_recording_with_marks_and_no_codes_is_exported_with_its_marks(self, project, monkeypatch):
        pytest.importorskip("pympi")
        from pympi.Elan import Eaf

        monkeypatch.chdir(project.root)
        rows = ["recording,mark,start_s,end_s,note", "003,go,2,2,", "003,talk,4,9,long"]
        (project.root / "marks.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        result = invoke("export", "-c", "project.yaml", "-f", "eaf")
        assert result.exit_code == 0, result.output
        folder = project.output / "exports" / "eaf"
        assert sorted(path.name for path in folder.glob("*.eaf")) == ["003.eaf"]
        assert Eaf(str(folder / "003.eaf")).get_annotation_data_for_tier("marks") == [(2000, 2040, "go"), (4000, 9000, "talk")]


class TestExportArguments:
    def test_an_unknown_format_is_rejected(self, project):
        assert invoke("export", "-c", str(project.config), "-f", "xlsx").exit_code != 0

    def test_an_unknown_scale_is_rejected(self, project):
        assert invoke("export", "-c", str(project.config), "--scale", "hourly").exit_code != 0

    @needs_pydantic
    def test_exporting_before_running_says_so(self, project):
        result = invoke("export", "-c", str(project.config))
        assert result.exit_code != 0
        assert "macaw run" in str(result.exception)


@needs_pydantic
class TestSkeletonExport:
    def points(self, project, step, frame):
        from macaw.store.keypoints import write_keypoints

        folder = make_layout(project.output).keypoints_path("003")
        write_keypoints(frame.assign(recording_id="003", source=step), folder)

    def people(self):
        from test_kinematics import person

        parent = person("parent", n_frames=4, centre=(300.0, 200.0))
        child = person("child", n_frames=4, centre=(500.0, 260.0))
        stranger = person("x", n_frames=4).assign(subject_id=None)
        return pd.concat([parent, child, stranger], ignore_index=True)

    def export(self, project, *extra):
        out = project.root / "skeleton"
        return invoke("export", "-c", str(project.config), "-f", "skeleton", "--out", str(out), *extra), out

    def test_a_row_per_person_and_frame_with_each_point(self, project):
        points = self.people()
        unsure = (points["subject_id"] == "child") & (points["frame"] == 2) & (points["joint"] == "left_wrist")
        points.loc[unsure, ["x", "y", "confidence"]] = [float("nan"), float("nan"), 0.1]
        heel = points[points["joint"] == "left_ankle"].assign(joint="mediapipe:left_heel")
        self.points(project, "pose.keypoints", pd.concat([points, heel], ignore_index=True))

        result, out = self.export(project)
        assert result.exit_code == 0, result.output + str(result.exception)
        table = pd.read_csv(out / "003.csv")
        assert list(table.columns[:8]) == ["recording_id", "subject_id", "video", "frame", "t", "nose_x", "nose_y", "nose_conf"]
        # a backend's own points follow the standard ones; nobody unnamed is exported
        assert table.columns[-3:].tolist() == ["mediapipe:left_heel_x", "mediapipe:left_heel_y", "mediapipe:left_heel_conf"]
        assert sorted(table.subject_id.unique()) == ["child", "parent"] and len(table) == 8
        assert "z" not in "".join(table.columns)
        parent = table[table.subject_id == "parent"].iloc[0]
        assert (parent.nose_x, parent.nose_y, parent.nose_conf) == (300.0, 140.0, 0.9)
        child = table[(table.subject_id == "child") & (table.frame == 2)].iloc[0]
        assert pd.isna(child.left_wrist_x) and child.left_wrist_conf == 0.1

    def test_points_in_3d_get_a_file_of_their_own_in_metres(self, project):
        from test_kinematics import person

        self.points(project, "pose.keypoints", self.people())
        room = person("parent", n_frames=3).assign(video="3d", units="metre", track_id=None)
        room[["x", "y"]] /= 1000.0
        room["z"] = 2.5
        self.points(project, "pose.triangulate", room)

        result, out = self.export(project)
        assert result.exit_code == 0, result.output + str(result.exception)
        table = pd.read_csv(out / "003_3d.csv")
        assert "video" not in table.columns and len(table) == 3
        assert list(table.columns[4:8]) == ["nose_x", "nose_y", "nose_z", "nose_conf"]
        assert table.nose_z.tolist() == [2.5] * 3 and table.nose_y.iloc[0] == 0.14

    def test_a_recording_without_points_is_passed_over(self, project):
        self.points(project, "pose.keypoints", self.people())
        result, out = self.export(project)
        assert result.exit_code == 0 and sorted(path.name for path in out.iterdir()) == ["003.csv"]

    def test_there_is_one_layout(self, project):
        self.points(project, "pose.keypoints", self.people())
        result, _ = self.export(project, "--long")
        assert result.exit_code != 0 and "one layout" in str(result.exception)


class TestHiddenVideoExport:
    @pytest.fixture
    def filmed(self, project):
        import numpy as np

        from macaw.media.ffmpeg import encode_frames
        from macaw.media.probe import require_ffmpeg
        from macaw.store.keypoints import write_keypoints
        from test_kinematics import person

        try:
            require_ffmpeg()
        except Exception:
            pytest.skip("needs ffmpeg")
        pytest.importorskip("cv2")
        pictures = (np.full((120, 160, 3), shade, dtype=np.uint8) for shade in range(40, 130))
        encode_frames(pictures, project.raw / "003" / "room" / "room.mp4", size=(160, 120), fps=30.0)
        # the parent is found only in the last second of three, so the first is listed as not hidden
        parent = person("parent", centre=(80.0, 80.0), scale=0.25, n_frames=90)
        people = parent[parent.frame >= 60].assign(video="room", recording_id="003", source="pose.keypoints")
        write_keypoints(people, make_layout(project.output).keypoints_path("003"))
        return project

    def export(self, project, *extra):
        out = project.root / "hidden"
        return invoke("export", "-c", str(project.config), "-f", "video", "--out", str(out), *extra), out

    def test_a_copy_per_camera_with_the_stretches_left_unhidden_beside_it(self, filmed):
        result, out = self.export(filmed)
        assert result.exit_code == 0, result.output + str(result.exception)
        assert sorted(path.name for path in out.iterdir()) == ["003_room_faces_hidden.mp4", "003_room_faces_hidden_not_hidden.csv"]
        gaps = pd.read_csv(out / "003_room_faces_hidden_not_hidden.csv")
        assert gaps.values.tolist() == [["parent", 0.0, 1.0]] and list(gaps.columns) == ["subject_id", "copy_start_s", "copy_end_s"]
        assert "Watch each copy before sharing it" in result.output

    def test_skeletons_alone_have_nothing_left_to_list(self, filmed):
        result, out = self.export(filmed, "--hide", "everything")
        assert result.exit_code == 0, result.output + str(result.exception)
        assert [path.name for path in out.iterdir()] == ["003_room_skeletons.mp4"]
        assert "Watch each copy" not in result.output

    def test_an_unknown_way_to_hide_is_refused(self, filmed):
        result, _ = self.export(filmed, "--hide", "bodies")
        assert result.exit_code != 0 and "faces, everything" in str(result.exception)

    def test_exporting_before_the_pose_steps_says_so(self, project):
        result, _ = self.export(project)
        assert result.exit_code != 0 and "macaw run" in str(result.exception)


class TestReference:
    """The command reference in the docs is written from these, so none may be missing."""

    @staticmethod
    def visible():
        import typer.main

        def walk(command, path):
            if command.hidden:
                return
            yield path, command
            for name, sub in getattr(command, "commands", {}).items():
                yield from walk(sub, [*path, name])

        root = typer.main.get_command(app)
        for name, command in root.commands.items():
            yield from walk(command, [name])

    def test_every_command_has_a_panel_and_a_description(self):
        for path, command in self.visible():
            if len(path) == 1:
                assert command.rich_help_panel, path
            assert command.help, path

    def test_every_option_says_what_it_does(self):
        for path, command in self.visible():
            for param in command.params:
                if param.name != "help" and not getattr(command, "commands", None):
                    assert getattr(param, "help", None), (path, param.name)

    def test_the_reference_page_lists_every_visible_command_and_no_hidden_one(self, monkeypatch):
        from pathlib import Path

        monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "docs" / "_ext"))
        from command_reference import render

        page = render()
        for path, _ in self.visible():
            assert f"`macaw {' '.join(path)}`" in page
        assert "macaw run-task" not in page and "macaw hpc task" not in page
